"""Phrase grounding: from "the red circle" to a box in pixels.

A grounding vision-language model answers in text, and the boxes are part of
that text: a marker, the corners on the model's own scale, another marker.
:class:`VisionLocator` asks the question the way the model was trained to
hear it, keeps the special tokens the boxes are made of, and returns typed
boxes in pixels of the upright image.

Two things the answer does **not** tell:

* **That the object exists.** Some models box something in every image.
  Measured on photos without the object, ``nvidia/LocateAnything-3B`` gave a
  box in 18 of 18.
* **How sure the model is.** There is no per-box confidence, so there is no
  threshold to tune; the schemas have no field for it on purpose.

The wording matters as much as the parser. ``Qwen2-VL-2B-Instruct`` asked
for a bounding box in plain English replies with a sentence, and that reads
as "no box". That is why the prompt belongs to :class:`BoxFormat`.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.genai.schemas import GenerationConfig
from tempest_agents.genai.vision_text import _load_image

if TYPE_CHECKING:
    from pathlib import Path

    from numpy import ndarray
    from PIL.Image import Image

_MAX_NEW_TOKENS: int = 256
"""Room for a dozen boxes; an answer cut mid-box is reported as malformed."""


@dataclass(frozen=True, slots=True)
class BoxFormat:
    """How one model family is asked for boxes and writes them.

    Attributes:
        prompt (str): Question template; ``{phrase}`` is replaced.
        opening (str): Marker that starts a box.
        corners (str): Regular expression for what is between the markers,
            with four groups: ``x1``, ``y1``, ``x2``, ``y2``.
        closing (str): Marker that ends a box.
        scale (float): Coordinate that means the far edge of the image, on
            either axis.
    """

    prompt: str
    opening: str
    corners: str
    closing: str
    scale: float


QWEN2_VL_BOXES: BoxFormat = BoxFormat(
    prompt=(
        "Detect the bounding box of <|object_ref_start|>{phrase}<|object_ref_end|>."
    ),
    opening="<|box_start|>",
    corners=r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)",
    closing="<|box_end|>",
    scale=1000,
)
"""Boxes of the Qwen2-VL family, checked on ``Qwen/Qwen2-VL-2B-Instruct``."""

LOCATE_ANYTHING_BOXES: BoxFormat = BoxFormat(
    prompt=(
        "Locate a single instance that matches the following description: {phrase}."
    ),
    opening="<box>",
    corners=r"<(\d+)><(\d+)><(\d+)><(\d+)>",
    closing="</box>",
    scale=1000,
)
"""Boxes of ``nvidia/LocateAnything-3B``, whose weights are research-only.

Prompt ported from the project's ``LocateAnythingWorker.ground_single``. The
parser was checked on answers produced by that worker; loading the model
through :class:`~tempest_agents.genai.VisionTextGenerator` was not.
"""


class GroundingFormatError(ValueError):
    """The answer has box markup that cannot be read as boxes.

    Kept apart from "no box": a cut-off or garbled answer says nothing about
    whether the object is in the image.

    Attributes:
        answer (str): The model's raw answer.
    """

    def __init__(self, message: str, *, answer: str) -> None:
        """Create the error.

        Args:
            message (str): What is wrong with the answer.
            answer (str): The model's raw answer.
        """
        super().__init__(message)
        self.answer: str = answer


class BoundingBox(BaseSchema):
    """A box in pixels, origin at the top left of the upright image.

    Attributes:
        x1 (float): Left edge.
        y1 (float): Top edge.
        x2 (float): Right edge, greater than ``x1``.
        y2 (float): Bottom edge, greater than ``y1``.
    """

    x1: float = Field(description="Left edge, in pixels.")
    y1: float = Field(description="Top edge, in pixels.")
    x2: float = Field(description="Right edge, in pixels.")
    y2: float = Field(description="Bottom edge, in pixels.")


class GroundingResult(BaseSchema):
    """What the model located, and the image frame the boxes live in.

    Attributes:
        boxes (list[BoundingBox]): The boxes, in the order the model wrote
            them; empty when it wrote none.
        answer (str): The raw answer, special tokens included. With no box,
            this tells a refusal from a model that answered in prose.
        width (int): Width of the upright image, in pixels.
        height (int): Height of the upright image, in pixels.
    """

    boxes: list[BoundingBox] = Field(default_factory=list)
    answer: str = Field(description="Raw model answer, special tokens included.")
    width: int = Field(description="Width of the upright image, in pixels.")
    height: int = Field(description="Height of the upright image, in pixels.")


@runtime_checkable
class SupportsVisionChat(Protocol):
    """A chat model that takes images and can keep its special tokens."""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Any] | None = ...,
        config: GenerationConfig | None = ...,
        skip_special_tokens: bool = ...,
    ) -> str:
        """Return the model's reply to ``messages`` about ``images``."""
        ...


def parse_boxes(
    answer: str,
    *,
    width: int,
    height: int,
    box_format: BoxFormat,
) -> list[BoundingBox]:
    """Read every box of a model answer, in pixels.

    Args:
        answer (str): The raw answer, decoded **with** special tokens.
        width (int): Width of the upright image, in pixels.
        height (int): Height of the upright image, in pixels.
        box_format (BoxFormat): How the model writes boxes.

    Returns:
        list[BoundingBox]: The boxes, in answer order; empty when the answer
        has no box markup.

    Raises:
        GroundingFormatError: When a box is cut off or garbled, a corner is
            off the scale, or the corners do not enclose an area.
    """
    pattern = (
        re.escape(box_format.opening)
        + r"\s*"
        + box_format.corners
        + r"\s*"
        + re.escape(box_format.closing)
    )
    found = re.findall(pattern, answer)
    markers = max(answer.count(box_format.opening), answer.count(box_format.closing))
    if len(found) != markers:
        raise GroundingFormatError(
            f"malformed box in the answer: {len(found)} of {markers} readable",
            answer=answer,
        )
    boxes: list[BoundingBox] = []
    for corners in found:
        x1, y1, x2, y2 = (float(value) / box_format.scale for value in corners)
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise GroundingFormatError(
                f"impossible box corners {corners} on a 0-{box_format.scale:g} scale",
                answer=answer,
            )
        boxes.append(
            BoundingBox(x1=x1 * width, y1=y1 * height, x2=x2 * width, y2=y2 * height)
        )
    return boxes


class VisionLocator:
    """Locate what a phrase describes, with a grounding vision model.

    Example:

        >>> from tempest_agents.genai import (
        ...     QWEN2_VL_BOXES, VisionLocator, VisionTextGenerator,
        ... )
        >>> model = VisionTextGenerator("Qwen/Qwen2-VL-2B-Instruct")
        >>> locator = VisionLocator(model, QWEN2_VL_BOXES)
        >>> result = await locator.locate("photo.jpg", "the red circle")
        >>> result.boxes

    Attributes:
        model (SupportsVisionChat): The vision model.
        box_format (BoxFormat): How that model is asked and answers.
    """

    def __init__(self, model: SupportsVisionChat, box_format: BoxFormat) -> None:
        """Pair a model with its box format.

        Args:
            model (SupportsVisionChat): The vision model, e.g. a
                :class:`~tempest_agents.genai.VisionTextGenerator`.
            box_format (BoxFormat): The format that model was trained on. A
                mismatch raises nothing: the answer just has no box in it.
        """
        self.model: SupportsVisionChat = model
        self.box_format: BoxFormat = box_format

    async def locate(
        self,
        image: str | Path | bytes | Image | ndarray,
        phrase: str,
        *,
        config: GenerationConfig | None = None,
    ) -> GroundingResult:
        """Ask the model where ``phrase`` is in ``image``.

        Args:
            image (str | Path | bytes | Image | ndarray): The photo. Its
                EXIF rotation is applied before the model sees it.
            phrase (str): What to locate, e.g. ``"the red circle"``.
            config (GenerationConfig | None): Generation parameters;
                ``None`` decodes greedily, up to 256 tokens.

        Returns:
            GroundingResult: The boxes, in pixels of the upright image. An
            empty list means the model wrote no box.

        Raises:
            ValueError: When ``phrase`` is blank.
            GroundingFormatError: When the answer has a box that cannot be
                read.
        """
        if not phrase.strip():
            raise ValueError("phrase must not be blank")
        photo = await asyncio.to_thread(_load_image, image)
        width, height = photo.size
        prompt = self.box_format.prompt.replace("{phrase}", phrase)
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        answer = await self.model.chat(
            [{"role": "user", "content": content}],
            images=[photo],
            config=config
            or GenerationConfig(max_new_tokens=_MAX_NEW_TOKENS, do_sample=False),
            skip_special_tokens=False,
        )
        boxes = parse_boxes(
            answer,
            width=width,
            height=height,
            box_format=self.box_format,
        )
        return GroundingResult(boxes=boxes, answer=answer, width=width, height=height)


__all__: list[str] = [
    "LOCATE_ANYTHING_BOXES",
    "QWEN2_VL_BOXES",
    "BoundingBox",
    "BoxFormat",
    "GroundingFormatError",
    "GroundingResult",
    "SupportsVisionChat",
    "VisionLocator",
    "parse_boxes",
]
