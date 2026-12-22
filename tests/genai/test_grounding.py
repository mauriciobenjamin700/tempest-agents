"""Phrase grounding: reading boxes out of a vision model's answer.

The Qwen2-VL answers are verbatim from ``Qwen/Qwen2-VL-2B-Instruct`` on an
800x500 drawing with a red circle at ``520,120,700,300`` and a blue square
at ``80,260,260,440``; ``TestQwen2Vl`` in ``test_gpu_validation.py`` runs the
same drawing through the real model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from tempest_agents.genai import (
    LOCATE_ANYTHING_BOXES,
    QWEN2_VL_BOXES,
    BoundingBox,
    BoxFormat,
    GenerationConfig,
    GroundingFormatError,
    VisionLocator,
    parse_boxes,
)

RED_CIRCLE: str = (
    "<|object_ref_start|>the red circle<|object_ref_end|>"
    "<|box_start|>(637,222),(878,612)<|box_end|><|im_end|>"
)
ABSENT: str = "The image you provided does not contain any green triangles.<|im_end|>"


def _corners(box: BoundingBox) -> tuple[float, float, float, float]:
    """Return a box as a rounded ``(x1, y1, x2, y2)`` tuple."""
    return (round(box.x1, 2), round(box.y1, 2), round(box.x2, 2), round(box.y2, 2))


class TestParseBoxes:
    def test_scales_each_axis_by_its_own_side(self) -> None:
        boxes = parse_boxes(
            RED_CIRCLE, width=800, height=500, box_format=QWEN2_VL_BOXES
        )
        assert [_corners(box) for box in boxes] == [(509.6, 111.0, 702.4, 306.0)]

    def test_locate_anything_format(self) -> None:
        answer = "<ref>the eye</ref><box><350><238><442><625></box><|im_end|>"
        boxes = parse_boxes(
            answer, width=1000, height=2000, box_format=LOCATE_ANYTHING_BOXES
        )
        assert [_corners(box) for box in boxes] == [(350.0, 476.0, 442.0, 1250.0)]

    def test_several_boxes_keep_their_order(self) -> None:
        answer = "<box><0><0><10><10></box><box><500><500><1000><1000></box>"
        boxes = parse_boxes(
            answer, width=100, height=100, box_format=LOCATE_ANYTHING_BOXES
        )
        assert [_corners(box) for box in boxes] == [
            (0.0, 0.0, 1.0, 1.0),
            (50.0, 50.0, 100.0, 100.0),
        ]

    @pytest.mark.parametrize("answer", ["", "none", ABSENT])
    def test_answer_without_a_box_is_empty(self, answer: str) -> None:
        assert (
            parse_boxes(answer, width=800, height=500, box_format=QWEN2_VL_BOXES) == []
        )

    @pytest.mark.parametrize(
        "answer",
        [
            "the blue square at (103,517), (324,862)<|box_end|>",
            "<|box_start|>(103,517),(324,",
            "<|box_start|>(103,517)<|box_end|>",
            "<|box_start|>(1,2),(3,4)<|box_end|><|box_start|>oops<|box_end|>",
        ],
        ids=["never-opened", "cut-off", "one-corner", "second-one-broken"],
    )
    def test_broken_box_is_an_error(self, answer: str) -> None:
        with pytest.raises(GroundingFormatError, match="malformed") as caught:
            parse_boxes(answer, width=800, height=500, box_format=QWEN2_VL_BOXES)
        assert caught.value.answer == answer

    @pytest.mark.parametrize(
        "corners", ["(0,0),(1001,10)", "(50,0),(10,10)", "(5,5),(5,9)"]
    )
    def test_impossible_corners_are_an_error(self, corners: str) -> None:
        with pytest.raises(GroundingFormatError, match="corners"):
            parse_boxes(
                f"<|box_start|>{corners}<|box_end|>",
                width=800,
                height=500,
                box_format=QWEN2_VL_BOXES,
            )

    def test_custom_format(self) -> None:
        plain = BoxFormat(
            prompt="Find {phrase}",
            opening="[",
            corners=r"(\d+) (\d+) (\d+) (\d+)",
            closing="]",
            scale=100,
        )
        (box,) = parse_boxes("[10 20 30 40]", width=200, height=100, box_format=plain)
        assert _corners(box) == (20.0, 20.0, 60.0, 40.0)


class _ScriptedVision:
    """Vision backend that answers a fixed text and records the call."""

    def __init__(self, answer: str) -> None:
        self.answer: str = answer
        self.messages: list[dict[str, Any]] = []
        self.images: list[Any] = []
        self.config: GenerationConfig | None = None
        self.skip_special_tokens: bool = True

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Any] | None = None,
        config: GenerationConfig | None = None,
        skip_special_tokens: bool = True,
    ) -> str:
        self.messages = messages
        self.images = images or []
        self.config = config
        self.skip_special_tokens = skip_special_tokens
        return self.answer


class TestVisionLocator:
    async def test_boxes_come_in_pixels_of_the_upright_photo(
        self, tmp_path: Path
    ) -> None:
        """The stored pixels are 500x800; people and the model see 800x500."""
        path = tmp_path / "photo.jpg"
        photo = Image.new("RGB", (500, 800))
        exif = photo.getexif()
        exif[0x0112] = 6
        photo.save(path, exif=exif)
        model = _ScriptedVision(RED_CIRCLE)

        result = await VisionLocator(model, QWEN2_VL_BOXES).locate(
            path, "the red circle"
        )

        assert (result.width, result.height) == (800, 500)
        assert model.images[0].size == (800, 500)
        assert [_corners(box) for box in result.boxes] == [(509.6, 111.0, 702.4, 306.0)]
        assert result.answer == RED_CIRCLE

    async def test_asks_the_way_the_model_expects(self) -> None:
        model = _ScriptedVision(RED_CIRCLE)
        await VisionLocator(model, QWEN2_VL_BOXES).locate(
            Image.new("RGB", (8, 8)), "the {red} circle"
        )
        image_part, text_part = model.messages[0]["content"]
        assert image_part == {"type": "image"}
        assert text_part["text"] == (
            "Detect the bounding box of "
            "<|object_ref_start|>the {red} circle<|object_ref_end|>."
        )
        assert model.skip_special_tokens is False
        assert model.config is not None
        assert model.config.do_sample is False

    async def test_config_can_be_replaced(self) -> None:
        model = _ScriptedVision(RED_CIRCLE)
        config = GenerationConfig(max_new_tokens=9)
        await VisionLocator(model, QWEN2_VL_BOXES).locate(
            Image.new("RGB", (8, 8)), "x", config=config
        )
        assert model.config is config

    async def test_absent_object_is_an_empty_list(self) -> None:
        locator = VisionLocator(_ScriptedVision(ABSENT), QWEN2_VL_BOXES)
        result = await locator.locate(Image.new("RGB", (8, 8)), "the green triangle")
        assert result.boxes == []
        assert result.answer == ABSENT

    async def test_blank_phrase_is_refused(self) -> None:
        locator = VisionLocator(_ScriptedVision(ABSENT), QWEN2_VL_BOXES)
        with pytest.raises(ValueError, match="phrase"):
            await locator.locate(Image.new("RGB", (8, 8)), "  ")
