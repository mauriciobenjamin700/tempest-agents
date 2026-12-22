"""The one way an input image enters a local vision or diffusion model.

Shared by :mod:`~tempest_agents.genai.vision_text` and
:mod:`~tempest_agents.genai.image`, which differ only in the extra they name
when Pillow is missing.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from tempest_common.images import decode_image

if TYPE_CHECKING:
    from PIL.Image import Image

_EXIF_ORIENTATION: int = 0x0112
"""EXIF tag that says how to rotate the stored pixels for display."""

_EXIF_UPRIGHT: int = 1
"""Orientation value meaning the pixels are stored as displayed."""


def load_upright_rgb(
    source: str | Path | bytes | Any, image_module: ModuleType
) -> Image:
    """Normalize an image source to an upright RGB ``PIL.Image``.

    A phone photo usually stores sideways pixels plus an EXIF orientation
    tag. The rotation is applied here, so the model gets the photo as a
    person sees it and any coordinate it answers is in that same frame. An
    image that is already upright RGB is returned as is; the caller's image
    is never modified.

    Args:
        source (str | Path | bytes | Any): A file path, raw bytes, a NumPy
            ``ndarray`` (HxWxC) or an already-loaded ``PIL.Image``.
        image_module (ModuleType): The ``PIL.Image`` module, imported by the caller
            so its own missing-extra message applies.

    Returns:
        Image: The loaded image.

    Raises:
        TypeError: When ``source`` is not a supported type.
        OSError: When a path or bytes source is not a decodable image, or
            is truncated — decoded here, so a cut file raises even when
            ``PIL.ImageFile.LOAD_TRUNCATED_IMAGES`` is on (#868).
    """
    if isinstance(source, image_module.Image):
        image: Image = source
    elif isinstance(source, str | Path | bytes | bytearray):
        image = decode_image(
            source if isinstance(source, str | Path) else bytes(source)
        )
    elif source.__class__.__module__ == "numpy":
        image = image_module.fromarray(source)
    else:
        raise TypeError(
            f"unsupported image source type: {type(source).__name__!r} "
            "(expected path, bytes, PIL.Image or numpy.ndarray)",
        )
    if image.getexif().get(_EXIF_ORIENTATION, _EXIF_UPRIGHT) != _EXIF_UPRIGHT:
        from PIL import ImageOps

        image = ImageOps.exif_transpose(image)
    return image if image.mode == "RGB" else image.convert("RGB")
