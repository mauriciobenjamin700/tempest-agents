---
description: "Use to run models on this machine; contains VisionTextGenerator, VisionLocator (phrase to box), OnnxEmbedder (providers, threads) and choose_threshold for moderation."
---

# Local models

This page is about the models that run **on your hardware**, with no API and
no daemon: vision, embeddings on ONNX Runtime and moderation classifiers.
Each one needs an extra — see [Installation](installation.md).

## Vision

`VisionTextGenerator` answers text about one or more images (extras `[vlm]`
and `[local]`):

```python
# docs-example: skip (downloads a 4.4 GB model)
from tempest_agents.genai import VisionTextGenerator

model = VisionTextGenerator("Qwen/Qwen2-VL-2B-Instruct")
content = [{"type": "image"}, {"type": "text", "text": "Describe the photo."}]
text = await model.chat([{"role": "user", "content": content}], images=["photo.jpg"])
```

An image can be a path, `bytes`, a `PIL.Image` or an `ndarray`. It reaches the
model in RGB and **the way a person sees it**: a phone photo usually stores
sideways pixels and keeps the rotation in EXIF, and that rotation is applied
first.

!!! tip "Does the model write with special tokens?"
    They are dropped from the text by default. A grounding model writes its
    boxes with them (`<box><350>...`), so the text comes back with no box at
    all. Pass `skip_special_tokens=False` to `generate` or `chat` to keep them.

## From a phrase to a box

`VisionLocator` asks where the thing a phrase describes is, and returns boxes
in pixels. The example swaps the model for an object with a ready answer — a
real one from `Qwen2-VL-2B-Instruct` about an 800×500 drawing:

```python
import asyncio
from typing import Any

from PIL import Image

from tempest_agents.genai import QWEN2_VL_BOXES, GenerationConfig, VisionLocator


class RecordedModel:
    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Any] | None = None,
        config: GenerationConfig | None = None,
        skip_special_tokens: bool = True,
    ) -> str:
        return (
            "<|object_ref_start|>the red circle<|object_ref_end|>"
            "<|box_start|>(637,222),(878,612)<|box_end|><|im_end|>"
        )


async def main() -> None:
    locator = VisionLocator(RecordedModel(), QWEN2_VL_BOXES)
    result = await locator.locate(Image.new("RGB", (800, 500)), "the red circle")
    box = result.boxes[0]
    print(round(box.x1), round(box.y1), round(box.x2), round(box.y2))  # 510 111 702 306
    print(result.width, result.height)  # 800 500


asyncio.run(main())
```

The circle was drawn from `520,120` to `700,300`. With the real model only the
first line of `main` changes:

```python
# docs-example: skip (downloads a 4.4 GB model)
model = VisionTextGenerator("Qwen/Qwen2-VL-2B-Instruct")
locator = VisionLocator(model, QWEN2_VL_BOXES)
```

`BoxFormat` holds both the **question** and the **answer format**, because one
does not work without the other: asked for "the bounding box of the red
circle" in plain English, the same model replied with a sentence and no box.

| Format | Model | Checked |
| --- | --- | --- |
| `QWEN2_VL_BOXES` | Qwen2-VL family | end to end, with `Qwen/Qwen2-VL-2B-Instruct` on `transformers` 5 (4.5 GB of VRAM) |
| `LOCATE_ANYTHING_BOXES` | `nvidia/LocateAnything-3B` | the parser only, on answers from the project's own worker; **non-commercial** weights |

For another model, build a `BoxFormat` with the question, the markers, the
expression for the corners and the scale.

!!! warning "A box does not prove the object exists"
    Some models put a box in every image. We measured LocateAnything-3B,
    untrained, on photos of a specialised domain: it gave a box in **18 of
    18** photos without the object, and found 29 of 84 where there was one
    (IoU ≥ 0.5). A small detector trained on the domain found 81 of 84 and got
    none of the 18 wrong. Test with images **without** the object before you
    rely on it.

!!! info "There is no per-box confidence"
    The model does not report one, so the result has no such field and there
    is no threshold to tune.

The three outcomes are distinct:

- **Found:** `result.boxes` has the boxes, in the order the model wrote them.
- **No box written:** `result.boxes` is `[]`. Read `result.answer` to tell "not
  in the image" from a model that answered in prose.
- **Unreadable box** (cut off, off the scale): `GroundingFormatError`, with the
  answer in `error.answer`.

## Embeddings on ONNX Runtime

`OnnxEmbedder` computes embeddings without `torch` (extra `[onnx]`):

```python
# docs-example: skip (needs an exported model.onnx)
from tempest_agents.genai import OnnxEmbedder

embedder = OnnxEmbedder(
    "model.onnx",
    tokenizer="sentence-transformers/all-MiniLM-L6-v2",
    normalize=True,
    providers=["CUDAExecutionProvider"],
)
vectors = await embedder.embed(["hello", "world"])
print(embedder.active_providers)
```

### The provider you ask for is the provider you get

ONNX Runtime **does not raise** when it cannot load a provider: it builds the
session with the next one, and the service runs on the CPU believing it is on
the GPU. `OnnxEmbedder` checks what the session got and raises `RuntimeError`
when one you asked for is missing.

- `active_providers` is what the session got; `providers`, what you asked for.
- `allow_provider_fallback=True` accepts the fallback and only logs a warning.
- `providers=None` (the default) uses the CPU and checks nothing.

!!! warning "`get_available_providers()` does not answer that question"
    It lists what the package was **compiled** with, not what this machine
    loads. A provider can be listed without its native library installed.

### Threads

`intra_op_threads` caps the threads of each operation; `inter_op_threads`, how
many operations run at the same time (above `1`, the session switches to
parallel mode). Without them, ONNX Runtime's default applies.

More threads is not always faster. In a cascade of two **vision** models we
measured on the CPU:

| Threads per session | Latency |
| --- | --- |
| 1 | 68.9 ms |
| 2 | 41.8 ms |
| 4 | 26.9 ms |
| 8 | 55.6 ms |
| 12 | 124.7 ms |

The best value depends on the model and the machine, and we did not measure a
text embedder. Measure on the target, above all in a container with a CPU
quota or with several models in one process.

## Calibrating moderation

`ClassifierModerator` (extra `[local]`) flags a text when a label's score
reaches `threshold`, `0.5` by default. A good cut for one kind of text can be a
bad one for another. To choose yours:

1. Gather texts **from your domain** and mark which should be flagged.
2. Run `check` on each and keep `result.scores["toxic"]`. `scores` has every
   label, including the ones under the threshold.
3. Hand the scores and the marks to `choose_threshold`.

```python
from tempest_agents.genai import choose_threshold

scores = [0.91, 0.62, 0.44, 0.38, 0.41, 0.12, 0.05]
should_flag = [True, True, True, True, False, False, False]

choice = choose_threshold(scores, should_flag, target_sensitivity=0.75)
print(choice.threshold)  # 0.44
print(choice.sensitivity, choice.specificity)  # 0.75 1.0
print(choice.positives, choice.negatives)  # 4 3
```

It returns the **highest** cut that still flags the requested fraction of the
positives: here, 3 of 4. Use it as
`ClassifierModerator(..., threshold=choice.threshold)`.

!!! warning "A few examples estimate, they do not guarantee"
    `sensitivity` and `specificity` describe **your examples**, not the texts to
    come. Even a cut that catches all `n` positives only supports "sensitivity
    of at least 0.90" with confidence `1 - 0.9ⁿ`: 5 positives give 41%; 90%
    takes 22.

## Recap

- `VisionTextGenerator` answers about images, already the right way up.
- `VisionLocator` turns a phrase into boxes in pixels; a box does not prove the
  object exists.
- `OnnxEmbedder` raises when the provider you asked for is not the one used.
- `choose_threshold` picks the cut from examples of your domain.
- Next step: [Providers](providers.md).
