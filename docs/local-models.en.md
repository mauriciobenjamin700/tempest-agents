---
description: "Use to run models on this machine; contains VisionTextGenerator, VisionLocator (phrase to box), OnnxEmbedder (providers, threads) and choose_threshold for moderation."
---

# Local models

This page is about the models that run **on your hardware**, with no API and
no daemon: vision, embeddings on ONNX Runtime and moderation classifiers.
Each one needs an extra — see [Installation](installation.md).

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
