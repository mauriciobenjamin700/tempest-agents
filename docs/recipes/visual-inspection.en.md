---
description: "Recipe: visual inspection with ort-vision-sdk — a detector with one yes/no question per label, a policy with review and the classifier as an agent tool."
---

# Visual inspection

Two common questions on a production line or a building site: **is that
thing in the image?** (a detector, one yes/no question per label) and
**which class does the part fall in?** (a classifier, one choice). Both come
from `ort-vision-sdk`, extra `[decision-vision]`; you load the model, and
`DetectionDecisionModel`/`VisionDecisionModel` turn its output into answers
the policy and the agent understand.

The ONNX models on this page are built inside the block, with a few nodes,
so the recipe runs without weights. They see nothing: the detector always
returns the same two boxes, and the classifier only looks at the mean color.
In your service, the path is your model's export.

## Detector: is there a person? a helmet?

```python
import asyncio
import io
import tempfile
from pathlib import Path

import numpy
import onnx
from onnx import TensorProto, helper, numpy_helper
from ort_vision_sdk import Detector
from PIL import Image

from tempest_agents.decisions import (
    DecisionPolicy,
    DecisionRequest,
    DetectionDecisionModel,
    DetectionQuestion,
    NoulAnswer,
    QuestionPolicy,
)

boxes = numpy.zeros((1, 6, 2), dtype=numpy.float32)
boxes[0, :, 0] = [100, 120, 80, 200, 0.91, 0.0]
boxes[0, :, 1] = [104, 40, 40, 30, 0.0, 0.18]
graph = helper.make_graph(
    [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
        helper.make_node("Mul", ["mean", "zero"], ["nothing"]),
        helper.make_node("Add", ["nothing", "boxes"], ["output0"]),
    ],
    "fixed_scene",
    [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
    [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 2])],
    [
        helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
        numpy_helper.from_array(boxes, "boxes"),
    ],
)
path = Path(tempfile.mkdtemp()) / "site.onnx"
onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)

photo = io.BytesIO()
Image.new("RGB", (320, 320), (90, 90, 90)).save(photo, format="PNG")


async def main() -> None:
    detector = Detector(path, labels=["person", "helmet"], max_detections=1000)
    model = DetectionDecisionModel(
        detector,
        questions={
            "person": DetectionQuestion(label="person", instructions="Is someone there?"),
            "helmet": DetectionQuestion(
                label="helmet", min_confidence=0.15, instructions="Is there a helmet?"
            ),
        },
    )
    request = DecisionRequest(state="", questions=model.questions, media=[photo.getvalue()])
    response = await model.decide(request)
    for name, answer in response.answers.items():
        assert isinstance(answer, NoulAnswer)
        print(name, round(answer.noul, 2))
    policy = DecisionPolicy(
        questions={"helmet": QuestionPolicy(noul_threshold=0.5, noul_review_band=0.35)}
    )
    for name, verdict in policy.apply(response, request).items():
        print(name, verdict.outcomes, verdict.review)


asyncio.run(main())
```

```text
person 0.91
helmet 0.18
person ['true'] False
helmet ['false'] True
```

- Each `DetectionQuestion` points at a detector label and has its own
  `min_confidence` (0.25 by default), which replaces the detector's
  `conf_threshold` for these calls. The helmet, at 0.18, only shows up
  because the question lowered the cut to 0.15; with the default the answer
  would be `0.0`.
- The answer is the **highest** confidence of the label in the image, or
  `0.0` when no detection reaches the cut.
- `noul_review_band=0.35` around 0.5 sends everything between 0.15 and 0.85
  to review: the helmet at 0.18 comes out `"false"`, but a person looks.

!!! warning "Dense scenes: `max_detections`"
    The `Detector` cuts at `max_detections` (300 by default) **before** the
    backend picks the asked label. In a scene with hundreds of objects the
    helmet can fall outside the cut and the answer comes out `0.0`, a false
    "no". That is why the block builds the `Detector` with
    `max_detections=1000`; set it for the density of your scenes. Measured
    with a graph of the same kind as the block's, returning 301 people at 0.9
    and one helmet at 0.6: with the default 300 the helmet answer came out
    `0.0`; with `max_detections=1000`, 0.6.

The image is **exactly one** item of `media` (zero or two images are
`DECISION_MEDIA`) and `state` is not read.

## The classifier as an agent tool

An inspection agent gets the photo of the part as a run **artifact** and
calls the tool with its name:

```python
import asyncio
import io
import json
import tempfile
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from ort_vision_sdk import Classifier
from PIL import Image

from tempest_agents.agents import Agent, AgentArtifact, AgentContext
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool
from tempest_agents.decisions import (
    DecisionPolicy,
    QuestionPolicy,
    VisionDecisionModel,
    decision_tool,
)

graph = helper.make_graph(
    [
        helper.make_node("GlobalAveragePool", ["images"], ["mean"]),
        helper.make_node("Flatten", ["mean"], ["probabilities_in"]),
        helper.make_node("Softmax", ["probabilities_in"], ["probabilities"], axis=1),
    ],
    "dominant_color",
    [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
    [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 3])],
)
path = Path(tempfile.mkdtemp()) / "paint.onnx"
onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)

photo = io.BytesIO()
Image.new("RGB", (64, 64), (200, 30, 30)).save(photo, format="PNG")

model = VisionDecisionModel(
    Classifier(path, labels=["red", "green", "blue"], apply_softmax=False),
    question="paint",
    instructions="Which paint color is on the part?",
)
tool = decision_tool(
    model,
    name="check_paint",
    description="Check the paint color of the part in an image artifact.",
    policy=DecisionPolicy(questions={"paint": QuestionPolicy(thresholds={"red": 0.8})}),
)


async def main() -> None:
    print(tool.parameters["required"])  # ['image']
    context = AgentContext()
    context.artifacts["part-17.png"] = AgentArtifact(
        name="part-17.png", media_type="image/png", data=photo.getvalue()
    )
    backend = ScriptedBackend(
        [
            replies_with_tool("check_paint", {"image": "part-17.png"}),
            replies("The part is red."),
        ]
    )
    run = await Agent(backend, tools=[tool]).run("Check part 17.", context=context)
    observation = json.loads(backend.messages_seen[1][-1]["content"])
    print(observation["paint"]["answer"]["choice"], observation["paint"]["verdict"])  # red {'outcomes': ['red'], 'review': False, 'flagged': []}
    print(run.output)  # The part is red.


asyncio.run(main())
```

- The tool argument is `image`, the artifact name — an image does not travel
  in a tool argument. A name that does not exist goes back to the LLM with
  the list of the artifacts that do.
- The questions are the model's (`model.questions`); the policy is checked
  against them at construction.

!!! note "A deviation from the original design"
    The design of this feature left vision out of `decision_tool` in the
    first version. It came in through this path, the name of an image
    artifact, because that is how an image reaches a decision model inside an
    agent.

## Before going to production

Measure the detector on your images with
[`evaluate_decisions`](../decisions.md#evaluation-measure-before-you-trust),
one yes/no question at a time (`question="helmet"`), and pick
`min_confidence`, `noul_threshold` and `noul_review_band` from the measured
calibration.

## Recap

- Detector: one yes/no question per label; the answer is the highest
  confidence above the question's `min_confidence`.
- A dense scene needs a larger `max_detections` on the `Detector`.
- Classifier: one choice over its labels, and in an agent the image comes in
  by artifact name.
