---
description: "Receita: inspeção visual com ort-vision-sdk — detector com uma pergunta sim/não por rótulo, política com revisão e o classificador como ferramenta do agente."
---

# Inspeção visual

Duas perguntas comuns numa linha de produção ou numa obra: **tem tal coisa na
imagem?** (detector, uma pergunta sim/não por rótulo) e **em qual classe a
peça cai?** (classificador, uma escolha). Os dois vêm do `ort-vision-sdk`,
extra `[decision-vision]`; você carrega o modelo, e
`DetectionDecisionModel`/`VisionDecisionModel` transformam a saída em
respostas que a política e o agente entendem.

Os modelos ONNX desta página são montados no próprio bloco, com poucos nós,
para a receita rodar sem pesos. Eles não enxergam nada: o detector devolve
sempre as mesmas duas caixas, e o classificador só olha a cor média. No seu
serviço, o caminho é a exportação do seu modelo.

## Detector: tem pessoa? tem capacete?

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

- Cada `DetectionQuestion` aponta um rótulo do detector e tem o próprio
  `min_confidence` (0,25 por padrão), que substitui o `conf_threshold` do
  detector nessas chamadas. O capacete, com 0,18, só aparece porque a
  pergunta baixou o corte para 0,15; com o padrão a resposta seria `0.0`.
- A resposta é a **maior** confiança do rótulo na imagem, ou `0.0` quando
  nenhuma detecção alcança o corte.
- `noul_review_band=0.35` em volta de 0,5 manda para revisão tudo entre 0,15
  e 0,85: o capacete em 0,18 sai `"false"`, mas uma pessoa olha.

!!! warning "Cena cheia: `max_detections`"
    O `Detector` corta em `max_detections` (300 por padrão) **antes** de o
    backend separar o rótulo perguntado. Numa cena com centenas de objetos o
    capacete pode ficar fora do corte e a resposta sair `0.0`, um "não" falso.
    Por isso o bloco constrói o `Detector` com `max_detections=1000`; ajuste
    para a densidade das suas cenas. Medido com um grafo do mesmo tipo do
    bloco, que devolve 301 pessoas a 0,9 e um capacete a 0,6: com o padrão de
    300 a resposta do capacete saiu `0.0`; com `max_detections=1000`, 0,6.

A imagem é **exatamente um** item de `media` (zero ou duas imagens são
`DECISION_MEDIA`) e o `state` não é lido.

## Classificador como ferramenta do agente

Um agente de inspeção recebe a foto da peça como **artefato** do run e chama
a ferramenta pelo nome dele:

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

- O argumento da ferramenta é `image`, o nome do artefato — uma imagem não
  viaja num argumento de ferramenta. Nome que não existe volta para o LLM
  com a lista dos artefatos que existem.
- As perguntas são as do modelo (`model.questions`); a política é conferida
  contra elas na construção.

!!! note "Desvio do desenho original"
    O desenho desta feature deixava visão fora do `decision_tool` na primeira
    versão. Ela entrou por este caminho, o nome de um artefato de imagem,
    porque é como uma imagem chega a um modelo de decisão dentro de um agente.

## Antes de ligar em produção

Meça o detector nas suas imagens com
[`evaluate_decisions`](../decisions.md#avaliacao-meca-antes-de-confiar), uma
pergunta sim/não por vez (`question="helmet"`), e escolha `min_confidence`,
`noul_threshold` e `noul_review_band` a partir da calibração medida.

## Recapitulando

- Detector: uma pergunta sim/não por rótulo, resposta é a maior confiança
  acima do `min_confidence` da pergunta.
- Cena densa pede `max_detections` maior no `Detector`.
- Classificador: uma escolha sobre os rótulos dele, e no agente a imagem
  entra pelo nome do artefato.
