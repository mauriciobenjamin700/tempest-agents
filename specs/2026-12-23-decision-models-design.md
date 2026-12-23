# Decision models no tempest-agents — design

Data: 2026-12-23. Repositório: `tempest-agents`. Versão-alvo: `0.4.0` (minor:
superfície nova, nada quebra).

## Intenção

Serviços Tempest precisam de **previsões e decisões com opções fechadas** —
"o estoque do item X vai cair ou subir?", "este ticket vai para qual equipe?",
"a peça na foto está boa ou com defeito?" — e de um **agente que explique o
resultado em linguagem humana** para quem usa o sistema. O número vem de um
modelo especializado; o texto vem do LLM, ancorado no que o modelo devolveu.

Quem treina e prepara os modelos é o time (notebook, pipeline próprio). O
`tempest-agents` **só adota e usa**: carrega o artefato pronto, decide,
explica e entrega ao agente. Depois, o projeto `tempest-ai`
(`~/projects/my/tools/tempest-ai`) vai centralizar os modelos e servi-los por
API; o backend HTTP deste design é a ponte para isso.

"Decision model" segue a definição corrente (CircleCI, "What are decision
models?", 2026-10-27): um modelo que recebe uma entrada, uma pergunta e um
conjunto fechado de opções e devolve uma escolha estruturada — sim/não com
probabilidade, categoria com probabilidades, ou nota numa escala —, sem gerar
texto livre.

## Três famílias, um contrato

| Família | Entrada | De onde vem o modelo | Como roda |
| --- | --- | --- | --- |
| Texto | texto ou JSON + perguntas | decision models do Hugging Face (tag `decision-model` / `system-one`: NVIDIA Nemotron-3.5-Decision, LiquidAI d1, vllm-sr Decision-2.0, FRIDA-Decisions, laya) | HTTP, transformers no processo, ou ONNX via adaptador |
| Tabular | features | sklearn / LightGBM / XGBoost treinado pelo time e exportado para ONNX | `ort-vision-sdk` (`OrtSession`) |
| Visão | imagem | modelos que o `ort-vision-sdk` já roda (`Classifier`, `Detector`) | `ort-vision-sdk` |

Todas implementam o mesmo `DecisionModel` e falam o mesmo formato de pedido e
resposta, copiado da convenção **system-one** que os cinco model cards
compartilham (lidos em 2026-12-23; nenhum publica especificação formal):

```json
{"state": "I was charged twice for my subscription.",
 "questions": {
   "route":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "...", "technical": "...", "general": "..."}},
   "urgent":  {"type": "noul", "instructions": "Is it urgent?"},
   "severity":{"type": "score", "instructions": "How severe?", "criteria": ["low", "medium", "high"]}}}
```

```json
{"answers": {
   "route":   {"choice": "billing", "confidence": 0.96,
               "probabilities": {"billing": 0.96, "technical": 0.01, "general": 0.03}},
   "urgent":  {"noul": 0.12},
   "severity":{"score": 1, "confidence": 0.7, "probabilities": [0.2, 0.7, 0.1],
               "legend": ["low", "medium", "high"]}},
 "usage": {"input_tokens": 14, "output_tokens": 0}}
```

Copiar o formato do fio tem três efeitos: o backend HTTP fala com vLLM,
SGLang, `transformers serve` e, no futuro, com o `tempest-ai` sem tradução; o
adaptador de "juiz" no processo aceita os pacotes dos próprios modelos; e o
tabular e a visão viram só mais um produtor de `answers`.

## Objetivos

1. Contrato `DecisionModel` + tipos de pergunta e resposta (Pydantic), com
   serialização idêntica ao fio system-one.
2. Três backends de texto, cada um num extra que o usuário escolhe.
3. Backend tabular sobre ONNX, com manifesto e explicação por feature.
4. Backend de visão sobre o `ort-vision-sdk`.
5. Política de decisão: limiar por opção, custo assimétrico e saída "revisão"
   para o ambíguo.
6. Avaliação num conjunto rotulado (acurácia, matriz de confusão, calibração).
7. Entrega ao agente: como ferramenta (`AgentTool`) e como pipeline fixo
   (decide → explica → LLM redige).
8. Receitas executáveis: estoque (regressão logística e boosting), triagem de
   tickets por texto, inspeção visual.

## Não-objetivos

- Treinar modelos ou exportá-los para ONNX. A receita mostra o treino e o
  export como passo do time; o SDK já tem `export_sklearn_to_onnx` /
  `verify_sklearn_onnx` em `tempest_fastapi_sdk.modelops`, e a doc aponta para
  lá.
- Servir modelos por HTTP (é papel do `tempest-ai`, depois).
- Escolher o próximo passo do agente dentro do loop (`Agent`) por decision
  model. O contrato permite; a integração no loop fica para uma versão
  seguinte.
- Re-exportar a superfície no `tempest-fastapi-sdk` (passo posterior, segue a
  regra de re-export dos mesmos objetos).
- Unificar com o `OnnxPredictor` do SDK.

## Anti-objetivos (falharia mesmo funcionando)

- **Carregar pickle/joblib.** Qualquer caminho que desserialize pickle é
  recusado. Tabular é ONNX; texto no processo é código remoto **fixado por
  commit**.
- **Agente que inventa o motivo.** O LLM só explica com números que recebeu;
  sem explicação calculada, o prompt diz que não há motivo disponível.
- **Confiança apresentada como probabilidade de acerto.** NVIDIA e laya dizem
  nos cards que a confiança não é calibrada; a doc repete isso e manda
  calibrar com `evaluate_decisions` / `choose_threshold` nos dados do
  consumidor.
- **Afirmação de doc deduzida.** Toda frase sobre comportamento (custo da
  explicação, latência, formato do fio) sai de teste ou comando que rodou.

## Restrições do repositório

- Sem import de framework (FastAPI, Starlette, SQLAlchemy, Alembic) — guard
  existente.
- Subpacote novo com `__init__` preguiçoso (`_LAZY_ATTRIBUTES`) e re-export
  duplo (`from x import Y as Y` + `__all__`); toda dependência opcional
  importada dentro da função que a usa.
- Erros saem por `tempest_agents.errors.make_error`, com categorias do
  `tempest_common.errors`.
- Tipos públicos sem `Any` pelado; `JsonValue` para estado JSON.
- Docs bilíngues (`docs/decisions.md` + `.en.md`), nos dois `nav:`, exemplos
  executados pelo `test_docs_examples_guard`.
- Nenhum arquivo acima de 1000 linhas (`test_file_size_guard`).
- Dependência nova só com o que ela restringe medido em `requires-dist`.
  `ort-vision-sdk` 0.12.0: `numpy>=1.24`, `onnxruntime>=1.17`, `pillow>=10`,
  sem teto — aceito pelo usuário.

## Abordagens consideradas

**Runtime do tabular.**
A. ONNX como formato único — **escolhida**: carregar não executa código,
runtime leve, encaixa no `ort-vision-sdk`; custo: o "porquê" exato não sai do
arquivo, então a explicação é por comparação com valor típico.
B. Formatos nativos (skops, LightGBM `.txt`, XGBoost `.json`) com explicação
exata (coeficientes, `pred_contrib`) — rejeitada pelo usuário: dependências
pesadas e versão de treino casada com a do serviço.
C. Só o contrato — rejeitada: empurra carregamento seguro e explicação para
cada serviço.

**Runtime do texto.** Ollama/GGUF não serve: os decision models leem a
resposta de uma cabeça própria, não geram tokens. O usuário escolheu **os
três caminhos**, cada um num extra:
1. Cliente HTTP para `/v1/systemone` (vLLM, SGLang, `transformers serve`,
   futuro `tempest-ai`) — leve, sem código remoto no processo.
2. transformers no processo (`trust_remote_code`) — sem infraestrutura,
   pesado; revisão fixada por hash obrigatória.
3. ONNX no processo — hoje só o FRIDA-Decisions publica ONNX (`OnnxJudge`,
   russo/inglês), num pacote fora do PyPI; entra por adaptador, sem depender
   dele.

## Desenho

### Pacote e extras

Subpacote `tempest_agents.decisions`. Extras (nomes sem prefixo `genai-`,
regra do repo):

| Extra | Traz | Para |
| --- | --- | --- |
| *(base)* | nada novo | contrato, tipos, política, avaliação, adaptador de juiz, ferramenta e pipeline de explicação |
| `[decision-http]` | `httpx` | `SystemOneHTTPDecisionModel` |
| `[decision-local]` | `transformers`, `torch`, `huggingface-hub` (pisos medidos na hora) | `TransformersDecisionModel` |
| `[decision-tabular]` | `ort-vision-sdk`, `onnx` | `TabularDecisionModel`, `write_decision_manifest` |
| `[decision-vision]` | `ort-vision-sdk` | `VisionDecisionModel`, `DetectionDecisionModel` |

O caminho 3 (ONNX de texto) não tem extra: é o adaptador de juiz da base
recebendo o `OnnxJudge` que o usuário instalou.

### Tipos (`tempest_agents.decisions.schemas`)

Perguntas, discriminadas por `type`:

- `ChoiceQuestion(instructions: str, criteria: dict[str, str] | list[str], multiple: bool = False)`
- `NoulQuestion(instructions: str, criteria: NoulCriteria | None = None)` — `{"true": ..., "false": ...}`
- `ScoreQuestion(instructions: str, criteria: list[str])` — níveis em ordem, 2 a 10
- `NumberQuestion(instructions: str, unit: str | None = None)` — regressão tabular e o `number` do d1

Pedido: `DecisionRequest(state: str | dict[str, JsonValue], questions: dict[str, Question], media: list[ImageSource] = Field(default_factory=list))`.

**Mídia no fio (decisão do builder-check):** no tipo Python, `media` aceita o
`ImageSource` do repo. Ao serializar para o fio, cada item vira
`{"type": "image", "url": "data:<mime>;base64,..."}` (o MIME vem do sniff do
`tempest-common`). Nenhum card mostra mídia pelo HTTP, então esse formato é
**nosso** — é o que o `tempest-ai` vai aceitar — e a doc diz que um servidor
de terceiro pode não aceitá-lo. Sem mídia, o campo some do JSON
(`exclude_none`/lista vazia omitida) e o pedido fica idêntico ao dos cards.

Respostas:

- `ChoiceAnswer(choice: str | None, choices: list[str] = [], probabilities: dict[str, float], confidence: float | None)`
- `NoulAnswer(noul: float)` — P(sim)
- `ScoreAnswer(score: int, probabilities: list[float], confidence: float | None, legend: list[str])`
- `NumberAnswer(number: float, interval: tuple[float, float] | None)`

Toda resposta aceita `explanation: DecisionExplanation | None` (só o tabular
preenche). `DecisionResponse(answers: dict[str, Answer], usage: DecisionUsage | None, model: str | None)`.

`model_dump(mode="json", exclude_none=True)` de pedido e resposta tem de
produzir o JSON system-one acima — teste de ida e volta contra os exemplos dos
cards.

### Contrato

```python
class DecisionModel(Protocol):
    async def decide(self, request: DecisionRequest, /) -> DecisionResponse: ...
```

Erros: pergunta de tipo que o backend não suporta → `make_error` de categoria
de validação (422 no SDK), nunca resposta silenciosa; falha do backend →
categoria de integração.

### Backend 1 — HTTP (`SystemOneHTTPDecisionModel`)

`SystemOneHTTPDecisionModel(base_url: str, *, model: str | None = None, path: str = "/v1/systemone", api_key: str | None = None, timeout: float = 30.0, client: httpx.AsyncClient | None = None)`.

POST do pedido serializado (mais `model` no topo quando dado), lê `answers`
e `usage` (opcional — ausente vira `None`). **Contrato de referência:** os
exemplos de `POST /v1/systemone` do card da NVIDIA Nemotron-3.5-Decision
(transformers serve / vLLM / SGLang). Não há servidor rodando aqui para
capturar uma troca real com erro; por isso a doc **não** afirma
compatibilidade medida com vLLM/SGLang — diz "segue o formato dos cards", e o
teste com `MockTransport` fixa esse formato. Erro: status != 2xx vira erro de
integração com o corpo truncado e redigido, sem depender da forma do corpo.
`api_key` vai em `Authorization: Bearer`. Usa o `HTTPClient` do
`tempest-common` se ele cobrir retry/breaker; sem retry em POST que não é
idempotente não se aplica aqui (decidir é leitura), então retry de leitura é
permitido. É o caminho para o `tempest-ai`.

### Backend 2 — transformers no processo (`TransformersDecisionModel`)

`TransformersDecisionModel.from_pretrained(repo_id: str, *, revision: str, device: str = "cpu", dtype: str | None = None)`.

- `auto_map` que aponte para **outro repositório** (`outro/repo--modulo.py`)
  é **recusado**: o hash fixa só o repositório do modelo, e código de outro
  repo rodaria sem pino. A checagem lê o `config.json` daquela revisão antes
  de instanciar.
- `revision` é **obrigatório e tem de ser um hash de commit de 40 hex**;
  nome de branch ou tag é recusado antes de baixar. `trust_remote_code=True`
  só com revisão fixada — o código executado é exatamente o daquele commit.
- Chama `model.system_one(state=..., questions=..., media=...)` em
  `asyncio.to_thread`, um por vez por instância (lock), como os outros
  backends locais do repo.
- Doc diz quais modelos foram exercitados de verdade. Esta máquina baixa e
  roda: `vllm-sr/Decision-2.0-Kai-0.6B` (~1,2 GB, torch já está no lock de
  dev) roda num teste opt-in fora da suíte padrão, e o resultado medido entra
  na doc. Modelo que não rodou é citado como "não exercitado".

### Caminho 3 — adaptador de juiz (`JudgeDecisionModel`)

`JudgeDecisionModel(judge: SystemOneJudge)`, onde `SystemOneJudge` é um
`Protocol` com `system_one(self, state, questions, /, ...)` **ou**
`judge(self, request, /)` (forma do FRIDA). Cobre o `OnnxJudge` do FRIDA, o
`laya`, ou um modelo que o usuário já carregou. Roda em `asyncio.to_thread`.
Não importa nenhum pacote de terceiro.

### Backend tabular (`TabularDecisionModel`)

O time entrega **`.onnx` + manifesto**. O manifesto vai **dentro do ONNX**
(chave de metadado `tempest.decision.manifest`, JSON) gravado por
`write_decision_manifest(onnx_path, manifest)`, **ou** num JSON ao lado
(`model.decision.json`). Se os dois existirem e divergirem, recusa.

`TabularManifest` (com `schema_version: int = 1`):

- `task: "classification" | "regression"`
- `question: str` — nome da pergunta que o modelo responde (ex. `"stock_trend"`) e `instructions` (texto para o agente)
- `features: list[FeatureSpec]` — `name`, `type` (`number`, `integer`, `boolean`, `category`), `description`, `unit`, `categories` (para `category`), `typical` (valor típico, opcional), `minimum`/`maximum` (opcionais)
- `labels: list[str]` (classificação, na ordem das classes do modelo) ou `unit` (regressão)
- `input_layout: "matrix" | "columns"` — uma entrada `float32 [n, k]` na ordem das features, ou uma entrada ONNX por feature (o que o `skl2onnx` produz com `ColumnTransformer`)
- `outputs` — nomes das saídas de rótulo/probabilidade/valor, quando não forem os padrões do `skl2onnx`
- `model_sha256` — conferido contra o arquivo **antes** de abrir a sessão

`TabularDecisionModel.load(onnx_path, *, manifest_path: Path | None = None, providers: list[ProviderSpec] | None = None)` abre via `ort_vision_sdk.OrtSession`.

- Entrada: `request.state` é um `dict` de features validado pelo schema
  gerado do manifesto (tipo, categoria conhecida, limites). Atalho:
  `await model.predict(features)`.
- Classificação → `ChoiceAnswer` com as probabilidades por rótulo (ZipMap
  desligado ou tratado). Regressão → `NumberAnswer`.
- **Explicação** (`DecisionExplanation`), quando as features têm `typical`:
  para cada feature, roda o modelo de novo com ela no valor típico e registra
  a previsão resultante e a diferença (pontos percentuais na classe escolhida,
  ou unidades na regressão), ordenado por magnitude. Custo: `k + 1`
  inferências, feitas num único lote de `k + 1` linhas. É **aproximada** (não
  é SHAP, ignora interação) e a doc diz isso com essas palavras. Sem
  `typical`, `explanation` vem `None` e o motivo fica explícito.
- `max_rows`/limite de lote para não virar vetor de memória.

### Backend de visão

- `VisionDecisionModel(classifier: ort_vision_sdk.Classifier, *, question: str, instructions: str)` → `ChoiceAnswer` com os rótulos do classificador (a partir de `ClassificationResult.probabilities`).
- `DetectionDecisionModel(detector: ort_vision_sdk.Detector, *, questions: dict[str, DetectionQuestion])` — cada pergunta `noul` do tipo "há `<label>`?" com `min_confidence`; resposta = maior confiança daquele rótulo (`0.0` se nenhum).
- Imagem vem em `request.media` (`ImageSource` que o repo já aceita).

### Política (`DecisionPolicy`)

Por pergunta, aplicada sobre a resposta de qualquer backend:

- `thresholds: dict[str, float]` — mínimo para aceitar uma opção;
- `flag_at: dict[str, float]` — custo assimétrico: sinaliza a opção se a
  probabilidade passar desse valor **mesmo sem ser a maior** (ex. segurança a
  0,2);
- `review_margin: float` — se a diferença entre as duas maiores for menor,
  vai para revisão;
- `noul_threshold` e faixa de revisão para sim/não.

Saída: `Verdict(question, outcomes: list[str], review: bool, flagged: list[str], answer)`
— `outcomes` é lista para cobrir `choice` com `multiple=True`; nas demais tem
zero ou um item. `score` aceita `thresholds` por nível como `choice`.
`number` (regressão) não tem limiar na v1: a política só marca revisão quando
o valor sai de `minimum`/`maximum` declarados ou quando o `interval` é mais
largo que `max_interval_width`.
`review=True` é o caminho para humano. Os limiares podem vir de
`choose_threshold` (já existe em `tempest_agents.genai.calibration`).

### Avaliação (`evaluate_decisions`)

`await evaluate_decisions(model, examples: Sequence[LabeledDecision], *, question: str)`
→ resultado por tipo de pergunta:
- `choice`/`noul`: `accuracy`, `confusion`, precisão/recall por opção,
  `calibration_bins`, `expected_calibration_error`, `n`;
- `score`: tudo acima mais `within_one_accuracy` e `mean_absolute_level_error`
  (é ordinal: errar por um nível não é igual a errar por três);
- `number`: `mae`, `rmse`, `interval_coverage` (quando houver intervalo), `n`.
Para o consumidor medir no próprio dado antes de confiar — e para virar teste
de regressão local quando trocar modelo ou pergunta.

### Entrega ao agente

1. **Ferramenta**: `decision_tool(model, *, name, description, questions: dict[str, Question] | None = None, policy=None) -> AgentTool`.
   - As perguntas são fixadas **na construção** da ferramenta (o LLM só manda
     o estado); uma ferramenta pode fazer várias perguntas.
   - tabular: `questions` é omitido — vem do manifesto; `parameters` = JSON
     Schema gerado das features;
   - texto: `questions` obrigatório; `parameters` = `{"state": {"type": "string"}}`;
   - visão: não vira ferramenta de LLM na v1 (a imagem não passa pelo
     argumento da ferramenta) — usa o pipeline.
   - Resultado devolvido ao LLM: JSON com resposta, veredito e explicação.
2. **Pipeline fixo**: `explain_decision(generator: ChatBackend, request, response, *, verdicts=None, audience: str = ..., language: str = "pt-BR") -> str`.
   Monta um prompt só com os números (resposta, probabilidades, veredito,
   explicação com nomes, descrições e unidades das features), instrui a não
   citar causa fora da lista e a dizer "revisão humana" quando o veredito
   mandar. Usa o `ChatBackend` existente.

### Integração futura com `tempest-ai`

O `tempest-ai` já serve capacidades por fio padrão com engines `local` /
`ollama` / `disabled`. Ele ganharia uma rota compatível com `/v1/systemone`
(texto, e tabular/visão por `model` registrado), e o backend consome com
`SystemOneHTTPDecisionModel(base_url=".../api/decision", model=...)`. Nada
neste design depende disso existir.

## Testes

- Ida e volta do fio contra os JSONs de exemplo.
- Tabular: modelos minúsculos construídos no teste (regressão logística e
  árvore/boosting do sklearn, `skl2onnx` em dependência de dev), layouts
  `matrix` e `columns`, manifesto embutido e ao lado, SHA errado recusado,
  divergência recusada, explicação conferida contra recomputação manual.
- HTTP: `httpx.MockTransport` (status, auth, payload).
- Juiz: objetos falsos nas duas formas (`system_one` e `judge`).
- transformers: revisão não-hash recusada sem rede; carga real só em teste
  opt-in marcado.
- Visão: `Classifier`/`Detector` com backend falso (`backend=` do
  `ort-vision-sdk`).
- Política e avaliação: casos de borda (empate, flag abaixo do topo, sem
  exemplos de uma classe).
- Ferramenta + pipeline com o `ScriptedBackend` de `agents.testing`.

## Documentação

Página `docs/decisions.md` + `.en.md`, estilo tutorial: o que é um decision
model → texto por HTTP → tabular de estoque (treino + export na receita, carga
e explicação aqui) → visão → política e revisão → avaliar no seu dado →
entregar ao agente. Receitas: estoque com regressão logística, demanda com
boosting (regressão), triagem de tickets, inspeção visual. CHANGELOG `0.4.0`,
`SHIPPED.md`, README com os extras novos.

## Deixado para quem constrói

- Nomes internos de módulo dentro de `decisions/`.
- Pisos exatos das dependências dos extras (medidos na hora, no piso e no lock).
- Se o `HTTPClient` do `tempest-common` serve ao backend HTTP ou se usa
  `httpx` direto.
- Formato exato de `DecisionUsage` além de `input_tokens`/`output_tokens`.
