---
description: "Use para rodar modelos nesta máquina; contém VisionTextGenerator, VisionLocator (frase para caixa), OnnxEmbedder (providers, threads) e choose_threshold para a moderação."
---

# Modelos locais

Esta página é sobre os modelos que rodam **no seu hardware**, sem API nem
daemon: visão, embeddings em ONNX Runtime e classificadores de moderação.
Cada um pede um extra — veja [Instalação](installation.md).

## Visão

`VisionTextGenerator` responde texto sobre uma ou mais imagens (extras
`[vlm]` e `[local]`):

```python
# docs-example: skip (downloads a 4.4 GB model)
from tempest_agents.genai import VisionTextGenerator

model = VisionTextGenerator("Qwen/Qwen2-VL-2B-Instruct")
content = [{"type": "image"}, {"type": "text", "text": "Describe the photo."}]
text = await model.chat([{"role": "user", "content": content}], images=["photo.jpg"])
```

A imagem pode ser caminho, `bytes`, `PIL.Image` ou `ndarray`. Ela chega ao
modelo em RGB e **na orientação em que uma pessoa a vê**: foto de celular
costuma guardar os pixels deitados e a rotação no EXIF, e essa rotação é
aplicada antes.

!!! tip "O modelo escreve com tokens especiais?"
    Por padrão eles saem do texto. Modelo de localização escreve as caixas
    com eles (`<box><350>...`), então o texto volta sem caixa nenhuma. Passe
    `skip_special_tokens=False` em `generate` ou `chat` para mantê-los.

## Embeddings em ONNX Runtime

`OnnxEmbedder` gera embeddings sem `torch` (extra `[onnx]`):

```python
# docs-example: skip (needs an exported model.onnx)
from tempest_agents.genai import OnnxEmbedder

embedder = OnnxEmbedder(
    "model.onnx",
    tokenizer="sentence-transformers/all-MiniLM-L6-v2",
    normalize=True,
    providers=["CUDAExecutionProvider"],
)
vectors = await embedder.embed(["olá", "mundo"])
print(embedder.active_providers)
```

### O provider pedido é o provider usado

O ONNX Runtime **não levanta erro** quando não consegue carregar um provider:
ele monta a sessão com o próximo, e o serviço roda na CPU achando que está na
GPU. O `OnnxEmbedder` confere o que a sessão recebeu e levanta `RuntimeError`
se faltar algum que você pediu.

- `active_providers` mostra o que a sessão recebeu; `providers`, o que você
  pediu.
- `allow_provider_fallback=True` aceita a queda e só registra um aviso.
- `providers=None` (o padrão) usa a CPU e não confere nada.

!!! warning "`get_available_providers()` não responde essa pergunta"
    Ela lista o que foi **compilado** no pacote, não o que esta máquina
    carrega. Um provider pode aparecer ali sem a biblioteca nativa instalada.

### Threads

`intra_op_threads` limita as threads de cada operação; `inter_op_threads`,
quantas operações rodam ao mesmo tempo (acima de `1`, a sessão passa para o
modo paralelo). Sem eles, vale o padrão do ONNX Runtime.

Mais threads nem sempre é mais rápido. Em uma cascata de dois modelos **de
visão** que medimos na CPU:

| Threads por sessão | Latência |
| --- | --- |
| 1 | 68,9 ms |
| 2 | 41,8 ms |
| 4 | 26,9 ms |
| 8 | 55,6 ms |
| 12 | 124,7 ms |

O melhor valor depende do modelo e da máquina, e não medimos embedder de
texto. Meça no destino, principalmente em contêiner com cota de CPU ou com
vários modelos no mesmo processo.

## Calibrar a moderação

O `ClassifierModerator` (extra `[local]`) marca um texto quando o score de um
rótulo chega a `threshold`, que vale `0.5` por padrão. Um corte bom em um tipo
de texto pode ser ruim em outro. Para escolher o seu:

1. Junte textos **do seu domínio** e marque quais deveriam ser sinalizados.
2. Rode `check` em cada um e guarde `result.scores["toxic"]`. O `scores` traz
   todos os rótulos, inclusive os que ficaram abaixo do limiar.
3. Passe scores e marcações para `choose_threshold`.

```python
from tempest_agents.genai import choose_threshold

scores = [0.91, 0.62, 0.44, 0.38, 0.41, 0.12, 0.05]
should_flag = [True, True, True, True, False, False, False]

choice = choose_threshold(scores, should_flag, target_sensitivity=0.75)
print(choice.threshold)  # 0.44
print(choice.sensitivity, choice.specificity)  # 0.75 1.0
print(choice.positives, choice.negatives)  # 4 3
```

Ele devolve o **maior** corte que ainda sinaliza a fração pedida dos
positivos: aqui, 3 de 4. Use-o em
`ClassifierModerator(..., threshold=choice.threshold)`.

!!! warning "Poucos exemplos estimam, não garantem"
    `sensitivity` e `specificity` descrevem **os seus exemplos**, não os
    textos que virão. Mesmo um corte que pega todos os `n` positivos só
    sustenta "sensibilidade de pelo menos 0,90" com confiança `1 - 0,9ⁿ`: com
    5 positivos são 41%; para 90%, são precisos 22.
