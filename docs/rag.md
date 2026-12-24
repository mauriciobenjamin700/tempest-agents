---
description: "Use para responder com base no seu próprio conteúdo; contém chunk_text, Retriever, reindexação por fonte, busca híbrida, RAG como ferramenta de agente e chat com memória."
---

# RAG

**RAG** (*retrieval-augmented generation*) é dar ao modelo, junto da
pergunta, os trechos do **seu** conteúdo que respondem a ela. O modelo deixa
de inventar e passa a citar.

O caminho tem três peças:

1. **Fatiar** o texto em pedaços (`chunk_text`).
2. **Indexar**: transformar cada pedaço num vetor (um *embedder*) e guardar
   num *vector store*.
3. **Buscar**: vetorizar a pergunta e trazer os pedaços mais próximos.

O `Retriever` junta as três. Tudo isto importa da base, sem extra:

```python
from tempest_agents.genai.rag import InMemoryVectorStore, Retriever, chunk_text
```

## Um embedder para os exemplos

Em produção o embedder é um modelo (`OllamaEmbedder("nomic-embed-text")`,
`OpenAICompatEmbedder`, `Embedder` com o extra `[local]`). Para os exemplos
rodarem sem modelo, eles usam um embedder escrito à mão que conta palavras de
um vocabulário fixo. Qualquer classe com o método
`async def embed(self, texts: str | list[str], *, batch_size: int = 32) -> list[list[float]]`
serve (é o `Protocol` `SupportsEmbed`).

## Indexar e buscar

```python
import asyncio

from tempest_agents.genai.rag import Chunk, InMemoryVectorStore, Retriever, chunk_text

VOCABULARY: list[str] = ["pix", "boleto", "cartão", "reembolso", "prazo", "taxa"]


class KeywordEmbedder:
    async def embed(
        self, texts: str | list[str], *, batch_size: int = 32
    ) -> list[list[float]]:
        items = [texts] if isinstance(texts, str) else texts
        return [
            [float(text.lower().count(word)) + 0.01 for word in VOCABULARY]
            for text in items
        ]


DOCUMENTS: dict[str, str] = {
    "pix.md": "O PIX cai na hora e não tem taxa para pessoa física.",
    "boleto.md": "O boleto compensa em até três dias úteis.",
    "cartao.md": "O reembolso do cartão leva até duas faturas para aparecer.",
}


async def main() -> None:
    store = InMemoryVectorStore()
    retriever = Retriever(KeywordEmbedder(), store)
    chunks: list[Chunk] = [
        chunk
        for source, text in DOCUMENTS.items()
        for chunk in chunk_text(text, source=source)
    ]
    print(await retriever.index(chunks))  # 3

    best = await retriever.search("Quanto demora o reembolso no cartão?", top_k=1)
    print(best[0].source)  # cartao.md

    await retriever.index(chunk_text("O PIX agora cobra taxa de 1%.", source="pix.md"))
    print(len(store))  # 3
    hits = await retriever.search("taxa do pix", top_k=1)
    print(hits[0].text)  # O PIX agora cobra taxa de 1%.

    print(await retriever.retrieve("taxa do pix", top_k=1))


asyncio.run(main())
```

O último `print` mostra o bloco pronto para o prompt:

```text
Question: taxa do pix

Below are 1 sources retrieved to answer this question. Each is delimited by `---`. Use them as ground truth; cite the source when relevant.

---
[1] pix.md
O PIX agora cobra taxa de 1%.

---
```

Pedaço por pedaço:

- **`chunk_text(texto, source=...)`** devolve `Chunk`s de até `max_chars`
  caracteres (padrão `2000`), com `overlap` (padrão `200`) entre vizinhos
  para um fato na fronteira ficar inteiro em pelo menos um pedaço. O
  `source` vai junto em cada pedaço — é o que a resposta cita.
- **`retriever.index(chunks)`** vetoriza e guarda; devolve quantos pedaços
  indexou.
- **`retriever.search(pergunta, top_k=...)`** devolve os `Chunk`s mais
  próximos, cada um com `score` preenchido.
- **`retriever.retrieve(pergunta)`** faz a busca e já monta o bloco de
  contexto.

!!! info "Reindexar uma fonte substitui a versão antiga"
    Indexar de novo o `pix.md` **trocou** o pedaço antigo: o store continuou
    com 3 pedaços, e a busca trouxe o texto novo. Todo store do pacote segue
    esse contrato — `add` apaga o que havia para as fontes do lote antes de
    gravar. Por isso indexe **todos** os pedaços de uma fonte numa chamada
    só.

## RAG como ferramenta do agente

`retrieve_tool` embrulha qualquer objeto com `retrieve` numa ferramenta. O
modelo decide quando buscar:

```python
import asyncio

from tempest_agents.agents import Agent, retrieve_tool
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool
from tempest_agents.genai.rag import InMemoryVectorStore, Retriever, chunk_text

VOCABULARY: list[str] = ["pix", "boleto", "taxa"]


class KeywordEmbedder:
    async def embed(
        self, texts: str | list[str], *, batch_size: int = 32
    ) -> list[list[float]]:
        items = [texts] if isinstance(texts, str) else texts
        return [
            [float(text.lower().count(word)) + 0.01 for word in VOCABULARY]
            for text in items
        ]


async def main() -> None:
    retriever = Retriever(KeywordEmbedder(), InMemoryVectorStore())
    await retriever.index(chunk_text("O PIX não tem taxa.", source="pix.md"))

    backend = ScriptedBackend(
        [
            replies_with_tool("search_documents", {"query": "taxa do pix"}),
            replies("O PIX não tem taxa (fonte: pix.md)."),
        ]
    )
    agent = Agent(backend, tools=[retrieve_tool(retriever, top_k=3)])
    run = await agent.run("O PIX tem taxa?")

    print(run.output)  # O PIX não tem taxa (fonte: pix.md).
    observation = backend.messages_seen[1][-1]
    print(observation["role"], "[1] pix.md" in observation["content"])  # tool True


asyncio.run(main())
```

A observação que o modelo leu (`messages_seen[1][-1]`) é o bloco de
contexto do `retrieve`, com a fonte numerada.

## Busca híbrida

Busca por vetor acha **sentido**; busca por palavra (BM25) acha **termo
exato** — um código de rastreio, um número de nota. `HybridRetriever` faz as
duas e funde os rankings (*Reciprocal Rank Fusion*). Precisa do extra
`[rag]` (`rank-bm25`):

```python
import asyncio

from tempest_agents.genai.rag import HybridRetriever, InMemoryVectorStore, chunk_text

VOCABULARY: list[str] = ["pix", "taxa", "frete"]


class KeywordEmbedder:
    async def embed(
        self, texts: str | list[str], *, batch_size: int = 32
    ) -> list[list[float]]:
        items = [texts] if isinstance(texts, str) else texts
        return [
            [float(text.lower().count(word)) + 0.01 for word in VOCABULARY]
            for text in items
        ]


async def main() -> None:
    retriever = HybridRetriever(KeywordEmbedder(), InMemoryVectorStore())
    await retriever.index(
        [
            *chunk_text("O PIX cai na hora e não tem taxa.", source="pix.md"),
            *chunk_text("O código de rastreio XJ-2041 vale por 30 dias.", source="frete.md"),
        ]
    )
    hits = await retriever.search("XJ-2041", top_k=1)
    print(hits[0].source)  # frete.md
    print("[1] frete.md" in await retriever.retrieve("XJ-2041", top_k=1))  # True


asyncio.run(main())
```

O `HybridRetriever` tem o mesmo `index`/`search`/`retrieve` do `Retriever`,
então também serve no `retrieve_tool`.

## Outros stores

`VectorStore` é um `Protocol` de dois métodos:

- `async def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None`
- `async def search(self, vector: list[float], *, top_k: int = 5) -> list[Chunk]`

| Store | Onde guarda | Quando |
| --- | --- | --- |
| `InMemoryVectorStore` | memória do processo, varredura linear | testes, protótipo, até alguns milhares de pedaços |
| `ChromaVectorStore` | ChromaDB (extra `[chroma]`), efêmero ou em disco com `persist_directory=` | serviço sem Postgres |
| o seu | o seu banco | implemente os dois métodos — a [receita Django](recipes/django.md) faz um sobre o ORM |

Ao escrever o seu, siga o contrato do pacote: `add` **substitui** tudo o que
havia para as fontes do lote, e `search` devolve `[]` para `top_k <= 0`.

!!! note "E o `PgVectorStore`?"
    O store sobre pgvector usa SQLAlchemy, então ficou no
    `tempest-fastapi-sdk` (extra `[genai-rag]`), escrito para o mesmo
    contrato `VectorStore` descrito aqui.

## Chat com memória: `AIChatPipeline`

Para um chat (e não um agente), o `AIChatPipeline` monta cada volta: busca
na memória de longo prazo o que o usuário disse em outras conversas, põe na
mensagem do usuário, antes da pergunta, gera a resposta e indexa os dois
lados da volta.

A memória é qualquer `ChatMemoryStore` — `ChatMemory` (ChromaDB) ou a sua.
O exemplo usa uma lista e um modelo falso que devolve a última mensagem que
recebeu:

```python
import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from tempest_agents.genai import AIChatPipeline, GenerationConfig
from tempest_agents.genai.rag import ChatMemoryStore, MemoryHit


class EchoModel:
    async def generate(
        self, prompt: str, *, config: GenerationConfig | None = None, **kwargs: Any
    ) -> str:
        return prompt

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        config: GenerationConfig | None = None,
        **kwargs: Any,
    ) -> str:
        return f"[{len(messages)} mensagens] {messages[-1]['content']!r}"

    async def stream(
        self, prompt: str, *, config: GenerationConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[str]:
        yield prompt


class ListMemory:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str]] = []

    async def index(
        self,
        *,
        user_id: str | UUID,
        chat_id: str | UUID,
        message_id: str | UUID,
        role: str,
        content: str,
        created_at: datetime,
    ) -> bool:
        self.rows.append((str(user_id), str(chat_id), role, content))
        return True

    async def search(
        self,
        *,
        user_id: str | UUID,
        query: str,
        exclude_chat_id: str | UUID | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[MemoryHit]:
        hits = [
            MemoryHit(content=content, role=role, chat_id=chat, similarity=1.0, score=1.0)
            for owner, chat, role, content in self.rows
            if owner == str(user_id) and chat != str(exclude_chat_id)
        ]
        return hits[: top_k or 5]


async def main() -> None:
    memory = ListMemory()
    print(isinstance(memory, ChatMemoryStore))  # True
    await memory.index(
        user_id="u1",
        chat_id="ontem",
        message_id="m1",
        role="user",
        content="Prefiro respostas curtas.",
        created_at=datetime.now(UTC),
    )
    pipeline = AIChatPipeline(EchoModel(), memory=memory)
    result = await pipeline.respond(user_id="u1", chat_id="hoje", content="Como prefiro?")
    print(result.reply)  # [1 mensagens] 'Relevant memory:\n- Prefiro respostas curtas.\n\nComo prefiro?'
    print([hit.chat_id for hit in result.memory_hits])  # ['ontem']
    print([(chat, role) for _, chat, role, _ in memory.rows])  # [('ontem', 'user'), ('hoje', 'user'), ('hoje', 'assistant')]

    anonymous = await pipeline.respond(user_id=None, chat_id="x", content="Oi")
    print(anonymous.memory_hits, len(memory.rows))  # [] 3


asyncio.run(main())
```

- A lembrança da conversa `ontem` entrou antes da pergunta ("Relevant
  memory"), e a volta de `hoje` foi indexada: a pergunta e a resposta.
- O que muda a cada volta (memória e busca na web) fica no **fim** do
  prompt. O system prompt e o histórico ficam iguais de uma volta para a
  outra, e servidores como llama.cpp e Ollama reaproveitam esse começo em
  vez de processá-lo de novo.
- `user_id=None` pula a memória inteira — nem busca, nem indexa. É o que um
  chamador não autenticado deve receber: nunca busque sob um id que ele só
  alegou ter.
- O pipeline também aceita `web_search=`, `tools=`, `tts=` e `moderator=`;
  só o que você passa é ligado.

### Ferramentas: argumentos conferidos e teto por volta

Com `tools=` e um modelo que tem `chat_with_tools`, o pipeline roda as
ferramentas que o modelo pede. Quem escreve o prompt (e o texto da busca na
web, com `use_web_search=True`) consegue empurrar o modelo para qualquer
argumento, então o pipeline faz duas checagens antes de cada handler:

- **Os argumentos têm de caber no `parameters` da `Tool`.** Chave
  obrigatória faltando, tipo errado, valor fora do `enum`, fora de
  `minimum`/`maximum` ou chave a mais com `additionalProperties: false`
  viram um resultado de erro para o modelo, e o handler não roda.
- **`max_tool_calls` (padrão `10`) limita os handlers que uma volta roda**,
  somando todas as rodadas. `max_tool_iterations` limita rodadas, e uma
  rodada pode trazer quantas chamadas o modelo escrever. A chamada que passa
  do teto também vira um resultado de erro.

Um handler que levanta exceção não derruba o `respond`: o modelo lê
`Error: tool '<nome>' failed: <Classe>.` e a exceção vai para o log
`tempest_agents.genai.pipeline`, com o traceback.

```python
import asyncio
from collections.abc import AsyncIterator
from typing import Any

from tempest_agents.genai import AIChatPipeline, GenerationConfig, Tool


class TransferModel:
    def __init__(self) -> None:
        self.rounds: list[list[dict[str, Any]]] = []

    async def generate(
        self, prompt: str, *, config: GenerationConfig | None = None, **kwargs: Any
    ) -> str:
        return prompt

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        config: GenerationConfig | None = None,
        **kwargs: Any,
    ) -> str:
        return "sem ferramentas"

    async def stream(
        self, prompt: str, *, config: GenerationConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[str]:
        yield prompt

    async def chat_with_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.rounds.append(list(messages))
        if len(self.rounds) > 1:
            return {"role": "assistant", "content": "Pronto."}
        calls = [
            {"amount": -5, "pocket": "savings"},
            {"amount": 5, "pocket": "savings"},
            {"amount": 7, "pocket": "checking"},
        ]
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "transfer", "arguments": args}} for args in calls
            ],
        }


async def move(arguments: dict[str, Any]) -> str:
    return f"moved {arguments['amount']} to {arguments['pocket']}"


TRANSFER = Tool(
    name="transfer",
    description="Move money between the user's pockets.",
    parameters={
        "type": "object",
        "properties": {
            "amount": {"type": "integer", "minimum": 1, "maximum": 100},
            "pocket": {"type": "string", "enum": ["savings", "checking"]},
        },
        "required": ["amount", "pocket"],
        "additionalProperties": False,
    },
    handler=move,
)


async def main() -> None:
    model = TransferModel()
    pipeline = AIChatPipeline(model, tools=[TRANSFER], max_tool_calls=1)
    result = await pipeline.respond(user_id=None, chat_id="c1", content="Transfira")
    print(result.reply)  # Pronto.
    tool_results = [m["content"] for m in model.rounds[1] if m["role"] == "tool"]
    print(tool_results[0])  # Error: invalid arguments for tool 'transfer': arguments.amount must be >= 1.
    print(tool_results[1])  # moved 5 to savings
    print(tool_results[2])  # Error: tool-call limit for this turn reached (1); tool 'transfer' was not run.


asyncio.run(main())
```

- O primeiro `transfer` pediu `amount: -5`, fora do `minimum: 1`: o
  handler não rodou.
- O segundo cabia e rodou; o terceiro também cabia, mas a volta já tinha
  gastado o `max_tool_calls=1`.

O validador cobre o subconjunto de JSON Schema que ferramentas usam:
`type`, `enum`, `const`, `properties`, `required`, `additionalProperties`,
`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`,
`maxLength`, `pattern`, `items`, `minItems`, `maxItems`, `allOf`, `anyOf` e
`oneOf`.

!!! warning "Palavra-chave fora da lista não é conferida"
    `$ref`, `format`, `not`, `if`/`then` e as demais são ignoradas: uma
    regra que dependa delas não protege o handler. Confira no próprio
    handler o que o schema não expressa com as palavras acima.

Para receber o objeto cru, como antes, passe
`Tool(..., validate_arguments=False)`; para tirar o teto,
`AIChatPipeline(..., max_tool_calls=None)` — fica só o
`max_tool_iterations`.

## Recapitulando

- `chunk_text` → `Retriever(embedder, store).index(...)` → `search` ou
  `retrieve`.
- Reindexar uma fonte substitui a versão anterior.
- `retrieve_tool` liga o RAG a um agente; `HybridRetriever` acrescenta BM25.
- `VectorStore` e `ChatMemoryStore` são `Protocol`s: o store pode ser o seu
  banco.
- No `AIChatPipeline`, o handler de uma `Tool` só recebe argumentos que
  cabem no `parameters`, e `max_tool_calls` limita os handlers por volta.
- Próximo passo: [Provedores](providers.md).
