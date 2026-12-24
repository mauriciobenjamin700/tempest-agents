---
description: "Use to answer from your own content; covers chunk_text, Retriever, per-source re-indexing, hybrid search, RAG as an agent tool and chat with memory."
---

# RAG

**RAG** (*retrieval-augmented generation*) means handing the model, along
with the question, the passages of **your** content that answer it. The
model stops making things up and starts citing.

The path has three pieces:

1. **Split** the text into chunks (`chunk_text`).
2. **Index**: turn each chunk into a vector (an *embedder*) and keep it in a
   *vector store*.
3. **Search**: embed the question and bring back the nearest chunks.

`Retriever` ties the three together. All of this imports from the base, no
extra:

```python
from tempest_agents.genai.rag import InMemoryVectorStore, Retriever, chunk_text
```

## An embedder for the examples

In production the embedder is a model (`OllamaEmbedder("nomic-embed-text")`,
`OpenAICompatEmbedder`, `Embedder` with the `[local]` extra). So the
examples run without a model, they use a hand-written embedder that counts
words from a fixed vocabulary. Any class with the method
`async def embed(self, texts: str | list[str], *, batch_size: int = 32) -> list[list[float]]`
works (that is the `SupportsEmbed` `Protocol`).

## Index and search

```python
import asyncio

from tempest_agents.genai.rag import Chunk, InMemoryVectorStore, Retriever, chunk_text

VOCABULARY: list[str] = ["pix", "invoice", "card", "refund", "deadline", "fee"]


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
    "pix.md": "A PIX transfer lands instantly and has no fee for individuals.",
    "invoice.md": "A bank invoice clears within three business days.",
    "card.md": "A card refund takes up to two statements to show up.",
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

    best = await retriever.search("How long does a card refund take?", top_k=1)
    print(best[0].source)  # card.md

    await retriever.index(chunk_text("PIX now charges a 1% fee.", source="pix.md"))
    print(len(store))  # 3
    hits = await retriever.search("pix fee", top_k=1)
    print(hits[0].text)  # PIX now charges a 1% fee.

    print(await retriever.retrieve("pix fee", top_k=1))


asyncio.run(main())
```

The last `print` shows the prompt-ready block:

```text
Question: pix fee

Below are 1 sources retrieved to answer this question. Each is delimited by `---`. Use them as ground truth; cite the source when relevant.

---
[1] pix.md
PIX now charges a 1% fee.

---
```

Piece by piece:

- **`chunk_text(text, source=...)`** returns `Chunk`s of up to `max_chars`
  characters (default `2000`), with an `overlap` (default `200`) between
  neighbors so a fact on a boundary stays whole in at least one chunk. The
  `source` travels with every chunk — it is what the answer cites.
- **`retriever.index(chunks)`** embeds and stores; it returns how many
  chunks it indexed.
- **`retriever.search(question, top_k=...)`** returns the nearest `Chunk`s,
  each with `score` set.
- **`retriever.retrieve(question)`** searches and builds the context block.

!!! info "Re-indexing a source replaces the old version"
    Indexing `pix.md` again **replaced** the old chunk: the store kept 3
    chunks, and the search brought back the new text. Every store in the
    package follows that contract — `add` deletes what the batch's sources
    held before writing. So index **every** chunk of a source in one call.

## RAG as an agent tool

`retrieve_tool` wraps any object with `retrieve` in a tool. The model
decides when to search:

```python
import asyncio

from tempest_agents.agents import Agent, retrieve_tool
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool
from tempest_agents.genai.rag import InMemoryVectorStore, Retriever, chunk_text

VOCABULARY: list[str] = ["pix", "invoice", "fee"]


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
    await retriever.index(chunk_text("PIX has no fee.", source="pix.md"))

    backend = ScriptedBackend(
        [
            replies_with_tool("search_documents", {"query": "pix fee"}),
            replies("PIX has no fee (source: pix.md)."),
        ]
    )
    agent = Agent(backend, tools=[retrieve_tool(retriever, top_k=3)])
    run = await agent.run("Does PIX have a fee?")

    print(run.output)  # PIX has no fee (source: pix.md).
    observation = backend.messages_seen[1][-1]
    print(observation["role"], "[1] pix.md" in observation["content"])  # tool True


asyncio.run(main())
```

The observation the model read (`messages_seen[1][-1]`) is the `retrieve`
context block, with the source numbered.

## Hybrid search

Vector search finds **meaning**; word search (BM25) finds the **exact
term** — a tracking code, an invoice number. `HybridRetriever` does both and
fuses the rankings (*Reciprocal Rank Fusion*). It needs the `[rag]` extra
(`rank-bm25`):

```python
import asyncio

from tempest_agents.genai.rag import HybridRetriever, InMemoryVectorStore, chunk_text

VOCABULARY: list[str] = ["pix", "fee", "shipping"]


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
            *chunk_text("A PIX transfer lands instantly and has no fee.", source="pix.md"),
            *chunk_text("Tracking code XJ-2041 is valid for 30 days.", source="tracking.md"),
        ]
    )
    hits = await retriever.search("XJ-2041", top_k=1)
    print(hits[0].source)  # tracking.md
    print("[1] tracking.md" in await retriever.retrieve("XJ-2041", top_k=1))  # True


asyncio.run(main())
```

`HybridRetriever` has the same `index`/`search`/`retrieve` as `Retriever`, so
it also works with `retrieve_tool`.

## Other stores

`VectorStore` is a two-method `Protocol`:

- `async def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None`
- `async def search(self, vector: list[float], *, top_k: int = 5) -> list[Chunk]`

| Store | Where it keeps data | When |
| --- | --- | --- |
| `InMemoryVectorStore` | process memory, linear scan | tests, prototypes, up to a few thousand chunks |
| `ChromaVectorStore` | ChromaDB (`[chroma]` extra), ephemeral or on disk with `persist_directory=` | a service without Postgres |
| your own | your database | implement the two methods — the [Django recipe](recipes/django.md) writes one on the ORM |

When you write your own, follow the package's contract: `add` **replaces**
everything the batch's sources held, and `search` returns `[]` for
`top_k <= 0`.

!!! note "What about `PgVectorStore`?"
    The pgvector store uses SQLAlchemy, so it stayed in
    `tempest-fastapi-sdk` (`[genai-rag]` extra), written to the same
    `VectorStore` contract described here.

## Chat with memory: `AIChatPipeline`

For a chat (rather than an agent), `AIChatPipeline` assembles each turn: it
searches long-term memory for what the user said in other conversations,
puts it in the user message, before the question, generates the reply and
indexes both sides of the turn.

The memory is any `ChatMemoryStore` — `ChatMemory` (ChromaDB) or your own.
The example uses a list and a fake model that returns the last message it
received:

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
        return f"[{len(messages)} messages] {messages[-1]['content']!r}"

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
        chat_id="yesterday",
        message_id="m1",
        role="user",
        content="I prefer short answers.",
        created_at=datetime.now(UTC),
    )
    pipeline = AIChatPipeline(EchoModel(), memory=memory)
    result = await pipeline.respond(user_id="u1", chat_id="today", content="What do I prefer?")
    print(result.reply)  # [1 messages] 'Relevant memory:\n- I prefer short answers.\n\nWhat do I prefer?'
    print([hit.chat_id for hit in result.memory_hits])  # ['yesterday']
    print([(chat, role) for _, chat, role, _ in memory.rows])  # [('yesterday', 'user'), ('today', 'user'), ('today', 'assistant')]

    anonymous = await pipeline.respond(user_id=None, chat_id="x", content="Hi")
    print(anonymous.memory_hits, len(memory.rows))  # [] 3


asyncio.run(main())
```

- The recollection from the `yesterday` chat went in before the question
  ("Relevant memory"), and the `today` turn was indexed: the question and
  the answer.
- What changes on every turn (memory and web search) sits at the **end** of
  the prompt. The system prompt and the history stay the same from one turn
  to the next, and servers such as llama.cpp and Ollama reuse that start
  instead of processing it again.
- `user_id=None` skips memory entirely — no search, no indexing. That is
  what an unauthenticated caller must get: never search under an id the
  caller merely claimed.
- The pipeline also takes `web_search=`, `tools=`, `tts=` and `moderator=`;
  only what you pass is wired.

### Tools: checked arguments and a per-turn cap

With `tools=` and a model that has `chat_with_tools`, the pipeline runs the
tools the model asks for. Whoever writes the prompt (and the web-search text,
with `use_web_search=True`) can push the model toward any argument, so the
pipeline makes two checks before each handler:

- **The arguments must fit the `Tool`'s `parameters`.** A missing required
  key, a wrong type, a value outside the `enum`, outside
  `minimum`/`maximum`, or an extra key under `additionalProperties: false`
  becomes an error result for the model, and the handler does not run.
- **`max_tool_calls` (default `10`) caps the handlers one turn runs**,
  across every round. `max_tool_iterations` caps rounds, and one round can
  carry as many calls as the model writes. A call past the cap also becomes
  an error result.

A handler that raises does not break `respond`: the model reads
`Error: tool '<name>' failed: <Class>.` and the exception goes to the
`tempest_agents.genai.pipeline` logger, with its traceback.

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

- The first `transfer` asked for `amount: -5`, below `minimum: 1`: the
  handler did not run.
- The second fit and ran; the third fit too, but the turn had already spent
  `max_tool_calls=1`.

The validator covers the JSON Schema subset tools use: `type`, `enum`,
`const`, `properties`, `required`, `additionalProperties`, `minimum`,
`maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`,
`pattern`, `items`, `minItems`, `maxItems`, `allOf`, `anyOf` and `oneOf`.

!!! warning "A keyword outside the list is not checked"
    `$ref`, `format`, `not`, `if`/`then` and the rest are ignored: a rule
    that depends on them does not protect the handler. Check in the handler
    itself what the schema cannot express with the keywords above.

To get the raw object, as before, pass `Tool(..., validate_arguments=False)`;
to lift the cap, `AIChatPipeline(..., max_tool_calls=None)` — only
`max_tool_iterations` remains.

## Recap

- `chunk_text` → `Retriever(embedder, store).index(...)` → `search` or
  `retrieve`.
- Re-indexing a source replaces its previous version.
- `retrieve_tool` connects RAG to an agent; `HybridRetriever` adds BM25.
- `VectorStore` and `ChatMemoryStore` are `Protocol`s: the store can be your
  database.
- In `AIChatPipeline`, a `Tool` handler only gets arguments that fit its
  `parameters`, and `max_tool_calls` caps the handlers per turn.
- Next step: [Providers](providers.md).
