---
description: "O que é o tempest-agents, para quem ele serve (FastAPI, Django ou script) e o mapa dos subpacotes: agentes, RAG, provedores e erros."
---

# tempest-agents

**Agentes de IA, RAG e provedores de modelo — sem framework web.**

O `tempest-fastapi-sdk` nasceu com tudo junto: agentes, RAG, Ollama,
Anthropic, e também o FastAPI e o SQLAlchemy. Quem só queria um agente num
projeto Django levava o FastAPI de brinde.

O `tempest-agents` é a parte de IA, separada. Ele não importa FastAPI,
Starlette, SQLAlchemy nem Alembic, e roda igual num serviço FastAPI, numa view
Django ou num script.

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import ScriptedBackend, replies


async def main() -> None:
    agent = Agent(ScriptedBackend([replies("Olá! Sou um agente.")]))
    run = await agent.run("Diga olá.")
    print(run.output)  # Olá! Sou um agente.
    print(run.stop_reason)  # completed


asyncio.run(main())
```

O `ScriptedBackend` faz o papel do modelo: você escreve o que ele responde.
É assim que todos os exemplos desta documentação rodam sem baixar modelo e
sem rede. Trocar por um modelo de verdade é trocar essa linha por um
`OllamaGenerator("qwen2.5:3b")` ou um `AnthropicGenerator(...)` — veja
[Provedores](providers.md).

!!! info "Você vem do `tempest-fastapi-sdk`?"
    Nada muda no seu código: o SDK continua exportando os mesmos nomes dos
    caminhos de sempre. Veja [Vindo do tempest-fastapi-sdk](from-sdk.md).

## O que tem aqui

| Subpacote | Para quê |
| --- | --- |
| [`tempest_agents.agents`](agents.md) | `Agent`, ferramentas tipadas, memória, saída estruturada, delegação entre agentes |
| [`tempest_agents.agents.testing`](testing.md) | `ScriptedBackend`, `FailingBackend` e asserts para testar agente sem modelo |
| [`tempest_agents.decisions`](decisions.md) | modelos de decisão: perguntas tipadas, probabilidades de volta, política, avaliação e ferramenta de agente |
| [`tempest_agents.genai`](providers.md) | `OllamaGenerator`, `OpenAICompatGenerator`, `AnthropicGenerator`, `hosted_generator`, `AIChatPipeline`, embeddings, moderação, tokens |
| [`tempest_agents.genai` nesta máquina](local-models.md) | `VisionTextGenerator`, `VisionLocator`, `OnnxEmbedder`, `ClassifierModerator`, `choose_threshold` |
| [`tempest_agents.genai.rag`](rag.md) | `chunk_text`, `Retriever`, `HybridRetriever`, `InMemoryVectorStore`, `ChromaVectorStore`, `ChatMemory` |
| `tempest_agents.genai.audio` | transcrição, síntese de voz e diarização (extras `[audio]`, `[tts-coqui]`, `[diarization]`) |
| [`tempest_agents.errors`](errors.md) | `TempestError` (do `tempest-common`) e o ponto de tradução para a exceção do seu framework |

A raiz do pacote só tem `__version__`: todo nome público sai do subpacote.

## Por onde começar

1. [Instalação](installation.md) — a base e os extras.
2. [Agentes](agents.md) — o primeiro agente, ferramentas, orçamento e memória.
3. [Testando agentes](testing.md) — o mesmo agente sob teste, sem modelo.
4. [RAG](rag.md) — busca no seu próprio conteúdo.
5. [Provedores](providers.md) — Ollama, APIs compatíveis com OpenAI e Anthropic.
6. [Erros](errors.md) e a [receita Django](recipes/django.md).

## Recapitulando

- `tempest-agents` = a IA do `tempest-fastapi-sdk`, sem framework web.
- Base mínima: `pydantic`, `httpx` e `tempest-common`. Modelo local, áudio
  e ChromaDB vêm por extra.
- Próximo passo: [Instalação](installation.md).
