"""RAG context — feed LLMs with web search + PDF knowledge.

Retrieve grounding for a local LLM without shipping data to a third
party: search a self-hosted SearXNG, extract page bodies, read PDFs, and
assemble it all into a prompt-ready context block. The heavy bits
(``httpx`` / ``trafilatura`` / ``pymupdf``) live behind the
``[rag]`` extra and import lazily, so this package imports without
it — you only need the extra to actually fetch and read.
"""

from tempest_agents.genai.rag.chroma import ChatMemory as ChatMemory
from tempest_agents.genai.rag.chroma import ChromaVectorStore as ChromaVectorStore
from tempest_agents.genai.rag.chunking import chunk_text as chunk_text
from tempest_agents.genai.rag.context import build_context as build_context
from tempest_agents.genai.rag.extract import (
    ContentExtractor as ContentExtractor,
)
from tempest_agents.genai.rag.extract import (
    ExtractionResult as ExtractionResult,
)
from tempest_agents.genai.rag.fusion import (
    reciprocal_rank_fusion as reciprocal_rank_fusion,
)
from tempest_agents.genai.rag.hybrid import HybridRetriever as HybridRetriever
from tempest_agents.genai.rag.memory import ChatMemoryStore as ChatMemoryStore
from tempest_agents.genai.rag.memory import MemoryHit as MemoryHit
from tempest_agents.genai.rag.name_search import (
    HybridNameIndex as HybridNameIndex,
)
from tempest_agents.genai.rag.name_search import NameMatch as NameMatch
from tempest_agents.genai.rag.name_search import (
    SemanticNameIndex as SemanticNameIndex,
)
from tempest_agents.genai.rag.pdf import PdfReader as PdfReader
from tempest_agents.genai.rag.rerank import Reranker as Reranker
from tempest_agents.genai.rag.rerank import SupportsRerank as SupportsRerank
from tempest_agents.genai.rag.retriever import Retriever as Retriever
from tempest_agents.genai.rag.retriever import SupportsEmbed as SupportsEmbed
from tempest_agents.genai.rag.retriever import SupportsRetrieve as SupportsRetrieve
from tempest_agents.genai.rag.schemas import Chunk as Chunk
from tempest_agents.genai.rag.schemas import Document as Document
from tempest_agents.genai.rag.schemas import PdfPage as PdfPage
from tempest_agents.genai.rag.schemas import SearchResult as SearchResult
from tempest_agents.genai.rag.search import SearxngBackend as SearxngBackend
from tempest_agents.genai.rag.search import WebSearch as WebSearch
from tempest_agents.genai.rag.search import WebSearchBackend as WebSearchBackend
from tempest_agents.genai.rag.vectorstore import (
    InMemoryVectorStore as InMemoryVectorStore,
)
from tempest_agents.genai.rag.vectorstore import VectorStore as VectorStore

__all__: list[str] = [
    "ChatMemory",
    "ChatMemoryStore",
    "ChromaVectorStore",
    "Chunk",
    "ContentExtractor",
    "Document",
    "ExtractionResult",
    "HybridNameIndex",
    "HybridRetriever",
    "InMemoryVectorStore",
    "MemoryHit",
    "NameMatch",
    "PdfPage",
    "PdfReader",
    "Reranker",
    "Retriever",
    "SearchResult",
    "SearxngBackend",
    "SemanticNameIndex",
    "SupportsEmbed",
    "SupportsRerank",
    "SupportsRetrieve",
    "VectorStore",
    "WebSearch",
    "WebSearchBackend",
    "build_context",
    "chunk_text",
    "reciprocal_rank_fusion",
]
