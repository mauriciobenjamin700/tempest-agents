"""Framework-free AI building blocks: agents, RAG, providers and genai.

The package root only exports :data:`__version__`; every public name lives
in its subpackage (``tempest_agents.agents``, ``tempest_agents.genai``,
``tempest_agents.genai.rag``, ``tempest_agents.genai.audio``,
``tempest_agents.errors``...).
"""

__version__: str = "0.10.0"

__all__: list[str] = ["__version__"]
