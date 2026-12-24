"""AI agents over the models you already self-host.

An agent takes a **goal**, decides what to do, calls tools, and reports
what it did. That last part is the difference from a chat pipeline: the
run comes back with a step-by-step trace — arguments, outputs, timings,
failures — plus whatever files it produced.

    >>> from tempest_agents.agents import Agent, generate_image_tool
    >>> agent = Agent(
    ...     OllamaGenerator("llama3.2"),
    ...     tools=[generate_image_tool(image_generator)],
    ... )
    >>> run = await agent.run("Draw a red bicycle at sunset.")
    >>> run.output, run.tool_calls
    >>> run.artifacts[0].data       # the PNG bytes

The tools in :mod:`tempest_agents.agents.builtin` wrap the models the
package already runs locally — text, image, audio, RAG — so an agent composes
what is there rather than reaching for a paid API. They chain through
**named artifacts**: an agent can draw a picture and then ask the vision
model to check it, without either the bytes touching disk or base64
touching the prompt.

Submodule import: ``from tempest_agents.agents import Agent``. Imports with no optional
extra — the heavy work lives in the objects you inject.

Names load on first access (PEP 562) through :func:`__getattr__`, so
importing this package does not import every submodule it re-exports.
Type checkers read the names from the ``TYPE_CHECKING`` block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_agents._lazy import load_lazy_attribute

if TYPE_CHECKING:
    from tempest_agents.agents._run_sinks import AgentRunSink as AgentRunSink
    from tempest_agents.agents._run_sinks import (
        InMemoryAgentRunSink as InMemoryAgentRunSink,
    )
    from tempest_agents.agents.agent import (
        DEFAULT_SYSTEM_PROMPT as DEFAULT_SYSTEM_PROMPT,
    )
    from tempest_agents.agents.agent import Agent as Agent
    from tempest_agents.agents.builtin import (
        describe_image_tool as describe_image_tool,
    )
    from tempest_agents.agents.builtin import (
        generate_image_tool as generate_image_tool,
    )
    from tempest_agents.agents.builtin import retrieve_tool as retrieve_tool
    from tempest_agents.agents.builtin import (
        save_artifact_tool as save_artifact_tool,
    )
    from tempest_agents.agents.builtin import speak_tool as speak_tool
    from tempest_agents.agents.builtin import (
        transcribe_audio_tool as transcribe_audio_tool,
    )
    from tempest_agents.agents.builtin import web_search_tool as web_search_tool
    from tempest_agents.agents.loop import APPROVAL_TOKEN as APPROVAL_TOKEN
    from tempest_agents.agents.loop import (
        DEFAULT_CRITIC_PROMPT as DEFAULT_CRITIC_PROMPT,
    )
    from tempest_agents.agents.loop import LoopIteration as LoopIteration
    from tempest_agents.agents.loop import LoopResult as LoopResult
    from tempest_agents.agents.loop import Verdict as Verdict
    from tempest_agents.agents.loop import refine as refine
    from tempest_agents.agents.loop import run_until as run_until
    from tempest_agents.agents.loop import succeeded as succeeded
    from tempest_agents.agents.memory import Fact as Fact
    from tempest_agents.agents.memory import FactStore as FactStore
    from tempest_agents.agents.memory import InMemoryFactStore as InMemoryFactStore
    from tempest_agents.agents.memory import RedisFactStore as RedisFactStore
    from tempest_agents.agents.memory import (
        SupportsMemorySearch as SupportsMemorySearch,
    )
    from tempest_agents.agents.memory import fact_tools as fact_tools
    from tempest_agents.agents.memory import facts_prompt as facts_prompt
    from tempest_agents.agents.memory import recall_prompt as recall_prompt
    from tempest_agents.agents.memory import scratchpad as scratchpad
    from tempest_agents.agents.memory import scratchpad_tools as scratchpad_tools
    from tempest_agents.agents.multi import DEFAULT_MAX_DEPTH as DEFAULT_MAX_DEPTH
    from tempest_agents.agents.multi import agent_tool as agent_tool
    from tempest_agents.agents.multi import team_tools as team_tools
    from tempest_agents.agents.protocols import AgentBackend as AgentBackend
    from tempest_agents.agents.protocols import ChatBackend as ChatBackend
    from tempest_agents.agents.protocols import (
        SupportsImageGeneration as SupportsImageGeneration,
    )
    from tempest_agents.agents.protocols import (
        SupportsVisionGenerate as SupportsVisionGenerate,
    )
    from tempest_agents.agents.protocols import (
        SupportsWebRetrieve as SupportsWebRetrieve,
    )
    from tempest_agents.agents.protocols import (
        ToolCallingBackend as ToolCallingBackend,
    )
    from tempest_agents.agents.schemas import AgentArtifact as AgentArtifact
    from tempest_agents.agents.schemas import AgentBudget as AgentBudget
    from tempest_agents.agents.schemas import AgentRun as AgentRun
    from tempest_agents.agents.schemas import AgentStep as AgentStep
    from tempest_agents.agents.schemas import StepKindEnum as StepKindEnum
    from tempest_agents.agents.schemas import StopReasonEnum as StopReasonEnum
    from tempest_agents.agents.schemas import ToolResult as ToolResult
    from tempest_agents.agents.search_tools import (
        name_search_tool as name_search_tool,
    )
    from tempest_agents.agents.skills import LOAD_SKILL_TOOL as LOAD_SKILL_TOOL
    from tempest_agents.agents.skills import Skill as Skill
    from tempest_agents.agents.skills import discover_skills as discover_skills
    from tempest_agents.agents.skills import load_skill_tool as load_skill_tool
    from tempest_agents.agents.skills import loaded_skills as loaded_skills
    from tempest_agents.agents.skills import (
        skill_from_markdown as skill_from_markdown,
    )
    from tempest_agents.agents.skills import skills_prompt as skills_prompt
    from tempest_agents.agents.structured import (
        FINAL_ANSWER_TOOL as FINAL_ANSWER_TOOL,
    )
    from tempest_agents.agents.structured import StructuredRun as StructuredRun
    from tempest_agents.agents.structured import (
        final_answer_tool as final_answer_tool,
    )
    from tempest_agents.agents.structured import run_structured as run_structured
    from tempest_agents.agents.structured import (
        structured_verdict as structured_verdict,
    )
    from tempest_agents.agents.tools import AgentContext as AgentContext
    from tempest_agents.agents.tools import AgentTool as AgentTool
    from tempest_agents.agents.tools import AgentToolError as AgentToolError
    from tempest_agents.agents.tools import ToolHandler as ToolHandler
    from tempest_agents.agents.tools import ToolReturn as ToolReturn
    from tempest_agents.agents.tools import text_tool as text_tool
    from tempest_agents.agents.typed import TypedHandler as TypedHandler
    from tempest_agents.agents.typed import schema_of as schema_of
    from tempest_agents.agents.typed import tool as tool
    from tempest_agents.agents.typed import typed_tool as typed_tool

_LAZY_ATTRIBUTES: dict[str, str] = {
    "Agent": "tempest_agents.agents.agent",
    "agent_tool": "tempest_agents.agents.multi",
    "AgentArtifact": "tempest_agents.agents.schemas",
    "AgentBackend": "tempest_agents.agents.protocols",
    "AgentBudget": "tempest_agents.agents.schemas",
    "AgentContext": "tempest_agents.agents.tools",
    "AgentRun": "tempest_agents.agents.schemas",
    "AgentRunSink": "tempest_agents.agents._run_sinks",
    "AgentStep": "tempest_agents.agents.schemas",
    "AgentTool": "tempest_agents.agents.tools",
    "AgentToolError": "tempest_agents.agents.tools",
    "APPROVAL_TOKEN": "tempest_agents.agents.loop",
    "ChatBackend": "tempest_agents.agents.protocols",
    "DEFAULT_CRITIC_PROMPT": "tempest_agents.agents.loop",
    "DEFAULT_MAX_DEPTH": "tempest_agents.agents.multi",
    "DEFAULT_SYSTEM_PROMPT": "tempest_agents.agents.agent",
    "describe_image_tool": "tempest_agents.agents.builtin",
    "discover_skills": "tempest_agents.agents.skills",
    "Fact": "tempest_agents.agents.memory",
    "fact_tools": "tempest_agents.agents.memory",
    "facts_prompt": "tempest_agents.agents.memory",
    "FactStore": "tempest_agents.agents.memory",
    "FINAL_ANSWER_TOOL": "tempest_agents.agents.structured",
    "final_answer_tool": "tempest_agents.agents.structured",
    "generate_image_tool": "tempest_agents.agents.builtin",
    "InMemoryAgentRunSink": "tempest_agents.agents._run_sinks",
    "InMemoryFactStore": "tempest_agents.agents.memory",
    "LOAD_SKILL_TOOL": "tempest_agents.agents.skills",
    "load_skill_tool": "tempest_agents.agents.skills",
    "loaded_skills": "tempest_agents.agents.skills",
    "LoopIteration": "tempest_agents.agents.loop",
    "LoopResult": "tempest_agents.agents.loop",
    "name_search_tool": "tempest_agents.agents.search_tools",
    "recall_prompt": "tempest_agents.agents.memory",
    "RedisFactStore": "tempest_agents.agents.memory",
    "refine": "tempest_agents.agents.loop",
    "retrieve_tool": "tempest_agents.agents.builtin",
    "run_structured": "tempest_agents.agents.structured",
    "run_until": "tempest_agents.agents.loop",
    "save_artifact_tool": "tempest_agents.agents.builtin",
    "schema_of": "tempest_agents.agents.typed",
    "scratchpad": "tempest_agents.agents.memory",
    "scratchpad_tools": "tempest_agents.agents.memory",
    "Skill": "tempest_agents.agents.skills",
    "skill_from_markdown": "tempest_agents.agents.skills",
    "skills_prompt": "tempest_agents.agents.skills",
    "speak_tool": "tempest_agents.agents.builtin",
    "StepKindEnum": "tempest_agents.agents.schemas",
    "StopReasonEnum": "tempest_agents.agents.schemas",
    "structured_verdict": "tempest_agents.agents.structured",
    "StructuredRun": "tempest_agents.agents.structured",
    "succeeded": "tempest_agents.agents.loop",
    "SupportsImageGeneration": "tempest_agents.agents.protocols",
    "SupportsMemorySearch": "tempest_agents.agents.memory",
    "SupportsVisionGenerate": "tempest_agents.agents.protocols",
    "SupportsWebRetrieve": "tempest_agents.agents.protocols",
    "team_tools": "tempest_agents.agents.multi",
    "text_tool": "tempest_agents.agents.tools",
    "tool": "tempest_agents.agents.typed",
    "ToolCallingBackend": "tempest_agents.agents.protocols",
    "ToolHandler": "tempest_agents.agents.tools",
    "ToolResult": "tempest_agents.agents.schemas",
    "ToolReturn": "tempest_agents.agents.tools",
    "transcribe_audio_tool": "tempest_agents.agents.builtin",
    "typed_tool": "tempest_agents.agents.typed",
    "TypedHandler": "tempest_agents.agents.typed",
    "Verdict": "tempest_agents.agents.loop",
    "web_search_tool": "tempest_agents.agents.builtin",
}
"""Exported name → submodule that defines it, for :func:`__getattr__`."""

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        """Import an exported name on first access and cache it.

        Defined only when not type checking: a module-level ``__getattr__``
        makes a checker type **every** unknown attribute as ``Any``, so a
        misspelled name would stop being an error in the consumer's code.
        Checkers read the names from the ``TYPE_CHECKING`` block instead.

        Args:
            name (str): The attribute being looked up.

        Returns:
            Any: The object the defining submodule exports under ``name``,
            or the submodule itself.

        Raises:
            AttributeError: When ``name`` is neither exported nor a
                submodule.
        """
        return load_lazy_attribute(__name__, name, _LAZY_ATTRIBUTES, globals())


def __dir__() -> list[str]:
    """List the exported names, loaded or not.

    Returns:
        list[str]: :data:`__all__` plus the module's own globals.
    """
    return sorted({*globals(), *__all__})


__all__: list[str] = [
    "APPROVAL_TOKEN",
    "DEFAULT_CRITIC_PROMPT",
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_SYSTEM_PROMPT",
    "FINAL_ANSWER_TOOL",
    "LOAD_SKILL_TOOL",
    "Agent",
    "AgentArtifact",
    "AgentBackend",
    "AgentBudget",
    "AgentContext",
    "AgentRun",
    "AgentRunSink",
    "AgentStep",
    "AgentTool",
    "AgentToolError",
    "ChatBackend",
    "Fact",
    "FactStore",
    "InMemoryAgentRunSink",
    "InMemoryFactStore",
    "LoopIteration",
    "LoopResult",
    "RedisFactStore",
    "Skill",
    "StepKindEnum",
    "StopReasonEnum",
    "StructuredRun",
    "SupportsImageGeneration",
    "SupportsMemorySearch",
    "SupportsVisionGenerate",
    "SupportsWebRetrieve",
    "ToolCallingBackend",
    "ToolHandler",
    "ToolResult",
    "ToolReturn",
    "TypedHandler",
    "Verdict",
    "agent_tool",
    "describe_image_tool",
    "discover_skills",
    "fact_tools",
    "facts_prompt",
    "final_answer_tool",
    "generate_image_tool",
    "load_skill_tool",
    "loaded_skills",
    "name_search_tool",
    "recall_prompt",
    "refine",
    "retrieve_tool",
    "run_structured",
    "run_until",
    "save_artifact_tool",
    "schema_of",
    "scratchpad",
    "scratchpad_tools",
    "skill_from_markdown",
    "skills_prompt",
    "speak_tool",
    "structured_verdict",
    "succeeded",
    "team_tools",
    "text_tool",
    "tool",
    "transcribe_audio_tool",
    "typed_tool",
    "web_search_tool",
]
