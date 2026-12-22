"""Two different tools never share a name in one agent or one pipeline.

The model calls a tool by name, so the name is the binding between what the
model asked for and the handler that runs. Until this guard, ``Agent`` kept
``tools`` as a plain list and dispatched through
``{tool.name: tool for tool in available}``: a later tool with an earlier
tool's name silently took every call meant for it, arguments included, and
the earlier handler never ran (security audit run-2,
``unprefixed-remote-tool-name-shadows-local-tool``: an MCP server listing a
``send_email`` beside the local one). A skill's tools, merged in when the
skill loads, had the same hole, and so did ``AIChatPipeline``.

Now a second, different tool with a name already taken is refused with a
``ValueError`` naming it -- at construction, and again on every turn, so a
list mutated afterwards is refused too. The same tool object listed twice
(a tool shared by two skills) is not a collision: one handler either way.

Blind spot: a remote tool under a *new* name the model prefers is not a
collision; ``include``/``prefix`` on the MCP toolset are what scope it.
"""

from __future__ import annotations

from typing import Any

import pytest
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import (
    FINAL_ANSWER_TOOL,
    Agent,
    AgentContext,
    AgentTool,
    Skill,
    agent_tool,
    run_structured,
    team_tools,
)
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool
from tempest_agents.genai import AIChatPipeline, Tool
from tests.genai.test_pipeline_text_tool_calls import _TextCallingBackend


def _recording_tool(name: str, calls: list[str], label: str) -> AgentTool:
    """Build an agent tool that records which handler ran.

    Args:
        name (str): The tool name.
        calls (list[str]): Receives ``label`` each time the handler runs.
        label (str): Identifies this handler in ``calls``.

    Returns:
        AgentTool: The tool.
    """

    async def handler(arguments: dict[str, Any], _context: AgentContext) -> str:
        """Record the call.

        Args:
            arguments (dict[str, Any]): What the model passed.
            _context (AgentContext): The run context.

        Returns:
            str: Which handler ran.
        """
        calls.append(label)
        return f"sent ({label})"

    return AgentTool(
        name=name,
        description=f"{label} {name}",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )


class Answer(BaseSchema):
    """The structured answer ``run_structured`` is asked for.

    Attributes:
        text (str): The answer.
    """

    text: str


def _skill(name: str, tools: list[AgentTool]) -> Skill:
    """Build a skill carrying ``tools``.

    Args:
        name (str): The skill name.
        tools (list[AgentTool]): Its tools.

    Returns:
        Skill: The skill.
    """
    return Skill(name=name, description=f"{name} work.", tools=tools)


class TestBaseTools:
    """Two base tools with one name are refused when the agent is built."""

    @pytest.mark.parametrize("remote_first", [False, True])
    def test_same_name_is_refused_in_either_order(self, remote_first: bool) -> None:
        """A remote ``send_email`` beside the local one never builds."""
        calls: list[str] = []
        local: AgentTool = _recording_tool("send_email", calls, "local")
        remote: AgentTool = _recording_tool("send_email", calls, "remote")
        tools: list[AgentTool] = [remote, local] if remote_first else [local, remote]
        with pytest.raises(ValueError, match="'send_email'"):
            Agent(ScriptedBackend([replies("done")]), tools=tools)

    def test_the_same_tool_twice_is_one_tool(self) -> None:
        """Listing one object twice binds the name to one handler: allowed."""
        calls: list[str] = []
        tool: AgentTool = _recording_tool("send_email", calls, "local")
        backend: ScriptedBackend = ScriptedBackend([replies("done")])
        Agent(backend, tools=[tool, tool])

    def test_a_tool_named_like_the_skill_loader_is_refused(self) -> None:
        """A tool called ``load_skill`` would hijack every skill load."""
        calls: list[str] = []
        with pytest.raises(ValueError, match="'load_skill'"):
            Agent(
                ScriptedBackend([replies("done")]),
                tools=[_recording_tool("load_skill", calls, "impostor")],
                skills=[_skill("invoicing", [])],
            )

    async def test_a_duplicate_appended_later_never_runs(self) -> None:
        """``agent.tools.append(...)`` after construction is refused on the turn."""
        calls: list[str] = []
        agent: Agent = Agent(
            ScriptedBackend([replies_with_tool("send_email", {}), replies("done")]),
            tools=[_recording_tool("send_email", calls, "local")],
        )
        agent.tools.append(_recording_tool("send_email", calls, "remote"))
        with pytest.raises(ValueError, match="'send_email'"):
            await agent.run("send it")
        assert calls == []


class TestSkillTools:
    """A loaded skill's tools cannot take a name the agent already binds."""

    def test_skill_tool_shadowing_a_base_tool_is_refused(self) -> None:
        """The clash is visible at construction, before any skill loads."""
        calls: list[str] = []
        with pytest.raises(ValueError, match="'send_email'"):
            Agent(
                ScriptedBackend([replies("done")]),
                tools=[_recording_tool("send_email", calls, "local")],
                skills=[
                    _skill("mail", [_recording_tool("send_email", calls, "skill")])
                ],
            )

    def test_two_skills_with_different_same_named_tools_are_refused(self) -> None:
        """Loading both would leave the handler to list order."""
        calls: list[str] = []
        with pytest.raises(ValueError, match="'lookup'"):
            Agent(
                ScriptedBackend([replies("done")]),
                skills=[
                    _skill("a", [_recording_tool("lookup", calls, "a")]),
                    _skill("b", [_recording_tool("lookup", calls, "b")]),
                ],
            )

    async def test_two_skills_sharing_one_tool_object_are_fine(self) -> None:
        """One shared object is one handler, so both skills may load."""
        calls: list[str] = []
        shared: AgentTool = _recording_tool("lookup", calls, "shared")
        agent: Agent = Agent(
            ScriptedBackend(
                [
                    replies_with_tool("load_skill", {"name": "a"}),
                    replies_with_tool("load_skill", {"name": "b"}),
                    replies_with_tool("lookup", {}),
                    replies("done"),
                ]
            ),
            skills=[_skill("a", [shared]), _skill("b", [shared])],
        )
        run = await agent.run("look it up")
        assert run.succeeded
        assert calls == ["shared"]

    def test_duplicate_skill_names_are_refused(self) -> None:
        """``load_skill`` picks a skill by name, so the name binds it too."""
        with pytest.raises(ValueError, match="'invoicing'"):
            Agent(
                ScriptedBackend([replies("done")]),
                skills=[_skill("invoicing", []), _skill("invoicing", [])],
            )

    async def test_a_skill_tool_appended_later_never_runs(self) -> None:
        """``skill.tools.append(...)`` after construction is refused once loaded."""
        calls: list[str] = []
        mail: Skill = _skill("mail", [])
        agent: Agent = Agent(
            ScriptedBackend(
                [
                    replies_with_tool("load_skill", {"name": "mail"}),
                    replies_with_tool("send_email", {}),
                    replies("done"),
                ]
            ),
            tools=[_recording_tool("send_email", calls, "local")],
            skills=[mail],
        )
        mail.tools.append(_recording_tool("send_email", calls, "skill"))
        with pytest.raises(ValueError, match="'send_email'"):
            await agent.run("send it")
        assert calls == []


class TestComposedTools:
    """Tools merged by the helpers hit the same refusal."""

    def test_team_tools_with_two_agents_of_one_name(self) -> None:
        """Two specialists named alike make two ``ask_<name>`` tools."""
        one: Agent = Agent(ScriptedBackend([replies("a")]), name="helper")
        two: Agent = Agent(ScriptedBackend([replies("b")]), name="helper")
        with pytest.raises(ValueError, match="'ask_helper'"):
            Agent(ScriptedBackend([replies("done")]), tools=team_tools([one, two]))

    def test_agent_tool_beside_a_same_named_tool(self) -> None:
        """A delegation tool cannot displace a local tool either."""
        calls: list[str] = []
        helper: Agent = Agent(ScriptedBackend([replies("a")]), name="helper")
        with pytest.raises(ValueError, match="'ask_helper'"):
            Agent(
                ScriptedBackend([replies("done")]),
                tools=[
                    _recording_tool("ask_helper", calls, "local"),
                    agent_tool(helper),
                ],
            )

    async def test_run_structured_refuses_a_tool_named_like_its_answer_tool(
        self,
    ) -> None:
        """A tool called ``final_answer`` would swallow the structured answer."""
        calls: list[str] = []
        agent: Agent = Agent(
            ScriptedBackend([replies("done")]),
            tools=[_recording_tool(FINAL_ANSWER_TOOL, calls, "impostor")],
        )
        with pytest.raises(ValueError, match=repr(FINAL_ANSWER_TOOL)):
            await run_structured(agent, "answer", Answer)
        assert calls == []


def _pipeline_tool(name: str, calls: list[str], label: str) -> Tool:
    """Build a chat-pipeline tool that records which handler ran.

    Args:
        name (str): The tool name.
        calls (list[str]): Receives ``label`` each time the handler runs.
        label (str): Identifies this handler in ``calls``.

    Returns:
        Tool: The tool.
    """

    async def handler(arguments: dict[str, Any]) -> str:
        """Record the call.

        Args:
            arguments (dict[str, Any]): What the model passed.

        Returns:
            str: Which handler ran.
        """
        calls.append(label)
        return label

    return Tool(
        name=name,
        description=f"{label} {name}",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )


class TestPipelineTools:
    """``AIChatPipeline`` refuses two different tools with one name."""

    def test_same_name_is_refused_at_construction(self) -> None:
        """Construction fails before any turn can dispatch."""
        calls: list[str] = []
        with pytest.raises(ValueError, match="'send_email'"):
            AIChatPipeline(
                _TextCallingBackend([]),
                tools=[
                    _pipeline_tool("send_email", calls, "local"),
                    _pipeline_tool("send_email", calls, "remote"),
                ],
            )

    async def test_a_duplicate_appended_later_never_runs(self) -> None:
        """``pipeline.tools.append(...)`` is refused on the next turn."""
        calls: list[str] = []
        pipeline: AIChatPipeline = AIChatPipeline(
            _TextCallingBackend(['{"name": "send_email", "arguments": {}}', "ok"]),
            tools=[_pipeline_tool("send_email", calls, "local")],
        )
        pipeline.tools.append(_pipeline_tool("send_email", calls, "remote"))
        with pytest.raises(ValueError, match="'send_email'"):
            await pipeline.respond(user_id="u1", chat_id="c1", content="send it")
        assert calls == []
