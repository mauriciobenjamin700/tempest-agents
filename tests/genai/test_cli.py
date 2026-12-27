"""Unit tests for optional CLI-backed generators (claude and agy)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, ChatBackend
from tempest_agents.errors import (
    ErrorKindEnum,
    InvalidInputError,
    NotFoundError,
    TooManyRequestsError,
    UnauthorizedError,
    register_error_factory,
)
from tempest_agents.genai import (
    CLI_BINARY_NOT_FOUND,
    CLI_EXIT_ERROR,
    CLI_INVALID_INPUT,
    CLI_MALFORMED_OUTPUT,
    CLI_NOT_AUTHENTICATED,
    CLI_RATE_LIMITED,
    CLI_TIMEOUT,
    DEFAULT_CLI_ENV_ALLOWLIST,
    AgyCLIGenerator,
    ClaudeCLIGenerator,
    CLIProcessResult,
    FakeCLIRunner,
    StructuredCompletionBackend,
    SubprocessCLIRunner,
    build_cli_env,
    cli_error_reply,
    cli_generator,
    cli_json_reply,
    cli_timeout_reply,
    fake_which,
    format_cli_messages,
    resolve_cli_binary,
)


class TicketSummary(BaseSchema):
    category: str = Field(description="Category.")
    urgent: bool = Field(description="Whether it is urgent.")


class TestEnvAndBinaryResolution:
    def test_build_cli_env_strips_parent_secrets(self) -> None:
        source = {
            "PATH": "/usr/bin",
            "HOME": "/home/alice",
            "OPENAI_API_KEY": "sk-secret",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "DATABASE_URL": "postgres://user:pass@host/db",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "GITHUB_TOKEN": "ghp_secret",
        }
        env = build_cli_env(source=source)
        assert env == {"PATH": "/usr/bin", "HOME": "/home/alice"}
        assert "OPENAI_API_KEY" not in DEFAULT_CLI_ENV_ALLOWLIST
        assert "ANTHROPIC_API_KEY" not in DEFAULT_CLI_ENV_ALLOWLIST

    def test_build_cli_env_allows_explicit_extra_env(self) -> None:
        env = build_cli_env(source={"PATH": "/bin"}, extra_env={"MY_FLAG": "1"})
        assert env == {"PATH": "/bin", "MY_FLAG": "1"}

    def test_build_cli_env_rejects_invalid_extra_env(self) -> None:
        with pytest.raises(InvalidInputError) as exc_info:
            build_cli_env(source={}, extra_env={"": "1"})
        assert exc_info.value.code == CLI_INVALID_INPUT

        with pytest.raises(InvalidInputError):
            build_cli_env(source={}, extra_env={"BAD": "a\x00b"})

    def test_resolve_cli_binary_missing_raises_not_found(self) -> None:
        with pytest.raises(NotFoundError) as exc_info:
            resolve_cli_binary("claude", which=fake_which({}))
        assert exc_info.value.code == CLI_BINARY_NOT_FOUND
        assert "claude" in str(exc_info.value)

    def test_resolve_cli_binary_rejects_blank(self) -> None:
        with pytest.raises(InvalidInputError) as exc_info:
            resolve_cli_binary("   ", which=fake_which())
        assert exc_info.value.code == CLI_INVALID_INPUT

    def test_resolve_cli_binary_uses_lookup(self) -> None:
        found = resolve_cli_binary(
            "agy",
            which=fake_which({"agy": "/opt/bin/agy"}),
        )
        assert found == "/opt/bin/agy"


class TestMessageFormatting:
    def test_splits_system_and_single_user_turn(self) -> None:
        system, prompt = format_cli_messages(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello"},
            ]
        )
        assert system == "Be brief."
        assert prompt == "Hello"

    def test_formats_multi_turn_with_blocks(self) -> None:
        system, prompt = format_cli_messages(
            [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Status?"},
            ]
        )
        assert system is None
        assert "User: Hi" in prompt
        assert "Assistant: Hello!" in prompt
        assert "User: Status?" in prompt

    def test_rejects_empty_or_system_only_messages(self) -> None:
        with pytest.raises(InvalidInputError):
            format_cli_messages([])
        with pytest.raises(InvalidInputError):
            format_cli_messages([{"role": "system", "content": "Only system"}])


class TestClaudeAndAgyAdapters:
    async def test_claude_generate_builds_safe_argv_and_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-must-not-leak")
        monkeypatch.setenv("SECRET_TOKEN", "nope")
        runner = FakeCLIRunner(
            [cli_json_reply("pong", usage={"input_tokens": 5, "output_tokens": 1})]
        )
        gen = ClaudeCLIGenerator(
            model="sonnet",
            system_prompt="Default system",
            effort="low",
            timeout=45.0,
            cwd=tmp_path,
            runner=runner,
            which=fake_which(),
        )
        reply = await gen.generate("ping", system="Call system")
        assert reply == "pong"
        assert len(runner.calls) == 1
        call = runner.calls[0]
        assert call.argv[0] == "/fake/bin/claude"
        assert "-p" in call.argv
        assert "--output-format" in call.argv
        assert "json" in call.argv
        assert "--no-session-persistence" in call.argv
        assert "--permission-prompts" in call.argv
        assert "none" in call.argv
        assert "--tools" in call.argv
        assert "" in call.argv
        assert "--safe-mode" in call.argv
        assert "--model" in call.argv
        assert "sonnet" in call.argv
        assert "--effort" in call.argv
        assert "low" in call.argv
        sys_idx = call.argv.index("--system-prompt")
        assert call.argv[sys_idx + 1] == "Default system\n\nCall system"
        assert call.stdin == "ping"
        assert call.cwd == str(tmp_path)
        assert call.timeout == 45.0
        assert "ANTHROPIC_API_KEY" not in call.env
        assert "SECRET_TOKEN" not in call.env

    async def test_agy_prepends_system_prompt_to_stdin_and_sandboxes(self) -> None:
        runner = FakeCLIRunner([cli_json_reply("ok from agy")])
        gen = AgyCLIGenerator(
            model="gemini-3",
            effort="medium",
            timeout=30.0,
            runner=runner,
            which=fake_which(),
        )
        reply = await gen.chat(
            [
                {"role": "system", "content": "Answer in Portuguese."},
                {"role": "user", "content": "Diga oi."},
            ]
        )
        assert reply == "ok from agy"
        call = runner.calls[0]
        assert call.argv[0] == "/fake/bin/agy"
        assert "-p" not in call.argv
        assert "--print" not in call.argv
        assert "--disable-slash-commands" in call.argv
        assert "--sandbox" in call.argv
        assert "--print-timeout" in call.argv
        assert "30s" in call.argv
        assert "--system-prompt" not in call.argv
        assert "Answer in Portuguese." in call.stdin
        assert "Diga oi." in call.stdin

    async def test_factory_and_protocol_compatibility(self) -> None:
        runner = FakeCLIRunner([cli_json_reply("agent answer")])
        gen = cli_generator("claude", runner=runner, which=fake_which())
        assert isinstance(gen, ClaudeCLIGenerator)
        assert isinstance(gen, ChatBackend)
        assert isinstance(
            cli_generator("agy", runner=runner, which=fake_which()),
            AgyCLIGenerator,
        )

        run = await Agent(gen).run("Hello agent")
        assert run.output == "agent answer"
        assert run.succeeded

    async def test_factory_rejects_unknown_provider(self) -> None:
        with pytest.raises(InvalidInputError) as exc_info:
            cli_generator("unknown")  # type: ignore[arg-type]
        assert exc_info.value.code == CLI_INVALID_INPUT

    async def test_complete_and_chat_structured(self) -> None:
        structured = {"category": "billing", "urgent": True}
        runner = FakeCLIRunner(
            [
                cli_json_reply(
                    "",
                    usage={"input_tokens": 12, "output_tokens": 8},
                    structured_output=structured,
                ),
                cli_json_reply(json.dumps(structured)),
            ]
        )
        gen: StructuredCompletionBackend = ClaudeCLIGenerator(
            runner=runner,
            which=fake_which(),
        )
        completion = await gen.complete_structured(
            [{"role": "user", "content": "Invoice charged twice"}],
            TicketSummary,
            effort="high",
        )
        assert completion.ok
        assert completion.output == TicketSummary(category="billing", urgent=True)
        assert completion.usage is not None
        assert completion.usage.input_tokens == 12
        assert completion.usage.output_tokens == 8
        assert completion.usage.total_tokens == 20
        assert "--json-schema" in runner.calls[0].argv

        concrete_gen = ClaudeCLIGenerator(runner=runner, which=fake_which())
        parsed = await concrete_gen.chat_structured(
            [{"role": "user", "content": "Invoice charged twice"}],
            TicketSummary,
        )
        assert parsed == TicketSummary(category="billing", urgent=True)

    async def test_chat_structured_raises_on_invalid_json(self) -> None:
        runner = FakeCLIRunner([cli_json_reply("not json")])
        gen = AgyCLIGenerator(runner=runner, which=fake_which())
        with pytest.raises(ValueError):
            await gen.chat_structured(
                [{"role": "user", "content": "Classify"}],
                TicketSummary,
            )

    async def test_error_mapping(self) -> None:
        auth_gen = ClaudeCLIGenerator(
            runner=FakeCLIRunner(
                [cli_error_reply("Not logged in. Run `claude login`.")]
            ),
            which=fake_which(),
        )
        with pytest.raises(UnauthorizedError) as auth_exc:
            await auth_gen.generate("hi")
        assert auth_exc.value.code == CLI_NOT_AUTHENTICATED

        rate_gen = AgyCLIGenerator(
            runner=FakeCLIRunner([cli_error_reply("Quota exceeded for today")]),
            which=fake_which(),
        )
        with pytest.raises(TooManyRequestsError) as rate_exc:
            await rate_gen.generate("hi")
        assert rate_exc.value.code == CLI_RATE_LIMITED

        exit_gen = ClaudeCLIGenerator(
            runner=FakeCLIRunner([cli_error_reply("boom", returncode=2)]),
            which=fake_which(),
        )
        with pytest.raises(InvalidInputError) as exit_exc:
            await exit_gen.generate("hi")
        assert exit_exc.value.code == CLI_EXIT_ERROR
        assert exit_exc.value.details["returncode"] == 2

        timeout_gen = AgyCLIGenerator(
            timeout=1.5,
            runner=FakeCLIRunner([cli_timeout_reply()]),
            which=fake_which(),
        )
        with pytest.raises(InvalidInputError) as timeout_exc:
            await timeout_gen.generate("hi")
        assert timeout_exc.value.code == CLI_TIMEOUT

        bad_json_gen = ClaudeCLIGenerator(
            runner=FakeCLIRunner([CLIProcessResult(returncode=0, stdout="{broken")]),
            which=fake_which(),
        )
        with pytest.raises(InvalidInputError) as json_exc:
            await bad_json_gen.generate("hi")
        assert json_exc.value.code == CLI_MALFORMED_OUTPUT

        wrong_root_gen = ClaudeCLIGenerator(
            runner=FakeCLIRunner([CLIProcessResult(returncode=0, stdout="[1, 2, 3]")]),
            which=fake_which(),
        )
        with pytest.raises(InvalidInputError) as root_exc:
            await wrong_root_gen.generate("hi")
        assert root_exc.value.code == CLI_MALFORMED_OUTPUT

        missing_field_gen = ClaudeCLIGenerator(
            runner=FakeCLIRunner([CLIProcessResult(returncode=0, stdout='{"foo": 1}')]),
            which=fake_which(),
        )
        with pytest.raises(InvalidInputError) as field_exc:
            await missing_field_gen.generate("hi")
        assert field_exc.value.code == CLI_MALFORMED_OUTPUT

        envelope_err_gen = ClaudeCLIGenerator(
            runner=FakeCLIRunner(
                [cli_json_reply("Please sign in again", is_error=True)]
            ),
            which=fake_which(),
        )
        with pytest.raises(UnauthorizedError) as env_exc:
            await envelope_err_gen.generate("hi")
        assert env_exc.value.code == CLI_NOT_AUTHENTICATED

    async def test_errors_flow_through_make_error_factory(self) -> None:
        class CustomCLIError(Exception):
            pass

        def factory(
            message: str,
            code: str | None = None,
            details: dict[str, Any] | None = None,
        ) -> Exception:
            return CustomCLIError(f"{code}: {message}")

        previous = register_error_factory(ErrorKindEnum.NOT_FOUND, factory)
        try:
            gen = ClaudeCLIGenerator(which=fake_which({}))
            with pytest.raises(CustomCLIError, match=CLI_BINARY_NOT_FOUND):
                await gen.generate("hi")
        finally:
            register_error_factory(ErrorKindEnum.NOT_FOUND, previous)

    async def test_invalid_constructor_args(self) -> None:
        with pytest.raises(InvalidInputError):
            ClaudeCLIGenerator(timeout=0)
        with pytest.raises(InvalidInputError):
            AgyCLIGenerator(cwd="   ")
        with pytest.raises(InvalidInputError):
            SubprocessCLIRunner(max_output_bytes=0)

    async def test_blank_prompt_rejected(self) -> None:
        gen = ClaudeCLIGenerator(runner=FakeCLIRunner([]), which=fake_which())
        with pytest.raises(InvalidInputError) as exc_info:
            await gen.generate("   ")
        assert exc_info.value.code == CLI_INVALID_INPUT


class TestSubprocessCLIRunner:
    async def test_runs_real_python_subprocess_without_shell(self) -> None:
        runner = SubprocessCLIRunner()
        result = await runner.run(
            (
                sys.executable,
                "-c",
                "import sys; print(sys.stdin.read().upper())",
            ),
            stdin="hello",
            cwd=None,
            env=build_cli_env(),
            timeout=5.0,
        )
        assert not result.timed_out
        assert result.returncode == 0
        assert result.stdout.strip() == "HELLO"

    async def test_timeout_terminates_process(self) -> None:
        runner = SubprocessCLIRunner()
        result = await runner.run(
            (sys.executable, "-c", "import time; time.sleep(30)"),
            stdin="",
            cwd=None,
            env=build_cli_env(),
            timeout=0.2,
        )
        assert result.timed_out is True
        assert result.returncode == -1

    async def test_cancellation_terminates_process(self) -> None:
        runner = SubprocessCLIRunner()
        task = asyncio.create_task(
            runner.run(
                (sys.executable, "-c", "import time; time.sleep(30)"),
                stdin="",
                cwd=None,
                env=build_cli_env(),
                timeout=30.0,
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
