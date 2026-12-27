"""Optional CLI-backed text generators for local personal and study use.

Runs the locally installed ``claude`` (Claude Code) or ``agy`` (Antigravity)
CLI in non-interactive print mode so someone who already pays for a coding
assistant subscription can experiment with frontier models in personal or
study projects without paying for separate API credits.

Important scope limitation:
    These adapters are intended exclusively for **local, personal and study**
    workflows. They are not designed or supported as multi-tenant production
    backends, and usage remains subject to each provider's subscription terms
    of service.

Security invariants:
    * Binary lookup goes through ``shutil.which`` with no shell expansion.
    * Subprocesses always run via :func:`asyncio.create_subprocess_exec` with
      an explicit argument list — never ``shell=True``.
    * The child environment is built from a narrow allowlist
      (:data:`DEFAULT_CLI_ENV_ALLOWLIST`) so parent credentials such as
      ``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY`` or database URLs are not
      forwarded by default.
    * Built-in CLI tools are disabled or sandboxed by default
      (``allow_tools=False``).
    * Prompts are passed over ``stdin`` rather than argv so they stay out of
      process listings and do not hit ``ARG_MAX``.
    * Timeouts and task cancellations terminate the subprocess cleanly.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from tempest_agents.errors import ErrorKindEnum, make_error
from tempest_agents.genai._cli_runtime import (
    CLI_BINARY_NOT_FOUND as CLI_BINARY_NOT_FOUND,
)
from tempest_agents.genai._cli_runtime import (
    CLI_EXIT_ERROR as CLI_EXIT_ERROR,
)
from tempest_agents.genai._cli_runtime import (
    CLI_INVALID_INPUT as CLI_INVALID_INPUT,
)
from tempest_agents.genai._cli_runtime import (
    CLI_MALFORMED_OUTPUT as CLI_MALFORMED_OUTPUT,
)
from tempest_agents.genai._cli_runtime import (
    CLI_NOT_AUTHENTICATED as CLI_NOT_AUTHENTICATED,
)
from tempest_agents.genai._cli_runtime import (
    CLI_PROVIDERS as CLI_PROVIDERS,
)
from tempest_agents.genai._cli_runtime import (
    CLI_RATE_LIMITED as CLI_RATE_LIMITED,
)
from tempest_agents.genai._cli_runtime import (
    CLI_TIMEOUT as CLI_TIMEOUT,
)
from tempest_agents.genai._cli_runtime import (
    DEFAULT_CLI_ENV_ALLOWLIST as DEFAULT_CLI_ENV_ALLOWLIST,
)
from tempest_agents.genai._cli_runtime import (
    DEFAULT_CLI_MAX_OUTPUT_BYTES as DEFAULT_CLI_MAX_OUTPUT_BYTES,
)
from tempest_agents.genai._cli_runtime import (
    DEFAULT_CLI_TIMEOUT as DEFAULT_CLI_TIMEOUT,
)
from tempest_agents.genai._cli_runtime import (
    CLIProcessResult as CLIProcessResult,
)
from tempest_agents.genai._cli_runtime import (
    CLIProvider as CLIProvider,
)
from tempest_agents.genai._cli_runtime import (
    CLIRunner as CLIRunner,
)
from tempest_agents.genai._cli_runtime import (
    SubprocessCLIRunner as SubprocessCLIRunner,
)
from tempest_agents.genai._cli_runtime import (
    _classify_failure,
    _excerpt,
    _merge_system_prompts,
    _parse_json_envelope,
    _validate_cwd,
)
from tempest_agents.genai._cli_runtime import (
    build_cli_env as build_cli_env,
)
from tempest_agents.genai._cli_runtime import (
    format_cli_messages as format_cli_messages,
)
from tempest_agents.genai._cli_runtime import (
    resolve_cli_binary as resolve_cli_binary,
)
from tempest_agents.genai.completion import (
    Effort,
    StopReason,
    StructuredCompletion,
    build_structured_completion,
)
from tempest_agents.genai.schemas import GenerationConfig
from tempest_agents.genai.tokens import TokenUsage

StructuredT = TypeVar("StructuredT", bound=BaseModel)


class CLIGenerator(ABC):
    """Base adapter for non-interactive local CLI text generators.

    Implements :class:`~tempest_agents.agents.protocols.ChatBackend` and
    :class:`~tempest_agents.genai.completion.StructuredCompletionBackend`.
    """

    provider: CLIProvider
    default_binary: str

    def __init__(
        self,
        *,
        binary: str | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
        effort: Effort | None = None,
        timeout: float = DEFAULT_CLI_TIMEOUT,
        cwd: str | Path | None = None,
        allow_tools: bool = False,
        env_allowlist: AbstractSet[str] = DEFAULT_CLI_ENV_ALLOWLIST,
        extra_env: Mapping[str, str] | None = None,
        runner: CLIRunner | None = None,
        which: Callable[[str], str | None] | None = None,
    ) -> None:
        """Configure a local CLI generator.

        Args:
            binary (str | None): Executable name or path. Defaults to the
                adapter's standard binary (``"claude"`` or ``"agy"``).
            model (str | None): Optional model name or alias passed to the CLI.
            system_prompt (str | None): Default system instructions prepended
                to every call.
            effort (Effort | None): Optional default reasoning effort level.
            timeout (float): Per-call timeout in seconds (must be positive).
            cwd (str | Path | None): Optional working directory for the CLI.
            allow_tools (bool): Keep ``False`` (default) to disable or sandbox
                CLI tools.
            env_allowlist (AbstractSet[str]): Parent env vars forwarded to the
                subprocess.
            extra_env (Mapping[str, str] | None): Extra explicit env vars.
            runner (CLIRunner | None): Subprocess runner override for tests.
            which (Callable[[str], str | None] | None): Executable lookup
                override for tests.

        Raises:
            InvalidInputError: When ``timeout`` is not positive or ``cwd`` is
                invalid.
        """
        if timeout <= 0:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                "timeout must be positive",
                code=CLI_INVALID_INPUT,
            )
        self.binary: str = binary or self.default_binary
        self.model: str | None = model
        self.system_prompt: str | None = system_prompt
        self.effort: Effort | None = effort
        self.timeout: float = timeout
        self.cwd: str | None = _validate_cwd(cwd)
        self.allow_tools: bool = allow_tools
        self.env_allowlist: frozenset[str] = frozenset(env_allowlist)
        self.extra_env: dict[str, str] | None = (
            dict(extra_env) if extra_env is not None else None
        )
        self._runner: CLIRunner = runner or SubprocessCLIRunner()
        self._which: Callable[[str], str | None] | None = which

    @abstractmethod
    def _build_invocation(
        self,
        resolved_binary: str,
        prompt: str,
        *,
        system: str | None,
        effort: Effort | None,
        json_schema: str | None,
    ) -> tuple[tuple[str, ...], str]:
        """Return ``(argv, stdin)`` for a single CLI invocation."""

    async def _invoke(
        self,
        prompt: str,
        *,
        system: str | None,
        effort: Effort | None,
        json_schema: str | None,
    ) -> tuple[str, TokenUsage | None, StopReason, str | None]:
        """Resolve the binary, sanitize env, execute the CLI and parse JSON."""
        env = build_cli_env(allowlist=self.env_allowlist, extra_env=self.extra_env)
        resolved_binary = resolve_cli_binary(
            self.binary,
            env=env,
            which=self._which,
        )
        argv, stdin_text = self._build_invocation(
            resolved_binary,
            prompt,
            system=system,
            effort=effort,
            json_schema=json_schema,
        )
        result = await self._runner.run(
            argv,
            stdin=stdin_text,
            cwd=self.cwd,
            env=env,
            timeout=self.timeout,
        )
        if result.timed_out:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"{self.provider} CLI timed out after {self.timeout:.1f}s.",
                code=CLI_TIMEOUT,
                details={
                    "cli": self.provider,
                    "timeout_seconds": self.timeout,
                    "stderr": _excerpt(result.stderr),
                },
            )
        if result.returncode != 0:
            raise _classify_failure(
                self.provider,
                result.returncode,
                result.stdout,
                result.stderr,
            )
        return _parse_json_envelope(
            self.provider,
            result.stdout,
            result.stderr,
            result.returncode,
        )

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        effort: Effort | None = None,
    ) -> str:
        """Generate text for a single prompt via the configured CLI.

        Args:
            prompt (str): User prompt text.
            system (str | None): Optional per-call system prompt.
            effort (Effort | None): Optional reasoning effort override.

        Returns:
            str: The CLI response text.

        Raises:
            InvalidInputError: When ``prompt`` is blank, output is malformed,
                the process exits non-zero or times out.
            NotFoundError: When the CLI executable is missing.
            UnauthorizedError: When the CLI is not signed in.
            TooManyRequestsError: When the CLI reports a rate or quota limit.
        """
        cleaned = prompt.strip()
        if not cleaned:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                "prompt must not be empty",
                code=CLI_INVALID_INPUT,
            )
        merged_system = _merge_system_prompts(self.system_prompt, system)
        text, _, _, _ = await self._invoke(
            cleaned,
            system=merged_system,
            effort=effort or self.effort,
            json_schema=None,
        )
        return text

    async def chat(self, messages: list[dict[str, Any]], /) -> str:
        """Return the CLI reply for a chat message list.

        Matches :class:`~tempest_agents.agents.protocols.ChatBackend` so this
        adapter plugs directly into :class:`~tempest_agents.agents.Agent`.

        Args:
            messages (list[dict[str, Any]]): Conversation turns, oldest first.

        Returns:
            str: The reply text.
        """
        message_system, prompt = format_cli_messages(messages)
        merged_system = _merge_system_prompts(self.system_prompt, message_system)
        text, _, _, _ = await self._invoke(
            prompt,
            system=merged_system,
            effort=self.effort,
            json_schema=None,
        )
        return text

    async def complete_structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[StructuredT],
        *,
        effort: Effort | None = None,
        cache_system: bool = False,
        max_tokens: int | None = None,
        config: GenerationConfig | None = None,
        **kwargs: Any,
    ) -> StructuredCompletion[StructuredT]:
        """Generate a JSON response constrained to ``schema``.

        Implements
        :class:`~tempest_agents.genai.completion.StructuredCompletionBackend`.
        ``cache_system``, ``max_tokens``, ``config`` and extra ``kwargs`` are
        accepted for protocol compatibility and ignored because the local CLIs
        do not expose matching flags.

        Args:
            messages (list[dict[str, Any]]): Chat conversation turns.
            schema (type[StructuredT]): Pydantic model to validate against.
            effort (Effort | None): Optional reasoning effort override.
            cache_system (bool): Accepted for protocol compatibility.
            max_tokens (int | None): Accepted for protocol compatibility.
            config (GenerationConfig | None): Accepted for protocol
                compatibility.
            **kwargs (Any): Ignored for protocol compatibility.

        Returns:
            StructuredCompletion[StructuredT]: Validated outcome, raw text,
            token usage and stop reason.
        """
        del cache_system, max_tokens, config, kwargs
        message_system, prompt = format_cli_messages(messages)
        merged_system = _merge_system_prompts(self.system_prompt, message_system)
        json_schema = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        text, usage, stop_reason, raw_stop = await self._invoke(
            prompt,
            system=merged_system,
            effort=effort or self.effort,
            json_schema=json_schema,
        )
        return build_structured_completion(
            text,
            schema,
            usage=usage,
            stop_reason=stop_reason,
            provider_stop_reason=raw_stop,
        )

    async def chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[StructuredT],
        *,
        effort: Effort | None = None,
    ) -> StructuredT:
        """Return a validated instance of ``schema`` from the CLI.

        Args:
            messages (list[dict[str, Any]]): Chat conversation turns.
            schema (type[StructuredT]): Pydantic model to produce.
            effort (Effort | None): Optional reasoning effort override.

        Returns:
            StructuredT: The validated instance.

        Raises:
            ValueError: When the CLI did not produce a valid instance.
        """
        completion = await self.complete_structured(
            messages,
            schema,
            effort=effort,
        )
        if completion.output is not None:
            return completion.output
        if completion.error is not None:
            raise completion.error
        raise ValueError(
            f"{self.provider} CLI stopped with {completion.stop_reason!r} "
            "before returning a structured output."
        )


class ClaudeCLIGenerator(CLIGenerator):
    """Adapter for the local ``claude`` (Claude Code) CLI.

    Runs ``claude -p --output-format json --no-session-persistence
    --permission-prompts none``. When ``allow_tools`` is ``False`` (default),
    adds ``--tools ""`` and ``--safe-mode`` so customizations, hooks, MCP
    servers and built-in tools stay disabled while local subscription auth
    continues to work.
    """

    provider: CLIProvider = "claude"
    default_binary: str = "claude"

    def _build_invocation(
        self,
        resolved_binary: str,
        prompt: str,
        *,
        system: str | None,
        effort: Effort | None,
        json_schema: str | None,
    ) -> tuple[tuple[str, ...], str]:
        """Build the ``claude`` command vector and stdin payload."""
        argv: list[str] = [
            resolved_binary,
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--permission-prompts",
            "none",
        ]
        if not self.allow_tools:
            argv.extend(["--tools", "", "--safe-mode"])
        if self.model:
            argv.extend(["--model", self.model])
        if effort is not None:
            argv.extend(["--effort", effort])
        if system:
            argv.extend(["--system-prompt", system])
        if json_schema is not None:
            argv.extend(["--json-schema", json_schema])
        return tuple(argv), prompt


class AgyCLIGenerator(CLIGenerator):
    """Adapter for the local ``agy`` (Antigravity) CLI.

    Runs ``agy --output-format json --disable-slash-commands
    --print-timeout <N>s`` with the prompt on ``stdin``, which is what puts
    ``agy`` in print mode. ``-p`` is left out on purpose: unlike in
    ``claude``, it takes the prompt as its value, so ``agy`` read the next
    flag as the prompt and exited with status 2. When ``allow_tools`` is
    ``False`` (default), adds ``--sandbox``. Because ``agy`` has no dedicated
    ``--system-prompt`` flag, system instructions are prepended to the
    ``stdin`` payload.
    """

    provider: CLIProvider = "agy"
    default_binary: str = "agy"

    def _build_invocation(
        self,
        resolved_binary: str,
        prompt: str,
        *,
        system: str | None,
        effort: Effort | None,
        json_schema: str | None,
    ) -> tuple[tuple[str, ...], str]:
        """Build the ``agy`` command vector and stdin payload."""
        timeout_seconds = max(1, int(self.timeout))
        argv: list[str] = [
            resolved_binary,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout_seconds}s",
        ]
        if not self.allow_tools:
            argv.append("--sandbox")
        if self.model:
            argv.extend(["--model", self.model])
        if effort is not None:
            argv.extend(["--effort", effort])
        if json_schema is not None:
            argv.extend(["--json-schema", json_schema])
        stdin_text = f"System instructions:\n{system}\n\n{prompt}" if system else prompt
        return tuple(argv), stdin_text


def cli_generator(
    provider: CLIProvider,
    *,
    binary: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    effort: Effort | None = None,
    timeout: float = DEFAULT_CLI_TIMEOUT,
    cwd: str | Path | None = None,
    allow_tools: bool = False,
    env_allowlist: AbstractSet[str] = DEFAULT_CLI_ENV_ALLOWLIST,
    extra_env: Mapping[str, str] | None = None,
    runner: CLIRunner | None = None,
    which: Callable[[str], str | None] | None = None,
) -> CLIGenerator:
    """Build a CLI generator for ``"claude"`` or ``"agy"``.

    Args:
        provider (CLIProvider): CLI provider name.
        binary (str | None): Executable name or path override.
        model (str | None): Optional model name or alias.
        system_prompt (str | None): Optional default system prompt.
        effort (Effort | None): Optional default reasoning effort level.
        timeout (float): Per-call timeout in seconds.
        cwd (str | Path | None): Optional working directory.
        allow_tools (bool): Keep ``False`` (default) to disable/sandbox tools.
        env_allowlist (AbstractSet[str]): Allowed parent env var names.
        extra_env (Mapping[str, str] | None): Optional explicit env overrides.
        runner (CLIRunner | None): Subprocess runner override for tests.
        which (Callable[[str], str | None] | None): Binary lookup override.

    Returns:
        CLIGenerator: :class:`ClaudeCLIGenerator` or :class:`AgyCLIGenerator`.

    Raises:
        InvalidInputError: When ``provider`` is not in :data:`CLI_PROVIDERS`.
    """
    if provider == "claude":
        return ClaudeCLIGenerator(
            binary=binary,
            model=model,
            system_prompt=system_prompt,
            effort=effort,
            timeout=timeout,
            cwd=cwd,
            allow_tools=allow_tools,
            env_allowlist=env_allowlist,
            extra_env=extra_env,
            runner=runner,
            which=which,
        )
    if provider == "agy":
        return AgyCLIGenerator(
            binary=binary,
            model=model,
            system_prompt=system_prompt,
            effort=effort,
            timeout=timeout,
            cwd=cwd,
            allow_tools=allow_tools,
            env_allowlist=env_allowlist,
            extra_env=extra_env,
            runner=runner,
            which=which,
        )
    raise make_error(
        ErrorKindEnum.INVALID_INPUT,
        f"unknown CLI provider {provider!r}; expected one of "
        f"{', '.join(CLI_PROVIDERS)}.",
        code=CLI_INVALID_INPUT,
    )


__all__: list[str] = [
    "CLI_BINARY_NOT_FOUND",
    "CLI_EXIT_ERROR",
    "CLI_INVALID_INPUT",
    "CLI_MALFORMED_OUTPUT",
    "CLI_NOT_AUTHENTICATED",
    "CLI_PROVIDERS",
    "CLI_RATE_LIMITED",
    "CLI_TIMEOUT",
    "DEFAULT_CLI_ENV_ALLOWLIST",
    "DEFAULT_CLI_MAX_OUTPUT_BYTES",
    "DEFAULT_CLI_TIMEOUT",
    "AgyCLIGenerator",
    "CLIGenerator",
    "CLIProcessResult",
    "CLIProvider",
    "CLIRunner",
    "ClaudeCLIGenerator",
    "SubprocessCLIRunner",
    "build_cli_env",
    "cli_generator",
    "format_cli_messages",
    "resolve_cli_binary",
]
