"""Subprocess execution, env sanitization and JSON parsing for CLI adapters.

Split out of :mod:`tempest_agents.genai.cli` so each module stays well below
the repository's 1000-line ceiling. All public symbols are re-exported from
:mod:`tempest_agents.genai.cli` and :mod:`tempest_agents.genai`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from tempest_agents.errors import ErrorKindEnum, make_error
from tempest_agents.genai.completion import StopReason
from tempest_agents.genai.tokens import TokenUsage

CLIProvider = Literal["claude", "agy"]
"""Supported local CLI providers."""

CLI_PROVIDERS: Final[tuple[CLIProvider, ...]] = ("claude", "agy")
"""Runtime values of :data:`CLIProvider`."""

DEFAULT_CLI_TIMEOUT: Final[float] = 120.0
"""Default per-call subprocess timeout in seconds."""

DEFAULT_CLI_MAX_OUTPUT_BYTES: Final[int] = 10 * 1024 * 1024
"""Safety ceiling in bytes for decoded ``stdout`` or ``stderr``."""

CLI_BINARY_NOT_FOUND: Final[str] = "cli_binary_not_found"
"""Error code raised when the CLI executable is not on ``PATH``."""

CLI_NOT_AUTHENTICATED: Final[str] = "cli_not_authenticated"
"""Error code raised when the CLI reports missing or expired local auth."""

CLI_RATE_LIMITED: Final[str] = "cli_rate_limited"
"""Error code raised when the CLI reports a quota or rate-limit failure."""

CLI_TIMEOUT: Final[str] = "cli_timeout"
"""Error code raised when the CLI process exceeds its configured timeout."""

CLI_EXIT_ERROR: Final[str] = "cli_exit_error"
"""Error code raised when the CLI exits non-zero or returns ``is_error``."""

CLI_MALFORMED_OUTPUT: Final[str] = "cli_malformed_output"
"""Error code raised when the CLI output cannot be parsed as expected JSON."""

CLI_INVALID_INPUT: Final[str] = "cli_invalid_input"
"""Error code raised for invalid configuration or empty prompt/messages."""

DEFAULT_CLI_ENV_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "TERM",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NODE_EXTRA_CA_CERTS",
    },
)
"""Environment variable names forwarded to the CLI subprocess by default.

Deliberately excludes API keys, tokens, cloud credentials and application
secrets so a parent service never leaks them into a local CLI session.
"""

_AUTH_ERROR_MARKERS: Final[tuple[str, ...]] = (
    "not logged in",
    "please log in",
    "login required",
    "run `claude login`",
    "run `claude auth login`",
    "run `agy login`",
    "authentication required",
    "not authenticated",
    "invalid api key",
    "unauthorized",
    "sign in required",
    "please sign in",
    "auth token expired",
    "session expired",
)

_RATE_LIMIT_MARKERS: Final[tuple[str, ...]] = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "quota exceeded",
    "usage limit",
)

_STOP_REASON_MAP: Final[dict[str, StopReason]] = {
    "end_turn": "end",
    "stop": "end",
    "stop_sequence": "end",
    "success": "end",
    "max_tokens": "max_tokens",
    "length": "max_tokens",
    "refusal": "refusal",
    "content_filter": "refusal",
    "tool_use": "tool_use",
}

_MAX_ERROR_EXCERPT_CHARS: Final[int] = 500


@dataclass(frozen=True)
class CLIProcessResult:
    """Outcome of a single CLI subprocess invocation.

    Attributes:
        returncode (int): Process exit status. Ignored when ``timed_out`` is
            ``True``.
        stdout (str): Captured standard output decoded as UTF-8.
        stderr (str): Captured standard error decoded as UTF-8.
        timed_out (bool): Whether execution exceeded the configured timeout.
    """

    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class CLIRunner(Protocol):
    """Execution boundary for running a CLI binary.

    Inject a fake implementation (such as
    :class:`~tempest_agents.genai.cli_testing.FakeCLIRunner`) in unit tests
    so no real binary or network access is required.
    """

    async def run(
        self,
        argv: tuple[str, ...],
        *,
        stdin: str,
        cwd: str | None,
        env: dict[str, str],
        timeout: float,
    ) -> CLIProcessResult:
        """Execute ``argv`` with explicit ``stdin``, ``cwd``, ``env`` and timeout.

        Args:
            argv (tuple[str, ...]): Executable path followed by explicit flags.
            stdin (str): Prompt text written to standard input.
            cwd (str | None): Working directory for the child process.
            env (dict[str, str]): Sanitized environment mapping.
            timeout (float): Maximum runtime in seconds.

        Returns:
            CLIProcessResult: Captured exit code, stdout, stderr and timeout flag.
        """
        ...


class SubprocessCLIRunner:
    """Run CLI binaries with :func:`asyncio.create_subprocess_exec`.

    Never invokes a shell, bounds decoded output size, and kills the child
    process if the timeout expires or the awaiting task is cancelled.
    """

    def __init__(self, *, max_output_bytes: int = DEFAULT_CLI_MAX_OUTPUT_BYTES) -> None:
        """Configure the subprocess runner.

        Args:
            max_output_bytes (int): Maximum bytes kept per output stream.

        Raises:
            InvalidInputError: When ``max_output_bytes`` is not positive.
        """
        if max_output_bytes <= 0:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                "max_output_bytes must be positive",
                code=CLI_INVALID_INPUT,
            )
        self._max_output_bytes: int = max_output_bytes

    async def run(
        self,
        argv: tuple[str, ...],
        *,
        stdin: str,
        cwd: str | None,
        env: dict[str, str],
        timeout: float,
    ) -> CLIProcessResult:
        """Execute ``argv`` without a shell and enforce ``timeout``.

        Args:
            argv (tuple[str, ...]): Executable path followed by explicit flags.
            stdin (str): Prompt text written to standard input.
            cwd (str | None): Working directory for the child process.
            env (dict[str, str]): Sanitized environment mapping.
            timeout (float): Maximum runtime in seconds.

        Returns:
            CLIProcessResult: Captured output and exit status.
        """
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
        )
        encoded_stdin = stdin.encode("utf-8")
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(input=encoded_stdin),
                timeout=timeout,
            )
        except TimeoutError:
            await _terminate_process(process)
            return CLIProcessResult(
                returncode=-1,
                stdout="",
                stderr=f"process timed out after {timeout:.1f}s",
                timed_out=True,
            )
        except asyncio.CancelledError:
            await _terminate_process(process)
            raise

        stdout_text = stdout_bytes[: self._max_output_bytes].decode(
            "utf-8",
            errors="replace",
        )
        stderr_text = stderr_bytes[: self._max_output_bytes].decode(
            "utf-8",
            errors="replace",
        )
        return CLIProcessResult(
            returncode=process.returncode if process.returncode is not None else -1,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=False,
        )


async def _terminate_process(process: asyncio.subprocess.Process) -> None:
    """Stop a subprocess cleanly, escalating to ``SIGKILL`` if needed."""
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=2.0)
        return
    except TimeoutError:
        pass
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(ProcessLookupError):
        await process.wait()


def build_cli_env(
    *,
    source: Mapping[str, str] | None = None,
    allowlist: AbstractSet[str] = DEFAULT_CLI_ENV_ALLOWLIST,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a sanitized environment dictionary for a CLI subprocess.

    Only keys listed in ``allowlist`` are copied from ``source`` (defaulting
    to :data:`os.environ`). Explicit ``extra_env`` entries are layered on top
    after validation.

    Args:
        source (Mapping[str, str] | None): Source environment mapping.
        allowlist (AbstractSet[str]): Allowed variable names from ``source``.
        extra_env (Mapping[str, str] | None): Optional explicit overrides.

    Returns:
        dict[str, str]: Minimal environment dictionary safe to pass to
        :func:`asyncio.create_subprocess_exec`.

    Raises:
        InvalidInputError: When an ``extra_env`` key or value contains a null
            byte or an empty key.
    """
    env_source = os.environ if source is None else source
    sanitized: dict[str, str] = {
        key: env_source[key] for key in allowlist if key in env_source
    }
    if extra_env is not None:
        for key, value in extra_env.items():
            if not key or "\x00" in key or "\x00" in value:
                raise make_error(
                    ErrorKindEnum.INVALID_INPUT,
                    f"invalid environment entry for CLI subprocess: {key!r}",
                    code=CLI_INVALID_INPUT,
                )
            sanitized[key] = value
    return sanitized


def resolve_cli_binary(
    binary: str,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] | None = None,
) -> str:
    """Resolve the absolute path of a CLI executable via ``shutil.which``.

    Args:
        binary (str): Executable name (e.g. ``"claude"``) or path.
        env (Mapping[str, str] | None): Environment providing ``PATH`` when
            ``which`` is not injected.
        which (Callable[[str], str | None] | None): Optional lookup override
            for unit tests.

    Returns:
        str: Resolved path to the executable.

    Raises:
        InvalidInputError: When ``binary`` is empty or contains a null byte.
        NotFoundError: When the executable cannot be found.
    """
    cleaned = binary.strip()
    if not cleaned or "\x00" in cleaned:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"invalid CLI binary name: {binary!r}",
            code=CLI_INVALID_INPUT,
        )
    if which is not None:
        resolved = which(cleaned)
    else:
        search_path = env.get("PATH") if env is not None else None
        resolved = shutil.which(cleaned, path=search_path)
    if not resolved:
        raise make_error(
            ErrorKindEnum.NOT_FOUND,
            f"CLI binary {cleaned!r} was not found on PATH; install it and "
            "sign in locally before using this adapter.",
            code=CLI_BINARY_NOT_FOUND,
            details={"binary": cleaned},
        )
    return resolved


def _extract_content_text(content: object) -> str:
    """Flatten a message ``content`` string or block list into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def format_cli_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[str | None, str]:
    """Split chat messages into ``(system_prompt, user_prompt)`` for a CLI.

    Args:
        messages (Sequence[dict[str, Any]]): Chat conversation turns.

    Returns:
        tuple[str | None, str]: Combined system instructions (or ``None``) and
        formatted prompt text.

    Raises:
        InvalidInputError: When ``messages`` is empty or contains no prompt
            content.
    """
    if not messages:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            "messages must not be empty",
            code=CLI_INVALID_INPUT,
        )
    system_parts: list[str] = []
    conversation: list[tuple[str, str]] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower()
        text = _extract_content_text(message.get("content", "")).strip()
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        else:
            conversation.append((role, text))

    if not conversation:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            "messages must include at least one non-empty non-system turn",
            code=CLI_INVALID_INPUT,
        )

    system_prompt = "\n\n".join(system_parts) if system_parts else None
    if len(conversation) == 1 and conversation[0][0] == "user":
        return system_prompt, conversation[0][1]

    formatted_turns = [f"{role.capitalize()}: {text}" for role, text in conversation]
    return system_prompt, "\n\n".join(formatted_turns)


def _excerpt(text: str) -> str:
    """Trim diagnostic text to a bounded single-field excerpt."""
    stripped = text.strip()
    if len(stripped) <= _MAX_ERROR_EXCERPT_CHARS:
        return stripped
    return stripped[:_MAX_ERROR_EXCERPT_CHARS] + "..."


def _classify_failure(
    provider: CLIProvider,
    returncode: int,
    stdout: str,
    stderr: str,
) -> BaseException:
    """Build a typed domain error for a failed CLI invocation."""
    combined = f"{stderr}\n{stdout}".lower()
    details: dict[str, object] = {
        "cli": provider,
        "returncode": returncode,
        "stderr": _excerpt(stderr),
    }
    if any(marker in combined for marker in _AUTH_ERROR_MARKERS):
        return make_error(
            ErrorKindEnum.UNAUTHORIZED,
            f"{provider} CLI is not authenticated; sign in locally and retry.",
            code=CLI_NOT_AUTHENTICATED,
            details=details,
        )
    if any(marker in combined for marker in _RATE_LIMIT_MARKERS):
        return make_error(
            ErrorKindEnum.TOO_MANY_REQUESTS,
            f"{provider} CLI reported a rate or quota limit.",
            code=CLI_RATE_LIMITED,
            details=details,
        )
    reason = _excerpt(stderr) or _excerpt(stdout) or "unknown error"
    return make_error(
        ErrorKindEnum.INVALID_INPUT,
        f"{provider} CLI exited with status {returncode}: {reason}",
        code=CLI_EXIT_ERROR,
        details=details,
    )


def _as_int(value: object) -> int:
    """Convert a non-bool integer field, defaulting to ``0``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _parse_token_usage(payload: object) -> TokenUsage | None:
    """Extract :class:`TokenUsage` from a CLI JSON ``usage`` object."""
    if not isinstance(payload, dict):
        return None
    input_tokens = _as_int(payload.get("input_tokens"))
    output_tokens = _as_int(payload.get("output_tokens"))
    cache_hit = _as_int(payload.get("cache_read_input_tokens"))
    cache_write = _as_int(payload.get("cache_creation_input_tokens"))
    reported_total = payload.get("total_tokens")
    total_tokens = (
        reported_total
        if isinstance(reported_total, int) and not isinstance(reported_total, bool)
        else input_tokens + output_tokens
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cache_hit_tokens=cache_hit,
        cache_write_tokens=cache_write,
    )


def _normalize_stop_reason(raw: object) -> tuple[StopReason, str | None]:
    """Normalize a CLI stop reason into :data:`StopReason`."""
    if not isinstance(raw, str) or not raw.strip():
        return "end", None
    cleaned = raw.strip()
    return _STOP_REASON_MAP.get(cleaned.lower(), "other"), cleaned


def _parse_json_envelope(
    provider: CLIProvider,
    stdout: str,
    stderr: str,
    returncode: int,
) -> tuple[str, TokenUsage | None, StopReason, str | None]:
    """Parse structured JSON output returned by ``claude`` or ``agy``."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"{provider} CLI returned malformed JSON output: {exc.msg}",
            code=CLI_MALFORMED_OUTPUT,
            details={
                "cli": provider,
                "stdout": _excerpt(stdout),
                "stderr": _excerpt(stderr),
            },
        ) from exc

    if not isinstance(data, dict):
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"{provider} CLI returned unexpected JSON root type "
            f"{type(data).__name__}; expected object.",
            code=CLI_MALFORMED_OUTPUT,
            details={"cli": provider, "stdout": _excerpt(stdout)},
        )

    if data.get("is_error") is True:
        error_text = _extract_content_text(
            data.get("result") or data.get("error") or data.get("message") or "",
        )
        raise _classify_failure(provider, returncode, error_text, stderr)

    if "error" in data and data["error"] and "result" not in data:
        error_payload = data["error"]
        error_text = (
            error_payload.get("message", "")
            if isinstance(error_payload, dict)
            else str(error_payload)
        )
        raise _classify_failure(provider, returncode, str(error_text), stderr)

    structured = data.get("structured_output")
    text: str | None = None
    if structured is not None:
        text = json.dumps(structured, ensure_ascii=False)
    else:
        for key in ("result", "response", "text", "output", "content", "message"):
            if key in data and isinstance(data[key], str):
                text = data[key]
                break

    if text is None:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"{provider} CLI JSON output did not contain a supported text field.",
            code=CLI_MALFORMED_OUTPUT,
            details={
                "cli": provider,
                "keys": sorted(str(key) for key in data),
            },
        )

    usage = _parse_token_usage(data.get("usage"))
    stop_reason, raw_stop = _normalize_stop_reason(
        data.get("stop_reason") or data.get("subtype"),
    )
    return text, usage, stop_reason, raw_stop


def _validate_cwd(cwd: str | Path | None) -> str | None:
    """Validate and normalize the optional subprocess working directory."""
    if cwd is None:
        return None
    normalized = str(cwd).strip()
    if not normalized or "\x00" in normalized:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"invalid cwd for CLI subprocess: {cwd!r}",
            code=CLI_INVALID_INPUT,
        )
    return normalized


def _merge_system_prompts(
    default_system: str | None,
    message_system: str | None,
) -> str | None:
    """Combine adapter default and per-call system instructions."""
    parts = [p for p in (default_system, message_system) if p and p.strip()]
    return "\n\n".join(parts) if parts else None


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
    "CLIProcessResult",
    "CLIProvider",
    "CLIRunner",
    "SubprocessCLIRunner",
    "build_cli_env",
    "format_cli_messages",
    "resolve_cli_binary",
]
