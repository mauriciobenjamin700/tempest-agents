"""Test doubles for CLI-backed generators, with no binary or network needed.

Mirrors :mod:`tempest_agents.agents.testing` for the CLI adapters in
:mod:`tempest_agents.genai.cli`. Script subprocess responses, plug
:class:`FakeCLIRunner` and :func:`fake_which` into
:class:`~tempest_agents.genai.ClaudeCLIGenerator` or
:class:`~tempest_agents.genai.AgyCLIGenerator`, and assert on the exact
``argv``, ``stdin``, ``cwd``, ``env`` and ``timeout`` recorded.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from tempest_agents.genai.cli import CLIProcessResult


@dataclass(frozen=True)
class RecordedCLICall:
    """Snapshot of one call received by :class:`FakeCLIRunner`.

    Attributes:
        argv (tuple[str, ...]): Command vector passed to the runner.
        stdin (str): Prompt text written to standard input.
        cwd (str | None): Working directory requested for the subprocess.
        env (dict[str, str]): Copy of the sanitized environment dict.
        timeout (float): Timeout in seconds.
    """

    argv: tuple[str, ...]
    stdin: str
    cwd: str | None
    env: dict[str, str]
    timeout: float


def cli_json_reply(
    text: str = "",
    *,
    usage: Mapping[str, int] | None = None,
    structured_output: object | None = None,
    stop_reason: str = "end_turn",
    is_error: bool = False,
) -> CLIProcessResult:
    """Build a scripted JSON CLI response matching ``claude`` and ``agy``.

    Args:
        text (str): Reply text placed in ``result``.
        usage (Mapping[str, int] | None): Optional token usage mapping.
        structured_output (object | None): Optional structured JSON payload.
        stop_reason (str): Raw stop reason string.
        is_error (bool): Mark the envelope as an error.

    Returns:
        CLIProcessResult: Exit code ``0`` with the serialized JSON envelope.
    """
    payload: dict[str, object] = {
        "type": "result",
        "subtype": "error" if is_error else "success",
        "is_error": is_error,
        "result": text,
        "stop_reason": stop_reason,
    }
    if usage is not None:
        payload["usage"] = dict(usage)
    if structured_output is not None:
        payload["structured_output"] = structured_output
    return CLIProcessResult(
        returncode=0,
        stdout=json.dumps(payload, ensure_ascii=False),
        stderr="",
    )


def cli_error_reply(
    stderr: str,
    *,
    returncode: int = 1,
    stdout: str = "",
) -> CLIProcessResult:
    """Build a scripted non-zero CLI failure.

    Args:
        stderr (str): Error text placed on stderr.
        returncode (int): Exit status (non-zero).
        stdout (str): Optional stdout text.

    Returns:
        CLIProcessResult: Failed subprocess result.
    """
    return CLIProcessResult(returncode=returncode, stdout=stdout, stderr=stderr)


def cli_timeout_reply(stderr: str = "timed out") -> CLIProcessResult:
    """Build a scripted timeout result.

    Args:
        stderr (str): Optional timeout description.

    Returns:
        CLIProcessResult: Timed-out subprocess result.
    """
    return CLIProcessResult(returncode=-1, stdout="", stderr=stderr, timed_out=True)


def fake_which(
    mapping: Mapping[str, str | None] | None = None,
) -> Callable[[str], str | None]:
    """Create a deterministic executable lookup function for tests.

    Args:
        mapping (Mapping[str, str | None] | None): Binary name to path map.
            When ``None``, returns ``f"/fake/bin/{name}"`` for every lookup.

    Returns:
        Callable[[str], str | None]: Lookup compatible with ``which=``.
    """

    def _lookup(name: str) -> str | None:
        if mapping is None:
            return f"/fake/bin/{name}"
        return mapping.get(name)

    return _lookup


class FakeCLIRunner:
    """In-memory CLI runner that replays scripted subprocess outcomes.

    Attributes:
        calls (list[RecordedCLICall]): Every call received, in order.
    """

    def __init__(
        self,
        script: Sequence[CLIProcessResult],
        *,
        repeat_last: bool = False,
    ) -> None:
        """Configure the scripted runner.

        Args:
            script (Sequence[CLIProcessResult]): Outcomes returned in order.
            repeat_last (bool): Keep replaying the last entry once reached.
        """
        self._script: list[CLIProcessResult] = list(script)
        self._repeat_last: bool = repeat_last
        self.calls: list[RecordedCLICall] = []

    async def run(
        self,
        argv: tuple[str, ...],
        *,
        stdin: str,
        cwd: str | None,
        env: dict[str, str],
        timeout: float,
    ) -> CLIProcessResult:
        """Record the invocation and return the next scripted outcome.

        Args:
            argv (tuple[str, ...]): Command vector.
            stdin (str): Prompt text.
            cwd (str | None): Working directory.
            env (dict[str, str]): Sanitized environment dict.
            timeout (float): Timeout in seconds.

        Returns:
            CLIProcessResult: Next scripted result.

        Raises:
            AssertionError: When the script is already exhausted.
        """
        self.calls.append(
            RecordedCLICall(
                argv=tuple(argv),
                stdin=stdin,
                cwd=cwd,
                env=dict(env),
                timeout=timeout,
            )
        )
        if not self._script:
            raise AssertionError("FakeCLIRunner script is exhausted")
        if self._repeat_last and len(self._script) == 1:
            return self._script[0]
        return self._script.pop(0)

    @property
    def exhausted(self) -> bool:
        """Return whether every scripted outcome has been consumed."""
        return not self._script


__all__: list[str] = [
    "FakeCLIRunner",
    "RecordedCLICall",
    "cli_error_reply",
    "cli_json_reply",
    "cli_timeout_reply",
    "fake_which",
]
