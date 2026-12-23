"""Failures of a decision backend, as opposed to bad input from the caller."""

from __future__ import annotations


class DecisionBackendError(Exception):
    """A decision backend failed or answered something that cannot be trusted.

    Covers transport failures and invalid data coming *from* a model or a
    server: a missing question, probabilities that are not finite or do not
    sum to one, a body of the wrong shape. Invalid input from the caller is
    not this error; it is built through
    :func:`tempest_agents.errors.make_error` with ``INVALID_INPUT``.

    It is not a ``ValueError`` on purpose: raised inside a Pydantic
    validator it propagates as is instead of becoming a ``ValidationError``.
    """


__all__: list[str] = [
    "DecisionBackendError",
]
