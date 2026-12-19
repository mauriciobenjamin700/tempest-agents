"""Guard: ``tempest_agents.errors`` re-exports ``tempest-common``, it does not copy it.

Since 0.1.1 (issue #1104 of the SDK) the error family and its registries live
in ``tempest_common.errors``, in the pattern of the SDK's
``tests/test_common_reexport_guard.py``. Two properties keep it honest:

* every public name of ``tempest_agents.errors`` **is** the
  ``tempest-common`` object (``is``, not ``==``). The registries are shared
  state: a copied ``register_error_factory`` would write one dict while the
  core's ``make_error`` reads another, and the SDK's 4xx would disappear.
* the module defines no class or function of its own, so a divergent copy
  cannot come back next to the re-export.
"""

from __future__ import annotations

import ast
import inspect
from types import ModuleType

import tempest_common.errors as common_errors

import tempest_agents.errors as agents_errors

ALIASES: dict[str, str] = {"TempestAgentsError": "TempestError"}
"""Name published by ``tempest-agents`` -> the ``tempest-common`` name it is."""


def not_shared(local: ModuleType, common: ModuleType) -> list[str]:
    """Return the public names of ``local`` that are not the ``common`` object.

    Args:
        local (ModuleType): The re-exporting module.
        common (ModuleType): The ``tempest-common`` module that owns the names.

    Returns:
        list[str]: ``name: reason`` for every name of ``local.__all__``
        missing from ``common`` or bound to a different object.
    """
    problems: list[str] = []
    names: list[str] = list(getattr(local, "__all__", []))
    if not names:
        problems.append("<module>: empty __all__")
    for name in names:
        source = ALIASES.get(name, name)
        if not hasattr(common, source):
            problems.append(f"{name}: missing from {common.__name__}")
        elif getattr(local, name) is not getattr(common, source):
            problems.append(f"{name}: not the {common.__name__}.{source} object")
    return problems


def local_definitions(source: str) -> list[str]:
    """Return the classes and functions a module's source defines.

    Args:
        source (str): The module's source code.

    Returns:
        list[str]: Names of top-level ``class``/``def`` statements.
    """
    tree = ast.parse(source)
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
    ]


class TestErrorsReexport:
    def test_every_public_name_is_the_common_object(self) -> None:
        assert not_shared(agents_errors, common_errors) == []

    def test_no_local_class_or_function(self) -> None:
        assert local_definitions(inspect.getsource(agents_errors)) == []

    def test_the_registries_are_the_common_ones(self) -> None:
        assert agents_errors.register_error_factory.__module__ == (
            "tempest_common.errors.factories"
        )
        assert agents_errors.TempestAgentsError.__module__ == (
            "tempest_common.errors.base"
        )


class TestGuardFires:
    """The checks fail on the shape that would come back: a local copy."""

    def test_a_copied_class_is_reported(self) -> None:
        fake = ModuleType("fake_errors")
        fake.__all__ = ["NotFoundError"]  # type: ignore[attr-defined]

        class NotFoundError(Exception):
            """A divergent local copy."""

        fake.NotFoundError = NotFoundError  # type: ignore[attr-defined]
        assert not_shared(fake, common_errors) == [
            "NotFoundError: not the tempest_common.errors.NotFoundError object"
        ]

    def test_a_local_definition_is_reported(self) -> None:
        source = (
            "from tempest_common.errors import make_error as make_error\n"
            "class TempestAgentsError(Exception):\n    pass\n"
            "def register_error_factory() -> None:\n    pass\n"
        )
        assert local_definitions(source) == [
            "TempestAgentsError",
            "register_error_factory",
        ]
