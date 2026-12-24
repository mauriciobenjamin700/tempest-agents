"""Guard: every lazy ``__init__`` resolves the names it promises, lazily.

``genai``, ``genai.audio``, ``agents``, ``decisions`` and ``mcp`` keep a
``_LAZY_ATTRIBUTES`` map and load a name's submodule on first access
(``tempest_agents._lazy``), the shape ``tempest-fastapi-sdk`` adopted in #1099.
Two things drift silently: a name added to ``__all__`` and not to the map
(``AttributeError`` at the consumer), and an ``__init__`` that starts importing
submodules eagerly again (every provider pays for every other one). Both are
checked here.

Blind spot: the ``TYPE_CHECKING`` imports are only compared by name, so a
checker-only import pointing at a different module than the map passes.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import warnings

import pytest

LAZY_PACKAGES: tuple[str, ...] = (
    "tempest_agents.agents",
    "tempest_agents.decisions",
    "tempest_agents.decisions.tabular",
    "tempest_agents.genai",
    "tempest_agents.genai.audio",
    "tempest_agents.mcp",
)
"""Packages whose ``__init__`` is lazy."""


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_all_and_the_map_agree(package: str) -> None:
    module = importlib.import_module(package)
    assert set(module.__all__) == set(module._LAZY_ATTRIBUTES)


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_every_name_is_the_object_its_submodule_defines(package: str) -> None:
    module = importlib.import_module(package)
    mapping: dict[str, str] = module._LAZY_ATTRIBUTES
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drifted = [
            name
            for name in module.__all__
            if getattr(module, name)
            is not getattr(importlib.import_module(mapping[name]), name)
        ]
    assert drifted == []


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_importing_the_package_loads_no_submodule_it_maps(package: str) -> None:
    """A bare import loads none of the modules the map points at."""
    code = (
        "import importlib, json, sys\n"
        f"m = importlib.import_module({package!r})\n"
        "targets = set(m._LAZY_ATTRIBUTES.values()) - {m.__name__}\n"
        "print(json.dumps(sorted(t for t in targets if t in sys.modules)))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert json.loads(completed.stdout) == []


def test_an_unknown_name_raises_attribute_error() -> None:
    module = importlib.import_module("tempest_agents.genai")
    with pytest.raises(AttributeError):
        module.DoesNotExist  # noqa: B018
