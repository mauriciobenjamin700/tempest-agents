"""Guard: no module of the package imports a web framework or an ORM.

``tempest-agents`` exists so a Django project (or a script) can use the AI
core without installing FastAPI or SQLAlchemy (issue #1099 of
``tempest-fastapi-sdk``). A single ``from fastapi import ...`` anywhere -- at
module level, or transitively through another package module or a
dependency -- puts them back on every consumer.

Each module is imported in a fresh interpreter whose ``sys.meta_path`` starts
with a finder that refuses :data:`BLOCKED`, so an installed copy in the dev
environment cannot hide the import. The proof that it fires runs the same
probe against a synthetic module that imports ``fastapi``.

The finder also records every attempt, so a module-level
``try: import fastapi / except ImportError`` -- which swallows the refusal --
still fails: the attempt alone is the defect.

Blind spot: an import inside a function body runs only when the function is
called; the probe imports modules, it does not call them. One such import is
deliberate: ``OllamaSpeech.speech_response`` imports Starlette when called,
for FastAPI callers (``primed_speech_stream`` is the framework-free path).

A module that subclasses a class from an extra whose package itself loads a
framework cannot pass. Those are listed in :data:`THROUGH_AN_EXTRA`, with the
reason; the entry has to stay true, the module may not name a framework
itself, and importing its package may not load it.
"""

from __future__ import annotations

import ast
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import tempest_agents

ROOT: Path = Path(__file__).resolve().parent.parent

BLOCKED: tuple[str, ...] = ("fastapi", "starlette", "sqlalchemy", "alembic")
"""Top-level packages the probe refuses to import."""

THROUGH_AN_EXTRA: dict[str, str] = {
    "tempest_agents.mcp.adapter": (
        "subclasses fastmcp.tools.Tool; fastmcp ([mcp]) imports Starlette"
    ),
}
"""Modules that load a framework through an extra's package, and why."""

PROBE: str = """
import importlib, importlib.abc, sys

BLOCKED = {blocked!r}

ATTEMPTS = []

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".", 1)[0] in BLOCKED:
            ATTEMPTS.append(name)
            raise ImportError(f"blocked framework import: {{name}}")
        return None

sys.meta_path.insert(0, Refuse())
importlib.import_module({module!r})
leaked = sorted(m for m in sys.modules if m.split(".", 1)[0] in BLOCKED)
assert not leaked, leaked
assert not ATTEMPTS, f"blocked framework import attempted: {{ATTEMPTS}}"
"""
"""Script run in the child interpreter; ``{module}`` is the one to import."""


def package_modules() -> list[str]:
    """List every module of the package, subpackages included.

    Returns:
        list[str]: Dotted names, sorted.
    """
    names: list[str] = ["tempest_agents"]
    names.extend(
        info.name
        for info in pkgutil.walk_packages(
            tempest_agents.__path__, prefix="tempest_agents."
        )
    )
    return sorted(names)


def probe(
    module: str, *, extra_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Import ``module`` in a child interpreter with the frameworks blocked.

    Args:
        module (str): Dotted module name.
        extra_path (Path | None): Directory prepended to ``PYTHONPATH``.

    Returns:
        subprocess.CompletedProcess[str]: The finished child.
    """
    paths: list[str] = [str(ROOT)]
    if extra_path is not None:
        paths.insert(0, str(extra_path))
    return subprocess.run(
        [sys.executable, "-c", PROBE.format(blocked=BLOCKED, module=module)],
        env={"PYTHONPATH": ":".join(paths), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_walk_finds_every_subpackage() -> None:
    """The scan is not vacuous: every subpackage is in it."""
    modules = set(package_modules())
    for sub in (
        "agents",
        "agents.agent",
        "errors",
        "genai",
        "genai.audio",
        "genai.ollama",
        "genai.rag",
        "genai.pipeline",
        "mcp",
        "mcp.client",
    ):
        assert f"tempest_agents.{sub}" in modules


@pytest.mark.parametrize(
    "module", [name for name in package_modules() if name not in THROUGH_AN_EXTRA]
)
def test_module_imports_without_frameworks(module: str) -> None:
    """Every module imports with FastAPI, Starlette, SQLAlchemy and Alembic refused."""
    result = probe(module)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", sorted(THROUGH_AN_EXTRA))
def test_an_exempt_module_still_needs_the_exemption(module: str) -> None:
    """An entry whose extra stopped loading a framework is removed."""
    result = probe(module)
    assert result.returncode != 0
    assert "blocked framework import" in result.stderr


@pytest.mark.parametrize("module", sorted(THROUGH_AN_EXTRA))
def test_an_exempt_module_names_no_framework_itself(module: str) -> None:
    """The framework arrives through the extra, never by a direct import."""
    path = ROOT / (module.replace(".", "/") + ".py")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported & set(BLOCKED) == set()


def test_the_mcp_client_is_reachable_without_frameworks(tmp_path: Path) -> None:
    """Naming ``MCPToolset`` loads neither ``fastmcp`` nor Starlette."""
    (tmp_path / "consumer.py").write_text(
        "import sys\n"
        "from tempest_agents.mcp import MCPToolset\n"
        "assert 'fastmcp' not in sys.modules\n",
        encoding="utf-8",
    )
    result = probe("consumer", extra_path=tmp_path)
    assert result.returncode == 0, result.stderr


def test_the_guard_fires_on_a_framework_import(tmp_path: Path) -> None:
    """A module that does ``from fastapi import FastAPI`` fails the probe."""
    (tmp_path / "offender.py").write_text(
        "from fastapi import FastAPI\n", encoding="utf-8"
    )
    result = probe("offender", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import: fastapi" in result.stderr


def test_the_guard_fires_on_a_swallowed_import(tmp_path: Path) -> None:
    """A module-level ``try`` around the import still fails the probe."""
    (tmp_path / "hedged.py").write_text(
        "try:\n    import fastapi\nexcept ImportError:\n    fastapi = None\n",
        encoding="utf-8",
    )
    result = probe("hedged", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import attempted: ['fastapi']" in result.stderr


def test_the_guard_fires_on_the_eager_genai_init_of_1_3_0(tmp_path: Path) -> None:
    """The first line of the SDK's eager ``genai/__init__`` up to 1.3.0.

    ``from ...genai.admin import make_model_cards`` loaded the admin panel and
    SQLAlchemy for every caller of a provider; a package ``__init__`` that
    imports an ORM-backed module fails here the same way.
    """
    package = tmp_path / "fixture_genai"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from fixture_genai.admin import make_model_cards\n", encoding="utf-8"
    )
    (package / "admin.py").write_text(
        "from sqlalchemy.orm import Mapped\n\ndef make_model_cards() -> None: ...\n",
        encoding="utf-8",
    )
    (package / "catalog.py").write_text("", encoding="utf-8")
    result = probe("fixture_genai.catalog", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import: sqlalchemy" in result.stderr


def test_the_guard_fires_on_a_transitive_import(tmp_path: Path) -> None:
    """A module importing a module that imports SQLAlchemy fails too."""
    (tmp_path / "inner.py").write_text("import sqlalchemy.orm\n", encoding="utf-8")
    (tmp_path / "outer.py").write_text("import inner\n", encoding="utf-8")
    result = probe("outer", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import: sqlalchemy" in result.stderr
