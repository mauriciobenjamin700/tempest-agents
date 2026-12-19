"""``pyproject.toml`` and ``tempest_agents.__version__`` agree.

``make release`` bumps both with ``sed``; a hand edit of one is what this
catches. The publish script also compares them with the tag and ``uv.lock``.
"""

from __future__ import annotations

import re
from pathlib import Path

import tempest_agents

ROOT: Path = Path(__file__).resolve().parent.parent


def test_pyproject_and_dunder_version_agree() -> None:
    """The two version strings are the same."""
    match = re.search(
        r'^version = "([^"]+)"',
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert match is not None
    assert match.group(1) == tempest_agents.__version__
