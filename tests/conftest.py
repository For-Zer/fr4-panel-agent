"""Shared test helpers.

The integration tests drive the real editor, and the editor only creates projects inside its own
project root — so a throwaway test build leaves a real ``fr4-test-*`` / ``fr4-verify-*`` /
``fr4-cli-*`` folder next to the user's own projects.  These helpers remove exactly the folder a
test created, and refuse to touch anything else: the delivered panel projects and every
user-owned project are protected by name *and* by prefix, so a careless call can never delete a
real artifact.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

#: Prefixes the integration tests use for the throwaway projects they create.  Only a folder
#: whose name starts with one of these may ever be removed by :func:`remove_scratch_project`.
SCRATCH_PROJECT_PREFIXES: tuple[str, ...] = (
    "fr4-test-",
    "fr4-verify-",
    "fr4-cli-",
    "fr4-revise-",
)

#: Real deliverables that must never be removed, even if a test name happened to collide.
PROTECTED_PROJECT_NAMES: frozenset[str] = frozenset(
    {"fr4-panel-555", "fr4-panel-quickstart", "fr4-panel-555-100x64"}
)


def remove_scratch_project(project: object, *, project_root: str | Path) -> None:
    """Delete the throwaway project a test created, and nothing else.

    ``project`` is the value returned by :func:`generate_panel_project` (or a report dict that
    carries ``project.project_path``); the path is resolved and checked to be a *direct child* of
    the editor project root whose name carries a scratch prefix.  A miss is a no-op rather than
    an error: teardown must never mask a test failure, and must never delete something it did not
    create.
    """
    path = _scratch_project_path(project)
    if path is None:
        return
    root = Path(project_root).resolve()
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - a vanished path is already clean
        return
    if resolved.parent != root:
        return
    if resolved.name in PROTECTED_PROJECT_NAMES:
        return
    if not resolved.name.startswith(SCRATCH_PROJECT_PREFIXES):
        return
    shutil.rmtree(resolved, ignore_errors=True)


def _scratch_project_path(project: object) -> Path | None:
    """Best-effort extraction of a project path from the shapes the tests return."""
    if isinstance(project, Path):
        return project
    if isinstance(project, str):
        return Path(project)
    if isinstance(project, dict):
        nested = project.get("project")
        if nested is not None:
            return _scratch_project_path(nested)
        value = project.get("project_path")
        return Path(value) if isinstance(value, str) else None
    value = getattr(project, "project_path", None)
    return Path(value) if isinstance(value, (str, Path)) else None


def scratch_projects(projects: Iterable[object], *, project_root: str | Path) -> None:
    """Remove several throwaway projects, used when one fixture builds more than one."""
    for project in projects:
        remove_scratch_project(project, project_root=project_root)