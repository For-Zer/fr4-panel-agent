"""Entry point for ``python -m fr4_panel_agent``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())