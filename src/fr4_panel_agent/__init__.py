"""fr4_panel_agent: Motherboard-to-FR4 panel co-design agent for JLCEDA Pro."""

from __future__ import annotations

__version__ = "0.1.0"

from .extractor import (
    BoardComponent,
    BoardHole,
    ExtractionError,
    MotherboardSpec,
    extract_motherboard,
)

__all__ = [
    "__version__",
    "BoardComponent",
    "BoardHole",
    "ExtractionError",
    "MotherboardSpec",
    "extract_motherboard",
]