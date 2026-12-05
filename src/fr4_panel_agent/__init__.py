"""fr4_panel_agent: Motherboard-to-FR4 panel co-design agent for JLCEDA Pro."""

from __future__ import annotations

__version__ = "0.1.0"

from .classifier import (
    ClassificationResult,
    OpeningKind,
    PanelOpening,
    Tolerance,
    classify_interactive_parts,
)
from .extractor import (
    BoardComponent,
    BoardHole,
    ExtractionError,
    MotherboardSpec,
    extract_motherboard,
)
from .generator import (
    GeneratorError,
    PanelLayout,
    PanelProject,
    build_panel_layout,
    extract_archive_geometry,
    generate_panel_project,
)
from .preview import (
    PanelVerification,
    VerificationError,
    render_panel_effect_png,
    verify_panel_against_board,
)

__all__ = [
    "__version__",
    "BoardComponent",
    "BoardHole",
    "ClassificationResult",
    "ExtractionError",
    "GeneratorError",
    "MotherboardSpec",
    "OpeningKind",
    "PanelLayout",
    "PanelOpening",
    "PanelProject",
    "PanelVerification",
    "Tolerance",
    "VerificationError",
    "build_panel_layout",
    "classify_interactive_parts",
    "extract_archive_geometry",
    "extract_motherboard",
    "generate_panel_project",
    "render_panel_effect_png",
    "verify_panel_against_board",
]