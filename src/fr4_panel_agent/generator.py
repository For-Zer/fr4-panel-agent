"""Build the companion FR4 front panel as a real, routable JLCEDA Pro project.

The panel is generated **through the editor**, not by emitting Gerber text: a ``.eprj3`` is
what the user opens, edits, DRC-checks and orders, so the generator creates a real project
via :class:`eda_core.cli.EdaCliClient`, draws the physical layer of the panel on the PCB
canvas, runs the editor's own DRC, and exports the Gerber archive from that same project.

Three API facts, all verified against 4.1.126 before they were used here, drive the code:

* the PCB canvas is in **mil**, so every millimetre is multiplied by
  :data:`~fr4_panel_agent.extractor.MIL_TO_MM`'s inverse once, at the boundary;
* ``TPCB_PolygonSourceArray`` carries an **SVG frame (Y grows downward)** while primitive
  positions are Cartesian — but the ``R`` rectangle mode's ``y`` is the *top edge* and its
  height extends toward **-Y**, which is already the Cartesian sense the board uses.  The
  generator therefore passes board-frame Y values straight through, and the resulting
  geometry is verified against the exported Gerber in the test suite;
* ``dmt_Project.createProject`` leaves the project **non-current**, so a session cannot
  build in it.  The project skeleton is created first and reopened **by path**, which is
  the load discipline that provably yields a fully loaded project.

Round openings (light pipes, pilot holes) are drilled as **non-plated pads**, not drawn on
the outline layer: that is how a fab actually produces them, and it is what
``eda_core.geometry.holes_from_drills`` reads back for the overlay check.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from eda_core.cli import EdaCliClient
from eda_core.geometry import (
    MEASUREMENT_TOLERANCE_MM,
    MIN_CUTOUT_BRIDGE_MM,
    bridge_gap,
    holes_from_drills,
    parse_excellon_file,
    parse_gerber_file,
)
from eda_core.geometry.gerber_parser import trace_closed_outlines
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .classifier import ClassificationResult, OpeningKind, PanelOpening
from .extractor import (
    MIL_TO_MM,
    MotherboardSpec,
)

__all__ = [
    "PanelLayout",
    "PanelProject",
    "GeneratorError",
    "build_panel_layout",
    "extract_archive_geometry",
    "silk_clearance_issues",
    "silk_text_extent",
    "PILOT_HOLE_MM",
    "PANEL_MARGIN_MM",
    "SILK_TEXT_SIZE_MM",
]

#: Panel border beyond the board outline, so the board is fully covered and the panel can be
#: fastened without its edge coinciding with the board edge.
PANEL_MARGIN_MM = 3.0

#: Pilot (fastener) hole diameter for an M3 screw, and its inset from the panel corner.
PILOT_HOLE_MM = 3.2
PILOT_INSET_MM = 5.0

#: Silkscreen text size written to the editor's ``TOP_SILKSCREEN`` (mm).
#:
#: The editor's bitmap font draws a string into a cell exactly ``size`` tall, anchored at its
#: **bottom-left** (``alignMode`` 3), so both the .eprj3 text and the review render use the same
#: bottom-left anchor.  Every label placed by :func:`_resolve_silkscreen_placement` is checked
#: against that cell, not against an assumed centre.
SILK_TEXT_SIZE_MM = 1.6

#: Gap kept between a silkscreen label's cell and any opening, pilot hole or its neighbours.
SILK_CLEARANCE_MM = 0.6

#: Gap kept between a silkscreen label and the panel edge.  Silk is not routed, but a label
#: that runs off the routed edge is lost in the finished part, so it is kept well inside.
SILK_EDGE_CLEARANCE_MM = 0.8

#: Safety margin added to every predicted text box, because the box is a prediction: the real
#: box is read back from the editor and checked separately, but placement must never be
#: optimistic about the glyph width.
SILK_WIDTH_SAFETY_MM = 0.30
SILK_HEIGHT_SAFETY_MM = 0.10

#: Per-character advance of the editor's bitmap font, as a fraction of the font size.
#:
#: Measured on JLCEDA Pro 4.1.126 by writing ten-character runs of each glyph onto
#: ``TOP_SILKSCREEN`` and reading the editor-computed bounding box back
#: (``pcb_Primitive.getPrimitivesBBox``).  Used only to *predict* a label's box while the
#: layout is being solved; the real box is verified from the editor afterwards.
_FONT_ADVANCE_FACTORS: dict[str, float] = {
    "0": 0.6493, "1": 0.4096, "2": 0.6493, "3": 0.6493, "4": 0.6763, "5": 0.6493,
    "6": 0.6223, "7": 0.6493, "8": 0.6493, "9": 0.6223,
    "a": 0.5969, "b": 0.5969, "c": 0.5969, "d": 0.5969, "e": 0.5969, "f": 0.4905,
    "g": 0.5969, "h": 0.5699, "i": 0.3302, "j": 0.4366, "k": 0.5699, "l": 0.2778,
    "m": 0.8620, "n": 0.5699, "o": 0.6223, "p": 0.5969, "q": 0.5969, "r": 0.4905,
    "s": 0.5699, "t": 0.4905, "u": 0.5699, "v": 0.5969, "w": 0.7033, "x": 0.5699,
    "y": 0.6223, "z": 0.5699,
    "A": 0.7033, "B": 0.6493, "C": 0.6763, "D": 0.6493, "E": 0.6223, "F": 0.6223,
    "G": 0.6763, "H": 0.6493, "I": 0.2778, "J": 0.5429, "K": 0.6493, "L": 0.5969,
    "M": 0.7033, "N": 0.6493, "O": 0.7033, "P": 0.6493, "Q": 0.7033, "R": 0.6493,
    "S": 0.6493, "T": 0.6493, "U": 0.6493, "V": 0.7033, "W": 0.8080, "X": 0.6493,
    "Y": 0.7033, "Z": 0.6493,
    " ": 0.4671, ".": 0.3302, ",": 0.3302, ":": 0.3302, ";": 0.3302,
    "-": 0.7428, "_": 0.7428, "/": 0.7428, "(": 0.4635, ")": 0.4635,
}

#: Advance assumed for a glyph that was not measured (all measured glyphs are wider than this,
#: so the prediction stays on the safe side).
_DEFAULT_ADVANCE_FACTOR = 0.95

#: JLC's routable minimums.  A cutout narrower than the slot minimum, or with a sharper
#: inner corner than the fillet minimum, cannot be produced and is widened/filleted here.
MIN_SLOT_WIDTH_MM = 0.8
MIN_CORNER_RADIUS_MM = 0.4


def silk_text_extent(text: str, *, size_mm: float = SILK_TEXT_SIZE_MM) -> tuple[float, float]:
    """Predicted ``(width, height)`` in mm of ``text`` as the editor draws it.

    The editor's silkscreen font is a fixed-cell bitmap font: every glyph advances by its own
    measured fraction of the font size and the whole string occupies a cell exactly ``size_mm``
    tall.  Both the generator (to place labels) and the preview (to draw the same label) use
    this one function, so the two can never disagree about how wide a label is.

    CJK glyphs are full-width (one em each), which is why the title strings — not the short
    designators — drove the original collision.
    """
    size = max(float(size_mm), 0.1)
    advance = 0.0
    for character in text:
        if ord(character) > 0x2E80:  # CJK and full-width forms are one em wide
            advance += size
        else:
            advance += _FONT_ADVANCE_FACTORS.get(character, _DEFAULT_ADVANCE_FACTOR) * size
    return advance, size


def silk_text_box(
    anchor: tuple[float, float],
    text: str,
    *,
    size_mm: float = SILK_TEXT_SIZE_MM,
    safety_mm: bool = True,
) -> Polygon:
    """The box a bottom-left-anchored silkscreen string will occupy, in board mm.

    ``anchor`` is the editor's ``LEFT_BOTTOM`` anchor, so the box grows right and up from it.
    With ``safety_mm`` (the default) the box is grown by a small margin: the predicted extent
    is a model of the editor's bitmap font, and every collision test here must be
    pessimistic rather than optimistic about it.
    """
    width, height = silk_text_extent(text, size_mm=size_mm)
    pad_x = SILK_WIDTH_SAFETY_MM if safety_mm else 0.0
    pad_y = SILK_HEIGHT_SAFETY_MM if safety_mm else 0.0
    minx, miny = anchor
    return box(minx - pad_x, miny - pad_y, minx + width + pad_x, miny + height + pad_y)


def silk_clearance_issues(layout: "PanelLayout") -> list[dict[str, Any]]:
    """Every silkscreen label that leaves the panel or touches an opening, pilot or sibling.

    This is the mechanical invariant the panel ships under, so it is exported for the tests
    and also recorded on the layout's warnings: a label that runs into an opening is a
    rejected part, not a cosmetic detail.
    """
    outline = layout.outline
    obstacles: list[tuple[str, Any]] = [
        *[(feature.label, feature.polygon) for feature in layout.cutouts if feature.polygon is not None],
        *[(feature.label, feature.polygon) for feature in layout.pilots if feature.polygon is not None],
    ]

    issues: list[dict[str, Any]] = []
    placed: list[tuple[str, Polygon]] = []
    for item in layout.silkscreen:
        if item.bbox is None or item.text == "":
            continue
        text_box = item.bbox
        if not outline.contains(text_box):
            issues.append(
                {
                    "label": item.label,
                    "text": item.text,
                    "code": "leaves_panel",
                    "bounds": [round(value, 4) for value in text_box.bounds],
                }
            )
        for obstacle_label, obstacle in obstacles:
            if text_box.intersects(obstacle):
                issues.append(
                    {
                        "label": item.label,
                        "text": item.text,
                        "code": "hits_opening",
                        "obstacle": obstacle_label,
                        "bounds": [round(value, 4) for value in text_box.bounds],
                    }
                )
        for sibling_label, sibling_box in placed:
            if text_box.intersects(sibling_box):
                issues.append(
                    {
                        "label": item.label,
                        "text": item.text,
                        "code": "hits_label",
                        "obstacle": sibling_label,
                        "bounds": [round(value, 4) for value in text_box.bounds],
                    }
                )
        placed.append((item.label, text_box))
    return issues


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


class GeneratorError(RuntimeError):
    """Raised when the panel project cannot be created or verified."""


@dataclass
class PanelFeature:
    """One piece of panel geometry, in **board millimetres**, ready to be drawn."""

    kind: str                      # "outline" | "cutout" | "pilot" | "silk"
    label: str
    polygon: Polygon | None = None
    center: tuple[float, float] | None = None
    diameter_mm: float = 0.0
    text: str = ""
    designator: str = ""
    #: For silkscreen: the box the string is expected to occupy, anchored at ``center``
    #: (which is the string's **bottom-left** corner, the editor's ``LEFT_BOTTOM`` anchor).
    bbox: Polygon | None = None
    #: For a cutout produced by merging thin-bridge openings: every designator it exposes,
    #: in the order they were merged.  A single slot can serve several parts, so the
    #: verification and the silkscreen both have to know all of them.
    merged_designators: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind, "label": self.label}
        if self.polygon is not None and not self.polygon.is_empty:
            payload["bounds"] = [round(value, 4) for value in self.polygon.bounds]
        if self.center is not None:
            payload["center"] = [round(self.center[0], 4), round(self.center[1], 4)]
        if self.diameter_mm:
            payload["diameter_mm"] = round(self.diameter_mm, 4)
        if self.text:
            payload["text"] = self.text
        if self.designator:
            payload["designator"] = self.designator
        if self.bbox is not None and not self.bbox.is_empty:
            payload["text_box"] = [round(value, 4) for value in self.bbox.bounds]
        if self.merged_designators:
            payload["merged_designators"] = list(self.merged_designators)
        return payload


@dataclass
class PanelLayout:
    """The panel's complete geometry, computed before anything is drawn."""

    board: MotherboardSpec
    classification: ClassificationResult
    outline: Polygon
    cutouts: list[PanelFeature] = field(default_factory=list)
    pilots: list[PanelFeature] = field(default_factory=list)
    silkscreen: list[PanelFeature] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: Where the panel's fastener holes came from: the board's own drilled mounting holes
    #: (``"motherboard_npth"``) or the synthetic four-corner M3 pattern
    #: (``"synthetic_corners"``).  Recorded so a reviewer can tell whether the pilot holes are
    #: guaranteed to line up with the board's standoffs or are merely a sensible default.
    pilot_source: str = "synthetic_corners"

    @property
    def outline_bounds(self) -> tuple[float, float, float, float]:
        return self.outline.bounds

    @property
    def width_mm(self) -> float:
        minx, _miny, maxx, _maxy = self.outline.bounds
        return maxx - minx

    @property
    def height_mm(self) -> float:
        _minx, miny, _maxx, maxy = self.outline.bounds
        return maxy - miny

    def drill_features(self) -> list[PanelFeature]:
        return list(self.pilots)

    def all_cutout_polygons(self) -> list[Polygon]:
        return [feature.polygon for feature in self.cutouts if feature.polygon is not None]

    def summary(self) -> str:
        return (
            f"{self.width_mm:.1f} x {self.height_mm:.1f} mm panel, "
            f"{len(self.cutouts)} cutout(s), {len(self.pilots)} pilot hole(s) "
            f"({self.pilot_source}), {len(self.silkscreen)} silkscreen item(s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "outline_bounds": [round(value, 4) for value in self.outline_bounds],
            "width_mm": round(self.width_mm, 3),
            "height_mm": round(self.height_mm, 3),
            "pilot_source": self.pilot_source,
            "cutouts": [feature.to_dict() for feature in self.cutouts],
            "pilots": [feature.to_dict() for feature in self.pilots],
            "silkscreen": [feature.to_dict() for feature in self.silkscreen],
            "warnings": list(self.warnings),
            "classification": self.classification.to_dict(),
        }


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


#: Longest chord, in mm, allowed on a sampled fillet arc.
#:
#: ``eda_core.geometry.dfm`` recognises a rounded corner by fitting a circle through a run
#: of *short* boundary chords; its threshold is 0.12 mm.  A fillet sampled more coarsely than
#: that is indistinguishable from a chain of sharp corners and is (correctly) reported as not
#: routable.  Sampling at 0.08 mm therefore keeps every arc safely inside the recognisable
#: band instead of relying on a fixed segment count that happens to work for one radius.
MAX_ARC_CHORD_MM = 0.08


def _arc_segments(radius: float, *, max_chord: float = MAX_ARC_CHORD_MM, minimum: int = 8) -> int:
    """Segments needed to sample a quarter arc of ``radius`` within ``max_chord``."""
    return max(minimum, int(math.ceil((math.pi / 2.0) * radius / max_chord)))


def _rounded_rect(
    center: tuple[float, float], width: float, height: float, radius: float
) -> Polygon:
    """A rectangle centred on ``center`` with the inner corners rounded by ``radius``.

    The fillet is produced by a real geometric corner-rounding (buffer in by the radius,
    then out again) rather than by hand-sampled arc points.  Hand sampling leaves vertices a
    few hundredths of a millimetre apart at slightly different angles, which the DFM checker
    rightly sees as a chain of unfilleted corners — geometric rounding produces the dense,
    even arc that a real routed fillet is.  The radius is clamped so it can never exceed half
    the shorter side (which would collapse the rectangle) and floored at
    :data:`MIN_CORNER_RADIUS_MM`, because a round bit cannot cut a sharper inner corner.
    """
    whole = max(min(width, height) / 2.0 - 1e-6, 0.0)
    usable = min(max(radius, MIN_CORNER_RADIUS_MM), whole) if whole > 0 else 0.0
    cx, cy = center
    left, right = cx - width / 2.0, cx + width / 2.0
    bottom, top = cy - height / 2.0, cy + height / 2.0
    rect = Polygon([(left, bottom), (right, bottom), (right, top), (left, top)])
    if usable <= 0:
        return rect
    segments = _arc_segments(usable)
    rounded = (
        rect.buffer(-usable, join_style="mitre", quad_segs=segments)
        .buffer(usable, join_style="round", quad_segs=segments)
    )
    if isinstance(rounded, Polygon) and not rounded.is_empty:
        return rounded
    return rect


def _circle(center: tuple[float, float], diameter: float) -> Polygon:
    """A circle sampled densely enough for the DFM fillet detector to see a smooth arc."""
    radius = diameter / 2.0
    segments = max(16, int(math.ceil(2 * math.pi * radius / MAX_ARC_CHORD_MM)))
    return Polygon(
        [
            (
                center[0] + radius * math.cos(2 * math.pi * index / segments),
                center[1] + radius * math.sin(2 * math.pi * index / segments),
            )
            for index in range(segments)
        ]
    )


def _opening_polygon(opening: PanelOpening) -> Polygon:
    """The routable cutout for one classified opening, already clearance-adjusted."""
    width = opening.outer_width_mm
    height = opening.outer_height_mm
    if opening.kind in {OpeningKind.ROUND_HOLE, OpeningKind.PILOT_HOLE}:
        return _circle((opening.x, opening.y), max(width, height))
    return _rounded_rect(
        (opening.x, opening.y), width, height, opening.tolerance.corner_radius_mm
    )


def _pilot_positions(outline: Polygon) -> list[tuple[float, float]]:
    """Four fastener positions inset from the panel's corners."""
    minx, miny, maxx, maxy = outline.bounds
    inset = min(PILOT_INSET_MM, (maxx - minx) / 4.0, (maxy - miny) / 4.0)
    return [
        (minx + inset, miny + inset),
        (maxx - inset, miny + inset),
        (minx + inset, maxy - inset),
        (maxx - inset, maxy - inset),
    ]


def _motherboard_pilot_features(board: MotherboardSpec, outline: Polygon) -> list[PanelFeature]:
    """Panel fastener holes that reuse the motherboard's own mounting holes.

    A panel is bolted to the board through the same standoffs, so a pilot hole that is even a
    fraction of a millimetre off makes the assembly impossible.  Whenever the board states its
    own mounting holes, their **centres and diameters are copied verbatim** — the panel then
    cannot disagree with the part it mounts on.

    Returns an empty list when the board declares no mounting hole, or when every declared hole
    would fall outside the panel (which means the margin was reduced below the hole inset; the
    caller then falls back to synthetic corner holes).
    """
    mounting = [hole for hole in board.holes if hole.is_mounting_candidate]
    if not mounting:
        return []
    features: list[PanelFeature] = []
    for index, hole in enumerate(mounting):
        pattern = _circle((hole.x, hole.y), hole.diameter_mm)
        if not outline.contains(pattern):
            return []
        features.append(
            PanelFeature(
                kind="pilot",
                label=f"PNL{index + 1}",
                polygon=pattern,
                center=(hole.x, hole.y),
                diameter_mm=hole.diameter_mm,
                designator=hole.designator or "",
            )
        )
    return features


def build_panel_layout(
    board: MotherboardSpec,
    classification: ClassificationResult,
    *,
    margin_mm: float = PANEL_MARGIN_MM,
    add_pilots: bool = True,
    silk_title: str | None = None,
    merge_close_cutouts: bool = True,
) -> PanelLayout:
    """Compute the panel geometry in board millimetres, without touching the editor.

    Keeping the layout pure makes the mechanical decisions testable and lets the preview be
    rendered from the same numbers the generator draws, so the two can never disagree.
    """
    if board.outline is None or board.outline.is_empty:
        raise GeneratorError(
            f"{board.friendly_name}: no board outline, so no panel can be derived"
        )
    warnings: list[str] = []

    minx, miny, maxx, maxy = board.outline.bounds
    margin = max(margin_mm, 0.0)
    panel_outline = _rounded_rect(
        ((minx + maxx) / 2.0, (miny + maxy) / 2.0),
        (maxx - minx) + 2 * margin,
        (maxy - miny) + 2 * margin,
        radius=min(max(margin, MIN_CORNER_RADIUS_MM), 2.5),
    )

    cutouts: list[PanelFeature] = []
    for opening in classification.cutouts():
        polygon = _opening_polygon(opening)
        # An opening that would breach the panel edge is a real design error: report it and
        # keep the shape so the preview and the DFM check both show the problem.
        if not panel_outline.buffer(-MIN_SLOT_WIDTH_MM).contains(polygon):
            warnings.append(
                f"{opening.designator}: {opening.kind.value} opening touches or crosses the "
                f"panel edge; increase the panel margin"
            )
        cutouts.append(
            PanelFeature(
                kind="cutout",
                label=f"{opening.designator}:{opening.role}",
                polygon=polygon,
                center=(opening.x, opening.y),
                designator=opening.designator,
            )
        )

    if merge_close_cutouts:
        cutouts, merge_warnings = _merge_thin_bridge_cutouts(
            cutouts, panel_outline=panel_outline
        )
        warnings.extend(merge_warnings)

    pilots: list[PanelFeature] = []
    pilot_source = "synthetic_corners"
    if add_pilots:
        pilots = _motherboard_pilot_features(board, panel_outline)
        if pilots:
            pilot_source = "motherboard_npth"
        else:
            if board.mounting_holes():
                warnings.append(
                    "the board's mounting holes fall outside the panel with this margin; "
                    "falling back to synthetic corner pilots"
                )
            for index, center in enumerate(_pilot_positions(panel_outline)):
                pilots.append(
                    PanelFeature(
                        kind="pilot",
                        label=f"PNL{index + 1}",
                        polygon=_circle(center, PILOT_HOLE_MM),
                        center=center,
                        diameter_mm=PILOT_HOLE_MM,
                    )
                )
    elif board.mounting_holes():
        # Pilots are explicitly disabled, but the caller may still want to know that the board
        # has real fastener holes the panel is not reusing.
        warnings.append(
            "pilot holes are disabled, so the board's own mounting holes are not reproduced"
        )

    silkscreen, silk_warnings = _resolve_silkscreen(
        board=board,
        classification=classification,
        panel_outline=panel_outline,
        cutouts=cutouts,
        pilots=pilots,
        silk_title=silk_title,
    )
    warnings.extend(silk_warnings)

    return PanelLayout(
        board=board,
        classification=classification,
        outline=panel_outline,
        cutouts=cutouts,
        pilots=pilots,
        silkscreen=silkscreen,
        warnings=warnings,
        pilot_source=pilot_source,
    )


def _merge_thin_bridge_cutouts(
    cutouts: Sequence[PanelFeature],
    *,
    panel_outline: Polygon,
    min_bridge_mm: float = MIN_CUTOUT_BRIDGE_MM,
) -> tuple[list[PanelFeature], list[str]]:
    """Merge openings whose FR4 rib is too thin to survive routing, into one routable slot.

    A panel cannot simply delete a part it must expose, and it cannot leave a rib thinner than
    the bit that cuts it: the answer is to route the two openings as **one** connected slot.
    Merging is transitive — if A is too close to B and B to C, all three become one slot — so
    the pass repeats until no pair of surviving openings is too close.
    """
    warnings: list[str] = []
    remaining = [feature for feature in cutouts if feature.polygon is not None]
    #: Rib width that triggered each merge, keyed by the designator set it produced.  Reported
    #: once per *final* slot below: a slot that absorbed a third opening keeps a row for every
    #: intermediate grouping, but only the widest grouping is a real slot in the delivered panel.
    merged_ribs: dict[tuple[str, ...], float] = {}

    changed = True
    while changed:
        changed = False
        for position in range(len(remaining)):
            for other in range(position + 1, len(remaining)):
                first, second = remaining[position], remaining[other]
                assert first.polygon is not None and second.polygon is not None
                gap = bridge_gap(first.polygon, second.polygon)
                if gap is None or gap >= min_bridge_mm - MEASUREMENT_TOLERANCE_MM:
                    continue
                merged = _merge_two(first, second, panel_outline=panel_outline)
                if merged is None:
                    continue
                remaining[position] = merged
                del remaining[other]
                changed = True
                key = tuple(sorted(merged.merged_designators))
                merged_ribs[key] = min(gap, merged_ribs.get(key, gap))
                break
            if changed:
                break

    # Only the designator sets that survive are real slots; an intermediate grouping that was
    # later absorbed by a bigger one must not be reported as if it were its own slot.
    final_keys = {
        tuple(sorted(feature.merged_designators))
        for feature in remaining
        if feature.merged_designators
    }
    for key, gap in merged_ribs.items():
        if not key or key not in final_keys:
            continue
        warnings.append(
            "merged openings "
            + " + ".join(key)
            + f" into one routable slot: their FR4 rib was {gap:.3f} mm, below the "
            f"{min_bridge_mm:.3f} mm minimum"
        )
    return remaining, warnings


def _designators_of(feature: PanelFeature) -> list[str]:
    """Every part a cutout exposes: the merged list if present, else its own designator."""
    if feature.merged_designators:
        return list(feature.merged_designators)
    return [feature.designator] if feature.designator else []


def _merge_two(
    first: PanelFeature,
    second: PanelFeature,
    *,
    panel_outline: Polygon,
) -> PanelFeature | None:
    """One routable slot covering both openings, or ``None`` if it would breach the panel edge."""
    assert first.polygon is not None and second.polygon is not None
    # Accumulate *all* members: a slot already merged from two parts must keep both of them when
    # it absorbs a third, which a plain designator-vs-designator fallback would drop.
    designators = list(dict.fromkeys([*_designators_of(first), *_designators_of(second)]))
    union = unary_union([first.polygon, second.polygon])
    merged = _closed_for_routing(union)
    if merged is None or merged.is_empty:
        return None
    # A merged slot must still sit inside the panel with the same clearance the openings did.
    if not panel_outline.buffer(-MIN_SLOT_WIDTH_MM).contains(merged):
        return None
    centroid = merged.centroid
    return PanelFeature(
        kind="cutout",
        label="+".join(designators) if designators else first.label,
        polygon=merged,
        center=(centroid.x, centroid.y),
        merged_designators=designators,
    )


def _closed_for_routing(geometry: BaseGeometry) -> Polygon | None:
    """Connect near-touching openings into one slot whose neck is routable.

    A plain morphological closing is the wrong tool here: it grows the shape by a radius and
    shrinks it back, which **removes** a thin neck (a neck narrower than the erosion cannot
    survive it).  The neck is precisely the material the merge has to route away, so it has to be
    created deliberately.

    The tensile step is a dilation that is *half-again* the mandated bridge width, applied with
    **round joins**: a mitre join turns the dilation into spikes that the erosion then pulls back
    into a narrower cusp, and the neck comes out below the bit width (measured: 0.365 mm neck for
    a 1.2 mm mitre dilation on real LED openings).  A round join dilates each boundary outward by
    the true radius, so the neck that survives the symmetric erosion is genuinely wide enough to
    route — measured at 0.906 mm for a 1.0 mm dilation, with no sharp corners left.

    The final closing by the corner radius then only rounds the concave cusps where the neck meets
    each opening; convex outer corners of the original openings survive unchanged.
    """
    bridge = max(MIN_SLOT_WIDTH_MM, MIN_CUTOUT_BRIDGE_MM * 1.25)
    fillet = MIN_CORNER_RADIUS_MM
    bridge_segments = _arc_segments(bridge)
    connected = geometry.buffer(bridge, join_style="round", quad_segs=bridge_segments)
    restored = connected.buffer(-bridge, join_style="round", quad_segs=bridge_segments)
    segments = _arc_segments(fillet)
    closed = (
        restored.buffer(fillet, join_style="round", quad_segs=segments)
        .buffer(-fillet, join_style="round", quad_segs=segments)
    )
    if closed.is_empty:
        return None
    parts = list(closed.geoms) if isinstance(closed, MultiPolygon) else [closed]
    polygons = [part for part in parts if isinstance(part, Polygon) and part.area > 0]
    if not polygons:
        return None
    return max(polygons, key=lambda part: part.area)


class _SilkPlacer:
    """Greedy placement of silkscreen strings into the gaps between openings.

    A candidate is accepted only when its reserved text cell is strictly inside the panel
    (inset by :data:`SILK_EDGE_CLEARANCE_MM`), clears every opening and pilot hole by
    :data:`SILK_CLEARANCE_MM`, and does not run into a label already placed.  A label is
    allowed to sit close to **its own** opening: it names that opening, and the candidate
    positions already keep the mandated clearance from it.
    """

    def __init__(
        self,
        panel_outline: Polygon,
        obstacles: list[tuple[str, Polygon]],
        *,
        clearance_mm: float = SILK_CLEARANCE_MM,
        edge_mm: float = SILK_EDGE_CLEARANCE_MM,
    ) -> None:
        self._allowed = panel_outline.buffer(-edge_mm)
        self._obstacles = obstacles
        self._clearance = clearance_mm
        self._boxes: list[tuple[str, Polygon]] = []

    def free(
        self, box: Polygon, *, ignore_prefix: str = "", exempt_labels: Sequence[str] = ()
    ) -> bool:
        """Whether ``box`` may hold a label.

        ``ignore_prefix`` drops obstacles whose label starts with it — the case where the label
        *is* the only thing that can be near that opening.

        ``exempt_labels`` are obstacles whose clearance is **already baked into** ``box``'s
        anchor (the caller placed the string a full clearance away from that shape).  They are
        still tested for actual overlap, but not grown again — otherwise the mandated clearance
        would be counted twice and a correctly placed label would be rejected for grazing the
        very edge it was measured against.
        """
        if not self._allowed.contains(box):
            return False
        grown = box.buffer(self._clearance, quad_segs=8)
        exempt = set(exempt_labels)
        for label, obstacle in self._obstacles:
            if ignore_prefix and label.startswith(ignore_prefix):
                continue
            if label in exempt:
                if box.intersects(obstacle):
                    return False
                continue
            if grown.intersects(obstacle):
                return False
        for _label, placed in self._boxes:
            if box.buffer(self._clearance / 2.0, quad_segs=8).intersects(placed):
                return False
        return True

    def take(self, anchor: tuple[float, float], text: str, *, label: str) -> Polygon:
        box = silk_text_box(anchor, text)
        self._boxes.append((label, box))
        return box

    def reserve(self, box: Polygon, *, label: str) -> None:
        """Reserve an already-decided cell, without re-deriving it from an anchor.

        Used when a caller is re-placing one label against a layout that already carries the
        others: those boxes were checked by the generator when they were placed, so reserving the
        recorded box keeps the new placement consistent with the old ones (re-deriving from the
        anchor could disagree by the prediction's safety margin).
        """
        if box is None or box.is_empty:
            return
        self._boxes.append((label, box))


def _silk_obstacles(
    cutouts: Sequence[PanelFeature], pilots: Sequence[PanelFeature]
) -> list[tuple[str, Polygon]]:
    """Opening and pilot polygons, labelled, as collision obstacles for silkscreen."""
    obstacles: list[tuple[str, Polygon]] = []
    for feature in [*cutouts, *pilots]:
        if feature.polygon is not None and not feature.polygon.is_empty:
            obstacles.append((feature.label, feature.polygon))
    return obstacles


def _opening_label_candidates(
    polygon: Polygon,
    center: tuple[float, float],
    text: str,
    *,
    clearance_mm: float = SILK_CLEARANCE_MM,
) -> list[tuple[str, tuple[float, float]]]:
    """The four candidate anchors for an opening label: below, above, right, then left.

    The order is the useful one for a panel: a label under its opening reads like a caption,
    and only when that spot is taken does it climb over the opening or sit beside it.  Every
    anchor keeps ``clearance_mm`` between the text cell and the opening it names.
    """
    width, height = silk_text_extent(text)
    ox0, oy0, ox1, oy1 = polygon.bounds
    cx, cy = center
    return [
        ("below", (cx - width / 2.0, oy0 - clearance_mm - height - SILK_HEIGHT_SAFETY_MM)),
        ("above", (cx - width / 2.0, oy1 + clearance_mm + SILK_HEIGHT_SAFETY_MM)),
        (
            "right",
            (ox1 + clearance_mm + SILK_WIDTH_SAFETY_MM, cy - height / 2.0),
        ),
        (
            "left",
            (ox0 - clearance_mm - SILK_WIDTH_SAFETY_MM - width, cy - height / 2.0),
        ),
    ]


def _title_candidates(panel_outline: Polygon, text: str) -> list[tuple[str, tuple[float, float]]]:
    """Bottom-centre first, then the other edges, all clear of the corner pilot holes.

    The title used to be anchored at the panel's bottom-left corner, where it either overran
    the routed edge or sat on the bottom-left fastener hole.  A centred bottom headline keeps
    the same reading position while staying clear of both corner holes.
    """
    width, height = silk_text_extent(text)
    minx, miny, maxx, maxy = panel_outline.bounds
    cx = (minx + maxx) / 2.0
    bottom = miny + SILK_EDGE_CLEARANCE_MM + SILK_HEIGHT_SAFETY_MM
    top = maxy - SILK_EDGE_CLEARANCE_MM - SILK_HEIGHT_SAFETY_MM - height
    return [
        ("bottom-centre", (cx - width / 2.0, bottom)),
        ("top-centre", (cx - width / 2.0, top)),
        ("bottom-centre-raised", (cx - width / 2.0, bottom + height + 2 * SILK_CLEARANCE_MM)),
        ("centre", (cx - width / 2.0, (miny + maxy) / 2.0 - height / 2.0)),
    ]


def _standoff_candidates(
    panel_outline: Polygon, text: str, *, pilot_inset_mm: float, pilot_diameter_mm: float
) -> list[tuple[str, tuple[float, float]]]:
    """The spacer note hugs an inner corner, inset past the fastener hole and the edge."""
    width, height = silk_text_extent(text)
    minx, miny, maxx, maxy = panel_outline.bounds
    # Start of the text on each side, kept clear of the corner hole by its radius + clearance.
    hole_clearance = pilot_diameter_mm / 2.0 + SILK_CLEARANCE_MM
    left_x = minx + pilot_inset_mm + hole_clearance + SILK_WIDTH_SAFETY_MM
    right_x = maxx - pilot_inset_mm - hole_clearance - SILK_WIDTH_SAFETY_MM - width
    bottom_y = miny + SILK_EDGE_CLEARANCE_MM + SILK_HEIGHT_SAFETY_MM
    top_y = maxy - SILK_EDGE_CLEARANCE_MM - SILK_HEIGHT_SAFETY_MM - height
    return [
        ("bottom-right", (right_x, bottom_y)),
        ("bottom-left", (left_x, bottom_y)),
        ("top-right", (right_x, top_y)),
        ("top-left", (left_x, top_y)),
    ]


def _resolve_silkscreen(
    *,
    board: MotherboardSpec,
    classification: ClassificationResult,
    panel_outline: Polygon,
    cutouts: Sequence[PanelFeature],
    pilots: Sequence[PanelFeature],
    silk_title: str | None,
) -> tuple[list[PanelFeature], list[str]]:
    """Lay every silkscreen string out so nothing crosses an opening, a hole or the edge.

    The panel headline and the spacer note are placed first, so a part label further in can
    never push them off their nominal spot; each part label then tries below, above, right and
    left of its opening in turn.  Anything that cannot be placed without a collision is
    reported as a warning rather than silently drawn on top of an opening.
    """
    warnings: list[str] = []
    obstacles = _silk_obstacles(cutouts, pilots)
    placer = _SilkPlacer(panel_outline, obstacles)
    silkscreen: list[PanelFeature] = []

    title = silk_title or f"{board.friendly_name} PANEL"
    placed = _place_with_candidates(
        placer, _title_candidates(panel_outline, title), text=title, label="title"
    )
    silkscreen.append(
        PanelFeature(kind="silk", label="title", text=title, center=placed[0], bbox=placed[1])
    )
    if placed[2]:
        warnings.append(f"silkscreen title {title!r}: {placed[2]}")

    standoff = f"SPACER {classification.standoff_length_mm:.1f}mm"
    placed = _place_with_candidates(
        placer,
        _standoff_candidates(
            panel_outline, standoff, pilot_inset_mm=PILOT_INSET_MM, pilot_diameter_mm=PILOT_HOLE_MM
        ),
        text=standoff,
        label="standoff",
    )
    silkscreen.append(
        PanelFeature(kind="silk", label="standoff", text=standoff, center=placed[0], bbox=placed[1])
    )
    if placed[2]:
        warnings.append(f"silkscreen spacer note {standoff!r}: {placed[2]}")

    for opening in classification.cutouts():
        # A merged slot exposes several parts at once, so a designator can no longer be found
        # by matching ``feature.designator``; look through every slot's designator list.
        feature = _cutout_for_designator(cutouts, opening.designator)
        if feature is None or feature.polygon is None:
            continue
        text = opening.designator
        label = f"label:{opening.designator}"
        if feature.merged_designators:
            # The label names *one* part inside a slot that serves several.  Anchoring it to the
            # merged slot's overall box would put it far from its own part, so it is anchored to
            # the part's own opening — but the slot as a whole stays an obstacle, because that is
            # the material that actually gets routed away.  Its clearance is already in the
            # anchor, so it is exempt from the extra growth rather than ignored entirely.
            anchor_polygon = _own_opening_polygon(opening, feature)
            ignore_prefix = ""
            exempt_labels = (feature.label,)
        else:
            anchor_polygon = feature.polygon
            ignore_prefix = f"{opening.designator}:"
            exempt_labels = ()
        placed = _place_with_candidates(
            placer,
            _opening_label_candidates(anchor_polygon, (opening.x, opening.y), text),
            text=text,
            label=label,
            ignore_prefix=ignore_prefix,
            exempt_labels=exempt_labels,
        )
        silkscreen.append(
            PanelFeature(
                kind="silk",
                label=label,
                text=text,
                center=placed[0],
                designator=opening.designator,
                bbox=placed[1],
            )
        )
        if placed[2]:
            warnings.append(f"silkscreen label {text!r}: {placed[2]}")
    return silkscreen, warnings


def _place_with_candidates(
    placer: _SilkPlacer,
    candidates: Sequence[tuple[str, tuple[float, float]]],
    *,
    text: str,
    label: str,
    ignore_prefix: str = "",
    exempt_labels: Sequence[str] = (),
) -> tuple[tuple[float, float], Polygon, str | None]:
    """First collision-free candidate, else the nominal spot plus a warning describing why."""
    for name, anchor in candidates:
        box = silk_text_box(anchor, text)
        if placer.free(box, ignore_prefix=ignore_prefix, exempt_labels=exempt_labels):
            placer.take(anchor, text, label=label)
            del name
            return anchor, box, None
    nominal = candidates[0][1]
    box = placer.take(nominal, text, label=label)
    return nominal, box, f"no collision-free spot found; drawn at its nominal position ({candidates[0][0]})"


def _cutout_for_designator(
    cutouts: Sequence[PanelFeature], designator: str
) -> PanelFeature | None:
    """The cutout that exposes ``designator``, whether it is a plain or a merged opening."""
    for feature in cutouts:
        if feature.designator == designator:
            return feature
        if designator in feature.merged_designators:
            return feature
    return None


def _own_opening_polygon(opening: PanelOpening, feature: PanelFeature) -> Polygon:
    """The polygon of ``opening`` alone, for anchoring its label inside a merged slot.

    ``feature`` may be a slot that merged several openings; the label belongs to one part, so it
    is positioned against that part's own shape while the merged slot is still tested as the
    obstacle.  Recomputed from the classified opening rather than recovered from the union, which
    is what keeps the label next to *its* part instead of the middle of a tall combined slot.
    """
    return _opening_polygon(opening)


# ---------------------------------------------------------------------------
# Editor project
# ---------------------------------------------------------------------------

JS_CREATE_PROJECT = r"""
const friendly = __CLI__.args.friendlyName;
const uuid = await eda.dmt_Project.createProject(
  friendly, undefined, undefined, undefined, __CLI__.args.description || 'FR4 front panel'
);
// ``createProject`` returns undefined when the friendly name is already taken — which is the
// normal case when a panel is regenerated for the same board.  The existing project is then
// reused rather than treated as a failure: rebuilding must be idempotent, and the caller
// validates the persisted project below either way.
return { uuid: uuid || null, friendlyName: friendly, created: Boolean(uuid) };
"""

# Builds the panel on the PCB canvas of an already-open project.  Every coordinate that
# reaches ``pcb_MathPolygon`` is multiplied by ``MIL`` because the canvas is in mil.
#
# The panel geometry can easily exceed the OS command-line limit (~32 KB on Windows) once a
# real board has a dozen openings, so it is handed over as a **JSON file** read from inside
# the session rather than through ``--args``.  Only that one small path travels as an arg.
JS_BUILD_PANEL = r"""
const out = { warnings: [], drawn: {} };
const MIL = __CLI__.args.milPerMm;

// The panel geometry is **embedded in this source file**, which is passed via ``--code-file``
// and therefore is not subject to the OS command-line limit that ``--args`` is.  Embedding it
// also keeps the data inside the invocation: the editor's filesystem API only reads its own
// allow-listed project roots, so a spec file outside them is not readable from a session.
const PANEL_SPEC = __PANEL_SPEC__;
const arg = PANEL_SPEC;

const poll = async () => { try { return await eda.dmt_Project.getReadyState(); } catch (e) { return 'error'; } };
let state = await poll();
for (let i = 0; i < 120 && state !== 'ready'; i++) {
  await new Promise((r) => setTimeout(r, 300));
  state = await poll();
}
out.state = state;
let treeReady = false;
for (let attempt = 0; attempt < 3 && !treeReady; attempt++) {
  try { treeReady = await eda.dmt_Project.waitForReady(undefined, 60000); }
  catch (e) { out.warnings.push('waitForReady: ' + String(e)); }
}
out.treeReady = treeReady;
const info = await eda.dmt_Project.getCurrentProjectInfo();
if (!info || !info.uuid) throw new Error('no project open (state=' + state + ')');
out.project = { uuid: info.uuid, friendlyName: info.friendlyName };

// The project must ship with exactly one PCB, owned by its board.  Measured behaviour on a
// freshly created + reopened folder project: ``createPcb`` yields a *floating* PCB, and the
// board then materialises its own board-owned PCB beside it, so naively calling createPcb
// leaves two.  Strategy: prefer a board-owned PCB; if only a floating one exists, delete it
// and let the board's own PCB come up; only create one if neither appears.
let pcbs = (await eda.dmt_Pcb.getAllPcbsInfo()) || [];
out.pcbBefore = pcbs.map((p) => p.name + '@' + (p.parentBoardName || 'floating'));
let pcb = pcbs.find((item) => item.parentBoardName) || null;
let createdFloating = null;
if (!pcb) {
  createdFloating = await eda.dmt_Pcb.createPcb();
  if (!createdFloating) throw new Error('createPcb failed');
  await eda.dmt_Project.waitForReady(info.uuid, 60000).catch(() => false);
  await new Promise((r) => setTimeout(r, 800));
  pcbs = (await eda.dmt_Pcb.getAllPcbsInfo()) || [];
  pcb = pcbs.find((item) => item.parentBoardName) || null;
  if (!pcb) {
    // No board-owned PCB materialised; the created one is all there is, so keep it.
    pcb = pcbs.find((item) => item.uuid === createdFloating) || pcbs[0];
  }
}
if (!pcb) throw new Error('no PCB available after createPcb');
const pcbUuid = pcb.uuid;
out.pcbUuid = pcbUuid;

// Drop the floating PCB if a board-owned one is what we are building on.
if (createdFloating && pcb.uuid !== createdFloating) {
  await eda.dmt_Pcb.deletePcb(createdFloating);
  await eda.dmt_Project.waitForReady(info.uuid, 60000).catch(() => false);
  await new Promise((r) => setTimeout(r, 500));
}
out.pcbsAfter = ((await eda.dmt_Pcb.getAllPcbsInfo()) || []).map((p) => p.name + '@' + (p.parentBoardName || 'floating'));
const tabId = await eda.dmt_EditorControl.openDocument(pcbUuid);
if (!tabId) throw new Error('openDocument returned no tab');
if (!(await eda.dmt_EditorControl.waitForDocumentReady(tabId, 60000))) throw new Error('PCB document not ready');

// Regenerating a panel must *replace* its geometry, not stack a second copy on top of the
// first: a project reused by name would otherwise accumulate duplicate outlines, openings
// and drills, and the exported Gerber would be double-drawn.  Every primitive on this fresh
// panel PCB was created by this generator, so clearing the PCB's own layers is safe.
out.cleared = { polylines: 0, pads: 0, strings: 0 };
if (eda.pcb_PrimitivePolyline) {
  for (const item of ((await eda.pcb_PrimitivePolyline.getAll()) || [])) {
    await eda.pcb_PrimitivePolyline.delete(item.primitiveId);
    out.cleared.polylines++;
  }
}
if (eda.pcb_PrimitivePad) {
  for (const item of ((await eda.pcb_PrimitivePad.getAll()) || [])) {
    await eda.pcb_PrimitivePad.delete(item.primitiveId);
    out.cleared.pads++;
  }
}
if (eda.pcb_PrimitiveString) {
  for (const item of ((await eda.pcb_PrimitiveString.getAll()) || [])) {
    await eda.pcb_PrimitiveString.delete(item.primitiveId);
    out.cleared.strings++;
  }
}

const mm = (value) => value * MIL;
// Panel geometry arrives as explicit vertex rings in board mm, already with its fillets
// sampled, so it is drawn with the L (polyline) mode rather than re-derived from R.
//
// The ring is closed *explicitly* by repeating its first vertex.  JLCEDA's L-mode polygon
// treats the head/tail as implicitly coincident for the purposes of the shape, but the
// Gerber exporter only emits the segments it was given — so an implicit closure leaves the
// exported outline open by one edge, and a consumer that traces closed rings (which is how
// ``eda_core.geometry`` reads an outline back) sees no ring at all.
const drawRing = async (layer, ring, widthMm) => {
  if (!ring || ring.length < 3) throw new Error('ring needs at least three points');
  const first = ring[0];
  const last = ring[ring.length - 1];
  const closed = Math.abs(first[0] - last[0]) < 1e-9 && Math.abs(first[1] - last[1]) < 1e-9;
  const source = [mm(first[0]), mm(first[1])];
  for (let i = 1; i < ring.length; i++) source.push('L', mm(ring[i][0]), mm(ring[i][1]));
  if (!closed) source.push('L', mm(first[0]), mm(first[1]));
  const polygon = eda.pcb_MathPolygon.createPolygon(source);
  if (!polygon) throw new Error('createPolygon rejected the ring');
  const line = await eda.pcb_PrimitivePolyline.create('', layer, polygon, mm(widthMm), false);
  if (!line) throw new Error('PrimitivePolyline.create returned nothing');
  return line.getState_PrimitiveId();
};

// 1) panel body on the board-outline layer
out.drawn.outline = await drawRing(11, arg.outline, 0.15);

// 2) every routed cutout, on the same outline layer
out.drawn.cutouts = [];
for (const ring of arg.cutouts) {
  out.drawn.cutouts.push(await drawRing(11, ring, 0.15));
}

// 3) pilot holes: NON-PLATED pads, which export as real NPTH drill hits.
//    The pad *shape* enum has no CIRCLE — a round pad is ELLIPSE with equal width/height
//    (queried from doc api --class-name TPCB_PrimitivePadShape).
out.drawn.pilots = [];
for (const hole of arg.pilots) {
  const pad = await eda.pcb_PrimitivePad.create(
    12, '', mm(hole.x), mm(hole.y), 0,
    ['ELLIPSE', mm(hole.diameter), mm(hole.diameter)], '',
    ['ROUND', mm(hole.diameter)], 0, 0, 0, false, 0
  );
  if (!pad) throw new Error('PrimitivePad.create returned nothing for pilot ' + JSON.stringify(hole));
  out.drawn.pilots.push(pad.getState_PrimitiveId());
}

// 4) silkscreen text on the top silkscreen layer
//
//    ``x``/``y`` are the string's **bottom-left** anchor and ``alignMode`` 3 is LEFT_BOTTOM, so
//    the primitive lands exactly where the layout reserved its text cell.  The editor's own
//    bounding box is read back for every string: the placement model predicts the cell, this
//    returns what the editor actually computed, and the caller checks that against the panel.
out.drawn.silk = [];
out.silkBoxes = [];
for (const item of arg.silk) {
  const text = await eda.pcb_PrimitiveString.create(
    3, mm(item.x), mm(item.y), item.text, 'default',
    mm(item.sizeMm), mm(item.sizeMm * 0.15), 3, 0, false, 0, false, false
  );
  if (!text) continue;
  const id = text.getState_PrimitiveId();
  out.drawn.silk.push(id);
  try {
    const box = await eda.pcb_Primitive.getPrimitivesBBox([id]);
    if (box) {
      out.silkBoxes.push({
        label: item.label || item.text,
        text: item.text,
        anchor: [item.x, item.y],
        minX: box.minX * 0.0254, minY: box.minY * 0.0254,
        maxX: box.maxX * 0.0254, maxY: box.maxY * 0.0254,
      });
    }
  } catch (e) { out.warnings.push('silk bbox ' + item.text + ': ' + String(e)); }
}

// 5) DRC and persist
const saved = await eda.pcb_Document.save();
out.saved = saved === true;
let drc = null;
try { drc = await eda.pcb_Drc.check(true, false, false); } catch (e) { out.drcError = String(e); }
out.drc = drc;
try {
  const detailed = await eda.pcb_Drc.checkDetailed();
  out.drcDetailed = { errorCount: detailed && detailed.errorCount !== undefined ? detailed.errorCount : null };
} catch (e) { out.drcDetailedError = String(e); }

// 6) Gerber archive straight out of the same project
const dir = arg.outDir.replace(/\/+$/, '') + '/';
const gerber = await eda.pcb_ManufactureData.getGerberFile(
  'Panel', false, 'mm', { integerNumber: 4, decimalNumber: 5 },
  { metallicDrillingInformation: true, nonMetallicDrillingInformation: true,
    drillTable: false, flyingProbeTestingFile: false }
);
if (!gerber) throw new Error('getGerberFile returned nothing');
out.gerberSize = gerber.size || 0;
out.gerberSaved = await eda.sys_FileSystem.saveFileToFileSystem(dir, gerber, arg.gerberName);
return out;
"""


@dataclass
class PanelProject:
    """A generated panel project on disk, with its exported artifacts."""

    project_path: Path
    pcb_uuid: str = ""
    gerber_path: Path | None = None
    drc_passed: bool = False
    drc_detail: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: The editor's own bounding box for every silkscreen string it accepted, in board mm.
    silk_boxes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def eprj3_path(self) -> Path | None:
        found = next(self.project_path.glob("*.eprj3"), None) if self.project_path.exists() else None
        return found

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_path": str(self.project_path).replace("\\", "/"),
            "eprj3_path": str(self.eprj3_path).replace("\\", "/") if self.eprj3_path else None,
            "pcb_uuid": self.pcb_uuid,
            "gerber_path": str(self.gerber_path).replace("\\", "/") if self.gerber_path else None,
            "drc_passed": self.drc_passed,
            "drc_detail": dict(self.drc_detail),
            "silk_boxes": [dict(box) for box in self.silk_boxes],
            "warnings": list(self.warnings),
        }


def _ring_coordinates(polygon: Polygon) -> list[list[float]]:
    """Exterior ring as ``[[x, y], ...]`` in millimetres, without the closing point."""
    coords = list(polygon.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [[float(x), float(y)] for x, y in coords]


def _safe_project_name(board: MotherboardSpec, suffix: str) -> str:
    """A project name the editor accepts (letters and digits only)."""
    base = re.sub(r"[^a-zA-Z0-9]+", "-", board.friendly_name).strip("-")
    if not base:
        base = "panel"
    return f"{base}-{suffix}"[:60]


def _stable_suffix(text: str) -> str:
    """A short, **deterministic** suffix derived from ``text``.

    This used to be ``hash(name) % 100000``, which Python randomises per process: every rebuild
    created a *new* panel project folder in the user's project root instead of replacing the
    previous one, slowly filling it with near-duplicate deliveries.  A content hash, on the
    other hand, means the same board always rebuilds into the same project — which is what makes
    regeneration idempotent.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return str(int(digest[:8], 16) % 100000)


def generate_panel_project(
    layout: PanelLayout,
    out_dir: str | Path,
    *,
    cli: EdaCliClient | None = None,
    project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
    friendly_name: str | None = None,
    timeout_ms: int = 300000,
) -> PanelProject:
    """Create the panel ``.eprj3``, draw it, DRC it, and export its Gerber archive.

    The editor only creates projects inside its own project roots, so the project is built
    there and the exported artifacts (Gerber, and the caller's report) go to ``out_dir``.
    The project folder itself is the deliverable the user opens and orders.
    """
    client = cli or EdaCliClient.detect()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = _stable_suffix(layout.board.friendly_name)
    name = friendly_name or _safe_project_name(layout.board, suffix)

    warnings: list[str] = []

    # 1) create the project skeleton in a bare session
    session = client.open_session(headless=True)
    try:
        created = client.invoke(
            session["sessionId"],
            JS_CREATE_PROJECT,
            args={"friendlyName": name, "description": "FR4 front panel (generated)"},
            timeout_ms=120000,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as the package error type
        raise GeneratorError(f"could not create the panel project: {exc}") from exc
    finally:
        client.close_all_opened()

    project_path = Path(project_root) / str(created.get("friendlyName") or name)
    eprj3_path = project_path / f"{project_path.name}.eprj3"
    if not eprj3_path.exists():
        raise GeneratorError(f"the editor did not persist a project at {eprj3_path}")

    # 2) reopen it by path so it is the *current* project, then build in it
    outline_ring = _ring_coordinates(layout.outline)
    cutout_rings = [_ring_coordinates(feature.polygon) for feature in layout.cutouts if feature.polygon is not None]
    pilots = [
        {"x": feature.center[0], "y": feature.center[1], "diameter": feature.diameter_mm}
        for feature in layout.pilots
        if feature.center is not None
    ]
    silk = [
        {
            "x": feature.center[0],
            "y": feature.center[1],
            "text": feature.text,
            "sizeMm": SILK_TEXT_SIZE_MM,
            "label": feature.label,
        }
        for feature in layout.silkscreen
        if feature.center is not None and feature.text
    ]
    gerber_name = "Panel_Gerber.zip"

    # The panel geometry is embedded directly into the JS source, which travels through
    # ``--code-file``.  A real board's opening list is far larger than the ~32 KB OS
    # command-line limit that ``--args`` is bound by, and the editor's filesystem API only
    # reads inside its own project roots, so a side file is not an option.
    spec = {
        "outline": outline_ring,
        "cutouts": cutout_rings,
        "pilots": pilots,
        "silk": silk,
        "outDir": out_path.resolve().as_posix(),
        "gerberName": gerber_name,
    }
    code = JS_BUILD_PANEL.replace("__PANEL_SPEC__", json.dumps(spec))

    session = client.open_session(path=str(eprj3_path).replace("\\", "/"), headless=True)
    try:
        result = client.invoke(
            session["sessionId"],
            code,
            args={"milPerMm": 1.0 / MIL_TO_MM},
            timeout_ms=timeout_ms,
        )
    except Exception as exc:  # noqa: BLE001
        raise GeneratorError(f"could not build the panel inside {eprj3_path}: {exc}") from exc
    finally:
        client.close_all_opened()

    warnings.extend(result.get("warnings") or [])
    if result.get("drcError"):
        warnings.append(f"DRC raised: {result['drcError']}")
    if result.get("drcDetailedError"):
        warnings.append(f"detailed DRC raised: {result['drcDetailedError']}")
    drc_passed = result.get("drc") is True
    if not drc_passed:
        warnings.append("the editor's DRC did not report a clean board")

    gerber_path = out_path / gerber_name
    if not gerber_path.exists():
        raise GeneratorError(f"the panel Gerber archive was not written to {gerber_path}")
    if not result.get("gerberSaved"):
        warnings.append("saveFileToFileSystem reported failure while writing the Gerber archive")

    silk_boxes = [box for box in (result.get("silkBoxes") or []) if isinstance(box, dict)]
    warnings.extend(_silk_box_issues(layout, silk_boxes))

    return PanelProject(
        project_path=project_path,
        pcb_uuid=str(result.get("pcbUuid") or ""),
        gerber_path=gerber_path,
        drc_passed=drc_passed,
        drc_detail={"drc": result.get("drc"), "saved": result.get("saved"), "gerberSize": result.get("gerberSize")},
        warnings=warnings,
        silk_boxes=silk_boxes,
    )


def _silk_box_issues(
    layout: PanelLayout, silk_boxes: Sequence[dict[str, Any]]
) -> list[str]:
    """Compare the editor's **real** text boxes with the openings and the panel edge.

    The generator places every label against a predicted cell; this is the independent check
    that the prediction was not optimistic.  Anything the editor drew outside the panel or over
    an opening, pilot hole or sibling label is reported as a warning instead of shipping
    silently — the export-time check in :mod:`~fr4_panel_agent.preview` re-proves it from the
    Gerber archive as well.
    """
    if not silk_boxes:
        return []
    outline = layout.outline
    obstacles: list[tuple[str, Polygon]] = [
        *[(feature.label, feature.polygon) for feature in layout.cutouts if feature.polygon is not None],
        *[(feature.label, feature.polygon) for feature in layout.pilots if feature.polygon is not None],
    ]
    issues: list[str] = []
    boxes: list[tuple[str, Polygon]] = []
    for entry in silk_boxes:
        label = str(entry.get("label") or entry.get("text") or "silk")
        text_box = box(
            float(entry["minX"]), float(entry["minY"]), float(entry["maxX"]), float(entry["maxY"])
        )
        if not outline.contains(text_box):
            issues.append(
                f"silkscreen {label!r} leaves the panel edge at "
                f"{[round(value, 3) for value in text_box.bounds]}"
            )
        for obstacle_label, obstacle in obstacles:
            if text_box.intersects(obstacle):
                issues.append(
                    f"silkscreen {label!r} overlaps {obstacle_label!r} at "
                    f"{[round(value, 3) for value in text_box.bounds]}"
                )
        for sibling_label, sibling_box in boxes:
            if text_box.intersects(sibling_box):
                issues.append(f"silkscreen {label!r} overlaps {sibling_label!r}")
        boxes.append((label, text_box))
    return issues


def layout_polygons(layout: PanelLayout) -> dict[str, Any]:
    """Geometry-only view of a layout, for the DFM check and the overlay renderer."""
    return {
        "outline": layout.outline,
        "cutouts": layout.all_cutout_polygons(),
        "pilots": [feature.polygon for feature in layout.pilots if feature.polygon is not None],
    }


def extract_archive_geometry(
    archive_path: str | Path, *, keep_extracted: bool = False
) -> dict[str, Any]:
    """Parse a panel Gerber archive back into outline rings, cutouts and drill hits.

    This reads the **exported artifact**, which is what a fab would receive; checking the
    generator's in-memory layout instead would prove nothing about the unit and frame
    conversions that happen on the way to Gerber.

    JLCEDA writes its board outline as **stroked closed rings** (it labels them
    ``PolygonModel``), not as ``G36`` regions, so the openings are recovered by tracing the
    stroke chain.  ``eda_core.geometry.panel_geometry_from_layers`` only looks at flashes and
    regions, which is correct for exporters that use them — hence the tracing happens here.

    The archive is extracted into a **scratch directory** that is removed before returning
    (unless ``keep_extracted`` is set): the output directory is a deliverable, and unpacking
    a copy of the Gerber beside it would leave clutter next to the artifacts under review.
    Every returned value is already an in-memory shapely geometry, so nothing depends on the
    scratch directory afterwards.
    """
    path = Path(archive_path)
    if not path.exists():
        raise GeneratorError(f"panel archive does not exist: {path}")
    workdir = Path(tempfile.mkdtemp(prefix="fr4-panel-extract-"))
    try:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(workdir)

        def find(*needles: str) -> Path | None:
            for candidate in sorted(workdir.iterdir()):
                name = candidate.name.lower()
                if all(needle.lower() in name for needle in needles):
                    return candidate
            return None

        outline_file = find("boardoutline") or find(".gko")
        silk_file = find("topsilkscreen") or find(".gto")
        drill_file = find("npth") or find("pth")
        if outline_file is None:
            raise GeneratorError(f"no board-outline layer inside {path.name}")

        outline_layer = parse_gerber_file(outline_file)
        rings = trace_closed_outlines(outline_layer.strokes)
        outline = (
            max(rings, key=lambda ring: ring.area)
            if rings
            else outline_layer.centerline_outline()
        )
        cutouts = [ring for ring in rings if ring is not outline]
        drills = parse_excellon_file(drill_file) if drill_file is not None else None
        holes = holes_from_drills(drills, source="drill") if drills is not None else []
        silk = parse_gerber_file(silk_file).usable_geometry() if silk_file is not None else []
    finally:
        if not keep_extracted:
            shutil.rmtree(workdir, ignore_errors=True)

    return {
        "workdir": workdir if keep_extracted else None,
        "outline": outline,
        "cutouts": cutouts,
        "holes": holes,
        "silkscreen": silk,
        "layers": {"outline": outline_layer, "drills": drills},
    }