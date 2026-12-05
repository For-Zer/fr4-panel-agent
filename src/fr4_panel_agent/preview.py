"""Verify a generated panel against the board it belongs to, and render the proof images.

Two independent verification paths, both fed from **artifacts on disk** rather than from the
generator's own in-memory numbers, so a drawing bug cannot hide behind a matching report:

* **hole-centre accuracy** — the board's drilled holes are matched to the panel's openings
  and the largest centre deviation is reported (the MVP's ``<= 0.05 mm`` criterion);
* **DFM** — the exported panel outline and cutouts are run through
  ``eda_core.geometry.check_panel_dfm``, which measures the real routed boundary for fillet
  radius and minimum slot width.

Two images are produced: a board/panel overlay PNG (rendered by
``eda_core.geometry.render_overlay_png``, which also installs the CJK font fallback so a
Chinese title cannot come out as tofu) and a JLC-coloured panel render for review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from eda_core.geometry import (
    BoardGeometry,
    HoleFeature,
    PanelGeometry,
    check_panel_dfm,
    render_overlay_png,
)
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from .classifier import ClassificationResult, OpeningKind, PanelOpening
from .extractor import MotherboardSpec
from .generator import PanelLayout, extract_archive_geometry

__all__ = [
    "PanelPreview",
    "VerificationError",
    "PanelVerification",
    "verify_panel_against_board",
    "extract_archive_geometry",
    "render_panel_effect_png",
    "PANEL_COLOURS",
]

#: Hole-centre tolerance from the MVP acceptance criteria.
MAX_HOLE_CENTRE_ERROR_MM = 0.05

#: JLC's two standard panel colourways, as ``(board, silkscreen, opening)`` hex triples.
PANEL_COLOURS: dict[str, tuple[str, str, str]] = {
    "black": ("#121212", "#f2f4f6", "#0a0a0a"),
    "white": ("#f3f2ec", "#1b1b1b", "#d9d6cc"),
}


class VerificationError(RuntimeError):
    """Raised when a panel artifact cannot be read or is structurally unusable."""


@dataclass
class PanelVerification:
    """Result of checking a generated panel against its motherboard."""

    hole_count_board: int = 0
    hole_count_panel: int = 0
    matched_holes: int = 0
    max_centre_error_mm: float = 0.0
    mean_centre_error_mm: float = 0.0
    unmatched_board_holes: list[dict[str, Any]] = field(default_factory=list)
    unmatched_panel_holes: list[dict[str, Any]] = field(default_factory=list)
    dfm_issues: list[dict[str, Any]] = field(default_factory=list)
    outline_matches_board: bool = False
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def hole_ok(self) -> bool:
        """Every opening is centred on its part, and none is missing."""
        return (
            self.hole_count_board > 0
            and self.matched_holes == self.hole_count_board
            and self.max_centre_error_mm <= MAX_HOLE_CENTRE_ERROR_MM + 1e-9
        )

    @property
    def dfm_ok(self) -> bool:
        return not [issue for issue in self.dfm_issues if issue.get("severity") == "error"]

    @property
    def ok(self) -> bool:
        return self.hole_ok and self.dfm_ok

    def summary(self) -> str:
        error_count = len([i for i in self.dfm_issues if i.get("severity") == "error"])
        return (
            f"openings {self.matched_holes}/{self.hole_count_board} centred on their part, "
            f"max deviation {self.max_centre_error_mm:.4f} mm "
            f"({'OK' if self.hole_ok else 'FAIL'} <= {MAX_HOLE_CENTRE_ERROR_MM}), "
            f"DFM {error_count} error(s) ({'OK' if self.dfm_ok else 'FAIL'})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hole_count_board": self.hole_count_board,
            "hole_count_panel": self.hole_count_panel,
            "matched_holes": self.matched_holes,
            "max_centre_error_mm": round(self.max_centre_error_mm, 6),
            "mean_centre_error_mm": round(self.mean_centre_error_mm, 6),
            "max_centre_error_allowed_mm": MAX_HOLE_CENTRE_ERROR_MM,
            "hole_ok": self.hole_ok,
            "dfm_ok": self.dfm_ok,
            "ok": self.ok,
            "unmatched_board_holes": list(self.unmatched_board_holes),
            "unmatched_panel_holes": list(self.unmatched_panel_holes),
            "dfm_issues": list(self.dfm_issues),
            "outline_matches_board": self.outline_matches_board,
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Archive reading
# ---------------------------------------------------------------------------


def _opening_holes(
    openings: Sequence[PanelOpening],
    cutouts: Sequence[Polygon],
) -> list[HoleFeature]:
    """Represent every panel opening as a :class:`HoleFeature` for the overlay match.

    The overlay's matcher pairs *centres*, so each opening contributes one feature at its
    centre with its smaller dimension as the nominal diameter.  This is what lets the report
    state a centre deviation in millimetres.
    """
    features: list[HoleFeature] = []
    for opening in openings:
        if not opening.is_cutout:
            continue
        if opening.kind is OpeningKind.ROUND_HOLE:
            diameter = opening.outer_width_mm
            kind = "round"
        else:
            diameter = min(opening.outer_width_mm, opening.outer_height_mm)
            kind = "slot"
        features.append(
            HoleFeature(x=opening.x, y=opening.y, diameter_mm=diameter, kind=kind, source="panel")
        )
    # Openings discovered in the export that the classifier did not enumerate (should not
    # happen, but a silent mismatch must not be lost) are added from their polygons.
    known = {(round(feature.x, 4), round(feature.y, 4)) for feature in features}
    for polygon in cutouts:
        centroid = polygon.centroid
        key = (round(centroid.x, 4), round(centroid.y, 4))
        if key in known:
            continue
        bounds = polygon.bounds
        diameter = min(bounds[2] - bounds[0], bounds[3] - bounds[1])
        features.append(
            HoleFeature(x=centroid.x, y=centroid.y, diameter_mm=diameter, kind="round", source="export")
        )
    return features


def _match_openings_to_components(
    components: Sequence[Any],
    exported_cutouts: Sequence[Polygon],
    *,
    search_radius_mm: float = 3.0,
) -> tuple[list[tuple[str, tuple[float, float], tuple[float, float], float]], list[str], list[tuple[float, float]]]:
    """Pair each interactive component with the exported opening meant to expose it.

    The acceptance question is *"is the opening exactly over the part it serves?"*, so the
    comparison is between the **centre of the exported cutout** (read back out of the panel
    Gerber, not taken from the generator's intent) and the **board component's position**.
    That is what makes this an artifact-level check: a drawing or unit-conversion bug moves
    the exported ring and the error appears here.

    Returns ``(matches, unmatched_designators, unmatched_openings)`` where each match is
    ``(designator, component_xy, opening_xy, error_mm)``.
    """
    remaining = list(exported_cutouts)
    matches: list[tuple[str, tuple[float, float], tuple[float, float], float]] = []
    unmatched: list[str] = []
    for component in components:
        best_index = -1
        best_error = float("inf")
        for index, polygon in enumerate(remaining):
            centroid = polygon.centroid
            error = ((centroid.x - component.x) ** 2 + (centroid.y - component.y) ** 2) ** 0.5
            if error < best_error:
                best_error = error
                best_index = index
        if best_index >= 0 and best_error <= search_radius_mm:
            polygon = remaining.pop(best_index)
            centroid = polygon.centroid
            matches.append(
                (
                    component.designator,
                    (component.x, component.y),
                    (centroid.x, centroid.y),
                    best_error,
                )
            )
        else:
            unmatched.append(component.designator)
    leftovers = [(polygon.centroid.x, polygon.centroid.y) for polygon in remaining]
    return matches, unmatched, leftovers


def verify_panel_against_board(
    board: MotherboardSpec,
    layout: PanelLayout,
    classification: ClassificationResult,
    archive_path: str | Path,
) -> PanelVerification:
    """Check a generated panel archive against the board parts it must expose.

    Everything measured here comes from artifacts: the panel's cutouts are traced out of the
    exported Gerber archive, and the component positions come from the extracted board.  The
    acceptance number is the largest distance between an opening's centre and the part it
    exposes, which is the MVP's "hole-centre error <= 0.05 mm" criterion.
    """
    geometry = extract_archive_geometry(archive_path)
    outline = geometry["outline"]
    cutouts = geometry["cutouts"]
    geometry["holes"]

    warnings: list[str] = []
    if outline is None or outline.is_empty:
        raise VerificationError(f"{archive_path}: the panel outline could not be traced")
    if not cutouts:
        warnings.append(
            "the exported panel has no traceable openings; check that cutouts were drawn on "
            "the board-outline layer and that each ring was closed explicitly"
        )

    # DFM on the *exported* geometry, which is what a fab would actually route.
    issues = check_panel_dfm(outline, cutouts)
    dfm_issues = [issue.to_dict() for issue in issues]

    # The parts the panel must expose, taken from the classification (not from the layout),
    # then matched against the openings traced out of the exported archive.
    exposed = [opening for opening in classification.cutouts() if opening.is_cutout]
    component_lookup = {component.designator: component for component in board.components}
    anchors = [
        component_lookup[opening.designator]
        for opening in exposed
        if opening.designator in component_lookup
    ]
    matches, unmatched_designators, leftover_openings = _match_openings_to_components(
        anchors, cutouts
    )
    errors = [match[3] for match in matches]
    max_error = max(errors) if errors else 0.0
    mean_error = sum(errors) / len(errors) if errors else 0.0

    if unmatched_designators:
        warnings.append(
            "no exported opening found for: " + ", ".join(sorted(unmatched_designators))
        )
    if leftover_openings:
        warnings.append(
            f"{len(leftover_openings)} exported opening(s) serve no interactive component"
        )
    expected = len(exposed)
    if len(cutouts) != expected:
        warnings.append(
            f"{len(cutouts)} opening(s) exported but {expected} were planned"
        )

    # Board-side context for the overlay image: pads and the board outline.
    board_holes = [
        HoleFeature(
            x=hole.x,
            y=hole.y,
            diameter_mm=hole.diameter_mm,
            kind="slot" if hole.kind == "slot" else "round",
            source="board",
        )
        for hole in board.holes
        if hole.diameter_mm > 0
    ]

    result = render_overlay_png(
        BoardGeometry(
            name=board.friendly_name,
            outline=board.outline,
            pads=[
                shape for component in board.components for shape in _pad_shapes(component)
            ],
            holes=board_holes,
        ),
        PanelGeometry(
            name="panel",
            outline=outline,
            cutouts=list(cutouts),
            holes=_opening_holes(classification.cutouts(), cutouts),
            silkscreen=geometry["silkscreen"],
        ),
        Path(archive_path).parent / "overlay_check.png",
        dpi=200,
        title=f"{board.friendly_name} 主板 / 面板叠图核验",
        search_radius_mm=3.0,
    )

    verification = PanelVerification(
        hole_count_board=len(anchors),
        hole_count_panel=len(cutouts),
        matched_holes=len(matches),
        max_centre_error_mm=max_error,
        mean_centre_error_mm=mean_error,
        unmatched_board_holes=[
            {"designator": designator} for designator in sorted(unmatched_designators)
        ],
        unmatched_panel_holes=[
            {"x": round(x, 4), "y": round(y, 4)} for x, y in leftover_openings
        ],
        dfm_issues=dfm_issues,
        outline_matches_board=_same_bounds(outline, layout.outline),
        warnings=warnings,
        metadata={
            "overlay_png": result.output_png,
            "per_part_error_mm": {
                designator: round(error, 6)
                for designator, _component_xy, _opening_xy, error in matches
            },
            "panel_outline_bounds": [round(value, 4) for value in outline.bounds],
            "layout_outline_bounds": [round(value, 4) for value in layout.outline.bounds],
            "cutout_count_exported": len(cutouts),
            "cutout_count_expected": expected,
            "comparison": "exported cutout centroid vs board component position",
        },
    )
    return verification


def _pad_shapes(component: Any, *, radius_mm: float = 0.35) -> list[BaseGeometry]:
    """Small discs at each pad, for the overlay's board-side context."""
    from shapely.geometry import Point

    shapes: list[BaseGeometry] = []
    for pad in getattr(component, "pads", []):
        if getattr(pad, "diameter_mm", 0) > 0:
            radius = min(pad.diameter_mm / 2.0, 1.5)
        else:
            radius = radius_mm
        shapes.append(Point(pad.x, pad.y).buffer(radius, quad_segs=8))
    return shapes


def _same_bounds(first: BaseGeometry | None, second: BaseGeometry | None, *, tolerance: float = 0.02) -> bool:
    if first is None or second is None or first.is_empty or second.is_empty:
        return False
    return all(
        abs(a - b) <= tolerance for a, b in zip(first.bounds, second.bounds, strict=False)
    )


# ---------------------------------------------------------------------------
# Effect render
# ---------------------------------------------------------------------------


def render_panel_effect_png(
    layout: PanelLayout,
    classification: ClassificationResult,
    output_png: str | Path,
    *,
    colour: str = "black",
    dpi: int = 220,
) -> str:
    """Render the panel as a JLC-coloured product shot (board colour + silkscreen).

    This is the image a user reviews before ordering, so it is drawn from the same layout
    polygons the generator draws in the editor: the openings are punched out of the body and
    the silkscreen text is placed on top, in the chosen colourway.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    from eda_core.geometry import configure_cjk_fonts

    configure_cjk_fonts()

    board_hex, silk_hex, opening_hex = PANEL_COLOURS.get(colour, PANEL_COLOURS["black"])
    minx, miny, maxx, maxy = layout.outline.bounds

    fig_width = 9.0
    span_x = max(maxx - minx, 1e-6)
    span_y = max(maxy - miny, 1e-6)
    fig_height = max(3.0, fig_width * span_y / span_x)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
    fig.patch.set_facecolor("#0b0e11")
    ax.set_facecolor("#0b0e11")
    ax.set_aspect("equal")
    ax.axis("off")

    # Body with the openings cut out, drawn as a compound path so the holes are real holes.
    body = layout.outline
    for feature in layout.cutouts:
        if feature.polygon is not None:
            body = body.difference(feature.polygon)
    _add_compound(ax, body, facecolor=board_hex, edgecolor="#00000000", linewidth=0.0)

    # Openings shown as the void they are, with a thin tooling outline for legibility.
    for feature in layout.cutouts:
        if feature.polygon is None:
            continue
        exterior = list(feature.polygon.exterior.coords)
        ax.add_patch(
            MplPolygon(
                exterior,
                closed=True,
                facecolor="#08090b",
                edgecolor="#3a3f45",
                linewidth=0.6,
                alpha=1.0,
                zorder=3,
            )
        )
    for feature in layout.pilots:
        if feature.polygon is None:
            continue
        ax.add_patch(
            MplPolygon(
                list(feature.polygon.exterior.coords),
                closed=True,
                facecolor="#08090b",
                edgecolor="#3a3f45",
                linewidth=0.6,
                zorder=3,
            )
        )

    for item in layout.silkscreen:
        if not item.text or item.center is None:
            continue
        ax.text(
            item.center[0],
            item.center[1],
            item.text,
            color=silk_hex,
            fontsize=7.5,
            ha="center",
            va="center",
            zorder=6,
        )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_title(
        f"{layout.board.friendly_name} — FR4 front panel ({colour}), "
        f"{layout.width_mm:.1f} x {layout.height_mm:.1f} mm, "
        f"{len(layout.cutouts)} opening(s)",
        color="#e6edf3",
        fontsize=10,
        pad=12,
    )

    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(output_path)


def _add_compound(ax: Any, geometry: BaseGeometry, *, facecolor: str, edgecolor: str, linewidth: float) -> None:
    """Draw a (multi)polygon with interior rings as true holes."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    if geometry is None or geometry.is_empty:
        return
    polygons = list(geometry.geoms) if isinstance(geometry, MultiPolygon) else [geometry]
    for polygon in polygons:
        if not isinstance(polygon, Polygon) or polygon.is_empty:
            continue
        vertices: list[tuple[float, float]] = []
        codes: list[int] = []
        for ring in [polygon.exterior, *polygon.interiors]:
            points = list(ring.coords)
            vertices.extend(points)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(points) - 2))
            codes.append(MplPath.CLOSEPOLY)
        path = MplPath(vertices, codes)
        ax.add_patch(PathPatch(path, facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth))


@dataclass
class PanelPreview:
    """Paths of the images produced for one panel."""

    overlay_png: str
    effect_png: str
    colour: str
    verification: PanelVerification

    def to_dict(self) -> dict[str, Any]:
        return {
            "overlay_png": self.overlay_png,
            "effect_png": self.effect_png,
            "colour": self.colour,
            "verification": self.verification.to_dict(),
        }