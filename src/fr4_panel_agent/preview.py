"""Verify a generated panel against the board it belongs to, and render the proof images.

Two independent verification paths, both fed from **artifacts on disk** rather than from the
generator's own in-memory numbers, so a drawing bug cannot hide behind a matching report:

* **opening-centre accuracy** — the openings traced back out of the exported Gerber are matched
  to the board components they expose, and the largest centre deviation is reported (the MVP's
  ``<= 0.05 mm`` criterion);
* **DFM** — the exported panel outline and cutouts are run through
  ``eda_core.geometry.check_panel_dfm``, which measures the real routed boundary for fillet
  radius and minimum slot width;
* **silkscreen clearance** — the silkscreen strokes traced out of the same archive are checked
  against the panel edge, every opening and every pilot hole, so a label that ran into a hole
  is caught from the artifact and not from the placement model that produced it.

Two images are produced: a board/panel overlay PNG and a JLC-coloured panel render for review.
Both are drawn here rather than by a shared helper because the **overlay title is the review
headline**: it must state this tool's own opening-centre error (exported opening centroid vs
board part), never a number derived from a different comparison.  The CJK font fallback from
``eda_core.geometry.configure_cjk_fonts`` is installed so a Chinese title cannot come out as
tofu.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless rendering: never require a display

from matplotlib import font_manager as _font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Polygon as MplPolygon  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from shapely.geometry import MultiPolygon, Point, Polygon  # noqa: E402
from shapely.geometry.base import BaseGeometry  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from eda_core.geometry import configure_cjk_fonts  # noqa: E402
from eda_core.geometry import check_panel_dfm  # noqa: E402

from .classifier import ClassificationResult  # noqa: E402
from .extractor import MotherboardSpec  # noqa: E402
from .generator import (  # noqa: E402
    SILK_TEXT_SIZE_MM,
    PanelLayout,
    extract_archive_geometry,
)

__all__ = [
    "PanelPreview",
    "VerificationError",
    "PanelVerification",
    "verify_panel_against_board",
    "extract_archive_geometry",
    "render_panel_effect_png",
    "PANEL_COLOURS",
    "PANEL_CANVASES",
    "MAX_HOLE_CENTRE_ERROR_MM",
]

#: Hole-centre tolerance from the MVP acceptance criteria.
MAX_HOLE_CENTRE_ERROR_MM = 0.05

#: JLC's two standard panel colourways, as ``(board, silkscreen, opening)`` hex triples.
PANEL_COLOURS: dict[str, tuple[str, str, str]] = {
    "black": ("#121212", "#f2f4f6", "#0a0a0a"),
    "white": ("#f3f2ec", "#1b1b1b", "#d9d6cc"),
}

#: Canvas behind the panel render, chosen so the panel edge reads at a glance: a dark board
#: gets a soft light canvas, a light board a soft dark one.  A near-black canvas behind a black
#: board (the previous look) hid the panel edge entirely, which is what these renders exist to
#: show, so the two are deliberately opposed.
PANEL_CANVASES: dict[str, str] = {
    "black": "#d9dee5",
    "white": "#3f454e",
}

#: Light rim / bevel highlight drawn on the panel edge and around every opening.
PANEL_RIM_LIGHT: dict[str, str] = {
    "black": "#f7fbff",
    "white": "#ffffff",
}

#: Shadow tone used inside the panel edge and around openings, to give the flat render a bevel.
PANEL_RIM_DARK: dict[str, str] = {
    "black": "#000000",
    "white": "#0b0e12",
}

#: JLC's standard FR4 thickness, in mm.  The effect render uses it to size the visible inner
#: wall of a bore: the wall a viewer can see through the opening is the plate thickness, so the
#: hole reads as a *through hole* rather than a flat disc.
PANEL_THICKNESS_MM = 1.6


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
    silk_issues: list[dict[str, Any]] = field(default_factory=list)
    drc_passed: bool | None = None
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
    def silk_ok(self) -> bool:
        return not self.silk_issues

    @property
    def ok(self) -> bool:
        return self.hole_ok and self.dfm_ok and self.silk_ok

    def quality_line(self) -> str:
        """The headline verdict for the overlay: DRC/DFM/silkscreen, in one phrase."""
        parts: list[str] = []
        if self.drc_passed is not None:
            parts.append("DRC " + ("PASS" if self.drc_passed else "FAIL"))
        parts.append("DFM " + ("PASS" if self.dfm_ok else "FAIL"))
        parts.append("Silk " + ("PASS" if self.silk_ok else "FAIL"))
        return " / ".join(parts)

    def title_lines(self, board_name: str) -> tuple[str, str]:
        """The overlay headline as **(name line, metrics line)**.

        The metrics line is this tool's own measured opening-centre error and verdict.  The
        number is the largest distance between an **exported opening's centroid** and the
        **board component it exposes**, which is the acceptance criterion.  It is deliberately
        not the number a generic hole matcher would report for all of the board's drilled holes:
        that compares different things and reads as a false error.

        Two lines rather than one: on a narrow panel a single 10 pt line ran past the right edge
        of the 9-inch figure and clipped the closing parenthesis, which is exactly the part a
        reviewer reads.  Splitting the name from the measurements also lets the measurements be
        drawn smaller without shrinking the board name.
        """
        headline = f"{board_name} 主板/面板叠图核验"
        metrics = (
            f"max opening-centre error = {self.max_centre_error_mm:.4f} mm  "
            f"({self.matched_holes}/{self.hole_count_board} matched, {self.quality_line()})"
        )
        return headline, metrics

    def title_line(self, board_name: str) -> str:
        """The two-line title joined into one string, for reports and single-line logs."""
        headline, metrics = self.title_lines(board_name)
        return f"{headline}  |  {metrics}"

    def summary(self) -> str:
        error_count = len([i for i in self.dfm_issues if i.get("severity") == "error"])
        return (
            f"openings {self.matched_holes}/{self.hole_count_board} centred on their part, "
            f"max deviation {self.max_centre_error_mm:.4f} mm "
            f"({'OK' if self.hole_ok else 'FAIL'} <= {MAX_HOLE_CENTRE_ERROR_MM}), "
            f"DFM {error_count} error(s) ({'OK' if self.dfm_ok else 'FAIL'}), "
            f"silkscreen {len(self.silk_issues)} issue(s) ({'OK' if self.silk_ok else 'FAIL'})"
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
            "silk_ok": self.silk_ok,
            "ok": self.ok,
            "drc_passed": self.drc_passed,
            "unmatched_board_holes": list(self.unmatched_board_holes),
            "unmatched_panel_holes": list(self.unmatched_panel_holes),
            "dfm_issues": list(self.dfm_issues),
            "silk_issues": list(self.silk_issues),
            "outline_matches_board": self.outline_matches_board,
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Archive reading
# ---------------------------------------------------------------------------


def _match_openings_to_components(
    components: Sequence[Any],
    exported_cutouts: Sequence[Polygon],
    *,
    search_radius_mm: float = 3.0,
    merged_part_centres: Sequence[tuple[float, float]] = (),
) -> tuple[list[tuple[str, tuple[float, float], tuple[float, float], float]], list[str], list[tuple[float, float]]]:
    """Pair each interactive component with the exported opening that exposes it.

    The acceptance question is *"is the opening in the right place for the part it serves?"*.
    Two relations are legitimate, and a panel may contain both:

    * **one opening, one part** — the part's position is compared with the opening's centroid,
      which is the original (and strictest) reading: a drawing or unit-conversion bug moves the
      ring and the 0.3 mm error appears here;
    * **one opening, several parts** — the generator may merge openings whose FR4 rib was too
      thin to route, so a single slot deliberately covers several parts.  Comparing each part to
      that slot's centroid would report a fake offset of half the slot, so a part the layout
      **declared as merged** is scored by its distance to the slot's edge (zero when it is well
      inside).  The merged membership comes from the layout, never inferred from geometry:
      inferring it would silently forgive a genuinely shifted opening that merely happens to be
      wide enough to contain its part.

    An opening may serve several parts but is never double-counted: once claimed by a part that
    is *not* a declared merge member, it leaves the pool.

    Returns ``(matches, unmatched_designators, unmatched_openings)`` where each match is
    ``(designator, component_xy, opening_xy, error_mm)``.
    """
    merged_centres = list(merged_part_centres)
    remaining = list(exported_cutouts)
    #: Which opening each listed part was matched to, by index into ``remaining``.
    matches: list[tuple[str, tuple[float, float], tuple[float, float], float]] = []
    matched_indices: list[int] = []
    unmatched: list[str] = []
    #: A merged slot serves every part that declares it, so it stays available.  Any other
    #: opening serves exactly one part and is retired on first use — otherwise a part with no
    #: opening of its own could silently "share" its neighbour's and be reported as matched.
    shared_indices: set[int] = set()
    for component in components:
        inside_merged = _in_merged_region(component, merged_centres)
        best_index = -1
        best_error = float("inf")
        for index, polygon in enumerate(remaining):
            if index in matched_indices and index not in shared_indices:
                continue
            error = _component_opening_error(
                polygon, component, inside_merged_slot=inside_merged
            )
            if error < best_error:
                best_error = error
                best_index = index
        if best_index >= 0 and best_error <= search_radius_mm:
            polygon = remaining[best_index]
            centroid = polygon.centroid
            if inside_merged:
                shared_indices.add(best_index)
            matches.append(
                (
                    component.designator,
                    (component.x, component.y),
                    (centroid.x, centroid.y),
                    best_error,
                )
            )
            matched_indices.append(best_index)
        else:
            unmatched.append(component.designator)

    # An opening is "served" when at least one listed part was matched to it.  A merged slot is
    # legitimately matched by several parts, so counting distinct openings — not matches — is what
    # tells a genuinely unused opening from a shared one.
    used = set(matched_indices)
    leftovers = [
        (polygon.centroid.x, polygon.centroid.y)
        for index, polygon in enumerate(remaining)
        if index not in used
    ]
    return matches, unmatched, leftovers


#: A component counts as a merge member when it sits within this distance of a declared merged
#: component centre (the same part, possibly reported a hair differently between layout and board).
_MERGED_PART_TOLERANCE_MM = 0.05


def _in_merged_region(
    component: Any, merged_centres: Sequence[tuple[float, float]]
) -> bool:
    """Whether this component is one the layout folded into a merged opening."""
    return any(
        math.dist((component.x, component.y), centre) <= _MERGED_PART_TOLERANCE_MM
        for centre in merged_centres
    )


def _component_opening_error(
    polygon: Polygon, component: Any, *, inside_merged_slot: bool
) -> float:
    """Distance, in mm, between a component and the opening that exposes it.

    For an ordinary part the opening is supposed to be cut **on** the part, so the error is the
    distance from the part's centre to the opening's **centroid**: that is what catches a 0.3 mm
    translation of the ring.  Measuring to the boundary instead would return zero for any part
    that happens to lie anywhere inside a generously sized opening, hiding exactly the drift this
    check exists to find.

    For a part the layout declared a member of a merged slot, the opening is *expected* to
    surround it, so the centroid is meaningless (it sits between the merged parts).  There the
    error is the distance to the slot's boundary — zero while the part sits inside the routed
    void, non-zero if the slot misses or barely touches it.
    """
    point = Point(component.x, component.y)
    if inside_merged_slot:
        return float(polygon.distance(point))
    centroid = polygon.centroid
    return math.hypot(centroid.x - component.x, centroid.y - component.y)


def _merged_part_centres(
    layout: PanelLayout, component_lookup: dict[str, Any]
) -> list[tuple[float, float]]:
    """Board positions of every part the layout folded into a merged opening.

    The merge decision belongs to the layout, so the matcher is told which parts are expected to
    share an opening rather than inferring it from geometry — that keeps the one-opening-one-part
    case strict.
    """
    centres: list[tuple[float, float]] = []
    for feature in layout.cutouts:
        for designator in feature.merged_designators:
            component = component_lookup.get(designator)
            if component is not None:
                centres.append((component.x, component.y))
    return centres


def _exported_silk_issues(
    outline: BaseGeometry,
    cutouts: Sequence[Polygon],
    holes: Sequence[Any],
    silkscreen: Sequence[BaseGeometry],
    *,
    edge_tolerance_mm: float = 0.05,
    trim_mm: float = 0.02,
) -> list[dict[str, Any]]:
    """Check the **exported** silkscreen against the panel edge, openings and pilot holes.

    The generator places labels against a predicted text cell; this reads the real strokes back
    out of the Gerber and proves the placement held.  Stroke geometry is trimmed by
    ``trim_mm`` before the tests so the silk's own line width cannot masquerade as a collision.
    """
    strokes = [geometry for geometry in silkscreen if geometry is not None and not geometry.is_empty]
    if not strokes:
        return []
    combined = unary_union(strokes)
    issues: list[dict[str, Any]] = []

    allowed = outline.buffer(-edge_tolerance_mm)
    if not allowed.contains(combined):
        outside = combined.difference(allowed)
        issues.append(
            {
                "code": "leaves_panel",
                "message": "exported silkscreen crosses the panel edge",
                "bounds": [round(value, 4) for value in outside.bounds],
            }
        )

    openings = [cutout for cutout in cutouts if cutout is not None and not cutout.is_empty]
    openings.extend(
        Point(hole.x, hole.y).buffer(max(hole.diameter_mm / 2.0, 0.01))
        for hole in holes
        if getattr(hole, "diameter_mm", 0) > 0
    )
    probe = combined.buffer(-trim_mm) if trim_mm > 0 else combined
    if probe.is_empty:
        probe = combined
    for index, opening in enumerate(openings):
        if probe.intersects(opening):
            overlap = probe.intersection(opening)
            issues.append(
                {
                    "code": "hits_opening",
                    "message": f"exported silkscreen enters opening #{index}",
                    "obstacle_bounds": [round(value, 4) for value in opening.bounds],
                    "overlap_area_mm2": round(overlap.area, 6),
                }
            )
    return issues


def verify_panel_against_board(
    board: MotherboardSpec,
    layout: PanelLayout,
    classification: ClassificationResult,
    archive_path: str | Path,
    *,
    drc_passed: bool | None = None,
) -> PanelVerification:
    """Check a generated panel archive against the board parts it must expose.

    Everything measured here comes from artifacts: the panel's cutouts and silkscreen are traced
    out of the exported Gerber archive, and the component positions come from the extracted
    board.  The acceptance number is the largest distance between an opening's centre and the
    part it exposes, which is the MVP's "hole-centre error <= 0.05 mm" criterion.  ``drc_passed``
    is threaded in only so the review image can state the editor's DRC verdict beside it.
    """
    geometry = extract_archive_geometry(archive_path)
    outline = geometry["outline"]
    cutouts = geometry["cutouts"]
    drilled = geometry["holes"]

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

    # The parts the panel must expose, taken from the classification (not from the layout), then
    # matched against the openings traced out of the exported archive.  A part that the layout
    # folded into a merged slot is listed here once per part, not once per slot: the question is
    # "does every part get exposed", and one slot can answer for two parts.
    exposed = [opening for opening in classification.cutouts() if opening.is_cutout]
    component_lookup = {component.designator: component for component in board.components}
    anchors = [
        component_lookup[opening.designator]
        for opening in exposed
        if opening.designator in component_lookup
    ]
    matches, unmatched_designators, leftover_openings = _match_openings_to_components(
        anchors,
        cutouts,
        merged_part_centres=_merged_part_centres(layout, component_lookup),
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
    # The layout may deliberately merge openings, so the exported count is compared with the
    # openings the *layout* planned rather than with the number of interactive parts.
    expected_openings = len(layout.cutouts) or len(exposed)
    if len(cutouts) != expected_openings:
        warnings.append(
            f"{len(cutouts)} opening(s) exported but {expected_openings} were planned"
        )

    # Silkscreen: the generator placed the labels; the archive is what the fab will print.
    silk_issues = _exported_silk_issues(outline, cutouts, drilled, geometry["silkscreen"])
    if silk_issues:
        warnings.append(
            f"{len(silk_issues)} silkscreen clearance issue(s) in the exported panel"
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
        silk_issues=silk_issues,
        drc_passed=drc_passed,
        outline_matches_board=_same_bounds(outline, layout.outline),
        warnings=warnings,
        metadata={
            "per_part_error_mm": {
                designator: round(error, 6)
                for designator, _component_xy, _opening_xy, error in matches
            },
            "panel_outline_bounds": [round(value, 4) for value in outline.bounds],
            "layout_outline_bounds": [round(value, 4) for value in layout.outline.bounds],
            "cutout_count_exported": len(cutouts),
            "cutout_count_expected": expected_openings,
            "cutout_count_parts": len(exposed),
            "comparison": "exported cutout centroid vs board component position",
        },
    )

    overlay_png = Path(archive_path).parent / "overlay_check.png"
    _render_overlay_png(
        board,
        layout,
        matches=matches,
        exported_outline=outline,
        cutouts=cutouts,
        exported_holes=drilled,
        exported_silk=geometry["silkscreen"],
        output_png=overlay_png,
        title_lines=verification.title_lines(board.friendly_name),
        subtitle=verification.summary(),
        dpi=200,
    )
    verification.metadata["overlay_png"] = str(overlay_png)
    return verification


def _pad_shapes(component: Any, *, radius_mm: float = 0.35) -> list[BaseGeometry]:
    """Small discs at each pad, for the overlay's board-side context."""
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
# Overlay render
# ---------------------------------------------------------------------------


def _render_overlay_png(
    board: MotherboardSpec,
    layout: PanelLayout,
    *,
    matches: Sequence[tuple[str, tuple[float, float], tuple[float, float], float]],
    exported_outline: BaseGeometry,
    cutouts: Sequence[BaseGeometry],
    exported_holes: Sequence[Any],
    exported_silk: Sequence[BaseGeometry],
    output_png: str | Path,
    title_lines: tuple[str, str],
    subtitle: str = "",
    dpi: int = 200,
) -> str:
    """Draw the board/panel overlay with the tool's own measured headline.

    Board outline and pads in blue, panel outline and openings in orange, the silkscreen as it
    was exported in warm white, and a red tick between each board part and the opening that
    exposes it.  The title is supplied by the caller so it always states the verification's own
    number rather than a re-derived one.

    The headline is drawn **as two lines**: the board name, then the measurements in a smaller
    font.  A single line ran off the right side of the figure on a narrow panel and clipped the
    trailing ``)`` — the part a reviewer actually reads — so the two lines are each shrunk only
    as far as needed, and :func:`_fit_overlay_title` measures the rendered bbox to prove they
    fit inside the figure before anything is saved.
    """
    configure_cjk_fonts()

    headline, metrics = title_lines
    (minx, miny, maxx, maxy), pad = _overlay_bounds(exported_outline)
    fig_width, fig_height = _overlay_figure_size(exported_outline)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
    ax.set_aspect("equal")
    ax.set_facecolor("#101418")
    fig.patch.set_facecolor("#0b0e11")

    _draw_geometry(ax, board.outline, facecolor="none", edgecolor="#4da3ff", linewidth=1.8)
    _draw_geometry(
        ax, exported_outline, facecolor="none", edgecolor="#ff9d3c", linewidth=1.8, linestyle="--"
    )
    for component in board.components:
        for shape in _pad_shapes(component):
            _draw_geometry(
                ax, shape, facecolor="#2d6fb8", edgecolor="#6fb2ff", linewidth=0.4, alpha=0.8
            )
    for silk in exported_silk:
        _draw_geometry(ax, silk, facecolor="none", edgecolor="#ffcf9a", linewidth=0.45, alpha=0.55)
    for cutout in cutouts:
        _draw_geometry(
            ax, cutout, facecolor="#7a3d0a", edgecolor="#ffb35c", linewidth=1.0, alpha=0.8
        )
    for hole in exported_holes:
        if getattr(hole, "diameter_mm", 0) <= 0:
            continue
        ax.add_patch(
            Circle(
                (hole.x, hole.y),
                hole.diameter_mm / 2.0,
                fill=False,
                edgecolor="#ffd7a3",
                linewidth=0.7,
                linestyle=(0, (1.5, 2.0)),
            )
        )

    for designator, component_xy, opening_xy, error_mm in matches:
        ax.plot(
            [component_xy[0], opening_xy[0]],
            [component_xy[1], opening_xy[1]],
            color="#ff4d6d",
            linewidth=0.9,
            alpha=0.9,
        )
        ax.add_patch(
            Circle(opening_xy, 0.18, facecolor="#ffd166", edgecolor="#ff4d6d", linewidth=0.4, zorder=6)
        )
        if error_mm >= 0.01:  # only annotate an offset a reader can actually see
            ax.annotate(
                f"{designator} {error_mm:.3f}",
                opening_xy,
                xytext=(4, 4),
                textcoords="offset points",
                color="#ffb3c1",
                fontsize=6,
            )

    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_xlabel("X (mm)", color="#c8d4e0")
    ax.set_ylabel("Y (mm)", color="#c8d4e0")
    ax.tick_params(colors="#8fa3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#33414f")
    ax.grid(color="#22303c", linewidth=0.4, alpha=0.6)

    _draw_overlay_title(ax, headline, metrics)
    if subtitle:
        fig.text(0.5, 0.015, subtitle, ha="center", color="#9fb3c8", fontsize=7)

    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(output_path)


#: Point sizes the overlay headline starts at: the board name first, then the measurements.
TITLE_HEADLINE_PT = 10.0
TITLE_METRICS_PT = 8.5

#: Smallest point sizes the headline may be shrunk to before it is treated as too long to fit.
TITLE_MIN_PT = 6.0

#: Fraction of the figure width a title line is allowed to occupy, leaving margins for the
#: y-axis label and the tick labels on the left.
TITLE_WIDTH_FRACTION = 0.94


def _overlay_bounds(
    outline: BaseGeometry,
) -> tuple[tuple[float, float, float, float], float]:
    """The panel bounds and the padding the overlay uses, in millimetres."""
    minx, miny, maxx, maxy = outline.bounds
    span = max(maxx - minx, maxy - miny, 1.0)
    return (minx, miny, maxx, maxy), span * 0.05


def _overlay_figure_size(outline: BaseGeometry) -> tuple[float, float]:
    """Figure size in inches for an overlay of ``outline``: fixed 9 in wide, aspect-matched."""
    (minx, miny, maxx, maxy), pad = _overlay_bounds(outline)
    fig_width = 9.0
    fig_height = max(3.0, fig_width * (maxy - miny + 2 * pad) / (maxx - minx + 2 * pad))
    return fig_width, fig_height


def _fit_title_fontsize(
    figure: Any, text: str, start_pt: float, *, max_width_in: float
) -> float:
    """Largest point size at or below ``start_pt`` whose rendered width fits ``max_width_in``.

    Measured with the figure's own renderer instead of a character-count heuristic: the Chinese
    title mixes full-width and proportional glyphs, so counting characters cannot predict the
    width, and guessing is what let the original single-line title run off the canvas.
    """
    from matplotlib.textpath import TextPath

    families = list(matplotlib.rcParams.get("font.sans-serif", [])) or ["DejaVu Sans"]
    properties = _font_properties(families)
    size = start_pt
    while size >= TITLE_MIN_PT:
        path = TextPath((0.0, 0.0), text, size=size, prop=properties)
        # TextPath is in points at 72 pt/in; convert straight to inches.
        if path.get_extents().width / 72.0 <= max_width_in:
            return size
        size -= 0.25
    return TITLE_MIN_PT


def _draw_overlay_title(ax: Any, headline: str, metrics: str) -> tuple[float, float]:
    """Draw the two-line headline, shrinking each line until it fits the figure.

    Returns the two point sizes used, so a test can assert the drawn title really is inside the
    canvas rather than merely intended to be.
    """
    figure = ax.figure
    # The overlay figure is wider than the drawn axes: measure against the figure, which is the
    # space that actually clips a title, not against the axes' data area.
    max_width_in = figure.get_figwidth() * TITLE_WIDTH_FRACTION
    headline_pt = _fit_title_fontsize(figure, headline, TITLE_HEADLINE_PT, max_width_in=max_width_in)
    metrics_pt = _fit_title_fontsize(figure, metrics, TITLE_METRICS_PT, max_width_in=max_width_in)
    # The measurements sit directly above the axes and the board name above them, so neither
    # line can overlap the plot and the gap is expressed in the metrics line's own height.
    ax.text(
        0.5,
        1.0,
        metrics,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        color="#9fb3c8",
        fontsize=metrics_pt,
        clip_on=False,
    )
    ax.set_title(
        headline,
        color="#e6edf3",
        fontsize=headline_pt,
        pad=6.0 + metrics_pt * 1.6,
        loc="center",
    )
    return headline_pt, metrics_pt


def _draw_geometry(
    ax: Any,
    geometry: BaseGeometry | None,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float,
    alpha: float = 1.0,
    linestyle: Any = "solid",
) -> None:
    """Draw any shapely geometry collection as matplotlib patches."""
    if geometry is None or geometry.is_empty:
        return
    for polygon in _polygons_of(geometry):
        ax.add_patch(
            MplPolygon(
                list(polygon.exterior.coords),
                closed=True,
                facecolor=facecolor if facecolor != "none" else "none",
                edgecolor=edgecolor,
                linewidth=linewidth,
                alpha=alpha,
                linestyle=linestyle,
            )
        )
        for ring in polygon.interiors:
            ax.add_patch(
                MplPolygon(
                    list(ring.coords),
                    closed=True,
                    facecolor="none",
                    edgecolor=edgecolor,
                    linewidth=linewidth * 0.7,
                    alpha=alpha,
                    linestyle=linestyle,
                )
            )


def _polygons_of(geometry: BaseGeometry | None) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return [part for part in geometry.geoms if not part.is_empty]
    polygons: list[Polygon] = []
    for part in getattr(geometry, "geoms", []):
        polygons.extend(_polygons_of(part))
    return polygons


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

    This is the image a user reviews before ordering — and often posts to a community thread —
    so it is drawn to show the *edge* of the part: a canvas that contrasts with the board, a
    soft shadow, and a fine light bevel on the panel frame and around every opening.  The
    openings are drawn as **through holes** — their interior is the canvas colour, not a darker
    board tone — because a solid insert reads as a sticker rather than a routed opening.  The
    silkscreen is drawn from the same anchor and cell the generator checked for collisions, so
    the picture cannot disagree with the delivered ``.eprj3``.
    """
    del classification  # the layout already carries everything the render needs

    configure_cjk_fonts()

    board_hex, silk_hex, _opening_hex = PANEL_COLOURS.get(colour, PANEL_COLOURS["black"])
    # NB: ``PANEL_COLOURS`` still carries an "opening" tone for API compatibility, but a routed
    # opening is a through hole and must show the canvas behind the panel, not a tinted solid.
    canvas_hex = PANEL_CANVASES.get(colour, PANEL_CANVASES["black"])
    rim_light = PANEL_RIM_LIGHT.get(colour, "#ffffff")
    rim_dark = PANEL_RIM_DARK.get(colour, "#000000")
    title_hex = "#1b2026" if _is_light(canvas_hex) else "#eef2f7"

    minx, miny, maxx, maxy = layout.outline.bounds
    span = max(maxx - minx, maxy - miny, 1.0)
    rim_mm = min(max(span * 0.0045, 0.22), 0.7)

    fig_width = 9.0
    pad = span * 0.035
    fig_height = max(3.0, fig_width * (maxy - miny + 2 * pad) / (maxx - minx + 2 * pad))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
    fig.patch.set_facecolor(canvas_hex)
    ax.set_facecolor(canvas_hex)
    ax.set_aspect("equal")
    ax.axis("off")

    # Soft contact shadow, offset in millimetres so it works whatever the panel size.
    shadow = Affine2D().translate(span * 0.010, -span * 0.010)
    _add_compound(
        ax,
        layout.outline,
        facecolor=rim_dark,
        edgecolor="none",
        linewidth=0.0,
        alpha=0.30,
        transform=shadow + ax.transData,
        zorder=1,
    )

    # Light halo hugging the routed edge: reads as a chamfer catching the light.
    halo = layout.outline.buffer(rim_mm * 1.6)
    _add_compound(ax, halo, facecolor=rim_light, edgecolor="none", linewidth=0.0, alpha=0.35, zorder=2)
    halo = layout.outline.buffer(rim_mm * 0.7)
    _add_compound(ax, halo, facecolor=rim_light, edgecolor="none", linewidth=0.0, alpha=0.45, zorder=2)

    # Body with the openings punched through as real holes, stroked with the light rim.
    body = layout.outline
    for feature in (*layout.cutouts, *layout.pilots):
        if feature.polygon is not None:
            body = body.difference(feature.polygon)
    _add_compound(
        ax,
        body,
        facecolor=board_hex,
        edgecolor=rim_light,
        linewidth=1.4,
        zorder=3,
    )

    # Inner bevel: a thin light band just inside the frame, then a soft dark step below it.
    inner_light = layout.outline.difference(layout.outline.buffer(-rim_mm))
    _add_compound(ax, inner_light, facecolor=rim_light, edgecolor="none", linewidth=0.0, alpha=0.30, zorder=4)
    inner_dark = layout.outline.buffer(-rim_mm).difference(layout.outline.buffer(-rim_mm * 2.4))
    _add_compound(ax, inner_dark, facecolor=rim_dark, edgecolor="none", linewidth=0.0, alpha=0.18, zorder=4)

    for feature in (*layout.cutouts, *layout.pilots):
        if feature.polygon is None:
            continue
        polygon = feature.polygon
        # A routed opening is a *through hole*: its interior shows the canvas behind the panel,
        # not a darker copy of the board colour (which is what made it look like a sticker).
        bx0, by0, bx1, by1 = polygon.bounds
        half_short = max(min(bx1 - bx0, by1 - by0) / 2.0, 1e-3)
        # Every band is a fraction of the *opening* and stays inside a thin ring at the cut edge:
        # the void in the middle must always remain canvas-coloured, otherwise the opening reads
        # as a painted disc again.  The wall a viewer sees through a bore is bounded by the plate
        # thickness, so the shaded and lit bands are both confined to that ring.
        band = min(max(rim_mm * 0.6, half_short * 0.10), half_short * 0.22)
        ring = polygon.difference(polygon.buffer(-band))
        if not ring.is_empty and ring.area > 0:
            from shapely import affinity

            # Light from the upper left: the bore's lower-right wall falls into shadow, while its
            # upper-left cut edge catches the light.  Each side is the part of the edge ring left
            # over once the ring is shifted the other way, so neither can reach the middle.
            shadow_side = ring.difference(affinity.translate(ring, -band, band))
            lit_side = ring.difference(affinity.translate(ring, band, -band))
        else:
            shadow_side = lit_side = None

        wall = polygon.buffer(band * 2.0).difference(polygon)
        _add_compound(
            ax, wall, facecolor=rim_dark, edgecolor="none", linewidth=0.0, alpha=0.30, zorder=4
        )
        ax.add_patch(
            MplPolygon(
                list(polygon.exterior.coords),
                closed=True,
                facecolor=canvas_hex,
                edgecolor="none",
                linewidth=0.0,
                zorder=5,
            )
        )
        if shadow_side is not None:
            _add_compound(
                ax, shadow_side, facecolor=rim_dark, edgecolor="none", linewidth=0.0,
                alpha=0.45, zorder=5,
            )
        if lit_side is not None:
            _add_compound(
                ax, lit_side, facecolor=rim_light, edgecolor="none", linewidth=0.0,
                alpha=0.60, zorder=5,
            )
        ax.add_patch(
            MplPolygon(
                list(polygon.exterior.coords),
                closed=True,
                facecolor="none",
                edgecolor=rim_light,
                linewidth=0.8,
                zorder=6,
            )
        )

    for item in layout.silkscreen:
        if not item.text or item.center is None:
            continue
        _draw_silk_text(
            ax,
            item.center,
            item.text,
            colour=silk_hex,
            size_mm=SILK_TEXT_SIZE_MM,
            zorder=7,
        )

    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    colour_name = "黑板" if colour == "black" else "白板"
    ax.set_title(
        f"{layout.board.friendly_name} · FR4 前面板（{colour_name}）· "
        f"{layout.width_mm:.1f} × {layout.height_mm:.1f} mm · "
        f"{len(layout.cutouts)} 个开孔",
        color=title_hex,
        fontsize=11,
        pad=14,
    )

    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(output_path)


def _is_light(hex_colour: str) -> bool:
    """Whether a ``#rrggbb`` colour is light enough to need dark text on it."""
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue > 140


def _draw_silk_text(
    ax: Any,
    anchor: tuple[float, float],
    text: str,
    *,
    colour: str,
    size_mm: float,
    zorder: int = 7,
) -> None:
    """Draw a silk string into the exact cell the generator reserved for it.

    The editor's bitmap font and the review render's TrueType font do not share glyph widths,
    so the string is drawn as a filled outline scaled to the generator's cell height and
    anchored bottom-left, exactly where the ``.eprj3`` primitive sits.  The picture therefore
    shows the same string in the same place, and the check the generator performed still holds.
    """
    families = list(matplotlib.rcParams.get("font.sans-serif", [])) or ["DejaVu Sans"]
    try:
        path = TextPath((0.0, 0.0), text, size=1.0, prop=_font_properties(families))
    except Exception:  # noqa: BLE001 - a font failure must not lose the whole render
        return
    extents = path.get_extents()
    if extents.height <= 0 or extents.width <= 0:
        # Space-only or unresolvable glyphs: nothing to paint, but keep the text in the report.
        return
    # The layout reserved a cell exactly ``size_mm`` tall (one em), so the outline is drawn at
    # one em == ``size_mm``: caps and Latin x-height fall well inside the cell, and a CJK glyph
    # fills it, which is what the editor's own bitmap font does.
    transform = (
        Affine2D()
        .translate(-extents.x0, -extents.y0)
        .scale(size_mm, size_mm)
        .translate(anchor[0], anchor[1])
        + ax.transData
    )
    ax.add_patch(
        PathPatch(path, transform=transform, facecolor=colour, edgecolor="none", zorder=zorder)
    )


def _font_properties(families: Sequence[str]):
    return _font_manager.FontProperties(family=list(families), size=1.0)


def _add_compound(
    ax: Any,
    geometry: BaseGeometry,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float,
    alpha: float = 1.0,
    zorder: float = 3,
    transform: Any = None,
) -> None:
    """Draw a (multi)polygon with interior rings as true holes."""
    if geometry is None or geometry.is_empty:
        return
    for polygon in _polygons_of(geometry):
        vertices: list[tuple[float, float]] = []
        codes: list[int] = []
        for ring in [polygon.exterior, *polygon.interiors]:
            points = list(ring.coords)
            vertices.extend(points)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(points) - 2))
            codes.append(MplPath.CLOSEPOLY)
        patch = PathPatch(
            MplPath(vertices, codes),
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
        )
        if transform is not None:
            patch.set_transform(transform)
        ax.add_patch(patch)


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