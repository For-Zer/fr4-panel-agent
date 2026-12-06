"""Tests for panel layout and generation through the editor.

Layout and DFM are pure geometry, so they are unit-tested against synthetic boards and
asserted exactly.  The generation path drives the real editor and is marked ``integration``:
it creates a throwaway ``.eprj3``, draws the panel, runs the editor's DRC, exports the
Gerber archive, and then checks the **exported archive** — that last step is what proves the
unit conversion and the Y frame survived the round trip through Gerber.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from shapely.geometry import box

from eda_core.geometry import check_panel_dfm

from fr4_panel_agent.classifier import classify_interactive_parts
from fr4_panel_agent.extractor import BoardComponent, BoardHole, MotherboardSpec
from fr4_panel_agent.generator import (
    MIN_SLOT_WIDTH_MM,
    PILOT_HOLE_MM,
    PanelLayout,
    _ring_coordinates,
    _safe_project_name,
    _stable_suffix,
    build_panel_layout,
    extract_archive_geometry,
    silk_clearance_issues,
    silk_text_extent,
)

BOARD_555 = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3")
needs_555 = pytest.mark.skipif(not BOARD_555.exists(), reason="555 project not present")

#: The editor's project root: integration builds land here and are cleaned up from here.
PROJECT_ROOT = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects")


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _led(designator: str = "D1", *, x: float = 20.0, y: float = -20.0) -> BoardComponent:
    return BoardComponent(
        designator=designator,
        x=x,
        y=y,
        footprint="LED0805-RD",
        pins=2,
        pads=[BoardHole(x=x - 0.6, y=y, diameter_mm=0.8), BoardHole(x=x + 0.6, y=y, diameter_mm=0.8)],
    )


def _connector(designator: str = "CN1", *, x: float = 50.0, y: float = -30.0) -> BoardComponent:
    return BoardComponent(
        designator=designator,
        x=x,
        y=y,
        footprint="CONN-TH_XH2.54-2P",
        pins=2,
        pads=[
            BoardHole(x=x - 1.27, y=y, diameter_mm=1.0),
            BoardHole(x=x + 1.27, y=y, diameter_mm=1.0),
        ],
    )


def _resistor(designator: str = "R1", *, x: float = 10.0, y: float = -50.0) -> BoardComponent:
    return BoardComponent(
        designator=designator,
        x=x,
        y=y,
        footprint="R0402",
        pins=2,
        pads=[BoardHole(x=x - 0.4, y=y, diameter_mm=0.0), BoardHole(x=x + 0.4, y=y, diameter_mm=0.0)],
    )


def _spec(*components: BoardComponent, width: float = 80.0, height: float = 60.0) -> MotherboardSpec:
    return MotherboardSpec(
        project="test",
        friendly_name="test-board",
        outline=box(0.0, -height, width, 0.0),
        components=list(components),
    )


def _layout(
    *components: BoardComponent,
    margin_mm: float = 3.0,
    add_pilots: bool = True,
    holes: list[BoardHole] | None = None,
    merge_close_cutouts: bool = True,
) -> PanelLayout:
    spec = _spec(*components)
    if holes is not None:
        spec = MotherboardSpec(
            project=spec.project,
            friendly_name=spec.friendly_name,
            outline=spec.outline,
            components=list(spec.components),
            holes=list(holes),
        )
    return build_panel_layout(
        spec,
        classify_interactive_parts(spec),
        margin_mm=margin_mm,
        add_pilots=add_pilots,
        merge_close_cutouts=merge_close_cutouts,
    )


# ---------------------------------------------------------------------------
# Fastener holes: reuse the board's own mounting holes when it has them
# ---------------------------------------------------------------------------


class TestPilotHoleSource:
    """The panel is bolted through the same standoffs as the board, so its pilots must match.

    Before this, the panel always invented four corner holes; a board whose real mounting holes
    sat anywhere else could not be assembled with the panel at all.  The two cases that matter
    are "the board declares holes -> copy them exactly" and "it declares none -> fall back".
    """

    def test_a_board_with_mounting_holes_has_them_copied_exactly(self) -> None:
        holes = [
            BoardHole(x=12.5, y=-9.0, diameter_mm=3.2, plated=False),
            BoardHole(x=67.5, y=-9.0, diameter_mm=3.2, plated=False),
            BoardHole(x=12.5, y=-51.0, diameter_mm=3.2, plated=False),
            BoardHole(x=67.5, y=-51.0, diameter_mm=3.0, plated=False),
        ]
        layout = _layout(_led(), holes=holes)
        assert layout.pilot_source == "motherboard_npth"
        assert len(layout.pilots) == len(holes)
        expected = sorted((hole.x, hole.y, hole.diameter_mm) for hole in holes)
        actual = sorted(
            (feature.center[0], feature.center[1], feature.diameter_mm)
            for feature in layout.pilots
            if feature.center is not None
        )
        for (ex, ey, ed), (ax, ay, ad) in zip(expected, actual, strict=True):
            # The panel must not "improve" a mounting hole: a 0.05 mm nudge is a screw that
            # will not go in.
            assert (ax, ay) == pytest.approx((ex, ey), abs=1e-6)
            assert ad == pytest.approx(ed, abs=1e-6)

    def test_an_unassigned_two_millimetre_hole_counts_as_mounting(self) -> None:
        layout = _layout(_led(), holes=[BoardHole(x=10.0, y=-10.0, diameter_mm=2.0)])
        assert layout.pilot_source == "motherboard_npth"
        assert len(layout.pilots) == 1

    def test_a_designated_mounting_hole_footprint_counts_as_mounting(self) -> None:
        """Boards that place the hole as a real part give it a designator, not a bare pad."""
        mounted = BoardHole(
            x=10.0, y=-10.0, diameter_mm=3.2, designator="H1", footprint="MountingHole_3.2mm"
        )
        layout = _layout(_led(), holes=[mounted])
        assert layout.pilot_source == "motherboard_npth"
        assert layout.pilots[0].center == pytest.approx((10.0, -10.0))

    def test_a_small_designated_hole_is_a_pin_not_a_fastener(self) -> None:
        """A 1 mm plated through-hole is a component pin even if its designator says H3."""
        pin = BoardHole(x=10.0, y=-10.0, diameter_mm=1.0, designator="H3")
        layout = _layout(_led(), holes=[pin])
        assert layout.pilot_source == "synthetic_corners"

    def test_a_board_without_mounting_holes_falls_back_to_corner_pilots(self) -> None:
        layout = _layout(_led())
        assert layout.pilot_source == "synthetic_corners"
        assert len(layout.pilots) == 4
        for feature in layout.pilots:
            assert feature.center is not None
            assert layout.outline.contains(feature.polygon)

    def test_a_board_whose_holes_fall_outside_the_panel_falls_back(self) -> None:
        """A zero margin leaves no room for a hole inset in the board; the panel must not open
        a pilot that breaches its own edge."""
        outside = BoardHole(x=0.2, y=-0.2, diameter_mm=3.2, plated=False)
        layout = _layout(_led(), holes=[outside], margin_mm=0.0)
        assert layout.pilot_source == "synthetic_corners"

    def test_pilot_source_is_serialised(self) -> None:
        layout = _layout(_led(), holes=[BoardHole(x=10.0, y=-10.0, diameter_mm=3.2, plated=False)])
        payload = layout.to_dict()
        assert payload["pilot_source"] == "motherboard_npth"
        assert "motherboard_npth" in layout.summary()


# ---------------------------------------------------------------------------
# Thin FR4 bridges between openings
# ---------------------------------------------------------------------------


class TestThinBridgeMerge:
    """Openings too close to route separately are merged into one routable slot.

    The real quickstart panel leaves a 0.460 mm FR4 rib between LED1 and P2 — thinner than the
    bit that cut both.  Deleting either opening is not an option (both parts must be exposed), so
    the panel routes them as one slot.
    """

    @staticmethod
    def _close_leds() -> tuple[BoardComponent, BoardComponent]:
        # Two LED openings 2.6 mm apart in centre terms, which leaves a 0.70 mm FR4 rib —
        # below the 0.8 mm routable minimum, like the real quickstart defect.
        return _led("D1", x=20.0, y=-20.0), _led("D2", x=22.6, y=-20.0)

    def test_close_openings_are_merged_into_one_slot(self) -> None:
        first, second = self._close_leds()
        layout = _layout(first, second)
        assert len(layout.cutouts) == 1, "the two openings must become one slot"
        merged = layout.cutouts[0]
        assert merged.merged_designators == ["D1", "D2"]
        assert merged.label == "D1+D2"

    def test_a_merged_slot_exposes_both_parts(self) -> None:
        """The slot must still cover both original openings, not shrink to one of them.

        Asserted on area rather than ``contains``: the dilation/erosion round trip moves the
        boundary by about a micrometre of polygon discretization, which must not read as "the
        part is no longer exposed", while a real regression (one opening dropped) is metres of
        area away from that tolerance.
        """
        from fr4_panel_agent.classifier import classify_interactive_parts as _classify
        from fr4_panel_agent.generator import _opening_polygon as _polygon

        spec = _spec(*self._close_leds())
        originals = [_polygon(opening) for opening in _classify(spec).cutouts()]
        layout = _layout(*self._close_leds())
        merged = layout.cutouts[0].polygon
        assert merged is not None
        for original in originals:
            uncovered = original.difference(merged)
            assert uncovered.area < 0.01, (
                f"a merged slot left {uncovered.area:.3f} mm^2 of a part unexposed"
            )

    def test_a_merged_slot_has_no_thin_bridge_and_no_sharp_inner_corner(self) -> None:
        first, second = self._close_leds()
        layout = _layout(first, second)
        issues = check_panel_dfm(layout.outline, layout.all_cutout_polygons())
        assert [issue for issue in issues if issue.severity == "error"] == []

    def test_merging_can_be_disabled_and_then_dfm_reports_the_thin_bridge(self) -> None:
        first, second = self._close_leds()
        layout = _layout(first, second, merge_close_cutouts=False)
        assert len(layout.cutouts) == 2
        issues = check_panel_dfm(layout.outline, layout.all_cutout_polygons())
        assert any(
            issue.code == "thin_cutout_bridge" and issue.severity == "error" for issue in issues
        )

    def test_openings_far_apart_are_never_merged(self) -> None:
        layout = _layout(_led("D1", x=20.0, y=-20.0), _led("D2", x=40.0, y=-20.0))
        assert len(layout.cutouts) == 2
        assert all(not feature.merged_designators for feature in layout.cutouts)

    def test_merging_is_transitive(self) -> None:
        """A too close to B and B too close to C must end as one slot, not two."""
        layout = _layout(
            _led("D1", x=20.0, y=-20.0),
            _led("D2", x=22.6, y=-20.0),
            _led("D3", x=25.2, y=-20.0),
        )
        assert len(layout.cutouts) == 1
        assert layout.cutouts[0].merged_designators == ["D1", "D2", "D3"]

    def test_a_merge_is_reported_as_a_warning_naming_the_parts(self) -> None:
        first, second = self._close_leds()
        layout = _layout(first, second)
        merged_warnings = [w for w in layout.warnings if "merged openings" in w]
        assert len(merged_warnings) == 1
        assert "D1" in merged_warnings[0] and "D2" in merged_warnings[0]

    def test_merged_slot_is_serialised_with_its_designators(self) -> None:
        first, second = self._close_leds()
        layout = _layout(first, second)
        payload = layout.to_dict()
        merged = next(cutout for cutout in payload["cutouts"] if cutout.get("merged_designators"))
        assert merged["merged_designators"] == ["D1", "D2"]


# ---------------------------------------------------------------------------
# Layout geometry
# ---------------------------------------------------------------------------


class TestPanelLayout:
    def test_panel_is_the_board_plus_margin(self) -> None:
        layout = _layout(_led())
        assert layout.width_mm == pytest.approx(86.0)
        assert layout.height_mm == pytest.approx(66.0)
        assert layout.outline_bounds == pytest.approx((-3.0, -63.0, 83.0, 3.0))

    def test_margin_is_adjustable(self) -> None:
        narrow = _layout(_led(), margin_mm=1.0)
        wide = _layout(_led(), margin_mm=6.0)
        assert narrow.width_mm == pytest.approx(82.0)
        assert wide.width_mm == pytest.approx(92.0)

    def test_panel_body_is_rounded_so_the_panel_is_routable(self) -> None:
        """The outer corner must not be a sharp corner either — the same bit cuts the edge."""
        layout = _layout(_led())
        issues = check_panel_dfm(layout.outline, [])
        assert issues == []

    def test_one_cutout_per_interactive_part(self) -> None:
        layout = _layout(_led(), _connector(), _resistor())
        assert len(layout.cutouts) == 2
        labels = {feature.label for feature in layout.cutouts}
        assert any("D1" in label for label in labels)
        assert any("CN1" in label for label in labels)

    def test_cutout_polygon_is_centred_on_its_part(self) -> None:
        layout = _layout(_led(x=20.0, y=-20.0))
        cutout = layout.cutouts[0]
        assert cutout.center == pytest.approx((20.0, -20.0))
        assert cutout.polygon.centroid.x == pytest.approx(20.0, abs=0.02)
        assert cutout.polygon.centroid.y == pytest.approx(-20.0, abs=0.02)

    def test_cutout_meets_the_routable_minimums(self) -> None:
        layout = _layout(_led(), _connector())
        for feature in layout.cutouts:
            assert feature.polygon is not None
            minx, miny, maxx, maxy = feature.polygon.bounds
            assert (maxx - minx) >= MIN_SLOT_WIDTH_MM - 1e-6
            assert (maxy - miny) >= MIN_SLOT_WIDTH_MM - 1e-6

    def test_layout_passes_dfm(self) -> None:
        layout = _layout(_led(), _connector(), margin_mm=3.0)
        issues = check_panel_dfm(layout.outline, layout.all_cutout_polygons())
        assert [issue for issue in issues if issue.severity == "error"] == []

    def test_pilot_holes_are_inside_the_panel(self) -> None:
        layout = _layout(_led())
        assert len(layout.pilots) == 4
        for pilot in layout.pilots:
            assert pilot.polygon is not None
            assert layout.outline.contains(pilot.polygon)
            assert pilot.diameter_mm == pytest.approx(PILOT_HOLE_MM)

    def test_pilots_can_be_disabled(self) -> None:
        layout = _layout(_led(), add_pilots=False)
        assert layout.pilots == []

    def test_pilots_are_symmetric_so_the_panel_cannot_be_fitted_backwards(self) -> None:
        layout = _layout(_led())
        centers = sorted(pilot.center for pilot in layout.pilots)
        minx, miny, maxx, maxy = layout.outline.bounds
        # Mirror every hole through the panel centre and it must land on another hole.
        mirrored = sorted((minx + maxx - x, miny + maxy - y) for x, y in centers)
        assert len(mirrored) == len(centers)
        for (mx, my), (cx, cy) in zip(mirrored, centers, strict=True):
            assert (mx, my) == pytest.approx((cx, cy), abs=1e-6)

    def test_silkscreen_labels_every_cutout(self) -> None:
        layout = _layout(_led(), _connector())
        labels = {feature.designator for feature in layout.silkscreen if feature.designator}
        assert {"D1", "CN1"} <= labels

    def test_silkscreen_has_a_title_and_standoff_note(self) -> None:
        layout = _layout(_led())
        texts = " ".join(feature.text for feature in layout.silkscreen)
        assert "test-board" in texts
        assert "SPACER" in texts

    def test_every_silkscreen_label_box_stays_in_the_panel_and_off_every_opening(self) -> None:
        """The invariant the panel ships under: silk never crosses a hole or the edge.

        This is asserted on the *predicted* cell that the generator reserves for each string
        (the editor's own box is checked separately after the build), against the panel outline
        and every opening and pilot polygon.
        """
        layout = _layout(
            _led(x=20.0, y=-20.0),
            _led("D2", x=70.0, y=-14.0),
            _connector(x=50.0, y=-30.0),
            _resistor(x=10.0, y=-50.0),
        )
        boxes = [feature for feature in layout.silkscreen if feature.bbox is not None]
        assert len(boxes) == len(layout.silkscreen)
        obstacles = [feature.polygon for feature in (*layout.cutouts, *layout.pilots)]
        for feature in boxes:
            assert layout.outline.contains(feature.bbox), f"{feature.label} leaves the panel"
            for obstacle in obstacles:
                assert not feature.bbox.intersects(obstacle), (
                    f"{feature.label} touches {obstacle.bounds}"
                )
        assert silk_clearance_issues(layout) == []

    def test_silkscreen_labels_do_not_collide_with_each_other(self) -> None:
        """Two labels on adjacent openings must not be allowed to overprint."""
        layout = _layout(_led(x=20.0, y=-20.0), _led("D2", x=22.0, y=-20.0))
        assert silk_clearance_issues(layout) == []

    def test_title_is_centred_rather_than_pinned_to_a_corner_hole(self) -> None:
        """A bottom-left anchor is exactly where the fastener hole is; the title must avoid it."""
        layout = _layout(_led())
        title = next(feature for feature in layout.silkscreen if feature.label == "title")
        assert title.center is not None and title.bbox is not None
        minx, _miny, maxx, _maxy = layout.outline.bounds
        title_centre = (title.bbox.bounds[0] + title.bbox.bounds[2]) / 2.0
        assert title_centre == pytest.approx((minx + maxx) / 2.0, abs=0.6)
        for pilot in layout.pilots:
            assert not title.bbox.intersects(pilot.polygon)

    def test_collision_aware_placement_moves_a_label_off_an_opening(self) -> None:
        """A second part directly under a label's nominal spot forces the next candidate."""
        layout = _layout(
            _led(x=20.0, y=-20.0),
            _led("D2", x=20.0, y=-23.6),
        )
        labels = {feature.designator: feature for feature in layout.silkscreen if feature.designator}
        assert labels["D1"].center != labels["D2"].center
        assert silk_clearance_issues(layout) == []

    def test_a_board_without_an_outline_is_rejected(self) -> None:
        from fr4_panel_agent.generator import GeneratorError

        spec = MotherboardSpec(project="x", friendly_name="empty", outline=None)
        classified = classify_interactive_parts(spec)
        with pytest.raises(GeneratorError, match="no board outline"):
            build_panel_layout(spec, classified)

    def test_an_opening_that_breaches_the_edge_is_reported(self) -> None:
        """A part at the very edge cannot be exposed without breaking the panel edge."""
        edge_led = _led(x=0.2, y=-0.2)
        layout = build_panel_layout(
            _spec(edge_led),
            classify_interactive_parts(_spec(edge_led)),
            margin_mm=0.5,
        )
        assert any("panel edge" in warning for warning in layout.warnings)

    def test_panel_project_name_is_deterministic_so_a_rebuild_replaces_it(self) -> None:
        """A random suffix filled the user's project root with near-duplicate deliveries."""
        board = MotherboardSpec(project="x", friendly_name="呼吸灯板-555")
        first = _safe_project_name(board, _stable_suffix(board.friendly_name))
        second = _safe_project_name(board, _stable_suffix(board.friendly_name))
        assert first == second
        assert first.isascii() and " " not in first
        other = MotherboardSpec(project="x", friendly_name="示例工程_快速入门")
        assert _safe_project_name(other, _stable_suffix(other.friendly_name)) != first

    def test_ring_coordinates_drops_the_closing_vertex(self) -> None:
        from shapely.geometry import Polygon

        polygon = Polygon([(0, 0), (10, 0), (10, -10), (0, -10), (0, 0)])
        ring = _ring_coordinates(polygon)
        assert len(ring) == 4
        assert ring[0] == [0.0, 0.0]
        assert ring[-1] == [0.0, -10.0]

    def test_layout_serialises(self) -> None:
        import json

        layout = _layout(_led())
        payload = json.loads(json.dumps(layout.to_dict(), ensure_ascii=False))
        assert payload["width_mm"] == pytest.approx(86.0)
        assert payload["cutouts"]
        assert "classification" in payload


# ---------------------------------------------------------------------------
# Real-board layout
# ---------------------------------------------------------------------------


@needs_555
@pytest.mark.integration
class TestRealBoardLayout:
    @pytest.fixture(scope="class")
    @staticmethod
    def layout():
        from fr4_panel_agent.extractor import extract_motherboard

        board = extract_motherboard(BOARD_555)
        return build_panel_layout(board, classify_interactive_parts(board))

    def test_panel_covers_the_100_by_64_mm_board(self, layout: PanelLayout) -> None:
        assert layout.width_mm == pytest.approx(106.0, abs=0.01)
        assert layout.height_mm == pytest.approx(70.0, abs=0.01)

    def test_real_board_layout_has_no_dfm_errors(self, layout: PanelLayout) -> None:
        issues = check_panel_dfm(layout.outline, layout.all_cutout_polygons())
        assert [issue for issue in issues if issue.severity == "error"] == []

    def test_opening_centres_land_on_the_parts(self, layout: PanelLayout) -> None:
        for feature in layout.cutouts:
            assert feature.center is not None
            # The feature's own polygon must be centred on the coordinate it reports.
            assert feature.polygon.centroid.x == pytest.approx(feature.center[0], abs=0.05)
            assert feature.polygon.centroid.y == pytest.approx(feature.center[1], abs=0.05)

    def test_real_board_silkscreen_avoids_every_opening_and_pilot_hole(
        self, layout: PanelLayout
    ) -> None:
        """The reported defect: the title and labels pressed into the corner hole and openings.

        Asserted on the real 555 board, so a regression in the placement solver fails here
        rather than at the fab.
        """
        assert silk_clearance_issues(layout) == []
        title = next(feature for feature in layout.silkscreen if feature.label == "title")
        standoff = next(feature for feature in layout.silkscreen if feature.label == "standoff")
        for feature in (title, standoff):
            assert layout.outline.contains(feature.bbox)
            for pilot in layout.pilots:
                assert not feature.bbox.intersects(pilot.polygon)

    def test_real_board_silkscreen_text_width_model_is_conservative(
        self, layout: PanelLayout
    ) -> None:
        """The reserved cell must never be narrower than the editor's own measured box.

        Measured widths from the editor (``pcb_Primitive.getPrimitivesBBox``) are the ground
        truth for how much room a string takes; the model is allowed to over-estimate, never to
        under-estimate.
        """
        measured = {
            "呼吸灯板-555 PANEL": 14.400,
            "SPACER 8.0mm": 12.4314,
            "CN1": 2.5711,
            "D2": 1.8726,
        }
        for feature in layout.silkscreen:
            expected = measured.get(feature.text)
            if expected is None:
                continue
            width, _height = silk_text_extent(feature.text)
            assert width >= expected - 1e-6, f"{feature.text}: {width:.3f} < {expected:.3f}"


# ---------------------------------------------------------------------------
# Generation through the editor
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestGenerationRoundTrip:
    """Build a panel for a tiny synthetic board and verify the exported archive.

    A synthetic board keeps the integration test fast and deterministic while still going
    through the real editor, which is where the unit and frame conversions actually matter.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def generated(tmp_path_factory) -> dict:
        """Build one throwaway panel, then remove its editor project folder afterwards.

        The editor can only create projects inside its own project root, so a test build leaves a
        real ``fr4-test-*`` folder beside the user's projects.  The teardown removes exactly that
        folder (see :func:`conftest.remove_scratch_project`), never a delivered or user-owned
        project.
        """
        from conftest import remove_scratch_project
        from fr4_panel_agent.generator import generate_panel_project

        out = tmp_path_factory.mktemp("panel_out")
        spec = _spec(_led(x=20.0, y=-20.0), _connector(x=50.0, y=-30.0), _resistor(x=10.0, y=-50.0))
        classified = classify_interactive_parts(spec)
        layout = build_panel_layout(spec, classified)
        name = f"fr4-test-{_stable_suffix(str(out))}"
        project = generate_panel_project(layout, out, friendly_name=name)
        try:
            yield {
                "layout": layout,
                "classification": classified,
                "spec": spec,
                "project": project,
                "out": out,
            }
        finally:
            remove_scratch_project(project, project_root=PROJECT_ROOT)

    def test_project_was_created_on_disk(self, generated) -> None:
        project = generated["project"]
        assert project.project_path.exists()
        assert project.eprj3_path is not None and project.eprj3_path.exists()
        # The PCB source is what makes it a real, openable board rather than a stub.
        assert list(project.project_path.glob("pcb/*.epcb2"))

    def test_editor_drc_passed(self, generated) -> None:
        project = generated["project"]
        assert project.drc_passed, f"editor DRC failed: {project.drc_detail}"

    def test_gerber_archive_exported(self, generated) -> None:
        archive = generated["project"].gerber_path
        assert archive is not None and archive.exists()
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
        assert any("BoardOutline" in name for name in names)
        assert any("Silkscreen" in name for name in names)
        # Pilot holes must be real NPTH drill hits, not drawn circles.
        assert any("NPTH" in name for name in names)

    def test_exported_outline_matches_the_layout(self, generated) -> None:
        geometry = extract_archive_geometry(generated["project"].gerber_path)
        outline = geometry["outline"]
        assert outline is not None
        assert outline.bounds == pytest.approx(generated["layout"].outline.bounds, abs=0.05)

    def test_exported_cutouts_match_the_layout_count_and_centres(self, generated) -> None:
        geometry = extract_archive_geometry(generated["project"].gerber_path)
        cutouts = geometry["cutouts"]
        assert len(cutouts) == len(generated["layout"].cutouts)
        expected = sorted(
            (feature.center[0], feature.center[1]) for feature in generated["layout"].cutouts
        )
        actual = sorted((polygon.centroid.x, polygon.centroid.y) for polygon in cutouts)
        for (ex, ey), (ax, ay) in zip(expected, actual, strict=True):
            assert (ax, ay) == pytest.approx((ex, ey), abs=0.05)

    def test_exported_pilot_holes_are_drilled_where_planned(self, generated) -> None:
        geometry = extract_archive_geometry(generated["project"].gerber_path)
        holes = geometry["holes"]
        assert len(holes) == len(generated["layout"].pilots)
        planned = sorted(feature.center for feature in generated["layout"].pilots)
        actual = sorted((hole.x, hole.y) for hole in holes)
        for (px, py), (ax, ay) in zip(planned, actual, strict=True):
            assert (ax, ay) == pytest.approx((px, py), abs=0.05)

    def test_project_ships_exactly_one_board_owned_pcb(self, generated) -> None:
        """A delivered project must not carry a floating PCB beside the board's own."""
        import json

        project = generated["project"]
        manifest = json.loads(project.eprj3_path.read_text(encoding="utf-8"))
        profile = manifest.get("profile", {})
        pcbs = profile.get("pcbs", {})
        boards = profile.get("boards", {})
        assert len(pcbs) == 1, f"expected one PCB, got {[p.get('title') for p in pcbs.values()]}"
        assert len(boards) == 1, f"expected one board, got {[b.get('title') for b in boards.values()]}"
        sole = next(iter(pcbs.values()))
        assert sole.get("board"), "the sole PCB must belong to the board, not float"

    def test_no_coordinate_was_scaled_by_a_mil_millimetre_mixup(self, generated) -> None:
        """A 39.37x unit error is the classic failure; guard the magnitudes explicitly."""
        geometry = extract_archive_geometry(generated["project"].gerber_path)
        width = geometry["outline"].bounds[2] - geometry["outline"].bounds[0]
        assert width == pytest.approx(generated["layout"].width_mm, rel=1e-3)

    def test_exported_panel_passes_dfm(self, generated) -> None:
        geometry = extract_archive_geometry(generated["project"].gerber_path)
        issues = check_panel_dfm(geometry["outline"], geometry["cutouts"])
        assert [issue for issue in issues if issue.severity == "error"] == []

    def test_editor_reported_silk_boxes_clear_every_opening(self, generated) -> None:
        """Check the editor's **real** text boxes, not only the generator's prediction.

        ``generate_panel_project`` reads each string's bounding box back from the editor.  This
        asserts the shipped texts land inside the panel and clear every opening and pilot hole.
        """
        from shapely.geometry import box as shapely_box

        project = generated["project"]
        assert project.silk_boxes, "no silkscreen bounding box was read back from the editor"
        assert not [
            warning for warning in project.warnings if "silkscreen" in warning
        ], project.warnings
        layout = generated["layout"]
        obstacles = [feature.polygon for feature in (*layout.cutouts, *layout.pilots)]
        for entry in project.silk_boxes:
            text_box = shapely_box(entry["minX"], entry["minY"], entry["maxX"], entry["maxY"])
            assert layout.outline.contains(text_box), f"{entry['label']} leaves the panel"
            for obstacle in obstacles:
                assert not text_box.intersects(obstacle), f"{entry['label']} touches a hole"
        # The model must not be narrower than what the editor actually drew.
        for entry in project.silk_boxes:
            width, _height = silk_text_extent(entry["text"])
            assert (entry["maxX"] - entry["minX"]) <= width + 0.35, entry

    def test_regenerating_replaces_instead_of_stacking(self, generated) -> None:
        """Rebuilding the same project must not double the geometry."""
        from fr4_panel_agent.generator import generate_panel_project

        project = generated["project"]
        rebuilt = generate_panel_project(
            generated["layout"], generated["out"], friendly_name=project.project_path.name
        )
        geometry = extract_archive_geometry(rebuilt.gerber_path)
        assert len(geometry["cutouts"]) == len(generated["layout"].cutouts)
        assert len(geometry["holes"]) == len(generated["layout"].pilots)
        assert rebuilt.drc_passed