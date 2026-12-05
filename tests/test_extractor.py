"""Tests for the motherboard extractor.

The pure-geometry tests pin the polygon-source decoding, which is the part of this module
that has real subtleties: the ``R`` rectangle mode's ``y`` is the *top edge* and its height
extends toward **-Y** in the Cartesian frame the components use.  A regression there would
silently mirror the panel.

The real-project tests read the two boards the MVP targets.  They are marked ``integration``
because they drive the editor, and they assert on facts that were measured from those boards
(80 x 60 mm and 100 x 64 mm outlines), not on values chosen to make the test pass.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from fr4_panel_agent.extractor import (
    MIL_TO_MM,
    BoardComponent,
    BoardHole,
    ExtractionError,
    MotherboardSpec,
    extract_motherboard,
    polygon_source_to_polygon,
)

#: The two real boards the MVP targets, in the order they were validated.
BOARD_555 = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3")
BOARD_QUICKSTART = Path(
    "C:/Users/Admin/Documents/LCEDA-Pro/example-projects/示例工程_快速入门.eprj2"
)

needs_555 = pytest.mark.skipif(not BOARD_555.exists(), reason="555 project not present")
needs_quickstart = pytest.mark.skipif(
    not BOARD_QUICKSTART.exists(), reason="quickstart project not present"
)


# ---------------------------------------------------------------------------
# Polygon source decoding
# ---------------------------------------------------------------------------


class TestPolygonSource:
    def test_mil_constant(self) -> None:
        assert MIL_TO_MM == pytest.approx(0.0254)

    def test_rectangle_grows_toward_negative_y(self) -> None:
        """``R x y w h`` names the *top* edge; the body extends toward -Y.

        This is the measurement that fixes the frame: it is what a real export produced, and
        getting it backwards would mirror every panel opening vertically.
        """
        polygon = polygon_source_to_polygon(["R", 0.0, 0.0, 60.0, 40.0, 0.0, 0.0])
        assert polygon is not None
        minx, miny, maxx, maxy = polygon.bounds
        assert (minx, miny, maxx, maxy) == pytest.approx((0.0, -40.0, 60.0, 0.0))

    def test_rectangle_rounding_shrinks_corners_not_the_body(self) -> None:
        square = polygon_source_to_polygon(["R", 0.0, 0.0, 20.0, 10.0, 0.0, 0.0])
        rounded = polygon_source_to_polygon(["R", 0.0, 0.0, 20.0, 10.0, 0.0, 1.0])
        assert square is not None and rounded is not None
        assert rounded.area < square.area
        assert rounded.bounds == pytest.approx(square.bounds, abs=1e-6)

    def test_circle_mode(self) -> None:
        polygon = polygon_source_to_polygon(["CIRCLE", 10.0, -5.0, 2.0])
        assert polygon is not None
        minx, miny, maxx, maxy = polygon.bounds
        assert (maxx - minx) == pytest.approx(4.0, abs=0.05)
        assert (maxy - miny) == pytest.approx(4.0, abs=0.05)
        assert polygon.centroid.x == pytest.approx(10.0, abs=0.05)
        assert polygon.centroid.y == pytest.approx(-5.0, abs=0.05)

    def test_line_mode_vertices(self) -> None:
        polygon = polygon_source_to_polygon(
            [0.0, 0.0, "L", 30.0, 0.0, 30.0, -20.0, 0.0, -20.0]
        )
        assert polygon is not None
        assert polygon.bounds == pytest.approx((0.0, -20.0, 30.0, 0.0))
        assert polygon.area == pytest.approx(600.0, rel=1e-6)

    def test_scale_applies_to_every_coordinate(self) -> None:
        """The extractor converts mil to mm by scaling the source, so this must hold."""
        unscaled = polygon_source_to_polygon(["R", 0.0, 0.0, 100.0, 50.0, 0.0, 0.0])
        scaled = polygon_source_to_polygon(
            ["R", 0.0, 0.0, 100.0, 50.0, 0.0, 0.0], scale=MIL_TO_MM
        )
        assert unscaled is not None and scaled is not None
        assert scaled.area == pytest.approx(unscaled.area * MIL_TO_MM**2)

    def test_degenerate_inputs_return_none(self) -> None:
        assert polygon_source_to_polygon([]) is None
        assert polygon_source_to_polygon([0.0, 0.0]) is None
        assert polygon_source_to_polygon(["L", 1.0, 2.0]) is None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class TestModels:
    def test_component_span_comes_from_its_pads(self) -> None:
        component = BoardComponent(
            designator="R1",
            x=0.0,
            y=0.0,
            pins=2,
            pads=[BoardHole(x=0.0, y=0.0, diameter_mm=0.0), BoardHole(x=10.5, y=0.0, diameter_mm=0.0)],
        )
        assert component.span_mm == pytest.approx((10.5, 0.0))
        assert component.side == "T"

    def test_component_without_pads_has_no_span(self) -> None:
        component = BoardComponent(designator="U1", x=1.0, y=2.0)
        assert component.span_mm == (0.0, 0.0)
        assert component.side == "T"

    def test_bottom_side_detection(self) -> None:
        component = BoardComponent(designator="C1", x=0.0, y=0.0, layer=2)
        assert component.is_top is False
        assert component.side == "B"

    def test_mounting_hole_requires_size_and_no_owner(self) -> None:
        assert BoardHole(x=0, y=0, diameter_mm=3.2, designator=None).is_mounting_candidate
        # A component's own pin is not a mounting hole even if it is large.
        assert not BoardHole(x=0, y=0, diameter_mm=3.2, designator="U1").is_mounting_candidate
        # A small via is not a mounting hole.
        assert not BoardHole(x=0, y=0, diameter_mm=0.4).is_mounting_candidate

    def test_spec_derived_properties(self) -> None:
        from shapely.geometry import box

        spec = MotherboardSpec(
            project="x",
            friendly_name="demo",
            outline=box(0, -60, 80, 0),
            components=[BoardComponent(designator="R1", x=1.0, y=-1.0)],
            holes=[BoardHole(x=5, y=-5, diameter_mm=3.2)],
        )
        assert spec.width_mm == pytest.approx(80.0)
        assert spec.height_mm == pytest.approx(60.0)
        assert spec.bounds == pytest.approx((0.0, -60.0, 80.0, 0.0))
        assert spec.mounting_holes()
        assert spec.top_components()
        assert "demo" in spec.summary()
        payload = spec.to_dict()
        assert payload["width_mm"] == pytest.approx(80.0)
        assert payload["metadata"] is not None

    def test_missing_project_raises(self) -> None:
        with pytest.raises(ExtractionError, match="does not exist"):
            extract_motherboard("C:/definitely/not/a/project.eprj3")


# ---------------------------------------------------------------------------
# Real boards
# ---------------------------------------------------------------------------


@needs_555
@pytest.mark.integration
class TestRealBoard555:
    @pytest.fixture(scope="class")
    @staticmethod
    def spec() -> MotherboardSpec:
        return extract_motherboard(BOARD_555)

    def test_outline_measures_100_by_64_mm(self, spec: MotherboardSpec) -> None:
        assert spec.width_mm == pytest.approx(100.0, abs=0.01)
        assert spec.height_mm == pytest.approx(64.0, abs=0.01)

    def test_component_count_and_identity(self, spec: MotherboardSpec) -> None:
        assert len(spec.components) == 26
        designators = {component.designator for component in spec.components}
        assert {"C1", "R1", "U1", "CN1", "D2"} <= designators

    def test_known_component_position(self, spec: MotherboardSpec) -> None:
        """C1 sits at (66, 50) mm: the same value CircuitREA measured from the package."""
        c1 = spec.component("C1")
        assert c1 is not None
        assert (c1.x, c1.y) == pytest.approx((66.0, 50.0), abs=0.01)

    def test_pads_are_owned_by_their_component(self, spec: MotherboardSpec) -> None:
        """Every component resolves its own pads, so the span is real and not zero."""
        c1 = spec.component("C1")
        assert c1 is not None
        assert c1.pins == 2
        assert len(c1.pads) == 2
        assert math.dist((c1.pads[0].x, c1.pads[0].y), (c1.pads[1].x, c1.pads[1].y)) > 0

    def test_no_warnings_on_a_healthy_board(self, spec: MotherboardSpec) -> None:
        assert spec.warnings == []


@needs_quickstart
@pytest.mark.integration
class TestRealBoardQuickstart:
    @pytest.fixture(scope="class")
    @staticmethod
    def spec() -> MotherboardSpec:
        return extract_motherboard(BOARD_QUICKSTART)

    def test_outline_measures_80_by_60_mm(self, spec: MotherboardSpec) -> None:
        assert spec.width_mm == pytest.approx(80.0, abs=0.01)
        assert spec.height_mm == pytest.approx(60.0, abs=0.01)

    def test_component_count(self, spec: MotherboardSpec) -> None:
        assert len(spec.components) == 33

    def test_through_hole_parts_have_their_pads(self, spec: MotherboardSpec) -> None:
        """A DIP-8 keeps all eight pads; a resistor keeps its two."""
        u4 = spec.component("U4")
        assert u4 is not None
        assert u4.pins == 8
        r1 = spec.component("R1")
        assert r1 is not None
        assert r1.pins == 2
        # A 10.5 mm lead-span resistor spans ~10.5 mm pad to pad.
        assert r1.span_mm[1] == pytest.approx(10.5, abs=0.1)