"""Tests for panel verification against the board, and for the two review renders.

The verification is the acceptance gate, so these tests check that it measures the right
thing: the **centre of an opening read back out of the exported Gerber** against the
**board component it serves**.  That is what makes a unit or frame bug fail the gate instead
of passing it.

Rendering is checked structurally (both colourways produce a real image) rather than by pixel
comparison, because the value being protected is "a readable image was produced", not one
exact raster.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shapely.geometry import box

from fr4_panel_agent.classifier import classify_interactive_parts
from fr4_panel_agent.extractor import BoardComponent, BoardHole, MotherboardSpec
from fr4_panel_agent.generator import _stable_suffix, build_panel_layout
from fr4_panel_agent.preview import (
    MAX_HOLE_CENTRE_ERROR_MM,
    PANEL_CANVASES,
    PANEL_COLOURS,
    _exported_silk_issues,
    _match_openings_to_components,
    extract_archive_geometry,
    render_panel_effect_png,
    verify_panel_against_board,
)

#: The editor's project root: integration builds land here and are cleaned up from here.
PROJECT_ROOT = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects")


def _luma(hex_colour: str) -> float:
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _hex_to_rgb(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    return (
        int(value[0:2], 16),
        int(value[2:4], 16),
        int(value[4:6], 16),
    )


def _rgb_distance(first: tuple[int, int, int], second: tuple[int, int, int]) -> float:
    return sum((a - b) ** 2 for a, b in zip(first, second, strict=True)) ** 0.5


def _effect_pixel_transform(layout, image):
    """Map board millimetres to pixels in a rendered effect image.

    The render draws the panel body in the colourway's board tone, so the bounding box of that
    exact colour recovers the panel's extent in pixels; the layout's outline bounds give the
    same extent in millimetres.  Both are axis-aligned, so the mapping is a linear fit.  A few
    pixels of rim highlight may inset the detected box slightly, which is irrelevant for the
    opening centres these tests probe (every bore is at least two millimetres across).
    """
    import numpy as np

    data = np.asarray(image)
    board_rgb = np.array(_hex_to_rgb(PANEL_COLOURS["black"][0]))
    white_rgb = np.array(_hex_to_rgb(PANEL_COLOURS["white"][0]))
    mask = (np.abs(data - board_rgb).max(axis=2) <= 2) | (
        np.abs(data - white_rgb).max(axis=2) <= 2
    )
    rows, columns = np.nonzero(mask)
    assert rows.size, "no board-coloured pixel found in the render"
    x0, x1 = int(columns.min()), int(columns.max())
    y0, y1 = int(rows.min()), int(rows.max())
    minx, miny, maxx, maxy = layout.outline.bounds

    def to_pixel(x_mm: float, y_mm: float) -> tuple[int, int]:
        px = x0 + (x_mm - minx) / (maxx - minx) * (x1 - x0)
        # Image rows grow downward; board Y grows upward.
        py = y1 - (y_mm - miny) / (maxy - miny) * (y1 - y0)
        return int(round(px)), int(round(py))

    return to_pixel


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


def _spec(*components: BoardComponent) -> MotherboardSpec:
    return MotherboardSpec(
        project="test",
        friendly_name="test-board",
        outline=box(0.0, -60.0, 80.0, 0.0),
        components=list(components),
    )


# ---------------------------------------------------------------------------
# Matching logic (pure)
# ---------------------------------------------------------------------------


class TestMatchingLogic:
    def test_pairs_each_component_with_the_opening_over_it(self) -> None:
        from shapely.geometry import Point

        first = Point(20.0, -20.0).buffer(1.0, quad_segs=8)
        second = Point(50.0, -30.0).buffer(1.0, quad_segs=8)
        components = [_led(x=20.0, y=-20.0), _connector(x=50.0, y=-30.0)]
        matches, unmatched, leftovers = _match_openings_to_components(
            components, [first, second]
        )
        assert {designator for designator, *_rest in matches} == {"D1", "CN1"}
        assert unmatched == []
        assert leftovers == []
        for _designator, _component_xy, _opening_xy, error in matches:
            assert error == pytest.approx(0.0, abs=1e-6)

    def test_reports_a_component_with_no_opening(self) -> None:
        from shapely.geometry import Point

        components = [_led(x=20.0, y=-20.0), _connector(x=50.0, y=-30.0)]
        only_one = [Point(20.0, -20.0).buffer(1.0, quad_segs=8)]
        matches, unmatched, leftovers = _match_openings_to_components(components, only_one)
        assert len(matches) == 1
        assert unmatched == ["CN1"]
        assert leftovers == []

    def test_reports_an_opening_that_serves_nothing(self) -> None:
        from shapely.geometry import Point

        components = [_led(x=20.0, y=-20.0)]
        extra = [
            Point(20.0, -20.0).buffer(1.0, quad_segs=8),
            Point(70.0, -50.0).buffer(1.0, quad_segs=8),
        ]
        _matches, _unmatched, leftovers = _match_openings_to_components(components, extra)
        assert len(leftovers) == 1
        assert leftovers[0] == pytest.approx((70.0, -50.0))

    def test_a_shifted_opening_reports_its_offset(self) -> None:
        """A 0.3 mm shift must be measured, not tolerated away."""
        from shapely.geometry import Point

        components = [_led(x=20.0, y=-20.0)]
        shifted = [Point(20.3, -20.0).buffer(1.0, quad_segs=8)]
        matches, _unmatched, _leftovers = _match_openings_to_components(components, shifted)
        assert matches[0][3] == pytest.approx(0.3, abs=1e-6)

    def test_a_far_away_opening_is_not_claimed(self) -> None:
        """Beyond the search radius a nearby part must not be paired with a distant hole."""
        from shapely.geometry import Point

        components = [_led(x=20.0, y=-20.0)]
        far = [Point(60.0, -50.0).buffer(1.0, quad_segs=8)]
        matches, unmatched, leftovers = _match_openings_to_components(components, far)
        assert matches == []
        assert unmatched == ["D1"]
        assert len(leftovers) == 1


# ---------------------------------------------------------------------------
# Verification against a real generated panel
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestVerificationOnAGeneratedPanel:
    @pytest.fixture(scope="class")
    @staticmethod
    def run(tmp_path_factory) -> dict:
        """Build one throwaway panel, then remove its editor project folder afterwards."""
        from conftest import remove_scratch_project
        from fr4_panel_agent.generator import generate_panel_project

        out = tmp_path_factory.mktemp("panel_verify")
        spec = _spec(_led(x=20.0, y=-20.0), _connector(x=50.0, y=-30.0))
        classified = classify_interactive_parts(spec)
        layout = build_panel_layout(spec, classified)
        name = f"fr4-verify-{_stable_suffix(str(out))}"
        project = generate_panel_project(layout, out, friendly_name=name)
        try:
            yield {
                "spec": spec,
                "layout": layout,
                "classification": classified,
                "project": project,
                "out": out,
            }
        finally:
            remove_scratch_project(project, project_root=PROJECT_ROOT)

    def test_all_openings_are_centred_on_their_parts(self, run) -> None:
        verification = verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        assert verification.hole_count_board == 2
        assert verification.matched_holes == 2
        assert verification.max_centre_error_mm <= MAX_HOLE_CENTRE_ERROR_MM
        assert verification.hole_ok

    def test_dfm_ok_on_the_exported_geometry(self, run) -> None:
        verification = verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        assert verification.dfm_ok
        assert verification.dfm_issues == []

    def test_overall_verification_passes(self, run) -> None:
        verification = verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        assert verification.ok
        assert "OK" in verification.summary()

    def test_overlay_title_states_the_opening_centre_error_not_a_hole_match_error(
        self, run
    ) -> None:
        """The reported defect: the title showed eda_core's drilling error (1.25 / 2.50 mm).

        The headline must state *this tool's* measured opening-centre error and the DRC/DFM
        verdict, so a reader cannot mistake an unrelated hole-matching number for a defect.
        """
        verification = verify_panel_against_board(
            run["spec"],
            run["layout"],
            run["classification"],
            run["project"].gerber_path,
            drc_passed=True,
        )
        title = verification.title_line(run["spec"].friendly_name)
        assert "主板/面板叠图核验" in title
        assert "max opening-centre error" in title
        assert f"{verification.max_centre_error_mm:.4f}" in title
        assert "drc pass" in title.lower()
        assert "dfm pass" in title.lower()
        assert "hole-centre" not in title.lower().replace("opening-centre", "")
        # No drilling-error figure from the shared geometry library may leak into the headline.
        assert "1.2507" not in title and "2.4996" not in title

    def test_exported_silkscreen_is_checked_against_the_archive(self, run) -> None:
        """Silkscreen clearance is proven from the exported Gerber, not from the layout."""
        verification = verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        assert verification.silk_issues == []
        assert verification.silk_ok
        assert "Silk PASS" in verification.quality_line()

    def test_overlay_png_written(self, run) -> None:
        verification = verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        png = Path(verification.metadata["overlay_png"])
        assert png.exists()
        assert png.stat().st_size > 5_000

    def test_verification_serialises(self, run) -> None:
        import json

        verification = verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        payload = json.loads(json.dumps(verification.to_dict(), ensure_ascii=False))
        assert payload["ok"] is True
        assert "per_part_error_mm" in payload["metadata"]
        assert payload["max_centre_error_allowed_mm"] == MAX_HOLE_CENTRE_ERROR_MM

    def test_verification_does_not_leave_the_extracted_archive_behind(self, run) -> None:
        """The output directory is a deliverable: unpacking beside it would leave clutter."""
        out = Path(run["out"])
        before = {path.name for path in out.iterdir()}
        verify_panel_against_board(
            run["spec"], run["layout"], run["classification"], run["project"].gerber_path
        )
        after = {path.name for path in out.iterdir()}
        assert after == before | {"overlay_check.png"}


# ---------------------------------------------------------------------------
# Silkscreen clearance read back out of the export
# ---------------------------------------------------------------------------


class TestExportedSilkClearance:
    """The artifact-level silk check, tested straight against synthetic geometry."""

    def test_a_stroke_over_an_opening_is_reported(self) -> None:
        from shapely.geometry import LineString, Point

        from eda_core.geometry import HoleFeature


        panel = box(0.0, 0.0, 40.0, 30.0)
        opening = Point(20.0, 15.0).buffer(2.0, quad_segs=16)
        pilot = HoleFeature(x=5.0, y=5.0, diameter_mm=3.2)
        crossing = [
            LineString([(10.0, 15.0), (30.0, 15.0)]),
            LineString([(5.0, 2.0), (5.0, 8.0)]),
        ]
        issues = _exported_silk_issues(panel, [opening], [pilot], crossing)
        assert [issue["code"] for issue in issues] == ["hits_opening", "hits_opening"]

    def test_silk_that_stays_in_the_gaps_is_clean(self) -> None:
        from shapely.geometry import LineString, Point

        from eda_core.geometry import HoleFeature


        panel = box(0.0, 0.0, 40.0, 30.0)
        opening = Point(20.0, 15.0).buffer(2.0, quad_segs=16)
        pilot = HoleFeature(x=5.0, y=5.0, diameter_mm=3.2)
        clear = [LineString([(10.0, 26.0), (30.0, 26.0)])]
        assert _exported_silk_issues(panel, [opening], [pilot], clear) == []

    def test_silk_leaving_the_panel_is_reported(self) -> None:
        from shapely.geometry import LineString


        panel = box(0.0, 0.0, 40.0, 30.0)
        outside = [LineString([(30.0, 28.0), (45.0, 28.0)])]
        issues = _exported_silk_issues(panel, [], [], outside)
        assert [issue["code"] for issue in issues] == ["leaves_panel"]


# ---------------------------------------------------------------------------
# Overlay headline layout
# ---------------------------------------------------------------------------


class TestOverlayTitleFits:
    """The headline must be measurably inside the figure, not merely intended to be.

    The original single 10 pt line ran off the right edge of the 9-inch overlay on a narrow panel
    and clipped the closing ``)`` of ``Silk PASS)``.  These tests ask matplotlib's own renderer
    where the drawn text actually is, so a wider board or a longer verdict cannot silently
    reintroduce the clipping.
    """

    @staticmethod
    def _drawn_title_boxes(outline, headline: str, metrics: str):
        import matplotlib

        from eda_core.geometry import configure_cjk_fonts

        from fr4_panel_agent.preview import _draw_overlay_title, _overlay_figure_size

        # Measure with the same CJK fallback chain the real render uses: a DejaVu-only
        # measurement would report tofu boxes and a width that does not match the shipped PNG.
        configure_cjk_fonts(force=True)
        fig_width, fig_height = _overlay_figure_size(outline)
        figure, axes = matplotlib.pyplot.subplots(figsize=(fig_width, fig_height), dpi=120)
        try:
            axes.set_xlim(*outline.bounds[0::2])
            axes.set_ylim(*outline.bounds[1::2])
            sizes = _draw_overlay_title(axes, headline, metrics)
            figure.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            title_box = axes.title.get_window_extent(renderer=renderer)
            metrics_box = axes.texts[-1].get_window_extent(renderer=renderer)
            boxes = [
                (title_box.x0, title_box.y0, title_box.x1, title_box.y1),
                (metrics_box.x0, metrics_box.y0, metrics_box.x1, metrics_box.y1),
            ]
            return figure.bbox.x1, sizes, boxes
        finally:
            import matplotlib.pyplot as plt

            plt.close(figure)

    def test_each_line_stays_inside_the_figure_for_a_narrow_panel(self) -> None:
        """The quickstart panel is the narrow case that clipped the original title."""
        outline = box(-3.0, -63.0, 83.0, 3.0)  # 86 x 66 mm panel
        headline = "示例工程_快速入门 主板/面板叠图核验"
        metrics = (
            "max opening-centre error = 0.0006 mm  "
            "(12/12 matched, DRC PASS / DFM PASS / Silk PASS)"
        )
        width_px, sizes, boxes = self._drawn_title_boxes(outline, headline, metrics)
        _headline_pt, metrics_pt = sizes
        assert metrics_pt <= 8.5
        for x0, _y0, x1, _y1 in boxes:
            assert x0 >= -0.5, f"title line starts off-canvas at {x0:.1f} px"
            assert x1 <= width_px + 0.5, f"title line clipped at {x1:.1f} of {width_px:.1f} px"
        # The parenthesis that used to be cut off must be part of the metrics line.
        assert metrics.rstrip().endswith(")")

    def test_each_line_stays_inside_the_figure_for_the_widest_board_name(self) -> None:
        """A long board name plus a failing verdict is the worst case for width."""
        outline = box(-3.0, -32.0, 103.0, 32.0)  # 106 x 64 mm panel, the 555 footprint
        headline = "呼吸灯板-555-REV-A-超长板名 主板/面板叠图核验"
        metrics = (
            "max opening-centre error = 0.0500 mm  "
            "(12/12 matched, DRC FAIL / DFM FAIL / Silk FAIL)"
        )
        width_px, _sizes, boxes = self._drawn_title_boxes(outline, headline, metrics)
        for x0, _y0, x1, _y1 in boxes:
            assert x0 >= -0.5
            assert x1 <= width_px + 0.5, f"title line clipped at {x1:.1f} of {width_px:.1f} px"

    def test_the_two_lines_do_not_overlap_each_other(self) -> None:
        outline = box(-3.0, -63.0, 83.0, 3.0)
        headline = "示例工程_快速入门 主板/面板叠图核验"
        metrics = (
            "max opening-centre error = 0.0006 mm  "
            "(12/12 matched, DRC PASS / DFM PASS / Silk PASS)"
        )
        _width, _sizes, boxes = self._drawn_title_boxes(outline, headline, metrics)
        headline_box, metrics_box = boxes
        # y grows upward from the bottom of the image in display coordinates.
        assert headline_box[1] >= metrics_box[3] - 0.5, (headline_box, metrics_box)

    def test_title_line_joins_both_lines_for_reports(self) -> None:
        from fr4_panel_agent.preview import PanelVerification

        verification = PanelVerification(
            hole_count_board=2,
            matched_holes=2,
            max_centre_error_mm=0.0006,
            drc_passed=True,
        )
        headline, metrics = verification.title_lines("示例工程_快速入门")
        assert headline == "示例工程_快速入门 主板/面板叠图核验"
        assert "max opening-centre error = 0.0006 mm" in metrics
        assert metrics.endswith(")")
        joined = verification.title_line("示例工程_快速入门")
        assert headline in joined and metrics in joined


# ---------------------------------------------------------------------------
# Effect render
# ---------------------------------------------------------------------------


class TestEffectColours:
    def test_both_colourways_are_defined(self) -> None:
        assert set(PANEL_COLOURS) == {"black", "white"}
        assert set(PANEL_CANVASES) == {"black", "white"}

    def test_canvas_contrasts_with_the_board_in_both_colourways(self) -> None:
        """The reported defect: a near-black canvas made the black panel's edge invisible.

        Each canvas must sit on the other side of mid-grey from the board body, so the panel
        edge reads without relying on the rim highlight.
        """
        for colour, (board_hex, _silk, _opening) in PANEL_COLOURS.items():
            board_luma = _luma(board_hex)
            canvas_luma = _luma(PANEL_CANVASES[colour])
            assert abs(board_luma - canvas_luma) >= 60, f"{colour}: {board_luma} vs {canvas_luma}"

    def test_black_is_dark_with_light_silk_and_white_is_the_inverse(self) -> None:
        black_board, black_silk, _ = PANEL_COLOURS["black"]
        white_board, white_silk, _ = PANEL_COLOURS["white"]
        assert black_board != white_board
        assert black_silk != white_silk
        # A dark board needs light text, a light board needs dark text.
        assert int(black_board[1:3], 16) < int(black_silk[1:3], 16)
        assert int(white_board[1:3], 16) > int(white_silk[1:3], 16)

    def test_render_both_colourways(self, tmp_path: Path) -> None:
        spec = _spec(_led(), _connector())
        classified = classify_interactive_parts(spec)
        layout = build_panel_layout(spec, classified)
        for colour in PANEL_COLOURS:
            path = render_panel_effect_png(
                layout, classified, tmp_path / f"effect_{colour}.png", colour=colour
            )
            assert Path(path).exists()
            assert Path(path).stat().st_size > 5_000

    def test_panel_body_colour_reaches_the_image(self, tmp_path: Path) -> None:
        """The board colour in the drawing must actually appear in the pixels."""
        from PIL import Image

        spec = _spec(_led(), _connector())
        classified = classify_interactive_parts(spec)
        layout = build_panel_layout(spec, classified)
        for colour in PANEL_COLOURS:
            path = render_panel_effect_png(
                layout, classified, tmp_path / f"px_{colour}.png", colour=colour, dpi=80
            )
            image = Image.open(path).convert("RGB")
            colours = {pixel for _count, pixel in image.getcolors(maxcolors=200000)}
            expected = tuple(int(PANEL_COLOURS[colour][0][i : i + 2], 16) for i in (1, 3, 5))
            assert expected in colours, f"{colour}: body colour {expected} not found in the render"

    def test_openings_show_the_canvas_as_a_through_hole(self, tmp_path: Path) -> None:
        """The reported defect: openings were filled with a dark board tone, reading as stickers.

        A routed opening goes clean through the panel, so the pixel at its centre must be the
        canvas colour behind the board — not the board colour, and not the old opening tint.
        """
        from PIL import Image

        from fr4_panel_agent.preview import PANEL_RIM_DARK, PANEL_RIM_LIGHT

        spec = _spec(_led(x=20.0, y=-20.0), _connector(x=50.0, y=-30.0))
        classified = classify_interactive_parts(spec)
        layout = build_panel_layout(spec, classified)
        for colour in PANEL_COLOURS:
            path = render_panel_effect_png(
                layout, classified, tmp_path / f"hole_{colour}.png", colour=colour, dpi=200
            )
            image = Image.open(path).convert("RGB")
            width, height = image.size
            canvas = _hex_to_rgb(PANEL_CANVASES[colour])
            board = _hex_to_rgb(PANEL_COLOURS[colour][0])
            rim_light = _hex_to_rgb(PANEL_RIM_LIGHT[colour])
            rim_dark = _hex_to_rgb(PANEL_RIM_DARK[colour])
            fitted = _effect_pixel_transform(layout, image)

            for feature in layout.cutouts:
                centre = feature.center
                assert centre is not None
                px, py = fitted(centre[0], centre[1])
                pixel = image.getpixel((px, py))
                distance_to_canvas = _rgb_distance(pixel, canvas)
                distance_to_board = _rgb_distance(pixel, board)
                assert distance_to_canvas < 45, (
                    f"{colour} {feature.label}: centre pixel {pixel} is not the canvas "
                    f"{canvas} (distance {distance_to_canvas:.1f})"
                )
                assert distance_to_board > distance_to_canvas, (
                    f"{colour} {feature.label}: opening still looks like the board colour"
                )

                # The bore must not be a flat fill: the chamfer and inner-wall shadow have to be
                # present *somewhere* inside the opening's own footprint.  Sample the whole
                # footprint rather than a fixed-radius ring, because the band scales with the
                # opening and a light-pipe bore is only a few pixels across.
                bx0, by0, bx1, by1 = feature.polygon.bounds
                corner_a = fitted(bx0, by1)
                corner_b = fitted(bx1, by0)
                left, right = sorted((corner_a[0], corner_b[0]))
                top, bottom = sorted((corner_a[1], corner_b[1]))
                step_x = max(1, (right - left) // 9)
                step_y = max(1, (bottom - top) // 9)
                samples = [
                    image.getpixel((x, y))
                    for x in range(max(0, left + 1), min(width, right), step_x)
                    for y in range(max(0, top + 1), min(height, bottom), step_y)
                ]
                assert samples, f"{colour} {feature.label}: opening footprint is off-canvas"
                assert len(set(samples)) > 1, (
                    f"{colour} {feature.label}: bore is a flat fill with no bevel or shadow"
                )
                assert any(
                    _rgb_distance(sample, rim_light) < 95 or _rgb_distance(sample, rim_dark) < 95
                    for sample in samples
                ), f"{colour} {feature.label}: no chamfer/shadow tone inside the bore"

    def test_opening_interior_is_not_the_old_solid_insert_tint(self) -> None:
        """The legacy opening tone is still exported for API compatibility, but must not be painted.

        ``PANEL_COLOURS[...][2]`` used to fill the openings.  The render now shows the canvas, so
        the interior can never match that tint at the centre of a bore.
        """
        for colour, (_board, _silk, opening) in PANEL_COLOURS.items():
            assert _rgb_distance(
                _hex_to_rgb(opening), _hex_to_rgb(PANEL_CANVASES[colour])
            ) > 40, colour


class TestArchiveReading:
    def test_missing_archive_raises(self, tmp_path: Path) -> None:
        from fr4_panel_agent.generator import GeneratorError

        with pytest.raises(GeneratorError, match="does not exist"):
            extract_archive_geometry(tmp_path / "nope.zip")

    def test_reader_returns_traced_rings_and_holes(self) -> None:
        """The reader must expose the three things verification compares."""
        archive = next(
            (
                path
                for path in Path("output").glob("*/Panel_Gerber.zip")
            ),
            None,
        )
        if archive is None:
            pytest.skip("no generated panel archive available")
        geometry = extract_archive_geometry(archive)
        assert geometry["outline"] is not None
        assert geometry["cutouts"]
        assert geometry["holes"]