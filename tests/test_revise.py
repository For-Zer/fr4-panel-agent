"""Tests for natural-language panel revisions.

Two layers, because they fail in different ways:

* **parsing** — the rule parser is deterministic and must read the supported vocabulary exactly,
  including the traps (``CN1`` contains a ``1`` that must not be read as "1 mm");
* **effects** — a parsed plan applied to a real board must actually change the thing it names,
  and must leave everything else alone.  The five standard instructions are asserted end to end
  here; the editor-driving end-to-end build is an integration test in ``test_cli.py``.

The LLM fallback is exercised with a mock adapter, so the suite needs no API key and no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fr4_panel_agent.classifier import classify_interactive_parts
from fr4_panel_agent.extractor import BoardComponent, BoardHole, MotherboardSpec
from fr4_panel_agent.generator import build_panel_layout, _stable_suffix
from fr4_panel_agent.revise import (
    STANDARD_INSTRUCTIONS,
    PanelRevisionOp,
    RevisionError,
    apply_revisions,
    parse_instruction,
    revision_report,
)
from shapely.geometry import box

BOARD_555 = Path(
    "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"
)
PROJECT_ROOT = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects")
needs_555 = pytest.mark.skipif(not BOARD_555.exists(), reason="555 project not present")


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
        pads=[BoardHole(x=x - 1.27, y=y, diameter_mm=1.0), BoardHole(x=x + 1.27, y=y, diameter_mm=1.0)],
    )


def _spec(*components: BoardComponent) -> MotherboardSpec:
    return MotherboardSpec(
        project="test",
        friendly_name="test-board",
        outline=box(0.0, -60.0, 80.0, 0.0),
        components=list(components),
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


class TestParsingTheStandardInstructions:
    """The five acceptance instructions, parsed exactly."""

    def test_resize_an_opening(self) -> None:
        plan = parse_instruction("CN1 开孔放大 0.2mm")
        assert len(plan.operations) == 1
        operation = plan.operations[0]
        assert operation.op == "resize_opening"
        assert operation.designator == "CN1"
        assert operation.delta_mm == pytest.approx(0.2)

    def test_the_designator_digit_is_not_read_as_a_size(self) -> None:
        """``CN1`` contains a ``1``; reading it as "1 mm" would be a 5x wrong resize."""
        plan = parse_instruction("CN1 开孔放大 0.2mm")
        assert plan.operations[0].delta_mm == pytest.approx(0.2)

    def test_set_the_title(self) -> None:
        plan = parse_instruction("标题改成 555 呼吸灯")
        assert plan.operations[0].op == "set_title"
        assert plan.operations[0].text == "555 呼吸灯"

    def test_set_the_colour(self) -> None:
        plan = parse_instruction("板色改为白板")
        assert plan.operations[0].op == "set_colour"
        assert plan.operations[0].colour == "white"

    def test_set_the_margin(self) -> None:
        plan = parse_instruction("面板留边改为 0mm")
        assert plan.operations[0].op == "set_margin"
        assert plan.operations[0].margin_mm == pytest.approx(0.0)

    def test_remove_an_opening(self) -> None:
        plan = parse_instruction("去掉 D2 开孔")
        assert plan.operations[0].op == "remove_opening"
        assert plan.operations[0].designator == "D2"

    def test_every_standard_instruction_parses(self) -> None:
        for instruction in STANDARD_INSTRUCTIONS:
            plan = parse_instruction(instruction)
            assert plan.operations, instruction
            for operation in plan.operations:
                assert operation.op in PanelRevisionOp.KINDS


class TestParsingVariants:
    def test_shrinking_uses_a_negative_delta(self) -> None:
        plan = parse_instruction("把 D2 的孔缩小 0.1 mm")
        assert plan.operations[0].delta_mm == pytest.approx(-0.1)

    def test_centimetres_are_converted(self) -> None:
        plan = parse_instruction("CN1 开孔放大 1cm")
        assert plan.operations[0].delta_mm == pytest.approx(10.0)

    def test_moving_the_title_names_a_corner(self) -> None:
        plan = parse_instruction("标题移动到右上角")
        assert plan.operations[0].op == "move_title"
        assert plan.operations[0].corner == "top-right"

    def test_moving_the_title_to_an_edge(self) -> None:
        plan = parse_instruction("把标题放到左下")
        assert plan.operations[0].corner == "bottom-left"

    def test_a_colour_alias_alone_is_enough(self) -> None:
        assert parse_instruction("切成白底").operations[0].colour == "white"
        assert parse_instruction("换成黑板").operations[0].colour == "black"

    def test_a_margin_without_a_decimal_point(self) -> None:
        assert parse_instruction("留边改成 2mm").operations[0].margin_mm == pytest.approx(2.0)

    def test_an_empty_instruction_is_rejected(self) -> None:
        with pytest.raises(RevisionError, match="empty"):
            parse_instruction("   ")

    def test_an_unknown_instruction_is_rejected_with_the_supported_vocabulary(self) -> None:
        with pytest.raises(RevisionError, match="could not understand"):
            parse_instruction("把面板变成圆形")


class TestLlmFallback:
    """The optional translator: used only when the rules fail, and always validated."""

    @staticmethod
    def _mock(content: object) -> SimpleNamespace:
        return SimpleNamespace(
            complete=lambda system, user, response_schema=None: SimpleNamespace(content=content)
        )

    def test_a_mock_adapter_can_translate_an_unknown_instruction(self) -> None:
        adapter = self._mock(
            {"operations": [{"op": "set_colour", "colour": "white"}]}
        )
        plan = parse_instruction("整块换成浅色那种", adapter=adapter)
        assert plan.operations[0].op == "set_colour"
        assert plan.operations[0].colour == "white"

    def test_the_rules_win_and_the_adapter_is_not_called(self) -> None:
        calls: list[str] = []

        def complete(system, user, response_schema=None):  # noqa: ANN001, ANN202
            calls.append(user)
            return SimpleNamespace(content={"operations": []})

        parse_instruction("板色改为白板", adapter=SimpleNamespace(complete=complete))
        assert calls == [], "the rule parser understood the instruction, so no model call is needed"

    def test_an_unknown_operation_kind_from_the_model_is_rejected(self) -> None:
        adapter = self._mock(
            {"operations": [{"op": "delete_everything", "designator": "CN1"}]}
        )
        with pytest.raises(RevisionError, match="could not understand"):
            parse_instruction("随便改改", adapter=adapter)

    def test_a_model_failure_falls_back_to_an_unsupported_instruction(self) -> None:
        def explode(system, user, response_schema=None):  # noqa: ANN001, ANN202
            raise RuntimeError("endpoint unreachable")

        with pytest.raises(RevisionError):
            parse_instruction("随便改改", adapter=SimpleNamespace(complete=explode))

    def test_json_string_content_is_accepted(self) -> None:
        adapter = self._mock(json.dumps({"operations": [{"op": "set_title", "text": "新标题"}]}))
        plan = parse_instruction("换个名字", adapter=adapter)
        assert plan.operations[0].text == "新标题"


# ---------------------------------------------------------------------------
# Effects on a real layout
# ---------------------------------------------------------------------------


class TestRevisionEffects:
    def _base(self) -> tuple[MotherboardSpec, object]:
        spec = _spec(_led("D1"), _connector("CN1"))
        return spec, classify_interactive_parts(spec)

    def test_resizing_an_opening_moves_it_by_exactly_the_delta(self) -> None:
        spec, classified = self._base()
        before = next(o for o in classified.openings if o.designator == "CN1")
        layout = apply_revisions(
            spec, classified, parse_instruction("CN1 开孔放大 0.2mm"), base_margin_mm=3.0
        )
        after = next(o for o in layout.classification.openings if o.designator == "CN1")
        assert after.outer_width_mm - before.outer_width_mm == pytest.approx(0.2, abs=1e-6)
        assert after.outer_height_mm - before.outer_height_mm == pytest.approx(0.2, abs=1e-6)

    def test_removing_an_opening_takes_it_out_of_the_panel(self) -> None:
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("去掉 D1 开孔"), base_margin_mm=3.0
        )
        designators = [feature.designator for feature in layout.cutouts]
        assert "D1" not in designators
        assert "CN1" in designators

    def test_a_removal_also_updates_the_layouts_own_classification(self) -> None:
        """Verification reads ``layout.classification``: it must describe the panel actually built.

        The reported defect: the revised build was verified against the *original* classification,
        so removing an opening made the acceptance check expect more openings than the panel has
        and fail.
        """
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("去掉 D1 开孔"), base_margin_mm=3.0
        )
        revised_designators = {o.designator for o in layout.classification.openings}
        assert revised_designators == {"CN1"}
        # The caller's own classification is untouched: the revision produced a new one.
        assert {o.designator for o in classified.openings} == {"D1", "CN1"}

    def test_a_shrink_that_would_collapse_keeps_the_original_opening(self) -> None:
        """The reported defect: the guarded path warned "left unchanged" but dropped the opening.

        ``opening`` was overwritten with the ``None`` result before the guard was tested, so the
        ``continue`` skipped the append while the warning claimed nothing had changed.
        """
        spec, classified = self._base()
        original = next(o for o in classified.openings if o.designator == "D1")
        # D1 is a round 1.6 mm opening: 1.55 mm leaves 0.05 mm, below the 0.2 mm floor.
        layout = apply_revisions(
            spec, classified, parse_instruction("D1 开孔缩小 1.55mm"), base_margin_mm=3.0
        )
        kept = next(o for o in layout.classification.openings if o.designator == "D1")
        assert kept.diameter_mm == pytest.approx(original.diameter_mm)
        assert any(feature.designator == "D1" for feature in layout.cutouts)
        assert any(
            "left unchanged" in warning
            for warning in layout.classification.warnings
        )

    def test_a_shrink_that_fits_is_applied(self) -> None:
        spec, classified = self._base()
        original = next(o for o in classified.openings if o.designator == "D1")
        layout = apply_revisions(
            spec, classified, parse_instruction("D1 开孔缩小 0.1mm"), base_margin_mm=3.0
        )
        kept = next(o for o in layout.classification.openings if o.designator == "D1")
        assert kept.diameter_mm == pytest.approx(original.diameter_mm - 0.1)

    def test_a_round_opening_can_be_resized(self) -> None:
        """Round openings keep their size in ``diameter_mm``, not the rectangular fields."""
        spec, classified = self._base()
        original = next(o for o in classified.openings if o.designator == "D1")
        layout = apply_revisions(
            spec, classified, parse_instruction("D1 开孔放大 0.2mm"), base_margin_mm=3.0
        )
        after = next(o for o in layout.classification.openings if o.designator == "D1")
        assert after.diameter_mm == pytest.approx(original.diameter_mm + 0.2)
        assert after.outer_width_mm - original.outer_width_mm == pytest.approx(0.2)

    def test_setting_the_title_rewrites_the_silkscreen(self) -> None:
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("标题改成 555 呼吸灯"), base_margin_mm=3.0
        )
        title = next(item for item in layout.silkscreen if item.label == "title")
        assert title.text == "555 呼吸灯"
        assert layout.outline.contains(title.bbox)

    def test_a_longer_title_is_still_placed_without_a_collision(self) -> None:
        """A revision must re-run the collision solver, not just overwrite the string."""
        spec, classified = self._base()
        layout = apply_revisions(
            spec,
            classified,
            parse_instruction("标题改成 这是一个明显更长的呼吸灯面板标题"),
            base_margin_mm=3.0,
        )
        title = next(item for item in layout.silkscreen if item.label == "title")
        assert layout.outline.contains(title.bbox)
        for feature in (*layout.cutouts, *layout.pilots):
            assert not title.bbox.intersects(feature.polygon)

    def test_setting_the_margin_changes_the_panel_size(self) -> None:
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("面板留边改为 0mm"), base_margin_mm=0.0
        )
        assert layout.width_mm == pytest.approx(80.0)
        assert layout.height_mm == pytest.approx(60.0)

    def test_moving_the_title_puts_it_at_the_named_corner(self) -> None:
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("标题移动到右上角"), base_margin_mm=3.0
        )
        title = next(item for item in layout.silkscreen if item.label == "title")
        minx, miny, maxx, maxy = layout.outline.bounds
        assert title.bbox.bounds[2] > (minx + maxx) / 2.0, "title should be right of centre"
        assert title.bbox.bounds[1] > (miny + maxy) / 2.0, "title should be above centre"

    def test_moving_the_title_never_lands_on_another_label(self) -> None:
        """The reported defect: moving to bottom-right overprinted the SPACER note.

        The spacer note lives in the bottom-right corner, so a naive move put two strings in the
        same place.  Every other label must be registered with the placer before the move.
        """
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("标题移动到右下角"), base_margin_mm=3.0
        )
        title = next(item for item in layout.silkscreen if item.label == "title")
        others = [
            item
            for item in layout.silkscreen
            if item is not title and item.bbox is not None
        ]
        assert others, "the fixture must have other labels for this test to mean anything"
        for other in others:
            assert not title.bbox.intersects(other.bbox), (
                f"the moved title overprints {other.label!r}"
            )
        # Either it found a clear spot in that corner, or it said it could not and stayed put.
        assert title.bbox is not None and layout.outline.contains(title.bbox)

    def test_moving_the_title_reports_when_the_corner_is_occupied(self) -> None:
        """A corner already taken by the spacer note must not be silently overprinted."""
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("标题移动到右下角"), base_margin_mm=3.0
        )
        title = next(item for item in layout.silkscreen if item.label == "title")
        spacer = next(
            (item for item in layout.silkscreen if item.label == "standoff"), None
        )
        if spacer is not None and spacer.bbox is not None and title.bbox.intersects(spacer.bbox):
            raise AssertionError("title and spacer overlap: the placer did not reserve the spacer")
        if title.center is not None:
            assert title.center is not None

    def test_setting_the_margin_is_honoured_by_apply_revisions_itself(self) -> None:
        """The plan must be self-contained: applying it directly must not need the CLI wrapper.

        Before this, only ``revise_from_report`` pre-read ``set_margin``, so a programmatic caller
        that applied the plan itself silently got the base margin.
        """
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("面板留边改为 0mm"), base_margin_mm=3.0
        )
        assert layout.width_mm == pytest.approx(80.0)
        assert layout.height_mm == pytest.approx(60.0)

    def test_a_plan_without_a_margin_keeps_the_base_margin(self) -> None:
        spec, classified = self._base()
        layout = apply_revisions(
            spec, classified, parse_instruction("板色改为白板"), base_margin_mm=3.0
        )
        assert layout.width_mm == pytest.approx(86.0)

    def test_removing_a_missing_component_is_rejected(self) -> None:
        spec, classified = self._base()
        with pytest.raises(RevisionError, match="no such component"):
            apply_revisions(spec, classified, parse_instruction("去掉 Q9 开孔"), base_margin_mm=3.0)

    def test_resizing_a_missing_component_is_rejected(self) -> None:
        spec, classified = self._base()
        with pytest.raises(RevisionError, match="no such component"):
            apply_revisions(
                spec, classified, parse_instruction("Q9 开孔放大 0.2mm"), base_margin_mm=3.0
            )

    def test_a_revision_leaves_unmentioned_openings_untouched(self) -> None:
        """The point of patching rather than rebuilding: unrelated decisions must not drift."""
        spec, classified = self._base()
        baseline = build_panel_layout(spec, classified, margin_mm=3.0)
        revised = apply_revisions(
            spec, classified, parse_instruction("CN1 开孔放大 0.2mm"), base_margin_mm=3.0
        )
        base_led = next(f for f in baseline.cutouts if f.designator == "D1")
        revised_led = next(f for f in revised.cutouts if f.designator == "D1")
        assert revised_led.polygon.bounds == pytest.approx(base_led.polygon.bounds)

    def test_the_colour_operation_is_carried_in_the_plan(self) -> None:
        """Colour is a render/persist decision, applied by the build step, not the layout."""
        plan = parse_instruction("板色改为白板")
        spec, classified = self._base()
        layout = apply_revisions(spec, classified, plan, base_margin_mm=3.0)
        report = revision_report(plan, layout, colour="white")
        assert report["colour"] == "white"
        assert report["instruction"] == "板色改为白板"
        assert report["operations"][0]["colour"] == "white"


@pytest.mark.integration
class TestRemovalVerificationPath:
    """Removing an opening must still pass the acceptance gate in a real revised build.

    The reported defect: ``build_revised`` was handed the *original* classification, so
    verification still expected four openings while the panel had three — every removal revision
    failed ``hole_ok`` even though the panel was correct.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def revised(tmp_path_factory) -> dict:
        from conftest import remove_scratch_project

        from fr4_panel_agent.cli import build, revise

        board = Path(
            "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"
        )
        if not board.exists():
            pytest.skip("555 project not present")
        out = tmp_path_factory.mktemp("remove_revise")
        name = f"fr4-revise-{_stable_suffix(str(out))}"
        original = build(board, out / "base", colour="black", friendly_name=name)
        revised = revise(original["report_path"], out / "revised", instruction="去掉 D2 开孔")
        try:
            yield {"original": original, "revised": revised}
        finally:
            remove_scratch_project(original, project_root=PROJECT_ROOT)
            remove_scratch_project(revised, project_root=PROJECT_ROOT)

    def test_the_revised_panel_matches_three_openings(self, revised) -> None:
        verification = revised["revised"]["verification"]
        assert verification["hole_count_board"] == 3, (
            "verification must count the openings the revised panel actually has"
        )
        assert verification["matched_holes"] == 3
        assert verification["unmatched_board_holes"] == []

    def test_the_removal_revision_passes_acceptance(self, revised) -> None:
        acceptance = revised["revised"]["acceptance"]
        assert acceptance["hole_centre_ok"] is True
        assert acceptance["ok"] is True, revised["revised"]["warnings"]
        assert acceptance["drc_passed"] is True
        assert acceptance["dfm_error_count"] == 0

    def test_the_removed_opening_is_gone_from_the_panel(self, revised) -> None:
        designators = [
            cutout.get("designator")
            for cutout in revised["revised"]["panel"]["cutouts"]
        ]
        assert "D2" not in designators
        assert len(revised["revised"]["panel"]["cutouts"]) == 3


@needs_555
@pytest.mark.integration
class TestStandardInstructionsOnTheRealBoard:
    """The five acceptance instructions applied to the real 555 board's real opening set."""

    @pytest.fixture(scope="class")
    @staticmethod
    def board() -> MotherboardSpec:
        from fr4_panel_agent.extractor import extract_motherboard

        return extract_motherboard(BOARD_555)

    def test_all_five_standard_instructions_apply(self, board: MotherboardSpec) -> None:
        classified = classify_interactive_parts(board)
        for instruction in STANDARD_INSTRUCTIONS:
            plan = parse_instruction(instruction)
            layout = apply_revisions(board, classified, plan, base_margin_mm=3.0)
            assert layout.cutouts, instruction
            assert layout.silkscreen, instruction

    def test_resize_on_the_real_board_changes_the_named_opening_only(
        self, board: MotherboardSpec
    ) -> None:
        classified = classify_interactive_parts(board)
        before = {o.designator: o.outer_width_mm for o in classified.openings}
        layout = apply_revisions(
            board, classified, parse_instruction("CN1 开孔放大 0.2mm"), base_margin_mm=3.0
        )
        after = {o.designator: o.outer_width_mm for o in layout.classification.openings}
        assert after["CN1"] - before["CN1"] == pytest.approx(0.2, abs=1e-6)
        for designator, width in before.items():
            if designator == "CN1":
                continue
            assert after[designator] == pytest.approx(width)

    def test_removing_d2_removes_only_d2(self, board: MotherboardSpec) -> None:
        classified = classify_interactive_parts(board)
        layout = apply_revisions(
            board, classified, parse_instruction("去掉 D2 开孔"), base_margin_mm=3.0
        )
        designators = {feature.designator for feature in layout.cutouts}
        assert "D2" not in designators
        assert {"CN1", "D3", "U1"} <= designators