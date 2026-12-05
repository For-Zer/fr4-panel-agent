"""Tests for the interactive-part classifier and its opening rules.

The classifier is deterministic by design, so these tests assert exact decisions rather than
ranges.  The real-board cases encode the two classification traps found on the actual boards:

* the 555 board names its indicator LEDs ``D2``/``D3`` but their footprint is ``LED0805``, so
  an authoritative LED footprint has to beat the diode designator prefix;
* the same board has a 1N4148 in an ``SMA`` package (``D1``), and ``SMA`` alone must *not*
  produce a connector opening;
* the quickstart board's DC barrel jack is referenced ``U1``, so a ``CONN-TH_*`` footprint
  has to beat the IC designator prefix.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shapely.geometry import box

from fr4_panel_agent.classifier import (
    DEFAULT_TOLERANCES,
    OpeningKind,
    PanelOpening,
    _component_role,
    _standoff_length,
    classify_interactive_parts,
)
from fr4_panel_agent.extractor import BoardComponent, BoardHole, MotherboardSpec

BOARD_555 = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3")
BOARD_QUICKSTART = Path(
    "C:/Users/Admin/Documents/LCEDA-Pro/example-projects/示例工程_快速入门.eprj2"
)
needs_555 = pytest.mark.skipif(not BOARD_555.exists(), reason="555 project not present")
needs_quickstart = pytest.mark.skipif(
    not BOARD_QUICKSTART.exists(), reason="quickstart project not present"
)


def _component(
    designator: str,
    footprint: str = "",
    *,
    x: float = 0.0,
    y: float = 0.0,
    pads: tuple[float, float] = (0.0, 0.0),
    layer: int = 1,
) -> BoardComponent:
    """A component whose pad span is ``pads`` = ``(dx, dy)``."""
    return BoardComponent(
        designator=designator,
        x=x,
        y=y,
        footprint=footprint,
        layer=layer,
        pins=2,
        pads=[
            BoardHole(x=x - pads[0] / 2, y=y, diameter_mm=0.8),
            BoardHole(x=x + pads[0] / 2, y=y + pads[1], diameter_mm=0.8),
        ],
    )


def _spec(*components: BoardComponent) -> MotherboardSpec:
    return MotherboardSpec(
        project="test", friendly_name="test board", outline=box(0, -60, 80, 0), components=list(components)
    )


# ---------------------------------------------------------------------------
# Role resolution
# ---------------------------------------------------------------------------


class TestRoleResolution:
    def test_led_footprint_beats_a_diode_designator(self) -> None:
        """The 555 board's LEDs are referenced D2/D3 but are LEDs by footprint."""
        role, _height = _component_role(_component("D2", "LED0805-RD"))
        assert role == "led"

    def test_sma_package_diode_is_not_a_connector(self) -> None:
        """``SMA_L4.3-W2.6-LS5.0-RD`` is a diode package, not an RF connector."""
        role, _height = _component_role(_component("D1", "SMA_L4.3-W2.6-LS5.0-RD"))
        assert role == "diode"

    def test_connector_footprint_beats_a_u_designator(self) -> None:
        """A DC barrel jack referenced U1 is still a connector."""
        role, _height = _component_role(
            _component("U1", "CONN-TH_2P-P5.00_DB301V-5.0-2P-BU-P")
        )
        assert role == "connector"

    def test_trimmer_footprint_is_recognised(self) -> None:
        role, _height = _component_role(_component("R8", "RES-ADJ-TH_3296W"))
        assert role == "trimmer"

    def test_plain_ic_is_an_ic(self) -> None:
        role, _height = _component_role(_component("U3", "DIP-8_L9.6-W6.4-P2.54"))
        assert role == "ic"

    def test_passive_letters(self) -> None:
        assert _component_role(_component("R5", "R0402"))[0] == "passive"
        assert _component_role(_component("C1", "C0402"))[0] == "passive"

    def test_usb_footprint_wins(self) -> None:
        role, _height = _component_role(_component("U1", "USB-SMD_TYPEC-16PIN"))
        assert role == "usb"


# ---------------------------------------------------------------------------
# Opening geometry
# ---------------------------------------------------------------------------


class TestOpenings:
    def test_led_gets_a_round_light_pipe_hole(self) -> None:
        spec = _spec(_component("D2", "LED0805-RD", x=20.0, y=-20.0, pads=(1.2, 0.0)))
        result = classify_interactive_parts(spec)
        openings = result.cutouts()
        assert len(openings) == 1
        opening = openings[0]
        assert opening.kind is OpeningKind.ROUND_HOLE
        assert opening.role == "led"
        assert opening.diameter_mm >= 1.6
        assert opening.outer_width_mm == pytest.approx(opening.diameter_mm + opening.tolerance.clearance_mm)

    def test_connector_gets_a_rounded_slot(self) -> None:
        spec = _spec(_component("CN1", "CONN-TH_XH2.54-2P", x=10.0, y=-10.0, pads=(2.54, 0.0)))
        result = classify_interactive_parts(spec)
        opening = result.cutouts()[0]
        assert opening.kind is OpeningKind.ROUNDED_SLOT
        assert opening.role == "connector"
        # The slot is wider than the pad row because the connector body must pass through.
        assert opening.outer_width_mm > 2.54
        assert opening.outer_height_mm >= opening.tolerance.min_slot_width_mm

    def test_every_opening_is_routable(self) -> None:
        spec = _spec(
            _component("D2", "LED0805-RD", x=10.0, y=-10.0),
            _component("CN1", "CONN-TH_XH2.54-2P", x=30.0, y=-10.0, pads=(2.54, 0.0)),
        )
        result = classify_interactive_parts(spec)
        for opening in result.cutouts():
            assert opening.tolerance.is_routable
            assert opening.tolerance.corner_radius_mm >= 0.4
            assert opening.outer_width_mm >= 0.8
            assert opening.outer_height_mm >= 0.8

    def test_slot_width_is_floored_at_the_routable_minimum(self) -> None:
        tiny = PanelOpening(
            designator="X1",
            kind=OpeningKind.ROUNDED_SLOT,
            role="connector",
            x=0.0,
            y=0.0,
            width_mm=0.2,
            height_mm=0.2,
            tolerance=DEFAULT_TOLERANCES[OpeningKind.ROUNDED_SLOT],
        )
        assert tiny.outer_width_mm >= 0.8
        assert tiny.outer_height_mm >= 0.8

    def test_passives_are_covered_not_cut(self) -> None:
        spec = _spec(_component("R1", "R0402", x=5.0, y=-5.0))
        result = classify_interactive_parts(spec)
        assert result.cutouts() == []
        assert len(result.covered) == 1
        assert result.covered[0].kind is OpeningKind.KEEP_OUT

    def test_bottom_side_parts_do_not_get_openings(self) -> None:
        spec = _spec(_component("D2", "LED0805-RD", x=10.0, y=-10.0, layer=2))
        result = classify_interactive_parts(spec)
        assert result.cutouts() == []

    def test_empty_board_warns(self) -> None:
        result = classify_interactive_parts(_spec())
        assert any("no interactive component" in warning for warning in result.warnings)


# ---------------------------------------------------------------------------
# Standoff estimation
# ---------------------------------------------------------------------------


class TestStandoff:
    def test_snaps_up_to_a_stocked_length(self) -> None:
        from fr4_panel_agent.classifier import SUGGESTED_STANDOFF_LENGTH_MM

        for tallest in (0.6, 3.5, 5.0, 6.0, 9.0):
            length = _standoff_length(tallest)
            assert length in SUGGESTED_STANDOFF_LENGTH_MM
            assert length >= tallest

    def test_a_part_taller_than_every_stock_length_is_still_cleared(self) -> None:
        """Never silently return a standoff shorter than the part it must clear."""
        length = _standoff_length(30.0)
        assert length >= 30.0
        assert length > max(
            __import__("fr4_panel_agent.classifier", fromlist=["SUGGESTED_STANDOFF_LENGTH_MM"]).SUGGESTED_STANDOFF_LENGTH_MM
        )

    def test_tallest_part_drives_the_standoff(self) -> None:
        short = classify_interactive_parts(_spec(_component("R1", "R0402", x=1.0, y=-1.0)))
        tall = classify_interactive_parts(_spec(_component("CN1", "CONN-TH_XH2.54-2P", x=1.0, y=-1.0)))
        assert tall.standoff_length_mm >= short.standoff_length_mm


# ---------------------------------------------------------------------------
# Optional LLM hook
# ---------------------------------------------------------------------------


class TestLlmHook:
    def test_llm_advice_is_recorded_but_never_overrides(self) -> None:
        """The deterministic classification is the product; an LLM answer is advisory."""
        spec = _spec(_component("CN1", "CONN-TH_XH2.54-2P", x=10.0, y=-10.0, pads=(2.54, 0.0)))
        calls: list[list[str]] = []

        def llm(components, board):  # noqa: ANN001 - test double
            calls.append([component.designator for component in components])
            return {"CN1": "pilot_hole"}

        result = classify_interactive_parts(spec, llm=llm)
        opening = result.cutouts()[0]
        # The rule result stands, geometry and class unchanged ...
        assert opening.kind is OpeningKind.ROUNDED_SLOT
        # ... the answer was recorded, and the disagreement is visible in the report.
        assert calls
        assert any("pilot_hole" in note for note in opening.notes)
        assert any("not overridden" in warning for warning in result.warnings)

    def test_llm_agreement_is_recorded_as_agreement(self) -> None:
        spec = _spec(_component("D2", "LED0805-RD", x=10.0, y=-10.0))

        result = classify_interactive_parts(spec, llm=lambda components, board: {"D2": "round_hole"})
        opening = result.cutouts()[0]
        assert opening.kind is OpeningKind.ROUND_HOLE
        assert any("agreed" in note for note in opening.notes)

    def test_unknown_llm_answer_is_not_applied(self) -> None:
        spec = _spec(_component("D2", "LED0805-RD", x=10.0, y=-10.0))
        result = classify_interactive_parts(spec, llm=lambda components, board: {"D2": "laser_cut"})
        assert result.cutouts()[0].kind is OpeningKind.ROUND_HOLE
        assert any("not a known opening kind" in note for note in result.cutouts()[0].notes)

    def test_llm_failure_does_not_break_classification(self) -> None:
        spec = _spec(_component("D2", "LED0805-RD", x=10.0, y=-10.0))

        def broken_llm(components, board):  # noqa: ANN001
            raise RuntimeError("provider down")

        result = classify_interactive_parts(spec, llm=broken_llm)
        assert result.cutouts()
        assert any("LLM classifier failed" in warning for warning in result.warnings)

    def test_expression_of_the_classification(self) -> None:
        spec = _spec(_component("D2", "LED0805-RD", x=10.0, y=-10.0))
        result = classify_interactive_parts(spec)
        assert "cutout" in result.summary()
        payload = result.to_dict()
        assert payload["openings"]
        assert "standoff_length_mm" in payload


# ---------------------------------------------------------------------------
# Real boards
# ---------------------------------------------------------------------------


@needs_555
@pytest.mark.integration
class TestRealBoard555Classification:
    @pytest.fixture(scope="class")
    @staticmethod
    def result():
        from fr4_panel_agent.extractor import extract_motherboard

        board = extract_motherboard(BOARD_555)
        return board, classify_interactive_parts(board)

    def test_finds_the_two_leds_and_the_connectors(self, result) -> None:
        board, classified = result
        roles = {opening.designator: opening.role for opening in classified.cutouts()}
        # The LEDs are referenced D2/D3 but are LEDs; CN1 and U1 are connectors.
        assert roles.get("D2") == "led"
        assert roles.get("D3") == "led"
        assert roles.get("CN1") == "connector"
        assert roles.get("U1") == "connector"
        # The SMA-package diode must not become a connector opening.
        assert "D1" not in roles

    def test_no_regulator_or_passive_gets_a_cutout(self, result) -> None:
        board, classified = result
        covered = {opening.designator for opening in classified.covered}
        assert {"C1", "R1", "U2", "U3", "Q1"} <= covered


@needs_quickstart
@pytest.mark.integration
class TestRealBoardQuickstartClassification:
    def test_both_trimmers_and_the_led_are_exposed(self) -> None:
        from fr4_panel_agent.extractor import extract_motherboard

        board = extract_motherboard(BOARD_QUICKSTART)
        classified = classify_interactive_parts(board)
        roles = {opening.designator: opening.role for opening in classified.cutouts()}
        assert roles.get("LED1") == "led"
        assert roles.get("R5") == "trimmer"
        assert roles.get("R8") == "trimmer"
        assert roles.get("R10") == "trimmer"
        assert roles.get("DC1") == "connector"
        assert roles.get("U1") == "connector"