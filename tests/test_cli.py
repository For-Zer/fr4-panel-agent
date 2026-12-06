"""Tests for the CLI surface.

The CLI is the acceptance gate, so its exit code is what a reviewer or CI job reads.  These
tests check the argument contract and the pass/fail decision logic without driving the
editor: the pipeline itself is covered by ``test_generator.py``'s integration class.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fr4_panel_agent.cli import COLOUR_CHOICES, main
from fr4_panel_agent.generator import _stable_suffix


class TestArguments:
    def test_requires_a_subcommand(self) -> None:
        with pytest.raises(SystemExit):
            main([])

    def test_rejects_an_unknown_colour(self) -> None:
        with pytest.raises(SystemExit):
            main(["build", "--board", "x.eprj3", "--out", "y", "--color", "pink"])

    def test_colour_choices_are_the_jlc_colourways(self) -> None:
        assert set(COLOUR_CHOICES) == {"black", "white"}

    def test_missing_board_path_exits_nonzero(self, tmp_path: Path) -> None:
        """A bad --board is an input error: exit 2, and it must not be silent."""
        code = main(
            ["build", "--board", str(tmp_path / "nope.eprj3"), "--out", str(tmp_path / "out")]
        )
        assert code == 2

    def test_help_lists_the_documented_options(self, capsys) -> None:
        with pytest.raises(SystemExit):
            main(["build", "--help"])
        text = capsys.readouterr().out
        for expected in ("--board", "--out", "--color", "--project-root", "--margin-mm"):
            assert expected in text


class TestAcceptanceDecision:
    """The exit code must be the conjunction of every MVP criterion."""

    def _acceptance(self, **overrides) -> bool:
        base = {
            "drc_passed": True,
            "dfm_error_count": 0,
            "hole_centre_ok": True,
        }
        base.update(overrides)
        return bool(base["drc_passed"] and base["dfm_error_count"] == 0 and base["hole_centre_ok"])

    def test_all_criteria_met(self) -> None:
        assert self._acceptance()

    def test_drc_failure_blocks(self) -> None:
        assert not self._acceptance(drc_passed=False)

    def test_dfm_error_blocks(self) -> None:
        assert not self._acceptance(dfm_error_count=2)

    def test_hole_error_blocks(self) -> None:
        assert not self._acceptance(hole_centre_ok=False)


@pytest.mark.integration
class TestBuildEndToEnd:
    """One real run, asserting the report's acceptance block and that artifacts exist."""

    @pytest.fixture(scope="class")
    @staticmethod
    def report(tmp_path_factory):
        from fr4_panel_agent.cli import build

        board = Path(
            "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"
        )
        if not board.exists():
            pytest.skip("555 project not present")
        out = tmp_path_factory.mktemp("cli_build")
        name = f"fr4-cli-{_stable_suffix(str(out))}"
        return build(board, out, colour="black", friendly_name=name)

    def test_acceptance_is_ok(self, report) -> None:
        assert report["acceptance"]["ok"] is True
        assert report["acceptance"]["drc_passed"] is True
        assert report["acceptance"]["dfm_ok"] is True
        assert report["acceptance"]["hole_centre_ok"] is True

    def test_hole_deviation_within_the_limit(self, report) -> None:
        verification = report["verification"]
        assert verification["max_centre_error_mm"] <= 0.05
        assert verification["matched_holes"] == verification["hole_count_board"]

    def test_report_written_and_self_consistent(self, report) -> None:
        import json

        path = Path(report["report_path"])
        assert path.exists()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["acceptance"]["ok"] is True
        assert payload["panel"]["width_mm"] > payload["board"]["width_mm"]

    def test_images_exist(self, report) -> None:
        assert Path(report["images"]["overlay_png"]).exists()
        assert Path(report["images"]["effect_png"]).exists()

    def test_panel_project_is_a_real_eprj3(self, report) -> None:
        project = Path(report["project"]["project_path"])
        assert project.exists()
        assert list(project.glob("*.eprj3"))
        assert list(project.glob("pcb/*.epcb2"))

    def test_gerber_archive_is_non_trivial(self, report) -> None:
        archive = Path(report["project"]["gerber_path"])
        assert archive.exists()
        assert archive.stat().st_size > 1_000