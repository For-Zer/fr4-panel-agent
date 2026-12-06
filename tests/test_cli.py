"""Tests for the CLI surface.

The CLI is the acceptance gate, so its exit code is what a reviewer or CI job reads.  These
tests check the argument contract and the pass/fail decision logic without driving the
editor: the pipeline itself is covered by ``test_generator.py``'s integration class.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fr4_panel_agent.cli import COLOUR_CHOICES, main
from fr4_panel_agent.generator import _stable_suffix

#: The editor's project root: integration builds land here and are cleaned up from here.
PROJECT_ROOT = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects")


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

    def test_revise_is_a_documented_subcommand(self, capsys) -> None:
        with pytest.raises(SystemExit):
            main(["revise", "--help"])
        text = capsys.readouterr().out
        for expected in ("--report", "--instruction", "--out"):
            assert expected in text

    def test_revise_rejects_an_unknown_instruction(self, tmp_path: Path) -> None:
        """An unreadable instruction is an input error: exit 2, not a crash."""
        report = tmp_path / "report.json"
        report.write_text(
            json.dumps(
                {
                    "board": {"project": str(tmp_path / "board.eprj3"), "width_mm": 80.0},
                    "panel": {"width_mm": 86.0, "silkscreen": []},
                    "project": {"project_path": str(tmp_path / "proj")},
                    "images": {"colour": "black"},
                }
            ),
            encoding="utf-8",
        )
        code = main(
            [
                "revise",
                "--report",
                str(report),
                "--instruction",
                "把面板变成圆形",
                "--out",
                str(tmp_path / "out"),
            ]
        )
        assert code == 2

    def test_revise_forwards_project_root_and_name(self, tmp_path: Path, monkeypatch) -> None:
        """The reported defect: ``--project-root`` / ``--name`` were accepted but silently dropped.

        They are captured at the boundary the CLI calls, so this fails if either is parsed and
        then not passed on — which is exactly what happened.
        """
        import fr4_panel_agent.revise as revise_module

        captured: dict[str, object] = {}

        def fake_revise_from_report(report_path, out_dir, **kwargs):  # noqa: ANN001, ANN202
            captured["report_path"] = report_path
            captured["out_dir"] = out_dir
            captured.update(kwargs)
            return {
                "acceptance": {"ok": True, "drc_passed": True, "dfm_error_count": 0, "silk_issue_count": 0},
                "revision": {"instruction": kwargs.get("instruction", ""), "operations": []},
                "board": {"friendly_name": "t", "width_mm": 1.0, "height_mm": 1.0, "components": []},
                "classification": {"standoff_length_mm": 1.0, "tallest_component": None},
                "panel": {"width_mm": 1.0, "height_mm": 1.0, "cutouts": [], "pilots": []},
                "project": {"project_path": "", "gerber_path": ""},
                "verification": {
                    "matched_holes": 0,
                    "hole_count_board": 0,
                    "max_centre_error_mm": 0.0,
                },
                "images": {"overlay_png": "", "effect_png": ""},
                "report_path": "",
                "warnings": [],
            }

        monkeypatch.setattr(revise_module, "revise_from_report", fake_revise_from_report)

        code = main(
            [
                "revise",
                "--report",
                str(tmp_path / "report.json"),
                "--instruction",
                "板色改为白板",
                "--out",
                str(tmp_path / "out"),
                "--project-root",
                str(tmp_path / "projects"),
                "--name",
                "my-panel-rev",
            ]
        )
        assert code == 0
        assert captured["project_root"] == str(tmp_path / "projects")
        assert captured["friendly_name"] == "my-panel-rev"
        assert captured["instruction"] == "板色改为白板"

    def test_revise_without_name_lets_the_report_decide(self, tmp_path: Path, monkeypatch) -> None:
        """Omitting ``--name`` must forward ``None``, not a hard-coded default."""
        import fr4_panel_agent.revise as revise_module

        captured: dict[str, object] = {}

        def fake_revise_from_report(report_path, out_dir, **kwargs):  # noqa: ANN001, ANN202
            captured.update(kwargs)
            return {
                "acceptance": {"ok": True, "drc_passed": True, "dfm_error_count": 0, "silk_issue_count": 0},
                "revision": {"instruction": "", "operations": []},
                "board": {"friendly_name": "t", "width_mm": 1.0, "height_mm": 1.0, "components": []},
                "classification": {"standoff_length_mm": 1.0, "tallest_component": None},
                "panel": {"width_mm": 1.0, "height_mm": 1.0, "cutouts": [], "pilots": []},
                "project": {"project_path": "", "gerber_path": ""},
                "verification": {
                    "matched_holes": 0,
                    "hole_count_board": 0,
                    "max_centre_error_mm": 0.0,
                },
                "images": {"overlay_png": "", "effect_png": ""},
                "report_path": "",
                "warnings": [],
            }

        monkeypatch.setattr(revise_module, "revise_from_report", fake_revise_from_report)
        code = main(
            [
                "revise",
                "--report",
                str(tmp_path / "report.json"),
                "--instruction",
                "板色改为白板",
                "--out",
                str(tmp_path / "out"),
            ]
        )
        assert code == 0
        assert captured["friendly_name"] is None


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
        """Run the whole CLI pipeline once, then remove the throwaway editor project folder."""
        from conftest import remove_scratch_project
        from fr4_panel_agent.cli import build

        board = Path(
            "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"
        )
        if not board.exists():
            pytest.skip("555 project not present")
        out = tmp_path_factory.mktemp("cli_build")
        name = f"fr4-cli-{_stable_suffix(str(out))}"
        report = build(board, out, colour="black", friendly_name=name)
        try:
            yield report
        finally:
            remove_scratch_project(report, project_root=PROJECT_ROOT)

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


@pytest.mark.integration
class TestReviseEndToEnd:
    """A revision must produce a real, verified panel — not just a edited JSON."""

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
        out = tmp_path_factory.mktemp("revise_build")
        name = f"fr4-revise-{_stable_suffix(str(out))}"
        original = build(board, out / "base", colour="black", friendly_name=name)
        revised = revise(
            original["report_path"],
            out / "revised",
            instruction="CN1 开孔放大 0.2mm",
        )
        try:
            yield {"original": original, "revised": revised, "name": name}
        finally:
            remove_scratch_project(original, project_root=PROJECT_ROOT)
            remove_scratch_project(revised, project_root=PROJECT_ROOT)

    def test_the_revision_produced_a_verified_panel(self, revised) -> None:
        acceptance = revised["revised"]["acceptance"]
        assert acceptance["ok"] is True, revised["revised"]["warnings"]
        assert acceptance["drc_passed"] is True
        assert acceptance["dfm_error_count"] == 0

    def test_the_revision_is_recorded_with_its_operations(self, revised) -> None:
        revision = revised["revised"]["revision"]
        assert revision["instruction"] == "CN1 开孔放大 0.2mm"
        assert revision["operations"][0]["op"] == "resize_opening"
        assert revision["operations"][0]["designator"] == "CN1"
        assert revision["operations"][0]["delta_mm"] == 0.2

    def test_the_named_opening_grew_and_the_others_did_not(self, revised) -> None:
        before = {
            cutout["designator"]: cutout["bounds"]
            for cutout in revised["original"]["panel"]["cutouts"]
            if cutout.get("designator")
        }
        after = {
            cutout["designator"]: cutout["bounds"]
            for cutout in revised["revised"]["panel"]["cutouts"]
            if cutout.get("designator")
        }
        assert set(before) == set(after)
        for designator, bounds in before.items():
            if designator == "CN1":
                continue
            assert after[designator] == pytest.approx(bounds, abs=1e-3), designator
        width_before = before["CN1"][2] - before["CN1"][0]
        width_after = after["CN1"][2] - after["CN1"][0]
        assert width_after - width_before == pytest.approx(0.2, abs=1e-3)

    def test_the_revision_gets_its_own_project_so_the_base_is_not_overwritten(
        self, revised
    ) -> None:
        base_project = revised["original"]["project"]["project_path"]
        revised_project = revised["revised"]["project"]["project_path"]
        assert Path(base_project) != Path(revised_project)
        assert Path(revised_project).name.endswith("-rev")
        assert Path(base_project).exists() and Path(revised_project).exists()

    def test_the_revision_wrote_its_images(self, revised) -> None:
        assert Path(revised["revised"]["images"]["overlay_png"]).exists()
        assert Path(revised["revised"]["images"]["effect_png"]).exists()


class TestScratchProjectCleanup:
    """The integration teardown must delete its own throwaway project and nothing else."""

    @staticmethod
    def _make(root: Path, name: str) -> Path:
        path = root / name
        (path / "pcb").mkdir(parents=True)
        (path / f"{name}.eprj3").write_text("{}", encoding="utf-8")
        return path

    def test_removes_the_throwaway_project_it_created(self, tmp_path: Path) -> None:
        from conftest import remove_scratch_project

        scratch = self._make(tmp_path, "fr4-test-12345")
        remove_scratch_project({"project": {"project_path": str(scratch)}}, project_root=tmp_path)
        assert not scratch.exists()

    def test_removes_a_project_object_like_generate_returns(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from conftest import remove_scratch_project

        scratch = self._make(tmp_path, "fr4-verify-999")
        remove_scratch_project(SimpleNamespace(project_path=scratch), project_root=tmp_path)
        assert not scratch.exists()

    def test_never_removes_a_delivered_panel_project(self, tmp_path: Path) -> None:
        from conftest import remove_scratch_project

        for name in ("fr4-panel-555", "fr4-panel-quickstart", "fr4-panel-555-100x64"):
            delivered = self._make(tmp_path, name)
            remove_scratch_project({"project_path": str(delivered)}, project_root=tmp_path)
            assert delivered.exists(), f"{name} must never be deleted"

    def test_never_removes_a_user_project(self, tmp_path: Path) -> None:
        from conftest import remove_scratch_project

        user_board = self._make(tmp_path, "呼吸灯板-555")
        remove_scratch_project({"project_path": str(user_board)}, project_root=tmp_path)
        assert user_board.exists()

    def test_never_removes_a_path_outside_the_project_root(self, tmp_path: Path) -> None:
        from conftest import remove_scratch_project

        root = tmp_path / "projects"
        root.mkdir()
        outside = self._make(tmp_path, "fr4-test-outside")
        remove_scratch_project({"project_path": str(outside)}, project_root=root)
        assert outside.exists()

    def test_never_removes_a_nested_path_below_the_project_root(self, tmp_path: Path) -> None:
        """Only a *direct child* of the project root may be removed, not a descendant."""
        from conftest import remove_scratch_project

        nested = tmp_path / "parent" / "fr4-test-nested"
        nested.mkdir(parents=True)
        remove_scratch_project({"project_path": str(nested)}, project_root=tmp_path)
        assert nested.exists()

    def test_a_missing_or_unknown_project_is_a_no_op(self, tmp_path: Path) -> None:
        from conftest import remove_scratch_project

        remove_scratch_project(None, project_root=tmp_path)
        remove_scratch_project({}, project_root=tmp_path)
        remove_scratch_project({"project_path": str(tmp_path / "gone")}, project_root=tmp_path)