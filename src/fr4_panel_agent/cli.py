"""Command-line entry point: ``python -m fr4_panel_agent build``.

    python -m fr4_panel_agent build \
        --board C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3 \
        --out   output/555 \
        --color black

Reads the motherboard (read-only), classifies its interactive parts, generates a companion
FR4 panel ``.eprj3`` through the editor, exports the panel Gerber, verifies the panel
against the board, and writes a report plus the two review images.  Exit code 0 means every
MVP acceptance criterion was met.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .classifier import classify_interactive_parts
from .extractor import ExtractionError, extract_motherboard
from .generator import GeneratorError, build_panel_layout, generate_panel_project
from .preview import (
    MAX_HOLE_CENTRE_ERROR_MM,
    VerificationError,
    render_panel_effect_png,
    verify_panel_against_board,
)
from .revise import RevisionError

__all__ = ["main", "build", "revise", "build_revised"]

#: Panel colourways offered by the JLC process.
COLOUR_CHOICES = ("black", "white")


def build(
    board_path: str | Path,
    out_dir: str | Path,
    *,
    colour: str = "black",
    friendly_name: str | None = None,
    project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
    margin_mm: float | None = None,
    add_pilots: bool = True,
    title: str | None = None,
    merge_close_cutouts: bool = True,
) -> dict[str, Any]:
    """Run the whole panel pipeline and write the report + images into ``out_dir``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    board = extract_motherboard(board_path)
    classification = classify_interactive_parts(board)
    layout = build_panel_layout(
        board,
        classification,
        margin_mm=margin_mm if margin_mm is not None else 3.0,
        add_pilots=add_pilots,
        silk_title=title,
        merge_close_cutouts=merge_close_cutouts,
    )

    project = generate_panel_project(
        layout,
        out_path,
        project_root=project_root,
        friendly_name=friendly_name,
    )

    return _finish_build(
        board,
        classification,
        layout,
        project,
        out_path,
        colour=colour,
    )


def _finish_build(
    board: Any,
    classification: Any,
    layout: Any,
    project: Any,
    out_path: Path,
    *,
    colour: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a built panel, render its images, and write the report.

    Shared by :func:`build` and the revision path so a revised panel is verified exactly like a
    freshly built one — a revision that quietly broke DFM would otherwise ship unverified.
    """
    verification = verify_panel_against_board(
        board,
        layout,
        classification,
        project.gerber_path,
        drc_passed=project.drc_passed,
    )
    effect_png = render_panel_effect_png(
        layout, classification, out_path / f"panel_effect_{colour}.png", colour=colour
    )

    acceptance = {
        "drc_passed": project.drc_passed,
        "dfm_ok": verification.dfm_ok,
        "hole_centre_ok": verification.hole_ok,
        "silk_ok": verification.silk_ok,
        "max_hole_centre_error_mm": round(verification.max_centre_error_mm, 6),
        "max_hole_centre_error_allowed_mm": MAX_HOLE_CENTRE_ERROR_MM,
        "dfm_error_count": len(
            [issue for issue in verification.dfm_issues if issue.get("severity") == "error"]
        ),
        "silk_issue_count": len(verification.silk_issues),
        "ok": bool(project.drc_passed and verification.ok),
    }

    report: dict[str, Any] = {
        "board": board.to_dict(),
        "classification": classification.to_dict(),
        "panel": layout.to_dict(),
        "project": project.to_dict(),
        "verification": verification.to_dict(),
        "acceptance": acceptance,
        "images": {
            "overlay_png": verification.metadata.get("overlay_png"),
            "effect_png": effect_png,
            "colour": colour,
        },
        "warnings": [*board.warnings, *classification.warnings, *layout.warnings, *project.warnings, *verification.warnings],
    }
    if extra:
        report.update(extra)
    report_path = out_path / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path).replace("\\", "/")
    return report


def build_revised(
    board: Any,
    classification: Any,
    layout: Any,
    out_dir: Path,
    *,
    colour: str,
    instruction: str,
    plan: Any,
    project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
    friendly_name: str | None = None,
) -> dict[str, Any]:
    """Materialise a revised layout as a real panel project, then verify it like a fresh build.

    A revision is only useful if the resulting panel is manufacturable, so it goes through the
    same generator and the same verification — there is no "revise-only" output path that skips
    DRC, DFM or the hole-centre check.
    """
    from .revise import revision_report

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    project = generate_panel_project(
        layout,
        out_path,
        project_root=project_root,
        friendly_name=friendly_name,
    )
    report = _finish_build(
        board,
        classification,
        layout,
        project,
        out_path,
        colour=colour,
        extra={"revision": revision_report(plan, layout, colour=colour)},
    )
    return report


def revise(
    report_path: str | Path,
    out_dir: str | Path,
    *,
    instruction: str,
    colour: str | None = None,
    adapter: Any | None = None,
    project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
    friendly_name: str | None = None,
) -> dict[str, Any]:
    """Apply a natural-language revision to a previously built panel and rebuild it."""
    from .revise import revise_from_report

    return revise_from_report(
        report_path,
        out_dir,
        instruction=instruction,
        colour=colour,
        adapter=adapter,
        project_root=project_root,
        friendly_name=friendly_name,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m fr4_panel_agent",
        description="Generate a companion FR4 front panel for a JLCEDA Pro motherboard.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_cmd = sub.add_parser("build", help="build a panel for one motherboard")
    build_cmd.add_argument("--board", required=True, help="motherboard .eprj3 (read-only)")
    build_cmd.add_argument("--out", required=True, help="output directory for report and images")
    build_cmd.add_argument(
        "--color", choices=COLOUR_CHOICES, default="black", help="panel colourway (default: black)"
    )
    build_cmd.add_argument(
        "--project-root",
        default="C:/Users/Admin/Documents/LCEDA-Pro/projects",
        help="editor project root the panel .eprj3 is created in",
    )
    build_cmd.add_argument("--name", default=None, help="panel project friendly name")
    build_cmd.add_argument("--margin-mm", type=float, default=None, help="panel border beyond the board")
    build_cmd.add_argument("--no-pilots", action="store_true", help="do not add fastener pilot holes")
    build_cmd.add_argument(
        "--no-merge-close-cutouts",
        action="store_true",
        help=(
            "do not merge openings whose FR4 rib is below the 0.8 mm routable minimum; the "
            "panel then keeps them separate and DFM reports thin_cutout_bridge"
        ),
    )
    build_cmd.add_argument("--title", default=None, help="silkscreen title override")

    revise_cmd = sub.add_parser(
        "revise", help="apply a natural-language revision to a previously built panel"
    )
    revise_cmd.add_argument(
        "--report",
        required=True,
        help="report.json of the build to revise (supplies the board and shipped options)",
    )
    revise_cmd.add_argument("--instruction", required=True, help="natural-language revision")
    revise_cmd.add_argument("--out", required=True, help="output directory for the revised panel")
    revise_cmd.add_argument(
        "--color",
        choices=COLOUR_CHOICES,
        default=None,
        help="override the colourway (the report's colour is kept otherwise)",
    )
    revise_cmd.add_argument(
        "--project-root",
        default="C:/Users/Admin/Documents/LCEDA-Pro/projects",
        help="editor project root the revised panel .eprj3 is created in",
    )
    revise_cmd.add_argument("--name", default=None, help="revised panel project friendly name")

    args = parser.parse_args(argv)

    if args.command == "revise":
        try:
            report = revise(
                args.report,
                args.out,
                instruction=args.instruction,
                colour=args.color,
                project_root=args.project_root,
                friendly_name=args.name,
            )
        except (ExtractionError, GeneratorError, VerificationError, RevisionError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        _print_revision(args.instruction, report)
        return 0 if report["acceptance"]["ok"] else 1

    if args.command != "build":  # pragma: no cover - argparse guarantees the subcommand
        parser.error(f"unknown command {args.command!r}")

    try:
        report = build(
            args.board,
            args.out,
            colour=args.color,
            friendly_name=args.name,
            project_root=args.project_root,
            margin_mm=args.margin_mm,
            add_pilots=not args.no_pilots,
            title=args.title,
            merge_close_cutouts=not args.no_merge_close_cutouts,
        )
    except (ExtractionError, GeneratorError, VerificationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _print_build(report)
    return 0 if report["acceptance"]["ok"] else 1


def _print_revision(instruction: str, report: dict[str, Any]) -> None:
    """Print a revised build, leading with the instruction that produced it."""
    print(f"instruction       : {instruction}")
    revision = report.get("revision") or {}
    operations = revision.get("operations") or []
    if operations:
        print("operations        :")
        for operation in operations:
            detail = ", ".join(
                f"{key}={value}"
                for key, value in operation.items()
                if key not in ("op",) and value not in ("", None)
            )
            print(f"  - {operation['op']}" + (f" ({detail})" if detail else ""))
    if revision.get("notes"):
        print("revision notes    :")
        for note in revision["notes"]:
            print(f"  - {note}")
    _print_build(report)


def _print_build(report: dict[str, Any]) -> None:
    """The build summary shared by ``build`` and ``revise``, ending with the verdict."""
    board = report["board"]
    panel = report["panel"]
    project = report["project"]
    verification = report["verification"]
    acceptance = report["acceptance"]

    print(f"board             : {board['friendly_name']} "
          f"({board['width_mm']:.2f} x {board['height_mm']:.2f} mm, "
          f"{len(board['components'])} components)")
    print(f"standoff          : {report['classification']['standoff_length_mm']:.1f} mm "
          f"(tallest: {report['classification']['tallest_component'] or 'n/a'})")
    print(f"panel             : {panel['width_mm']:.2f} x {panel['height_mm']:.2f} mm, "
          f"{len(panel['cutouts'])} opening(s), {len(panel['pilots'])} "
          f"pilot hole(s) [{panel.get('pilot_source', 'synthetic_corners')}]")
    merged = [cutout for cutout in panel["cutouts"] if cutout.get("merged_designators")]
    if merged:
        print("merged openings   : " + "; ".join(
            " + ".join(cutout["merged_designators"]) for cutout in merged
        ))
    print(f"panel project     : {project['project_path']}")
    print(f"panel gerber      : {project['gerber_path']}")
    print(f"DRC               : {'PASS' if acceptance['drc_passed'] else 'FAIL'}")
    print(f"opening centres   : {verification['matched_holes']}/{verification['hole_count_board']} "
          f"on their part, max deviation {verification['max_centre_error_mm']:.4f} mm "
          f"(limit {MAX_HOLE_CENTRE_ERROR_MM})")
    print(f"DFM               : {acceptance['dfm_error_count']} error(s)")
    print(f"silkscreen        : {acceptance['silk_issue_count']} clearance issue(s)")
    print(f"overlay image     : {report['images']['overlay_png']}")
    print(f"effect image      : {report['images']['effect_png']}")
    print(f"report            : {report['report_path']}")

    if report["warnings"]:
        print("\nwarnings:")
        for warning in report["warnings"]:
            print(f"  - {warning}")

    print(f"\nRESULT: {'PASS' if acceptance['ok'] else 'FAIL'}")
    return 0 if acceptance["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())