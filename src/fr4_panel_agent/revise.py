"""Natural-language, incremental revisions of a generated panel.

A reviewer looks at the delivered panel and asks for a change — "make CN1's opening 0.2 mm
larger", "change the title to 555 呼吸灯", "switch to the white board".  Re-deriving the whole
panel from the board each time would be slow and, worse, could silently change unrelated
decisions.  A revision is therefore expressed as a **patch against the previous build**:

* the previous ``report.json`` carries the board facts, the layout and the colour that were
  actually shipped;
* the instruction is parsed into a small, deterministic list of :class:`PanelRevisionOp`
  operations;
* the operations are applied to a fresh layout built from the same board facts, so everything
  the instruction did not mention is reproduced exactly as before — the same openings, the same
  silkscreen placement, the same pilot holes.

Parsing is rule-based, and covers the revision vocabulary this tool supports.  An LLM is used
only as a **fallback translator** when the rules cannot read an instruction, and only through
``eda_core.eval.LlmAdapter`` with a schema-constrained response; it never invents geometry and
its output goes through the same validation as a rule match.  No API key is required for the
rule path, and the tests use a mock adapter.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .classifier import ClassificationResult, classify_interactive_parts
from .extractor import MotherboardSpec, extract_motherboard
from .generator import PanelFeature, PanelLayout, build_panel_layout, silk_text_extent

__all__ = [
    "PanelRevisionOp",
    "RevisionError",
    "RevisionPlan",
    "parse_instruction",
    "apply_revisions",
    "revision_report",
    "STANDARD_INSTRUCTIONS",
]

#: Colourways the panel can be rendered in.
COLOUR_ALIASES: dict[str, str] = {
    "黑": "black",
    "黑色": "black",
    "黑板": "black",
    "黑底": "black",
    "black": "black",
    "白": "white",
    "白色": "white",
    "白板": "white",
    "白底": "white",
    "white": "white",
}

#: Words that mean "make the opening bigger" / "smaller", in the units callers use.
GROW_WORDS = ("放大", "增大", "加大", "扩大", "改大", "变大", "放大到", "enlarge", "grow", "increase")
SHRINK_WORDS = ("缩小", "减小", "改小", "变小", "缩到", "shrink", "reduce", "decrease")

#: Designator pattern: two or three letters/digits, optionally a dash. Matches ``CN1``, ``D2``,
#: ``LED1``, ``R10``, ``U1``, ``P2``.
_DESIGNATOR = r"\b([A-Za-z]{1,3}\d{1,3})\b"


#: The five standard instructions this feature is accepted against, kept beside the code so the
#: documentation, the CLI examples and the tests cannot drift apart.
STANDARD_INSTRUCTIONS: tuple[str, ...] = (
    "CN1 开孔放大 0.2mm",
    "标题改成 555 呼吸灯",
    "板色改为白板",
    "面板留边改为 0mm",
    "去掉 D2 开孔",
)


class RevisionError(RuntimeError):
    """Raised when an instruction cannot be turned into a revision, or a revision is invalid."""


@dataclass
class PanelRevisionOp:
    """One deterministic edit to a panel.

    Every operation names its own kind and carries only the data that kind needs, so applying a
    plan is a pure function and can be validated independently of how it was parsed.
    """

    op: str
    designator: str = ""
    delta_mm: float = 0.0
    text: str = ""
    colour: str = ""
    margin_mm: float | None = None
    corner: str = ""

    #: Kinds this model understands.  Kept as a class attribute so the parser, the applier and
    #: the tests all agree on the vocabulary in one place.
    KINDS = (
        "resize_opening",
        "remove_opening",
        "set_title",
        "set_colour",
        "set_margin",
        "move_title",
    )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": self.op}
        if self.designator:
            payload["designator"] = self.designator
        if self.delta_mm:
            payload["delta_mm"] = round(self.delta_mm, 4)
        if self.text:
            payload["text"] = self.text
        if self.colour:
            payload["colour"] = self.colour
        if self.margin_mm is not None:
            payload["margin_mm"] = round(self.margin_mm, 4)
        if self.corner:
            payload["corner"] = self.corner
        return payload


@dataclass
class RevisionPlan:
    """The parsed operations plus the textual reasons a revision could not be applied."""

    instruction: str
    operations: list[PanelRevisionOp] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "operations": [operation.to_dict() for operation in self.operations],
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_instruction(
    instruction: str,
    *,
    adapter: Any | None = None,
) -> RevisionPlan:
    """Turn a natural-language instruction into deterministic revision operations.

    The rule-based parser handles the vocabulary this tool actually supports.  When it reads
    nothing at all and an ``adapter`` is supplied, the instruction is offered to the LLM as a
    translator; its answer is validated against :class:`PanelRevisionOp.KINDS` exactly like a
    rule match, so a hallucinated operation is rejected rather than applied.  No adapter means
    no network access — the default path is fully offline.
    """
    text = instruction.strip()
    if not text:
        raise RevisionError("the instruction is empty")
    plan = RevisionPlan(instruction=text)

    for parser in (
        _parse_resize,
        _parse_remove,
        _parse_title,
        _parse_colour,
        _parse_margin,
        _parse_move_title,
    ):
        operation = parser(text)
        if operation is not None:
            plan.operations.append(operation)

    if not plan.operations:
        if adapter is not None:
            plan.operations.extend(_translate_with_llm(text, adapter=adapter, plan=plan))
        if not plan.operations:
            raise RevisionError(
                f"could not understand the instruction {text!r}; supported revisions are: "
                "resize an opening, remove an opening, change the title, switch the board "
                "colour, change the panel margin, or move the title"
            )
    return plan


def _parse_resize(text: str) -> PanelRevisionOp | None:
    """"CN1 开孔放大 0.2mm" / "把 D2 的孔缩小 0.1 mm"."""
    lowered = text.lower()
    grow = any(word in lowered for word in GROW_WORDS)
    shrink = any(word in lowered for word in SHRINK_WORDS)
    if not (grow or shrink):
        return None
    designator = _first_designator(text)
    if not designator:
        return None
    amount = _first_length_mm(text, designator=designator)
    if amount is None:
        return None
    return PanelRevisionOp(
        op="resize_opening",
        designator=designator,
        delta_mm=amount if grow else -amount,
    )


def _parse_remove(text: str) -> PanelRevisionOp | None:
    """"去掉 D2 开孔" / "删除 CN1 的开窗" / "remove the D2 opening"."""
    lowered = text.lower()
    remove_words = ("去掉", "删除", "移除", "不要", "取消", "remove", "delete", "drop")
    if not any(word in lowered for word in remove_words):
        return None
    designator = _first_designator(text)
    if not designator:
        return None
    return PanelRevisionOp(op="remove_opening", designator=designator)


def _parse_title(text: str) -> PanelRevisionOp | None:
    """"标题改成 555 呼吸灯" / "把标题改为 xxx"."""
    match = re.search(
        r"(?:标题|丝印|title)\s*(?:改成|改为|改成|换成|设为|设置为|to|as)\s*[：:]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = match.group(1).strip().strip("「」\"'“”")
    # A trailing instruction to also do something else must not leak into the title text.
    value = re.split(r"[，,；;]\s*(?:并且|同时|然后|and\b)", value)[0].strip()
    if not value:
        return None
    return PanelRevisionOp(op="set_title", text=value)


def _parse_colour(text: str) -> PanelRevisionOp | None:
    """"板色改为白板" / "换成黑色板" / "切成白底".

    Any of the colour aliases is enough on its own: a phrase like "切成白底" names the colour
    without also saying "colour", and requiring a second keyword there would reject a perfectly
    clear instruction.
    """
    lowered = text.lower()
    # Longest alias first so "黑色" is preferred over "黑" for the same input.
    for alias, colour in sorted(COLOUR_ALIASES.items(), key=lambda item: -len(item[0])):
        if alias in lowered:
            return PanelRevisionOp(op="set_colour", colour=colour)
    return None


def _parse_margin(text: str) -> PanelRevisionOp | None:
    """"面板留边改为 0mm" / "留边改成 2 mm"."""
    if not any(word in text for word in ("留边", "边距", "margin")):
        return None
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:mm|毫米)?", text)
    if not match:
        return None
    return PanelRevisionOp(op="set_margin", margin_mm=max(float(match.group(1)), 0.0))


_MOVE_TARGETS: dict[str, str] = {
    "左上": "top-left",
    "右上": "top-right",
    "左下": "bottom-left",
    "右下": "bottom-right",
    "顶部": "top-centre",
    "上部": "top-centre",
    "底部": "bottom-centre",
    "下部": "bottom-centre",
    "中间": "centre",
    "居中": "centre",
    "left top": "top-left",
    "top left": "top-left",
}


def _parse_move_title(text: str) -> PanelRevisionOp | None:
    """"标题移动到右上角" / "把标题放到左下"."""
    if "标题" not in text and "title" not in text.lower():
        return None
    lowered = text.lower()
    if not any(word in lowered for word in ("移动", "移到", "放到", "挪到", "move")):
        return None
    for alias, corner in sorted(_MOVE_TARGETS.items(), key=lambda item: -len(item[0])):
        if alias in lowered:
            return PanelRevisionOp(op="move_title", corner=corner)
    return None


def _first_designator(text: str) -> str:
    match = re.search(_DESIGNATOR, text)
    return match.group(1).upper() if match else ""


def _first_length_mm(text: str, *, designator: str = "") -> float | None:
    """First length in the instruction, in millimetres.

    The designator is removed before scanning: ``CN1`` contains a ``1`` and would otherwise be
    read as a 1 mm resize, which is exactly the bug this guard exists to prevent.  An explicit
    unit is preferred, but a bare decimal ("放大 0.2") is accepted too.
    """
    scan = text.replace(designator, " ") if designator else text
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米)?", scan)
    if not match:
        return None
    value = float(match.group(1))
    unit = (match.group(2) or "mm").lower()
    if unit in ("cm", "厘米"):
        value *= 10.0
    return value


#: Schema handed to the LLM fallback, so its answer is an operation list and nothing else.
LLM_REVISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string"},
                    "designator": {"type": "string"},
                    "delta_mm": {"type": "number"},
                    "text": {"type": "string"},
                    "colour": {"type": "string"},
                    "margin_mm": {"type": "number"},
                    "corner": {"type": "string"},
                },
                "required": ["op"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["operations"],
    "additionalProperties": False,
}


def _translate_with_llm(text: str, *, adapter: Any, plan: RevisionPlan) -> list[PanelRevisionOp]:
    """Ask the adapter to translate an instruction the rules could not read.

    The answer is *validated*: unknown operation kinds and unknown designators are rejected
    with a note rather than applied, so a model cannot invent a geometry edit.
    """
    system = (
        "You translate panel-revision instructions into a JSON operation list. "
        "Allowed ops: " + ", ".join(PanelRevisionOp.KINDS) + ". "
        "Return only the schema-constrained JSON."
    )
    try:
        response = adapter.complete(system, text, response_schema=LLM_REVISION_SCHEMA)
    except Exception as exc:  # noqa: BLE001 - surfaced as an unsupported instruction
        plan.notes.append(f"LLM translation failed: {exc}")
        return []
    payload = getattr(response, "content", response)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            plan.notes.append("LLM translation was not valid JSON")
            return []
    if not isinstance(payload, Mapping):
        plan.notes.append("LLM translation was not an object")
        return []
    operations: list[PanelRevisionOp] = []
    for entry in payload.get("operations") or []:
        if not isinstance(entry, Mapping):
            continue
        kind = str(entry.get("op") or "").strip()
        if kind not in PanelRevisionOp.KINDS:
            plan.notes.append(f"ignored unsupported operation {kind!r} from the model")
            continue
        operations.append(
            PanelRevisionOp(
                op=kind,
                designator=str(entry.get("designator") or "").upper(),
                delta_mm=float(entry.get("delta_mm") or 0.0),
                text=str(entry.get("text") or ""),
                colour=str(entry.get("colour") or ""),
                margin_mm=(
                    float(entry["margin_mm"]) if entry.get("margin_mm") is not None else None
                ),
                corner=str(entry.get("corner") or ""),
            )
        )
    return operations


# ---------------------------------------------------------------------------
# Applying
# ---------------------------------------------------------------------------


def apply_revisions(
    board: MotherboardSpec,
    classification: ClassificationResult,
    plan: RevisionPlan,
    *,
    base_margin_mm: float,
    base_title: str | None = None,
    base_colour: str = "black",
) -> PanelLayout:
    """Apply ``plan`` to a freshly derived layout and return the revised one.

    The layout is rebuilt from the *board facts* rather than patched in place, so the output is
    the same as a build with the requested options: nothing the instruction did not mention can
    drift.  Operations that need to change the openings (resizing, removing) adjust the
    classification's openings first, then the layout is built once from the adjusted inputs.

    ``set_margin`` is honoured here rather than only by the caller: a plan applied directly (as
    the tests and any programmatic user do) must behave exactly like one applied through the CLI,
    otherwise the same instruction would produce two different panels depending on the entry
    point.
    """
    adjusted = _apply_opening_operations(board, classification, plan)
    margin = _plan_margin(plan, default=base_margin_mm)
    layout = build_panel_layout(
        board,
        adjusted,
        margin_mm=margin,
        silk_title=base_title,
    )
    _apply_title_operations(layout, plan)
    _apply_move_title_operations(layout, plan)
    return layout


def _plan_margin(plan: RevisionPlan, *, default: float) -> float:
    """The margin the plan asks for, or ``default`` when it does not mention one."""
    for operation in plan.operations:
        if operation.op == "set_margin" and operation.margin_mm is not None:
            return max(operation.margin_mm, 0.0)
    return default


def _apply_opening_operations(
    board: MotherboardSpec, classification: ClassificationResult, plan: RevisionPlan
) -> ClassificationResult:
    """Resize or remove openings before the layout is derived."""
    warnings = list(classification.warnings)
    removed: set[str] = set()
    resized: dict[str, float] = {}
    for operation in plan.operations:
        if operation.op == "remove_opening":
            if board.component(operation.designator) is None:
                raise RevisionError(
                    f"cannot remove {operation.designator!r}: there is no such component on the "
                    f"board"
                )
            removed.add(operation.designator)
        elif operation.op == "resize_opening":
            if board.component(operation.designator) is None:
                raise RevisionError(
                    f"cannot resize {operation.designator!r}: there is no such component on the "
                    f"board"
                )
            resized[operation.designator] = resized.get(operation.designator, 0.0) + operation.delta_mm

    if not removed and not resized:
        return classification

    openings = []
    for opening in classification.openings:
        if opening.designator in removed:
            warnings.append(f"{opening.designator}: opening removed by a revision")
            continue
        delta = resized.get(opening.designator)
        if delta:
            # Keep the original reference: assigning the shrink result straight back would leave
            # ``opening`` as ``None`` on the guarded path, and the except branch would then both
            # warn "left unchanged" and skip the append -- silently *removing* the opening.
            resized_opening = _resized_opening(opening, delta)
            if resized_opening is None:
                warnings.append(
                    f"{opening.designator}: opening cannot shrink by {abs(delta):.2f} mm without "
                    f"collapsing; it was left unchanged"
                )
            else:
                opening = resized_opening
        openings.append(opening)
    return ClassificationResult(
        openings=openings,
        covered=list(classification.covered),
        standoff_length_mm=classification.standoff_length_mm,
        tallest_component=classification.tallest_component,
        warnings=warnings,
        metadata=dict(classification.metadata),
    )


def _resized_opening(opening: Any, delta_mm: float) -> Any | None:
    """The same opening grown or shrunk by ``delta_mm``, or ``None`` if it would vanish.

    The delta is applied to the **opening's own size**, not to the clearance-adjusted outer size:
    the clearance is a manufacturing allowance that must survive the edit, so "enlarge CN1 by
    0.2 mm" has to move the outer opening by exactly 0.2 mm.

    A round opening carries its size in ``diameter_mm`` and leaves ``width_mm``/``height_mm`` at
    zero, so the collapse guard has to look at the field that actually describes the shape —
    checking the rectangular fields alone would declare every circular opening unshrinkable.
    """
    from dataclasses import replace

    if opening.diameter_mm:
        new_diameter = opening.diameter_mm + delta_mm
        if new_diameter <= 0.2:
            return None
        return replace(opening, diameter_mm=new_diameter)

    width = opening.width_mm + delta_mm
    height = opening.height_mm + delta_mm
    if width <= 0.2 or height <= 0.2:
        return None
    return replace(opening, width_mm=width, height_mm=height)


def _apply_title_operations(layout: PanelLayout, plan: RevisionPlan) -> None:
    """Rewrite the title text, re-running the collision solver for the new string."""
    text = next(
        (operation.text for operation in plan.operations if operation.op == "set_title"), ""
    )
    if not text:
        return
    _replace_title(layout, text)


def _apply_move_title_operations(layout: PanelLayout, plan: RevisionPlan) -> None:
    """Move the title to a named corner/edge, keeping it clear of holes, the edge and other labels.

    The other silkscreen strings (``SPACER 8.0mm``, part designators) are registered with the
    placer exactly as :func:`_replace_title` does.  Without that the title could be moved onto a
    label that is already painted -- moving to ``bottom-right`` historically collided with the
    spacer note, which lives in that corner.
    """
    corner = next(
        (operation.corner for operation in plan.operations if operation.op == "move_title"), ""
    )
    if not corner:
        return
    from .generator import _SilkPlacer, _silk_obstacles, silk_text_box

    title = next((item for item in layout.silkscreen if item.label == "title"), None)
    if title is None:
        return
    placer = _SilkPlacer(layout.outline, _silk_obstacles(layout.cutouts, layout.pilots))
    _register_other_silk(placer, layout, exclude=title)
    for candidate in _corner_candidates(layout, title.text, corner):
        box = silk_text_box(candidate, title.text)
        if placer.free(box):
            title.center = candidate
            title.bbox = box
            return
    layout.warnings.append(
        f"title could not be moved to {corner!r} without a collision; left in place"
    )


def _register_other_silk(
    placer: Any, layout: PanelLayout, *, exclude: PanelFeature
) -> None:
    """Reserve every already-placed silkscreen string other than ``exclude``."""
    for other in layout.silkscreen:
        if other is exclude or not other.text:
            continue
        if other.bbox is not None and other.center is not None:
            # Reserve the recorded cell as-is: it is the box the generator actually checked, which
            # is more faithful than re-deriving it from the anchor.
            placer.reserve(other.bbox, label=other.label)
        elif other.center is not None:
            placer.take(other.center, other.text, label=other.label)


def _corner_candidates(
    layout: PanelLayout, text: str, corner: str
) -> list[tuple[float, float]]:
    """Anchors for each named corner/edge, inset from the panel edge and the corner holes."""
    from .generator import (
        PILOT_HOLE_MM,
        PILOT_INSET_MM,
        SILK_EDGE_CLEARANCE_MM,
        SILK_HEIGHT_SAFETY_MM,
        SILK_WIDTH_SAFETY_MM,
    )

    width, height = silk_text_extent(text)
    minx, miny, maxx, maxy = layout.outline.bounds
    hole_clear = PILOT_HOLE_MM / 2.0 + SILK_EDGE_CLEARANCE_MM
    inset_x = PILOT_INSET_MM + hole_clear + SILK_WIDTH_SAFETY_MM
    bottom = miny + SILK_EDGE_CLEARANCE_MM + SILK_HEIGHT_SAFETY_MM
    top = maxy - SILK_EDGE_CLEARANCE_MM - SILK_HEIGHT_SAFETY_MM - height
    centre_x = (minx + maxx) / 2.0 - width / 2.0
    left = minx + inset_x
    right = maxx - inset_x - width
    return {
        "top-left": [(left, top)],
        "top-right": [(right, top)],
        "bottom-left": [(left, bottom)],
        "bottom-right": [(right, bottom)],
        "top-centre": [(centre_x, top)],
        "bottom-centre": [(centre_x, bottom)],
        "centre": [(centre_x, (miny + maxy) / 2.0 - height / 2.0)],
    }.get(corner, [])


def _replace_title(layout: PanelLayout, text: str) -> None:
    """Put ``text`` where the title was, or at the first spot that clears every opening."""
    from .generator import (
        _SilkPlacer,
        _place_with_candidates,
        _silk_obstacles,
        _title_candidates,
        silk_text_box,
    )

    title = next((item for item in layout.silkscreen if item.label == "title"), None)
    if title is None:
        title = PanelFeature(kind="silk", label="title", text=text)
        layout.silkscreen.append(title)
    placer = _SilkPlacer(layout.outline, _silk_obstacles(layout.cutouts, layout.pilots))
    for other in layout.silkscreen:
        if other is title or other.bbox is None:
            continue
        placer.take(other.center or (0.0, 0.0), other.text, label=other.label)
    title.text = text
    anchor, box, warning = _place_with_candidates(
        placer, _title_candidates(layout.outline, text), text=text, label="title"
    )
    title.center = anchor
    title.bbox = box
    if warning:
        layout.warnings.append(f"silkscreen title {text!r}: {warning}")
    del silk_text_box


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def revision_report(plan: RevisionPlan, layout: PanelLayout, *, colour: str) -> dict[str, Any]:
    """The serialisable summary a revised build writes beside its report."""
    return {
        "instruction": plan.instruction,
        "operations": [operation.to_dict() for operation in plan.operations],
        "colour": colour,
        "panel": layout.to_dict(),
        "notes": list(plan.notes),
        "warnings": list(layout.warnings),
    }


# ---------------------------------------------------------------------------
# End-to-end entry point
# ---------------------------------------------------------------------------


def revise_from_report(
    report_path: str | Path,
    out_dir: str | Path,
    *,
    instruction: str,
    colour: str | None = None,
    adapter: Any | None = None,
    project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
    friendly_name: str | None = None,
) -> dict[str, Any]:
    """Re-run a build from a previous ``report.json`` with ``instruction`` applied.

    The previous report supplies the board path and the options that were shipped (margin,
    title, colour), so a revision inherits everything the instruction does not override.
    """
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    # Parse the instruction first: an unreadable instruction is the user's input error, and it
    # should be reported as such rather than surfacing as a KeyError from a report field.
    plan = parse_instruction(instruction, adapter=adapter)

    board_path = report["board"]["project"]
    previous_margin = _previous_margin(report)
    previous_title = _previous_title(report)
    previous_colour = colour or report.get("images", {}).get("colour", "black")

    board = extract_motherboard(board_path)
    classification = classify_interactive_parts(board)

    target_colour = previous_colour
    for operation in plan.operations:
        if operation.op == "set_colour":
            target_colour = operation.colour

    layout = apply_revisions(
        board,
        classification,
        plan,
        base_margin_mm=previous_margin,
        base_title=previous_title,
        base_colour=previous_colour,
    )

    from .cli import build_revised

    # Revisions get their own project: reusing the shipped project's name would overwrite the
    # delivered panel in the user's project root, so a revision of `fr4-panel-555` becomes
    # `fr4-panel-555-rev` and both versions stay openable.  The name is derived from the previous
    # project rather than randomised, so re-running the same revision replaces its own output.
    # An explicit ``--name`` still wins, because the caller may want a specific folder.
    if friendly_name:
        resolved_name = friendly_name
    else:
        previous_project = str(report.get("project", {}).get("project_path") or "")
        resolved_name = f"{Path(previous_project).name}-rev" if previous_project else None

    return build_revised(
        board,
        layout.classification,
        layout,
        Path(out_dir),
        colour=target_colour,
        instruction=instruction,
        plan=plan,
        project_root=project_root,
        friendly_name=resolved_name,
    )


def _previous_margin(report: Mapping[str, Any]) -> float:
    """Recover the margin the previous build used, from the panel and board extents."""
    board_width = float(report["board"]["width_mm"])
    panel_width = float(report["panel"]["width_mm"])
    return max((panel_width - board_width) / 2.0, 0.0)


def _previous_title(report: Mapping[str, Any]) -> str:
    """Recover the title string the previous build wrote."""
    for item in report["panel"]["silkscreen"]:
        if item.get("label") == "title":
            return str(item.get("text") or "")
    return ""