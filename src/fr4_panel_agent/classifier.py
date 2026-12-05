"""Decide which motherboard parts are *interactive* and what opening each one needs.

A front panel is not a copy of the board: it exposes the parts a user touches (buttons,
switches, connectors, LEDs, screens, trimmers) and covers everything else.  This module
turns a :class:`~fr4_panel_agent.extractor.MotherboardSpec` into a list of
:class:`PanelOpening` specs, each with the opening geometry class, its tolerance and the
mechanical reason for it.

Classification is **rule-based and deterministic** on purpose: a panel is a mechanical part
whose openings must be reproducible, and a rule set that can be read and reviewed beats a
model that might vary between runs.  An optional LLM hook exists for the parts the rules
cannot place with confidence, but it is *additive* — the deterministic result is always
computed first and an LLM answer can only fill a gap the rules left empty, never override
them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from .extractor import BoardComponent, MotherboardSpec

__all__ = [
    "OpeningKind",
    "Tolerance",
    "PanelOpening",
    "ClassificationResult",
    "classify_interactive_parts",
    "SUGGESTED_STANDOFF_LENGTH_MM",
]


class OpeningKind(str, Enum):
    """The kinds of cutout a panel can carry, named by how they are routed."""

    ROUND_HOLE = "round_hole"          # LED light pipe, indicator, round button shaft
    ROUNDED_SLOT = "rounded_slot"      # connector opening, screen window, square button
    PILOT_HOLE = "pilot_hole"          # panel-to-board fastener, always a drill
    KEEP_OUT = "keep_out"              # no opening: the part must sit under the panel


@dataclass(frozen=True)
class Tolerance:
    """Opening clearance, in mm, expressed as what it is for."""

    #: Extra size added to the part so it does not bind when assembled.
    clearance_mm: float
    #: Minimum routed inner fillet; below JLC's 0.4 mm a round bit cannot cut the corner.
    corner_radius_mm: float = 0.6
    #: Minimum routable passage; narrower than this and the slot must be widened.
    min_slot_width_mm: float = 0.8

    @property
    def is_routable(self) -> bool:
        return (
            self.corner_radius_mm >= 0.4 - 1e-9
            and self.min_slot_width_mm >= 0.8 - 1e-9
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "clearance_mm": round(self.clearance_mm, 4),
            "corner_radius_mm": round(self.corner_radius_mm, 4),
            "min_slot_width_mm": round(self.min_slot_width_mm, 4),
            "routable": self.is_routable,
        }


#: Sensible default clearances per opening kind, from common enclosure practice.
DEFAULT_TOLERANCES: dict[OpeningKind, Tolerance] = {
    OpeningKind.ROUND_HOLE: Tolerance(clearance_mm=0.30, corner_radius_mm=0.6),
    OpeningKind.ROUNDED_SLOT: Tolerance(clearance_mm=0.40, corner_radius_mm=0.8),
    OpeningKind.PILOT_HOLE: Tolerance(clearance_mm=0.20, corner_radius_mm=0.6),
}

#: Copper standoff lengths that JLC stocks, in mm.  The estimator snaps up to one of these
#: so the suggested part is orderable rather than a made-up number.
SUGGESTED_STANDOFF_LENGTH_MM: tuple[float, ...] = (5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0)

#: Assumed component heights (mm) when the project does not declare them.  A panel rests on
#: standoffs whose length must clear the tallest part on the *top* side.
DEFAULT_HEIGHT_MM: dict[str, float] = {
    "led": 3.5,
    "button": 5.0,
    "switch": 6.0,
    "trimmer": 5.0,
    "connector": 6.0,
    "usb": 3.2,
    "ic": 2.0,
    "passive": 0.6,
    "other": 3.0,
}


@dataclass
class PanelOpening:
    """One opening the panel must carry, in **board millimetres**."""

    designator: str
    kind: OpeningKind
    role: str                       # human-facing role: "led", "button", "connector", ...
    x: float
    y: float
    width_mm: float = 0.0           # X span of the opening at the part
    height_mm: float = 0.0          # Y span
    diameter_mm: float = 0.0        # for ROUND_HOLE / PILOT_HOLE
    rotation_deg: float = 0.0
    tolerance: Tolerance = field(default_factory=lambda: DEFAULT_TOLERANCES[OpeningKind.ROUNDED_SLOT])
    footprint: str = ""
    clearance_height_mm: float = 0.0
    reason: str = ""
    source: str = "rules"           # "rules" | "llm"
    confidence: float = 1.0
    notes: list[str] = field(default_factory=list)

    @property
    def is_cutout(self) -> bool:
        return self.kind is not OpeningKind.KEEP_OUT

    @property
    def outer_width_mm(self) -> float:
        """Width after clearance is applied."""
        base = self.diameter_mm if self.kind in {OpeningKind.ROUND_HOLE, OpeningKind.PILOT_HOLE} else self.width_mm
        return max(base + self.tolerance.clearance_mm, self.tolerance.min_slot_width_mm)

    @property
    def outer_height_mm(self) -> float:
        base = self.diameter_mm if self.kind in {OpeningKind.ROUND_HOLE, OpeningKind.PILOT_HOLE} else self.height_mm
        return max(base + self.tolerance.clearance_mm, self.tolerance.min_slot_width_mm)

    def to_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator,
            "kind": self.kind.value,
            "role": self.role,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "width_mm": round(self.width_mm, 4),
            "height_mm": round(self.height_mm, 4),
            "diameter_mm": round(self.diameter_mm, 4),
            "outer_width_mm": round(self.outer_width_mm, 4),
            "outer_height_mm": round(self.outer_height_mm, 4),
            "rotation_deg": round(self.rotation_deg, 3),
            "tolerance": self.tolerance.to_dict(),
            "footprint": self.footprint,
            "clearance_height_mm": round(self.clearance_height_mm, 4),
            "reason": self.reason,
            "source": self.source,
            "confidence": round(self.confidence, 3),
            "notes": list(self.notes),
        }


@dataclass
class ClassificationResult:
    """What the board's parts are, and what the panel should do about them."""

    openings: list[PanelOpening] = field(default_factory=list)
    covered: list[PanelOpening] = field(default_factory=list)
    standoff_length_mm: float = 0.0
    tallest_component: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def cutouts(self) -> list[PanelOpening]:
        return [opening for opening in self.openings if opening.is_cutout]

    def by_kind(self, kind: OpeningKind) -> list[PanelOpening]:
        return [opening for opening in self.openings if opening.kind is kind]

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for opening in self.cutouts():
            counts[opening.kind.value] = counts.get(opening.kind.value, 0) + 1
        detail = ", ".join(f"{name} x{count}" for name, count in sorted(counts.items()))
        return (
            f"{len(self.cutouts())} cutout(s)"
            + (f" ({detail})" if detail else "")
            + f", {len(self.covered)} covered part(s), standoff {self.standoff_length_mm:.1f} mm"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "openings": [opening.to_dict() for opening in self.openings],
            "covered": [opening.to_dict() for opening in self.covered],
            "standoff_length_mm": round(self.standoff_length_mm, 3),
            "tallest_component": self.tallest_component,
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

#: Footprint tokens that are **unambiguous about the part class** and must therefore beat the
#: designator prefix.  A ``LED0805`` footprint is an LED no matter which letter the designer
#: used for the reference (the 555 board calls its LEDs ``D2``/``D3``), and ``RES-ADJ`` /
#: ``3296`` is a trimmer even though its reference starts with ``R``.
_AUTHORITATIVE_FOOTPRINT_ROLES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("led", re.compile(r"(?:^|[-_])(?:LED\d|WS2812|SK6812)", re.I), DEFAULT_HEIGHT_MM["led"]),
    ("trimmer", re.compile(r"(?:RES-ADJ|3296\d|TRIM|POT)", re.I), DEFAULT_HEIGHT_MM["trimmer"]),
    ("usb", re.compile(r"(?:TYPE-?C|USB|MICROUSB|MINIUSB)", re.I), DEFAULT_HEIGHT_MM["usb"]),
    ("button", re.compile(r"(?:^|[-_])TACT|(?:^|[-_])PUSH", re.I), DEFAULT_HEIGHT_MM["button"]),
    ("screen", re.compile(r"(?:^|[-_])(?:LCD|OLED|TFT|DISPLAY|SCREEN)", re.I), 5.0),
    # ``CONN-TH_*`` / ``HDR-TH_*`` are unambiguous connector packages even when the
    # designer gave the part a ``U`` reference (a DC barrel jack is often ``U1``).
    ("connector", re.compile(r"(?:^|[-_])(?:CONN|HDR)-|DC-IN", re.I), DEFAULT_HEIGHT_MM["connector"]),
)

#: The **designator prefix** is the designer's statement of what a part is, so it is
#: consulted for the roles a footprint cannot settle.  This ordering matters: the package
#: name ``SMA_L4.3-W2.6-LS5.0-RD`` is an RF-connector footprint that a diode can also use
#: (``D1`` on the 555 board is a 1N4148 in an SMA package), and matching the footprint token
#: alone would cut a connector opening for a diode.
_DESIGNATOR_ROLES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("led", re.compile(r"^LED\d*$", re.I), DEFAULT_HEIGHT_MM["led"]),
    ("button", re.compile(r"^(?:SW|BTN|KEY)\d*$", re.I), DEFAULT_HEIGHT_MM["button"]),
    ("connector", re.compile(r"^(?:CN|J|DC|USB|CONN)\d*$", re.I), DEFAULT_HEIGHT_MM["connector"]),
    ("trimmer", re.compile(r"^(?:RV|VR|RP|W)\d+$", re.I), DEFAULT_HEIGHT_MM["trimmer"]),
    ("screen", re.compile(r"^(?:LCD|OLED|DISP|LCM)\d*$", re.I), 5.0),
    ("ic", re.compile(r"^(?:U|IC)\d+$", re.I), DEFAULT_HEIGHT_MM["ic"]),
    ("transistor", re.compile(r"^(?:Q|T)\d+$", re.I), DEFAULT_HEIGHT_MM["ic"]),
    ("diode", re.compile(r"^(?:D|ZD|CR)\d+$", re.I), 2.5),
    ("passive", re.compile(r"^(?:R|C|L|FB|RN)\d+$", re.I), DEFAULT_HEIGHT_MM["passive"]),
)

#: Remaining footprint/device tokens, used only when neither the authoritative footprints
#: nor the designator prefix settled the part.
_ROLE_RULES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("connector", re.compile(r"(?:^|[-_])(?:CONN|HDR|PH|XH|ZH|GH|BNC|DC-IN|DB\d)(?:[-_]|$|\d)", re.I), DEFAULT_HEIGHT_MM["connector"]),
    ("ic", re.compile(r"(?:^|[-_])(?:DIP|SOIC|SOP|ESOP|QFN|BGA|SOT|TSSOP|PDIP)", re.I), DEFAULT_HEIGHT_MM["ic"]),
    ("switch", re.compile(r"(?:^|[-_])(?:SWITCH|TOGGLE|SLIDE|ROCKER|DIP)(?:\d|[-_]|$)", re.I), DEFAULT_HEIGHT_MM["switch"]),
    ("diode", re.compile(r"(?:^|[-_])SMA|(?:^|[-_])SMB|(?:^|[-_])SOD", re.I), 2.5),
)

_PASSIVE_RE = re.compile(r"^(?:R|C|L|FB|D|Q)\d", re.I)


def _component_role(component: BoardComponent) -> tuple[str, float]:
    """``(role, assumed_height_mm)`` for a component.

    Resolution order, strongest evidence first:

    1. a footprint name that cannot mean anything else (``LED0805``, ``RES-ADJ-TH_3296W``);
    2. the designator prefix, which is the designer's declaration of part class;
    3. a generic footprint token;
    4. a passive reference letter.
    """
    designator = component.designator or ""
    footprint = component.footprint or ""
    for role, pattern, height in _AUTHORITATIVE_FOOTPRINT_ROLES:
        if pattern.search(footprint):
            return role, height
    for role, pattern, height in _DESIGNATOR_ROLES:
        if pattern.match(designator):
            return role, height
    for role, pattern, height in _ROLE_RULES:
        if pattern.search(footprint):
            return role, height
    if _PASSIVE_RE.match(designator):
        return "passive", DEFAULT_HEIGHT_MM["passive"]
    return "other", DEFAULT_HEIGHT_MM["other"]


_LED_RE = re.compile(r"(?:^|[-_])LED(?:\d|[-_]|$)", re.I)
_BUTTON_RE = re.compile(r"(?:^|[-_])(?:SW|BTN|BUTTON|TACT)(?:\d|[-_]$)", re.I)


def _opening_for_led(component: BoardComponent, tolerance: Tolerance) -> PanelOpening:
    """An LED gets a light-pipe hole sized from its own pad span (never from a guess)."""
    width, height = component.span_mm
    body = max(width, height, 1.0)
    diameter = round(max(body, 1.6), 2)
    return PanelOpening(
        designator=component.designator,
        kind=OpeningKind.ROUND_HOLE,
        role="led",
        x=component.x,
        y=component.y,
        diameter_mm=diameter,
        tolerance=tolerance,
        footprint=component.footprint,
        reason=f"indicator LED: {diameter} mm light-pipe bore from its {body:.2f} mm pad span",
        confidence=0.95,
    )


def _opening_for_connector(component: BoardComponent, tolerance: Tolerance) -> PanelOpening:
    """A connector gets a rounded slot around its own pad span, plus clearance."""
    width, height = component.span_mm
    # A connector's pads are one row deep; the body extends beyond them.  Widen along the
    # pad row by a body allowance so the shell, not just the pins, passes through.
    body_allowance = 2.0
    if width >= height:
        slot_w, slot_h = width + body_allowance, max(height, 4.0) + body_allowance
    else:
        slot_w, slot_h = max(width, 4.0) + body_allowance, height + body_allowance
    return PanelOpening(
        designator=component.designator,
        kind=OpeningKind.ROUNDED_SLOT,
        role="connector",
        x=component.x,
        y=component.y,
        width_mm=round(slot_w, 2),
        height_mm=round(slot_h, 2),
        rotation_deg=component.rotation_deg,
        tolerance=tolerance,
        footprint=component.footprint,
        reason=(
            f"connector: {slot_w:.1f} x {slot_h:.1f} mm rounded slot "
            f"(pad row {width:.1f} x {height:.1f} mm + {body_allowance:.0f} mm body allowance)"
        ),
        confidence=0.9,
    )


def _opening_for_button(component: BoardComponent, tolerance: Tolerance) -> PanelOpening:
    width, height = component.span_mm
    body = max(width, height, 3.0)
    return PanelOpening(
        designator=component.designator,
        kind=OpeningKind.ROUND_HOLE,
        role="button",
        x=component.x,
        y=component.y,
        diameter_mm=round(body, 2),
        tolerance=tolerance,
        footprint=component.footprint,
        reason=f"push button: {body:.2f} mm actuator bore",
        confidence=0.9,
    )


def _opening_for_trimmer(component: BoardComponent, tolerance: Tolerance) -> PanelOpening:
    width, height = component.span_mm
    return PanelOpening(
        designator=component.designator,
        kind=OpeningKind.ROUNDED_SLOT,
        role="trimmer",
        x=component.x,
        y=component.y,
        width_mm=round(max(width, 3.0) + 1.0, 2),
        height_mm=round(max(height, 3.0) + 1.0, 2),
        rotation_deg=component.rotation_deg,
        tolerance=tolerance,
        footprint=component.footprint,
        reason="trimmer: adjustment window (screwdriver access)",
        confidence=0.75,
    )


_OPENING_BUILDERS: dict[str, Callable[[BoardComponent, Tolerance], PanelOpening]] = {
    "led": _opening_for_led,
    "button": _opening_for_button,
    "connector": _opening_for_connector,
    "usb": _opening_for_connector,
    "trimmer": _opening_for_trimmer,
}


def _covered_opening(component: BoardComponent, role: str, height: float) -> PanelOpening:
    width, height_span = component.span_mm
    return PanelOpening(
        designator=component.designator,
        kind=OpeningKind.KEEP_OUT,
        role=role,
        x=component.x,
        y=component.y,
        width_mm=round(width, 3),
        height_mm=round(height_span, 3),
        rotation_deg=component.rotation_deg,
        footprint=component.footprint,
        clearance_height_mm=height,
        reason=f"{role}: stays behind the panel (no opening)",
        confidence=1.0,
    )


def _standoff_length(tallest_mm: float) -> float:
    """Smallest stocked standoff that clears ``tallest_mm`` with a little headroom.

    If the tallest part exceeds every stocked length, the answer is the *required* length
    rounded up rather than the largest stocked one: silently returning a standoff that does
    not clear the part would produce a panel that cannot be assembled.
    """
    required = tallest_mm + 1.0
    for length in SUGGESTED_STANDOFF_LENGTH_MM:
        if length >= required:
            return length
    return float(math.ceil(required))


def classify_interactive_parts(
    spec: MotherboardSpec,
    *,
    llm: Callable[[Sequence[BoardComponent], MotherboardSpec], Mapping[str, str]] | None = None,
    include_bottom: bool = False,
) -> ClassificationResult:
    """Classify every part of the board and decide the panel's openings.

    Parts on the **top** side are the ones a front panel interacts with: an opening exists
    to expose a part pressing against the panel's front, so a bottom-side part cannot use
    one.  Bottom parts are still accounted for in the standoff calculation only if
    ``include_bottom`` is set (they would clash with a back cover, not the front panel).

    ``llm`` is an optional advisory hook.  It is asked about every part that received an
    opening; its answer is recorded on the opening (as agreement or disagreement) and in the
    report's warnings, but it never changes the class or geometry.  The deterministic result
    is computed first and is what gets manufactured.
    """
    warnings: list[str] = []
    cutouts: list[PanelOpening] = []
    covered: list[PanelOpening] = []
    tallest_mm = 0.0
    tallest_name = ""

    for component in spec.components:
        if not component.is_top and not include_bottom:
            continue
        role, height = _component_role(component)
        if component.is_top and height > tallest_mm:
            tallest_mm = height
            tallest_name = component.designator

        builder = _OPENING_BUILDERS.get(role)
        if builder is None:
            covered.append(_covered_opening(component, role, height))
            continue
        opening = builder(component, DEFAULT_TOLERANCES[
            OpeningKind.ROUND_HOLE if role in {"led", "button"} else OpeningKind.ROUNDED_SLOT
        ])
        opening.clearance_height_mm = height
        cutouts.append(opening)

    # Optional LLM advisory pass.  It runs over every part that received an opening (not
    # only low-confidence ones) because the point of the hook is to be *reviewable*: its
    # answer is always recorded, and a disagreement with the rules is surfaced in the report.
    # It never changes an opening's geometry or class — the deterministic result is what gets
    # drawn, so a model outage or a bad answer cannot corrupt a manufacturable part.
    if llm is not None and cutouts:
        focus_designators = {opening.designator for opening in cutouts}
        focus = [component for component in spec.components if component.designator in focus_designators]
        try:
            answer = llm(focus, spec)
        except Exception as exc:  # noqa: BLE001 - advisory only, never fatal
            warnings.append(f"LLM classifier failed, keeping rule result: {exc}")
            answer = {}
        if answer:
            recorded = 0
            for opening in cutouts:
                suggested = str(answer.get(opening.designator) or "").strip().lower()
                if not suggested:
                    continue
                opening.source = "rules+llm"
                if suggested in {kind.value for kind in OpeningKind}:
                    if suggested == opening.kind.value:
                        opening.notes.append(f"LLM agreed with {suggested}")
                    else:
                        opening.notes.append(
                            f"LLM suggested {suggested}; rules kept {opening.kind.value}"
                        )
                else:
                    opening.notes.append(f"LLM answer {suggested!r} is not a known opening kind")
                recorded += 1
            if recorded:
                warnings.append(
                    f"LLM advisory recorded for {recorded} opening(s); the deterministic rule "
                    "result was not overridden"
                )

    if not cutouts:
        warnings.append(
            "no interactive component was found on the top side; the panel would be a plain plate"
        )

    # Mounting: the board has no NPTH mounting holes on these projects, so the panel is
    # positioned by its own pilot holes at the board's corners and the standoff length.
    standoff = _standoff_length(tallest_mm)
    if tallest_mm > 0:
        warnings.append(
            f"tallest top-side part is {tallest_name} at an assumed {tallest_mm:.1f} mm; "
            f"suggested standoff {standoff:.1f} mm"
        )

    return ClassificationResult(
        openings=cutouts,
        covered=covered,
        standoff_length_mm=standoff,
        tallest_component=tallest_name,
        warnings=warnings,
        metadata={
            "rule_count": len(_ROLE_RULES),
            "top_components": len(spec.top_components()),
            "bottom_components": len(spec.components) - len(spec.top_components()),
            "include_bottom": include_bottom,
            "tallest_assumed_height_mm": tallest_mm,
        },
    )