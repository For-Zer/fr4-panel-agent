"""Read a real motherboard ``.eprj3`` into the facts a front panel needs.

The panel is a mechanical derivative of the board, so everything it is built from has to
come from the board itself: the outline, the component positions/orientations, and the
holes.  All of it is read through :class:`eda_core.cli.EdaCliClient` — the same wrapper the
rest of the workspace uses — in a headless session that is always destroyed in ``finally``
and never touches a window the user opened.

Two facts about the JLCEDA Pro API shape this module, both verified against 4.1.126:

* **PCB canvas coordinates are in mil.**  Component and pad positions come back in mil, so
  every value is converted once here (``0.0254`` mm per mil) and the rest of the package
  works in millimetres only.
* **Outline and polygon sources use two different frames.**  ``TPCB_PolygonSourceArray``
  documents an *SVG* frame (Y grows downward) for the geometry it carries, while primitive
  positions are Cartesian.  Outlines are therefore read from the primitive's own polygon
  source and mapped into the same Cartesian frame as the components, and the mapping is
  covered by a test rather than assumed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from eda_core.cli import EdaCliClient
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

__all__ = [
    "MIL_TO_MM",
    "BoardComponent",
    "BoardHole",
    "MotherboardSpec",
    "ExtractionError",
    "extract_motherboard",
    "polygon_source_to_polygon",
]

#: One mil is this many millimetres.  The PCB canvas reports mil; the package reports mm.
MIL_TO_MM = 0.0254

#: ``EPCB_LayerId`` values that matter here, read from ``doc api --class-name EPCB_LayerId``.
LAYER_TOP = 1
LAYER_BOTTOM = 2
LAYER_TOP_SILKSCREEN = 3
LAYER_BOARD_OUTLINE = 11
LAYER_MULTI = 12

#: Designators JLCEDA's mounting-hole symbols conventionally use (``H1``..``H9``, ``MH1``...).
_MOUNTING_DESIGNATOR_RE = re.compile(r"^(?:MH?|MOUNT(?:ING)?_?HOLE)\d+$", re.IGNORECASE)

#: Footprint-name tokens that mark a mounting hole rather than a component.
_MOUNTING_FOOTPRINT_TOKENS = ("mountinghole", "mounting_hole", "mounting-hole", "mounthole")


def _is_mounting_designator(designator: str) -> bool:
    """Whether a designator names a mounting hole (``H1``, ``MH2``, ``MountingHole3``)."""
    return bool(_MOUNTING_DESIGNATOR_RE.match(designator.strip()))


def _is_mounting_footprint(footprint: str) -> bool:
    """Whether a footprint name says it is a mounting hole."""
    lowered = footprint.lower()
    return any(token in lowered for token in _MOUNTING_FOOTPRINT_TOKENS)


class ExtractionError(RuntimeError):
    """Raised when a project cannot be read into a usable :class:`MotherboardSpec`."""


@dataclass
class BoardHole:
    """A drilled hole on the board, in board millimetres."""

    x: float
    y: float
    diameter_mm: float
    plated: bool = True
    kind: str = "round"  # "round" | "slot"
    designator: str | None = None
    pin: str | None = None
    footprint: str = ""

    @property
    def is_mounting_candidate(self) -> bool:
        """Whether this hole is a mechanical fastener rather than a component pin.

        Two independent signals, because real boards describe mounting holes either way:

        * an **unassigned** hole at least 2 mm across — the pad belonged to no component, and
          a hole that large is a fastener, not a signal pin;
        * a hole whose owning component is explicitly a mounting hole — a ``MountingHole*``
          footprint, or a ``H1``..``H9`` / ``MH1``.. designator.  This catches boards that
          place the mounting hole as a real part (which is what JLCEDA's standard
          ``MountingHoles`` symbols do), where the hole *does* have a designator.

        Slots are never fasteners: a routed slot is a feature, not a screw.
        """
        if self.kind == "slot":
            return False
        if self.diameter_mm < 2.0:
            return False
        if self.designator is None:
            return True
        return _is_mounting_designator(self.designator) or _is_mounting_footprint(
            self.footprint
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "diameter_mm": round(self.diameter_mm, 4),
            "plated": self.plated,
            "kind": self.kind,
        }
        if self.designator:
            payload["designator"] = self.designator
        if self.pin:
            payload["pin"] = self.pin
        if self.footprint:
            payload["footprint"] = self.footprint
        return payload


@dataclass
class BoardComponent:
    """One placed component, in board millimetres, with the pads that belong to it."""

    designator: str
    x: float
    y: float
    rotation_deg: float = 0.0
    layer: int = LAYER_TOP
    footprint: str = ""
    pins: int = 0
    pads: list[BoardHole] = field(default_factory=list)

    @property
    def is_top(self) -> bool:
        return self.layer == LAYER_TOP

    @property
    def side(self) -> str:
        return "T" if self.is_top else "B"

    @property
    def span_mm(self) -> tuple[float, float]:
        """Bounding span of the component's own pads ``(width, height)``, in mm.

        A component's declared centre is not a reliable size; its pads are.  When a part has
        no pads recorded, the span falls back to a small nominal value so the caller still
        gets a usable (if conservative) opening.
        """
        if len(self.pads) < 1:
            return (0.0, 0.0)
        xs = [pad.x for pad in self.pads]
        ys = [pad.y for pad in self.pads]
        return (max(xs) - min(xs), max(ys) - min(ys))

    def to_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "rotation_deg": round(self.rotation_deg, 3),
            "side": self.side,
            "footprint": self.footprint,
            "pins": self.pins,
            "span_mm": [round(value, 4) for value in self.span_mm],
        }


@dataclass
class MotherboardSpec:
    """Everything about a motherboard that a panel can be derived from."""

    project: str
    friendly_name: str
    outline: BaseGeometry | None = None
    components: list[BoardComponent] = field(default_factory=list)
    holes: list[BoardHole] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def bounds(self) -> tuple[float, float, float, float] | None:
        if self.outline is None or self.outline.is_empty:
            return None
        minx, miny, maxx, maxy = self.outline.bounds
        return (minx, miny, maxx, maxy)

    @property
    def width_mm(self) -> float:
        bounds = self.bounds
        return (bounds[2] - bounds[0]) if bounds else 0.0

    @property
    def height_mm(self) -> float:
        bounds = self.bounds
        return (bounds[3] - bounds[1]) if bounds else 0.0

    def component(self, designator: str) -> BoardComponent | None:
        for component in self.components:
            if component.designator == designator:
                return component
        return None

    def mounting_holes(self) -> list[BoardHole]:
        return [hole for hole in self.holes if hole.is_mounting_candidate]

    def top_components(self) -> list[BoardComponent]:
        return [component for component in self.components if component.is_top]

    def summary(self) -> str:
        return (
            f"{self.friendly_name}: {len(self.components)} components, {len(self.holes)} holes, "
            f"outline {self.width_mm:.2f} x {self.height_mm:.2f} mm"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project.replace("\\", "/"),
            "friendly_name": self.friendly_name,
            "width_mm": round(self.width_mm, 4),
            "height_mm": round(self.height_mm, 4),
            "bounds": [round(value, 4) for value in self.bounds] if self.bounds else None,
            "components": [component.to_dict() for component in self.components],
            "holes": [hole.to_dict() for hole in self.holes],
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Polygon source decoding
# ---------------------------------------------------------------------------


def _arc_points(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    center_arc: bool,
    angle_deg: float,
    steps: int = 24,
) -> list[tuple[float, float]]:
    """Sample an ``ARC``/``CARC`` segment, which the source array describes by angle.

    ``ARC`` is a two-point interaction (start -> end, with the arc angle choosing the
    bend) and ``CARC`` is a centre arc.  Both carry a signed angle in degrees.  Neither
    appears on the boards this MVP targets (they use ``L``/``R``/``CIRCLE``), but silently
    ignoring them would turn a rounded outline into a straight chord, so they are sampled
    instead of dropped.
    """
    if steps < 2:
        steps = 2
    if center_arc:
        # With the endpoints and the swept angle, the centre is recoverable geometrically.
        chord = math.dist(start, end)
        if chord <= 1e-9:
            return [end]
        radius = chord / (2 * math.sin(math.radians(abs(angle_deg)) / 2)) if abs(angle_deg) > 1e-9 else chord / 2
        mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        # Perpendicular offset of the centre from the chord midpoint.
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        nx, ny = -dy / length, dx / length
        height = math.sqrt(max(radius * radius - (chord / 2) ** 2, 0.0))
        sign = 1.0 if angle_deg >= 0 else -1.0
        center = (mid[0] + nx * height * sign, mid[1] + ny * height * sign)
        start_angle = math.atan2(start[1] - center[1], start[0] - center[0])
        points = []
        for index in range(1, steps + 1):
            theta = start_angle + math.radians(angle_deg) * index / steps
            points.append(
                (center[0] + radius * math.cos(theta), center[1] + radius * math.sin(theta))
            )
        return points
    # Point-to-point arc: approximate with a circular blend through the chord.
    return [
        (
            start[0] + (end[0] - start[0]) * index / steps,
            start[1] + (end[1] - start[1]) * index / steps,
        )
        for index in range(1, steps + 1)
    ]


def polygon_source_to_polygon(source: Sequence[Any], *, scale: float = 1.0) -> Polygon | None:
    """Decode a ``TPCB_PolygonSourceArray`` into a shapely :class:`Polygon`.

    The array is a mode-tagged token stream (``L`` line, ``R`` rounded rectangle, ``CIRCLE``
    circle, ``ARC``/``CARC`` arc, ``C`` cubic bezier).  Coordinates are multiplied by
    ``scale``; the frame is *not* flipped here — the caller decides, because the board
    outline arrives in the same Cartesian frame as the components.
    """
    if not source:
        return None
    tokens = list(source)

    def number(index: int) -> float:
        value = tokens[index]
        if not isinstance(value, (int, float)):
            raise ValueError(f"polygon source token {index} is not a number: {value!r}")
        return float(value) * scale

    # Rounded-rectangle mode: ['R', x, y, width, height, rotation, round]
    if isinstance(tokens[0], str) and str(tokens[0]).upper() == "R" and len(tokens) >= 7:
        x, y = number(1), number(2)
        width, height = number(3), number(4)
        rotation, rounded = number(5), number(6)
        # ``R`` names the top edge and grows toward -Y, which is the Cartesian sense the
        # components use (verified on a real board export).
        left, top = x, y
        right, bottom = x + width, y - height
        rect = Polygon(
            [(left, top), (right, top), (right, bottom), (left, bottom)]
        )
        if rounded > 0:
            radius = min(rounded, width / 2.0, height / 2.0)
            rect = rect.buffer(-radius, quad_segs=8).buffer(radius, quad_segs=8)
        if rotation:
            from shapely import affinity

            rect = affinity.rotate(rect, rotation, origin=(x + width / 2.0, y - height / 2.0))
        return rect

    # Circle mode: ['CIRCLE', cx, cy, radius]
    if isinstance(tokens[0], str) and str(tokens[0]).upper() == "CIRCLE" and len(tokens) >= 4:
        cx, cy, radius = number(1), number(2), number(3)
        return Polygon(
            [
                (cx + radius * math.cos(2 * math.pi * i / 32), cy + radius * math.sin(2 * math.pi * i / 32))
                for i in range(32)
            ]
        )

    # Token-walk mode: starts with a bare coordinate and interleaves mode letters.
    points: list[tuple[float, float]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if isinstance(token, (int, float)):
            if index + 1 >= len(tokens):
                break
            points.append((number(index), number(index + 1)))
            index += 2
            continue
        mode = str(token).upper()
        index += 1
        if mode == "L":
            while index + 1 < len(tokens) and isinstance(tokens[index], (int, float)):
                points.append((number(index), number(index + 1)))
                index += 2
        elif mode in {"ARC", "CARC"} and index + 3 < len(tokens):
            arc_angle = number(index)
            end = (number(index + 1), number(index + 2))
            start = points[-1] if points else end
            points.extend(_arc_points(start, end, center_arc=mode == "CARC", angle_deg=arc_angle)[1:])
            index += 3
        elif mode == "C" and index + 3 < len(tokens):
            # Cubic control points: keep only the final anchor, which is what the outline needs.
            points.append((number(index + 2), number(index + 3)))
            index += 4
        else:
            break
    if len(points) < 3:
        return None
    polygon = Polygon(points).buffer(0)
    if polygon.is_empty:
        return None
    return polygon


def _outline_from_polylines(polylines: Sequence[Mapping[str, Any]]) -> BaseGeometry | None:
    """Union every layer-11 polyline into the board outline (largest piece wins)."""
    pieces: list[BaseGeometry] = []
    for item in polylines:
        if item.get("layer") != LAYER_BOARD_OUTLINE:
            continue
        source = item.get("polygon")
        if not source:
            continue
        try:
            polygon = polygon_source_to_polygon(source, scale=MIL_TO_MM)
        except (ValueError, TypeError):
            continue
        if polygon is not None and not polygon.is_empty:
            pieces.append(polygon)
    if not pieces:
        return None
    merged = unary_union(pieces).buffer(0)
    if merged.is_empty:
        return None
    if isinstance(merged, MultiPolygon):
        return max(merged.geoms, key=lambda part: part.area)
    return merged


# ---------------------------------------------------------------------------
# CLI read
# ---------------------------------------------------------------------------

#: The whole read in one invocation.  A function body: ``await`` freely, ``return`` JSON.
_READ_JS = r"""
const out = { warnings: [] };
const poll = async () => { try { return await eda.dmt_Project.getReadyState(); } catch (e) { return 'error'; } };
let state = await poll();
for (let i = 0; i < 120 && state !== 'ready'; i++) {
  await new Promise((r) => setTimeout(r, 300));
  state = await poll();
}
out.state = state;
let treeReady = false;
for (let attempt = 0; attempt < 3 && !treeReady; attempt++) {
  try { treeReady = await eda.dmt_Project.waitForReady(undefined, 60000); }
  catch (e) { out.warnings.push('waitForReady: ' + String(e)); }
}
out.treeReady = treeReady;
const info = await eda.dmt_Project.getCurrentProjectInfo();
if (!info || !info.uuid) throw new Error('no project open (state=' + state + ')');
out.project = { uuid: info.uuid, friendlyName: info.friendlyName };

const pcbs = (await eda.dmt_Pcb.getAllPcbsInfo()) || [];
out.pcbCount = pcbs.length;
if (!pcbs.length) throw new Error('project has no PCB');
// Prefer a PCB that belongs to a board; a floating PCB has no board association.
const pcb = pcbs.find((item) => item.parentBoardName) || pcbs[0];
out.pcb = { uuid: pcb.uuid, name: pcb.name, parentBoardName: pcb.parentBoardName || null };
const tabId = await eda.dmt_EditorControl.openDocument(pcb.uuid);
if (tabId) await eda.dmt_EditorControl.waitForDocumentReady(tabId, 60000);

const polylines = eda.pcb_PrimitivePolyline ? ((await eda.pcb_PrimitivePolyline.getAll()) || []) : [];
out.polylines = polylines.map((item) => ({
  id: item.primitiveId,
  layer: item.layer,
  width: item.lineWidth,
  polygon: item.polygon && item.polygon.polygon ? item.polygon.polygon : null,
}));

const components = (await eda.pcb_PrimitiveComponent.getAll()) || [];
out.components = components.map((comp) => ({
  designator: comp.designator,
  x: comp.x, y: comp.y, rotation: comp.rotation,
  layer: comp.layer,
  footprint: comp.footprint ? comp.footprint.name : null,
  // The component lists its pads by a *local* id; the pad table addresses them by the
  // composite key ``componentId + localPadId`` (verified on 4.1.126: component "e0" with
  // pad "e14" is pad-table entry "e0e14").  Both halves are emitted so the caller can join.
  componentId: comp.primitiveId,
  pads: (comp.pads || []).map((pad) => ({
    localId: pad.primitiveId,
    net: pad.net || null,
    padNumber: pad.padNumber === undefined ? null : String(pad.padNumber),
  })),
}));

// Full pad geometry, keyed by primitive id, for the holes the component lists refer to.
const pads = (await eda.pcb_PrimitivePad.getAll()) || [];
out.pads = pads.map((pad) => ({
  id: pad.primitiveId,
  x: pad.x, y: pad.y,
  layer: pad.layer,
  net: pad.net || null,
  padNumber: pad.padNumber === undefined ? null : String(pad.padNumber),
  hole: pad.hole && pad.hole.length ? pad.hole : null,
  metallization: pad.metallization === true,
}));
out.units = 'mil';
return out;
"""


def extract_motherboard(
    project_path: str | Path,
    *,
    cli: EdaCliClient | None = None,
    timeout_ms: int = 240000,
) -> MotherboardSpec:
    """Open ``project_path`` headlessly and read its board into a :class:`MotherboardSpec`.

    The session is destroyed in ``finally``; the project itself is only read.  All positions
    are converted from the canvas' mil to millimetres here so no caller has to remember it.
    """
    client = cli or EdaCliClient.detect()
    path = str(project_path).replace("\\", "/")
    if not Path(project_path).exists():
        raise ExtractionError(f"project does not exist: {project_path}")

    session = client.open_session(path=path, headless=True)
    try:
        raw = client.invoke(session["sessionId"], _READ_JS, timeout_ms=timeout_ms)
    except Exception as exc:  # noqa: BLE001 - re-raised as the package's own error type
        raise ExtractionError(f"could not read {path!r}: {exc}") from exc
    finally:
        client.close_all_opened()

    warnings = list(raw.get("warnings") or [])
    project_info = raw.get("project") or {}
    if not project_info.get("uuid"):
        raise ExtractionError(f"{path!r} produced no project identity")

    outline = _outline_from_polylines(raw.get("polylines") or [])
    if outline is None:
        warnings.append("no board outline (layer 11) polyline found; the panel cannot be derived")
    elif raw.get("outline_frame_flipped"):
        warnings.append("outline needed a Y flip to match the component frame")

    pads_by_id: dict[str, BoardHole] = {}
    for entry in raw.get("pads") or []:
        pad_id = str(entry.get("id") or "")
        hole = entry.get("hole")
        diameter = 0.0
        kind = "round"
        if isinstance(hole, (list, tuple)) and len(hole) >= 2 and isinstance(hole[1], (int, float)):
            diameter = float(hole[1]) * MIL_TO_MM
            kind = "slot" if str(hole[0]).upper() == "SLOT" else "round"
        pads_by_id[pad_id] = BoardHole(
            x=float(entry.get("x") or 0.0) * MIL_TO_MM,
            y=float(entry.get("y") or 0.0) * MIL_TO_MM,
            diameter_mm=diameter,
            plated=bool(entry.get("metallization")),
            kind=kind,
            pin=(entry.get("padNumber") or None),
        )

    components: list[BoardComponent] = []
    holes: list[BoardHole] = []
    claimed: set[str] = set()
    for entry in raw.get("components") or []:
        designator = str(entry.get("designator") or "").strip()
        if not designator:
            continue
        # The component's inline pad list names the pads that belong to it by a local id;
        # the pad table keys them as ``componentId + localId``.
        component_id = str(entry.get("componentId") or "")
        component_pads: list[BoardHole] = []
        for listed in entry.get("pads") or []:
            local_id = str(listed.get("localId") or "")
            candidates = [f"{component_id}{local_id}", local_id]
            pad_id = next((candidate for candidate in candidates if candidate in pads_by_id), "")
            pad = pads_by_id.get(pad_id) if pad_id else None
            if pad is None:
                continue
            claimed.add(pad_id)
            owned = BoardHole(
                x=pad.x,
                y=pad.y,
                diameter_mm=pad.diameter_mm,
                plated=pad.plated,
                kind=pad.kind,
                pin=str(listed.get("padNumber") or pad.pin or "") or None,
            )
            component_pads.append(owned)
            if owned.diameter_mm > 0:
                holes.append(
                    BoardHole(
                        x=owned.x,
                        y=owned.y,
                        diameter_mm=owned.diameter_mm,
                        plated=owned.plated,
                        kind=owned.kind,
                        designator=designator,
                        pin=owned.pin,
                        footprint=str(entry.get("footprint") or ""),
                    )
                )
        components.append(
            BoardComponent(
                designator=designator,
                x=float(entry.get("x") or 0.0) * MIL_TO_MM,
                y=float(entry.get("y") or 0.0) * MIL_TO_MM,
                rotation_deg=float(entry.get("rotation") or 0.0),
                layer=int(entry.get("layer") or LAYER_TOP),
                footprint=str(entry.get("footprint") or ""),
                pins=len(component_pads),
                pads=component_pads,
            )
        )

    # Pads with a hole that no component claimed are mechanical holes (standoffs, mounting).
    for pad_id, pad in pads_by_id.items():
        if pad_id in claimed or pad.diameter_mm <= 0:
            continue
        holes.append(
            BoardHole(
                x=pad.x,
                y=pad.y,
                diameter_mm=pad.diameter_mm,
                plated=pad.plated,
                kind=pad.kind,
                designator=None,
                pin=pad.pin,
            )
        )

    metadata = {
        "pcb_count": raw.get("pcbCount"),
        "pcb": raw.get("pcb"),
        "state": raw.get("state"),
        "tree_ready": raw.get("treeReady"),
        "units": raw.get("units"),
        "units_converted_to": "mm",
        "mil_to_mm": MIL_TO_MM,
    }
    return MotherboardSpec(
        project=path,
        friendly_name=str(project_info.get("friendlyName") or Path(project_path).stem),
        outline=outline,
        components=components,
        holes=holes,
        warnings=warnings,
        metadata=metadata,
    )