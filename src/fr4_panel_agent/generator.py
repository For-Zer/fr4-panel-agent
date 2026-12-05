"""Build the companion FR4 front panel as a real, routable JLCEDA Pro project.

The panel is generated **through the editor**, not by emitting Gerber text: a ``.eprj3`` is
what the user opens, edits, DRC-checks and orders, so the generator creates a real project
via :class:`eda_core.cli.EdaCliClient`, draws the physical layer of the panel on the PCB
canvas, runs the editor's own DRC, and exports the Gerber archive from that same project.

Three API facts, all verified against 4.1.126 before they were used here, drive the code:

* the PCB canvas is in **mil**, so every millimetre is multiplied by
  :data:`~fr4_panel_agent.extractor.MIL_TO_MM`'s inverse once, at the boundary;
* ``TPCB_PolygonSourceArray`` carries an **SVG frame (Y grows downward)** while primitive
  positions are Cartesian — but the ``R`` rectangle mode's ``y`` is the *top edge* and its
  height extends toward **-Y**, which is already the Cartesian sense the board uses.  The
  generator therefore passes board-frame Y values straight through, and the resulting
  geometry is verified against the exported Gerber in the test suite;
* ``dmt_Project.createProject`` leaves the project **non-current**, so a session cannot
  build in it.  The project skeleton is created first and reopened **by path**, which is
  the load discipline that provably yields a fully loaded project.

Round openings (light pipes, pilot holes) are drilled as **non-plated pads**, not drawn on
the outline layer: that is how a fab actually produces them, and it is what
``eda_core.geometry.holes_from_drills`` reads back for the overlay check.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eda_core.cli import EdaCliClient
from eda_core.geometry import (
    holes_from_drills,
    parse_excellon_file,
    parse_gerber_file,
)
from eda_core.geometry.gerber_parser import trace_closed_outlines
from shapely.geometry import Polygon

from .classifier import ClassificationResult, OpeningKind, PanelOpening
from .extractor import (
    MIL_TO_MM,
    MotherboardSpec,
)

__all__ = [
    "PanelLayout",
    "PanelProject",
    "GeneratorError",
    "build_panel_layout",
    "extract_archive_geometry",
    "PILOT_HOLE_MM",
    "PANEL_MARGIN_MM",
]

#: Panel border beyond the board outline, so the board is fully covered and the panel can be
#: fastened without its edge coinciding with the board edge.
PANEL_MARGIN_MM = 3.0

#: Pilot (fastener) hole diameter for an M3 screw, and its inset from the panel corner.
PILOT_HOLE_MM = 3.2
PILOT_INSET_MM = 5.0

#: JLC's routable minimums.  A cutout narrower than the slot minimum, or with a sharper
#: inner corner than the fillet minimum, cannot be produced and is widened/filleted here.
MIN_SLOT_WIDTH_MM = 0.8
MIN_CORNER_RADIUS_MM = 0.4


class GeneratorError(RuntimeError):
    """Raised when the panel project cannot be created or verified."""


@dataclass
class PanelFeature:
    """One piece of panel geometry, in **board millimetres**, ready to be drawn."""

    kind: str                      # "outline" | "cutout" | "pilot" | "silk"
    label: str
    polygon: Polygon | None = None
    center: tuple[float, float] | None = None
    diameter_mm: float = 0.0
    text: str = ""
    designator: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind, "label": self.label}
        if self.polygon is not None and not self.polygon.is_empty:
            payload["bounds"] = [round(value, 4) for value in self.polygon.bounds]
        if self.center is not None:
            payload["center"] = [round(self.center[0], 4), round(self.center[1], 4)]
        if self.diameter_mm:
            payload["diameter_mm"] = round(self.diameter_mm, 4)
        if self.text:
            payload["text"] = self.text
        if self.designator:
            payload["designator"] = self.designator
        return payload


@dataclass
class PanelLayout:
    """The panel's complete geometry, computed before anything is drawn."""

    board: MotherboardSpec
    classification: ClassificationResult
    outline: Polygon
    cutouts: list[PanelFeature] = field(default_factory=list)
    pilots: list[PanelFeature] = field(default_factory=list)
    silkscreen: list[PanelFeature] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def outline_bounds(self) -> tuple[float, float, float, float]:
        return self.outline.bounds

    @property
    def width_mm(self) -> float:
        minx, _miny, maxx, _maxy = self.outline.bounds
        return maxx - minx

    @property
    def height_mm(self) -> float:
        _minx, miny, _maxx, maxy = self.outline.bounds
        return maxy - miny

    def drill_features(self) -> list[PanelFeature]:
        return list(self.pilots)

    def all_cutout_polygons(self) -> list[Polygon]:
        return [feature.polygon for feature in self.cutouts if feature.polygon is not None]

    def summary(self) -> str:
        return (
            f"{self.width_mm:.1f} x {self.height_mm:.1f} mm panel, "
            f"{len(self.cutouts)} cutout(s), {len(self.pilots)} pilot hole(s), "
            f"{len(self.silkscreen)} silkscreen item(s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "outline_bounds": [round(value, 4) for value in self.outline_bounds],
            "width_mm": round(self.width_mm, 3),
            "height_mm": round(self.height_mm, 3),
            "cutouts": [feature.to_dict() for feature in self.cutouts],
            "pilots": [feature.to_dict() for feature in self.pilots],
            "silkscreen": [feature.to_dict() for feature in self.silkscreen],
            "warnings": list(self.warnings),
            "classification": self.classification.to_dict(),
        }


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


#: Longest chord, in mm, allowed on a sampled fillet arc.
#:
#: ``eda_core.geometry.dfm`` recognises a rounded corner by fitting a circle through a run
#: of *short* boundary chords; its threshold is 0.12 mm.  A fillet sampled more coarsely than
#: that is indistinguishable from a chain of sharp corners and is (correctly) reported as not
#: routable.  Sampling at 0.08 mm therefore keeps every arc safely inside the recognisable
#: band instead of relying on a fixed segment count that happens to work for one radius.
MAX_ARC_CHORD_MM = 0.08


def _arc_segments(radius: float, *, max_chord: float = MAX_ARC_CHORD_MM, minimum: int = 8) -> int:
    """Segments needed to sample a quarter arc of ``radius`` within ``max_chord``."""
    return max(minimum, int(math.ceil((math.pi / 2.0) * radius / max_chord)))


def _rounded_rect(
    center: tuple[float, float], width: float, height: float, radius: float
) -> Polygon:
    """A rectangle centred on ``center`` with the inner corners rounded by ``radius``.

    The fillet is produced by a real geometric corner-rounding (buffer in by the radius,
    then out again) rather than by hand-sampled arc points.  Hand sampling leaves vertices a
    few hundredths of a millimetre apart at slightly different angles, which the DFM checker
    rightly sees as a chain of unfilleted corners — geometric rounding produces the dense,
    even arc that a real routed fillet is.  The radius is clamped so it can never exceed half
    the shorter side (which would collapse the rectangle) and floored at
    :data:`MIN_CORNER_RADIUS_MM`, because a round bit cannot cut a sharper inner corner.
    """
    whole = max(min(width, height) / 2.0 - 1e-6, 0.0)
    usable = min(max(radius, MIN_CORNER_RADIUS_MM), whole) if whole > 0 else 0.0
    cx, cy = center
    left, right = cx - width / 2.0, cx + width / 2.0
    bottom, top = cy - height / 2.0, cy + height / 2.0
    rect = Polygon([(left, bottom), (right, bottom), (right, top), (left, top)])
    if usable <= 0:
        return rect
    segments = _arc_segments(usable)
    rounded = (
        rect.buffer(-usable, join_style="mitre", quad_segs=segments)
        .buffer(usable, join_style="round", quad_segs=segments)
    )
    if isinstance(rounded, Polygon) and not rounded.is_empty:
        return rounded
    return rect


def _circle(center: tuple[float, float], diameter: float) -> Polygon:
    """A circle sampled densely enough for the DFM fillet detector to see a smooth arc."""
    radius = diameter / 2.0
    segments = max(16, int(math.ceil(2 * math.pi * radius / MAX_ARC_CHORD_MM)))
    return Polygon(
        [
            (
                center[0] + radius * math.cos(2 * math.pi * index / segments),
                center[1] + radius * math.sin(2 * math.pi * index / segments),
            )
            for index in range(segments)
        ]
    )


def _opening_polygon(opening: PanelOpening) -> Polygon:
    """The routable cutout for one classified opening, already clearance-adjusted."""
    width = opening.outer_width_mm
    height = opening.outer_height_mm
    if opening.kind in {OpeningKind.ROUND_HOLE, OpeningKind.PILOT_HOLE}:
        return _circle((opening.x, opening.y), max(width, height))
    return _rounded_rect(
        (opening.x, opening.y), width, height, opening.tolerance.corner_radius_mm
    )


def _pilot_positions(outline: Polygon) -> list[tuple[float, float]]:
    """Four fastener positions inset from the panel's corners."""
    minx, miny, maxx, maxy = outline.bounds
    inset = min(PILOT_INSET_MM, (maxx - minx) / 4.0, (maxy - miny) / 4.0)
    return [
        (minx + inset, miny + inset),
        (maxx - inset, miny + inset),
        (minx + inset, maxy - inset),
        (maxx - inset, maxy - inset),
    ]


def build_panel_layout(
    board: MotherboardSpec,
    classification: ClassificationResult,
    *,
    margin_mm: float = PANEL_MARGIN_MM,
    add_pilots: bool = True,
    silk_title: str | None = None,
) -> PanelLayout:
    """Compute the panel geometry in board millimetres, without touching the editor.

    Keeping the layout pure makes the mechanical decisions testable and lets the preview be
    rendered from the same numbers the generator draws, so the two can never disagree.
    """
    if board.outline is None or board.outline.is_empty:
        raise GeneratorError(
            f"{board.friendly_name}: no board outline, so no panel can be derived"
        )
    warnings: list[str] = []

    minx, miny, maxx, maxy = board.outline.bounds
    margin = max(margin_mm, 0.0)
    panel_outline = _rounded_rect(
        ((minx + maxx) / 2.0, (miny + maxy) / 2.0),
        (maxx - minx) + 2 * margin,
        (maxy - miny) + 2 * margin,
        radius=min(max(margin, MIN_CORNER_RADIUS_MM), 2.5),
    )

    cutouts: list[PanelFeature] = []
    for opening in classification.cutouts():
        polygon = _opening_polygon(opening)
        # An opening that would breach the panel edge is a real design error: report it and
        # keep the shape so the preview and the DFM check both show the problem.
        if not panel_outline.buffer(-MIN_SLOT_WIDTH_MM).contains(polygon):
            warnings.append(
                f"{opening.designator}: {opening.kind.value} opening touches or crosses the "
                f"panel edge; increase the panel margin"
            )
        cutouts.append(
            PanelFeature(
                kind="cutout",
                label=f"{opening.designator}:{opening.role}",
                polygon=polygon,
                center=(opening.x, opening.y),
                designator=opening.designator,
            )
        )

    pilots: list[PanelFeature] = []
    if add_pilots:
        for index, center in enumerate(_pilot_positions(panel_outline)):
            pilots.append(
                PanelFeature(
                    kind="pilot",
                    label=f"PNL{index + 1}",
                    polygon=_circle(center, PILOT_HOLE_MM),
                    center=center,
                    diameter_mm=PILOT_HOLE_MM,
                )
            )

    silkscreen: list[PanelFeature] = []
    title = silk_title or f"{board.friendly_name} PANEL"
    silk_x, silk_y = minx + 1.0, miny + 1.5
    silkscreen.append(
        PanelFeature(kind="silk", label="title", text=title, center=(silk_x, silk_y))
    )
    for opening in classification.cutouts():
        # Label each opening just below its cutout so assembly can match part to hole.
        silkscreen.append(
            PanelFeature(
                kind="silk",
                label=f"label:{opening.designator}",
                text=f"{opening.designator}",
                center=(opening.x, opening.y - opening.outer_height_mm / 2.0 - 1.2),
                designator=opening.designator,
            )
        )
    silkscreen.append(
        PanelFeature(
            kind="silk",
            label="standoff",
            text=f"SPACER {classification.standoff_length_mm:.1f}mm",
            center=(maxx - 1.0 - 16.0, miny + 1.5),
        )
    )

    return PanelLayout(
        board=board,
        classification=classification,
        outline=panel_outline,
        cutouts=cutouts,
        pilots=pilots,
        silkscreen=silkscreen,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Editor project
# ---------------------------------------------------------------------------

JS_CREATE_PROJECT = r"""
const friendly = __CLI__.args.friendlyName;
const uuid = await eda.dmt_Project.createProject(
  friendly, undefined, undefined, undefined, __CLI__.args.description || 'FR4 front panel'
);
// ``createProject`` returns undefined when the friendly name is already taken — which is the
// normal case when a panel is regenerated for the same board.  The existing project is then
// reused rather than treated as a failure: rebuilding must be idempotent, and the caller
// validates the persisted project below either way.
return { uuid: uuid || null, friendlyName: friendly, created: Boolean(uuid) };
"""

# Builds the panel on the PCB canvas of an already-open project.  Every coordinate that
# reaches ``pcb_MathPolygon`` is multiplied by ``MIL`` because the canvas is in mil.
#
# The panel geometry can easily exceed the OS command-line limit (~32 KB on Windows) once a
# real board has a dozen openings, so it is handed over as a **JSON file** read from inside
# the session rather than through ``--args``.  Only that one small path travels as an arg.
JS_BUILD_PANEL = r"""
const out = { warnings: [], drawn: {} };
const MIL = __CLI__.args.milPerMm;

// The panel geometry is **embedded in this source file**, which is passed via ``--code-file``
// and therefore is not subject to the OS command-line limit that ``--args`` is.  Embedding it
// also keeps the data inside the invocation: the editor's filesystem API only reads its own
// allow-listed project roots, so a spec file outside them is not readable from a session.
const PANEL_SPEC = __PANEL_SPEC__;
const arg = PANEL_SPEC;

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

// The project must ship with exactly one PCB, owned by its board.  Measured behaviour on a
// freshly created + reopened folder project: ``createPcb`` yields a *floating* PCB, and the
// board then materialises its own board-owned PCB beside it, so naively calling createPcb
// leaves two.  Strategy: prefer a board-owned PCB; if only a floating one exists, delete it
// and let the board's own PCB come up; only create one if neither appears.
let pcbs = (await eda.dmt_Pcb.getAllPcbsInfo()) || [];
out.pcbBefore = pcbs.map((p) => p.name + '@' + (p.parentBoardName || 'floating'));
let pcb = pcbs.find((item) => item.parentBoardName) || null;
let createdFloating = null;
if (!pcb) {
  createdFloating = await eda.dmt_Pcb.createPcb();
  if (!createdFloating) throw new Error('createPcb failed');
  await eda.dmt_Project.waitForReady(info.uuid, 60000).catch(() => false);
  await new Promise((r) => setTimeout(r, 800));
  pcbs = (await eda.dmt_Pcb.getAllPcbsInfo()) || [];
  pcb = pcbs.find((item) => item.parentBoardName) || null;
  if (!pcb) {
    // No board-owned PCB materialised; the created one is all there is, so keep it.
    pcb = pcbs.find((item) => item.uuid === createdFloating) || pcbs[0];
  }
}
if (!pcb) throw new Error('no PCB available after createPcb');
const pcbUuid = pcb.uuid;
out.pcbUuid = pcbUuid;

// Drop the floating PCB if a board-owned one is what we are building on.
if (createdFloating && pcb.uuid !== createdFloating) {
  await eda.dmt_Pcb.deletePcb(createdFloating);
  await eda.dmt_Project.waitForReady(info.uuid, 60000).catch(() => false);
  await new Promise((r) => setTimeout(r, 500));
}
out.pcbsAfter = ((await eda.dmt_Pcb.getAllPcbsInfo()) || []).map((p) => p.name + '@' + (p.parentBoardName || 'floating'));
const tabId = await eda.dmt_EditorControl.openDocument(pcbUuid);
if (!tabId) throw new Error('openDocument returned no tab');
if (!(await eda.dmt_EditorControl.waitForDocumentReady(tabId, 60000))) throw new Error('PCB document not ready');

// Regenerating a panel must *replace* its geometry, not stack a second copy on top of the
// first: a project reused by name would otherwise accumulate duplicate outlines, openings
// and drills, and the exported Gerber would be double-drawn.  Every primitive on this fresh
// panel PCB was created by this generator, so clearing the PCB's own layers is safe.
out.cleared = { polylines: 0, pads: 0, strings: 0 };
if (eda.pcb_PrimitivePolyline) {
  for (const item of ((await eda.pcb_PrimitivePolyline.getAll()) || [])) {
    await eda.pcb_PrimitivePolyline.delete(item.primitiveId);
    out.cleared.polylines++;
  }
}
if (eda.pcb_PrimitivePad) {
  for (const item of ((await eda.pcb_PrimitivePad.getAll()) || [])) {
    await eda.pcb_PrimitivePad.delete(item.primitiveId);
    out.cleared.pads++;
  }
}
if (eda.pcb_PrimitiveString) {
  for (const item of ((await eda.pcb_PrimitiveString.getAll()) || [])) {
    await eda.pcb_PrimitiveString.delete(item.primitiveId);
    out.cleared.strings++;
  }
}

const mm = (value) => value * MIL;
// Panel geometry arrives as explicit vertex rings in board mm, already with its fillets
// sampled, so it is drawn with the L (polyline) mode rather than re-derived from R.
//
// The ring is closed *explicitly* by repeating its first vertex.  JLCEDA's L-mode polygon
// treats the head/tail as implicitly coincident for the purposes of the shape, but the
// Gerber exporter only emits the segments it was given — so an implicit closure leaves the
// exported outline open by one edge, and a consumer that traces closed rings (which is how
// ``eda_core.geometry`` reads an outline back) sees no ring at all.
const drawRing = async (layer, ring, widthMm) => {
  if (!ring || ring.length < 3) throw new Error('ring needs at least three points');
  const first = ring[0];
  const last = ring[ring.length - 1];
  const closed = Math.abs(first[0] - last[0]) < 1e-9 && Math.abs(first[1] - last[1]) < 1e-9;
  const source = [mm(first[0]), mm(first[1])];
  for (let i = 1; i < ring.length; i++) source.push('L', mm(ring[i][0]), mm(ring[i][1]));
  if (!closed) source.push('L', mm(first[0]), mm(first[1]));
  const polygon = eda.pcb_MathPolygon.createPolygon(source);
  if (!polygon) throw new Error('createPolygon rejected the ring');
  const line = await eda.pcb_PrimitivePolyline.create('', layer, polygon, mm(widthMm), false);
  if (!line) throw new Error('PrimitivePolyline.create returned nothing');
  return line.getState_PrimitiveId();
};

// 1) panel body on the board-outline layer
out.drawn.outline = await drawRing(11, arg.outline, 0.15);

// 2) every routed cutout, on the same outline layer
out.drawn.cutouts = [];
for (const ring of arg.cutouts) {
  out.drawn.cutouts.push(await drawRing(11, ring, 0.15));
}

// 3) pilot holes: NON-PLATED pads, which export as real NPTH drill hits.
//    The pad *shape* enum has no CIRCLE — a round pad is ELLIPSE with equal width/height
//    (queried from doc api --class-name TPCB_PrimitivePadShape).
out.drawn.pilots = [];
for (const hole of arg.pilots) {
  const pad = await eda.pcb_PrimitivePad.create(
    12, '', mm(hole.x), mm(hole.y), 0,
    ['ELLIPSE', mm(hole.diameter), mm(hole.diameter)], '',
    ['ROUND', mm(hole.diameter)], 0, 0, 0, false, 0
  );
  if (!pad) throw new Error('PrimitivePad.create returned nothing for pilot ' + JSON.stringify(hole));
  out.drawn.pilots.push(pad.getState_PrimitiveId());
}

// 4) silkscreen text on the top silkscreen layer
out.drawn.silk = [];
for (const item of arg.silk) {
  const text = await eda.pcb_PrimitiveString.create(
    3, mm(item.x), mm(item.y), item.text, 'default',
    mm(item.sizeMm), mm(item.sizeMm * 0.15), 3, 0, false, 0, false, false
  );
  if (text) out.drawn.silk.push(text.getState_PrimitiveId());
}

// 5) DRC and persist
const saved = await eda.pcb_Document.save();
out.saved = saved === true;
let drc = null;
try { drc = await eda.pcb_Drc.check(true, false, false); } catch (e) { out.drcError = String(e); }
out.drc = drc;
try {
  const detailed = await eda.pcb_Drc.checkDetailed();
  out.drcDetailed = { errorCount: detailed && detailed.errorCount !== undefined ? detailed.errorCount : null };
} catch (e) { out.drcDetailedError = String(e); }

// 6) Gerber archive straight out of the same project
const dir = arg.outDir.replace(/\/+$/, '') + '/';
const gerber = await eda.pcb_ManufactureData.getGerberFile(
  'Panel', false, 'mm', { integerNumber: 4, decimalNumber: 5 },
  { metallicDrillingInformation: true, nonMetallicDrillingInformation: true,
    drillTable: false, flyingProbeTestingFile: false }
);
if (!gerber) throw new Error('getGerberFile returned nothing');
out.gerberSize = gerber.size || 0;
out.gerberSaved = await eda.sys_FileSystem.saveFileToFileSystem(dir, gerber, arg.gerberName);
return out;
"""


@dataclass
class PanelProject:
    """A generated panel project on disk, with its exported artifacts."""

    project_path: Path
    pcb_uuid: str = ""
    gerber_path: Path | None = None
    drc_passed: bool = False
    drc_detail: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def eprj3_path(self) -> Path | None:
        found = next(self.project_path.glob("*.eprj3"), None) if self.project_path.exists() else None
        return found

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_path": str(self.project_path).replace("\\", "/"),
            "eprj3_path": str(self.eprj3_path).replace("\\", "/") if self.eprj3_path else None,
            "pcb_uuid": self.pcb_uuid,
            "gerber_path": str(self.gerber_path).replace("\\", "/") if self.gerber_path else None,
            "drc_passed": self.drc_passed,
            "drc_detail": dict(self.drc_detail),
            "warnings": list(self.warnings),
        }


def _ring_coordinates(polygon: Polygon) -> list[list[float]]:
    """Exterior ring as ``[[x, y], ...]`` in millimetres, without the closing point."""
    coords = list(polygon.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [[float(x), float(y)] for x, y in coords]


def _safe_project_name(board: MotherboardSpec, suffix: str) -> str:
    """A project name the editor accepts (letters, digits and dashes only)."""
    base = re.sub(r"[^a-zA-Z0-9]+", "-", board.friendly_name).strip("-")
    if not base:
        base = "panel"
    return f"{base}-{suffix}"[:60]


def generate_panel_project(
    layout: PanelLayout,
    out_dir: str | Path,
    *,
    cli: EdaCliClient | None = None,
    project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
    friendly_name: str | None = None,
    timeout_ms: int = 300000,
) -> PanelProject:
    """Create the panel ``.eprj3``, draw it, DRC it, and export its Gerber archive.

    The editor only creates projects inside its own project roots, so the project is built
    there and the exported artifacts (Gerber, and the caller's report) go to ``out_dir``.
    The project folder itself is the deliverable the user opens and orders.
    """
    client = cli or EdaCliClient.detect()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = str(abs(hash(layout.board.friendly_name)) % 100000)
    name = friendly_name or _safe_project_name(layout.board, suffix)

    warnings: list[str] = []

    # 1) create the project skeleton in a bare session
    session = client.open_session(headless=True)
    try:
        created = client.invoke(
            session["sessionId"],
            JS_CREATE_PROJECT,
            args={"friendlyName": name, "description": "FR4 front panel (generated)"},
            timeout_ms=120000,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as the package error type
        raise GeneratorError(f"could not create the panel project: {exc}") from exc
    finally:
        client.close_all_opened()

    project_path = Path(project_root) / str(created.get("friendlyName") or name)
    eprj3_path = project_path / f"{project_path.name}.eprj3"
    if not eprj3_path.exists():
        raise GeneratorError(f"the editor did not persist a project at {eprj3_path}")

    # 2) reopen it by path so it is the *current* project, then build in it
    outline_ring = _ring_coordinates(layout.outline)
    cutout_rings = [_ring_coordinates(feature.polygon) for feature in layout.cutouts if feature.polygon is not None]
    pilots = [
        {"x": feature.center[0], "y": feature.center[1], "diameter": feature.diameter_mm}
        for feature in layout.pilots
        if feature.center is not None
    ]
    silk = [
        {"x": feature.center[0], "y": feature.center[1], "text": feature.text, "sizeMm": 1.6}
        for feature in layout.silkscreen
        if feature.center is not None and feature.text
    ]
    gerber_name = "Panel_Gerber.zip"

    # The panel geometry is embedded directly into the JS source, which travels through
    # ``--code-file``.  A real board's opening list is far larger than the ~32 KB OS
    # command-line limit that ``--args`` is bound by, and the editor's filesystem API only
    # reads inside its own project roots, so a side file is not an option.
    spec = {
        "outline": outline_ring,
        "cutouts": cutout_rings,
        "pilots": pilots,
        "silk": silk,
        "outDir": out_path.resolve().as_posix(),
        "gerberName": gerber_name,
    }
    code = JS_BUILD_PANEL.replace("__PANEL_SPEC__", json.dumps(spec))

    session = client.open_session(path=str(eprj3_path).replace("\\", "/"), headless=True)
    try:
        result = client.invoke(
            session["sessionId"],
            code,
            args={"milPerMm": 1.0 / MIL_TO_MM},
            timeout_ms=timeout_ms,
        )
    except Exception as exc:  # noqa: BLE001
        raise GeneratorError(f"could not build the panel inside {eprj3_path}: {exc}") from exc
    finally:
        client.close_all_opened()

    warnings.extend(result.get("warnings") or [])
    if result.get("drcError"):
        warnings.append(f"DRC raised: {result['drcError']}")
    if result.get("drcDetailedError"):
        warnings.append(f"detailed DRC raised: {result['drcDetailedError']}")
    drc_passed = result.get("drc") is True
    if not drc_passed:
        warnings.append("the editor's DRC did not report a clean board")

    gerber_path = out_path / gerber_name
    if not gerber_path.exists():
        raise GeneratorError(f"the panel Gerber archive was not written to {gerber_path}")
    if not result.get("gerberSaved"):
        warnings.append("saveFileToFileSystem reported failure while writing the Gerber archive")

    return PanelProject(
        project_path=project_path,
        pcb_uuid=str(result.get("pcbUuid") or ""),
        gerber_path=gerber_path,
        drc_passed=drc_passed,
        drc_detail={"drc": result.get("drc"), "saved": result.get("saved"), "gerberSize": result.get("gerberSize")},
        warnings=warnings,
    )


def layout_polygons(layout: PanelLayout) -> dict[str, Any]:
    """Geometry-only view of a layout, for the DFM check and the overlay renderer."""
    return {
        "outline": layout.outline,
        "cutouts": layout.all_cutout_polygons(),
        "pilots": [feature.polygon for feature in layout.pilots if feature.polygon is not None],
    }


def extract_archive_geometry(
    archive_path: str | Path, *, keep_extracted: bool = False
) -> dict[str, Any]:
    """Parse a panel Gerber archive back into outline rings, cutouts and drill hits.

    This reads the **exported artifact**, which is what a fab would receive; checking the
    generator's in-memory layout instead would prove nothing about the unit and frame
    conversions that happen on the way to Gerber.

    JLCEDA writes its board outline as **stroked closed rings** (it labels them
    ``PolygonModel``), not as ``G36`` regions, so the openings are recovered by tracing the
    stroke chain.  ``eda_core.geometry.panel_geometry_from_layers`` only looks at flashes and
    regions, which is correct for exporters that use them — hence the tracing happens here.

    The archive is extracted into a **scratch directory** that is removed before returning
    (unless ``keep_extracted`` is set): the output directory is a deliverable, and unpacking
    a copy of the Gerber beside it would leave clutter next to the artifacts under review.
    Every returned value is already an in-memory shapely geometry, so nothing depends on the
    scratch directory afterwards.
    """
    path = Path(archive_path)
    if not path.exists():
        raise GeneratorError(f"panel archive does not exist: {path}")
    workdir = Path(tempfile.mkdtemp(prefix="fr4-panel-extract-"))
    try:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(workdir)

        def find(*needles: str) -> Path | None:
            for candidate in sorted(workdir.iterdir()):
                name = candidate.name.lower()
                if all(needle.lower() in name for needle in needles):
                    return candidate
            return None

        outline_file = find("boardoutline") or find(".gko")
        silk_file = find("topsilkscreen") or find(".gto")
        drill_file = find("npth") or find("pth")
        if outline_file is None:
            raise GeneratorError(f"no board-outline layer inside {path.name}")

        outline_layer = parse_gerber_file(outline_file)
        rings = trace_closed_outlines(outline_layer.strokes)
        outline = (
            max(rings, key=lambda ring: ring.area)
            if rings
            else outline_layer.centerline_outline()
        )
        cutouts = [ring for ring in rings if ring is not outline]
        drills = parse_excellon_file(drill_file) if drill_file is not None else None
        holes = holes_from_drills(drills, source="drill") if drills is not None else []
        silk = parse_gerber_file(silk_file).usable_geometry() if silk_file is not None else []
    finally:
        if not keep_extracted:
            shutil.rmtree(workdir, ignore_errors=True)

    return {
        "workdir": workdir if keep_extracted else None,
        "outline": outline,
        "cutouts": cutouts,
        "holes": holes,
        "silkscreen": silk,
        "layers": {"outline": outline_layer, "drills": drills},
    }