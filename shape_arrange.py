# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3", "pillow>=11,<14"]
#
# [tool.orcaslicer.plugin]
# name = "Shape-Aware Arrange"
# type = "script"
# description = "Arranges a plate using each object's real footprint, not its bounding box or convex hull. Irregular and concave parts interlock to fit more on the plate, or fill the whole plate with copies. Just set the spacing."
# author = "Heitor Ramon"
# version = "0.22.0"
# ///
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Heitor Ramon
"""Shape-aware plate arrangement for OrcaSlicer.

Orca 2.5 plugins cannot move objects, so the plugin exports a 3MF copy of the
project, rewrites the build-item transforms in it and reopens it. The nesting
core works on any 3MF and is also usable from the command line:

    python shape_arrange.py in.3mf out.3mf --plate 1 --spacing 2 --step 30
"""

from __future__ import annotations

import base64
import contextlib
import errno
import functools
import hashlib
import importlib
import json
import math
import numbers
import os
import re
import secrets  # for the embedded mesh.py (MESH_PY): its imports must load here, not in a plugin callback
import shutil
import stat
import subprocess
import sys
import threading
import time
import traceback
import types
import uuid
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

try:  # file locking: msvcrt on Windows, fcntl elsewhere
    import msvcrt
except ImportError:
    msvcrt = None
try:
    import fcntl
except ImportError:
    fcntl = None

np = Image = ImageDraw = None  # numpy and Pillow, bound by _deps(); OrcaSlicer pip-installs them with the plugin
_DEPS = None  # what _load_deps() found; None until first needed. Never loaded at import or while the plugin registers
_DEPS_LOCK = threading.Lock()
REQUIREMENTS = (("numpy", "numpy"), ("pillow", "Pillow"))  # (id, name): both rasterise footprints for Arrange and Fill


def _load_deps() -> dict:
    """Import numpy and Pillow; never raises. If they are missing, Arrange and Fill are refused and the page says
    why (requirements()). Returns {id: version or import error}. Call through _deps()."""
    global np, Image, ImageDraw
    importlib.invalidate_caches()  # a retry must see packages installed since the last attempt
    found = {}
    try:
        import numpy

        np, found["numpy"] = numpy, numpy.__version__
    except Exception as e:  # ImportError, or a broken build raising anything while it loads
        found["numpy"] = e
    try:
        import PIL
        from PIL import Image as _image, ImageDraw as _draw

        Image, ImageDraw, found["pillow"] = _image, _draw, PIL.__version__
    except Exception as e:
        found["pillow"] = e
    return found


def _deps() -> dict:
    """Load numpy and Pillow once, on first need (a run, the CLI, the page's first sync's worker)."""
    global _DEPS
    with _DEPS_LOCK:
        if _DEPS is None:
            _DEPS = _load_deps()
        return _DEPS


def _missing_error(names: str) -> Exception:
    return PlanError(f"Arrange and Fill need {names}, which could not be loaded", "missing_requirements", names=names)


def _need_deps():
    """Load numpy and Pillow if needed; raise the explained error naming any that are missing."""
    missing = [name for rid, name in REQUIREMENTS if not isinstance(_deps().get(rid), str)]
    if missing:
        raise _missing_error(", ".join(missing))

try:  # only present inside OrcaSlicer
    import orca
except ImportError:
    orca = None

CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
PROD = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}"
PLATE_GAP = 0.2  # Orca/Bambu LOGICAL_PART_PLATE_GAP: plates are laid out at 1.2x bed size
DEFAULT_BED = [(0.0, 0.0), (256.0, 0.0), (256.0, 256.0), (0.0, 256.0)]
VERSION = "0.22.0"  # the metadata block's version; tests keep the two equal
MAX_MARGIN = 50.0  # mm
MAX_COPIES = 300  # ponytail: fill cap so tiny parts on a big bed don't run for minutes; raise if needed


@dataclass
class Params:
    plate: int = 1          # 1-based plate to arrange
    spacing: float = 2.0    # min gap between parts, mm
    step: float = 30.0      # rotation step, degrees; 0 disables rotation
    res: float = 0.5        # raster cell size, mm
    center: bool = True     # center the finished layout on the plate
    refine: bool = False    # parts left over: retry once on a 2x finer grid, keep the better result
    fill: bool = False      # after arranging, add copies of the plate's objects until nothing fits
    copies: int = MAX_COPIES  # fill: most copies to add
    margin: float = 0.0     # free band along the bed edge (skirt, brim), mm, added to the spacing


def _bad_setting(key):
    return PlanError(f"Invalid project_settings.config value for {key}", "bad_settings", key=key)


def _setting(value, key: str, minimum=-math.inf) -> float:
    try:
        return _number(value, key, minimum)
    except (ValueError, OverflowError):
        raise _bad_setting(key) from None


def _whole(value, key: str) -> int:
    """A whole number from model_settings.config, else the explained error (OrcaSlicer always writes numbers there)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        raise PlanError(f"model_settings.config: {key} must be a whole number, got {value!r}", "bad_settings",
                        key=key, whole=True) from None


class PlanError(ValueError):
    """A ValueError the page can explain in the user's language. `code` and `args` are what the page
    translates; the English message stays the one logged, printed by the CLI and shown by old clients."""

    def __init__(self, message: str, code: str, **args):
        super().__init__(message)
        self.code, self.args_ = code, args


class Phase(str):
    """Progress text that the CLI prints and whose `code` and `subject` the panel reads. `counted` is False when
    `n` is not a stable total."""

    def __new__(cls, text: str, code: str, subject: str = "", counted: bool = True):
        self = super().__new__(cls, text)
        self.code, self.subject, self.counted = code, subject, counted
        return self


def _number(value, name: str, minimum: float = 0.0, strict: bool = False) -> float:
    """`value` as a finite float >= minimum (> minimum when strict), else ValueError."""
    try:
        v = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v) or v < minimum or (strict and v == minimum):
        bound = f" {'>' if strict else '>='} {minimum:g}" if math.isfinite(minimum) else ""
        message = f"{name} must be a finite number{bound}, got {value!r}"
        # the page explains these causes by name; project settings keep the raw text
        if name == "spacing":
            raise PlanError(message, "bad_number", name=name, minimum=minimum, strict=strict)
        if name == "step":
            raise PlanError(message, "bad_step", name=name, minimum=minimum, strict=strict)
        if name == "res":
            raise PlanError(message, "bad_res", name=name, minimum=minimum, strict=strict)
        raise ValueError(message)
    return v


def _flag(value, name: str) -> bool:
    """Orca config boolean: "1"/"0", "true"/"false", JSON true/false or 0/1 (a one-element list too)."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("1", "true", "0", "false", ""):
        return value.strip().lower() in ("1", "true")
    raise ValueError(f"{name}: unsupported value {value!r}, expected 0/1 or true/false")


def check_params(p: Params) -> Params:
    """Reject parameters the nesting cannot honour, before any file is read."""
    if isinstance(p.plate, bool) or not isinstance(p.plate, numbers.Integral) or p.plate < 1:
        raise ValueError(f"plate must be a whole number >= 1, got {p.plate!r}")
    _number(p.spacing, "spacing")
    _number(p.step, "step")
    _number(p.res, "res", strict=True)
    if not isinstance(p.margin, numbers.Real) or isinstance(p.margin, bool) or not 0 <= p.margin <= MAX_MARGIN:
        raise PlanError(f"margin must be 0 to {MAX_MARGIN:g} mm, got {p.margin!r}", "bad_margin", max=MAX_MARGIN)
    c = p.copies  # a whole float (10.0) is accepted: a JSON bridge may deliver numbers as floats
    if isinstance(c, numbers.Real) and not isinstance(c, (bool, numbers.Integral)) and math.isfinite(c) and c == int(c):
        p = replace(p, copies=int(c))
    if isinstance(p.copies, bool) or not isinstance(p.copies, numbers.Integral) or not 1 <= p.copies <= MAX_COPIES:
        raise PlanError(f"copies must be a whole number from 1 to {MAX_COPIES}, got {p.copies!r}", "bad_copies",
                        max=MAX_COPIES)
    for name in ("center", "refine", "fill"):
        if not isinstance(getattr(p, name), bool):
            raise ValueError(f"{name} must be True or False, got {getattr(p, name)!r}")
    return p


def check_bed(poly, *, simple=True) -> list[tuple[float, float]]:
    """Validate a printable boundary or an exclusion with multiple rings."""
    pts = [(_number(x, "bed x", -math.inf), _number(y, "bed y", -math.inf)) for x, y in poly]
    ring = pts[:-1] if pts and pts[0] == pts[-1] else pts
    edges = list(zip(ring, ring[1:] + ring[:1]))
    area = sum(x * v - y * u for (x, y), (u, v) in edges)
    if not math.isfinite(area) or not area:
        raise ValueError("bed must have a nonzero area")
    if simple:
        def side(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        if len(set(ring)) != len(ring):
            raise ValueError("repeated bed vertex")
        # Sweep left to right so detailed round beds need few intersection tests.
        active = []
        for a, b in sorted(sorted(edge) for edge in edges):
            active = [(c, d) for c, d in active if d[0] >= a[0]]
            for c, d in active:
                if a in (c, d) or b in (c, d):
                    continue
                if max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1]):
                    continue
                if side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0:
                    raise ValueError("intersecting bed edges")
            active.append((a, b))
    return pts


@dataclass
class Item:
    index: int                      # position among <build><item> tags
    object_id: str
    transform: np.ndarray           # 4x4, column-vector convention
    parts: list = field(default_factory=list)  # [(verts_world (N,3), tris (M,3))]
    name: str = ""
    printable: bool = True
    filaments: set = field(default_factory=set)  # 1-based filament slots its parts print with
    painted: bool = False                        # has multi-color painting


# ---------------------------------------------------------------- 3MF reading

def _mat_from_3mf(s: str | None) -> np.ndarray:
    m = np.eye(4)
    if s:
        a = [float(v) for v in s.split()]
        m[:3, :3] = np.array(a[:9]).reshape(3, 3).T
        m[:3, 3] = a[9:12]
    return m


def _mat_to_3mf(m: np.ndarray) -> str:
    a = list(m[:3, :3].T.reshape(-1)) + list(m[:3, 3])
    return " ".join(f"{v:.9g}" for v in a)


ATTR_RE = re.compile(r"""\s+([\w.:-]+)\s*=\s*("[^"]*"|'[^']*')""")
COMMENT_RE = re.compile(r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>", re.S)


def _shared_retry(call, *args):
    """Windows refuses a file a scanner briefly holds unshared: retry there only."""
    for wait in (0.05, 0.1, 0.2, 0.4):
        try:
            return call(*args)
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(wait)
    return call(*args)


def _publish(tmp, out):
    """A same-filesystem link creates the name atomically or fails without overwriting."""
    try:
        _shared_retry(os.link, tmp, out)
    except FileExistsError:
        raise FileExistsError(f"{out} already exists; not overwriting it") from None


def _prefixes(text: str, uri: str) -> list[str]:
    """XML prefixes bound to namespace `uri` in `text` ("" = default namespace), in order of appearance."""
    out = []
    for m in re.finditer(r"""\sxmlns(?::([\w.-]+))?\s*=\s*(["'])(.*?)\2""", text):
        if m.group(3) == uri and (m.group(1) or "") not in out:
            out.append(m.group(1) or "")
    return out


def _xml(text: str | bytes) -> ET.Element:
    """ET.fromstring with undeclared prefixes bound to placeholders: OrcaSlicer writes <slic3rpe:text> and
    <slic3rpe:shape> without declaring slic3rpe ("unbound prefix"); this reader never looks at them."""
    try:
        return ET.fromstring(text)
    except ET.ParseError:
        doc = text.decode("utf-8") if isinstance(text, bytes) else text
        used = set(re.findall(r"</?([A-Za-z_][\w.-]*):[A-Za-z_]", doc)) | set(re.findall(r"\s([A-Za-z_][\w.-]*):[\w.-]+\s*=", doc))
        missing = sorted(used - set(re.findall(r"\sxmlns:([\w.-]+)\s*=", doc)) - {"xml", "xmlns"})
        if not missing:
            raise
        decl = "".join(f' xmlns:{p}="urn:undeclared:{p}"' for p in missing)
        return ET.fromstring(re.sub(r"<([A-Za-z_][\w.:-]*)", lambda m: f"<{m.group(1)}{decl}", doc, count=1))


SUPPORTED_UNIT = "millimeter"


def _mesh_arrays(mesh: ET.Element):
    verts = np.array([[float(v.get("x")), float(v.get("y")), float(v.get("z"))]
                      for v in mesh.iter(CORE + "vertex")], dtype=float).reshape(-1, 3)
    tris = np.array([[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))]
                     for t in mesh.iter(CORE + "triangle")], dtype=np.int64).reshape(-1, 3)
    return verts, tris


def _rect(pts) -> bool:
    """Four points forming an axis-aligned rectangle with area."""
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        return False
    xs, ys = {x for x, _ in pts}, {y for _, y in pts}
    return len(xs) == 2 and len(ys) == 2 and set(pts) == {(x, y) for x in xs for y in ys}


class Package:
    """Read-only view of a 3MF zip plus the bits needed to rewrite it."""

    def __init__(self, path: Path):
        _need_deps()
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path)
        try:
            self.names = set(self.zip.namelist())
            rels = self._text("_rels/.rels") or ""
            m = re.search(r'Target="/?([^"]+\.model)"', rels)
            self.main_name = m.group(1) if m else "3D/3dmodel.model"
            self.main_text = self._text(self.main_name)
            if self.main_text is None:
                raise PlanError(f"{self.path.name}: no 3D model part found", "no_model", file=self.path.name)
            self._trees: dict[str, ET.Element] = {}
            self._spans = None
            self._tree(self.main_name)  # checks the unit before anything else is read
            self.settings = self._load_settings()
        except BaseException:
            self.zip.close()
            raise

    def close(self):
        self.zip.close()

    def _text(self, name: str) -> str | None:
        return self.zip.read(name).decode("utf-8") if name in self.names else None

    def _tree(self, name: str) -> ET.Element:
        if name not in self._trees:
            root = _xml(self.zip.read(name))
            unit = root.get("unit", SUPPORTED_UNIT)
            if unit != SUPPORTED_UNIT:  # coordinates would be read as mm: refuse instead of misplacing
                raise PlanError(f"{name}: 3MF unit '{unit}' is not supported; only {SUPPORTED_UNIT} files "
                                "can be arranged", "bad_unit", unit=unit)
            self._trees[name] = root
        return self._trees[name]

    def _object(self, file: str, oid: str) -> ET.Element:
        for obj in self._tree(file).iter(CORE + "object"):
            if obj.get("id") == oid:
                return obj
        raise ValueError(f"object {oid} not found in {file}")

    def _load_settings(self) -> dict:
        """Part subtypes, object names and plate membership from Orca/Bambu metadata."""
        out = {"subtypes": {}, "names": {}, "plates": {}, "plate_meta": {}, "filaments": {}}
        text = self._text("Metadata/model_settings.config")
        if not text:
            return out
        root = _xml(text)
        for obj in root.iter("object"):
            oid = obj.get("id")
            meta = {md.get("key"): md.get("value", "") for md in obj.findall("metadata")}
            if "name" in meta:
                out["names"][oid] = meta["name"]
            out["subtypes"][oid] = {p.get("id"): p.get("subtype", "normal_part")
                                    for p in obj.findall("part")}
            default = meta.get("extruder") or "1"
            out["filaments"][oid] = {
                p.get("id"): next((m.get("value") for m in p.findall("metadata") if m.get("key") == "extruder"),
                                  None) or default
                for p in obj.findall("part")} | {None: default}
        for plate in root.iter("plate"):
            meta = {m.get("key"): m.get("value") for m in plate.findall("metadata")}
            pid = _whole(meta.get("plater_id", len(out["plates"]) + 1), "plater_id")
            members = set()
            for mi in plate.findall("model_instance"):
                kv = {m.get("key"): m.get("value") for m in mi.findall("metadata")}
                members.add((kv.get("object_id"), _whole(kv.get("instance_id", 0), "instance_id")))
            out["plates"][pid] = members
            out["plate_meta"][pid] = meta
        return out

    def config(self) -> dict:
        try:
            text = self._text("Metadata/project_settings.config")
            cfg = json.loads(text) if text is not None else {}
            if isinstance(cfg, dict):
                return cfg
        except ValueError:
            pass
        raise _bad_setting("project_settings.config")

    def clearance(self, plate: int) -> float:
        """Extra gap needed when the plate prints one object at a time ("By object").

        The nozzle then lowers between finished parts, so parts must sit at least
        the extruder clearance radius apart. 0 for the usual layer-by-layer printing.
        """
        cfg = self.config()
        seq = self.settings["plate_meta"].get(plate, {}).get("print_sequence") or cfg.get("print_sequence", "")
        if str(seq).strip().lower() != "by object":
            return 0.0
        key = "extruder_clearance_radius"
        if cfg.get(key) in (None, "", []):
            key = "extruder_clearance_max_radius"
        value = cfg.get(key)
        if value in (None, "", []):
            return 0.0
        return max(_setting(v, key, 0) for v in (value if isinstance(value, list) else [value]))

    def prime_tower(self, plate: int, items: list[Item]) -> np.ndarray | None:
        """Prime tower footprint on `plate` as plate-local triangles (K, 3, 2), or None.

        Orca only builds the tower when it is enabled and the plate prints with 2+
        filaments (different filament slots or color painting). Its real depth is
        only known after slicing, so this reserves an estimate.
        """
        cfg = self.config()
        if not _flag(cfg.get("enable_prime_tower"), "enable_prime_tower"):
            return None
        printing = [it for it in items if it.printable and it.parts]
        slots = set().union(*(it.filaments for it in printing)) if printing else set()
        if len(slots) < 2 and not any(it.painted for it in printing):
            return None

        if "wipe_tower_x" not in cfg and "wipe_tower_y" not in cfg:
            return None

        def per_plate(key):
            v = cfg.get(key)
            if isinstance(v, list):
                v = v[plate - 1] if len(v) >= plate else None
            return _setting(v, key)

        x, y = per_plate("wipe_tower_x"), per_plate("wipe_tower_y")
        width = _number(cfg.get("prime_tower_width") or 35, "prime_tower_width", strict=True)
        brim = _number(cfg.get("prime_tower_brim_width") or 3, "prime_tower_brim_width")
        # ponytail: depth estimate = purge per tool change spread over the tower width,
        # at least square. Orca's sliced depth can differ; spacing + brim cover small misses.
        volume = cfg.get("filament_prime_volume") or cfg.get("prime_volume") or 45
        volume = max(_number(v, "prime volume") for v in volume) if isinstance(volume, list) else \
            _number(volume, "prime volume")
        layer = _number(cfg.get("layer_height") or 0.2, "layer_height", strict=True)
        changes = max(1, len(slots) - 1)
        depth = max(width, changes * volume / (layer * width))
        # Orca (Print::first_layer_wipe_tower_corners): local corners with the brim, rotated
        # about the tower's own origin, then moved to wipe_tower_x/y.
        local = np.array([[-brim, -brim], [width + brim, -brim], [width + brim, depth + brim], [-brim, depth + brim]])
        angle = math.radians(_number(cfg.get("wipe_tower_rotation_angle") or 0, "wipe_tower_rotation_angle",
                                     -math.inf))
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        corners = local @ rot.T + np.array([x, y])
        return np.array([corners[[0, 1, 2]], corners[[0, 2, 3]]])

    def bed(self):
        """(printable polygon, [exclude polygons]) in plate-local mm."""
        cfg = self.config()

        def points(values, key):
            return [tuple(_setting(c, key) for c in str(p).split("x")) for p in values]

        def poly(key):
            values = cfg.get(key)
            if key not in cfg or key == "bed_exclude_area" and values in (None, [], ["0x0"]):
                return None
            if not isinstance(values, list):
                raise _bad_setting(key)
            pts = points(values, key)
            try:
                if key == "printable_area":
                    return check_bed(pts)
                # Validate Orca's separate rectangles individually. A Kobra frame is one compound polygon.
                quads = [pts[i:i+4] for i in range(0, len(pts), 4)]
                if quads and all(_rect(q) for q in quads):
                    return [check_bed(q) for q in quads]
                return [check_bed(pts, simple=False)]
            except ValueError:
                raise _bad_setting(key) from None

        bed = poly("printable_area")
        excludes = poly("bed_exclude_area") or []
        # Printers whose nozzles do not all reach the whole bed (Bambu Lab H2D): OrcaSlicer arranges on the area
        # every extruder reaches, or on the whole bed when they share none. The rest of the bed is excluded here,
        # so the plate keeps its size and place.
        reach = [points(v.split(","), "extruder_printable_area") for v in cfg.get("extruder_printable_area") or []
                 if isinstance(v, str) and v.strip()]
        if bed and len(reach) > 0 and all(_rect(r) for r in reach):
            # ponytail: axis-aligned rectangles only (every profile today); other shapes are ignored, as before.
            x0, y0 = max(min(x for x, _ in r) for r in reach), max(min(y for _, y in r) for r in reach)
            x1, y1 = min(max(x for x, _ in r) for r in reach), min(max(y for _, y in r) for r in reach)
            bx0, by0 = min(x for x, _ in bed), min(y for _, y in bed)
            bx1, by1 = max(x for x, _ in bed), max(y for _, y in bed)
            if x0 < x1 and y0 < y1:
                strips = [(bx0, by0, x0, by1), (x1, by0, bx1, by1), (x0, by0, x1, y0), (x0, y1, x1, by1)]
                excludes += [[(a, b), (c, b), (c, d), (a, d)] for a, b, c, d in strips if a < c and b < d]
        return bed, excludes

    def _item_spans(self):
        """Pair each parsed build item with its start tag for byte-preserving edits."""
        if self._spans is not None:
            return self._spans
        text = COMMENT_RE.sub(lambda m: " " * len(m[0]), self.main_text)
        prefixes = _prefixes(text, CORE[1:-1])
        qname = "(" + "|".join(re.escape(f"{p}:") if p else "" for p in prefixes) + ")"
        b = re.search(rf"<{qname}build\b(?:[^>]*?/>|.*?</\1build\s*>)", text, re.S) if prefixes else None
        if not b:
            raise PlanError("3MF has no <build> section in the core namespace", "no_build")
        self._core_prefix = b[1]
        tags = list(re.finditer(rf"""<{re.escape(b[1])}item\b(?:[^"'<>]|"[^"]*"|'[^']*')*>""", b[0]))
        nodes = self._tree(self.main_name).findall(CORE + "build/" + CORE + "item")
        spans = []
        for tag, node in zip(tags, nodes):
            keys = ("objectid", "transform", "printable")
            attrs = "".join(m[0] for m in ATTR_RE.finditer(tag[0]) if m[1] in keys)
            if ET.fromstring("<x" + attrs + "/>").attrib != {k: node.get(k) for k in keys if k in node.attrib}:
                break
            spans.append((b.start() + tag.start(), b.start() + tag.end(), node))
        if len(spans) != len(tags) or len(spans) != len(nodes):
            raise PlanError("3MF <build> section uses an XML layout this plugin cannot edit safely", "build_layout")
        self._spans = spans
        return spans

    def items(self) -> list[Item]:
        out = []
        for i, (_, _, node) in enumerate(self._item_spans()):
            oid = node.get("objectid")
            item = Item(i, oid, _mat_from_3mf(node.get("transform")),
                        name=self.settings["names"].get(oid, f"object {oid}"),
                        printable=_flag(node.get("printable", "1"), "printable"))
            self._collect(self.main_name, oid, item.transform, item.parts, oid, item=item)
            out.append(item)
        return out

    def _collect(self, file, oid, mat, parts, top_oid, part_id=None, item=None):
        obj = self._object(file, oid)
        mesh = obj.find(CORE + "mesh")
        if mesh is not None:
            subtype = self.settings["subtypes"].get(top_oid, {}).get(part_id or oid, "normal_part")
            if subtype == "normal_part":
                if item is not None:
                    slots = self.settings["filaments"].get(top_oid, {})
                    item.filaments.add(_whole(slots.get(part_id or oid, slots.get(None, "1")) or 1, "extruder"))
                    item.painted |= mesh.find(f".//{CORE}triangle[@paint_color]") is not None
                v, t = _mesh_arrays(mesh)
                if len(t):
                    vw = (np.c_[v, np.ones(len(v))] @ mat.T)[:, :3]
                    parts.append((vw, t))
            return
        comps = obj.find(CORE + "components")
        for c in [] if comps is None else comps.findall(CORE + "component"):
            sub_file = (c.get(PROD + "path") or "").lstrip("/") or file
            sub_mat = mat @ _mat_from_3mf(c.get("transform"))
            self._collect(sub_file, c.get("objectid"), sub_mat, parts, top_oid, c.get("objectid"), item)

    def write(self, out: Path, new_transforms: dict[int, np.ndarray], added=(), plate: int = 1,
              overwrite: bool = True, *, stage=None):
        """Write and close. A job owns its private stage, including cleanup after interruption."""
        out = Path(out)
        tmp = stage if stage else out.with_name(f"{uuid.uuid4().hex}.tmp")
        created = False
        try:
            if not stage and not overwrite and out.exists():
                raise FileExistsError(f"{out} already exists; not overwriting it")
            replaced = {self.main_name: self._add_items(self._replace_transforms(new_transforms), added)}
            settings = self._text("Metadata/model_settings.config")
            if added and settings is not None:
                replaced["Metadata/model_settings.config"] = self._add_plate_instances(settings, added, plate)
            try:
                root = ET.fromstring(replaced[self.main_name])
                if len(replaced) > 1:
                    _xml(replaced["Metadata/model_settings.config"])
            except ET.ParseError as e:
                raise PlanError(f"Invalid output XML: {e}", "build_layout") from e
            expected = [(n.get("objectid"), _mat_to_3mf(new_transforms[i]) if i in new_transforms else n.get("transform"))
                        for i, (_, _, n) in enumerate(self._item_spans())]
            expected.extend((oid, _mat_to_3mf(m)) for oid, m in added)
            if [(n.get("objectid"), n.get("transform")) for n in root.findall(CORE + "build/" + CORE + "item")] != expected:
                raise PlanError("Output XML does not match the arrangement", "build_layout")
            with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as zout:
                created = True
                for info in self.zip.infolist():
                    data = replaced[info.filename].encode("utf-8") if info.filename in replaced else self.zip.read(info)
                    zout.writestr(info, data)
            self.zip.close()  # Windows cannot replace a file that is still open
            if stage:
                return
            if overwrite:
                tmp.replace(out)
            else:
                _publish(tmp, out)
        finally:
            self.zip.close()
            if created and not stage:
                tmp.unlink(missing_ok=True)

    def _add_items(self, text: str, added) -> str:
        """Append one <build><item> per new instance (Orca reads instances in build order)."""
        if not added:
            return text
        self._item_spans()  # sets the core prefix the build section uses
        core = self._core_prefix
        prod = [p for p in _prefixes(text, PROD[1:-1]) if p]  # production ext requires UUIDs
        uuid_attr = f' {prod[0]}:UUID="{{}}"' if prod else ""
        tags = "".join(f'\n  <{core}item objectid="{oid}"{uuid_attr.format(uuid.uuid4())} '
                       f'transform="{_mat_to_3mf(m)}" printable="1" />' for oid, m in added)
        clean = COMMENT_RE.sub(lambda m: " " * len(m.group(0)), text)
        ends = list(re.finditer(rf"</{re.escape(core)}build\s*>", clean))
        if ends:
            end = ends[-1].start()
            return text[:end] + tags + "\n " + text[end:]
        empty = re.search(rf"<{re.escape(core)}build\b[^>]*?(\s*/>)", clean)  # <build/>
        a, b = empty.span(1)
        return text[:a] + ">" + tags + f"\n </{core}build>" + text[b:]

    def _add_plate_instances(self, text: str, added, plate: int) -> str:
        """Register new instances on `plate` in model_settings.config."""
        counts: dict[str, int] = {}
        for _, _, node in self._item_spans():
            oid = node.get("objectid")
            counts[oid] = counts.get(oid, 0) + 1
        root = _xml(text)
        next_id = max((int(m.get("value")) for m in root.iter("metadata") if m.get("key") == "identify_id"
                       and (m.get("value") or "").isdigit()), default=0) + 1
        entries = []
        for oid, _ in added:
            entries.append(f'    <model_instance>\n      <metadata key="object_id" value="{oid}"/>\n'
                           f'      <metadata key="instance_id" value="{counts.get(oid, 0)}"/>\n'
                           f'      <metadata key="identify_id" value="{next_id}"/>\n    </model_instance>\n')
            counts[oid] = counts.get(oid, 0) + 1
            next_id += 1
        clean = COMMENT_RE.sub(lambda m: " " * len(m[0]), text)
        ends = list(re.finditer(r"</plate\s*>", clean))
        plates = list(root.iter("plate"))
        if not plates:
            return text
        if len(ends) == len(plates):
            for i, node in enumerate(plates):
                meta = {m.get("key"): m.get("value") for m in node.findall("metadata")}
                if _whole(meta.get("plater_id", i + 1), "plater_id") == plate:
                    end = ends[i].start()
                    return text[:end] + "".join(entries) + "  " + text[end:]
        raise PlanError(f"plate {plate} not found in model_settings.config", "plate_missing", plate=plate)

    def _replace_transforms(self, new: dict[int, np.ndarray]) -> str:
        text = self.main_text
        for i, (a, b, _) in reversed(list(enumerate(self._item_spans()))):
            if i not in new:
                continue
            tag, value = text[a:b], _mat_to_3mf(new[i])
            attr = next((m for m in ATTR_RE.finditer(tag) if m[1] == "transform"), None)
            if attr:
                tag = tag[:attr.start(2) + 1] + value + tag[attr.end(2) - 1:]
            else:
                pos = -2 if tag.endswith("/>") else -1
                tag = tag[:pos] + f' transform="{value}"' + tag[pos:]
            text = text[:a] + tag + text[b:]
        return text


# ---------------------------------------------------------------- rasterising

def _silhouette(parts) -> np.ndarray:
    """XY triangles whose union is the top-down footprint, (K, 3, 2). Vertical faces add nothing."""
    tris = np.concatenate([v[t][:, :, :2] for v, t in parts])
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    return tris[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-12]


def _hull_parts(parts) -> list:
    """`parts` replaced by their XY convex hull as one flat part (monotone chain). Orca checks
    print-by-object clearance between convex hulls, so nesting into a concave notch is refused there."""
    pts = np.unique(np.round(np.concatenate([v[:, :2] for v, _ in parts]), 6), axis=0).tolist()  # sorted by x, y

    def chain(seq):
        h = []
        for x, y in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (y - h[-2][1]) - (h[-1][1] - h[-2][1]) * (x - h[-2][0]) <= 0:
                h.pop()
            h.append((x, y))
        return h[:-1]
    ring = chain(pts) + chain(pts[::-1])
    if len(ring) < 3:  # flat as a line: nothing to fill in
        return parts
    verts = np.c_[np.array(ring), np.zeros(len(ring))]
    return [(verts, np.array([(0, i, i + 1) for i in range(1, len(ring) - 1)], dtype=np.int64))]


def _slop_polygon(reach: float = math.sqrt(2) + 0.05, run: float = 0.5 + 0.05) -> np.ndarray:
    """Convex polygon (ccw, fine pixels) containing the disc of radius `reach` widened by `run`
    to each side along y: an octagon around the disc, shifted -run and +run, hulled."""
    a = np.radians(22.5 + 45.0 * np.arange(8))  # ccw from 22.5 degrees: 2 upper, 4 sides, 2 lower
    octagon = (reach / math.cos(math.pi / 8)) * np.stack([np.cos(a), np.sin(a)], axis=1)
    return octagon + np.where(octagon[:, 1:] > 0, run, -run) * np.array([0.0, 1.0])


@functools.cache
def _slop(drawn: bool = False) -> np.ndarray:
    """SLOP in fine pixels (see _base_raster); built on first use, so the module loads without numpy.
    drawn: drawn straight at its angle (no NEAREST rotation after), a pixel whose square the part touches has its
    center within sqrt(2)/2 of the part, so half the reach covers it; the 0.5 widening along y stays (PIL's scanlines)."""
    return _slop_polygon(math.sqrt(2) / 2 + 0.05) if drawn else _slop_polygon()


def _sweeps(p: np.ndarray, q: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Segments p->q (E, 2) swept by the convex ccw polygon: (E, len(poly) + 2, 2) convex polygons.
    The arc of `poly` facing the direction of travel, between its two vertices extreme across the
    segment (both included), goes with q; the rest of the turn with p."""
    m = len(poly)
    across = np.stack([-(q - p)[:, 1], (q - p)[:, 0]], axis=1) @ poly.T  # (E, m)
    right, left = np.argmin(across, axis=1), np.argmax(across, axis=1)
    split = ((left - right) % m)[:, None]
    j = np.arange(m + 2)[None, :]
    idx = (right[:, None] + j - (j > split)) % m
    ends = np.where((j <= split)[:, :, None], q[:, None], p[:, None])
    return ends + poly[idx]


def _base_raster(tris: np.ndarray, fine: float, k: int = 1, slop: np.ndarray | None = None):
    """Square L-mode image of `tris` (relative to the part center), the center at the image middle on a corner
    of the k x k pooled cells, sized so any rotation stays inside. Every pixel centered within sqrt(2) of the
    part is set, so a NEAREST rotation still covers the rotated part (sqrt(2)/2 each way). PIL can leave centers
    up to ~0.45 px (along y) inside a polygon unset (measured), so each triangle is filled and each edge swept
    by SLOP: the sqrt(2) disc widened by 0.5 along y, 0.05 to spare."""
    slop = _slop() if slop is None else slop
    reach = float(np.abs(slop).max())
    half = int(math.ceil(np.linalg.norm(tris.reshape(-1, 2), axis=1).max() / fine + reach)) + 4
    half += -half % k
    img = Image.new("L", (2 * half, 2 * half), 0)
    draw = ImageDraw.Draw(img)
    px = tris / fine + half  # PIL pixel i spans [i, i+1): the part center is the image middle
    for tri in px.tolist():
        draw.polygon([tuple(q) for q in tri], fill=255)
    edges = np.concatenate([px[:, [0, 1]], px[:, [1, 2]], px[:, [2, 0]]])
    edges = np.where((edges[:, 0, 0] > edges[:, 1, 0])[:, None, None], edges[:, ::-1], edges)
    edges = np.unique(np.round(edges, 6).reshape(-1, 4), axis=0).reshape(-1, 2, 2)  # shared edges once
    for poly in _sweeps(edges[:, 0], edges[:, 1], slop).tolist():
        draw.polygon([tuple(q) for q in poly], fill=255)
    return img, half


def _pool(mask: np.ndarray, k: int) -> np.ndarray:
    """k x k max-pool (any). Conservative: a coarse cell is set if any fine cell is."""
    h, w = -(-mask.shape[0] // k) * k, -(-mask.shape[1] // k) * k
    m = np.pad(mask, ((0, h - mask.shape[0]), (0, w - mask.shape[1])))
    return m.reshape(h // k, k, w // k, k).any(axis=(1, 3))


DILATE_FFT_CELLS = 400  # structuring elements with more cells than this dilate by FFT (same mask, faster)


def _disc(r: int) -> np.ndarray:
    """Structuring element: integer offsets within Euclidean distance r of the center."""
    d = np.arange(-r, r + 1)
    return d[:, None] ** 2 + d[None, :] ** 2 <= r * r


def _gap_offsets(R: float) -> np.ndarray:
    """Structuring element of grid-cell offsets at which two unit cells can hold points closer
    than R cells: the gap between cells offset by (dy, dx) is hypot(max(|dy|-1, 0), max(|dx|-1, 0)).
    Dilating a footprint by it keeps every cell of another footprint at least R away. R need not
    be an integer; R = 0 keeps the cell itself only (touching allowed)."""
    if R <= 0:
        return np.ones((1, 1), bool)
    p = math.ceil(R)
    g = np.maximum(np.abs(np.arange(-p, p + 1)) - 1, 0).astype(float)
    return g[:, None] ** 2 + g[None, :] ** 2 < R * R


def _dilate_se(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Binary dilation of `mask` by the centered, odd-sized structuring element `se`. The output
    grows by the element's half size on every side. Large elements use an FFT correlation; the
    count of overlapping cells is an integer, so thresholding at 0.5 gives the identical mask."""
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    h, w = mask.shape
    if int(se.sum()) <= DILATE_FFT_CELLS or not mask.any():
        out = np.zeros((h + 2 * ph, w + 2 * pw), bool)
        for dy, dx in zip(*np.nonzero(se)):
            out[dy:dy + h, dx:dx + w] |= mask
        return out
    shape = (h + 2 * ph, w + 2 * pw)
    conv = np.fft.irfft2(np.fft.rfft2(mask.astype(np.float64), s=shape) * np.fft.rfft2(se.astype(np.float64), s=shape),
                         s=shape)
    return conv >= 0.5


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    return _dilate_se(mask, _disc(r))


@dataclass
class Shape:
    angle: float          # world rotation applied, degrees CCW
    raw: np.ndarray       # footprint cells
    kernel: np.ndarray    # footprint dilated by spacing
    pad: int              # kernel = raw offset by (pad, pad)
    cx: float             # silhouette center within kernel, cells
    cy: float
    fine: tuple | None = field(default=None, repr=False)  # (centered silhouette, res, spacing): see _fine

    @property
    def coarse(self) -> np.ndarray:  # kernel on the 2x coarser screening grid
        if not hasattr(self, "_coarse"):
            self._coarse = _pool(self.kernel, 2)
        return self._coarse


def _z_angle(transform: np.ndarray) -> float:
    """Current rotation about Z, degrees CCW."""
    return math.degrees(math.atan2(transform[1, 0], transform[0, 0]))


def _xy_box(item: Item):
    xy = np.concatenate([v[:, :2] for v, _ in item.parts])
    return xy.min(0), xy.max(0)


def _center(item: Item) -> np.ndarray:
    lo, hi = _xy_box(item)
    return (lo + hi) / 2


def _footprint_key(item: Item):
    """Items with equal keys have the same footprints: same object, same transform up to translation."""
    return item.object_id, item.transform[:3, :3].tobytes()


def _shapes(item: Item, p: Params, tick=None):
    """Candidate footprints of an item, one per rotation.

    The margin is derived, not stacked: the fine raster (res/4) already covers the part after
    a NEAREST rotation (_base_raster), pooling with "any" keeps it a superset, and the kernel adds
    exactly the cell offsets that could bring two parts closer than `spacing` (_gap_offsets).
    """
    center = _center(item)
    tris = _silhouette(item.parts) - center
    k = 4  # supersampling: rotate a fine image, then pool k x k blocks into one grid cell
    base, half = _base_raster(tris, p.res / k, k)
    gap = _gap_offsets(p.spacing / p.res)
    pad = gap.shape[0] // 2
    angles = [0.0]
    if p.step > 0:  # absolute multiples of step (so parts can land axis-aligned), plus "as is"
        current = _z_angle(item.transform)
        angles += sorted({round((a - current) % 360, 6) for a in np.arange(0, 360, p.step)} - {0.0})
    out = []
    for a in angles:
        if tick:
            tick()
        # image rows run +y, so PIL's on-screen CCW is world CW: negate
        img = base.rotate(-float(a), resample=Image.NEAREST, fillcolor=0)
        m = np.array(img.reduce(k)) > 0  # box mean > 0 == any fine pixel set
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        m = m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        c = half / k  # part center in pooled cells
        out.append(Shape(float(a), m, _dilate_se(m, gap), pad, c - cols[0] + pad, c - rows[0] + pad,
                         (tris, p.res, p.spacing)))
    return center, out


def _fine(s: Shape, k: int):
    """The part of `s` drawn straight at its angle on pixels k times finer than a cell, every pixel it
    touches set (_slop(drawn=True)): (mask, cy, cx), the part's center in mask pixels from its corner."""
    tris, res, _ = s.fine
    a = math.radians(s.angle)
    img, half = _base_raster(tris @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]),
                             res / k, slop=_slop(drawn=True))
    m = np.array(img) > 0
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], half - rows[0], half - cols[0]


def _phase(s: Shape, f: np.ndarray, cy: float, cx: float, k: int, gap: np.ndarray, py: int, px: int):
    """The fine mask `f` (center (cy, cx) in its pixels) with its corner (py, px) fine pixels into a cell,
    0 <= py, px < k, as a Shape on the cell grid: pooled "any" (a superset of the part), center at the
    fraction. Returns (shape, r0, c0): the cell where the pooled mask was cropped."""
    h, w = f.shape
    m = np.zeros((h + k, w + k), bool)
    m[py:py + h, px:px + w] = f
    raw = _pool(m, k)
    rows, cols = np.flatnonzero(raw.any(1)), np.flatnonzero(raw.any(0))
    r0, c0 = int(rows[0]), int(cols[0])
    raw = raw[r0:rows[-1] + 1, c0:cols[-1] + 1]
    return Shape(s.angle, raw, _dilate_se(raw, gap), s.pad, (cx + px) / k - c0 + s.pad, (cy + py) / k - r0 + s.pad), r0, c0


def _bed_grid(poly, excludes, res, obstacles=(), margin=0.0):
    """Blocked-cell grid of the plate. `obstacles` are (K,3,2) plate-local triangles that stay put; `margin` mm
    along the bed edge stays free."""
    xs, ys = zip(*poly)
    origin = np.array([min(xs), min(ys)])
    nx = int(math.floor((max(xs) - origin[0]) / res))
    ny = int(math.floor((max(ys) - origin[1]) / res))
    img = Image.new("1", (nx, ny), 0)
    draw = ImageDraw.Draw(img)
    to_px = lambda pts: [((x - origin[0]) / res - 0.5, (y - origin[1]) / res - 0.5) for x, y in pts]
    draw.polygon(to_px(poly), fill=1)
    for ex in excludes:
        draw.polygon(to_px(ex), fill=0, outline=0)
    for tris in obstacles:
        for tri in tris.tolist():
            draw.polygon(to_px(tri), fill=0, outline=0)
    blocked = ~np.array(img, dtype=bool)
    if margin > 0:  # grow the outside inward; exclusions and obstacles keep their size
        r = math.ceil(margin / res)
        edge = Image.new("1", (nx + 2 * r, ny + 2 * r), 0)
        ImageDraw.Draw(edge).polygon([(x + r, y + r) for x, y in to_px(poly)], fill=1)
        blocked |= _dilate(~np.array(edge, dtype=bool), r)[2 * r:2 * r + ny, 2 * r:2 * r + nx]
    return origin, _dilate(blocked, 1)[1:-1, 1:-1]  # +1 cell margin against raster slop


# ---------------------------------------------------------------- nesting

def _hits(occ_f, occ_shape, kernel: np.ndarray) -> np.ndarray:
    """True where the kernel, top-left at [y, x], overlaps an occupied cell. Kernel must fit."""
    ny, nx = occ_shape
    kh, kw = kernel.shape
    kf = np.fft.rfft2(kernel.astype(np.float32), s=occ_shape)
    return np.fft.irfft2(occ_f * np.conj(kf), s=occ_shape)[: ny - kh + 1, : nx - kw + 1] >= 0.5


def _best_position(occ_f, occ_shape, kernel: np.ndarray, bbox, holes_f=None, again=None):
    """Free top-left (x, y) of `kernel` keeping the layout's box smallest. Ties: most kernel inside `holes_f`
    (rfft2 of enclosed free cells: rings and frames), then fewest in-hole spots ruled out for an identical next
    part (`again`, its _forbidden offsets), then lowest x + y."""
    ny, nx = occ_shape
    kh, kw = kernel.shape
    if kh > ny or kw > nx:
        return None
    hits = _hits(occ_f, occ_shape, kernel)
    x0, y0, x1, y1 = bbox or (nx, ny, 0, 0)  # first part: plain footprint area
    xs, ys = np.arange(nx - kw + 1), np.arange(ny - kh + 1)
    w = np.maximum(x1, xs + kw) - np.minimum(x0, xs)
    h = np.maximum(y1, ys + kh) - np.minimum(y0, ys)
    score = np.outer(h, w).astype(np.float32) + 1e-3 * (ys[:, None] + xs[None, :])
    score[hits] = np.inf
    i = int(np.argmin(score))
    y, x = divmod(i, score.shape[1])
    if not np.isfinite(score[y, x]):
        return None
    if holes_f is not None:
        area = np.outer(h, w)
        ties = ~hits & (area == area[y, x])  # same box: only the tie-break may change
        inside = np.fft.irfft2(holes_f * np.conj(np.fft.rfft2(kernel.astype(np.float32), s=occ_shape)),
                               s=occ_shape)[: ny - kh + 1, : nx - kw + 1]
        inside = np.where(ties, np.round(inside), -1.0)
        if inside.max() >= 1:
            top = inside == inside.max()
            if again is not None:  # one step ahead: the spot that takes fewest spots from the next part
                fh, fw = again.shape[0] // 2, again.shape[1] // 2
                spots = np.pad(top.astype(np.float32), ((fh, fh), (fw, fw)))
                blocked = np.fft.irfft2(np.fft.rfft2(spots) * np.conj(np.fft.rfft2(again.astype(np.float32), s=spots.shape)),
                                        s=spots.shape)[: top.shape[0], : top.shape[1]]
                blocked = np.where(top, np.round(blocked), np.inf)
                top = blocked == blocked.min()
            y, x = divmod(int(np.argmin(np.where(top, score, np.inf))), score.shape[1])
    return float(score[y, x]), x, y


CHECK_EVERY = 0.5  # s: longest silence between cancellation checkpoints inside long inner loops


def _checkpoints(progress):
    """`progress` that remembers its last message, with `.tick()`: repeats that message once
    CHECK_EVERY seconds have passed, so loops over hundreds of angles still reach a cancellation
    point without flooding the panel. None stays None."""
    if progress is None or hasattr(progress, "tick"):
        return progress
    last = [None, time.monotonic()]

    def report(i, n, msg):
        last[0], last[1] = (i, n, msg), time.monotonic()
        progress(i, n, msg)

    def tick():
        if last[0] is not None and time.monotonic() - last[1] >= CHECK_EVERY:
            report(*last[0])
    report.tick = tick
    return report


def _tick(progress):
    return getattr(progress, "tick", None)


def nest(items: list[Item], blocked: np.ndarray, p: Params, progress=None):
    """Place items largest-first.

    Returns ({item.index: (shape, x, y, center)}, [unplaced items], [copies]); copies
    (fill mode only) are (source item, shape, x, y, center).
    """
    if not items:
        return {}, [], []
    progress = _checkpoints(progress)
    prepared, cache = [], {}
    for n, it in enumerate(items):
        key = _footprint_key(it)
        if key not in cache:  # identical copies share footprints
            if progress:
                progress(n, len(items), Phase(f"Footprint {it.name}", "footprint", it.name))
            cache[key] = _shapes(it, p, _tick(progress))[1]
        prepared.append((it, _center(it), cache[key]))
    prepared.sort(key=lambda t: -int(t[2][0].raw.sum()))
    placed, failed, bbox, occ = _place(prepared, blocked.astype(float), progress=progress)
    if failed:  # interlocking parts depend on who goes first: one retry with the left-over parts first
        left = {id(it) for it in failed}
        retry = [e for e in prepared if id(e[0]) in left] + [e for e in prepared if id(e[0]) not in left]
        if [_footprint_key(e[0]) for e in retry] != [_footprint_key(e[0]) for e in prepared]:
            alt = _place(retry, blocked.astype(float), progress=progress)
            if len(alt[1]) < len(failed):
                placed, failed, bbox, occ = alt
    copies = []
    if failed or p.fill:  # greedy left parts over, or fill: see if a repeating pattern does better
        alt = _lattice_layout(prepared, blocked, p, progress)
        # originals first: never trade a placed part for copies
        if alt and (len(alt[0]), len(alt[2])) > (len(placed), 0):
            placed, failed, copies, bbox = alt
        elif p.fill and placed:
            copies = _fill([e for e in prepared if e[0].index in placed], occ, bbox, progress, p.copies)
    if failed or (p.fill and len(copies) < p.copies):
        # Lattice area is only a proxy: an equally populated orthogonal grid can leave room
        # for more parts in its remaining band. Compare complete layouts, not tile density.
        alt = _orthogonal_layout(prepared, blocked, p, progress)
        if alt and (len(alt[0]), len(alt[2])) > (len(placed), len(copies)):
            placed, failed, copies, bbox = alt
    if p.center and placed:
        if copies:  # a fill that stopped at the copy limit is a corner cluster: centre it like any layout
            spots = [(s, x, y) for s, x, y, _ in placed.values()] + [(s, x, y) for _, s, x, y, _ in copies]
            bbox = (min(x for _, x, _ in spots), min(y for _, _, y in spots),
                    max(x + s.kernel.shape[1] for s, x, _ in spots), max(y + s.kernel.shape[0] for s, _, y in spots))
        _center_layout(placed, blocked, bbox, copies)
    return placed, failed, copies


def _fill(prepared, occ, bbox, progress=None, limit=MAX_COPIES, pattern=None):
    """Add copies round-robin until no object fits; an object that no longer fits drops out. `pattern` = (lead
    item, center, [(shape, x, y)] spots, fits): the lead object's turns take its pattern's next free spot first."""
    spots = iter(pattern[2] if pattern else ())

    def next_spot(it):
        if pattern and it.object_id == pattern[0].object_id:
            for s, x, y in spots:
                if pattern[3](s, x, y):
                    return pattern[0], pattern[1], (s, x, y)
        return None
    seen, active = set(), []
    for entry in prepared:  # one entry per object, largest first
        if entry[0].object_id not in seen:
            seen.add(entry[0].object_id)
            active.append(entry)
    copies = []
    while active and len(copies) < limit:
        still = []
        for it, center, shapes in active:
            if len(copies) >= limit:
                break
            if progress:
                progress(len(copies), len(copies) + len(active), Phase(f"Filling: {len(copies)} copies added", "fill",
                                                                       counted=False))
            src, src_center, best = next_spot(it) or (it, center, _try_place(shapes, occ, bbox, _tick(progress)))
            if best is None:
                continue
            s, x, y = best
            bbox = _stamp(occ, s, x, y, bbox)
            copies.append((src, s, x, y, src_center))
            still.append((it, center, shapes))
        active = still
    return copies


SCREEN_KEEP = 8  # angles re-checked at full precision after the coarse screen


def _screen(shapes: list[Shape], occ: np.ndarray, bbox, tick=None) -> list[Shape]:
    """Screen every angle on a 2x coarser grid, keep the best few and the current one. If none fits coarsely
    (pessimistic), all are tried at full precision: a narrow slot may take only one odd angle."""
    if len(shapes) <= SCREEN_KEEP:
        return shapes
    occ_c = _pool(occ > 0, 2)
    occ_cf = np.fft.rfft2(occ_c.astype(np.float32))
    bbox_c = None if bbox is None else (bbox[0] // 2, bbox[1] // 2, -(-bbox[2] // 2), -(-bbox[3] // 2))
    scored = []
    for i, s in enumerate(shapes):
        if tick:
            tick()
        r = _best_position(occ_cf, occ_c.shape, s.coarse, bbox_c)
        if r:
            scored.append((r[0], i))
    if not scored:
        return shapes
    keep = {0} | {i for _, i in sorted(scored)[:SCREEN_KEEP]}
    return [shapes[i] for i in sorted(keep)]


def _try_place(shapes: list[Shape], occ: np.ndarray, bbox, tick=None, holes=None, again=False):
    """Best (shape, x, y) for one part on the current occupancy, or None. `holes`: bool grid
    of cells enclosed by placed parts; `again`: an identical part is placed next (see _best_position)."""
    occ_f = np.fft.rfft2(occ.astype(np.float32))
    holes_f = None
    if holes is not None and holes.any():
        free = holes & ~(occ > 0)
        holes_f = np.fft.rfft2(free.astype(np.float32)) if free.any() else None
    best = None
    for s in _screen(shapes, occ, bbox, tick):
        if tick:
            tick()
        r = _best_position(occ_f, occ.shape, s.kernel, bbox, holes_f,
                           _forbidden(s) if again and holes_f is not None else None)
        # shapes[0] is the current rotation; others must win by 1% (beats raster noise)
        if r and (best is None or r[0] < best[0] * 0.99):
            best = (r[0], s, r[1], r[2])
    return None if best is None else best[1:]


def _stamp(occ: np.ndarray, s: Shape, x: int, y: int, bbox):
    """Mark a placed part as occupied; return the grown layout bbox."""
    h, w = s.raw.shape
    rx, ry = x + s.pad, y + s.pad
    occ[ry:ry + h, rx:rx + w] = np.maximum(occ[ry:ry + h, rx:rx + w], s.raw)
    kh, kw = s.kernel.shape
    return (x, y, x + kw, y + kh) if bbox is None else (
        min(bbox[0], x), min(bbox[1], y), max(bbox[2], x + kw), max(bbox[3], y + kh))


def _enclosed(mask: np.ndarray) -> np.ndarray:
    """Empty cells of `mask` that cannot reach its border: through-holes and closed pockets."""
    free = ~mask
    reach = np.zeros_like(free)
    reach[[0, -1], :] = free[[0, -1], :]
    reach[:, [0, -1]] |= free[:, [0, -1]]
    while True:  # 4-connected flood from the border, one ring of cells per step
        grow = reach.copy()
        grow[1:] |= reach[:-1]
        grow[:-1] |= reach[1:]
        grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]
        grow &= free
        if np.array_equal(grow, reach):
            return free & ~reach
        reach = grow


def _place(prepared, occ, bbox=None, progress=None):
    """One greedy pass in the given order onto `occ` (updated in place).

    Returns (placed, failed, bbox, occupancy).
    """
    placed, failed = {}, []
    holes = np.zeros(occ.shape, bool)  # inside placed parts' rings, frames and closed pockets
    for n, (it, center, shapes) in enumerate(prepared):
        if progress:
            progress(n, len(prepared), Phase(f"Placing {it.name}", "place", it.name))
        again = n + 1 < len(prepared) and prepared[n + 1][2] is shapes  # identical copies share shapes
        best = _try_place(shapes, occ, bbox, _tick(progress), holes, again)
        if best is None:
            failed.append(it)
            continue
        s, x, y = best
        bbox = _stamp(occ, s, x, y, bbox)
        if not hasattr(s, "holes"):
            s.holes = _enclosed(s.raw)
        h, w = s.raw.shape
        holes[y + s.pad:y + s.pad + h, x + s.pad:x + s.pad + w] |= s.holes
        placed[it.index] = (s, x, y, center)
    return placed, failed, bbox, occ


# ---------------------------------------------------------------- lattice

LATTICE_STEP = 15.0  # degrees between the rotations tried for a repeating pattern
LATTICE_DIRS = 36    # first-neighbour directions tried per rotation, over a half turn
LATTICE_TOP = 6      # densest patterns per rotation that get counted on the bed
PAIR_TOP = 2         # twin offsets per rule (smallest pair box, most shared halo) tried per rotation
FINE_TOP = 2         # rotations whose pattern is measured again on fine pixels; every direction is counted there
LATTICE_FINE = 8     # fine pixels per cell side for that, at most
LATTICE_FINE_PX = 480        # ... and at most this many fine pixels across the part with its spacing
LATTICE_FINE_CELLS = 1 << 24  # ... and on the bed (fine pixels in all)


def _lattice_layout(prepared, blocked, p: Params, progress=None):
    """Tile the largest group of identical parts (same _footprint_key) in a repeating pattern, the rest greedily
    in the gaps. Returns (placed, failed, copies, bbox) like the greedy pass, or None."""
    groups: dict = {}
    for entry in prepared:
        groups.setdefault(_footprint_key(entry[0]), []).append(entry)
    group = max(groups.values(), key=lambda g: len(g) * int(g[0][2][0].raw.sum()))
    if len(group) < 2 and not p.fill:
        return None
    lead, center, shapes = group[0]
    current = _z_angle(lead.transform)
    grid = p.step * math.ceil(LATTICE_STEP / p.step) if p.step > 0 else 360.0
    tried = [s for i, s in enumerate(shapes)
             if i == 0 or (round(current + s.angle, 6) % 360 < 180 and abs(math.remainder(current + s.angle, grid)) < 1e-6)]
    need = p.copies + len(group) if p.fill else len(group)
    occ = blocked.astype(float)
    twins = {}
    if p.step > 0:  # a part and its half-turn twin can nest closer than two copies facing the same way
        by_angle = {round(s.angle % 360, 4): s for s in shapes}
        twins = {id(s): by_angle.get(round((s.angle + 180.0) % 360, 4)) for s in tried}
    found = _lattice(tried, occ, need, progress, twins)
    if not found:
        return None
    if len(found) > 1:  # rank the patterns by the group alone: its copies on the pattern and in its gaps
        solo = [e for e in prepared if any(e is g for g in group)]
        trials = [_pattern_layout(solo, group, blocked, p, spots, progress) for spots in found]
        i = max(range(len(found)), key=lambda i: (len(trials[i][0]), len(trials[i][2])))  # ties: the first
        if len(solo) == len(prepared):
            return trials[i]
        found = [found[i]]
    return _pattern_layout(prepared, group, blocked, p, found[0], progress)


def _orthogonal_layout(prepared, blocked, p: Params, progress=None):
    """At most two axis grids as finalists, gaps then filled normally: the densest lattice can drift and spoil
    a row. Pitches and spots use the conservative collision masks; spacing is never relaxed."""
    if not prepared:
        return None
    groups: dict = {}
    for entry in prepared:
        groups.setdefault(_footprint_key(entry[0]), []).append(entry)
    group = max(groups.values(), key=lambda g: len(g) * int(g[0][2][0].raw.sum()))
    if len(group) < 2 and not p.fill:
        return None
    lead, _, shapes = group[0]
    current = _z_angle(lead.transform)
    tried, axes = [], set()
    for s in shapes:
        world = current + s.angle
        if p.step > 0 and abs(math.remainder(world, 90.0)) >= 1e-6:
            continue
        axis = round(world / 90) % 2
        if axis not in axes:
            tried.append(s)
            axes.add(axis)
    occ_f = np.fft.rfft2(blocked.astype(np.float32))
    best = None
    for n, s in enumerate(tried):
        if progress:
            progress(n, len(tried), Phase("Trying repeating patterns", "patterns"))
        kh, kw = s.kernel.shape
        if (not s.raw.size or not s.raw.any() or not kh or not kw or not s.kernel.any()
                or kh > blocked.shape[0] or kw > blocked.shape[1] or 4 * kh * kw > blocked.size):
            continue
        forb = _forbidden(s)
        cy, cx = forb.shape[0] // 2, forb.shape[1] // 2
        # Nonempty masks forbid their own center and have a clear distant boundary.
        # Keep positive pitches even if an unexpected/degenerate mask violates that contract.
        ys, xs = np.flatnonzero(~forb[cy + 1:, cx]), np.flatnonzero(~forb[cy, cx + 1:])
        if not len(ys) or not len(xs):
            continue
        py, px = int(ys[0]) + 1, int(xs[0]) + 1
        v1, v2 = (py, 0), (0, px)
        if not _clear(forb, v1, v2):
            continue
        valid = ~_hits(occ_f, blocked.shape, s.kernel)
        if not valid.any():
            continue
        spots = [(s, x, y) for y, x in _lattice_spots(valid, v1, v2)]
        trial = _pattern_layout(prepared, group, blocked, p, spots, progress)
        if best is None or (len(trial[0]), len(trial[2])) > (len(best[0]), len(best[2])):
            best = trial
        if len(best[0]) == len(prepared) and len(best[2]) == (p.copies if p.fill else 0):
            break  # no finalist can beat all originals plus the requested copy limit
    return best


def _pattern_layout(prepared, group, blocked, p: Params, spots, progress=None):
    """The group's originals on the first spots of the pattern, the other parts placed greedily,
    then (fill) the round-robin copies. Returns (placed, failed, copies, bbox)."""
    (lead, center, _), occ = group[0], blocked.astype(float)
    mine = np.zeros(occ.shape, bool)  # cells of pattern copies: they keep the spacing by the pattern's pitch

    # Copies of one pattern are not checked against each other here: they are spaced by the pattern itself
    # (_bases/_clear on the coarse or fine outline), and every spot comes from that one pattern.
    def fits(s, x, y):  # spots are valid by construction; this guard keeps out every other part and obstacle
        kh, kw = s.kernel.shape
        ok = not ((occ[y:y + kh, x:x + kw] > 0) & ~mine[y:y + kh, x:x + kw])[s.kernel].any()
        if ok:  # the caller stamps it now
            h, w = s.raw.shape
            mine[y + s.pad:y + s.pad + h, x + s.pad:x + s.pad + w] |= s.raw
        return ok

    rest, placed, copies, bbox = list(group), {}, [], None
    for s, x, y in spots[:len(group)]:
        if fits(s, x, y):
            it, c, _ = rest.pop(0)
            placed[it.index] = (s, x, y, c)
            bbox = _stamp(occ, s, x, y, bbox)
    others = rest + [e for e in prepared if all(e is not g for g in group)]
    more, failed, bbox, occ = _place(others, occ, bbox, progress)  # originals before any copies
    placed.update(more)
    if p.fill and placed:
        pattern = (lead, center, spots[len(group):], fits) if lead.index in placed else None
        copies = _fill([e for e in prepared if e[0].index in placed], occ, bbox, progress, p.copies, pattern)
    return placed, failed, copies, bbox


def _lattice(shapes: list[Shape], occ: np.ndarray, need: int, progress=None, twins=None):
    """Best repeating patterns of one shape, each [(shape, x, y)] nearest the origin first: the fine-pixel one if
    it counts more, then the best on cells; [] if none fits. With `twins` (id(shape) to its half-turn twin),
    nested pairs compete per part, winning only with more parts or a strictly smaller cell per part."""
    ny, nx = occ.shape
    occ_f = np.fft.rfft2(occ.astype(np.float32))
    tick = _tick(progress)
    best, spots, ranked = (0, 0), [], []
    for n, s in enumerate(shapes):
        if progress:
            progress(n, len(shapes), Phase("Trying repeating patterns", "patterns"))
        kh, kw = s.kernel.shape
        if kh > ny or kw > nx or 4 * kh * kw > ny * nx:  # big parts: few copies fit, greedy does fine
            continue
        valid = ~_hits(occ_f, occ.shape, s.kernel)
        if valid.any():
            for v1, v2, area in _bases(_forbidden(s)):
                found = _lattice_spots(valid, v1, v2)
                key = (min(len(found), need), -area)
                ranked.append((key, n))
                if key > best:
                    best, spots = key, [(s, x, y) for y, x in found]
        twin = (twins or {}).get(id(s))
        if twin is None or _half_turn_symmetric(s, twin):  # a symmetric part's pairs are its plain pattern
            continue
        for m, (ay, ax), (by, bx) in _pair_motifs(s, twin, occ.shape):
            if tick:
                tick()
            valid = ~_hits(occ_f, occ.shape, m.kernel)
            if not valid.any():
                continue
            for v1, v2, area in _bases(_forbidden(m)):
                found = _lattice_spots(valid, v1, v2)
                key = (min(2 * len(found), need), -area / 2)
                if key > best:
                    best, spots = key, [t for y, x in found for t in ((s, x + ax, y + ay), (twin, x + bx, y + by))]
    # The most promising rotations again, with the pitch measured on fine pixels (_fine_lattice). It must
    # fit more copies to win: with as many, the looser pattern leaves more room for parts placed after it.
    fine, fine_spots = (best[0] + 1, -math.inf), []
    for n in list(dict.fromkeys(n for _, n in sorted(ranked, reverse=True)))[:FINE_TOP]:
        if best[0] >= need or (fine_spots and fine[0] >= need):  # enough copies already
            break
        if shapes[n].fine is not None:
            key, found = _fine_lattice(shapes[n], occ_f, occ.shape, need, tick)
            if key > fine:
                fine, fine_spots = key, found
    # The fine pattern counts more copies, but the coarse one (pairs, maybe) can leave gaps that take
    # more by search: T-parts at 90° steps on 220 mm, 54 on the fine pattern, 59 on the pair one.
    return [c for c in (fine_spots, spots) if c]


def _fine_lattice(s: Shape, occ_f, occ_shape, need: int, tick=None):
    """Densest repeating pattern of `s`, its pitch measured on pixels up to LATTICE_FINE times finer than a cell.
    On cells each copy rounds out to whole cells, which over small parts costs a row (24 mm discs on a 220 mm
    bed: 8 rows, not 9). Copies still go on the cell grid (_phase), checked like any part. Every direction is
    counted: on a bounded bed the pattern square to its edges often fits more. Returns ((count, -area), spots)."""
    ny, nx = occ_shape
    k = min(LATTICE_FINE, LATTICE_FINE_PX // max(s.kernel.shape), math.isqrt(LATTICE_FINE_CELLS // ((ny + 2) * (nx + 2))))
    if k < 2:
        return (0, 0), []
    _, res, spacing = s.fine
    f, cy, cx = _fine(s, k)
    gap_f = _gap_offsets(spacing / res * k)
    bases = _bases(_forbidden(Shape(s.angle, f, _dilate_se(f, gap_f), gap_f.shape[0] // 2, 0.0, 0.0)), LATTICE_DIRS)
    if not bases:
        return (0, 0), []
    gap = _gap_offsets(spacing / res)
    valid = np.zeros(((ny + 2) * k, (nx + 2) * k), bool)  # by fine top-left of `f`, one cell of margin
    phases = {}
    for py in range(k):
        for px in range(k):
            ph, r0, c0 = _phase(s, f, cy, cx, k, gap, py, px)
            kh, kw = ph.kernel.shape
            if kh > ny or kw > nx:
                continue
            ok = ~_hits(occ_f, occ_shape, ph.kernel)
            # kernel corner (y, x) of this phase puts f's corner at fine row (y + pad - r0 + 1) * k + py
            y0, x0 = (s.pad - r0 + 1) * k + py, (s.pad - c0 + 1) * k + px
            valid[y0:y0 + ok.shape[0] * k:k, x0:x0 + ok.shape[1] * k:k] = ok
            phases[py, px] = ph, r0, c0
    best, spots = (0, 0), []
    if not valid.any():
        return best, spots
    for v1, v2, area in bases:
        if tick:
            tick()
        found = _lattice_spots(valid, v1, v2)
        key = (min(len(found), need), -area / (k * k))
        if key > best:
            best, spots = key, found
        if best[0] >= need:
            break
    out = []
    for Y, X in spots:
        ph, r0, c0 = phases[Y % k, X % k]
        out.append((ph, X // k - s.pad + c0 - 1, Y // k - s.pad + r0 - 1))
    return best, out


def _half_turn_symmetric(a: Shape, b: Shape) -> bool:
    """`b` (a turned half a turn) has the same footprint as `a`, up to 1% raster noise."""
    return a.raw.shape == b.raw.shape and (a.raw != b.raw).sum() <= 0.01 * a.raw.sum()


def _pair_motifs(a: Shape, b: Shape, bed_shape):
    """Nested pairs of `a` and twin `b` as Shapes: [(motif, a's kernel corner, b's)]. b sits on the raster no-fit
    boundary: the PAIR_TOP smallest pair boxes and the PAIR_TOP most overlapping halos."""
    ny, nx = bed_shape
    ah, aw = a.kernel.shape
    bh, bw = b.kernel.shape
    if a.pad != b.pad or 4 * (ah * aw + bh * bw) > ny * nx:
        return []
    canvas = np.zeros((ah + 2 * bh, aw + 2 * bw), np.float32)  # b's kernel corner at [bh + dy, bw + dx]
    canvas[bh + a.pad:bh + a.pad + a.raw.shape[0], bw + a.pad:bw + a.pad + a.raw.shape[1]] = a.raw
    forb = _hits(np.fft.rfft2(canvas), canvas.shape, b.kernel)
    near = np.zeros_like(forb)
    near[1:] |= forb[:-1]
    near[:-1] |= forb[1:]
    near[:, 1:] |= forb[:, :-1]
    near[:, :-1] |= forb[:, 1:]
    ys, xs = np.nonzero(~forb & near)
    if not len(ys):
        return []
    dy, dx = ys - bh, xs - bw
    box = (np.maximum(ah, dy + bh) - np.minimum(0, dy)) * (np.maximum(aw, dx + bw) - np.minimum(0, dx))
    canvas[:] = 0
    canvas[bh:bh + ah, bw:bw + aw] = a.kernel
    shared = np.fft.irfft2(np.fft.rfft2(canvas) * np.conj(np.fft.rfft2(b.kernel.astype(np.float32), s=canvas.shape)),
                           s=canvas.shape)[ys, xs]
    pick = list(np.argsort(box, kind="stable")[:PAIR_TOP]) + list(np.argsort(-shared, kind="stable")[:PAIR_TOP])
    out, seen = [], set()
    for i in pick:
        t = (int(dy[i]), int(dx[i]))
        if t in seen:
            continue
        seen.add(t)
        y0, x0 = min(0, t[0]), min(0, t[1])
        H, W = max(ah, t[0] + bh) - y0, max(aw, t[1] + bw) - x0
        if H > ny or W > nx:
            continue
        ay, ax, by, bx = -y0, -x0, t[0] - y0, t[1] - x0
        ker = np.zeros((H, W), bool)
        ker[ay:ay + ah, ax:ax + aw] |= a.kernel
        ker[by:by + bh, bx:bx + bw] |= b.kernel
        raw = np.zeros((H, W), bool)
        p = a.pad
        raw[ay + p:ay + p + a.raw.shape[0], ax + p:ax + p + a.raw.shape[1]] |= a.raw
        raw[by + p:by + p + b.raw.shape[0], bx + p:bx + p + b.raw.shape[1]] |= b.raw
        out.append((Shape(a.angle, raw[p:H - p, p:W - p] if p else raw, ker, p, 0.0, 0.0), (ay, ax), (by, bx)))
    return out


def _forbidden(s: Shape) -> np.ndarray:
    """Offsets at which a second copy would hit the first one.

    Bool (2kh+1, 2kw+1); element [kh + dy, kw + dx] is offset (dy, dx) between the two kernels.
    """
    kh, kw = s.kernel.shape
    h, w = s.raw.shape
    occ = np.zeros((3 * kh, 3 * kw), np.float32)
    occ[kh + s.pad:kh + s.pad + h, kw + s.pad:kw + s.pad + w] = s.raw
    return _hits(np.fft.rfft2(occ), occ.shape, s.kernel)


def _clip(dst_shape, src_shape, oy: int, ox: int):
    """(dst, src) slices that paste src at [oy, ox] into dst, cut to fit; None if disjoint."""
    y0, x0 = max(oy, 0), max(ox, 0)
    y1, x1 = min(oy + src_shape[0], dst_shape[0]), min(ox + src_shape[1], dst_shape[1])
    if y0 >= y1 or x0 >= x1:
        return None
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox))


def _bases(forb: np.ndarray, top: int = LATTICE_TOP):
    """Densest lattice bases ((dy, dx), (dy, dx), cell area) of one shape: v1 the nearest free offset in each of
    LATTICE_DIRS directions, v2 the free offset clear of the row along v1 with the smallest cell area."""
    fh, fw = forb.shape
    cy, cx = fh // 2, fw // 2
    near = np.zeros_like(forb)
    near[1:] |= forb[:-1]
    near[:-1] |= forb[1:]
    near[:, 1:] |= forb[:, :-1]
    near[:, :-1] |= forb[:, 1:]
    ys, xs = np.nonzero(~forb & near)
    dy, dx = ys - cy, xs - cx
    half = (dy > 0) | ((dy == 0) & (dx > 0))
    dy, dx = dy[half], dx[half]
    if not len(dy):
        return []
    bins = np.minimum((np.arctan2(dy, dx) / np.pi * LATTICE_DIRS).astype(int), LATTICE_DIRS - 1)
    order = np.lexsort((dy * dy + dx * dx, bins))
    first = order[np.r_[True, bins[order][1:] != bins[order][:-1]]]
    gy, gx = np.mgrid[-(fh - 1):fh, -(fw - 1):fw]  # v2 search box: twice the forbidden box
    out = {}
    for a, b in zip(dy[first].tolist(), dx[first].tolist()):
        row = np.zeros(gy.shape, bool)  # offsets that hit any copy in the row k * v1
        k_max = min(2 * fh // abs(a) if a else 10**9, 2 * fw // abs(b) if b else 10**9)
        for k in range(-k_max, k_max + 1):
            cut = _clip(row.shape, forb.shape, fh - 1 - cy + k * a, fw - 1 - cx + k * b)
            if cut:
                row[cut[0]] |= forb[cut[1]]
        area = np.abs(a * gx - b * gy)
        area[row | (area == 0)] = np.iinfo(area.dtype).max
        for _ in range(3):  # the smallest cell may still clash two rows away; try the next
            i = int(np.argmin(area))
            if area.flat[i] == np.iinfo(area.dtype).max:
                break
            v1, v2 = _reduce((a, b), (int(gy.flat[i]), int(gx.flat[i])))
            if _clear(forb, v1, v2):
                out.setdefault((v1, v2), int(area.flat[i]))
                break
            area.flat[i] = np.iinfo(area.dtype).max
    return [(v1, v2, a) for (v1, v2), a in sorted(out.items(), key=lambda t: t[1])[:top]]


def _reduce(u, v):
    """Lagrange-reduce a 2D lattice basis: same lattice, shortest vectors."""
    dot = lambda p, q: p[0] * q[0] + p[1] * q[1]
    while True:
        if dot(u, u) > dot(v, v):
            u, v = v, u
        m = round(dot(u, v) / dot(u, u))
        if m == 0:
            return u, v
        v = (v[0] - m * u[0], v[1] - m * u[1])


def _clear(forb: np.ndarray, v1, v2) -> bool:
    """No two copies of the lattice v1, v2 collide."""
    fh, fw = forb.shape
    cy, cx = fh // 2, fw // 2
    area = abs(v1[0] * v2[1] - v1[1] * v2[0])
    reach = math.hypot(fh, fw)  # lattice vector u has |coef of v1| <= |v2| |u| / area, and vice versa
    ni, nj = int(math.hypot(*v2) * reach / area) + 1, int(math.hypot(*v1) * reach / area) + 1
    i, j = np.mgrid[-ni:ni + 1, -nj:nj + 1]
    vy, vx = i * v1[0] + j * v2[0], i * v1[1] + j * v2[1]
    m = (np.abs(vy) <= cy) & (np.abs(vx) <= cx) & ((vy != 0) | (vx != 0))
    return not forb[vy[m] + cy, vx[m] + cx].any()


def _lattice_spots(valid: np.ndarray, v1, v2) -> list[tuple[int, int]]:
    """Positions [(y, x)] of the lattice v1, v2 that land on valid cells, best shift, origin first."""
    ph, pw = abs(v1[0]) + abs(v2[0]), abs(v1[1]) + abs(v2[1])  # holds one whole lattice cell
    inv = np.linalg.inv(np.array([[v1[0], v2[0]], [v1[1], v2[1]]], float))
    vh, vw = valid.shape
    corners = np.array([[-ph, -pw], [-ph, vw], [vh, -pw], [vh, vw]], float).T
    ij = inv @ corners
    lo, hi = np.floor(ij.min(1)).astype(int), np.ceil(ij.max(1)).astype(int)
    count = np.zeros((ph, pw), np.int32)
    offsets = []
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            oy, ox = i * v1[0] + j * v2[0], i * v1[1] + j * v2[1]
            cut = _clip(valid.shape, count.shape, oy, ox)
            if cut:
                count[cut[1]] += valid[cut[0]]
                offsets.append((oy, ox))
    py, px = divmod(int(np.argmax(count)), pw)
    found = [(oy + py, ox + px) for oy, ox in offsets
             if 0 <= oy + py < vh and 0 <= ox + px < vw and valid[oy + py, ox + px]]
    return sorted(found, key=lambda t: (t[0] + t[1], t[0]))


def _center_layout(placed, blocked, bbox, copies=None):
    """Shift the placed parts, and fill copies with them, so the layout's bbox sits in the plate's middle."""
    ny, nx = blocked.shape
    dx = (nx - bbox[2] - bbox[0]) // 2
    dy = (ny - bbox[3] - bbox[1]) // 2
    if not (dx or dy):
        return
    copies = copies if copies is not None else []
    for s, x, y in [(s, x, y) for s, x, y, _ in placed.values()] + [(s, x, y) for _, s, x, y, _ in copies]:
        h, w = s.kernel.shape
        kx, ky = x + dx, y + dy
        if kx < 0 or ky < 0 or kx + w > nx or ky + h > ny or (blocked[ky:ky + h, kx:kx + w] & s.kernel).any():
            return  # shifted layout would hit an excluded area; keep it where it is
    for k, (s, x, y, c) in list(placed.items()):
        placed[k] = (s, x + dx, y + dy, c)
    copies[:] = [(src, s, x + dx, y + dy, c) for src, s, x, y, c in copies]


def _delta(angle_deg: float, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """4x4 world transform: rotate about src by angle (CCW), then move src to dst."""
    a = math.radians(angle_deg)
    d = np.eye(4)
    d[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    d[:2, 3] = dst - d[:2, :2] @ src
    return d


# ---------------------------------------------------------------- public API

def plate_origin(plate: int, n_plates: int, bed_w: float, bed_h: float) -> np.ndarray:
    cols = max(1, math.ceil(math.sqrt(n_plates)))
    row, col = divmod(plate - 1, cols)
    return np.array([col * bed_w * (1 + PLATE_GAP), -row * bed_h * (1 + PLATE_GAP)])


def _plate_of(item: Item, poly, n_plates: int) -> int | None:
    """Orca's PartPlateList::reload_all_objects uses the first plate touching the bounds.
    Saved model_instance lists go stale after instance edits, so ownership follows position.
    """
    if not item.parts:
        return None
    lo, hi = _xy_box(item)
    xs, ys = zip(*poly)
    bed_lo, bed_hi = np.array([min(xs), min(ys)]), np.array([max(xs), max(ys)])
    for plate in range(1, max(1, n_plates) + 1):
        origin = plate_origin(plate, max(1, n_plates), *(bed_hi - bed_lo))
        if (lo <= origin + bed_hi).all() and (hi >= origin + bed_lo).all():
            return plate
    return None


def arrange_3mf(src: Path, dst: Path, p: Params = Params(), bed=None, progress=None) -> dict:
    """Arrange one plate of `src` and write the result to `dst`. Returns a report dict."""
    pkg, (new, copies), report = plan_3mf(src, p, bed, progress)
    pkg.write(Path(dst), new, copies, p.plate)
    return {**report, "output": str(dst)}


def plan_3mf(src: Path, p: Params = Params(), bed=None, progress=None):
    """Plan without writing: (package, ({item index: transform}, [(object id, transform)] copies), report). The
    package stays open, closed if planning fails. Whatever `progress(i, n, msg)` raises aborts the plan."""
    check_params(p)
    pkg = Package(src)
    try:
        return pkg, *_plan(pkg, p, bed, progress)
    except BaseException:
        pkg.close()
        raise


def _plan(pkg: Package, p: Params, bed, progress):
    if progress:
        progress(0, 1, Phase("Reading project", "read", counted=False))
    poly, excludes = pkg.bed()
    poly = poly or check_bed(bed or DEFAULT_BED)
    items = everything = pkg.items()

    plates = pkg.settings["plates"]
    if plates:
        if p.plate not in plates:
            raise PlanError(f"plate {p.plate} does not exist (project has {len(plates)})", "plate_gone",
                            plate=p.plate, plates=len(plates))
        if str(pkg.settings["plate_meta"].get(p.plate, {}).get("locked", "")).strip().lower() in ("true", "1"):
            # OrcaSlicer's own Arrange refuses a locked plate ("Cannot auto-arrange on this plate"); so does this.
            raise PlanError(f"plate {p.plate} is locked", "plate_locked", plate=p.plate)
        items = [it for it in items if _plate_of(it, poly, len(plates)) == p.plate]
    elif p.plate != 1:  # no plate list: Orca puts every item on plate 1
        raise PlanError(f"plate {p.plate} does not exist (project has 1)", "plate_gone", plate=p.plate, plates=1)
    movable = [it for it in items if it.printable and it.parts and len(_silhouette(it.parts))]
    if not movable:
        raise PlanError(f"plate {p.plate} has no printable objects", "plate_empty", plate=p.plate)

    clearance = pkg.clearance(p.plate)
    if clearance > 0:  # by object: Orca measures the clearance between convex hulls, not outlines
        movable = [replace(it, parts=_hull_parts(it.parts)) for it in movable]
    from_clearance = clearance > p.spacing
    if from_clearance:
        p = replace(p, spacing=clearance)
    xs, ys = zip(*poly)
    # The spacing is kept from the bed edge too (a part's kernel, outline plus spacing halo, must lie inside
    # the bed grid), so at half the bed's short side no part fits at all, and rasterising the halo is huge.
    limit = min(max(xs) - min(xs), max(ys) - min(ys)) / 2
    if p.spacing >= limit and from_clearance:
        raise PlanError(f"the printer's extruder clearance radius of {p.spacing:g} mm (print by object) leaves no "
                        f"room on the bed (must be below {limit:g} mm)", "clearance_large", clearance=p.spacing,
                        limit=limit)
    if p.spacing >= limit:
        raise PlanError(f"spacing {p.spacing:g} mm leaves no room on the bed (must be below {limit:g} mm)",
                        "spacing_large", spacing=p.spacing, limit=limit)
    if p.margin and p.spacing + p.margin >= limit:
        room = round(limit - p.spacing, 3)
        raise PlanError(f"edge margin {p.margin:g} mm leaves no room on the bed (must be below {room:g} mm)",
                        "margin_large", margin=p.margin, limit=room)
    origin = plate_origin(p.plate, max(1, len(plates)), max(xs) - min(xs), max(ys) - min(ys))
    moving = {it.index for it in movable}

    # Ownership selects what moves. Every stationary footprint crossing the bed blocks it,
    # including the part of a neighbouring plate's object that the grid clips to this plate.
    obstacles, taken = [], []
    for it in everything:
        if it.index in moving or not it.parts:
            continue
        lo, hi = _xy_box(it)
        taken.append((lo, hi))
        if (lo <= origin + [max(xs), max(ys)]).all() and (hi >= origin + [min(xs), min(ys)]).all():
            obstacles.append(_silhouette(_hull_parts(it.parts) if clearance else it.parts) - origin)
    tower = pkg.prime_tower(p.plate, items)
    if tower is not None:
        obstacles.append(tower)

    def run(q: Params):
        if min(max(xs) - min(xs), max(ys) - min(ys)) < 2 * q.res:
            raise PlanError(f"bed is smaller than the {q.res:g} mm grid", "bed_small", res=q.res)
        grid_origin, blocked = _bed_grid(poly, excludes, q.res, obstacles, q.margin)
        placed, failed, copies = nest(movable, blocked, q, progress)
        to_world = lambda s, x, y, center: _delta(
            s.angle, center, origin + grid_origin + np.array([x + s.cx, y + s.cy]) * q.res)
        moves = {idx: to_world(*v) for idx, v in placed.items()}
        added = [(it, to_world(s, x, y, center)) for it, s, x, y, center in copies]
        return moves, failed, added

    moves, failed, added = run(p)
    if failed and p.refine:
        # finer grid; coarser angles keep it affordable, but step 0 (no rotation) stays 0
        moves2, failed2, added2 = run(replace(p, res=p.res / 2, step=max(p.step, 15.0) if p.step > 0 else 0.0))
        if (len(moves2), len(added2)) > (len(moves), len(added)):
            moves, failed, added = moves2, failed2, added2

    by_index = {it.index: it for it in movable}
    new = {idx: d @ by_index[idx].transform for idx, d in moves.items()}
    copies = [(it.object_id, d @ it.transform) for it, d in added]
    # parts that did not fit go in a row above the plate grid, where no plate is, clear of every part
    # that stays put (parked by an earlier run, or left over from another plate in this column)
    gap, top = max(p.spacing, 5), max(ys) + 10
    for it in failed:
        lo, hi = _xy_box(it)
        size, x = hi - lo, origin[0] + min(xs)
        while True:  # slide right past whatever is in the way; x only grows, so this ends
            hit = [b for b in taken if b[0][0] < x + size[0] + gap and x < b[1][0] + gap
                   and b[0][1] < top + size[1] + gap and top < b[1][1] + gap]
            if not hit:
                break
            x = max(b[1][0] for b in hit) + gap
        new[it.index] = _delta(0, lo, np.array([x, top])) @ it.transform
        taken.append((np.array([x, top]), np.array([x, top]) + size))
    by_object: dict[str, int] = {}
    names = {it.object_id: it.name for it in movable}
    if len(set(names.values())) < len(names):
        names = {oid: f"{name} (#{oid})" for oid, name in names.items()}
    for it, _ in added:
        name = names[it.object_id]
        by_object[name] = by_object.get(name, 0) + 1
    report = {"placed": len(moves), "unplaced": [names[it.object_id] for it in failed], "spacing": p.spacing,
              "added": len(added), "added_by_object": by_object, "plate": p.plate,
              "prime_tower": tower is not None}
    return (new, copies), report


# ---------------------------------------------------------------- Orca plugin

# >>> PANEL_HTML (generated by ui/scripts/embed.mjs from the Vue sources in ui/; do not edit by hand)
# Third-party notices for the code and font bundled in PANEL_HTML (Vue, Reka UI, Tailwind CSS, clsx,
# tailwind-merge, Floating UI, VueUse, TanStack Virtual, aria-hidden, ohash, Lucide icons, Manrope font).
# They ship inside this file because the page does.
# ---- AriaHidden (@orca-plugins/ui-foundation/licenses/AriaHidden.txt)
# MIT License
#
# Copyright (c) 2017 Anton Korzunov
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- Clsx (@orca-plugins/ui-foundation/licenses/Clsx.txt)
# MIT License
#
# Copyright (c) Luke Edwards <luke.edwards05@gmail.com> (lukeed.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# ---- FloatingUI (@orca-plugins/ui-foundation/licenses/FloatingUI.txt)
# MIT License
#
# Copyright (c) 2021 Floating UI contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- Lucide (@orca-plugins/ui-foundation/licenses/Lucide.txt)
# ISC License
#
# Copyright (c) 2026 Lucide Icons and Contributors
#
# Permission to use, copy, modify, and/or distribute this software for any
# purpose with or without fee is hereby granted, provided that the above
# copyright notice and this permission notice appear in all copies.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
# WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
# ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
# WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
# ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
# OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
#
# ---
#
# The following Lucide icons are derived from the Feather project:
#
# airplay, alert-circle, alert-octagon, alert-triangle, aperture, arrow-down-circle, arrow-down-left, arrow-down-right, arrow-down, arrow-left-circle, arrow-left, arrow-right-circle, arrow-right, arrow-up-circle, arrow-up-left, arrow-up-right, arrow-up, at-sign, calendar, cast, check, chevron-down, chevron-left, chevron-right, chevron-up, chevrons-down, chevrons-left, chevrons-right, chevrons-up, circle, clipboard, clock, code, columns, command, compass, corner-down-left, corner-down-right, corner-left-down, corner-left-up, corner-right-down, corner-right-up, corner-up-left, corner-up-right, crosshair, database, divide-circle, divide-square, dollar-sign, download, external-link, feather, frown, hash, headphones, help-circle, info, italic, key, layout, life-buoy, link-2, link, loader, lock, log-in, log-out, maximize, meh, minimize, minimize-2, minus-circle, minus-square, minus, monitor, moon, more-horizontal, more-vertical, move, music, navigation-2, navigation, octagon, pause-circle, percent, plus-circle, plus-square, plus, power, radio, rss, search, server, share, shopping-bag, sidebar, smartphone, smile, square, table-2, tablet, target, terminal, trash-2, trash, triangle, tv, type, upload, x-circle, x-octagon, x-square, x, zoom-in, zoom-out
#
# The MIT License (MIT) (for the icons listed above)
#
# Copyright (c) 2013-present Cole Bemis
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- Manrope (@orca-plugins/ui-foundation/licenses/Manrope.txt)
# Copyright 2018 The Manrope Project Authors (https://github.com/googlefonts/manrope)
#
# This Font Software is licensed under the SIL Open Font License, Version 1.1.
# This license is copied below, and is also available with a FAQ at:
# http://scripts.sil.org/OFL
#
#
# -----------------------------------------------------------
# SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
# -----------------------------------------------------------
#
# PREAMBLE
# The goals of the Open Font License (OFL) are to stimulate worldwide
# development of collaborative font projects, to support the font creation
# efforts of academic and linguistic communities, and to provide a free and
# open framework in which fonts may be shared and improved in partnership
# with others.
#
# The OFL allows the licensed fonts to be used, studied, modified and
# redistributed freely as long as they are not sold by themselves. The
# fonts, including any derivative works, can be bundled, embedded, 
# redistributed and/or sold with any software provided that any reserved
# names are not used by derivative works. The fonts and derivatives,
# however, cannot be released under any other type of license. The
# requirement for fonts to remain under this license does not apply
# to any document created using the fonts or their derivatives.
#
# DEFINITIONS
# "Font Software" refers to the set of files released by the Copyright
# Holder(s) under this license and clearly marked as such. This may
# include source files, build scripts and documentation.
#
# "Reserved Font Name" refers to any names specified as such after the
# copyright statement(s).
#
# "Original Version" refers to the collection of Font Software components as
# distributed by the Copyright Holder(s).
#
# "Modified Version" refers to any derivative made by adding to, deleting,
# or substituting -- in part or in whole -- any of the components of the
# Original Version, by changing formats or by porting the Font Software to a
# new environment.
#
# "Author" refers to any designer, engineer, programmer, technical
# writer or other person who contributed to the Font Software.
#
# PERMISSION & CONDITIONS
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of the Font Software, to use, study, copy, merge, embed, modify,
# redistribute, and sell modified and unmodified copies of the Font
# Software, subject to the following conditions:
#
# 1) Neither the Font Software nor any of its individual components,
# in Original or Modified Versions, may be sold by itself.
#
# 2) Original or Modified Versions of the Font Software may be bundled,
# redistributed and/or sold with any software, provided that each copy
# contains the above copyright notice and this license. These can be
# included either as stand-alone text files, human-readable headers or
# in the appropriate machine-readable metadata fields within text or
# binary files as long as those fields can be easily viewed by the user.
#
# 3) No Modified Version of the Font Software may use the Reserved Font
# Name(s) unless explicit written permission is granted by the corresponding
# Copyright Holder. This restriction only applies to the primary font name as
# presented to the users.
#
# 4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
# Software shall not be used to promote, endorse or advertise any
# Modified Version, except to acknowledge the contribution(s) of the
# Copyright Holder(s) and the Author(s) or with their explicit written
# permission.
#
# 5) The Font Software, modified or unmodified, in part or in whole,
# must be distributed entirely under this license, and must not be
# distributed under any other license. The requirement for fonts to
# remain under this license does not apply to any document created
# using the Font Software.
#
# TERMINATION
# This license becomes null and void if any of the above conditions are
# not met.
#
# DISCLAIMER
# THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
# OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
# DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
# OTHER DEALINGS IN THE FONT SOFTWARE.
# ---- Ohash (@orca-plugins/ui-foundation/licenses/Ohash.txt)
# MIT License
#
# Copyright (c) Pooya Parsa <pooya@pi0.io>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- RekaUI (@orca-plugins/ui-foundation/licenses/RekaUI.txt)
# MIT License
#
# Copyright (c) 2023 UnoVue <https://github.com/unovue>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- TailwindCSS (@orca-plugins/ui-foundation/licenses/TailwindCSS.txt)
# MIT License
#
# Copyright (c) Tailwind Labs, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- TailwindMerge (@orca-plugins/ui-foundation/licenses/TailwindMerge.txt)
# MIT License
#
# Copyright (c) 2021 Dany Castillo
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- TanStackVirtual (@orca-plugins/ui-foundation/licenses/TanStackVirtual.txt)
# MIT License
#
# Copyright (c) 2021-present Tanner Linsley
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- Vue (@orca-plugins/ui-foundation/licenses/Vue.txt)
# The MIT License (MIT)
#
# Copyright (c) 2018-present, Yuxi (Evan) You
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# ---- VueUse (@orca-plugins/ui-foundation/licenses/VueUse.txt)
# MIT License
#
# Copyright (c) 2019-PRESENT Anthony Fu<https://github.com/antfu>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
PANEL_HTML_SHA256 = "a63a566b047a9f0ba6782a5875faa62e357d57cbb2fa2c80877a4ae7ac1a0995"
PANEL_HTML = (
    "<!doctype html>\n"
    "<html lang=\"en\">\n"
    "<head>\n"
    "<meta charset=\"utf-8\">\n"
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
    "<title>Organizer</title>\n"
    "  <script type=\"module\" crossorigin>var e=(e,t,n)=>()=>{if(n)throw n[0];try{return e&&(t=e(e=0)),t}catch(e){throw n=[e],e}};function t(e){let t=Object.create(null);for(let n of e.split(`,`))t[n]=1;return e=>e in t}function n(e){if(C(e)){let t={};for(let i=0;i<e.length;i++){let a=e[i],o=D(a)?r(a):n(a);if(o)for(let e in o)t[e]=o[e]}return t}if(D(e)||O(e))return e}function r(e){let t={};return e.replace(Se,e=>e.startsWith(`/*`)?``:e).split(be).forEach(e=>{if(e){let n=e.split(xe);n.length>1&&(t[n[0].trim()]=n[1].trim())}}),t}function i(e){let t=``;if(D(e))t=e;else if(C(e))for(let n=0;n<e.length;n++){let r=i(e[n]);r&&(t+=r+` `)}else if(O(e))for(let n in e)e[n]&&(t+=n+` `);return t.trim()}function a(e){if(!e)return null;let{class:t,style:r}=e;return t&&!D(t)&&(e.class=i(t)),r&&(e.style=n(r)),e}function o(e){return!!e||e===``}function s(e,t,n){if(e.length!==t.length)return!1;let r=!0;for(let i=0;r&&i<e.length;i++)r=d(e[i],t[i],n);return r}function c(e,t,n){if(e.size!==t.size)return!1;let r=Array.from(t),i=new Uint8Array(r.length);for(let t of e){let e=-1;for(let a=0;a<r.length;a++)if(!i[a]&&d(t,r[a],n)){e=a;break}if(e<0)return!1;i[e]=1}return!0}function l(e,t,n){let r=w(e),i=w(t);if(r||i||(r=T(e),i=T(t),r||i))return r&&i?c(e,t,n):!1;if(Object.keys(e).length!==Object.keys(t).length)return!1;for(let r in e){let i=S(e,r),a=S(t,r);if(i&&!a||!i&&a||!d(e[r],t[r],n))return!1}return f(e)===f(t)}function u(e,t,n,r){n||=[new Map,new Map];let[i,a]=n;if(i.has(e)||a.has(t))return i.get(e)===t&&a.get(t)===e;i.set(e,t),a.set(t,e);let o=r(e,t,n);return i.delete(e),a.delete(t),o}function d(e,t,n){if(e===t)return!0;let r=ee(e),i=ee(t);return r||i?r&&i?e.getTime()===t.getTime():!1:(r=te(e),i=te(t),r||i?e===t:(r=C(e),i=C(t),r||i?r&&i?u(e,t,n,s):!1:(r=O(e),i=O(t),r||i?!r||!i?!1:u(e,t,n,l):String(e)===String(t))))}function f(e){return Object.getPrototypeOf(e)===null&&e[Symbol.toPrimitive]==null&&typeof e.toString!=`function`&&typeof e.valueOf!=`function`?ie(e):String(e)}var p,m,h,g,_,v,y,b,x,S,C,w,T,ee,E,D,te,O,ne,re,ie,ae,oe,k,se,ce,le,ue,A,j,de,fe,pe,M,me,he,ge,_e,ve,ye,be,xe,Se,Ce,we,Te,N,Ee,et,tt=e((()=>{p={},m=[],h=()=>{},g=()=>!1,_=e=>e.charCodeAt(0)===111&&e.charCodeAt(1)===110&&(e.charCodeAt(2)>122||e.charCodeAt(2)<97),v=e=>e.startsWith(`onUpdate:`),y=Object.assign,b=(e,t)=>{let n=e.indexOf(t);n>-1&&e.splice(n,1)},x=Object.prototype.hasOwnProperty,S=(e,t)=>x.call(e,t),C=Array.isArray,w=e=>ie(e)===`[object Map]`,T=e=>ie(e)===`[object Set]`,ee=e=>ie(e)===`[object Date]`,E=e=>typeof e==`function`,D=e=>typeof e==`string`,te=e=>typeof e==`symbol`,O=e=>typeof e==`object`&&!!e,ne=e=>(O(e)||E(e))&&E(e.then)&&E(e.catch),re=Object.prototype.toString,ie=e=>re.call(e),ae=e=>ie(e).slice(8,-1),oe=e=>ie(e)===`[object Object]`,k=e=>D(e)&&e!==`NaN`&&e[0]!==`-`&&``+parseInt(e,10)===e,se=t(`,key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted`),ce=1e4,le=e=>{let t=Object.create(null),n=0;return(r=>{let i=t[r];return i===void 0?(++n>ce&&(t=Object.create(null),n=1),t[r]=e(r)):i})},ue=/-\\w/g,A=le(e=>e.replace(ue,e=>e.slice(1).toUpperCase())),j=/\\B([A-Z])/g,de=le(e=>e.replace(j,`-$1`).toLowerCase()),fe=le(e=>e.charAt(0).toUpperCase()+e.slice(1)),pe=le(e=>e?`on${fe(e)}`:``),M=(e,t)=>!Object.is(e,t),me=(e,...t)=>{for(let n=0;n<e.length;n++)e[n](...t)},he=(e,t,n,r=!1)=>{Object.defineProperty(e,t,{configurable:!0,enumerable:!1,writable:r,value:n})},ge=e=>{let t=parseFloat(e);return isNaN(t)?e:t},_e=e=>{let t=D(e)?Number(e):NaN;return isNaN(t)?e:t},ye=()=>ve||=typeof globalThis<`u`?globalThis:typeof self<`u`?self:typeof window<`u`?window:typeof global<`u`?global:{},be=/;(?![^(]*\\))/g,xe=/:([^]+)/,Se=/\"(?:[^\"\\\\]|\\\\[^])*\"|'(?:[^'\\\\]|\\\\[^])*'|\\\\[^]|\\/\\*[^]*?\\*\\//g,Ce=`itemscope,allowfullscreen,disablepictureinpicture,disableremoteplayback,formnovalidate,ismap,nomodule,novalidate,playsinline,readonly`,we=t(Ce),Ce+``,Te=e=>!!(e&&e.__v_isRef===!0),N=e=>D(e)?e:e==null?``:C(e)||O(e)&&(e.toString===re||!E(e.toString))?Te(e)?N(e.value):JSON.stringify(e,Ee,2):String(e),Ee=(e,t)=>Te(t)?Ee(e,t.value):w(t)?{[`Map(${t.size})`]:[...t.entries()].reduce((e,[t,n],r)=>(e[et(t,r)+` =>`]=n,e),{})}:T(t)?{[`Set(${t.size})`]:[...t.values()].map(e=>et(e))}:te(t)?et(t):O(t)&&!C(t)&&!oe(t)?String(t):t,et=(e,t=``)=>te(e)?`Symbol(${e.description??t})`:e}));function nt(e){return new nr(e)}function rt(){return tr}function it(e,t=!1){tr&&(tr.active?tr.cleanups.push(e):e())}function at(e,t=!1){e.flags|=8,t?(e.next=cr,cr=e):(e.next=sr,sr=e)}function ot(){or++}function st(){if(--or>0)return;if(cr){let e=cr;for(cr=void 0;e;){let t=e.next;e.next=void 0,e.flags&=-9,e=t}}let e;for(;sr;){let t=sr;for(sr=void 0;t;){let n=t.next;if(t.next=void 0,t.flags&=-9,t.flags&1)try{t.trigger()}catch(t){e||=t}t=n}}if(e)throw e}function ct(e){for(let t=e.deps;t;t=t.nextDep)t.version=-1,t.prevActiveLink=t.dep.activeLink,t.dep.activeLink=t}function lt(e){let t,n=e.depsTail,r=n;for(;r;){let e=r.prevDep;r.version===-1?(r===n&&(n=e),ft(r),pt(r)):t=r,r.dep.activeLink=r.prevActiveLink,r.prevActiveLink=void 0,r=e}e.deps=t,e.depsTail=n}function ut(e){for(let t=e.deps;t;t=t.nextDep)if(t.dep.version!==t.version||t.dep.computed&&(dt(t.dep.computed)||t.dep.version!==t.version))return!0;return!!e._dirty}function dt(e){if(e.flags&4&&!(e.flags&16)||(e.flags&=-17,e.globalVersion===dr)||(e.globalVersion=dr,!e.isSSR&&e.flags&128&&(!e.deps&&!e._dirty||!ut(e))))return;e.flags|=2;let t=e.dep,n=rr,r=lr;rr=e,lr=!0;try{ct(e);let n=e.fn(e._value);(t.version===0||M(n,e._value))&&(e.flags|=128,e._value=n,t.version++)}catch(e){throw t.version++,e}finally{rr=n,lr=r,lt(e),e.flags&=-3}}function ft(e,t=!1){let{dep:n,prevSub:r,nextSub:i}=e;if(r&&(r.nextSub=i,e.prevSub=void 0),i&&(i.prevSub=r,e.nextSub=void 0),n.subs===e&&(n.subs=r,!r&&n.computed)){n.computed.flags&=-5;for(let e=n.computed.deps;e;e=e.nextDep)ft(e,!0)}!t&&!--n.sc&&n.map&&n.map.delete(n.key)}function pt(e){let{prevDep:t,nextDep:n}=e;t&&(t.nextDep=n,e.prevDep=void 0),n&&(n.prevDep=t,e.nextDep=void 0)}function mt(){ur.push(lr),lr=!1}function ht(){let e=ur.pop();lr=e===void 0||e}function gt(e){let{cleanup:t}=e;if(e.cleanup=void 0,t){let e=rr;rr=void 0;try{t()}finally{rr=e}}}function _t(e){if(e.dep.sc++,e.sub.flags&4){let t=e.dep.computed;if(t&&!e.dep.subs){t.flags|=20;for(let e=t.deps;e;e=e.nextDep)_t(e)}let n=e.dep.subs;n!==e&&(e.prevSub=n,n&&(n.nextSub=e)),e.dep.subs=e}}function vt(e,t,n){if(lr&&rr){let t=mr.get(e);t||mr.set(e,t=new Map);let r=t.get(n);r||(t.set(n,r=new pr),r.map=t,r.key=n),r.track()}}function yt(e,t,n,r,i,a){let o=mr.get(e);if(!o){dr++;return}let s=e=>{e&&e.trigger()};if(ot(),t===`clear`)o.forEach(s);else{let i=C(e),a=i&&k(n);if(i&&n===`length`){let e=Number(r);o.forEach((t,n)=>{(n===`length`||n===_r||!te(n)&&n>=e)&&s(t)})}else switch((n!==void 0||o.has(void 0))&&s(o.get(n)),a&&s(o.get(_r)),t){case`add`:i?a&&s(o.get(`length`)):(s(o.get(hr)),w(e)&&s(o.get(gr)));break;case`delete`:i||(s(o.get(hr)),w(e)&&s(o.get(gr)));break;case`set`:w(e)&&s(o.get(hr))}}st()}function bt(e,t){let n=mr.get(e);return n&&n.get(t)}function xt(e){let t=P(e);return t===e||(vt(t,`iterate`,_r),hn(e))?t:mn(e)?pn(e)?t.map(e=>fi(di(e))):t.map(fi):t.map(di)}function St(e){return vt(e=P(e),`iterate`,_r),e}function Ct(e){return mn(e)?pn(e)?vr:fi:di}function wt(e,t,n){let r=St(e),i=r[t],a=i.call(r);if(r!==e&&!hn(e)){if(a[Symbol.toStringTag]===`Array Iterator`){let e=Object.create(Object.getPrototypeOf(a));return e.next=()=>Tt(a.next(),n),i!==br[t]&&Object.defineProperties(e,{return:{get(){let e=a.return;return typeof e==`function`?e.bind(a):e}},throw:{get(){let e=a.throw;return typeof e==`function`?e.bind(a):e}}}),e}a._next=a.next,a.next=()=>Tt(a._next(),n)}return a}function Tt(e,t){return e.done||(e.value=t(e.value)),e}function Et(e,t,n,r,i,a){let o=St(e),s=o!==e&&!hn(e),c=o[t];if(c!==br[t]){let t=c.apply(e,a);return s?di(t):t}let l=n;if(o!==e){if(s){let t=Ct(e);l=function(r,i){return n.call(this,t(r),i,e)}}else n.length>2&&(l=function(t,r){return n.call(this,t,r,e)})}let u=c.call(o,l,r);return s&&i?i(u):u}function en(e,t,n,r){let i=St(e),a=i!==e&&!hn(e),o=n,s=!1;if(i!==e){if(a){let t=Ct(e);s=r.length===0,o=function(r,i,a){return s&&(s=!1,r=t(r)),n.call(this,r,t(i),a,e)}}else n.length>3&&(o=function(t,r,i){return n.call(this,t,r,i,e)})}let c=i[t](o,...r);return s?Ct(e)(c):c}function tn(e,t,n){let r=P(e);vt(r,`iterate`,_r);let i=r[t](...n);return(i===-1||i===!1)&&gn(n[0])?(n[0]=P(n[0]),r[t](...n)):i}function nn(e,t,n=[]){mt(),ot();let r=P(e)[t].apply(e,n);return st(),ht(),r}function rn(e){te(e)||(e=String(e));let t=P(this);return vt(t,`has`,e),t.hasOwnProperty(e)}function an(e,t,n){return function(...r){let i=this.__v_raw,a=P(i),o=w(a),s=e===`entries`||e===Symbol.iterator&&o,c=e===`keys`&&o,l=i[e](...r),u=n?ni:t?fi:di;return!t&&vt(a,`iterate`,c?gr:hr),y(Object.create(l),{next(){let{value:e,done:t}=l.next();return t?{value:e,done:t}:{value:s?[u(e[0]),u(e[1])]:u(e),done:t}}})}}function on(e){return function(...t){return e===`delete`?!1:e===`clear`?void 0:this}}function sn(e,t){let n={get(n){let r=this.__v_raw,i=P(r),a=P(n);e||(M(n,a)&&vt(i,`get`,n),vt(i,`get`,a));let{has:o}=ri(i),s=t?ni:e?fi:di;if(o.call(i,n))return s(r.get(n));if(o.call(i,a))return s(r.get(a));r!==i&&r.get(n)},get size(){let t=this.__v_raw;return!e&&vt(P(t),`iterate`,hr),t.size},has(t){let n=this.__v_raw,r=P(n),i=P(t);return e||(M(t,i)&&vt(r,`has`,t),vt(r,`has`,i)),t===i?n.has(t):n.has(t)||n.has(i)},forEach(n,r){let i=this,a=i.__v_raw,o=P(a),s=t?ni:e?fi:di;return!e&&vt(o,`iterate`,hr),a.forEach((e,t)=>n.call(r,s(e),s(t),i))}};return y(n,e?{add:on(`add`),set:on(`set`),delete:on(`delete`),clear:on(`clear`)}:{add(e){let n=P(this),r=ri(n),i=P(e),a=!t&&!hn(e)&&!mn(e)?i:e;return r.has.call(n,a)||M(e,a)&&r.has.call(n,e)||M(i,a)&&r.has.call(n,i)||(n.add(a),yt(n,`add`,a,a)),this},set(e,n){t||hn(n)||mn(n)||(n=P(n));let r=P(this),{has:i,get:a}=ri(r),o=i.call(r,e);o||=(e=P(e),i.call(r,e));let s=a.call(r,e);return r.set(e,n),o?M(n,s)&&yt(r,`set`,e,n,s):yt(r,`add`,e,n),this},delete(e){let t=P(this),{has:n,get:r}=ri(t),i=n.call(t,e);i||=(e=P(e),n.call(t,e));let a=r?r.call(t,e):void 0,o=t.delete(e);return i&&yt(t,`delete`,e,void 0,a),o},clear(){let e=P(this),t=e.size!==0,n=e.clear();return t&&yt(e,`clear`,void 0,void 0,void 0),n}}),[`keys`,`values`,`entries`,Symbol.iterator].forEach(r=>{n[r]=an(r,e,t)}),n}function cn(e,t){let n=sn(e,t);return(r,i,a)=>i===`__v_isReactive`?!e:i===`__v_isReadonly`?e:i===`__v_isShallow`?t:i===`__v_raw`?r:Reflect.get(S(n,i)&&i in r?n:r,i,a)}function ln(e){switch(e){case`Object`:case`Array`:return 1;case`Map`:case`Set`:case`WeakMap`:case`WeakSet`:return 2;default:return 0}}function un(e){return mn(e)?e:fn(e,!1,Er,ii,si)}function dn(e){return fn(e,!0,ei,oi,li)}function fn(e,t,n,r,i){if(!O(e)||e.__v_raw&&!(t&&e.__v_isReactive)||e.__v_skip||!Object.isExtensible(e))return e;let a=i.get(e);if(a)return a;let o=ln(ae(e));if(o===0)return e;let s=new Proxy(e,o===2?r:n);return i.set(e,s),s}function pn(e){return mn(e)?pn(e.__v_raw):!!(e&&e.__v_isReactive)}function mn(e){return!!(e&&e.__v_isReadonly)}function hn(e){return!!(e&&e.__v_isShallow)}function gn(e){return e?!!e.__v_raw:!1}function P(e){let t=e&&e.__v_raw;return t?P(t):e}function _n(e){return e?e.__v_isRef===!0:!1}function F(e){return yn(e,!1)}function vn(e){return yn(e,!0)}function yn(e,t){return _n(e)?e:new pi(e,t)}function I(e){return _n(e)?e.value:e}function bn(e){return E(e)?e():I(e)}function xn(e){return pn(e)?e:new Proxy(e,mi)}function Sn(e){let t=C(e)?Array(e.length):{};for(let n in e)t[n]=Cn(e,n);return t}function Cn(e,t,n){return new gi(e,t,n)}function wn(e,t,n=!1){let r,i;return E(e)?r=e:(r=e.get,i=e.set),new _i(r,i,n)}function Tn(e,t=!1,n=bi){if(n){let t=yi.get(n);t||yi.set(n,t=[]),t.push(e)}}function En(e,t,n=p){let{immediate:r,deep:i,once:a,scheduler:o,augmentJob:s,call:c,onStop:l}=n,u=e=>i?e:hn(e)||i===!1||i===0?er(e,1):er(e),d,f,m,g,_=!1,v=!1;if(_n(e)?(f=()=>e.value,_=hn(e)):pn(e)?(f=()=>u(e),_=!0):C(e)?(v=!0,_=e.some(e=>pn(e)||hn(e)),f=()=>e.map(e=>{if(_n(e))return e.value;if(pn(e))return u(e);if(E(e))return c?c(e,2):e()})):f=E(e)?t?c?()=>c(e,2):e:()=>{if(m){mt();try{m()}finally{ht()}}let t=bi;bi=d;try{return c?c(e,3,[g]):e(g)}finally{bi=t}}:h,t&&i){let e=f,t=i===!0?1/0:i;f=()=>er(e(),v?t+1:t)}let y=rt(),x=()=>{d.stop(),y&&y.active&&b(y.effects,d)},S=!1;if(a&&t){let e=t;t=(...t)=>{S=!0;try{return e(...t)}finally{x()}}}let w=v?Array(e.length).fill(vi):vi,T=e=>{if(!S&&d.flags&1&&(d.dirty||e)){if(t){let n=d.run();if(e||i||_||(v?n.some((e,t)=>M(e,w[t])):M(n,w))){let e=bi;mt();try{m&&m(),bi=d;let e=[n,w===vi?void 0:v&&w[0]===vi?[]:w,g];w=n,c?c(t,3,e):t(...e)}finally{bi=e,ht()}}}else d.run()}};return s&&s(T),d=new ar(f),d.scheduler=o?()=>o(T,!1):T,g=e=>Tn(e,!1,d),m=d.onStop=()=>{let e=yi.get(d);if(e){if(c)c(e,4);else for(let t of e)t();yi.delete(d)}},l&&(d.onStop=()=>{m(),l()}),t?r?T(!0):w=d.run():o?o(T.bind(null,!0),!0):d.run(),x.pause=d.pause.bind(d),x.resume=d.resume.bind(d),x.stop=x,x}function er(e,t=1/0,n){if(t<=0||!O(e)||e.__v_skip||((n||=new Map).get(e)||0)>=t)return e;if(n.set(e,t),t--,_n(e))er(e.value,t,n);else if(C(e)){if(pn(e)&&!mn(e)&&!hn(e)){let r=P(e);vt(r,`iterate`,_r);for(let e=0;e<r.length;e++){let i=r[e];er(_n(i)?i:di(i),t,n)}}else for(let r=0;r<e.length;r++)er(e[r],t,n)}else if(T(e)||w(e))e.forEach(e=>{er(e,t,n)});else if(oe(e)){for(let r in e)er(e[r],t,n);let r=P(e);for(let i of Object.getOwnPropertySymbols(r))Object.prototype.propertyIsEnumerable.call(r,i)&&er(e[i],t,n)}return e}var tr,nr,rr,ir,ar,or,sr,cr,lr,ur,dr,fr,pr,mr,hr,gr,_r,vr,yr,br,xr,Sr,Cr,wr,Tr,Er,ei,ti,ni,ri,ii,ai,oi,si,ci,li,ui,di,fi,pi,mi,hi,gi,_i,vi,yi,bi,xi=e((()=>{tt(),nr=class{constructor(e=!1){this.detached=e,this._active=!0,this._on=0,this.effects=[],this.cleanups=[],this._isPaused=!1,this._warnOnRun=!0,this.__v_skip=!0,!e&&tr&&(tr.active?(this.parent=tr,this.index=(tr.scopes||(tr.scopes=[])).push(this)-1):(this._active=!1,this._warnOnRun=!1))}get active(){return this._active}pause(){if(this._active){this._isPaused=!0;let e,t;if(this.scopes){let n=this.scopes.slice();for(e=0,t=n.length;e<t;e++)n[e].pause()}for(e=0,t=this.effects.length;e<t;e++)this.effects[e].pause()}}resume(){if(this._active&&this._isPaused){this._isPaused=!1;let e,t;if(this.scopes){let n=this.scopes.slice();for(e=0,t=n.length;e<t;e++)n[e].resume()}let n=this.effects.slice();for(e=0,t=n.length;e<t;e++)n[e].resume()}}run(e){if(this._active){let t=tr;try{return tr=this,e()}finally{tr=t}}}on(){++this._on===1&&(this.prevScope=tr,tr=this)}off(){if(this._on>0&&--this._on===0){if(tr===this)tr=this.prevScope;else{let e=tr;for(;e;){if(e.prevScope===this){e.prevScope=this.prevScope;break}e=e.prevScope}}this.prevScope=void 0}}stop(e){if(this._active){this._active=!1;let t,n;for(t=0,n=this.effects.length;t<n;t++)this.effects[t].stop();for(this.effects.length=0,t=0,n=this.cleanups.length;t<n;t++)this.cleanups[t]();if(this.cleanups.length=0,this.scopes){let e=this.scopes.slice();for(t=0,n=e.length;t<n;t++)e[t].stop(!0);this.scopes.length=0}if(!this.detached&&this.parent&&!e){let e=this.parent.scopes.pop();e&&e!==this&&(this.parent.scopes[this.index]=e,e.index=this.index)}this.parent=void 0}}},ir=new WeakSet,ar=class{constructor(e){this.fn=e,this.deps=void 0,this.depsTail=void 0,this.flags=5,this.next=void 0,this.cleanup=void 0,this.scheduler=void 0,tr&&(tr.active?tr.effects.push(this):this.flags&=-2)}pause(){this.flags|=64}resume(){this.flags&64&&(this.flags&=-65,ir.has(this)&&(ir.delete(this),this.trigger()))}notify(){this.flags&2&&!(this.flags&32)||this.flags&8||at(this)}run(){if(!(this.flags&1))return this.fn();this.flags|=2,gt(this),ct(this);let e=rr,t=lr;rr=this,lr=!0;try{return this.fn()}finally{lt(this),rr=e,lr=t,this.flags&=-3}}stop(){if(this.flags&1){for(let e=this.deps;e;e=e.nextDep)ft(e);this.deps=this.depsTail=void 0,gt(this),this.onStop&&this.onStop(),this.flags&=-2}}trigger(){this.flags&64?ir.add(this):this.scheduler?this.scheduler():this.runIfDirty()}runIfDirty(){ut(this)&&this.run()}get dirty(){return ut(this)}},or=0,lr=!0,ur=[],dr=0,fr=class{constructor(e,t){this.sub=e,this.dep=t,this.version=t.version,this.nextDep=this.prevDep=this.nextSub=this.prevSub=this.prevActiveLink=void 0}},pr=class{constructor(e){this.computed=e,this.version=0,this.activeLink=void 0,this.subs=void 0,this.map=void 0,this.key=void 0,this.sc=0,this.__v_skip=!0}track(e){if(!rr||!lr||rr===this.computed)return;let t=this.activeLink;if(t===void 0||t.sub!==rr)t=this.activeLink=new fr(rr,this),rr.deps?(t.prevDep=rr.depsTail,rr.depsTail.nextDep=t,rr.depsTail=t):rr.deps=rr.depsTail=t,_t(t);else if(t.version===-1&&(t.version=this.version,t.nextDep)){let e=t.nextDep;e.prevDep=t.prevDep,t.prevDep&&(t.prevDep.nextDep=e),t.prevDep=rr.depsTail,t.nextDep=void 0,rr.depsTail.nextDep=t,rr.depsTail=t,rr.deps===t&&(rr.deps=e)}return t}trigger(e){this.version++,dr++,this.notify(e)}notify(e){ot();try{for(let e=this.subs;e;e=e.prevSub)e.sub.notify()&&e.sub.dep.notify()}finally{st()}}},mr=new WeakMap,hr=Symbol(``),gr=Symbol(``),_r=Symbol(``),vr=e=>fi(di(e)),yr={__proto__:null,[Symbol.iterator](){return wt(this,Symbol.iterator,Ct(this))},concat(...e){return xt(this).concat(...e.map(e=>C(e)?xt(e):e))},entries(){let e=Ct(this);return wt(this,`entries`,t=>(t[1]=e(t[1]),t))},every(e,t){return Et(this,`every`,e,t,void 0,arguments)},filter(e,t){return Et(this,`filter`,e,t,e=>e.map(Ct(this)),arguments)},find(e,t){return Et(this,`find`,e,t,e=>Ct(this)(e),arguments)},findIndex(e,t){return Et(this,`findIndex`,e,t,void 0,arguments)},findLast(e,t){return Et(this,`findLast`,e,t,e=>Ct(this)(e),arguments)},findLastIndex(e,t){return Et(this,`findLastIndex`,e,t,void 0,arguments)},forEach(e,t){return Et(this,`forEach`,e,t,void 0,arguments)},includes(...e){return tn(this,`includes`,e)},indexOf(...e){return tn(this,`indexOf`,e)},join(e){return xt(this).join(e)},lastIndexOf(...e){return tn(this,`lastIndexOf`,e)},map(e,t){return Et(this,`map`,e,t,void 0,arguments)},pop(){return nn(this,`pop`)},push(...e){return nn(this,`push`,e)},reduce(e,...t){return en(this,`reduce`,e,t)},reduceRight(e,...t){return en(this,`reduceRight`,e,t)},shift(){return nn(this,`shift`)},some(e,t){return Et(this,`some`,e,t,void 0,arguments)},splice(...e){return nn(this,`splice`,e)},toReversed(){return xt(this).toReversed()},toSorted(e){return xt(this).toSorted(e)},toSpliced(...e){return xt(this).toSpliced(...e)},unshift(...e){return nn(this,`unshift`,e)},values(){return wt(this,`values`,Ct(this))}},br=Array.prototype,xr=t(`__proto__,__v_isRef,__isVue`),Sr=new Set(Object.getOwnPropertyNames(Symbol).filter(e=>e!==`arguments`&&e!==`caller`).map(e=>Symbol[e]).filter(te)),Cr=class{constructor(e=!1,t=!1){this._isReadonly=e,this._isShallow=t}get(e,t,n){if(t===`__v_skip`)return e.__v_skip;let r=this._isReadonly,i=this._isShallow;if(t===`__v_isReactive`)return!r;if(t===`__v_isReadonly`)return r;if(t===`__v_isShallow`)return i;if(t===`__v_raw`)return n===(r?i?ui:li:i?ci:si).get(e)||Object.getPrototypeOf(e)===Object.getPrototypeOf(n)?e:void 0;let a=C(e);if(!r){let e;if(a&&(e=yr[t]))return e;if(t===`hasOwnProperty`)return rn}let o=Reflect.get(e,t,_n(e)?e:n);if((te(t)?Sr.has(t):xr(t))||(r||vt(e,`get`,t),i))return o;if(_n(o)){let e=a&&k(t)?o:o.value;return r&&O(e)?dn(e):e}return O(o)?r?dn(o):un(o):o}},wr=class extends Cr{constructor(e=!1){super(!1,e)}set(e,t,n,r){let i=e[t],a=C(e)&&k(t);if(!this._isShallow){let e=mn(i);if(!hn(n)&&!mn(n)&&(i=P(i),n=P(n)),!a&&_n(i)&&!_n(n))return e||(i.value=n),!0}let o=a?Number(t)<e.length:S(e,t),s=Reflect.set(e,t,n,_n(e)?e:r);return e===P(r)&&s&&(o?M(n,i)&&yt(e,`set`,t,n,i):yt(e,`add`,t,n)),s}deleteProperty(e,t){let n=S(e,t),r=e[t],i=Reflect.deleteProperty(e,t);return i&&n&&yt(e,`delete`,t,void 0,r),i}has(e,t){let n=Reflect.has(e,t);return te(t)&&Sr.has(t)||vt(e,`has`,t),n}ownKeys(e){return vt(e,`iterate`,C(e)?`length`:hr),Reflect.ownKeys(e)}},Tr=class extends Cr{constructor(e=!1){super(!0,e)}set(e,t){return!0}deleteProperty(e,t){return!0}},Er=new wr,ei=new Tr,ti=new wr(!0),ni=e=>e,ri=e=>Reflect.getPrototypeOf(e),ii={get:cn(!1,!1)},ai={get:cn(!1,!0)},oi={get:cn(!0,!1)},si=new WeakMap,ci=new WeakMap,li=new WeakMap,ui=new WeakMap,di=e=>O(e)?un(e):e,fi=e=>O(e)?dn(e):e,pi=class{constructor(e,t){this.dep=new pr,this.__v_isRef=!0,this.__v_isShallow=!1,this._rawValue=t?e:P(e),this._value=t?e:di(e),this.__v_isShallow=t}get value(){return this.dep.track(),this._value}set value(e){let t=this._rawValue,n=this.__v_isShallow||hn(e)||mn(e);e=n?e:P(e),M(e,t)&&(this._rawValue=e,this._value=n?e:di(e),this.dep.trigger())}},mi={get:(e,t,n)=>t===`__v_raw`?e:I(Reflect.get(e,t,n)),set:(e,t,n,r)=>{let i=e[t];return _n(i)&&!_n(n)?(i.value=n,!0):Reflect.set(e,t,n,r)}},hi=class{constructor(e){this.__v_isRef=!0,this._value=void 0;let t=this.dep=new pr,{get:n,set:r}=e(t.track.bind(t),t.trigger.bind(t));this._get=n,this._set=r}get value(){return this._value=this._get()}set value(e){this._set(e)}},gi=class{constructor(e,t,n){this._object=e,this._defaultValue=n,this.__v_isRef=!0,this._value=void 0,this._key=te(t)?t:String(t),this._raw=P(e);let r=!0,i=e;if(!C(e)||te(this._key)||!k(this._key))do r=!gn(i)||hn(i);while(r&&(i=i.__v_raw));this._shallow=r}get value(){let e=this._object[this._key];return this._shallow&&(e=I(e)),this._value=e===void 0?this._defaultValue:e}set value(e){if(this._shallow&&_n(this._raw[this._key])){let t=this._object[this._key];if(_n(t)){t.value=e;return}}this._object[this._key]=e}get dep(){return bt(this._raw,this._key)}},_i=class{constructor(e,t,n){this.fn=e,this.setter=t,this._value=void 0,this.dep=new pr(this),this.__v_isRef=!0,this.deps=void 0,this.depsTail=void 0,this.flags=16,this.globalVersion=dr-1,this.next=void 0,this.effect=this,this.__v_isReadonly=!t,this.isSSR=n}notify(){if(this.flags|=16,!(this.flags&8)&&rr!==this)return at(this,!0),!0}get value(){let e=this.dep.track();return dt(this),e&&(e.version=this.dep.version),this._value}set value(e){this.setter&&this.setter(e)}},vi={},yi=new WeakMap,bi=void 0}));function Si(e,t,n,r){try{return r?e(...r):e()}catch(e){wi(e,t,n)}}function Ci(e,t,n,r){if(E(e)){let i=Si(e,t,n,r);return i&&ne(i)&&i.catch(e=>{wi(e,t,n,void 0,!0)}),i}if(C(e)){let i=[];for(let a=0;a<e.length;a++)i.push(Ci(e[a],t,n,r));return i}}function wi(e,t,n,r=!0,i=!1){let a=t?t.vnode:null,{errorHandler:o,throwUnhandledErrorInProduction:s}=t&&t.appContext.config||p;if(t){let r=t.parent,a=t.proxy,s=`https://vuejs.org/error-reference/#runtime-${n}`;for(;r;){let t=r.ec;if(t&&!r.isUnmounted&&(!i||r.scope.active)){for(let n=0;n<t.length;n++)if(t[n](e,a,s)===!1)return}r=r.parent}if(o){mt(),Si(o,null,10,[e,a,s]),ht();return}}Ti(e,n,a,r,s)}function Ti(e,t,n,r=!0,i=!1){if(i)throw e;console.error(e)}function Ei(e){let t=yc||vc;return e?t.then(this?e.bind(this):e):t}function ea(e){let t=mc+1,n=pc.length;for(;t<n;){let r=t+n>>>1,i=pc[r],a=xc(i);a<e||a===e&&i.flags&2?t=r+1:n=r}return t}function ta(e){if(!(e.flags&1)){let t=xc(e),n=pc[pc.length-1];!n||!(e.flags&2)&&t>=xc(n)?pc.push(e):pc.splice(ea(t),0,e),e.flags|=1,na()}}function na(){yc||=vc.then(sa)}function ra(e){if(!C(e))gc&&e.id===-1?gc.splice(_c+1,0,e):e.flags&1||(hc.push(e),e.flags|=1);else for(let t=0;t<e.length;t++)hc.push(e[t]);na()}function ia(e,t,n,r=mc+1){for(;r<pc.length;r++){let n=pc[r];if(n&&n.flags&2){if(e&&n.id!==e.uid||t!==void 0&&!(n.id>=t))continue;pc.splice(r,1),r=e?r-1:mc,n.flags&4&&(n.flags&=-2),n(),n.flags&4||(n.flags&=-2)}}}function aa(e,t,n=0){if(hc.length){let e=hc,r=0;if(t){e=[];for(let i=0;i<hc.length;i++){let a=hc[i];(a.i===void 0?t.has(a):!a.i||a.i.uid<n)?hc[r++]=a:e.push(a)}}let i=[...new Set(e)].sort((e,t)=>xc(e)-xc(t));if(hc.length=r,gc){for(let e=0;e<i.length;e++)gc.push(i[e]);return}for(gc=i,_c=0;_c<gc.length;_c++){let e=gc[_c];e.flags&4&&(e.flags&=-2),e.flags&8||e(),e.flags&=-2}gc=null,_c=0}}function oa(e,t){if(bc){e();return}let n=t===void 0?void 0:new Set(hc);e(),bc=!0;try{ia(void 0,t),aa(void 0,n,t)}finally{bc=!1}}function sa(e){try{for(mc=0;mc<pc.length;mc++){let e=pc[mc];e&&!(e.flags&8)&&(e.flags&4&&(e.flags&=-2),Si(e,e.i,e.i?15:14),e.flags&4||(e.flags&=-2))}}finally{for(;mc<pc.length;mc++){let e=pc[mc];e&&(e.flags&=-2)}mc=-1,pc.length=0,aa(e),yc=null,(pc.length||hc.length)&&sa(e)}}function ca(e){let t=Sc;return Sc=e,Cc=e&&e.type.__scopeId||null,t}function L(e,t=Sc,n){if(!t||e._n)return e;let r=(...n)=>{r._d&&vs(-1);let i=ca(t),a=Cu.length,o;try{o=e(...n)}finally{for(let e=Cu.length;e>a;e--)_s();ca(i),r._d&&vs(1)}return o};return r._n=!0,r._c=!0,r._d=!0,r}function la(e,t){if(Sc===null)return e;let n=uc(Sc),r=e.dirs||=[];for(let e=0;e<t.length;e++){let i=t[e],a=i[0],o=i[1],s=i[2],c=i[3]===void 0?p:i[3];a&&(E(a)&&(a={mounted:a,updated:a}),a.deep&&er(o),r.push({dir:a,instance:n,value:o,oldValue:void 0,arg:s,modifiers:c}))}return e}function ua(e,t,n,r){let i=e;if(r===`beforeMount`)e._mount=e;else if(r===`beforeUpdate`){let n=t&&t._mount;n&&(n._latest=e,e._mount=n)}else if(r===`mounted`){let t=e._latest;e._mount=e._latest=void 0,t&&(i=t,t._mount=void 0)}let a=i.dirs,o=t&&t.dirs;for(let s=0;s<a.length;s++){let c=a[s];o?c.oldValue=o[s].value:r===`mounted`&&c.oldValue!==void 0&&(c=y({},c,{oldValue:void 0}));let l=c.dir[r];l&&(mt(),Ci(l,n,8,[e.el,c,i,t]),ht())}}function da(e,t){if(rd){let n=rd.provides,r=rd.parent&&rd.parent.provides;r===n&&(n=rd.provides=Object.create(r)),n[e]=t}}function fa(e,t,n=!1){let r=id();if(r||nu){let i=nu?nu._context.provides:r?r.parent==null||r.ce?r.vnode.appContext&&r.vnode.appContext.provides:r.parent.provides:void 0;if(i&&e in i)return i[e];if(arguments.length>1)return n&&E(t)?t.call(r&&r.proxy):t}}function pa(e,t){return ma(e,null,t)}function R(e,t,n){return ma(e,t,n)}function ma(e,t,n=p){let{immediate:r,deep:i,flush:a,once:o}=n,s=y({},n),c=t&&r||!t&&a!==`post`,l;if(ld){if(a===`sync`){let e=Tc();l=e.__watcherHandles||=[]}else if(!c){let e=()=>{};return e.stop=h,e.resume=h,e.pause=h,e}}let u=rd,d;if(u&&rt()!==u.scope){if(u.scope.active){let e=u.scope.run(()=>new nr);e.run(()=>it(()=>Promise.resolve().then(()=>{u=null,d&&(d.i=null)}))),s.onStop=()=>e.stop()}else u=null}s.call=(e,t,n)=>Ci(e,u,t,n);let f=!1;a===`post`?s.scheduler=e=>{e.i=u,_u(e,u&&u.suspense)}:a!==`sync`&&(f=!0,s.scheduler=(e,t)=>{t?e():ta(e)}),s.augmentJob=e=>{d=e,t&&(e.flags|=4),f&&(e.flags|=2,u&&(e.id=u.uid,e.i=u))};let m=En(e,t,s);return ld&&(l?l.push(m):c&&m()),m}function ha(e,t,n,{o:{insert:r},m:i},a=2){a===0&&(e.targetStart&&r(e.targetStart,t,n),r(e.targetAnchor,t,n),n=e.targetAnchor);let{el:o,anchor:s,shapeFlag:c,children:l,props:u}=e,d=a===2;if(d&&r(o,t,n),!Ec.has(e)&&(!d||nl(u))&&c&16)for(let e=0;e<l.length;e++)i(l[e],t,n,2);d&&r(s,t,n)}function ga(e,t,n,r,i,a,{o:{nextSibling:o,parentNode:s,querySelector:c,insert:l,createText:u}},d){function f(e,n){let r=n;for(;r;){if(r&&r.nodeType===8){if(r.data===`teleport start anchor`)t.targetStart=r;else if(r.data===`teleport anchor`){t.targetAnchor=r,e._lpa=t.targetAnchor&&o(t.targetAnchor);break}}r=o(r)}}function p(e,t){t.anchor=d(o(e),t,s(e),n,r,i,a)}let m=t.target=ol(t.props,c),h=nl(t.props);if(m){let c=m._lpa||m.firstChild;if(t.shapeFlag&16){if(h)f(m,c),p(e,t),t.targetAnchor||va(m,t,u,l,s(e)===m?e:null);else{t.anchor=o(e),f(m,c);let s=!!t.targetAnchor;s||va(m,t,u,l),d(s?c&&o(c):null,t,m,n,r,i,a,t.targetAnchor)}}_a(t,h)}else h&&t.shapeFlag&16&&(p(e,t),t.targetStart=e,t.targetAnchor=o(e));return t.anchor&&o(t.anchor)}function _a(e,t){let n=e.ctx;n&&n.ut&&(t?n.ut(e.el,e.anchor):n.ut(e.targetStart,e.targetAnchor))}function va(e,t,n,r,i=null){let a=t.targetStart=n(``),o=t.targetAnchor=n(``);return a[el]=o,e&&(r(a,e,i),r(o,e,i)),o}function ya(){let e={isMounted:!1,isLeaving:!1,isUnmounting:!1,leavingVNodes:new Map};return _l(()=>{e.isMounted=!0}),bl(()=>{e.isUnmounting=!0}),e}function ba(e){let t=e[0];if(e.length>1){for(let n of e)if(n.type!==xu){t=n;break}}return t}function xa(e,t,n,r){let{appear:i,mode:a,persisted:o=!1,onBeforeEnter:s,onEnter:c,onAfterEnter:l,onEnterCancelled:u,onBeforeLeave:d,onLeave:f,onAfterLeave:p,onLeaveCancelled:m,onBeforeAppear:h,onAppear:g,onAfterAppear:_,onAppearCancelled:v}=t,y=String(e.key),b=function(e,t){let{leavingVNodes:n}=e,r=n.get(t.type);return r||(r=Object.create(null),n.set(t.type,r)),r}(n,e),x=(e,t)=>{e&&Ci(e,r,9,t)},S=(e,t)=>{let n=t[1];x(e,t),C(e)?e.every(e=>e.length<=1)&&n():e.length<=1&&n()},w={mode:a,persisted:o,beforeEnter(t){let r=s;if(!n.isMounted){if(i)r=h||s;else return}t[cl]&&t[cl](!0);let a=b[y];if(a&&xs(e,a)){let e=a.el[cl];if(!e){let t=Ta(a);e=t&&t.el[cl]}e&&e()}x(r,[t])},enter(e){if(e[cl]){w.delayedLeave&&w.delayedLeave();return}let t=c,r=l,a=u;if(!n.isMounted){if(i)t=g||c,r=_||l,a=v||u;else return}let o=!1;e[ll]=t=>{o||(o=!0,x(t?a:r,[e]),w.delayedLeave&&w.delayedLeave(),e[ll]=void 0)};let s=e[ll].bind(null,!1);t?S(t,[e,s]):s()},leave(t,r){let i=String(e.key);if(t[ll]&&t[ll](!0),n.isUnmounting)return r();x(d,[t]);let a=!1;t[cl]=n=>{a||(a=!0,r(),x(n?m:p,[t]),t[cl]=void 0,b[i]===e&&delete b[i])};let o=t[cl].bind(null,!1);b[i]=e,f?S(f,[t,o]):o()},clone(e){let i=xa(e,t,n,r);return i.afterLeave=()=>{w.afterLeave&&w.afterLeave()},i.delayLeave=(e,t,n)=>{w.delayLeave?w.delayLeave(e,t,n):n()},i.delayedLeave=()=>{w.delayedLeave&&w.delayedLeave()},i}};return w}function Sa(e){if(!ml(e))return tl(e.type)&&e.children?ba(e.children):e;if(e.component)return e.component.subTree;let{shapeFlag:t,children:n}=e;if(n){if(t&16)return n[0];if(t&32&&E(n.default))return n.default()}}function Ca(e,t){if(e.shapeFlag&6&&e.component){e.transition=t;let n=e.component.subTree;Ca(tl(n.type)&&Sa(n)||n,t)}else if(e.shapeFlag&128){let n=e.suspense;if(n){let e=n.isHydrating?n.pendingBranch:n.activeBranch;e&&Ca(e,t.clone(e))}else e.ssContent.transition=t.clone(e.ssContent),e.ssFallback.transition=t.clone(e.ssFallback)}else if(e.transition=t,e.type===q&&C(e.children)){let n=wo(e.children,!1);n&&Ca(n,t)}}function wa(e,t=!1,n){let r=[],i=0;for(let a=0;a<e.length;a++){let o=e[a],s=n==null?o.key:String(n)+String(o.key==null?a:o.key);o.type===q?(o.patchFlag&128&&i++,r=r.concat(wa(o.children,t,s))):(t||o.type!==xu)&&r.push(s==null?o:ws(o,{key:s}))}if(i>1)for(let e=0;e<r.length;e++)r[e].patchFlag=-2;return r}function Ta(e){if(e.component)return Ta(e.component.subTree);if(e.type===q){let t=C(e.children)&&wo(e.children,!1);return t?Ta(t):void 0}if(e.type!==xu)return e}function z(e,t){return E(e)?y({name:e.name},t,{setup:e}):e}function Ea(){let e=id();return e?(e.appContext.config.idPrefix||`v`)+`-`+e.ids[0]+e.ids[1]++:``}function eo(e,t){let n;return!!((n=Object.getOwnPropertyDescriptor(e,t))&&!n.configurable)}function to(e,t,n,r,i=!1){if(C(e)){e.forEach((e,a)=>to(e,t&&(C(t)?t[a]:t),n,r,i));return}if(pl(r)&&!i){r.shapeFlag&512&&r.type.__asyncResolved&&r.component.subTree.component&&to(e,t,n,r.component.subTree);return}let a=r.shapeFlag&4?uc(r.component):r.el,o=i?null:a,{i:s,r:c}=e,l=t&&t.r,u=s.refs===p?s.refs={}:s.refs,d=s.setupState,f=P(d),m=d===p?g:e=>!eo(u,e)&&S(f,e),h=(e,t)=>!(t&&eo(u,t));if(l!=null&&l!==c){if(no(t),D(l))u[l]=null,m(l)&&(d[l]=null);else if(_n(l)){let e=t;h(l,e.k)&&(l.value=null),e.k&&(u[e.k]=null)}}if(E(c))Si(c,s,12,[o,u]);else{let t=D(c),r=_n(c);if(t||r){let s=()=>{if(e.f){let n=t?m(c)?d[c]:u[c]:h(c)||!e.k?c.value:u[e.k];if(i)C(n)&&b(n,a);else if(C(n))n.includes(a)||n.push(a);else if(t)u[c]=[a],m(c)&&(d[c]=u[c]);else{let t=[a];h(c,e.k)&&(c.value=t),e.k&&(u[e.k]=t)}}else t?(u[c]=o,m(c)&&(d[c]=o)):r&&(h(c,e.k)&&(c.value=o),e.k&&(u[e.k]=o))};if(o){let t=()=>{s(),fl.delete(e)};t.id=-1,fl.set(e,t),_u(t,n)}else no(e),s()}}}function no(e){let t=fl.get(e);t&&(t.flags|=8,fl.delete(e))}function ro(e,t,n=rd){let r=e.__wdc||=()=>{let t=n;for(;t;){if(t.isDeactivated)return;t=t.parent}return e()};if(ao(t,r,n),n){let e=n.parent;for(;e&&e.parent;)ml(e.parent.vnode)&&io(r,t,n,e),e=e.parent}}function io(e,t,n,r){let i=ao(t,e,r,!0),a=ao(`um`,()=>b(r[t],i),n);a.flags=16}function ao(e,t,n=rd,r=!1){if(n){let i=n[e]||(n[e]=[]),a=t.__weh||=(...r)=>{mt();let i=sd(n),a=Ci(t,n,e,r);return i(),ht(),a};return r?i.unshift(a):i.push(a),a}}function oo(e){return D(e)?so(Sl,e,!1)||e:e||Cl}function so(e,t,n=!0,r=!1){let i=Sc||rd;if(i){let n=i.type;if(e===Sl){let e=dc(n,!1);if(e&&(e===t||e===A(t)||e===fe(A(t))))return n}let a=co(i[e]||n[e],t)||co(i.appContext[e],t);return!a&&r?n:a}}function co(e,t){return e&&(e[t]||e[A(t)]||e[fe(A(t))])}function lo(e,t,n,r){let i,a=n&&n[r],o=C(e);if(o||D(e)){let n=o&&pn(e),r=!1,s=!1;n&&(r=!hn(e),s=mn(e),e=St(e)),i=Array(e.length);for(let n=0,o=e.length;n<o;n++)i[n]=t(r?s?fi(di(e[n])):di(e[n]):e[n],n,void 0,a&&a[n])}else if(typeof e==`number`){if(!Number.isInteger(e)||e<0)i=[];else{i=Array(e);for(let n=0;n<e;n++)i[n]=t(n+1,n,void 0,a&&a[n])}}else if(O(e)){if(e[Symbol.iterator])i=Array.from(e,(e,n)=>t(e,n,void 0,a&&a[n]));else{let n=Object.keys(e);i=Array(n.length);for(let r=0,o=n.length;r<o;r++){let o=n[r];i[r]=t(e[o],o,r,a&&a[r])}}}else i=[];return n&&(n[r]=i),i}function uo(e,t){for(let n=0;n<t.length;n++){let r=t[n];if(C(r))for(let t=0;t<r.length;t++)e[r[t].name]=r[t].fn;else r&&(e[r.name]=r.key?(...e)=>{let t=r.fn(...e);return t&&(t.key=r.key),t}:r.fn)}return e}function B(e,t,n,r,i,a){if(n??={},Sc.ce||Sc.parent&&pl(Sc.parent)&&Sc.parent.ce){let e=a!=null&&n.key==null?y({},n,{key:a}):n,i=Object.keys(e).length>0;return t!==\"default\"&&(e.name=t),V(),U(q,null,[J(`slot`,e,r&&r())],i?-2:64)}let o=e[t];o&&o._c&&(o._d=!1);let s=Cu.length,c;V();try{let i=o&&fo(o(n)),s=n.key||a||i&&i.key;c=U(q,{key:(s&&!te(s)?s:`_${t}`)+(!i&&r?`_fb`:``)},i||(r?r():[]),i&&e._===1?64:-2)}catch(e){for(let e=Cu.length;e>s;e--)_s();throw e}finally{o&&o._c&&(o._d=!0)}return!i&&c.scopeId&&(c.slotScopeIds=[c.scopeId+`-s`]),c}function fo(e){return e.some(e=>!bs(e)||!(e.type===xu||e.type===q&&!fo(e.children)))?e:null}function po(){return ho(`useSlots`).slots}function mo(){return ho(`useAttrs`).attrs}function ho(e){let t=id();return t.setupContext||=lc(t)}function go(e){return C(e)?e.reduce((e,t)=>(e[t]=null,e),{}):e}function _o(){return{app:null,config:{isNativeTag:g,performance:!1,globalProperties:{},optionMergeStrategies:{},errorHandler:void 0,warnHandler:void 0,compilerOptions:{}},mixins:[],components:{},directives:{},provides:Object.create(null),optionsCache:new WeakMap,propsCache:new WeakMap,emitsCache:new WeakMap}}function vo(e,t){return function(n,r=null){E(n)||(n=y({},n)),r!=null&&!O(r)&&(r=null);let i=_o(),a=new WeakSet,o=[],s=!1,c=i.app={_uid:tu++,_component:n,_props:r,_container:null,_context:i,_instance:null,version:md,get config(){return i.config},set config(e){},use(e,...t){return a.has(e)||(e&&E(e.install)?(a.add(e),e.install(c,...t)):E(e)&&(a.add(e),e(c,...t))),c},mixin(e){return c},component(e,t){return t?(i.components[e]=t,c):i.components[e]},directive(e,t){return t?(i.directives[e]=t,c):i.directives[e]},mount(a,o,l){if(!s){let u=c._ceVNode||J(n,r);return u.appContext=i,l===!0?l=`svg`:l===!1&&(l=void 0),o&&t?t(u,a):e(u,a,l),s=!0,c._container=a,a.__vue_app__=c,uc(u.component)}},onUnmount(e){o.push(e)},unmount(){s&&(Ci(o,c._instance,16),e(null,c._container),delete c._container.__vue_app__)},provide(e,t){return i.provides[e]=t,c},runWithContext(e){let t=nu;nu=c;try{return e()}finally{nu=t}}};return c}}function yo(e,t,n=p){let r=id(),i=A(t),a=de(t),o=ru(e,i),s=function(e){return new hi(e)}((o,s)=>{let c,l=p,u;return function(e,t){return ma(e,null,{flush:`sync`})}(()=>{let t=e[i];M(c,t)&&(c=t,s())}),{get(){return o(),n.get?n.get(c):c},set(e){let o=n.set?n.set(e):e;if(!M(o,c)&&!(l!==p&&M(e,l)))return;let d=r.vnode.props,f=!!(d&&(t in d||i in d||a in d)&&(`onUpdate:${t}`in d||`onUpdate:${i}`in d||`onUpdate:${a}`in d));f||(c=e,s()),r.emit(`update:${t}`,o),M(e,l)&&(M(e,o)&&!M(o,u)||f&&l!==p&&!M(o,c))&&s(),l=e,u=o}}});return s[Symbol.iterator]=()=>{let e=0;return{next(){return e<2?{value:e++?o||p:s,done:!1}:{done:!0}}}},s}function bo(e,t,...n){if(e.isUnmounted)return;let r=e.vnode.props||p,i=n,a=t.startsWith(`update:`),o=a&&ru(r,t.slice(7));o&&(o.trim&&(i=n.map(e=>D(e)?e.trim():e)),o.number&&(i=i.map(ge)));let s,c=r[s=pe(t)]||r[s=pe(A(t))];!c&&a&&(c=r[s=pe(de(t))]),c&&Ci(c,e,6,i);let l=r[s+`Once`];if(l){if(!e.emitted)e.emitted={};else if(e.emitted[s])return;e.emitted[s]=!0,Ci(l,e,6,i)}}function xo(e,t,n=!1){let r=t.emitsCache,i=r.get(e);if(i!==void 0)return i;let a=e.emits,o={};return a?(C(a)?a.forEach(e=>o[e]=null):y(o,a),O(e)&&r.set(e,o),o):(O(e)&&r.set(e,null),null)}function So(e,t){return!e||!_(t)?!1:(t=t.slice(2),t=t===`Once`?t:t.replace(/Once$/,``),S(e,t[0].toLowerCase()+t.slice(1))||S(e,de(t))||S(e,t))}function Co(e){let{type:t,vnode:n,proxy:r,withProxy:i,propsOptions:[a],slots:o,attrs:s,emit:c,render:l,renderCache:u,props:d,data:f,setupState:p,ctx:m,inheritAttrs:h}=e,g=ca(e),_,y;try{if(n.shapeFlag&4){let e=i||r,t=e;_=Ts(l.call(t,e,u,d,p,f,m)),y=s}else{let e=t;_=Ts(e.length>1?e(d,{attrs:s,slots:o,emit:c}):e(d,null)),y=t.props?s:iu(s)}}catch(t){Cu.length=0,wi(t,e,1),_=J(xu)}let b=_;if(y&&h!==!1){let e=Object.keys(y),{shapeFlag:t}=b;e.length&&t&7&&(a&&e.some(v)&&(y=au(y,a)),b=ws(b,y,!1,!0))}return n.dirs&&(b=ws(b,null,!1,!0),b.dirs=b.dirs?b.dirs.concat(n.dirs):n.dirs),n.transition&&Ca(tl(b.type)&&Sa(b)||b,n.transition),_=b,ca(g),_}function wo(e,t=!0){let n;for(let t=0;t<e.length;t++){let r=e[t];if(bs(r)){if(r.type!==xu||r.children===`v-if`){if(n)return;n=r}}else return}return n}function To(e,t,n){let{props:r,children:i,component:a}=e,{props:o,children:s,patchFlag:c}=t,l=a.emitsOptions;if(t.dirs||t.transition)return!0;if(n&&c>=0){if(c&1024)return!0;if(c&16)return r?Eo(r,o,l):!!o;if(c&8){let e=t.dynamicProps;for(let t=0;t<e.length;t++){let n=e[t];if(es(o,r,n)&&!So(l,n))return!0}}}else return(i||s)&&(!s||!s.$stable)?!0:r===o?!1:r?!o||Eo(r,o,l):!!o;return!1}function Eo(e,t,n){let r=Object.keys(t);if(r.length!==Object.keys(e).length)return!0;for(let i=0;i<r.length;i++){let a=r[i];if(!S(e,a)||es(t,e,a)&&!So(n,a))return!0}return!1}function es(e,t,n){let r=e[n],i=t[n];return n===`style`&&O(r)&&O(i)?!d(r,i):r!==i}function ts({vnode:e,parent:t,suspense:n},r){for(;t;){let n=t.subTree;if(n.suspense&&n.suspense.activeBranch===e&&(n.suspense.vnode.el=n.el=r,e=n),n===e)(e=t.vnode).el=r,t=t.parent;else break}n&&n.activeBranch===e&&(n.vnode.el=r)}function ns(e,t,n,r=!1){let i={},a=su();e.propsDefaults=Object.create(null),is(e,t,i,a);for(let t in e.propsOptions[0])t in i||(i[t]=void 0);e.props=n?r?i:function(e){return fn(e,!1,ti,ai,ci)}(i):e.type.props?i:a,e.attrs=a}function rs(e,t,n,r){let{props:i,attrs:a,vnode:{patchFlag:o}}=e,s=P(i),[c]=e.propsOptions,l=!1;if((r||o>0)&&!(o&16)){if(o&8){let n=e.vnode.dynamicProps;for(let r=0;r<n.length;r++){let o=n[r];if(So(e.emitsOptions,o))continue;let u=t[o];if(c){if(S(a,o))u!==a[o]&&(a[o]=u,l=!0);else{let t=A(o);i[t]=as(c,s,t,u,e,!1)}}else u!==a[o]&&(a[o]=u,l=!0)}}}else{is(e,t,i,a)&&(l=!0);let r;for(let a in s)t&&(S(t,a)||(r=de(a))!==a&&S(t,r))||(c?n&&(n[a]!==void 0||n[r]!==void 0)&&(i[a]=as(c,s,a,void 0,e,!0)):delete i[a]);if(a!==s)for(let e in a)t&&S(t,e)||(delete a[e],l=!0)}l&&yt(e.attrs,`set`,``)}function is(e,t,n,r){let[i,a]=e.propsOptions,o=!1,s;if(t)for(let c in t){if(se(c))continue;let l=t[c],u;i&&S(i,u=A(c))?!a||!a.includes(u)?n[u]=l:(s||={})[u]=l:So(e.emitsOptions,c)||c in r&&l===r[c]||(r[c]=l,o=!0)}if(a){let t=P(n),r=s||p;for(let o=0;o<a.length;o++){let s=a[o];n[s]=as(i,t,s,r[s],e,!S(r,s))}}return o}function as(e,t,n,r,i,a){let o=e[n];if(o!=null){let e=S(o,`default`);if(e&&r===void 0){let e=o.default;if(o.type!==Function&&!o.skipFactory&&E(e)){let{propsDefaults:a}=i;if(n in a)r=a[n];else{let o=sd(i);r=a[n]=e.call(null,t),o()}}else r=e;i.ce&&i.ce._setProp(n,r)}o[0]&&(a&&!e?r=!1:o[1]&&(r===``||r===de(n))&&(r=!0))}return r}function os(e,t,n=!1){let r=t.propsCache,i=r.get(e);if(i)return i;let a=e.props,o={},s=[];if(!a)return O(e)&&r.set(e,m),m;if(C(a))for(let e=0;e<a.length;e++){let t=A(a[e]);ss(t)&&(o[t]=p)}else if(a)for(let e in a){let t=A(e);if(ss(t)){let n=a[e],r=o[t]=C(n)||E(n)?{type:n}:y({},n),i=r.type,c=!1,l=!0;if(C(i))for(let e=0;e<i.length;++e){let t=i[e],n=E(t)&&t.name;if(n===`Boolean`){c=!0;break}n===`String`&&(l=!1)}else c=E(i)&&i.name===`Boolean`;r[0]=c,r[1]=l,(c||S(r,`default`))&&s.push(t)}}let c=[o,s];return O(e)&&r.set(e,c),c}function ss(e){return e[0]!==`$`&&!se(e)}function cs(e,t){let n=ye();n.__VUE__=!0;let{insert:r,remove:i,patchProp:a,createElement:o,createText:s,createComment:c,setText:l,setElementText:u,parentNode:d,nextSibling:f,setScopeId:g=h,insertStaticContent:_}=e,v=(e,t,n,r=null,i=null,a=null,o=void 0,s=null,c=!!t.dynamicChildren)=>{if(e===t)return;e&&!xs(e,t)&&(r=he(e),j(e,i,a,!0),e=null),t.patchFlag===-2&&(c=!1,t.dynamicChildren=null),t.dynamicChildren&&e&&e.dynamicChildren&&e.dynamicChildren.hasOnce&&(t.dynamicChildren===m&&(t.dynamicChildren=[]),t.dynamicChildren.hasOnce=!0);let{type:l,ref:u,shapeFlag:d}=t;switch(l){case bu:y(e,t,n,r);break;case xu:b(e,t,n,r);break;case Su:e??x(t,n,r,o);break;case q:ne(e,t,n,r,i,a,o,s,c);break;default:d&1?w(e,t,n,r,i,a,o,s,c):d&6?re(e,t,n,r,i,a,o,s,c):(d&64||d&128)&&l.process(e,t,n,r,i,a,o,s,c,_e)}u!=null&&i?to(u,e&&e.ref,a,t||e,!t):u==null&&e&&e.ref!=null&&to(e.ref,null,a,e,!0)},y=(e,t,n,i)=>{if(e==null)r(t.el=s(t.children),n,i);else{let n=t.el=e.el;t.children!==e.children&&l(n,t.children)}},b=(e,t,n,i)=>{e==null?r(t.el=c(t.children||``),n,i):t.el=e.el},x=(e,t,n,r)=>{[e.el,e.anchor]=_(e.children,t,n,r,e.el,e.anchor)},S=({el:e,anchor:t},n,i)=>{let a;for(;e&&e!==t;)a=f(e),r(e,n,i),e=a;r(t,n,i)},C=({el:e,anchor:t})=>{let n;for(;e&&e!==t;)n=f(e),i(e),e=n;i(t)},w=(e,t,n,r,i,a,o,s,c)=>{if(t.type===`svg`?o=`svg`:t.type===`math`&&(o=`mathml`),e==null)T(t,n,r,i,a,o,s,c);else{let n=e.el&&e.el._isVueCE?e.el:null;try{n&&n._beginPatch(),D(e,t,i,a,o,s,c)}finally{n&&n._endPatch()}}},T=(e,t,n,i,s,c,l,d)=>{let f,p,{props:m,shapeFlag:h,transition:g,dirs:_}=e;if(f=e.el=o(e.type,c,m&&m.is,m),h&8?u(f,e.children):h&16&&E(e.children,f,null,i,s,ls(e,c),l,d),_&&ua(e,null,i,`created`),ee(f,e,e.scopeId,l,i),m){for(let e in m)e!==`value`&&!se(e)&&a(f,e,null,m[e],c,i);`value`in m&&a(f,`value`,null,m.value,c),(p=m.onVnodeBeforeMount)&&nc(p,i,e)}_&&ua(e,null,i,`beforeMount`);let v=function(e,t){return(!e||e&&!e.pendingBranch)&&t&&!t.persisted}(s,g);v?g.beforeEnter(f):g&&!g.persisted&&(f[yu]=!0),r(f,t,n),((p=m&&m.onVnodeMounted)||v||_)&&_u(()=>{try{p&&nc(p,i,e),v&&g.enter(f),_&&ua(e,null,i,`mounted`)}finally{}},s)},ee=(e,t,n,r,i)=>{if(n&&g(e,n),r)for(let t=0;t<r.length;t++)g(e,r[t]);if(i){let n=i.subTree;if(t===n||vu(n.type)&&(n.ssContent===t||n.ssFallback===t)){let t=i.vnode;ee(e,t,t.scopeId,t.slotScopeIds,i.parent)}}},E=(e,t,n,r,i,a,o,s,c=0)=>{for(let l=c;l<e.length;l++){let c=e[l]=s?Es(e[l]):Ts(e[l]);v(null,c,t,n,r,i,a,o,s)}},D=(e,t,n,r,i,o,s)=>{let c=t.el=e.el,{patchFlag:l,dynamicChildren:d,dirs:f}=t;l|=e.patchFlag&16;let m=e.props||p,h=t.props||p,g;if(n&&us(n,!1),(g=h.onVnodeBeforeUpdate)&&nc(g,n,t,e),f&&ua(t,e,n,`beforeUpdate`),n&&us(n,!0),d&&(!e.dynamicChildren||e.dynamicChildren.length!==d.length)&&(l=0,s=!1,d=null),(m.innerHTML&&h.innerHTML==null||m.textContent&&h.textContent==null)&&u(c,``),d?te(e.dynamicChildren,d,c,n,r,ls(t,i),o):s||ce(e,t,c,null,n,r,ls(t,i),o,!1),l>0){if(l&16)O(c,m,h,n,i);else if(l&2&&m.class!==h.class&&a(c,`class`,null,h.class,i),l&4&&a(c,`style`,m.style,h.style,i),l&8){let e=t.dynamicProps;for(let t=0;t<e.length;t++){let r=e[t],o=m[r],s=h[r];(s!==o||r===`value`)&&a(c,r,o,s,i,n)}}l&1&&e.children!==t.children&&u(c,t.children)}else!s&&d==null&&O(c,m,h,n,i);((g=h.onVnodeUpdated)||f)&&_u(()=>{g&&nc(g,n,t,e),f&&ua(t,e,n,`updated`)},r)},te=(e,t,n,r,i,a,o)=>{for(let s=0;s<t.length;s++){let c=e[s],l=t[s],u=c.el||hs(c),f=u&&(c.type===q||!xs(c,l)||c.shapeFlag&198)?d(u):n;v(c,l,f,null,r,i,a,o,!0)}},O=(e,t,n,r,i)=>{if(t!==n){if(t!==p)for(let o in t)!se(o)&&!(o in n)&&a(e,o,t[o],null,i,r);for(let o in n){if(se(o))continue;let s=n[o],c=t[o];s!==c&&o!==`value`&&a(e,o,c,s,i,r)}`value`in n&&a(e,`value`,t.value,n.value,i)}},ne=(e,t,n,i,a,o,c,l,u)=>{let d=t.el=e?e.el:s(``),f=t.anchor=e?e.anchor:s(``),{patchFlag:p,dynamicChildren:m,slotScopeIds:h}=t;h&&(l=l?l.concat(h):h),e==null?(r(d,n,i),r(f,n,i),E(t.children||[],n,f,a,o,c,l,u)):p>0&&p&64&&m&&e.dynamicChildren&&e.dynamicChildren.length===m.length?(te(e.dynamicChildren,m,n,a,o,c,l),(t.key!=null||a&&t===a.subTree)&&ds(e,t,!0)):ce(e,t,n,f,a,o,c,l,u)},re=(e,t,n,r,i,a,o,s,c)=>{t.slotScopeIds=s,e==null?t.shapeFlag&512?i.ctx.activate(t,n,r,o,c):ie(t,n,r,i,a,o,c):ae(e,t,c)},ie=(e,t,n,r,i,a,o)=>{let s=e.component=rc(e,r,i);if(ml(e)&&(s.ctx.renderer=_e),ac(s,!1,o),s.asyncDep){if(i&&i.registerDep(s,oe,o,a),!e.el){let r=s.subTree=J(xu);b(null,r,t,n),e.placeholder=r.el}}else oe(s,e,t,n,i,a,o)},ae=(e,t,n)=>{let r=t.component=e.component;if(To(e,t,n)){if(r.asyncDep&&!r.asyncResolved){t.el=e.el,t.placeholder=e.placeholder,k(r,t,n);return}r.next=t,r.update()}else t.el=e.el,t.placeholder=e.placeholder,r.vnode=t},oe=(e,t,n,r,i,a,o)=>{let s=()=>{if(e.isMounted){let{next:t,bu:n,u:r,parent:s,vnode:c}=e;{let n=ps(e);if(n){t&&(t.el=c.el,k(e,t,o)),n.asyncDep.then(()=>{let t=()=>{e.job.flags&8||(i&&i.pendingBranch?_u(t,i):l())};t.flags=48,_u(t,i)});return}}let u=t,f;us(e,!1),t?(t.el=c.el,k(e,t,o)):t=c,n&&me(n),(f=t.props&&t.props.onVnodeBeforeUpdate)&&nc(f,s,t,c),us(e,!0);let p=Co(e),m=e.subTree;e.subTree=p,v(m,p,d(m.el||hs(m)),he(m),e,i,a),t.el=p.el,u===null&&ts(e,p.el),r&&_u(r,i),(f=t.props&&t.props.onVnodeUpdated)&&_u(()=>nc(f,s,t,c),i)}else{let o,{el:s,props:c}=t,{bm:l,m:u,parent:d,root:f,type:p}=e,m=pl(t);if(us(e,!1),l&&me(l),!m&&(o=c&&c.onVnodeBeforeMount)&&nc(o,d,t),us(e,!0),s&&be){let t=()=>{e.subTree=Co(e),be(s,e.subTree,e,i,null)};m&&p.__asyncHydrate?p.__asyncHydrate(s,e,t):t()}else{f.ce&&f.ce._hasShadowRoot()&&f.ce._injectChildStyle(p,e.parent?e.parent.type:void 0);let o=e.subTree=Co(e);v(null,o,n,r,e,i,a),t.el=o.el}if(u&&_u(u,i),!m&&(o=c&&c.onVnodeMounted)){let e=t;_u(()=>nc(o,d,e),i)}(t.shapeFlag&256||d&&pl(d.vnode)&&d.vnode.shapeFlag&256)&&e.a&&_u(e.a,i),e.isMounted=!0,t=n=r=null}};e.scope.on();let c=e.effect=new ar(s);e.scope.off();let l=e.update=c.run.bind(c),u=e.job=c.runIfDirty.bind(c);u.i=e,u.id=e.uid,c.scheduler=()=>ta(u),us(e,!0),l()},k=(e,t,n)=>{t.component=e;let r=e.vnode.props;e.vnode=t,e.next=null,rs(e,t.props,r,n),gu(e,t.children,n),mt(),ia(e),ht()},ce=(e,t,n,r,i,a,o,s,c=!1)=>{let l=e&&e.children,d=e?e.shapeFlag:0,f=t.children,{patchFlag:p,shapeFlag:m}=t;if(p>0){if(p&128){ue(l,f,n,r,i,a,o,s,c);return}if(p&256){le(l,f,n,r,i,a,o,s,c);return}}m&8?(d&16&&M(l,i,a),f!==l&&u(n,f)):d&16?m&16?ue(l,f,n,r,i,a,o,s,c):M(l,i,a,!0):(d&8&&u(n,``),m&16&&E(f,n,r,i,a,o,s,c))},le=(e,t,n,r,i,a,o,s,c)=>{e||=m,t||=m;let l=e.length,u=t.length,d=Math.min(l,u),f=0;for(;f<d;f++){let r=t[f]=c?Es(t[f]):Ts(t[f]);v(e[f],r,n,null,i,a,o,s,c)}l>u?M(e,i,a,!0,!1,d):E(t,n,r,i,a,o,s,c,d)},ue=(e,t,n,r,i,a,o,s,c)=>{let l=0,u=t.length,d=e.length-1,f=u-1;for(;l<=d&&l<=f;){let r=e[l],u=t[l]=c?Es(t[l]):Ts(t[l]);if(xs(r,u))v(r,u,n,null,i,a,o,s,c);else break;l++}for(;l<=d&&l<=f;){let r=e[d],l=t[f]=c?Es(t[f]):Ts(t[f]);if(xs(r,l))v(r,l,n,null,i,a,o,s,c);else break;d--,f--}if(l>d){if(l<=f){let e=f+1,d=e<u?t[e].el:r;for(;l<=f;)v(null,t[l]=c?Es(t[l]):Ts(t[l]),n,d,i,a,o,s,c),l++}}else if(l>f)for(;l<=d;)j(e[l],i,a,!0),l++;else{let p=l,h=l,g=new Map;for(l=h;l<=f;l++){let e=t[l]=c?Es(t[l]):Ts(t[l]);e.key!=null&&g.set(e.key,l)}let _,y=0,b=f-h+1,x=!1,S=0,C=Array(b);for(l=0;l<b;l++)C[l]=0;for(l=p;l<=d;l++){let r=e[l],u;if(y>=b)j(r,i,a,!0);else{if(r.key!=null)u=g.get(r.key);else for(_=h;_<=f;_++)if(C[_-h]===0&&xs(r,t[_])){u=_;break}u===void 0?j(r,i,a,!0):(C[u-h]=l+1,u>=S?S=u:x=!0,v(r,t[u],n,null,i,a,o,s,c),y++)}}let w=x?fs(C):m;for(_=w.length-1,l=b-1;l>=0;l--){let e=h+l,d=t[e],f=t[e+1],p=e+1<u?f.el||hs(f):r;C[l]===0?v(null,d,n,p,i,a,o,s,c):x&&(_<0||l!==w[_]?A(d,n,p,2):_--)}}},A=(e,t,n,a,o=null)=>{let{el:s,type:c,transition:l,children:u,shapeFlag:d}=e;if(d&6)A(e.component.subTree,t,n,a);else if(d&128)e.suspense.move(t,n,a);else if(d&64)c.move(e,t,n,_e);else if(c===q){r(s,t,n);for(let e=0;e<u.length;e++)A(u[e],t,n,a);r(e.anchor,t,n)}else if(c===Su)S(e,t,n);else if(a!==2&&d&1&&l){if(a===0)l.persisted&&!s[cl]?r(s,t,n):(l.beforeEnter(s),r(s,t,n),_u(()=>l.enter(s),o));else{let{leave:a,delayLeave:o,afterLeave:c}=l,u=()=>{e.ctx.isUnmounted?i(s):r(s,t,n)},d=()=>{let e=s._isLeaving||!!s[cl];s._isLeaving&&s[cl](!0),l.persisted&&!e?u():a(s,()=>{u(),c&&c()})};o?o(s,u,d):d()}}else r(s,t,n)},j=(e,t,n,r=!1,i=!1)=>{let{type:a,props:o,ref:s,children:c,dynamicChildren:l,shapeFlag:u,patchFlag:d,dirs:f,cacheIndex:p,memo:m}=e;if((d===-2||l&&l.hasOnce)&&(i=!1),s!=null&&(mt(),to(s,null,n,e,!0),ht()),p==null||e.ctx&&e.ctx!==t||(t.renderCache[p]=void 0),u&256&&t.ctx.deactivate(e))return;let h=u&1&&f,g=!pl(e),_;if(g&&(_=o&&o.onVnodeBeforeUnmount)&&nc(_,t,e),u&6)pe(e.component,n,r);else{if(u&128){e.suspense.unmount(n,r);return}h&&ua(e,null,t,`beforeUnmount`),u&64?e.type.remove(e,t,n,_e,r):l&&!l.hasOnce&&(a!==q||d>0&&d&64)?M(l,t,n,!1,!0):(a===q&&d&384||!i&&u&16)&&M(c,t,n),r&&de(e)}let v=m!=null&&p==null;(g&&(_=o&&o.onVnodeUnmounted)||h||v)&&_u(()=>{_&&nc(_,t,e),h&&ua(e,null,t,`unmounted`),v&&(e.el=null)},n)},de=e=>{let{type:t,el:n,anchor:r,transition:a}=e,o=t===q;if(o&&!a){fe(n,r);return}if(t===Su){C(e),a&&!a.persisted&&a.afterLeave&&a.afterLeave();return}let s=o?Ta(e):e,c=()=>{o?d(n)&&fe(n,r):i(n),a&&!a.persisted&&a.afterLeave&&a.afterLeave()};if(s&&s.shapeFlag&1&&a&&!a.persisted){let{leave:e,delayLeave:t}=a,n=s.el,r=()=>e(n,c);t?t(n,c,r):r()}else c()},fe=(e,t)=>{let n;for(;e!==t;)n=f(e),i(e),e=n;i(t)},pe=(e,t,n)=>{let{bum:r,scope:i,job:a,subTree:o,um:s,m:c,a:l}=e;ms(c),ms(l),r&&me(r),i.stop(),a?(a.flags|=8,j(o,e,t,n)):o&&(o.transition=e.vnode.transition,j(o,e,t,n)),s&&_u(s,t);let u=()=>{e.isUnmounted=!0};u.flags=16,_u(u,t)},M=(e,t,n,r=!1,i=!1,a=0)=>{for(let o=a;o<e.length;o++)j(e[o],t,n,r,i)},he=e=>{if(e.shapeFlag&6)return he(e.component.subTree);if(e.shapeFlag&128)return e.suspense.next();let t=f(e.anchor||e.el),n=t&&t[el];return n?f(n):t},ge=(e,t,n)=>{oa(()=>{e==null?t._vnode&&j(t._vnode,null,null,!0):v(t._vnode||null,e,t,null,null,null,n),t._vnode=e},e&&t._vnode?void 0:e&&e.component?e.component.uid:nd)},_e={p:v,um:j,m:A,r:de,mt:ie,mc:E,pc:ce,pbc:te,n:he,o:e},ve,be;return t&&([ve,be]=t(_e)),{render:ge,hydrate:ve,createApp:vo(ge,ve)}}function ls({type:e,props:t},n){return n===`svg`&&e===`foreignObject`||n===`mathml`&&e===`annotation-xml`&&t&&t.encoding&&t.encoding.includes(`html`)?void 0:n}function us({effect:e,job:t},n){n?(e.flags|=32,t.flags|=4):(e.flags&=-33,t.flags&=-5)}function ds(e,t,n=!1){let r=e.children,i=t.children;if(C(r)&&C(i))for(let e=0;e<r.length;e++){let t=r[e],a=i[e];a.shapeFlag&1&&!a.dynamicChildren&&((a.patchFlag<=0||a.patchFlag===32)&&(a=i[e]=Es(i[e]),a.el=t.el),!n&&a.patchFlag!==-2&&ds(t,a)),a.type===bu&&(a.patchFlag===-1&&(a=i[e]=Es(a)),a.el=t.el),a.type===Su&&(a=i[e]=Es(a),a.el=t.el,a.anchor=t.anchor),a.type===xu&&!a.el&&(a.el=t.el)}}function fs(e){let t=e.slice(),n=[0],r,i,a,o,s,c=e.length;for(r=0;r<c;r++){let c=e[r];if(c!==0){if(i=n[n.length-1],e[i]<c){t[r]=i,n.push(r);continue}for(a=0,o=n.length-1;a<o;)s=a+o>>1,e[n[s]]<c?a=s+1:o=s;c<e[n[a]]&&(a>0&&(t[r]=n[a-1]),n[a]=r)}}for(a=n.length,o=n[a-1];a-->0;)n[a]=o,o=t[o];return n}function ps(e){let t=e.subTree.component;if(t)return t.asyncDep&&!t.asyncResolved?t:ps(t)}function ms(e){if(e)for(let t=0;t<e.length;t++)e[t].flags|=8}function hs(e){if(e.placeholder)return e.placeholder;let t=e.component;if(t)return hs(t.subTree);let n=e.suspense;return n&&n.activeBranch?hs(n.activeBranch):null}function gs(e,t){t&&t.pendingBranch?C(e)?t.effects.push(...e):t.effects.push(e):ra(e)}function V(e=!1){Cu.push(wu=e?null:[])}function _s(){Cu.pop(),wu=Cu[Cu.length-1]||null}function vs(e,t=!1){Tu+=e,e<0&&wu&&t&&(wu.hasOnce=!0)}function ys(e){return e.dynamicChildren=Tu>0?wu||m:null,_s(),Tu>0&&wu&&wu.push(e),e}function H(e,t,n,r,i,a){return ys(W(e,t,n,r,i,a,!0))}function U(e,t,n,r,i){return ys(J(e,t,n,r,i,!0))}function bs(e){return e?e.__v_isVNode===!0:!1}function xs(e,t){return e.type===t.type&&e.key===t.key}function W(e,t=null,n=null,r=0,i=null,a=e===q?0:1,o=!1,s=!1){let c={__v_isVNode:!0,__v_skip:!0,type:e,props:t,key:t&&Eu(t),ref:t&&ed(t),scopeId:Cc,slotScopeIds:null,children:n,component:null,suspense:null,ssContent:null,ssFallback:null,dirs:null,transition:null,el:null,anchor:null,target:null,targetStart:null,targetAnchor:null,staticCount:0,shapeFlag:a,patchFlag:r,dynamicProps:i,dynamicChildren:null,appContext:null,ctx:Sc};return s?(ec(c,n),a&128&&e.normalize(c)):n&&(c.shapeFlag|=D(n)?8:16),Tu>0&&!o&&wu&&(c.patchFlag>0||a&6)&&c.patchFlag!==32&&wu.push(c),c}function Ss(e,t=null,r=null,a=0,o=null,s=!1){var c;if(e&&e!==Cl||(e=xu),bs(e)){let n=ws(e,t,!0);if(r&&ec(n,r),Tu>0&&!s&&wu){let t=n.shapeFlag&6?wu.indexOf(e):-1;t>-1?wu[t]=n:wu.push(n)}return n.patchFlag=-2,n}if(c=e,E(c)&&`__vccOpts`in c&&(e=e.__vccOpts),t){t=Cs(t);let{class:e,style:r}=t;e&&!D(e)&&(t.class=i(e)),O(r)&&(gn(r)&&!C(r)&&(r=y({},r)),t.style=n(r))}let l=D(e)?1:vu(e)?128:tl(e)?64:O(e)?4:E(e)?2:0;return W(e,t,r,a,o,l,s,!0)}function Cs(e){return e?gn(e)?y({},e):cu(e)?y({},e[fd]||e):e:null}function ws(e,t,n=!1,r=!1){let{props:i,ref:a,patchFlag:o,children:s,transition:c}=e,l=t?tc(i||{},t):i,u={__v_isVNode:!0,__v_skip:!0,type:e.type,props:l,key:l&&Eu(l),ref:t&&t.ref?n&&a?C(a)?a.concat(ed(t)):[a,ed(t)]:ed(t):a,scopeId:e.scopeId,slotScopeIds:e.slotScopeIds,children:s,target:e.target,targetStart:e.targetStart,targetAnchor:e.targetAnchor,staticCount:e.staticCount,shapeFlag:e.shapeFlag,patchFlag:t&&e.type!==q?o===-1?16:o|16:o,dynamicProps:e.dynamicProps,dynamicChildren:e.dynamicChildren,appContext:e.appContext,dirs:e.dirs,transition:c,component:e.component,suspense:e.suspense,ssContent:e.ssContent&&ws(e.ssContent),ssFallback:e.ssFallback&&ws(e.ssFallback),placeholder:e.placeholder,el:e.el,anchor:e.anchor,ctx:e.ctx,ce:e.ce,cacheIndex:e.cacheIndex};return c&&r&&Ca(u,c.clone(u)),u}function G(e=` `,t=0){return J(bu,null,e,t)}function K(e=``,t=!1){return t?(V(),U(xu,null,e)):J(xu,null,e)}function Ts(e){return e==null||typeof e==`boolean`?J(xu):C(e)?J(q,null,e.slice()):bs(e)?Es(e):J(bu,null,String(e))}function Es(e){return e.el===null&&e.patchFlag!==-1||e.memo?e:ws(e)}function ec(e,t){let n=0,{shapeFlag:r}=e;if(t==null)t=null;else if(C(t))n=16;else if(typeof t==`object`){if(r&65){let n=t.default;n&&(n._c&&(n._d=!1),ec(e,n()),n._c&&(n._d=!0));return}{n=32;let r=t._;!r&&!cu(t)?t._ctx=Sc:r===3&&Sc&&(Sc.slots._===1?t._=1:(t._=2,e.patchFlag|=1024))}}else if(E(t)){if(r&65){ec(e,{default:t});return}t={default:t,_ctx:Sc},n=32}else t=String(t),r&64?(n=16,t=[G(t)]):n=8;e.children=t,e.shapeFlag|=n}function tc(...e){let t={};for(let r=0;r<e.length;r++){let a=e[r];for(let e in a)if(e===`class`)t.class!==a.class&&(t.class=i([t.class,a.class]));else if(e===`style`)t.style=n([t.style,a.style]);else if(_(e)){let n=t[e],r=a[e];r&&n!==r&&!(C(n)&&n.includes(r))?t[e]=n?[].concat(n,r):r:r==null&&n==null&&!v(e)&&(t[e]=r)}else e!==``&&(t[e]=a[e])}return t}function nc(e,t,n,r=null){Ci(e,t,7,[n,r])}function rc(e,t,n){let r=e.type,i=(t?t.appContext:e.appContext)||td,a={uid:nd++,vnode:e,type:r,parent:t,appContext:i,root:null,next:null,subTree:null,effect:null,update:null,job:null,scope:new nr(!0),render:null,proxy:null,exposed:null,exposeProxy:null,withProxy:null,provides:t?t.provides:Object.create(i.provides),ids:t?t.ids:[``,0,0],accessCache:null,renderCache:[],components:null,directives:null,propsOptions:os(r,i),emitsOptions:xo(r,i),emit:null,emitted:null,propsDefaults:p,inheritAttrs:r.inheritAttrs,ctx:p,data:p,props:p,attrs:p,slots:p,refs:p,setupState:p,setupContext:null,suspense:n,suspenseId:n?n.pendingId:0,asyncDep:null,asyncResolved:!1,isMounted:!1,isUnmounted:!1,isDeactivated:!1,bc:null,c:null,bm:null,m:null,bu:null,u:null,um:null,bum:null,da:null,a:null,rtg:null,rtc:null,ec:null,sp:null};return a.ctx={_:a},a.root=t?t.root:a,a.emit=bo.bind(null,a),e.ce&&e.ce(a),a}function ic(e){return e.vnode.shapeFlag&4}function ac(e,t=!1,n=!1){t&&od(t);let{props:r,children:i}=e.vnode,a=ic(e);ns(e,r,a,t),hu(e,i,n||t);let o=a?oc(e,t):void 0;return t&&od(!1),o}function oc(e,t){let n=e.type;e.accessCache=Object.create(null),e.proxy=new Proxy(e.ctx,eu);let{setup:r}=n;if(r){mt();let n=e.setupContext=r.length>1?lc(e):null,i=sd(e),a=Si(r,e,0,[e.props,n]),o=ne(a);if(ht(),i(),(o||e.sp)&&!pl(e)&&function(e){e.ids=[e.ids[0]+e.ids[2]+++`-`,0,0]}(e),o){if(a.then(cd,cd),t)return a.then(n=>{od(!0);try{sc(e,n,t)}finally{od(!1)}}).catch(t=>{wi(t,e,0,void 0,!0),e.ssrRender=(e,t)=>t(`\\x3C!---->`)});e.asyncDep=a}else sc(e,a,t)}else cc(e,t)}function sc(e,t,n){E(t)?e.type.__ssrInlineRender?e.ssrRender=t:e.render=t:O(t)&&(e.setupState=xn(t)),cc(e,n)}function cc(e,t,n){let r=e.type;if(!e.render){if(!t&&ud&&!r.render){let t=r.template||!1;if(t){let{isCustomElement:n,compilerOptions:i}=e.appContext.config,{delimiters:a,compilerOptions:o}=r;r.render=ud(t,y(y({isCustomElement:n,delimiters:a},i),o))}}e.render=r.render||h,dd&&dd(e)}}function lc(e){return{attrs:new Proxy(e.attrs,pd),slots:e.slots,emit:e.emit,expose:t=>{e.exposed=t||{}}}}function uc(e){var t;return e.exposed?e.exposeProxy||=new Proxy(xn((t=e.exposed,!S(t,`__v_skip`)&&Object.isExtensible(t)&&he(t,`__v_skip`,!0),t)),{get(t,n){if(n in t)return t[n];if(n in Tl)return Tl[n](e)},has(e,t){return t in e||t in Tl}}):e.proxy}function dc(e,t=!0){return E(e)?e.displayName||e.name:e.name||t&&e.__name}function fc(e,t,n){try{vs(-1);let r=arguments.length;return r===2?O(t)&&!C(t)?bs(t)?J(e,null,[t]):J(e,t):J(e,null,t):(r>3?n=Array.prototype.slice.call(arguments,2):r===3&&bs(n)&&(n=[n]),J(e,t,n))}finally{vs(1)}}var pc,mc,hc,gc,_c,vc,yc,bc,xc,Sc,Cc,wc,Tc,Ec,el,tl,nl,rl,il,al,ol,sl,cl,ll,ul,dl,fl,pl,ml,hl,gl,_l,vl,yl,bl,xl,Sl,Cl,wl,Tl,El,eu,tu,nu,ru,iu,au,ou,su,cu,lu,uu,du,fu,pu,mu,hu,gu,_u,vu,yu,q,bu,xu,Su,Cu,wu,Tu,Eu,ed,J,td,nd,rd,id,ad,od,sd,cd,ld,ud,dd,fd,pd,Y,md,hd=e((()=>{xi(),tt(),pc=[],mc=-1,hc=[],gc=null,_c=0,vc=Promise.resolve(),yc=null,bc=!1,xc=e=>e.id==null?e.flags&2?-1:1/0:e.id,Cc=Sc=null,wc=Symbol.for(`v-scx`),Tc=()=>fa(wc),Ec=new WeakMap,el=Symbol(`_vte`),tl=e=>e.__isTeleport,nl=e=>e&&(e.disabled||e.disabled===``),rl=e=>e&&(e.defer||e.defer===``),il=e=>typeof SVGElement<`u`&&e instanceof SVGElement,al=e=>typeof MathMLElement==`function`&&e instanceof MathMLElement,ol=(e,t)=>{let n=e&&e.to;return D(n)?t?t(n):null:n},sl={name:`Teleport`,__isTeleport:!0,process(e,t,n,r,i,a,o,s,c,l){let{mc:u,pc:d,pbc:f,o:{insert:p,querySelector:m,createText:h,createComment:g,parentNode:_}}=l,v=nl(t.props),{dynamicChildren:y}=t,b=(e,t,n)=>{e.shapeFlag&16&&u(e.children,t,n,i,a,o,s,c)},x=(e=t)=>{let n=nl(e.props),r=e.target=ol(e.props,m),a=va(r,e,h,p);r&&(o!==`svg`&&il(r)?o=`svg`:o!==`mathml`&&al(r)&&(o=`mathml`),i&&i.isCE&&(i.ce._teleportTargets||(i.ce._teleportTargets=new Set)).add(r),n||(b(e,r,a),_a(e,!1)))},S=e=>{let t=()=>{if(Ec.get(e)===t){if(Ec.delete(e),nl(e.props)){let t=_(e.el)||n;b(e,t,e.anchor),_a(e,!0)}x(e)}};Ec.set(e,t),_u(t,a)};if(e==null){let e=t.el=h(``),i=t.anchor=h(``);if(p(e,n,r),p(i,n,r),rl(t.props)||a&&a.pendingBranch){S(t);return}v&&(b(t,n,i),_a(t,!0)),x()}else{t.el=e.el;let r=t.anchor=e.anchor,u=Ec.get(e);if(u){u.flags|=8,Ec.delete(e),S(t);return}t.targetStart=e.targetStart;let p=t.target=e.target,h=t.targetAnchor=e.targetAnchor,g=nl(e.props),_=g?n:p,b=g?r:h;if(o===`svg`||il(p)?o=`svg`:(o===`mathml`||al(p))&&(o=`mathml`),y?(f(e.dynamicChildren,y,_,i,a,o,s),ds(e,t,!0)):c||d(e,t,_,b,i,a,o,s,!1),v)g?t.props&&e.props&&t.props.to!==e.props.to&&(t.props.to=e.props.to):ha(t,n,r,l,1);else if((t.props&&t.props.to)!==(e.props&&e.props.to)){let e=ol(t.props,m);e&&(t.target=e,ha(t,e,null,l,0))}else g&&ha(t,p,h,l,1);_a(t,v)}},remove(e,t,n,{um:r,o:{remove:i}},a){let{shapeFlag:o,children:s,anchor:c,targetStart:l,targetAnchor:u,target:d,props:f}=e,p=nl(f),m=a||!p,h=Ec.get(e);if(h&&(h.flags|=8,Ec.delete(e)),d&&(i(l),i(u)),a&&i(c),!h&&(p||d)&&o&16)for(let e=0;e<s.length;e++){let i=s[e];r(i,t,n,m,!!i.dynamicChildren)}},move:ha,hydrate:ga},cl=Symbol(`_leaveCb`),ll=Symbol(`_enterCb`),ul=[Function,Array],dl={mode:String,appear:Boolean,persisted:Boolean,onBeforeEnter:ul,onEnter:ul,onAfterEnter:ul,onEnterCancelled:ul,onBeforeLeave:ul,onLeave:ul,onAfterLeave:ul,onLeaveCancelled:ul,onBeforeAppear:ul,onAppear:ul,onAfterAppear:ul,onAppearCancelled:ul},fl=new WeakMap,ye().requestIdleCallback,ye().cancelIdleCallback,pl=e=>!!e.type.__asyncLoader,ml=e=>e.type.__isKeepAlive,hl=e=>(t,n=rd)=>{ld&&e!==`sp`||ao(e,(...e)=>t(...e),n)},gl=hl(`bm`),_l=hl(`m`),vl=hl(`bu`),yl=hl(`u`),bl=hl(`bum`),xl=hl(`um`),hl(`sp`),hl(`rtg`),hl(`rtc`),Sl=`components`,Cl=Symbol.for(`v-ndc`),wl=e=>e?ic(e)?uc(e):wl(e.parent):null,Tl=y(Object.create(null),{$:e=>e,$el:e=>e.vnode.el,$data:e=>e.data,$props:e=>e.props,$attrs:e=>e.attrs,$slots:e=>e.slots,$refs:e=>e.refs,$parent:e=>wl(e.parent),$root:e=>wl(e.root),$host:e=>e.ce,$emit:e=>e.emit,$options:e=>e.type,$forceUpdate:e=>e.f||=()=>{ta(e.update)},$nextTick:e=>e.n||=Ei.bind(e.proxy),$watch:e=>h}),El=(e,t)=>e!==p&&!e.__isScriptSetup&&S(e,t),eu={get({_:e},t){if(t===`__v_skip`)return!0;let{ctx:n,setupState:r,data:i,props:a,accessCache:o,type:s,appContext:c}=e;if(t[0]!==`$`){let e=o[t];if(e!==void 0)switch(e){case 1:return r[t];case 2:return i[t];case 4:return n[t];case 3:return a[t]}else if(El(r,t))return o[t]=1,r[t];else if(S(a,t))return o[t]=3,a[t];else if(n!==p&&S(n,t))return o[t]=4,n[t];else o[t]=0}let l=Tl[t],u,d;if(l)return t===`$attrs`&&vt(e.attrs,`get`,``),l(e);if((u=s.__cssModules)&&(u=u[t]))return u;if(n!==p&&S(n,t))return o[t]=4,n[t];if(d=c.config.globalProperties,S(d,t))return d[t]},set({_:e},t,n){let{data:r,setupState:i,ctx:a}=e;return El(i,t)?(i[t]=n,!0):S(e.props,t)||t[0]===`$`&&t.slice(1)in e?!1:(a[t]=n,!0)},has({_:{data:e,setupState:t,accessCache:n,ctx:r,appContext:i,props:a,type:o}},s){let c;return!!(n[s]||El(t,s)||S(a,s)||S(r,s)||S(Tl,s)||S(i.config.globalProperties,s)||(c=o.__cssModules)&&c[s])},defineProperty(e,t,n){return n.get==null?S(n,`value`)&&this.set(e,t,n.value,null):e._.accessCache[t]=0,Reflect.defineProperty(e,t,n)}},tu=0,nu=null,ru=(e,t)=>t===`modelValue`||t===`model-value`?e.modelModifiers:e[`${t}Modifiers`]||e[`${A(t)}Modifiers`]||e[`${de(t)}Modifiers`],iu=e=>{let t;for(let n in e)(n===`class`||n===`style`||_(n))&&((t||={})[n]=e[n]);return t},au=(e,t)=>{let n={};for(let r in e)v(r)&&r.slice(9)in t||(n[r]=e[r]);return n},ou={},su=()=>Object.create(ou),cu=e=>Object.getPrototypeOf(e)===ou,lu=e=>e===`_`||e===`_ctx`||e===`$stable`,uu=e=>C(e)?e.map(Ts):[Ts(e)],du=(e,t,n)=>{if(t._n)return t;let r=L((...e)=>uu(t(...e)),n);return r._c=!1,r},fu=(e,t,n)=>{let r=e._ctx;for(let n in e){if(lu(n))continue;let i=e[n];if(E(i))t[n]=du(n,i,r);else if(i!=null){let e=uu(i);t[n]=()=>e}}},pu=(e,t)=>{let n=uu(t);e.slots.default=()=>n},mu=(e,t,n)=>{for(let r in t)(n||!lu(r))&&(e[r]=t[r])},hu=(e,t,n)=>{let r=e.slots=su();if(e.vnode.shapeFlag&32){let e=t._;e?(mu(r,t,n),n&&he(r,`_`,e,!0)):fu(t,r)}else t&&pu(e,t)},gu=(e,t,n)=>{let{vnode:r,slots:i}=e,a=!0,o=p;if(r.shapeFlag&32){let e=t._;e?n&&e===1?a=!1:mu(i,t,n):(a=!t.$stable,fu(t,i)),o=t}else t&&(pu(e,t),o={default:1});if(a)for(let e in i)!lu(e)&&o[e]==null&&delete i[e]},_u=gs,vu=e=>e.__isSuspense,yu=Symbol(`_deferredEnter`),q=Symbol.for(`v-fgt`),bu=Symbol.for(`v-txt`),xu=Symbol.for(`v-cmt`),Su=Symbol.for(`v-stc`),Cu=[],wu=null,Tu=1,Eu=({key:e})=>e??null,ed=({ref:e,ref_key:t,ref_for:n})=>(typeof e==`number`&&(e=``+e),e==null?null:D(e)||_n(e)||E(e)?{i:Sc,r:e,k:t,f:!!n}:e),J=Ss,td=_o(),nd=0,rd=null,id=()=>rd||Sc;{let e=ye(),t=(t,n)=>{let r;return(r=e[t])||(r=e[t]=[]),r.push(n),e=>{r.length>1?r.forEach(t=>t(e)):r[0](e)}};ad=t(`__VUE_INSTANCE_SETTERS__`,e=>rd=e),od=t(`__VUE_SSR_SETTERS__`,e=>ld=e)}sd=e=>{let t=rd;return ad(e),e.scope.on(),()=>{e.scope.off(),ad(t)}},cd=()=>{rd&&rd.scope.off(),ad(null)},ld=!1,fd=Symbol(),pd={get(e,t){return vt(e,`get`,``),t===fd?e:e[t]}},Y=(e,t)=>wn(e,t,ld),md=`3.5.48`}));function gd(e){let t={};for(let n in e)n in op||(t[n]=e[n]);if(e.css===!1)return t;let{name:n=`v`,type:r,duration:i,enterFromClass:a=`${n}-enter-from`,enterActiveClass:o=`${n}-enter-active`,enterToClass:s=`${n}-enter-to`,appearFromClass:c=a,appearActiveClass:l=o,appearToClass:u=s,leaveFromClass:d=`${n}-leave-from`,leaveActiveClass:f=`${n}-leave-active`,leaveToClass:p=`${n}-leave-to`}=e,m=_d(i),h=m&&m[0],g=m&&m[1],{onBeforeEnter:_,onEnter:v,onEnterCancelled:b,onLeave:x,onLeaveCancelled:S,onBeforeAppear:C=_,onAppear:w=v,onAppearCancelled:T=b}=t,ee=(e,t,n,r)=>{e._enterResolve=void 0,e._enterCancelled=r,bd(e,t?u:s),bd(e,t?l:o),n&&n()},E=(e,t)=>{e._leaveResolve=void 0,e._isLeaving=!1,bd(e,d),bd(e,p),bd(e,f),t&&t()},D=e=>(t,n)=>{let i=e?w:v,o=()=>{t._enterResolve===o&&ee(t,e,n)};t._enterResolve=o,cp(i,[t,o]),xd(()=>{bd(t,e?c:a),t._enterResolve===o&&(yd(t,e?u:s),lp(i)||Sd(t,r,h,o))})};return y(t,{onBeforeEnter(e){cp(_,[e]),yd(e,a),yd(e,o)},onBeforeAppear(e){cp(C,[e]),yd(e,c),yd(e,l)},onEnter:D(!1),onAppear:D(!0),onLeave(e,t){e._isLeaving=!0;let n=()=>{e._leaveResolve===n&&E(e,t)};e._leaveResolve=n,yd(e,d),e._enterCancelled?(yd(e,f),Ed(e)):(Ed(e),yd(e,f)),xd(()=>{e._leaveResolve===n&&(bd(e,d),yd(e,p),lp(x)||Sd(e,r,g,n))}),cp(x,[e,n])},onEnterCancelled(e){ee(e,!1,void 0,!0),cp(b,[e])},onAppearCancelled(e){ee(e,!0,void 0,!0),cp(T,[e])},onLeaveCancelled(e){E(e),cp(S,[e])}})}function _d(e){if(e==null)return null;if(O(e))return[vd(e.enter),vd(e.leave)];{let t=vd(e);return[t,t]}}function vd(e){return _e(e)}function yd(e,t){t.split(/\\s+/).forEach(t=>t&&e.classList.add(t)),(e[ap]||(e[ap]=new Set)).add(t)}function bd(e,t){t.split(/\\s+/).forEach(t=>t&&e.classList.remove(t));let n=e[ap];n&&(n.delete(t),n.size||(e[ap]=void 0))}function xd(e){requestAnimationFrame(()=>{requestAnimationFrame(e)})}function Sd(e,t,n,r){let i=e._endId=++up,a=()=>{i===e._endId&&r()};if(n!=null)return setTimeout(a,n);let{type:o,timeout:s,propCount:c}=Cd(e,t);if(!o)return r();let l=o+`end`,u=0,d=()=>{e.removeEventListener(l,f),a()},f=t=>{t.target===e&&++u>=c&&d()};setTimeout(()=>{u<c&&d()},s+1),e.addEventListener(l,f)}function Cd(e,t){let n=window.getComputedStyle(e),r=e=>(n[e]||``).split(`, `),i=r(`${rp}Delay`),a=r(`${rp}Duration`),o=wd(i,a),s=r(`${ip}Delay`),c=r(`${ip}Duration`),l=wd(s,c),u=null,d=0,f=0;t===rp?o>0&&(u=rp,d=o,f=a.length):t===ip?l>0&&(u=ip,d=l,f=c.length):(d=Math.max(o,l),u=d>0?o>l?rp:ip:null,f=u?u===rp?a.length:c.length:0);let p=u===rp&&/\\b(?:transform|all)(?:,|$)/.test(r(`${rp}Property`).toString());return{type:u,timeout:d,propCount:f,hasTransform:p}}function wd(e,t){for(;e.length<t.length;)e=e.concat(e);return Math.max(...t.map((t,n)=>Td(t)+Td(e[n])))}function Td(e){return e===`auto`?0:Number(e.slice(0,-1).replace(`,`,`.`))*1e3}function Ed(e){return(e?e.ownerDocument:document).body.offsetHeight}function ef(e,t){e.style.display=t?e[dp]:`none`,e[fp]=!t}function tf(e,{props:t}){let n=e.style.display,r=t&&t.style;return n===`none`&&r&&(nf(mp||=document.createElement(`div`),null,r),n=mp.style.display,mp.style.cssText=``),n===`none`?``:n}function nf(e,t,n){let r=e.style,i=D(n),a=!1;if(n&&!i){if(t){if(D(t))for(let e of t.split(`;`)){let t=e.slice(0,e.indexOf(`:`)).trim();n[t]??rf(r,t,``)}else for(let e in t)n[e]??rf(r,e,``)}for(let i in n){i===`display`&&(a=!0);let o=n[i];o==null?rf(r,i,``):of(e,i,!D(t)&&t?t[i]:void 0,o)||rf(r,i,o)}}else if(i){if(t!==n){let e=r[hp];e&&(n+=`;`+e),r.cssText=n,a=gp.test(n)}}else t&&e.removeAttribute(`style`);dp in e&&(i&&t===n||(e[dp]=a?r.display:``),e[fp]&&(r.display=`none`))}function rf(e,t,n){if(C(n))n.forEach(n=>rf(e,t,n));else if(n??=``,t.startsWith(`--`))_p.test(n)?e.setProperty(t,n.replace(_p,``),`important`):e.setProperty(t,n);else{let r=af(e,t);_p.test(n)?e.setProperty(de(r),n.replace(_p,``),`important`):e[r]=n}}function af(e,t){let n=yp[t];if(n)return n;let r=A(t);if(r!==`filter`&&r in e)return yp[t]=r;r=fe(r);for(let n=0;n<vp.length;n++){let i=vp[n]+r;if(i in e)return yp[t]=i}return t}function of(e,t,n,r){return e.tagName===`TEXTAREA`&&(t===`width`||t===`height`)&&D(r)&&n===r}function sf(e,t,n,r,i,a=we(t)){r&&t.startsWith(`xlink:`)?n==null?e.removeAttributeNS(bp,t.slice(6,t.length)):e.setAttributeNS(bp,t,n):n==null||a&&!o(n)?e.removeAttribute(t):e.setAttribute(t,a?``:te(n)?String(n):n)}function cf(e,t,n,r,i){if(t===`innerHTML`||t===`textContent`){n!=null&&(e[t]=t===`innerHTML`?wf(n):n);return}let a=e.tagName;if(t===`value`&&a!==`PROGRESS`&&!a.includes(`-`)){let r=a===`OPTION`?e.getAttribute(`value`)||``:e.value,i=n==null?e.type===`checkbox`?`on`:``:String(n);r===i&&`_value`in e||(e.value=i),n??e.removeAttribute(t),e._value=n;return}let s=!1;if(n===``||n==null){let r=typeof e[t];r===`boolean`?n=o(n):n==null&&r===`string`?(n=``,s=!0):r===`number`&&(n=0,s=!0)}try{e[t]=n}catch{}s&&e.removeAttribute(i||t)}function lf(e,t,n,r,i=null){let a=e[xp]||(e[xp]={}),o=a[t];if(r&&o)o.value=r;else{let[n,s]=uf(t);r?function(e,t,n,r){e.addEventListener(t,n,r)}(e,n,a[t]=df(r,i),s):o&&(function(e,t,n,r){e.removeEventListener(t,n,r)}(e,n,o,s),a[t]=void 0)}}function uf(e){let t,n;for(;(n=e.match(Sp))&&!Cp.test(e);)t||={},e=e.slice(0,e.length-n[1].length),t[n[1].toLowerCase()]=!0;return[e[2]===`:`?e.slice(3):de(e.slice(2)),t]}function df(e,t){let n=e=>{if(!e._vts)e._vts=Date.now();else if(e._vts<=n.attached)return;let r=n.value;if(C(r)){let n=e.stopImmediatePropagation;e.stopImmediatePropagation=()=>{n.call(e),e._stopped=!0};let i=r.slice(),a=[e];for(let n=0;n<i.length&&!e._stopped;n++){let e=i[n];e&&Ci(e,t,5,a)}}else Ci(r,t,5,[e])};return n.value=e,n.attached=Ep(),n}function ff(e,t,n,r){if(r)return!!(t===`innerHTML`||t===`textContent`||t in e&&em(t)&&E(n));if(t===`spellcheck`||t===`draggable`||t===`translate`||t===`autocorrect`||t===`sandbox`&&e.tagName===`IFRAME`||t===`form`||t===`list`&&e.tagName===`INPUT`||t===`type`&&e.tagName===`TEXTAREA`)return!1;if(t===`width`||t===`height`){let t=e.tagName;if(t===`IMG`||t===`VIDEO`||t===`CANVAS`||t===`SOURCE`)return!1}return em(t)&&D(n)?!1:t in e}function pf(e,t){let n=e._def.props;if(!n)return!1;let r=A(t);return Array.isArray(n)?n.some(e=>A(e)===r):Object.keys(n).some(e=>A(e)===r)}function mf(e){let t=e.el;t[im]&&t[im](),t[am]&&t[am]()}function hf(e){return e.moveClass||`${e.name||`v`}-move`}function gf(e){let t=nm.get(e),n=rm.get(e),r=t.left-n.left,i=t.top-n.top;if(r||i){let t=e.el,n=t.style,a=t.getBoundingClientRect(),o=1,s=1;return t.offsetWidth&&(o=a.width/t.offsetWidth),t.offsetHeight&&(s=a.height/t.offsetHeight),Number.isFinite(o)&&o!==0||(o=1),Number.isFinite(s)&&s!==0||(s=1),Math.abs(o-1)<.01&&(o=1),Math.abs(s-1)<.01&&(s=1),n.transform=n.webkitTransform=`translate(${r/o}px,${i/s}px)`,n.transitionDuration=`0s`,e}}function _f(e,t){let n=e.getBoundingClientRect();return{left:n.left-(t?t.left:0),top:n.top-(t?t.top:0)}}function vf(e){let t;for(let n=e.parent;n;n=n.parent){let r=om.get(n);if(r){let i=yf(n.vnode.el,e.vnode.el);i&&(t||=[]).push(y(_f(i),{item:i,willMove:r}))}}return t}function yf(e,t){let n=e.nodeType===1?e:e.parentNode;for(;t&&t.parentNode!==n;)t=t.parentNode;if(t&&t.nodeType===1)return t}function bf(e,t,n){let r=e.cloneNode(),i=e[ap];i&&i.forEach(e=>{e.split(/\\s+/).forEach(e=>e&&r.classList.remove(e))}),n.split(/\\s+/).forEach(e=>e&&r.classList.add(e)),r.style.display=`none`;let a=t.nodeType===1?t:t.parentNode;a.appendChild(r);let{hasTransform:o}=Cd(r);return a.removeChild(r),o}function xf(e){if(e instanceof SVGElement)return`svg`;if(typeof MathMLElement==`function`&&e instanceof MathMLElement)return`mathml`}var Sf,Cf,wf,Tf,Ef,ep,tp,np,rp,ip,ap,op,sp,cp,lp,up,dp,fp,pp,mp,hp,gp,_p,vp,yp,bp,xp,Sp,Cp,wp,Tp,Ep,em,tm,nm,rm,im,am,om,sm,cm,lm,um,dm,fm,pm,mm,hm,gm,_m=e((()=>{if(hd(),hd(),tt(),Sf=void 0,Cf=typeof window<`u`&&window.trustedTypes)try{Sf=Cf.createPolicy(`vue`,{createHTML:e=>e})}catch{}wf=Sf?e=>Sf.createHTML(e):e=>e,Tf=`http://www.w3.org/2000/svg`,Ef=`http://www.w3.org/1998/Math/MathML`,ep=typeof document<`u`?document:null,tp=ep&&ep.createElement(`template`),np={insert:(e,t,n)=>{t.insertBefore(e,n||null)},remove:e=>{let t=e.parentNode;t&&t.removeChild(e)},createElement:(e,t,n,r)=>{let i=t===`svg`?ep.createElementNS(Tf,e):t===`mathml`?ep.createElementNS(Ef,e):n?ep.createElement(e,{is:n}):ep.createElement(e);return e===`select`&&r&&r.multiple!=null&&i.setAttribute(`multiple`,r.multiple),i},createText:e=>ep.createTextNode(e),createComment:e=>ep.createComment(e),setText:(e,t)=>{e.nodeValue=t},setElementText:(e,t)=>{e.textContent=t},parentNode:e=>e.parentNode,nextSibling:e=>e.nextSibling,querySelector:e=>ep.querySelector(e),setScopeId(e,t){e.setAttribute(t,``)},insertStaticContent(e,t,n,r,i,a){let o=n?n.previousSibling:t.lastChild;if(i&&(i===a||i.nextSibling))for(;t.insertBefore(i.cloneNode(!0),n),i!==a&&(i=i.nextSibling););else{tp.innerHTML=wf(r===`svg`?`<svg>${e}</svg>`:r===`mathml`?`<math>${e}</math>`:e);let i=tp.content;if(r===`svg`||r===`mathml`){let e=i.firstChild;for(;e.firstChild;)i.appendChild(e.firstChild);i.removeChild(e)}t.insertBefore(i,n)}return[o?o.nextSibling:t.firstChild,n?n.previousSibling:t.lastChild]}},rp=`transition`,ip=`animation`,ap=Symbol(`_vtc`),op={name:String,type:String,css:{type:Boolean,default:!0},duration:[String,Number,Object],enterFromClass:String,enterActiveClass:String,enterToClass:String,appearFromClass:String,appearActiveClass:String,appearToClass:String,leaveFromClass:String,leaveActiveClass:String,leaveToClass:String},sp=y({},dl,op),cp=(e,t=[])=>{C(e)?e.forEach(e=>e(...t)):e&&e(...t)},lp=e=>e?C(e)?e.some(e=>e.length>1):e.length>1:!1,up=0,dp=Symbol(`_vod`),fp=Symbol(`_vsh`),pp={name:`show`,beforeMount(e,{value:t},n){e[dp]=tf(e,n);let{transition:r}=n;r&&t?r.beforeEnter(e):ef(e,t)},mounted(e,{value:t},{transition:n}){n&&t&&n.enter(e)},updated(e,{value:t,oldValue:n},{transition:r}){!t!=!n&&(r?t?(r.beforeEnter(e),ef(e,!0),r.enter(e)):r.leave(e,()=>{ef(e,!1)}):ef(e,t))},beforeUnmount(e,{value:t}){ef(e,t)}},hp=Symbol(``),gp=/(?:^|;)\\s*display\\s*:/,_p=/\\s*!important$/,vp=[`Webkit`,`Moz`,`ms`],yp={},bp=`http://www.w3.org/1999/xlink`,xp=Symbol(`_vei`),Sp=/(Once|Passive|Capture)$/,Cp=/^on:?(?:Once|Passive|Capture)$/,wp=0,Tp=Promise.resolve(),Ep=()=>wp||=(Tp.then(()=>wp=0),Date.now()),em=e=>e.charCodeAt(0)===111&&e.charCodeAt(1)===110&&e.charCodeAt(2)>96&&e.charCodeAt(2)<123,tm=(e,t,n,r,i,a)=>{let o=i===`svg`;t===`class`?function(e,t,n){let r=e[ap];r&&(t=(t?[t,...r]:[...r]).join(` `)),t==null?e.removeAttribute(`class`):n?e.setAttribute(`class`,t):e.className=t}(e,r,o):t===`style`?nf(e,n,r):_(t)?v(t)||lf(e,t,n,r,a):(t[0]===`.`?(t=t.slice(1),1):t[0]===`^`?(t=t.slice(1),0):ff(e,t,r,o))?(cf(e,t,r),e.tagName.includes(`-`)||t!==`value`&&t!==`checked`&&t!==`selected`||sf(e,t,r,o,a,t!==`value`)):e._isVueCE&&(pf(e,t)||e._def.__asyncLoader&&(/[A-Z]/.test(t)||!D(r)))?cf(e,A(t),r,a,t):(t===`true-value`?e._trueValue=r:t===`false-value`&&(e._falseValue=r),sf(e,t,r,o))},nm=new WeakMap,rm=new WeakMap,im=Symbol(`_moveCb`),am=Symbol(`_enterCb`),om=new WeakMap,sm=e=>(delete e.props.mode,e),cm=sm({name:`TransitionGroup`,props:y({},sp,{tag:String,moveClass:String}),setup(e,{slots:t}){let n=id(),r=ya(),i,a,o,s,c=()=>(s===void 0&&(s=i.length>0&&bf(i[0].el,n.vnode.el,hf(e))),s);return yl(()=>{if(om.delete(n),!c()){i=[],o=void 0;return}let t=hf(e);i.forEach(mf);let r=o&&function(e,t){let n=e.find(e=>e.willMove()&&e.item.contains(t));return n&&_f(n.item,n)}(o,n.vnode.el);o=void 0,i.forEach(e=>function(e,t){rm.set(e,_f(e.el,t))}(e,r));let a=i.filter(gf);Ed(n.vnode.el),a.forEach(e=>{let n=e.el,r=n.style;yd(n,t),r.transform=r.webkitTransform=r.transitionDuration=``;let i=n[im]=e=>{e&&e.target!==n||(!e||e.propertyName.endsWith(`transform`))&&(n.removeEventListener(`transitionend`,i),n[im]=null,bd(n,t))};n.addEventListener(`transitionend`,i)}),i=[]}),()=>{let l=P(e),u=gd(l),d=l.tag||q;if(i=[],s=void 0,a)for(let e=0;e<a.length;e++){let t=a[e];t.el&&t.el instanceof Element&&!t.el[fp]&&(i.push(t),Ca(t,xa(t,u,r,n)),nm.set(t,_f(t.el)))}a=t.default?wa(t.default()):[];for(let e=0;e<a.length;e++){let t=a[e];t.key!=null&&Ca(t,xa(t,u,r,n))}return i.length&&(o=vf(n),om.set(n,c)),J(d,null,a)}}}),lm=[`ctrl`,`shift`,`alt`,`meta`],um={stop:e=>e.stopPropagation(),prevent:e=>e.preventDefault(),self:e=>e.target!==e.currentTarget,ctrl:e=>!e.ctrlKey,shift:e=>!e.shiftKey,alt:e=>!e.altKey,meta:e=>!e.metaKey,left:e=>`button`in e&&e.button!==0,middle:e=>`button`in e&&e.button!==1,right:e=>`button`in e&&e.button!==2,exact:(e,t)=>lm.some(n=>e[`${n}Key`]&&!t.includes(n))},dm=(e,t)=>{if(!e)return e;let n=e._withMods||={},r=t.join(`.`);return n[r]||(n[r]=((n,...r)=>{for(let e=0;e<t.length;e++){let r=um[t[e]];if(r&&r(n,t))return}return e(n,...r)}))},fm={esc:`escape`,space:` `,up:`arrow-up`,left:`arrow-left`,right:`arrow-right`,down:`arrow-down`,delete:`backspace`},pm=(e,t)=>{let n=e._withKeys||={},r=t.join(`.`),i=n[r];if(i)return i;let a=t.some(e=>e===`left`||e===`right`);return n[r]=(n=>{if(!(`key`in n))return a?e(n):void 0;let r=de(n.key);if(t.some(e=>e===r||fm[e]===r))return e(n)})},mm=y({patchProp:tm},np),gm=((...e)=>{let t=(hm||=function(e){return cs(e)}(mm)).createApp(...e),{mount:n}=t;return t.mount=e=>{let r=D(e)?document.querySelector(e):e;if(!r)return;let i=t._component;E(i)||i.render||i.template||(i.template=r.innerHTML),r.nodeType===1&&(r.textContent=``);let a=n(r,!1,xf(r));return r instanceof Element&&(r.removeAttribute(`v-cloak`),r.setAttribute(`data-v-app`,``)),a},t})})),X=e((()=>{_m()})),vm={light:{text:`#262e30`,muted:`#5c5f61`,background:`#f0f0f0`,surface:`#ffffff`,raised:`#f4f4f4`,inset:`#eeeeee`,control:`#dfdfdf`,controlHover:`#d4d4d4`,border:`#dbdbdb`,controlBorder:`#7c8282`,primary:`#008172`,primaryHover:`#00675b`,onPrimary:`#ffffff`,primarySoft:`#bfe1de`,primaryText:`#00675b`,primaryMark:`#009688`,onState:`#ffffff`,danger:`#b42318`,dangerBg:`#fde4e1`,dangerSolid:`#c4281c`,dangerSolidHover:`#9c1f15`,onDangerSolid:`#ffffff`,warning:`#7a4f00`,warningBg:`#fdefc4`,success:`#0b6b3a`,successBg:`#d9f2e3`,info:`#1b5bb0`,infoBg:`#dbe9fb`,tool1:`#ff997d`,tool2:`#f4cf78`,tool3:`#a99bff`,tool4:`#78cfd5`,onTool:`#14181f`,onSolid:`#ffffff`,teal:`#00675b`,tealSoft:`#dbeae8`,onTeal:`#ffffff`,tealSolid:`#00675b`,sky:`#00628c`,skySoft:`#dbe9ef`,onSky:`#ffffff`,skySolid:`#00628c`,cobalt:`#2b55c5`,cobaltSoft:`#e1e7f7`,onCobalt:`#ffffff`,cobaltSolid:`#2b55c5`,violet:`#6240c8`,violetSoft:`#e9e4f7`,onViolet:`#ffffff`,violetSolid:`#6240c8`,magenta:`#a3247a`,magentaSoft:`#f2e0ec`,onMagenta:`#ffffff`,magentaSolid:`#a3247a`,lime:`#446600`,limeSoft:`#e5eadb`,onLime:`#ffffff`,limeSolid:`#446600`,orange:`#964700`,orangeSoft:`#f0e5db`,onOrange:`#ffffff`,orangeSolid:`#964700`},dark:{text:`#efeff0`,muted:`#b2b3b5`,background:`#242428`,surface:`#2d2d31`,raised:`#36363b`,inset:`#27272a`,control:`#3e3e45`,controlHover:`#4d4d54`,border:`#4a4a51`,controlBorder:`#818183`,primary:`#00675b`,primaryHover:`#008172`,onPrimary:`#ffffff`,primarySoft:`#223c3c`,primaryText:`#5eead4`,primaryMark:`#009688`,onState:`#10141a`,danger:`#ffaaa4`,dangerBg:`#4a2320`,dangerSolid:`#de3428`,dangerSolidHover:`#b42318`,onDangerSolid:`#ffffff`,warning:`#f3cc70`,warningBg:`#40321a`,success:`#7fdbab`,successBg:`#17392a`,info:`#9cc4ff`,infoBg:`#1c3050`,tool1:`#ff997d`,tool2:`#f4cf78`,tool3:`#a99bff`,tool4:`#78cfd5`,onTool:`#14181f`,onSolid:`#ffffff`,teal:`#79d8c7`,tealSoft:`#103d3c`,onTeal:`#1a2a2a`,tealSolid:`#00675b`,sky:`#72cdf4`,skySoft:`#103b51`,onSky:`#192931`,skySolid:`#00628c`,cobalt:`#9db8ff`,cobaltSoft:`#223569`,onCobalt:`#1f2632`,cobaltSolid:`#2b55c5`,violet:`#c0acff`,violetSoft:`#392c6a`,onViolet:`#242432`,violetSolid:`#6240c8`,magenta:`#f5a0d4`,magentaSoft:`#542149`,onMagenta:`#2c222c`,magentaSolid:`#a3247a`,lime:`#b9dc6c`,limeSoft:`#2c3c16`,onLime:`#232b1e`,limeSolid:`#446600`,orange:`#ffb27d`,orangeSoft:`#4f2f16`,onOrange:`#2d2520`,orangeSolid:`#964700`}};X();var ym={en:`en`,pt:`pt-BR`,es:`es`,de:`de`,zh:`zh-CN`,pl:`pl`,cs:`cs`,ru:`ru`,it:`it`};function bm(e){return e?ym[e.trim().toLowerCase().split(/[-_]/)[0]]:void 0}var xm=F(`en`);function Sm(e){xm.value=bm(e)??`en`}var Cm=!1,wm=`192.0.2.10`,Tm={en:{common:{details:`Details`,close:`Close`,back:`Back`,notifications:`Notifications`,more:`More`,less:`Less`,unknown:`Unknown`},printers:{printer:`Printer`,inUse:`In use`,use:`Use`,rename:`Rename`,remove:`Remove`,removeTitle:`Remove {name}?`,cancel:`Cancel`,none:`No saved printers`,name:`Name`,namePlaceholder:`Printer`,address:`Printer address`,addressPlaceholder:wm,add:`Add printer`,edit:`Edit`,save:`Save`,nameEmpty:`Type a name.`,addressEmpty:`Type the printer’s address.`,nameTaken:`Another printer has this name.`,addressTaken:`Another printer has this address.`},files:{newFolder:`New folder`,rename:`Rename`,refresh:`Refresh`,name:`Name`,move:`Move`,listView:`List`,gridView:`Grid`,removeFolderText:`Everything in it is deleted too. This can’t be undone.`,removeFolderTitle:e=>`Delete ${e}?`,folderError:{empty:`Type a name.`,invalid:`A name can't contain / or be . or ..`,spaces:`A name can't start or end with a space.`,long:`A name has at most 255 characters.`,taken:`This folder already has one with that name.`}},dashboard:{toolbar:`Dashboard layout`,layout:`Layout`,edit:`Edit layout`,save:`Save layout`,cancel:`Cancel`,add:`Add widget`,addTitle:`Widgets`,added:`On the dashboard`,close:`Close`,newLayout:`New layout`,rename:`Rename layout`,remove:`Delete layout`,reset:`Reset to default`,create:`Create`,apply:`Rename`,keep:`Keep it`,removeAsk:e=>`Delete the layout “${e}”? This cannot be undone.`,nameEmpty:`Type a name.`,nameTaken:`Another layout has this name.`,settings:e=>`${e} settings`,removeWidget:e=>`Remove ${e}`,widget:e=>`${e}: drag to move, arrow keys move, Shift and arrow keys resize, Delete removes`,place:(e,t,n,r,i)=>`${e}: column ${t}, row ${n}, ${r} by ${i}`,removed:e=>`${e} removed`,hint:`Drag a widget to move it and its edges or corners to resize it. Keyboard: arrow keys move, Shift and arrow keys resize, Delete removes.`,narrow:`Widen the window to edit the layout.`,empty:`No widgets on this layout. Edit the layout to add some.`,maximize:`Maximise`,restore:`Restore`,layoutMenu:`Layout actions`}},\"pt-BR\":{common:{details:`Detalhes`,close:`Fechar`,back:`Voltar`,notifications:`Notificações`,more:`Mais`,less:`Menos`,unknown:`Desconhecido`},printers:{printer:`Impressora`,inUse:`Em uso`,use:`Usar`,rename:`Renomear`,remove:`Remover`,removeTitle:`Remover {name}?`,cancel:`Cancelar`,none:`Nenhuma impressora salva`,name:`Nome`,namePlaceholder:`Impressora`,address:`Endereço da impressora`,addressPlaceholder:wm,add:`Adicionar impressora`,edit:`Editar`,save:`Salvar`,nameEmpty:`Digite um nome.`,addressEmpty:`Digite o endereço da impressora.`,nameTaken:`Outra impressora já tem este nome.`,addressTaken:`Outra impressora já tem este endereço.`},files:{newFolder:`Nova pasta`,rename:`Renomear`,refresh:`Atualizar`,name:`Nome`,move:`Mover`,listView:`Lista`,gridView:`Grade`,removeFolderText:`Tudo o que está dentro também é excluído. Isso não pode ser desfeito.`,removeFolderTitle:e=>`Excluir ${e}?`,folderError:{empty:`Digite um nome.`,invalid:`Um nome não pode conter / nem ser . ou ..`,spaces:`Um nome não pode começar nem terminar com espaço.`,long:`Um nome tem no máximo 255 caracteres.`,taken:`Esta pasta já tem um item com esse nome.`}},dashboard:{toolbar:`Layout do painel`,layout:`Layout`,edit:`Editar layout`,save:`Salvar layout`,cancel:`Cancelar`,add:`Adicionar widget`,addTitle:`Widgets`,added:`No painel`,close:`Fechar`,newLayout:`Novo layout`,rename:`Renomear layout`,remove:`Excluir layout`,reset:`Restaurar o padrão`,create:`Criar`,apply:`Renomear`,keep:`Manter`,removeAsk:e=>`Excluir o layout “${e}”? Isso não pode ser desfeito.`,nameEmpty:`Digite um nome.`,nameTaken:`Já existe um layout com este nome.`,settings:e=>`Configurações de ${e}`,removeWidget:e=>`Remover ${e}`,widget:e=>`${e}: arraste para mover; as setas movem, Shift e setas redimensionam, Delete remove`,place:(e,t,n,r,i)=>`${e}: coluna ${t}, linha ${n}, ${r} por ${i}`,removed:e=>`${e} removido`,hint:`Arraste um widget para movê-lo e as bordas ou os cantos para redimensioná-lo. Teclado: as setas movem, Shift e setas redimensionam, Delete remove.`,narrow:`Aumente a janela para editar o layout.`,empty:`Nenhum widget neste layout. Edite o layout para adicionar.`,maximize:`Maximizar`,restore:`Restaurar`,layoutMenu:`Ações do layout`}},es:{common:{details:`Detalles`,close:`Cerrar`,back:`Atrás`,notifications:`Notificaciones`,more:`Más`,less:`Menos`,unknown:`Desconocido`},printers:{printer:`Impresora`,inUse:`En uso`,use:`Usar`,rename:`Cambiar nombre`,remove:`Quitar`,removeTitle:`¿Quitar {name}?`,cancel:`Cancelar`,none:`No hay impresoras guardadas`,name:`Nombre`,namePlaceholder:`Impresora`,address:`Dirección de la impresora`,addressPlaceholder:wm,add:`Añadir impresora`,edit:`Editar`,save:`Guardar`,nameEmpty:`Escribe un nombre.`,addressEmpty:`Escribe la dirección de la impresora.`,nameTaken:`Otra impresora ya tiene este nombre.`,addressTaken:`Otra impresora ya tiene esta dirección.`},files:{newFolder:`Nueva carpeta`,rename:`Cambiar nombre`,refresh:`Actualizar`,name:`Nombre`,move:`Mover`,listView:`Lista`,gridView:`Cuadrícula`,removeFolderText:`También se elimina todo lo que contiene. No se puede deshacer.`,removeFolderTitle:e=>`¿Eliminar ${e}?`,folderError:{empty:`Escribe un nombre.`,invalid:`Un nombre no puede contener / ni ser . o ..`,spaces:`Un nombre no puede empezar ni terminar con un espacio.`,long:`Un nombre tiene como máximo 255 caracteres.`,taken:`Esta carpeta ya tiene un elemento con ese nombre.`}},dashboard:{toolbar:`Diseño del panel`,layout:`Diseño`,edit:`Editar diseño`,save:`Guardar diseño`,cancel:`Cancelar`,add:`Añadir widget`,addTitle:`Widgets`,added:`En el panel`,close:`Cerrar`,newLayout:`Nuevo diseño`,rename:`Cambiar nombre del diseño`,remove:`Eliminar diseño`,reset:`Restablecer el predeterminado`,create:`Crear`,apply:`Cambiar nombre`,keep:`Conservarlo`,removeAsk:e=>`¿Eliminar el diseño «${e}»? No se puede deshacer.`,nameEmpty:`Escribe un nombre.`,nameTaken:`Ya hay otro diseño con este nombre.`,settings:e=>`Ajustes de ${e}`,removeWidget:e=>`Quitar ${e}`,widget:e=>`${e}: arrastra para mover; las flechas mueven, Mayús y flechas cambian el tamaño, Supr lo quita`,place:(e,t,n,r,i)=>`${e}: columna ${t}, fila ${n}, ${r} por ${i}`,removed:e=>`${e} quitado`,hint:`Arrastra un widget para moverlo y sus bordes o esquinas para cambiar su tamaño. Teclado: las flechas mueven, Mayús y flechas cambian el tamaño, Supr lo quita.`,narrow:`Amplía la ventana para editar el diseño.`,empty:`Este diseño no tiene widgets. Edita el diseño para añadir alguno.`,maximize:`Maximizar`,restore:`Restaurar`,layoutMenu:`Acciones del diseño`}},de:{common:{details:`Details`,close:`Schließen`,back:`Zurück`,notifications:`Benachrichtigungen`,more:`Mehr`,less:`Weniger`,unknown:`Unbekannt`},printers:{printer:`Drucker`,inUse:`In Verwendung`,use:`Verwenden`,rename:`Umbenennen`,remove:`Entfernen`,removeTitle:`{name} entfernen?`,cancel:`Abbrechen`,none:`Keine gespeicherten Drucker`,name:`Name`,namePlaceholder:`Drucker`,address:`Druckeradresse`,addressPlaceholder:wm,add:`Drucker hinzufügen`,edit:`Bearbeiten`,save:`Speichern`,nameEmpty:`Gib einen Namen ein.`,addressEmpty:`Gib die Adresse des Druckers ein.`,nameTaken:`Ein anderer Drucker hat diesen Namen.`,addressTaken:`Ein anderer Drucker hat diese Adresse.`},files:{newFolder:`Neuer Ordner`,rename:`Umbenennen`,refresh:`Aktualisieren`,name:`Name`,move:`Verschieben`,listView:`Liste`,gridView:`Raster`,removeFolderText:`Alles darin wird ebenfalls gelöscht. Das kann nicht rückgängig gemacht werden.`,removeFolderTitle:e=>`${e} löschen?`,folderError:{empty:`Gib einen Namen ein.`,invalid:`Ein Name darf kein / enthalten und nicht . oder .. sein.`,spaces:`Ein Name darf nicht mit einem Leerzeichen beginnen oder enden.`,long:`Ein Name hat höchstens 255 Zeichen.`,taken:`In diesem Ordner gibt es schon etwas mit diesem Namen.`}},dashboard:{toolbar:`Dashboard-Layout`,layout:`Layout`,edit:`Layout bearbeiten`,save:`Layout speichern`,cancel:`Abbrechen`,add:`Widget hinzufügen`,addTitle:`Widgets`,added:`Auf dem Dashboard`,close:`Schließen`,newLayout:`Neues Layout`,rename:`Layout umbenennen`,remove:`Layout löschen`,reset:`Auf Standard zurücksetzen`,create:`Erstellen`,apply:`Umbenennen`,keep:`Behalten`,removeAsk:e=>`Layout „${e}“ löschen? Das kann nicht rückgängig gemacht werden.`,nameEmpty:`Gib einen Namen ein.`,nameTaken:`Ein anderes Layout hat diesen Namen.`,settings:e=>`Einstellungen: ${e}`,removeWidget:e=>`${e} entfernen`,widget:e=>`${e}: ziehen zum Verschieben, Pfeiltasten verschieben, Umschalt und Pfeiltasten ändern die Größe, Entf entfernt`,place:(e,t,n,r,i)=>`${e}: Spalte ${t}, Zeile ${n}, ${r} × ${i}`,removed:e=>`${e} entfernt`,hint:`Ziehe ein Widget, um es zu verschieben, und seine Kanten oder Ecken, um die Größe zu ändern. Tastatur: Pfeiltasten verschieben, Umschalt und Pfeiltasten ändern die Größe, Entf entfernt.`,narrow:`Vergrößere das Fenster, um das Layout zu bearbeiten.`,empty:`Keine Widgets in diesem Layout. Bearbeite das Layout, um welche hinzuzufügen.`,maximize:`Maximieren`,restore:`Wiederherstellen`,layoutMenu:`Layout-Aktionen`}},\"zh-CN\":{common:{details:`详情`,close:`关闭`,back:`返回`,notifications:`通知`,more:`展开`,less:`收起`,unknown:`未知`},printers:{printer:`打印机`,inUse:`使用中`,use:`使用`,rename:`重命名`,remove:`移除`,removeTitle:`移除 {name}？`,cancel:`取消`,none:`没有已保存的打印机`,name:`名称`,namePlaceholder:`打印机`,address:`打印机地址`,addressPlaceholder:wm,add:`添加打印机`,edit:`编辑`,save:`保存`,nameEmpty:`请输入名称。`,addressEmpty:`请输入打印机地址。`,nameTaken:`已有打印机使用此名称。`,addressTaken:`已有打印机使用此地址。`},files:{newFolder:`新建文件夹`,rename:`重命名`,refresh:`刷新`,name:`名称`,move:`移动`,listView:`列表`,gridView:`网格`,removeFolderText:`其中的所有内容也会被删除。此操作无法撤销。`,removeFolderTitle:e=>`删除 ${e}？`,folderError:{empty:`请输入名称。`,invalid:`名称不能包含 /，也不能是 . 或 ..`,spaces:`名称不能以空格开头或结尾。`,long:`名称最多 255 个字符。`,taken:`此文件夹中已有同名项目。`}},dashboard:{toolbar:`仪表板布局`,layout:`布局`,edit:`编辑布局`,save:`保存布局`,cancel:`取消`,add:`添加小组件`,addTitle:`小组件`,added:`已在仪表板上`,close:`关闭`,newLayout:`新建布局`,rename:`重命名布局`,remove:`删除布局`,reset:`恢复默认`,create:`创建`,apply:`重命名`,keep:`保留`,removeAsk:e=>`删除布局“${e}”？此操作无法撤销。`,nameEmpty:`请输入名称。`,nameTaken:`已有其他布局使用此名称。`,settings:e=>`${e} 设置`,removeWidget:e=>`移除 ${e}`,widget:e=>`${e}：拖动以移动，方向键移动，Shift 加方向键调整大小，Delete 移除`,place:(e,t,n,r,i)=>`${e}：第 ${t} 列，第 ${n} 行，${r} × ${i}`,removed:e=>`已移除 ${e}`,hint:`拖动小组件可移动它，拖动其边缘或角落可调整大小。键盘：方向键移动，Shift 加方向键调整大小，Delete 移除。`,narrow:`请加宽窗口以编辑布局。`,empty:`此布局中没有小组件。编辑布局以添加。`,maximize:`最大化`,restore:`还原`,layoutMenu:`布局操作`}},pl:{common:{details:`Szczegóły`,close:`Zamknij`,back:`Wstecz`,notifications:`Powiadomienia`,more:`Więcej`,less:`Mniej`,unknown:`Nieznane`},printers:{printer:`Drukarka`,inUse:`W użyciu`,use:`Użyj`,rename:`Zmień nazwę`,remove:`Usuń`,removeTitle:`Usunąć {name}?`,cancel:`Anuluj`,none:`Brak zapisanych drukarek`,name:`Nazwa`,namePlaceholder:`Drukarka`,address:`Adres drukarki`,addressPlaceholder:wm,add:`Dodaj drukarkę`,edit:`Edytuj`,save:`Zapisz`,nameEmpty:`Wpisz nazwę.`,addressEmpty:`Wpisz adres drukarki.`,nameTaken:`Inna drukarka ma już tę nazwę.`,addressTaken:`Inna drukarka ma już ten adres.`},files:{newFolder:`Nowy folder`,rename:`Zmień nazwę`,refresh:`Odśwież`,name:`Nazwa`,move:`Przenieś`,listView:`Lista`,gridView:`Siatka`,removeFolderText:`Cała zawartość też zostanie usunięta. Tego nie można cofnąć.`,removeFolderTitle:e=>`Usunąć ${e}?`,folderError:{empty:`Wpisz nazwę.`,invalid:`Nazwa nie może zawierać / ani być . lub ..`,spaces:`Nazwa nie może zaczynać się ani kończyć spacją.`,long:`Nazwa może mieć najwyżej 255 znaków.`,taken:`W tym folderze jest już element o tej nazwie.`}},dashboard:{toolbar:`Układ pulpitu`,layout:`Układ`,edit:`Edytuj układ`,save:`Zapisz układ`,cancel:`Anuluj`,add:`Dodaj widżet`,addTitle:`Widżety`,added:`Na pulpicie`,close:`Zamknij`,newLayout:`Nowy układ`,rename:`Zmień nazwę układu`,remove:`Usuń układ`,reset:`Przywróć domyślny`,create:`Utwórz`,apply:`Zmień nazwę`,keep:`Zachowaj`,removeAsk:e=>`Usunąć układ „${e}”? Tego nie można cofnąć.`,nameEmpty:`Wpisz nazwę.`,nameTaken:`Inny układ ma już tę nazwę.`,settings:e=>`Ustawienia: ${e}`,removeWidget:e=>`Usuń: ${e}`,widget:e=>`${e}: przeciągnij, aby przenieść; strzałki przenoszą, Shift i strzałki zmieniają rozmiar, Delete usuwa`,place:(e,t,n,r,i)=>`${e}: kolumna ${t}, wiersz ${n}, ${r} na ${i}`,removed:e=>`Usunięto: ${e}`,hint:`Przeciągnij widżet, aby go przenieść, a jego krawędzie lub narożniki, aby zmienić rozmiar. Klawiatura: strzałki przenoszą, Shift i strzałki zmieniają rozmiar, Delete usuwa.`,narrow:`Poszerz okno, aby edytować układ.`,empty:`Ten układ nie ma widżetów. Edytuj układ, aby je dodać.`,maximize:`Maksymalizuj`,restore:`Przywróć`,layoutMenu:`Działania układu`}},cs:{common:{details:`Podrobnosti`,close:`Zavřít`,back:`Zpět`,notifications:`Oznámení`,more:`Více`,less:`Méně`,unknown:`Neznámé`},printers:{printer:`Tiskárna`,inUse:`Používá se`,use:`Použít`,rename:`Přejmenovat`,remove:`Odebrat`,removeTitle:`Odebrat {name}?`,cancel:`Zrušit`,none:`Žádné uložené tiskárny`,name:`Název`,namePlaceholder:`Tiskárna`,address:`Adresa tiskárny`,addressPlaceholder:wm,add:`Přidat tiskárnu`,edit:`Upravit`,save:`Uložit`,nameEmpty:`Zadejte název.`,addressEmpty:`Zadejte adresu tiskárny.`,nameTaken:`Jiná tiskárna už má tento název.`,addressTaken:`Jiná tiskárna už má tuto adresu.`},files:{newFolder:`Nová složka`,rename:`Přejmenovat`,refresh:`Obnovit`,name:`Název`,move:`Přesunout`,listView:`Seznam`,gridView:`Mřížka`,removeFolderText:`Smaže se i vše, co obsahuje. Tuto akci nelze vrátit.`,removeFolderTitle:e=>`Smazat ${e}?`,folderError:{empty:`Zadejte název.`,invalid:`Název nesmí obsahovat / ani být . nebo ..`,spaces:`Název nesmí začínat ani končit mezerou.`,long:`Název může mít nejvýše 255 znaků.`,taken:`V této složce už je položka s tímto názvem.`}},dashboard:{toolbar:`Rozvržení nástěnky`,layout:`Rozvržení`,edit:`Upravit rozvržení`,save:`Uložit rozvržení`,cancel:`Zrušit`,add:`Přidat widget`,addTitle:`Widgety`,added:`Na nástěnce`,close:`Zavřít`,newLayout:`Nové rozvržení`,rename:`Přejmenovat rozvržení`,remove:`Smazat rozvržení`,reset:`Obnovit výchozí`,create:`Vytvořit`,apply:`Přejmenovat`,keep:`Ponechat`,removeAsk:e=>`Smazat rozvržení „${e}“? Tuto akci nelze vrátit.`,nameEmpty:`Zadejte název.`,nameTaken:`Jiné rozvržení už má tento název.`,settings:e=>`Nastavení: ${e}`,removeWidget:e=>`Odebrat: ${e}`,widget:e=>`${e}: přetažením přesunete, šipky přesouvají, Shift a šipky mění velikost, Delete odebere`,place:(e,t,n,r,i)=>`${e}: sloupec ${t}, řádek ${n}, ${r} × ${i}`,removed:e=>`Odebráno: ${e}`,hint:`Přetažením widget přesunete, tažením jeho okrajů nebo rohů změníte velikost. Klávesnice: šipky přesouvají, Shift a šipky mění velikost, Delete odebere.`,narrow:`Pro úpravu rozvržení okno rozšiřte.`,empty:`Toto rozvržení nemá žádné widgety. Upravte rozvržení a nějaké přidejte.`,maximize:`Maximalizovat`,restore:`Obnovit`,layoutMenu:`Akce rozvržení`}},ru:{common:{details:`Подробности`,close:`Закрыть`,back:`Назад`,notifications:`Уведомления`,more:`Ещё`,less:`Скрыть`,unknown:`Неизвестно`},printers:{printer:`Принтер`,inUse:`Используется`,use:`Использовать`,rename:`Переименовать`,remove:`Удалить`,removeTitle:`Удалить {name}?`,cancel:`Отмена`,none:`Нет сохранённых принтеров`,name:`Название`,namePlaceholder:`Принтер`,address:`Адрес принтера`,addressPlaceholder:wm,add:`Добавить принтер`,edit:`Изменить`,save:`Сохранить`,nameEmpty:`Введите название.`,addressEmpty:`Введите адрес принтера.`,nameTaken:`У другого принтера уже есть такое название.`,addressTaken:`У другого принтера уже есть такой адрес.`},files:{newFolder:`Новая папка`,rename:`Переименовать`,refresh:`Обновить`,name:`Имя`,move:`Переместить`,listView:`Список`,gridView:`Сетка`,removeFolderText:`Всё её содержимое тоже будет удалено. Это действие нельзя отменить.`,removeFolderTitle:e=>`Удалить ${e}?`,folderError:{empty:`Введите имя.`,invalid:`Имя не может содержать «/» и не может быть «.» или «..»`,spaces:`Имя не может начинаться или заканчиваться пробелом.`,long:`Имя может содержать не более 255 символов.`,taken:`В этой папке уже есть элемент с таким именем.`}},dashboard:{toolbar:`Макет панели`,layout:`Макет`,edit:`Изменить макет`,save:`Сохранить макет`,cancel:`Отмена`,add:`Добавить виджет`,addTitle:`Виджеты`,added:`На панели`,close:`Закрыть`,newLayout:`Новый макет`,rename:`Переименовать макет`,remove:`Удалить макет`,reset:`Сбросить по умолчанию`,create:`Создать`,apply:`Переименовать`,keep:`Оставить`,removeAsk:e=>`Удалить макет «${e}»? Это действие нельзя отменить.`,nameEmpty:`Введите название.`,nameTaken:`Макет с таким названием уже есть.`,settings:e=>`Настройки: ${e}`,removeWidget:e=>`Удалить: ${e}`,widget:e=>`${e}: перетащите, чтобы переместить; стрелки перемещают, Shift и стрелки меняют размер, Delete удаляет`,place:(e,t,n,r,i)=>`${e}: столбец ${t}, строка ${n}, ${r} × ${i}`,removed:e=>`Удалено: ${e}`,hint:`Перетащите виджет, чтобы переместить его, а его края или углы — чтобы изменить размер. Клавиатура: стрелки перемещают, Shift и стрелки меняют размер, Delete удаляет.`,narrow:`Расширьте окно, чтобы изменить макет.`,empty:`В этом макете нет виджетов. Измените макет, чтобы добавить их.`,maximize:`Развернуть`,restore:`Восстановить`,layoutMenu:`Действия с макетом`}},it:{common:{details:`Dettagli`,close:`Chiudi`,back:`Indietro`,notifications:`Notifiche`,more:`Altro`,less:`Meno`,unknown:`Sconosciuto`},printers:{printer:`Stampante`,inUse:`In uso`,use:`Usa`,rename:`Rinomina`,remove:`Rimuovi`,removeTitle:`Rimuovere {name}?`,cancel:`Annulla`,none:`Nessuna stampante salvata`,name:`Nome`,namePlaceholder:`Stampante`,address:`Indirizzo della stampante`,addressPlaceholder:wm,add:`Aggiungi stampante`,edit:`Modifica`,save:`Salva`,nameEmpty:`Inserisci un nome.`,addressEmpty:`Inserisci l’indirizzo della stampante.`,nameTaken:`Un’altra stampante ha già questo nome.`,addressTaken:`Un’altra stampante ha già questo indirizzo.`},files:{newFolder:`Nuova cartella`,rename:`Rinomina`,refresh:`Aggiorna`,name:`Nome`,move:`Sposta`,listView:`Elenco`,gridView:`Griglia`,removeFolderText:`Verrà eliminato anche tutto il suo contenuto. L’operazione non può essere annullata.`,removeFolderTitle:e=>`Eliminare ${e}?`,folderError:{empty:`Inserisci un nome.`,invalid:`Un nome non può contenere / né essere . o ..`,spaces:`Un nome non può iniziare o finire con uno spazio.`,long:`Un nome può avere al massimo 255 caratteri.`,taken:`In questa cartella c’è già un elemento con questo nome.`}},dashboard:{toolbar:`Layout della dashboard`,layout:`Layout`,edit:`Modifica layout`,save:`Salva layout`,cancel:`Annulla`,add:`Aggiungi widget`,addTitle:`Widget`,added:`Nella dashboard`,close:`Chiudi`,newLayout:`Nuovo layout`,rename:`Rinomina layout`,remove:`Elimina layout`,reset:`Ripristina predefinito`,create:`Crea`,apply:`Rinomina`,keep:`Mantieni`,removeAsk:e=>`Eliminare il layout «${e}»? L’operazione non può essere annullata.`,nameEmpty:`Inserisci un nome.`,nameTaken:`Esiste già un layout con questo nome.`,settings:e=>`Impostazioni di ${e}`,removeWidget:e=>`Rimuovi ${e}`,widget:e=>`${e}: trascina per spostare; le frecce spostano, Maiusc e frecce ridimensionano, Canc rimuove`,place:(e,t,n,r,i)=>`${e}: colonna ${t}, riga ${n}, ${r} per ${i}`,removed:e=>`${e} rimosso`,hint:`Trascina un widget per spostarlo e trascinane i bordi o gli angoli per ridimensionarlo. Tastiera: le frecce spostano, Maiusc e frecce ridimensionano, Canc rimuove.`,narrow:`Allarga la finestra per modificare il layout.`,empty:`Nessun widget in questo layout. Modifica il layout per aggiungerne.`,maximize:`Ingrandisci`,restore:`Ripristina`,layoutMenu:`Azioni del layout`}}},Em=()=>Tm[xm.value],eh={en:{accept:`Yes`,reject:`No`,choose:`Choose`,upload:`Upload`,cancel:`Cancel`,emptyMessage:`No available options`,emptyFilterMessage:`No results found`,emptySearchMessage:`No results found`,searchMessage:`{0} results are available`,selectionMessage:`{0} items selected`,emptySelectionMessage:`No selected item`,aria:{close:`Close`,previous:`Previous`,next:`Next`,firstPageLabel:`First Page`,lastPageLabel:`Last Page`,nextPageLabel:`Next Page`,prevPageLabel:`Previous Page`,selectRow:`Row Selected`,unselectRow:`Row Unselected`}},\"pt-BR\":{accept:`Confirmar`,reject:`Voltar`,choose:`Selecionar`,upload:`Enviar`,cancel:`Cancelar`,emptyMessage:`Nenhum item encontrado`,emptyFilterMessage:`Nenhum resultado para estes filtros`,emptySearchMessage:`Nenhum resultado encontrado`,searchMessage:`{0} resultados encontrados`,selectionMessage:`{0} itens selecionados`,emptySelectionMessage:`Nenhum item selecionado`,aria:{close:`Fechar`,previous:`Anterior`,next:`Próximo`,firstPageLabel:`Primeira página`,lastPageLabel:`Última página`,nextPageLabel:`Próxima página`,prevPageLabel:`Página anterior`,selectRow:`Selecionar linha`,unselectRow:`Desmarcar linha`}},es:{accept:`Confirmar`,reject:`Volver`,choose:`Seleccionar`,upload:`Subir`,cancel:`Cancelar`,emptyMessage:`No hay elementos`,emptyFilterMessage:`Ningún resultado con estos filtros`,emptySearchMessage:`No se encontraron resultados`,searchMessage:`{0} resultados encontrados`,selectionMessage:`{0} elementos seleccionados`,emptySelectionMessage:`Ningún elemento seleccionado`,aria:{close:`Cerrar`,previous:`Anterior`,next:`Siguiente`,firstPageLabel:`Primera página`,lastPageLabel:`Última página`,nextPageLabel:`Página siguiente`,prevPageLabel:`Página anterior`,selectRow:`Seleccionar fila`,unselectRow:`Deseleccionar fila`}},de:{accept:`Bestätigen`,reject:`Zurück`,choose:`Auswählen`,upload:`Hochladen`,cancel:`Abbrechen`,emptyMessage:`Keine Einträge`,emptyFilterMessage:`Keine Ergebnisse für diese Filter`,emptySearchMessage:`Keine Ergebnisse gefunden`,searchMessage:`{0} Ergebnisse gefunden`,selectionMessage:`{0} Einträge ausgewählt`,emptySelectionMessage:`Kein Eintrag ausgewählt`,aria:{close:`Schließen`,previous:`Zurück`,next:`Weiter`,firstPageLabel:`Erste Seite`,lastPageLabel:`Letzte Seite`,nextPageLabel:`Nächste Seite`,prevPageLabel:`Vorherige Seite`,selectRow:`Zeile auswählen`,unselectRow:`Zeilenauswahl aufheben`}},\"zh-CN\":{accept:`确定`,reject:`返回`,choose:`选择`,upload:`上传`,cancel:`取消`,emptyMessage:`没有项目`,emptyFilterMessage:`没有符合这些筛选条件的结果`,emptySearchMessage:`未找到结果`,searchMessage:`找到 {0} 个结果`,selectionMessage:`已选择 {0} 项`,emptySelectionMessage:`未选择任何项目`,aria:{close:`关闭`,previous:`上一个`,next:`下一个`,firstPageLabel:`第一页`,lastPageLabel:`最后一页`,nextPageLabel:`下一页`,prevPageLabel:`上一页`,selectRow:`选择行`,unselectRow:`取消选择行`}},pl:{accept:`Potwierdź`,reject:`Wróć`,choose:`Wybierz`,upload:`Wyślij`,cancel:`Anuluj`,emptyMessage:`Brak elementów`,emptyFilterMessage:`Brak wyników dla tych filtrów`,emptySearchMessage:`Nie znaleziono wyników`,searchMessage:`Znalezione wyniki: {0}`,selectionMessage:`Zaznaczone elementy: {0}`,emptySelectionMessage:`Nie zaznaczono żadnego elementu`,aria:{close:`Zamknij`,previous:`Poprzedni`,next:`Następny`,firstPageLabel:`Pierwsza strona`,lastPageLabel:`Ostatnia strona`,nextPageLabel:`Następna strona`,prevPageLabel:`Poprzednia strona`,selectRow:`Zaznacz wiersz`,unselectRow:`Odznacz wiersz`}},cs:{accept:`Potvrdit`,reject:`Zpět`,choose:`Vybrat`,upload:`Nahrát`,cancel:`Zrušit`,emptyMessage:`Žádné položky`,emptyFilterMessage:`Těmto filtrům nic neodpovídá`,emptySearchMessage:`Nic nenalezeno`,searchMessage:`Nalezené výsledky: {0}`,selectionMessage:`Vybrané položky: {0}`,emptySelectionMessage:`Není vybrána žádná položka`,aria:{close:`Zavřít`,previous:`Předchozí`,next:`Další`,firstPageLabel:`První stránka`,lastPageLabel:`Poslední stránka`,nextPageLabel:`Další stránka`,prevPageLabel:`Předchozí stránka`,selectRow:`Vybrat řádek`,unselectRow:`Zrušit výběr řádku`}},ru:{accept:`Подтвердить`,reject:`Назад`,choose:`Выбрать`,upload:`Загрузить`,cancel:`Отмена`,emptyMessage:`Нет элементов`,emptyFilterMessage:`Ничего не найдено по этим фильтрам`,emptySearchMessage:`Ничего не найдено`,searchMessage:`Найдено результатов: {0}`,selectionMessage:`Выбрано элементов: {0}`,emptySelectionMessage:`Ничего не выбрано`,aria:{close:`Закрыть`,previous:`Предыдущий`,next:`Следующий`,firstPageLabel:`Первая страница`,lastPageLabel:`Последняя страница`,nextPageLabel:`Следующая страница`,prevPageLabel:`Предыдущая страница`,selectRow:`Выбрать строку`,unselectRow:`Снять выбор строки`}},it:{accept:`Conferma`,reject:`Indietro`,choose:`Seleziona`,upload:`Carica`,cancel:`Annulla`,emptyMessage:`Nessun elemento`,emptyFilterMessage:`Nessun risultato con questi filtri`,emptySearchMessage:`Nessun risultato trovato`,searchMessage:`{0} risultati trovati`,selectionMessage:`{0} elementi selezionati`,emptySelectionMessage:`Nessun elemento selezionato`,aria:{close:`Chiudi`,previous:`Precedente`,next:`Successivo`,firstPageLabel:`Prima pagina`,lastPageLabel:`Ultima pagina`,nextPageLabel:`Pagina successiva`,prevPageLabel:`Pagina precedente`,selectRow:`Seleziona riga`,unselectRow:`Deseleziona riga`}}};function th(e){return eh[e===void 0?xm.value:bm(e)??`en`]}var nh=/^\\s*@layer\\s+orca-host\\b/,rh=new WeakSet;function ih(e){let t=e.getElementById(`orca-plugin-defaults`),n=t?.textContent;if(t&&n?.trim()&&!nh.test(n)){if(!e.getElementById(`oui-host-layer-order`)){let t=e.createElement(`style`);t.id=`oui-host-layer-order`,t.textContent=`@layer orca-host;`,(e.head??e.documentElement).prepend(t)}t.textContent=`@layer orca-host { ${n} }`}}var ah=`teal`;function oh(e,t=document.documentElement){t.classList.toggle(`orca-dark`,e===`dark`),t.dataset.orcaUiTheme=e,t.dataset.orcaUiAccent=ah,t.style.colorScheme=e;let n=vm[e],r={...n,accent:n[ah],accentSoft:n[ah+`Soft`],accentSolid:n[ah+`Solid`],onAccent:n[`on`+ah[0].toUpperCase()+ah.slice(1)]};for(let[e,n]of Object.entries(r))t.style.setProperty(`--oui-${e.replace(/[A-Z]/g,e=>`-`+e.toLowerCase())}`,n)}X();var sh=[`data-tone`],ch=[`width`,`height`],lh=[`data-tone`,`width`,`height`],uh=z({__name:`OuiIcon`,props:{icon:{},size:{},tone:{},tile:{type:Boolean},soft:{type:Boolean}},setup(e){return(t,r)=>e.tile?(V(),H(`span`,{key:0,class:`oui-tile`,\"data-tone\":e.tone??`neutral`,style:n({width:(e.size??16)+12+`px`,height:(e.size??16)+12+`px`}),\"aria-hidden\":`true`},[(V(),H(`svg`,{class:`oui-icon`,width:e.size??16,height:e.size??16,viewBox:`0 0 24 24`,fill:`none`,stroke:`currentColor`,\"stroke-width\":`2`,\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,focusable:`false`},[(V(!0),H(q,null,lo(e.icon,([e,t],n)=>(V(),U(oo(e),tc({key:n},{ref_for:!0},t),null,16))),128))],8,ch))],12,sh)):(V(),H(`svg`,{key:1,class:`oui-icon`,\"data-tone\":e.tone,width:e.size??16,height:e.size??16,viewBox:`0 0 24 24`,fill:`none`,stroke:`currentColor`,\"stroke-width\":`2`,\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,\"aria-hidden\":`true`,focusable:`false`},[(V(!0),H(q,null,lo(e.icon,([e,t],n)=>(V(),U(oo(e),tc({key:n},{ref_for:!0},t),null,16))),128))],8,lh))}});X();var dh={class:`oui-appbar`},fh=[`data-stacked`,`data-crowded`],ph={class:`oui-appbar-id`},mh={key:0,class:`oui-appbar-mark`,\"aria-hidden\":`true`},hh={class:`oui-appbar-name`},gh=[`aria-label`],_h=[`data-tab`,`id`,`aria-selected`,`tabindex`,`onClick`],vh={key:1,class:`oui-appbar-count oui-num`},yh=[`title`],bh={class:`oui-sr`},xh={key:1,class:`oui-appbar-status`},Sh={key:2,class:`oui-appbar-actions`},Ch=z({__name:`OuiAppBar`,props:{name:{},tabs:{},modelValue:{},tabsLabel:{}},emits:[`update:modelValue`],setup(e,{emit:t}){let n=e,r=t,i=F(),a=F(!1),o=F(!1),s;function c(e){let t=e.querySelector(`.oui-appbar-actions`);if(!t||!t.children.length)return 0;let n=parseFloat(getComputedStyle(t).columnGap)||0;return[...t.children].reduce((e,t)=>e+t.getBoundingClientRect().width,0)+n*(t.children.length-1)}function l(){let e=i.value;if(!e)return;let t=e=>e?.getBoundingClientRect().width??0,n=e=>[...e].reduce((e,n)=>e+t(n),0),r=getComputedStyle(e),s=parseFloat(r.columnGap)||0,l=e.querySelector(`.oui-appbar-status`),u=l?[...l.querySelectorAll(`:scope > .oui-status`)]:[],d=l?Math.min(160,n(u))+(l.childElementCount>u.length||!u.length?48:0):0,f=[t(e.querySelector(`.oui-appbar-id`)),n(e.querySelectorAll(`.oui-appbar-tab`)),d,c(e)].filter(Boolean),p=f.reduce((e,t)=>e+t,0)+s*Math.max(0,f.length-1)+(parseFloat(r.paddingLeft)||0)+(parseFloat(r.paddingRight)||0);a.value=p>e.clientWidth+.5;let m=u.reduce((e,n)=>{let r=n.querySelector(`.oui-status-label`);return e+t(n)+(r?Math.max(0,r.scrollWidth-r.clientWidth):0)},0),h=[t(e.querySelector(`.oui-appbar-id`)),m,c(e)].filter(Boolean);o.value=a.value&&h.reduce((e,t)=>e+t,0)+s*(Math.max(0,h.length-1)+ +!!e.querySelector(`:scope > .oui-spacer`))+(parseFloat(r.paddingLeft)||0)+(parseFloat(r.paddingRight)||0)>e.clientWidth+.5}function u(){if(l(),s&&i.value){s.disconnect(),s.observe(i.value);for(let e of i.value.querySelectorAll(`.oui-appbar-id, .oui-appbar-tab, .oui-appbar-status > *, .oui-appbar-actions`))s.observe(e)}}let d=0;function f(){d||=requestAnimationFrame(()=>{d=0,l()})}_l(()=>{typeof ResizeObserver<`u`&&(s=new ResizeObserver(f)),u()}),yl(u),bl(()=>{s?.disconnect(),cancelAnimationFrame(d)});function p(e){let t=n.tabs??[],i=t.findIndex(e=>e.value===n.modelValue),a={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:t.length-1}[e.key];if(a==null||!t.length)return;e.preventDefault();let o=t[(a+t.length)%t.length];r(`update:modelValue`,o.value);let s=e.currentTarget;requestAnimationFrame(()=>s.querySelector(`[data-tab=\"${CSS.escape(o.value)}\"]`)?.focus())}return(t,n)=>(V(),H(`header`,dh,[W(`div`,{ref_key:`row`,ref:i,class:`oui-appbar-row`,\"data-stacked\":a.value||void 0,\"data-crowded\":o.value||void 0},[W(`div`,ph,[t.$slots.mark?(V(),H(`span`,mh,[B(t.$slots,`mark`)])):K(``,!0),W(`h1`,hh,N(e.name),1)]),e.tabs?.length?(V(),H(`nav`,{key:0,class:`oui-appbar-tabs`,role:`tablist`,\"aria-label\":e.tabsLabel??e.name,onKeydown:p},[(V(!0),H(q,null,lo(e.tabs,t=>(V(),H(`button`,tc({key:t.value},{ref_for:!0},t.attrs,{type:`button`,role:`tab`,class:`oui-appbar-tab`,\"data-tab\":t.value,id:`oui-tab-`+t.value,\"aria-selected\":t.value===e.modelValue,tabindex:t.value===e.modelValue?0:-1,onClick:e=>r(`update:modelValue`,t.value)}),[t.icon?(V(),U(uh,{key:0,icon:t.icon,size:15},null,8,[`icon`])):K(``,!0),W(`span`,null,N(t.label),1),t.count==null?K(``,!0):(V(),H(`span`,vh,[n[0]||=W(`span`,{class:`oui-sr`},N(` `),-1),G(N(t.count),1)])),t.attention?(V(),H(`span`,{key:2,class:`oui-appbar-attention`,title:t.attention},[W(`span`,bh,`, `+N(t.attention),1)],8,yh)):K(``,!0)],16,_h))),128))],40,gh)):K(``,!0),n[1]||=W(`span`,{class:`oui-spacer`},null,-1),t.$slots.status?(V(),H(`div`,xh,[B(t.$slots,`status`)])):K(``,!0),t.$slots.actions?(V(),H(`div`,Sh,[B(t.$slots,`actions`)])):K(``,!0)],8,fh)]))}});async function wh(e,t){try{return await navigator.clipboard.writeText(e),!0}catch{}let n=document.activeElement instanceof HTMLElement?document.activeElement:null;try{let t=document.createElement(`textarea`);t.value=e,t.setAttribute(`readonly`,``),t.style.cssText=`position:fixed;top:0;left:0;opacity:0;pointer-events:none`,document.body.appendChild(t),t.select();let r=document.execCommand(`copy`);if(t.remove(),n?.focus({preventScroll:!0}),r)return!0}catch{n?.focus({preventScroll:!0})}let r=t&&getSelection();if(t&&r){let e=document.createRange();e.selectNodeContents(t),r.removeAllRanges(),r.addRange(e)}return!1}var Th=[[`rect`,{x:3,y:3,width:18,height:18,rx:2}],[`path`,{d:`M3 12h9v9M12 3v9h9`}]],Eh=[[`path`,{d:`M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z`}],[`path`,{d:`m3.3 7 8.7 5 8.7-5`}],[`path`,{d:`M12 22V12`}]],eg=[[`path`,{d:`M20 6 9 17l-5-5`}]],tg=[[`path`,{d:`m9 18 6-6-6-6`}]],ng=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`M12 6v6l4 2`}]],rg=[[`rect`,{width:`14`,height:`14`,x:`8`,y:`8`,rx:`2`,ry:`2`}],[`path`,{d:`M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2`}]],ig=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`m15 9-6 6`}],[`path`,{d:`m9 9 6 6`}]],ag=[[`path`,{d:`M15 3h6v6`}],[`path`,{d:`M10 14 21 3`}],[`path`,{d:`M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6`}]],og=[[`path`,{d:`M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z`}],[`path`,{d:`M14 2v5a1 1 0 0 0 1 1h5`}],[`path`,{d:`M10 9H8`}],[`path`,{d:`M16 13H8`}],[`path`,{d:`M16 17H8`}]],sg=[[`rect`,{width:`18`,height:`18`,x:`3`,y:`3`,rx:`2`}],[`path`,{d:`M3 9h18`}],[`path`,{d:`M3 15h18`}],[`path`,{d:`M9 3v18`}],[`path`,{d:`M15 3v18`}]],cg=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`M12 16v-4`}],[`path`,{d:`M12 8h.01`}]],lg=[[`path`,{d:`m11 6 1.5-1.5a5 5 0 0 1 8.415 3.51A5 5 0 0 1 19.5 11.5L18 13`}],[`path`,{d:`m13 18-1.5 1.5a5 5 0 0 1-8.415-3.51A5 5 0 0 1 4.5 12.5L6 11`}],[`path`,{d:`m9 15 6-6`}]],ug=[[`path`,{d:`M12 20h.01`}],[`path`,{d:`M8.5 16.429a5 5 0 0 1 7 0`}],[`path`,{d:`M5 12.859a10 10 0 0 1 5.17-2.69`}],[`path`,{d:`M19 12.859a10 10 0 0 0-2.007-1.523`}],[`path`,{d:`M2 8.82a15 15 0 0 1 4.177-2.643`}],[`path`,{d:`M22 8.82a15 15 0 0 0-11.288-3.764`}],[`path`,{d:`m2 2 20 20`}]],dg=[[`path`,{d:`M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8`}],[`path`,{d:`M21 3v5h-5`}],[`path`,{d:`M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16`}],[`path`,{d:`M8 16H3v5`}]],fg=[[`path`,{d:`m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3`}],[`path`,{d:`M12 9v4`}],[`path`,{d:`M12 17h.01`}]],pg=[[`path`,{d:`M18 6 6 18`}],[`path`,{d:`m6 6 12 12`}]];X();var mg=[`open`],hg={class:`oui-details-summary`},gg={class:`oui-details-body`},_g={\"aria-live\":`polite`},vg=z({__name:`OuiDetails`,props:{label:{},text:{},copyLabel:{},copiedLabel:{},open:{type:Boolean}},emits:[`copied`],setup(e,{emit:t}){let n=e,r=t,i=F(),a=F(!1),o;async function s(){let e=await wh(n.text??i.value?.textContent??``,i.value);a.value=e,clearTimeout(o),o=setTimeout(()=>{a.value=!1},2e3),r(`copied`,e)}return bl(()=>clearTimeout(o)),(t,n)=>(V(),H(`details`,{class:`oui-details`,open:e.open||void 0},[W(`summary`,hg,[J(uh,{icon:I(tg),size:13},null,8,[`icon`]),W(`span`,null,N(e.label),1)]),W(`div`,gg,[W(`div`,{ref_key:`body`,ref:i,class:`oui-error-detail oui-details-text`},[B(t.$slots,`default`,{},()=>[G(N(e.text),1)])],512),e.copyLabel?(V(),H(`button`,{key:0,type:`button`,class:`oui-details-copy`,onClick:s},[J(uh,{icon:a.value?I(eg):I(rg),size:13},null,8,[`icon`]),W(`span`,_g,N(a.value&&e.copiedLabel?e.copiedLabel:e.copyLabel),1)])):K(``,!0)])],8,mg))}});X();function yg(e,t){let n=F(!1),r;return R(e,e=>{clearTimeout(r);let i=t()??0;e&&i>0?r=setTimeout(()=>{n.value=!0},i):n.value=e},{immediate:!0}),bl(()=>clearTimeout(r)),n}X();var bg=[`id`,`data-compact`,`data-open`,`data-dismissible`,`data-tone`,`role`],xg={class:`oui-banner-text`},Sg=[`id`],Cg={key:0,class:`oui-banner-actions`},wg=[`aria-expanded`,`aria-controls`],Tg=[`aria-label`,`title`],Eg=z({__name:`OuiBanner`,props:{tone:{},title:{},icon:{},id:{},dismissible:{type:Boolean},dismissKey:{},closeLabel:{},show:{type:Boolean,default:!0},delay:{},details:{},detailsLabel:{},copyLabel:{},copiedLabel:{},compact:{type:Boolean},expanded:{type:Boolean},moreLabel:{},lessLabel:{}},emits:[`dismiss`],setup(e,{emit:t}){let n=e,r=t,i={info:`info`,warn:`warn`,error:`danger`,success:`success`,neutral:`neutral`},a={info:cg,warn:fg,error:ig,success:eg,neutral:cg},o=e=>`oui-banner:`+e;function s(e){if(!e)return!1;try{return sessionStorage.getItem(o(e))===`1`}catch{return!1}}function c(e){if(e)try{sessionStorage.removeItem(o(e))}catch{}}n.show||c(n.dismissKey);let l=F(n.show&&s(n.dismissKey)),u=yg(()=>n.show,()=>n.delay);R(()=>n.dismissKey,(e,t)=>{t&&t!==e&&c(t),l.value=s(e)}),R(()=>n.show,e=>{e||(c(n.dismissKey),l.value=!1)});let d=F(!!n.expanded);R(()=>n.expanded,e=>{d.value=!!e});let f=F(!1),p=Ea(),m=F(),h,g;function _(){let e=m.value?.querySelector(`.oui-banner-text`);f.value=!!e&&[e,...e.children].some(e=>e.scrollWidth>e.clientWidth+1)}let v=0,y=()=>{cancelAnimationFrame(v),v=requestAnimationFrame(_)};function b(){h?.disconnect(),g?.disconnect(),h=g=void 0,cancelAnimationFrame(v)}R(()=>[n.compact,m.value],async([e,t])=>{b(),e&&t&&(await Ei(),m.value===t&&n.compact&&(b(),typeof ResizeObserver<`u`&&(h=new ResizeObserver(y),h.observe(t)),typeof MutationObserver<`u`&&(g=new MutationObserver(_),g.observe(t,{subtree:!0,characterData:!0,childList:!0})),_()))},{flush:`post`}),bl(b);function x(){if(l.value=!0,n.dismissKey)try{sessionStorage.setItem(o(n.dismissKey),`1`)}catch{}r(`dismiss`)}return(t,r)=>e.show&&I(u)&&!l.value?(V(),H(`div`,{key:0,ref_key:`root`,ref:m,id:e.id,class:`oui-banner`,\"data-compact\":e.compact||void 0,\"data-open\":e.compact&&d.value||void 0,\"data-dismissible\":e.dismissible?t.$slots.actions||e.compact?`actions`:`text`:void 0,\"data-tone\":i[n.tone??`info`],role:n.tone===`error`?`alert`:`status`},[J(uh,{class:`oui-banner-icon`,icon:e.icon??a[n.tone??`info`],size:16,tone:i[n.tone??`info`]},null,8,[`icon`,`tone`]),W(`p`,xg,[W(`strong`,null,N(e.title),1),r[1]||=G(` `,-1),t.$slots.default?(V(),H(`span`,{key:0,id:I(p),class:`oui-banner-body`},[B(t.$slots,`default`)],8,Sg)):K(``,!0)]),t.$slots.actions||e.compact&&t.$slots.default&&(f.value||d.value)?(V(),H(`div`,Cg,[B(t.$slots,`actions`),e.compact&&t.$slots.default&&(f.value||d.value)?(V(),H(`button`,{key:0,type:`button`,class:`oui-banner-more`,\"aria-expanded\":d.value,\"aria-controls\":I(p),\"data-test\":`banner-more`,onClick:r[0]||=e=>d.value=!d.value},N(d.value?e.lessLabel??I(Em)().common.less:e.moreLabel??I(Em)().common.more),9,wg)):K(``,!0)])):K(``,!0),e.details||t.$slots.details?(V(),U(vg,{key:1,class:`oui-banner-details`,label:e.detailsLabel??I(Em)().common.details,text:e.details,\"copy-label\":e.copyLabel,\"copied-label\":e.copiedLabel},{default:L(()=>[t.$slots.details?B(t.$slots,`details`,{},void 0,void 0,0):K(``,!0)]),_:3},8,[`label`,`text`,`copy-label`,`copied-label`])):K(``,!0),e.dismissible?(V(),H(`button`,{key:2,type:`button`,class:`oui-banner-close`,\"aria-label\":e.closeLabel??I(Em)().common.close,title:e.closeLabel??I(Em)().common.close,onClick:x},[J(uh,{icon:I(pg),size:14},null,8,[`icon`])],8,Tg)):K(``,!0)],8,bg)):K(``,!0)}});X();var e_=[`data-boxed`,`open`],t_={class:`oui-disclosure-summary`},n_={class:`oui-disclosure-head`},r_={class:`oui-disclosure-title`},i_={key:1,class:`oui-disclosure-meta oui-meta`},a_={class:`oui-disclosure-body`},o_=z({__name:`OuiDisclosure`,props:function(e,t){return!e||!t?e||t:C(e)&&C(t)?e.concat(t):y({},go(e),go(t))}({title:{},meta:{},icon:{},boxed:{type:Boolean}},{open:{type:Boolean,default:!1},openModifiers:{}}),emits:[`update:open`],setup(e){let t=yo(e,`open`);return(n,r)=>(V(),H(`details`,{class:`oui-disclosure`,\"data-boxed\":e.boxed||void 0,open:t.value||void 0,onToggle:r[0]||=e=>t.value=e.target.open},[W(`summary`,t_,[W(`span`,n_,[J(uh,{class:`oui-disclosure-chevron`,icon:I(tg),size:14},null,8,[`icon`]),e.icon?(V(),U(uh,{key:0,icon:e.icon,size:15},null,8,[`icon`])):K(``,!0),W(`span`,r_,[B(n.$slots,`title`,{},()=>[G(N(e.title),1)])]),e.meta||n.$slots.meta?(V(),H(`span`,i_,[B(n.$slots,`meta`,{},()=>[G(N(e.meta),1)])])):K(``,!0)])]),W(`div`,a_,[B(n.$slots,`default`)])],40,e_))}});X();var s_=[`data-state`,`data-compact`,`role`,`aria-busy`],c_=[`src`],l_={key:1,class:`oui-empty-mark`},u_={class:`oui-empty-text`},d_={class:`oui-strong`},f_={key:0,class:`oui-meta`},p_={key:3,class:`oui-row`},m_=z({__name:`OuiEmpty`,props:{title:{},text:{},icon:{},tone:{},image:{},state:{},compact:{type:Boolean},delay:{},details:{},detailsLabel:{},copyLabel:{},copiedLabel:{}},setup(e){let t=e,n=yg(()=>!0,()=>t.delay),r={empty:Eh,error:ig,offline:ug};return(t,i)=>I(n)?(V(),H(`div`,{key:0,class:`oui-empty`,\"data-state\":e.state??`empty`,\"data-compact\":e.compact||void 0,role:e.state===`error`?`alert`:void 0,\"aria-busy\":e.state===`loading`||void 0},[e.image&&e.state!==`loading`?(V(),H(`img`,{key:0,class:`oui-empty-image`,src:e.image,alt:``,width:`144`,height:`144`,draggable:`false`},null,8,c_)):e.state===`loading`?(V(),H(`span`,l_,[...i[0]||=[W(`span`,{class:`oui-empty-spin`},null,-1)]])):(V(),U(uh,{key:2,tile:``,tone:e.state===`error`?`danger`:e.state===`offline`?`neutral`:e.tone??`neutral`,icon:e.icon??r[e.state??`empty`],size:e.compact?18:22},null,8,[`tone`,`icon`,`size`])),W(`div`,u_,[W(`p`,d_,N(e.title),1),e.text||t.$slots.default?(V(),H(`p`,f_,[B(t.$slots,`default`,{},()=>[G(N(e.text),1)])])):K(``,!0)]),t.$slots.actions?(V(),H(`div`,p_,[B(t.$slots,`actions`)])):K(``,!0),e.details||t.$slots.details?(V(),U(vg,{key:4,class:`oui-empty-details`,label:e.detailsLabel??I(Em)().common.details,text:e.details,\"copy-label\":e.copyLabel,\"copied-label\":e.copiedLabel},{default:L(()=>[t.$slots.details?B(t.$slots,`details`,{},void 0,void 0,0):K(``,!0)]),_:3},8,[`label`,`text`,`copy-label`,`copied-label`])):K(``,!0)],8,s_)):K(``,!0)}});X();var h_={chevronDown:`M3.5 5.25 7 8.75 10.5 5.25`,chevronUp:`M3.5 8.75 7 5.25 10.5 8.75`,angleDown:`M4.5 5.85 7 8.15 9.5 5.85`,angleUp:`M4.5 8.15 7 5.85 9.5 8.15`,check:`M1.45 7.2 5.2 10.9 12.55 3.1`,minus:`M2.1 7h9.8`,times:`M3.5 3.5l7 7M10.5 3.5l-7 7`,timesCircle:`M7 1.2a5.8 5.8 0 1 1 0 11.6A5.8 5.8 0 1 1 7 1.2M4.9 4.9l4.2 4.2M9.1 4.9 4.9 9.1`,spinner:`M7 1.2A5.8 5.8 0 1 1 1.2 7`,search:`M6.3 1.4a4.9 4.9 0 1 1 0 9.8 4.9 4.9 0 1 1 0-9.8M9.8 9.8l2.8 2.8`,eye:`M1.4 7s2-4.2 5.6-4.2 5.6 4.2 5.6 4.2-2 4.2-5.6 4.2S1.4 7 1.4 7M7 5a2 2 0 1 1 0 4 2 2 0 1 1 0-4`,eyeOff:`M1.4 7s2-4.2 5.6-4.2 5.6 4.2 5.6 4.2-2 4.2-5.6 4.2S1.4 7 1.4 7M7 5a2 2 0 1 1 0 4 2 2 0 1 1 0-4M2.4 11.6 11.6 2.4`,sort:`M2.4 4.8 4.6 2.6 6.8 4.8M4.6 2.6v8.8M7.2 9.2l2.2 2.2 2.2-2.2M9.4 11.4V2.6`,sortUp:`M2.4 4.8 4.6 2.6 6.8 4.8M4.6 2.6v8.8M8.2 6h1.6M8.2 8.7h2.6M8.2 11.4h3.7`,sortDown:`M2.4 9.2 4.6 11.4 6.8 9.2M4.6 11.4V2.6M8.2 2.6h3.7M8.2 5.3h2.6M8.2 8h1.6`},g_={chevronDown:1.2,chevronUp:1.2,angleDown:1.15,angleUp:1.15,check:1.2},__=(e,t)=>t<13&&g_[e]||1.05;X();var v_=[`data-glyph`,`width`,`height`,`stroke-width`],y_=[`d`],b_=z({__name:`Glyph`,props:{name:{},size:{default:14}},setup(e){return(t,n)=>(V(),H(`svg`,{class:`oui-glyph`,\"data-glyph\":e.name,width:e.size,height:e.size,viewBox:`0 0 14 14`,fill:`none`,stroke:`currentColor`,\"stroke-width\":I(__)(e.name,e.size),\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,\"aria-hidden\":`true`,focusable:`false`},[W(`path`,{d:I(h_)[e.name]},null,8,y_)],8,v_))}});function x_(e){var t,n,r=``;if(typeof e==`string`||typeof e==`number`)r+=e;else if(typeof e==`object`){if(Array.isArray(e)){var i=e.length;for(t=0;t<i;t++)e[t]&&(n=x_(e[t]))&&(r&&(r+=` `),r+=n)}else for(n in e)e[n]&&(r&&(r+=` `),r+=n)}return r}var S_=(e,t)=>{let n=Array(e.length+t.length);for(let t=0;t<e.length;t++)n[t]=e[t];for(let r=0;r<t.length;r++)n[e.length+r]=t[r];return n},C_=(e,t)=>({classGroupId:e,validator:t}),w_=(e=new Map,t=null,n)=>({nextPart:e,validators:t,classGroupId:n}),T_=`-`,E_=[],e1=`arbitrary..`,t1=e=>{let t=i1(e),{conflictingClassGroups:n,conflictingClassGroupModifiers:r}=e;return{getClassGroupId:e=>{if(e.startsWith(`[`)&&e.endsWith(`]`))return r1(e);let n=e.split(T_);return n1(n,+(n[0]===``&&n.length>1),t)},getConflictingClassGroupIds:(e,t)=>{if(t){let t=r[e],i=n[e];return t?i?S_(i,t):t:i||E_}return n[e]||E_}}},n1=(e,t,n)=>{if(e.length-t===0)return n.classGroupId;let r=e[t],i=n.nextPart.get(r);if(i){let n=n1(e,t+1,i);if(n)return n}let a=n.validators;if(a===null)return;let o=t===0?e.join(T_):e.slice(t).join(T_),s=a.length;for(let e=0;e<s;e++){let t=a[e];if(t.validator(o))return t.classGroupId}},r1=e=>e.slice(1,-1).indexOf(`:`)===-1?void 0:(()=>{let t=e.slice(1,-1),n=t.indexOf(`:`),r=t.slice(0,n);return r?e1+r:void 0})(),i1=e=>{let{theme:t,classGroups:n}=e;return a1(n,t)},a1=(e,t)=>{let n=w_();for(let r in e)o1(e[r],n,r,t);return n},o1=(e,t,n,r)=>{let i=e.length;for(let a=0;a<i;a++)s1(e[a],t,n,r)},s1=(e,t,n,r)=>{typeof e==`string`?c1(e,t,n):typeof e==`function`?l1(e,t,n,r):u1(e,t,n,r)},c1=(e,t,n)=>{let r=e===``?t:d1(t,e);r.classGroupId=n},l1=(e,t,n,r)=>{f1(e)?o1(e(r),t,n,r):(t.validators===null&&(t.validators=[]),t.validators.push(C_(n,e)))},u1=(e,t,n,r)=>{let i=Object.entries(e),a=i.length;for(let e=0;e<a;e++){let[a,o]=i[e];o1(o,d1(t,a),n,r)}},d1=(e,t)=>{let n=e,r=t.split(T_),i=r.length;for(let e=0;e<i;e++){let t=r[e],i=n.nextPart.get(t);i||(i=w_(),n.nextPart.set(t,i)),n=i}return n},f1=e=>`isThemeGetter`in e&&e.isThemeGetter===!0,p1=e=>{if(e<1)return{get:()=>void 0,set:()=>{}};let t=0,n=Object.create(null),r=Object.create(null),i=(i,a)=>{n[i]=a,++t>e&&(t=0,r=n,n=Object.create(null))};return{get(e){let t=n[e];if(t!==void 0)return t;if((t=r[e])!==void 0)return i(e,t),t},set(e,t){e in n?n[e]=t:i(e,t)}}},m1=`!`,h1=`:`,g1=[],_1=(e,t,n,r,i)=>({modifiers:e,hasImportantModifier:t,baseClassName:n,maybePostfixModifierPosition:r,isExternal:i}),v1=e=>{let{prefix:t,experimentalParseClassName:n}=e,r=e=>{let t=[],n=0,r=0,i=0,a,o=e.length;for(let s=0;s<o;s++){let c=e[s];if(n===0&&r===0){if(c===h1){t.push(e.slice(i,s)),i=s+1;continue}if(c===`/`){a=s;continue}}if(c===`[`)n++;else if(c===`]`)n--;else if(c===`(`)r++;else if(c===`)`)r--;else if(c===`\\\\`)s++;else if(c===`\"`||c===`'`)for(;++s<o;){let t=e[s];if(t===`\\\\`)s++;else if(t===c)break}}let s=t.length===0?e:e.slice(i),c=s,l=!1;s.endsWith(m1)?(c=s.slice(0,-1),l=!0):s.startsWith(m1)&&(c=s.slice(1),l=!0);let u=l&&s.startsWith(m1)?1:0,d=a&&a>i?a-i-u:void 0;return _1(t,l,c,d)};if(t){let e=t+h1,n=r;r=t=>t.startsWith(e)?n(t.slice(e.length)):_1(g1,!1,t,void 0,!0)}if(n){let e=r;r=t=>n({className:t,parseClassName:e})}return r},y1=e=>{let t=new Map;return e.orderSensitiveModifiers.forEach((e,n)=>{t.set(e,1e6+n)}),e=>{let n=[],r=[];for(let i=0;i<e.length;i++){let a=e[i],o=a[0]===`[`,s=t.has(a);o||s?(r.length>0&&(r.sort(),n.push(...r),r=[]),n.push(a)):r.push(a)}return r.length>0&&(r.sort(),n.push(...r)),n}},b1=e=>({cache:p1(e.cacheSize),parseClassName:v1(e),sortModifiers:y1(e),postfixLookupClassGroupIds:x1(e),...t1(e)}),x1=e=>{let t=Object.create(null),n=e.postfixLookupClassGroups;if(n)for(let e=0;e<n.length;e++)t[n[e]]=!0;return t},S1=/\\s+/,C1=(e,t)=>{let{parseClassName:n,getClassGroupId:r,getConflictingClassGroupIds:i,sortModifiers:a,postfixLookupClassGroupIds:o}=t,s=[],c=e.trim().split(S1),l=``;for(let e=c.length-1;e>=0;--e){let t=c[e],{isExternal:u,modifiers:d,hasImportantModifier:f,baseClassName:p,maybePostfixModifierPosition:m}=n(t);if(u){l=t+(l.length>0?` `+l:l);continue}let h=!!m,g;if(h){g=r(p.substring(0,m));let e=g&&o[g]?r(p):void 0;e&&e!==g&&(g=e,h=!1)}else g=r(p);if(!g){if(!h||!(g=r(p))){l=t+(l.length>0?` `+l:l);continue}h=!1}let _=d.length===0?``:d.length===1?d[0]:a(d).join(`:`),v=f?_+m1:_,y=v+g;if(s.indexOf(y)>-1)continue;s.push(y);let b=i(g,h);for(let e=0;e<b.length;++e){let t=b[e];s.push(v+t)}l=t+(l.length>0?` `+l:l)}return l},w1=(...e)=>{let t=0,n,r,i=``;for(;t<e.length;)(n=e[t++])&&(r=T1(n))&&(i&&(i+=` `),i+=r);return i},T1=e=>{if(typeof e==`string`)return e;let t,n=``;for(let r=0;r<e.length;r++)e[r]&&(t=T1(e[r]))&&(n&&(n+=` `),n+=t);return n},E1=(e,...t)=>{let n,r,i,a,o=o=>(n=b1(t.reduce((e,t)=>t(e),e())),r=n.cache.get,i=n.cache.set,a=s,s(o)),s=e=>{let t=r(e);if(t)return t;let a=C1(e,n);return i(e,a),a};return a=o,(...e)=>a(w1(...e))},e0=[],t0=e=>{let t=t=>t[e]||e0;return t.isThemeGetter=!0,t.themeKey=e,t},n0=/^\\[(?:(\\w[\\w-]*):)?(.+)\\]$/i,r0=/^\\((?:(\\w[\\w-]*):)?(.+)\\)$/i,i0=/^\\d+(?:\\.\\d+)?\\/\\d+(?:\\.\\d+)?$/,a0=/^(\\d+(\\.\\d+)?)?(xs|sm|md|lg|xl)$/,o0=/\\d+(%|px|r?em|[sdl]?v([hwib]|min|max)|pt|pc|in|cm|mm|Q|cap|ch|ex|r?lh|cq(w|h|i|b|min|max))|\\b(calc|min|max|clamp)\\(.+\\)|^--spacing\\(.+\\)|^0$/,s0=/^[+-]?(?:\\d*\\.)?\\d+(?:[eE][+-]?\\d+)?(?:r?ic|r(?:cap|ch|ex))$/,c0=/^(rgba?|hsla?|hwb|(ok)?(lab|lch)|color-mix|color|light-dark|contrast-color|device-cmyk|--alpha)\\(.+\\)$/i,l0=/^(?:_*[+-]?(?:\\d|\\.\\d)|[\\w-]+\\(|_*(?:inherit|initial|revert(?:-layer)?|unset)_*$)/i,u0=/^(inset_)?-?((\\d+)?\\.?(\\d+)[a-z]+|0)_-?((\\d+)?\\.?(\\d+)[a-z]+|0)/,d0=/^(url|image|image-set|cross-fade|element|(repeating-)?(linear|radial|conic)-gradient)\\(.+\\)$/,f0=e=>i0.test(e),Z=e=>!!e&&!Number.isNaN(Number(e)),p0=e=>!!e&&Number.isInteger(Number(e)),m0=e=>e.endsWith(`%`)&&Z(e.slice(0,-1)),h0=e=>a0.test(e),g0=()=>!0,_0=e=>(o0.test(e)||s0.test(e))&&!c0.test(e),v0=e=>l0.test(e)&&!c0.test(e),y0=()=>!1,b0=e=>u0.test(e),x0=e=>d0.test(e),S0=e=>!Q(e)&&!$(e),C0=e=>e.startsWith(`@container`)&&(e[10]===`/`&&e[11]!==void 0||e[11]===`s`&&e[16]!==void 0&&e.startsWith(`-size/`,10)||e[11]===`n`&&e[18]!==void 0&&e.startsWith(`-normal/`,10)),w0=e=>mv(e,vv,y0),Q=e=>n0.test(e),T0=e=>mv(e,yv,_0),E0=e=>mv(e,bv,v0),ev=e=>mv(e,xv,Z),tv=e=>mv(e,Cv,g0),nv=e=>mv(e,Sv,y0),rv=e=>mv(e,gv,y0),iv=e=>mv(e,_v,x0),av=e=>mv(e,wv,b0),$=e=>r0.test(e),ov=e=>hv(e,yv),sv=e=>hv(e,bv,!0),cv=e=>hv(e,Sv),lv=e=>hv(e,gv),uv=e=>hv(e,vv),dv=e=>hv(e,_v),fv=e=>hv(e,wv,!0),pv=e=>hv(e,Cv,!0),mv=(e,t,n)=>{let r=n0.exec(e);return r?r[1]?t(r[1]):n(r[2]):!1},hv=(e,t,n=!1)=>{let r=r0.exec(e);return r?r[1]?t(r[1]):n:!1},gv=e=>e===`position`||e===`percentage`,_v=e=>e===`image`||e===`url`,vv=e=>e===`length`||e===`size`||e===`bg-size`,yv=e=>e===`length`,bv=e=>e!==`color`,xv=e=>e===`number`,Sv=e=>e===`family-name`,Cv=e=>e===`number`||e===`weight`,wv=e=>e===`shadow`,Tv=E1(()=>{let e=t0(`color`),t=t0(`font`),n=t0(`text`),r=t0(`font-weight`),i=t0(`tracking`),a=t0(`leading`),o=t0(`breakpoint`),s=t0(`container`),c=t0(`spacing`),l=t0(`radius`),u=t0(`shadow`),d=t0(`inset-shadow`),f=t0(`text-shadow`),p=t0(`drop-shadow`),m=t0(`blur`),h=t0(`perspective`),g=t0(`aspect`),_=t0(`ease`),v=t0(`animate`),y=()=>[`auto`,`avoid`,`all`,`avoid-page`,`page`,`left`,`right`,`column`],b=()=>[`center`,`top`,`bottom`,`left`,`right`,`top-left`,`left-top`,`top-right`,`right-top`,`bottom-right`,`right-bottom`,`bottom-left`,`left-bottom`],x=()=>[...b(),$,Q],S=()=>[`auto`,`hidden`,`clip`,`visible`,`scroll`],C=()=>[`auto`,`contain`,`none`],w=()=>[$,Q,c],T=()=>[f0,`full`,`auto`,...w()],ee=()=>[p0,`none`,`subgrid`,$,Q],E=()=>[`auto`,{span:[`full`,p0,$,Q]},p0,$,Q],D=()=>[p0,`auto`,$,Q],te=()=>[`auto`,`min`,`max`,`fr`,Z,$,Q],O=()=>[`start`,`end`,`center`,`between`,`around`,`evenly`,`stretch`,`baseline`,`center-safe`,`end-safe`],ne=()=>[`start`,`end`,`center`,`stretch`,`center-safe`,`end-safe`],re=()=>[`auto`,...w()],ie=()=>[f0,`auto`,`full`,`dvw`,`dvh`,`lvw`,`lvh`,`svw`,`svh`,`min`,`max`,`fit`,...w()],ae=()=>[s,f0,`screen`,`full`,`dvw`,`lvw`,`svw`,`min`,`max`,`fit`,...w()],oe=()=>[f0,`screen`,`full`,`lh`,`dvh`,`lvh`,`svh`,`min`,`max`,`fit`,...w()],k=()=>[e,$,Q],se=()=>[...b(),lv,rv,{position:[$,Q]}],ce=()=>[`no-repeat`,{repeat:[``,`x`,`y`,`space`,`round`]}],le=()=>[`auto`,`cover`,`contain`,uv,w0,{size:[$,Q]}],ue=()=>[m0,ov,T0],A=()=>[``,`none`,`full`,l,$,Q],j=()=>[``,Z,ov,T0],de=()=>[`solid`,`dashed`,`dotted`,`double`],fe=()=>[`normal`,`multiply`,`screen`,`overlay`,`darken`,`lighten`,`color-dodge`,`color-burn`,`hard-light`,`soft-light`,`difference`,`exclusion`,`hue`,`saturation`,`color`,`luminosity`],pe=()=>[Z,m0,sv,E0],M=()=>[``,`none`,m,$,Q],me=()=>[`none`,Z,$,Q],he=()=>[`none`,Z,$,Q],ge=()=>[Z,$,Q],_e=()=>[f0,`full`,...w()];return{cacheSize:500,theme:{animate:[`spin`,`ping`,`pulse`,`bounce`],aspect:[`video`],blur:[h0],breakpoint:[h0],color:[g0],container:[h0],\"drop-shadow\":[h0],ease:[`in`,`out`,`in-out`],font:[S0],\"font-weight\":[`thin`,`extralight`,`light`,`normal`,`medium`,`semibold`,`bold`,`extrabold`,`black`],\"inset-shadow\":[h0],leading:[`none`,`tight`,`snug`,`normal`,`relaxed`,`loose`],perspective:[`dramatic`,`near`,`normal`,`midrange`,`distant`,`none`],radius:[h0],shadow:[h0],spacing:[`px`,Z],text:[h0],\"text-shadow\":[h0],tracking:[`tighter`,`tight`,`normal`,`wide`,`wider`,`widest`]},classGroups:{aspect:[{aspect:[`auto`,`square`,f0,Q,$,g]}],container:[`container`],\"container-type\":[{\"@container\":[``,`normal`,`size`,$,Q]}],\"container-named\":[C0],columns:[{columns:[Z,`auto`,Q,$,s]}],\"break-after\":[{\"break-after\":y()}],\"break-before\":[{\"break-before\":y()}],\"break-inside\":[{\"break-inside\":[`auto`,`avoid`,`avoid-page`,`avoid-column`]}],\"box-decoration\":[{\"box-decoration\":[`slice`,`clone`]}],box:[{box:[`border`,`content`]}],display:[`block`,`inline-block`,`inline`,`flex`,`inline-flex`,`table`,`inline-table`,`table-caption`,`table-cell`,`table-column`,`table-column-group`,`table-footer-group`,`table-header-group`,`table-row-group`,`table-row`,`flow-root`,`grid`,`inline-grid`,`contents`,`list-item`,`hidden`],sr:[`sr-only`],\"not-sr\":[`not-sr-only`],float:[{float:[`right`,`left`,`none`,`start`,`end`]}],clear:[{clear:[`left`,`right`,`both`,`none`,`start`,`end`]}],isolation:[`isolate`,`isolation-auto`],contain:[{contain:[`none`,`content`,`strict`,$,Q]}],\"contain-size\":[{contain:[`size`,`inline-size`]}],\"contain-layout\":[`contain-layout`],\"contain-paint\":[`contain-paint`],\"contain-style\":[`contain-style`],\"object-fit\":[{object:[`contain`,`cover`,`fill`,`none`,`scale-down`]}],\"object-position\":[{object:x()}],overflow:[{overflow:S()}],\"overflow-x\":[{\"overflow-x\":S()}],\"overflow-y\":[{\"overflow-y\":S()}],overscroll:[{overscroll:C()}],\"overscroll-x\":[{\"overscroll-x\":C()}],\"overscroll-y\":[{\"overscroll-y\":C()}],position:[`static`,`fixed`,`absolute`,`relative`,`sticky`],inset:[{inset:T()}],\"inset-x\":[{\"inset-x\":T()}],\"inset-y\":[{\"inset-y\":T()}],start:[{\"inset-s\":T(),start:T()}],end:[{\"inset-e\":T(),end:T()}],\"inset-bs\":[{\"inset-bs\":T()}],\"inset-be\":[{\"inset-be\":T()}],top:[{top:T()}],right:[{right:T()}],bottom:[{bottom:T()}],left:[{left:T()}],visibility:[`visible`,`invisible`,`collapse`],z:[{z:[p0,`auto`,$,Q]}],basis:[{basis:[f0,`full`,`auto`,s,...w()]}],\"flex-direction\":[{flex:[`row`,`row-reverse`,`col`,`col-reverse`]}],\"flex-wrap\":[{flex:[`nowrap`,`wrap`,`wrap-reverse`]}],flex:[{flex:[Z,f0,`auto`,`initial`,`none`,$,Q]}],grow:[{grow:[``,Z,$,Q]}],shrink:[{shrink:[``,Z,$,Q]}],order:[{order:[p0,`first`,`last`,`none`,$,Q]}],\"grid-cols\":[{\"grid-cols\":ee()}],\"col-start-end\":[{col:E()}],\"col-start\":[{\"col-start\":D()}],\"col-end\":[{\"col-end\":D()}],\"grid-rows\":[{\"grid-rows\":ee()}],\"row-start-end\":[{row:E()}],\"row-start\":[{\"row-start\":D()}],\"row-end\":[{\"row-end\":D()}],\"grid-flow\":[{\"grid-flow\":[`row`,`col`,`dense`,`row-dense`,`col-dense`]}],\"auto-cols\":[{\"auto-cols\":te()}],\"auto-rows\":[{\"auto-rows\":te()}],gap:[{gap:w()}],\"gap-x\":[{\"gap-x\":w()}],\"gap-y\":[{\"gap-y\":w()}],\"justify-content\":[{justify:[...O(),`normal`]}],\"justify-items\":[{\"justify-items\":[...ne(),`normal`]}],\"justify-self\":[{\"justify-self\":[`auto`,...ne()]}],\"align-content\":[{content:[`normal`,...O()]}],\"align-items\":[{items:[...ne(),{baseline:[``,`last`]}]}],\"align-self\":[{self:[`auto`,...ne(),{baseline:[``,`last`]}]}],\"place-content\":[{\"place-content\":O()}],\"place-items\":[{\"place-items\":[...ne(),`baseline`]}],\"place-self\":[{\"place-self\":[`auto`,...ne()]}],p:[{p:w()}],px:[{px:w()}],py:[{py:w()}],ps:[{ps:w()}],pe:[{pe:w()}],pbs:[{pbs:w()}],pbe:[{pbe:w()}],pt:[{pt:w()}],pr:[{pr:w()}],pb:[{pb:w()}],pl:[{pl:w()}],m:[{m:re()}],mx:[{mx:re()}],my:[{my:re()}],ms:[{ms:re()}],me:[{me:re()}],mbs:[{mbs:re()}],mbe:[{mbe:re()}],mt:[{mt:re()}],mr:[{mr:re()}],mb:[{mb:re()}],ml:[{ml:re()}],\"space-x\":[{\"space-x\":w()}],\"space-x-reverse\":[`space-x-reverse`],\"space-y\":[{\"space-y\":w()}],\"space-y-reverse\":[`space-y-reverse`],size:[{size:ie()}],\"inline-size\":[{inline:[`auto`,...ae()]}],\"min-inline-size\":[{\"min-inline\":[`auto`,...ae()]}],\"max-inline-size\":[{\"max-inline\":[`none`,...ae()]}],\"block-size\":[{block:[`auto`,...oe()]}],\"min-block-size\":[{\"min-block\":[`auto`,...oe()]}],\"max-block-size\":[{\"max-block\":[`none`,...oe()]}],w:[{w:[s,`screen`,...ie()]}],\"min-w\":[{\"min-w\":[s,`screen`,`none`,...ie()]}],\"max-w\":[{\"max-w\":[s,`screen`,`none`,`prose`,{screen:[o]},...ie()]}],h:[{h:[`screen`,`lh`,...ie()]}],\"min-h\":[{\"min-h\":[`screen`,`lh`,`none`,...ie()]}],\"max-h\":[{\"max-h\":[`screen`,`lh`,`none`,...ie()]}],\"font-size\":[{text:[`base`,n,ov,T0]}],\"font-smoothing\":[`antialiased`,`subpixel-antialiased`],\"font-style\":[`italic`,`not-italic`],\"font-weight\":[{font:[r,pv,tv]}],\"font-stretch\":[{\"font-stretch\":[`ultra-condensed`,`extra-condensed`,`condensed`,`semi-condensed`,`normal`,`semi-expanded`,`expanded`,`extra-expanded`,`ultra-expanded`,m0,$,Q]}],\"font-family\":[{font:[cv,nv,t]}],\"font-features\":[{\"font-features\":[$,Q]}],\"fvn-normal\":[`normal-nums`],\"fvn-ordinal\":[`ordinal`],\"fvn-slashed-zero\":[`slashed-zero`],\"fvn-figure\":[`lining-nums`,`oldstyle-nums`],\"fvn-spacing\":[`proportional-nums`,`tabular-nums`],\"fvn-fraction\":[`diagonal-fractions`,`stacked-fractions`],tracking:[{tracking:[i,$,Q]}],\"line-clamp\":[{\"line-clamp\":[Z,`none`,$,Q]}],leading:[{leading:[`none`,a,...w()]}],\"list-image\":[{\"list-image\":[`none`,$,Q]}],\"list-style-position\":[{list:[`inside`,`outside`]}],\"list-style-type\":[{list:[`disc`,`decimal`,`none`,$,Q]}],\"text-alignment\":[{text:[`left`,`center`,`right`,`justify`,`start`,`end`]}],\"placeholder-color\":[{placeholder:k()}],\"text-color\":[{text:k()}],\"text-decoration\":[`underline`,`overline`,`line-through`,`no-underline`],\"text-decoration-style\":[{decoration:[...de(),`wavy`]}],\"text-decoration-thickness\":[{decoration:[Z,`from-font`,`auto`,ov,lv,T0]}],\"text-decoration-color\":[{decoration:k()}],\"underline-offset\":[{\"underline-offset\":[Z,`auto`,$,Q]}],\"text-transform\":[`uppercase`,`lowercase`,`capitalize`,`normal-case`],\"text-overflow\":[`text-ellipsis`,`text-clip`],truncate:[`truncate`],\"text-wrap\":[{text:[`wrap`,`nowrap`,`balance`,`pretty`]}],indent:[{indent:w()}],\"tab-size\":[{tab:[p0,$,Q]}],\"vertical-align\":[{align:[`baseline`,`top`,`middle`,`bottom`,`text-top`,`text-bottom`,`sub`,`super`,$,Q]}],whitespace:[{whitespace:[`normal`,`nowrap`,`pre`,`pre-line`,`pre-wrap`,`break-spaces`]}],break:[{break:[`normal`,`words`,`all`,`keep`]}],wrap:[{wrap:[`break-word`,`anywhere`,`normal`]}],hyphens:[{hyphens:[`none`,`manual`,`auto`]}],content:[{content:[`none`,$,Q]}],\"bg-attachment\":[{bg:[`fixed`,`local`,`scroll`]}],\"bg-clip\":[{\"bg-clip\":[`border`,`padding`,`content`,`text`]}],\"bg-origin\":[{\"bg-origin\":[`border`,`padding`,`content`]}],\"bg-position\":[{bg:se()}],\"bg-repeat\":[{bg:ce()}],\"bg-size\":[{bg:le()}],\"bg-image\":[{bg:[`none`,{linear:[{to:[`t`,`tr`,`r`,`br`,`b`,`bl`,`l`,`tl`]},p0,$,Q],radial:[``,$,Q],conic:[``,p0,$,Q]},dv,iv]}],\"bg-color\":[{bg:k()}],\"gradient-from-pos\":[{from:ue()}],\"gradient-via-pos\":[{via:ue()}],\"gradient-to-pos\":[{to:ue()}],\"gradient-from\":[{from:k()}],\"gradient-via\":[{via:k()}],\"gradient-to\":[{to:k()}],rounded:[{rounded:A()}],\"rounded-s\":[{\"rounded-s\":A()}],\"rounded-e\":[{\"rounded-e\":A()}],\"rounded-t\":[{\"rounded-t\":A()}],\"rounded-r\":[{\"rounded-r\":A()}],\"rounded-b\":[{\"rounded-b\":A()}],\"rounded-l\":[{\"rounded-l\":A()}],\"rounded-ss\":[{\"rounded-ss\":A()}],\"rounded-se\":[{\"rounded-se\":A()}],\"rounded-ee\":[{\"rounded-ee\":A()}],\"rounded-es\":[{\"rounded-es\":A()}],\"rounded-tl\":[{\"rounded-tl\":A()}],\"rounded-tr\":[{\"rounded-tr\":A()}],\"rounded-br\":[{\"rounded-br\":A()}],\"rounded-bl\":[{\"rounded-bl\":A()}],\"border-w\":[{border:j()}],\"border-w-x\":[{\"border-x\":j()}],\"border-w-y\":[{\"border-y\":j()}],\"border-w-s\":[{\"border-s\":j()}],\"border-w-e\":[{\"border-e\":j()}],\"border-w-bs\":[{\"border-bs\":j()}],\"border-w-be\":[{\"border-be\":j()}],\"border-w-t\":[{\"border-t\":j()}],\"border-w-r\":[{\"border-r\":j()}],\"border-w-b\":[{\"border-b\":j()}],\"border-w-l\":[{\"border-l\":j()}],\"divide-x\":[{\"divide-x\":j()}],\"divide-x-reverse\":[`divide-x-reverse`],\"divide-y\":[{\"divide-y\":j()}],\"divide-y-reverse\":[`divide-y-reverse`],\"border-style\":[{border:[...de(),`hidden`,`none`]}],\"divide-style\":[{divide:[...de(),`hidden`,`none`]}],\"border-color\":[{border:k()}],\"border-color-x\":[{\"border-x\":k()}],\"border-color-y\":[{\"border-y\":k()}],\"border-color-s\":[{\"border-s\":k()}],\"border-color-e\":[{\"border-e\":k()}],\"border-color-bs\":[{\"border-bs\":k()}],\"border-color-be\":[{\"border-be\":k()}],\"border-color-t\":[{\"border-t\":k()}],\"border-color-r\":[{\"border-r\":k()}],\"border-color-b\":[{\"border-b\":k()}],\"border-color-l\":[{\"border-l\":k()}],\"divide-color\":[{divide:k()}],\"outline-style\":[{outline:[...de(),`none`,`hidden`]}],\"outline-offset\":[{\"outline-offset\":[Z,$,Q]}],\"outline-w\":[{outline:[``,Z,ov,T0]}],\"outline-color\":[{outline:k()}],shadow:[{shadow:[``,`inner`,`none`,u,fv,av]}],\"shadow-color\":[{shadow:k()}],\"inset-shadow\":[{\"inset-shadow\":[`none`,d,fv,av]}],\"inset-shadow-color\":[{\"inset-shadow\":k()}],\"ring-w\":[{ring:j()}],\"ring-w-inset\":[`ring-inset`],\"ring-color\":[{ring:k()}],\"ring-offset-w\":[{\"ring-offset\":[Z,T0]}],\"ring-offset-color\":[{\"ring-offset\":k()}],\"inset-ring-w\":[{\"inset-ring\":j()}],\"inset-ring-color\":[{\"inset-ring\":k()}],\"text-shadow\":[{\"text-shadow\":[`none`,f,fv,av]}],\"text-shadow-color\":[{\"text-shadow\":k()}],opacity:[{opacity:[Z,$,Q]}],\"mix-blend\":[{\"mix-blend\":[...fe(),`plus-darker`,`plus-lighter`]}],\"bg-blend\":[{\"bg-blend\":fe()}],\"mask-clip\":[{\"mask-clip\":[`border`,`padding`,`content`,`fill`,`stroke`,`view`]},`mask-no-clip`],\"mask-composite\":[{mask:[`add`,`subtract`,`intersect`,`exclude`]}],\"mask-image-linear-pos\":[{\"mask-linear\":[Z,$,Q]}],\"mask-image-linear-from-pos\":[{\"mask-linear-from\":pe()}],\"mask-image-linear-to-pos\":[{\"mask-linear-to\":pe()}],\"mask-image-linear-from-color\":[{\"mask-linear-from\":k()}],\"mask-image-linear-to-color\":[{\"mask-linear-to\":k()}],\"mask-image-t-from-pos\":[{\"mask-t-from\":pe()}],\"mask-image-t-to-pos\":[{\"mask-t-to\":pe()}],\"mask-image-t-from-color\":[{\"mask-t-from\":k()}],\"mask-image-t-to-color\":[{\"mask-t-to\":k()}],\"mask-image-r-from-pos\":[{\"mask-r-from\":pe()}],\"mask-image-r-to-pos\":[{\"mask-r-to\":pe()}],\"mask-image-r-from-color\":[{\"mask-r-from\":k()}],\"mask-image-r-to-color\":[{\"mask-r-to\":k()}],\"mask-image-b-from-pos\":[{\"mask-b-from\":pe()}],\"mask-image-b-to-pos\":[{\"mask-b-to\":pe()}],\"mask-image-b-from-color\":[{\"mask-b-from\":k()}],\"mask-image-b-to-color\":[{\"mask-b-to\":k()}],\"mask-image-l-from-pos\":[{\"mask-l-from\":pe()}],\"mask-image-l-to-pos\":[{\"mask-l-to\":pe()}],\"mask-image-l-from-color\":[{\"mask-l-from\":k()}],\"mask-image-l-to-color\":[{\"mask-l-to\":k()}],\"mask-image-x-from-pos\":[{\"mask-x-from\":pe()}],\"mask-image-x-to-pos\":[{\"mask-x-to\":pe()}],\"mask-image-x-from-color\":[{\"mask-x-from\":k()}],\"mask-image-x-to-color\":[{\"mask-x-to\":k()}],\"mask-image-y-from-pos\":[{\"mask-y-from\":pe()}],\"mask-image-y-to-pos\":[{\"mask-y-to\":pe()}],\"mask-image-y-from-color\":[{\"mask-y-from\":k()}],\"mask-image-y-to-color\":[{\"mask-y-to\":k()}],\"mask-image-radial\":[{\"mask-radial\":[$,Q]}],\"mask-image-radial-from-pos\":[{\"mask-radial-from\":pe()}],\"mask-image-radial-to-pos\":[{\"mask-radial-to\":pe()}],\"mask-image-radial-from-color\":[{\"mask-radial-from\":k()}],\"mask-image-radial-to-color\":[{\"mask-radial-to\":k()}],\"mask-image-radial-shape\":[{mask:[`circle`,`ellipse`]}],\"mask-image-radial-size\":[{\"mask-radial\":[{closest:[`side`,`corner`],farthest:[`side`,`corner`]}]}],\"mask-image-radial-pos\":[{\"mask-radial-at\":x()}],\"mask-image-conic-pos\":[{\"mask-conic\":[Z,$,Q]}],\"mask-image-conic-from-pos\":[{\"mask-conic-from\":pe()}],\"mask-image-conic-to-pos\":[{\"mask-conic-to\":pe()}],\"mask-image-conic-from-color\":[{\"mask-conic-from\":k()}],\"mask-image-conic-to-color\":[{\"mask-conic-to\":k()}],\"mask-mode\":[{mask:[`alpha`,`luminance`,`match`]}],\"mask-origin\":[{\"mask-origin\":[`border`,`padding`,`content`,`fill`,`stroke`,`view`]}],\"mask-position\":[{mask:se()}],\"mask-repeat\":[{mask:ce()}],\"mask-size\":[{mask:le()}],\"mask-type\":[{\"mask-type\":[`alpha`,`luminance`]}],\"mask-image\":[{mask:[`none`,$,Q]}],filter:[{filter:[``,`none`,$,Q]}],blur:[{blur:M()}],brightness:[{brightness:[Z,$,Q]}],contrast:[{contrast:[Z,$,Q]}],\"drop-shadow\":[{\"drop-shadow\":[``,`none`,p,fv,av]}],\"drop-shadow-color\":[{\"drop-shadow\":k()}],grayscale:[{grayscale:[``,Z,$,Q]}],\"hue-rotate\":[{\"hue-rotate\":[Z,$,Q]}],invert:[{invert:[``,Z,$,Q]}],saturate:[{saturate:[Z,$,Q]}],sepia:[{sepia:[``,Z,$,Q]}],\"backdrop-filter\":[{\"backdrop-filter\":[``,`none`,$,Q]}],\"backdrop-blur\":[{\"backdrop-blur\":M()}],\"backdrop-brightness\":[{\"backdrop-brightness\":[Z,$,Q]}],\"backdrop-contrast\":[{\"backdrop-contrast\":[Z,$,Q]}],\"backdrop-grayscale\":[{\"backdrop-grayscale\":[``,Z,$,Q]}],\"backdrop-hue-rotate\":[{\"backdrop-hue-rotate\":[Z,$,Q]}],\"backdrop-invert\":[{\"backdrop-invert\":[``,Z,$,Q]}],\"backdrop-opacity\":[{\"backdrop-opacity\":[Z,$,Q]}],\"backdrop-saturate\":[{\"backdrop-saturate\":[Z,$,Q]}],\"backdrop-sepia\":[{\"backdrop-sepia\":[``,Z,$,Q]}],\"border-collapse\":[{border:[`collapse`,`separate`]}],\"border-spacing\":[{\"border-spacing\":w()}],\"border-spacing-x\":[{\"border-spacing-x\":w()}],\"border-spacing-y\":[{\"border-spacing-y\":w()}],\"table-layout\":[{table:[`auto`,`fixed`]}],caption:[{caption:[`top`,`bottom`]}],transition:[{transition:[``,`all`,`colors`,`opacity`,`shadow`,`transform`,`none`,$,Q]}],\"transition-behavior\":[{transition:[`normal`,`discrete`]}],duration:[{duration:[Z,`initial`,$,Q]}],ease:[{ease:[`linear`,`initial`,_,$,Q]}],delay:[{delay:[Z,$,Q]}],animate:[{animate:[`none`,v,$,Q]}],backface:[{backface:[`hidden`,`visible`]}],perspective:[{perspective:[h,$,Q]}],\"perspective-origin\":[{\"perspective-origin\":x()}],rotate:[{rotate:me()}],\"rotate-x\":[{\"rotate-x\":me()}],\"rotate-y\":[{\"rotate-y\":me()}],\"rotate-z\":[{\"rotate-z\":me()}],scale:[{scale:he()}],\"scale-x\":[{\"scale-x\":he()}],\"scale-y\":[{\"scale-y\":he()}],\"scale-z\":[{\"scale-z\":he()}],\"scale-3d\":[`scale-3d`],skew:[{skew:ge()}],\"skew-x\":[{\"skew-x\":ge()}],\"skew-y\":[{\"skew-y\":ge()}],transform:[{transform:[$,Q,``,`none`,`gpu`,`cpu`]}],\"transform-origin\":[{origin:x()}],\"transform-style\":[{transform:[`3d`,`flat`]}],\"transform-box\":[{transform:[`content`,`border`,`fill`,`stroke`,`view`]}],translate:[{translate:_e()}],\"translate-x\":[{\"translate-x\":_e()}],\"translate-y\":[{\"translate-y\":_e()}],\"translate-z\":[{\"translate-z\":_e()}],\"translate-none\":[`translate-none`],\"translate-3d\":[`translate-3d`],zoom:[{zoom:[p0,$,Q]}],accent:[{accent:k()}],appearance:[{appearance:[`none`,`auto`]}],\"caret-color\":[{caret:k()}],\"color-scheme\":[{scheme:[`normal`,`dark`,`light`,`light-dark`,`only-dark`,`only-light`]}],cursor:[{cursor:[`auto`,`default`,`pointer`,`wait`,`text`,`move`,`help`,`not-allowed`,`none`,`context-menu`,`progress`,`cell`,`crosshair`,`vertical-text`,`alias`,`copy`,`no-drop`,`grab`,`grabbing`,`all-scroll`,`col-resize`,`row-resize`,`n-resize`,`e-resize`,`s-resize`,`w-resize`,`ne-resize`,`nw-resize`,`se-resize`,`sw-resize`,`ew-resize`,`ns-resize`,`nesw-resize`,`nwse-resize`,`zoom-in`,`zoom-out`,$,Q]}],\"field-sizing\":[{\"field-sizing\":[`fixed`,`content`]}],\"pointer-events\":[{\"pointer-events\":[`auto`,`none`]}],resize:[{resize:[`none`,``,`y`,`x`]}],\"scroll-behavior\":[{scroll:[`auto`,`smooth`]}],\"scrollbar-thumb-color\":[{\"scrollbar-thumb\":k()}],\"scrollbar-track-color\":[{\"scrollbar-track\":k()}],\"scrollbar-gutter\":[{\"scrollbar-gutter\":[`auto`,`stable`,`both`]}],\"scrollbar-w\":[{scrollbar:[`auto`,`thin`,`none`]}],\"scroll-m\":[{\"scroll-m\":w()}],\"scroll-mx\":[{\"scroll-mx\":w()}],\"scroll-my\":[{\"scroll-my\":w()}],\"scroll-ms\":[{\"scroll-ms\":w()}],\"scroll-me\":[{\"scroll-me\":w()}],\"scroll-mbs\":[{\"scroll-mbs\":w()}],\"scroll-mbe\":[{\"scroll-mbe\":w()}],\"scroll-mt\":[{\"scroll-mt\":w()}],\"scroll-mr\":[{\"scroll-mr\":w()}],\"scroll-mb\":[{\"scroll-mb\":w()}],\"scroll-ml\":[{\"scroll-ml\":w()}],\"scroll-p\":[{\"scroll-p\":w()}],\"scroll-px\":[{\"scroll-px\":w()}],\"scroll-py\":[{\"scroll-py\":w()}],\"scroll-ps\":[{\"scroll-ps\":w()}],\"scroll-pe\":[{\"scroll-pe\":w()}],\"scroll-pbs\":[{\"scroll-pbs\":w()}],\"scroll-pbe\":[{\"scroll-pbe\":w()}],\"scroll-pt\":[{\"scroll-pt\":w()}],\"scroll-pr\":[{\"scroll-pr\":w()}],\"scroll-pb\":[{\"scroll-pb\":w()}],\"scroll-pl\":[{\"scroll-pl\":w()}],\"snap-align\":[{snap:[`start`,`end`,`center`,`align-none`]}],\"snap-stop\":[{snap:[`normal`,`always`]}],\"snap-type\":[{snap:[`none`,`x`,`y`,`both`]}],\"snap-strictness\":[{snap:[`mandatory`,`proximity`]}],touch:[{touch:[`auto`,`none`,`manipulation`]}],\"touch-x\":[{\"touch-pan\":[`x`,`left`,`right`]}],\"touch-y\":[{\"touch-pan\":[`y`,`up`,`down`]}],\"touch-pz\":[`touch-pinch-zoom`],select:[{select:[`none`,`text`,`all`,`auto`]}],\"will-change\":[{\"will-change\":[`auto`,`scroll`,`contents`,`transform`,$,Q]}],fill:[{fill:[`none`,...k()]}],\"stroke-w\":[{stroke:[Z,ov,T0,ev]}],stroke:[{stroke:[`none`,...k()]}],\"forced-color-adjust\":[{\"forced-color-adjust\":[`auto`,`none`]}]},conflictingClassGroups:{\"container-named\":[`container-type`],overflow:[`overflow-x`,`overflow-y`],overscroll:[`overscroll-x`,`overscroll-y`],inset:[`inset-x`,`inset-y`,`inset-bs`,`inset-be`,`start`,`end`,`top`,`right`,`bottom`,`left`],\"inset-x\":[`start`,`end`,`right`,`left`],\"inset-y\":[`inset-bs`,`inset-be`,`top`,`bottom`],flex:[`basis`,`grow`,`shrink`],gap:[`gap-x`,`gap-y`],\"place-content\":[`align-content`,`justify-content`],\"place-items\":[`align-items`,`justify-items`],\"place-self\":[`align-self`,`justify-self`],p:[`px`,`py`,`ps`,`pe`,`pbs`,`pbe`,`pt`,`pr`,`pb`,`pl`],px:[`ps`,`pe`,`pr`,`pl`],py:[`pbs`,`pbe`,`pt`,`pb`],m:[`mx`,`my`,`ms`,`me`,`mbs`,`mbe`,`mt`,`mr`,`mb`,`ml`],mx:[`ms`,`me`,`mr`,`ml`],my:[`mbs`,`mbe`,`mt`,`mb`],size:[`w`,`h`],\"font-size\":[`leading`],\"fvn-normal\":[`fvn-ordinal`,`fvn-slashed-zero`,`fvn-figure`,`fvn-spacing`,`fvn-fraction`],\"fvn-ordinal\":[`fvn-normal`],\"fvn-slashed-zero\":[`fvn-normal`],\"fvn-figure\":[`fvn-normal`],\"fvn-spacing\":[`fvn-normal`],\"fvn-fraction\":[`fvn-normal`],\"line-clamp\":[`display`,`overflow`],truncate:[`text-overflow`,`overflow`,`overflow-x`,`overflow-y`,`whitespace`],sr:`not-sr.position.size.w.h.p.px.py.ps.pe.pbs.pbe.pt.pr.pb.pl.m.mx.my.ms.me.mbs.mbe.mt.mr.mb.ml.overflow.overflow-x.overflow-y.whitespace`.split(`.`),\"not-sr\":[`sr`],rounded:[`rounded-s`,`rounded-e`,`rounded-t`,`rounded-r`,`rounded-b`,`rounded-l`,`rounded-ss`,`rounded-se`,`rounded-ee`,`rounded-es`,`rounded-tl`,`rounded-tr`,`rounded-br`,`rounded-bl`],\"rounded-s\":[`rounded-ss`,`rounded-es`],\"rounded-e\":[`rounded-se`,`rounded-ee`],\"rounded-t\":[`rounded-tl`,`rounded-tr`],\"rounded-r\":[`rounded-tr`,`rounded-br`],\"rounded-b\":[`rounded-br`,`rounded-bl`],\"rounded-l\":[`rounded-tl`,`rounded-bl`],\"border-spacing\":[`border-spacing-x`,`border-spacing-y`],\"border-w\":[`border-w-x`,`border-w-y`,`border-w-s`,`border-w-e`,`border-w-bs`,`border-w-be`,`border-w-t`,`border-w-r`,`border-w-b`,`border-w-l`],\"border-w-x\":[`border-w-s`,`border-w-e`,`border-w-r`,`border-w-l`],\"border-w-y\":[`border-w-bs`,`border-w-be`,`border-w-t`,`border-w-b`],\"border-color\":[`border-color-x`,`border-color-y`,`border-color-s`,`border-color-e`,`border-color-bs`,`border-color-be`,`border-color-t`,`border-color-r`,`border-color-b`,`border-color-l`],\"border-color-x\":[`border-color-s`,`border-color-e`,`border-color-r`,`border-color-l`],\"border-color-y\":[`border-color-bs`,`border-color-be`,`border-color-t`,`border-color-b`],\"mask-image-x-from-pos\":[`mask-image-r-from-pos`,`mask-image-l-from-pos`],\"mask-image-x-to-pos\":[`mask-image-r-to-pos`,`mask-image-l-to-pos`],\"mask-image-x-from-color\":[`mask-image-r-from-color`,`mask-image-l-from-color`],\"mask-image-x-to-color\":[`mask-image-r-to-color`,`mask-image-l-to-color`],\"mask-image-y-from-pos\":[`mask-image-t-from-pos`,`mask-image-b-from-pos`],\"mask-image-y-to-pos\":[`mask-image-t-to-pos`,`mask-image-b-to-pos`],\"mask-image-y-from-color\":[`mask-image-t-from-color`,`mask-image-b-from-color`],\"mask-image-y-to-color\":[`mask-image-t-to-color`,`mask-image-b-to-color`],translate:[`translate-x`,`translate-y`,`translate-none`],\"translate-none\":[`translate`,`translate-x`,`translate-y`,`translate-z`,`translate-3d`],\"translate-x\":[`translate-none`],\"translate-y\":[`translate-none`],\"translate-z\":[`translate-none`],\"translate-3d\":[`translate-none`],\"scroll-m\":[`scroll-mx`,`scroll-my`,`scroll-ms`,`scroll-me`,`scroll-mbs`,`scroll-mbe`,`scroll-mt`,`scroll-mr`,`scroll-mb`,`scroll-ml`],\"scroll-mx\":[`scroll-ms`,`scroll-me`,`scroll-mr`,`scroll-ml`],\"scroll-my\":[`scroll-mbs`,`scroll-mbe`,`scroll-mt`,`scroll-mb`],\"scroll-p\":[`scroll-px`,`scroll-py`,`scroll-ps`,`scroll-pe`,`scroll-pbs`,`scroll-pbe`,`scroll-pt`,`scroll-pr`,`scroll-pb`,`scroll-pl`],\"scroll-px\":[`scroll-ps`,`scroll-pe`,`scroll-pr`,`scroll-pl`],\"scroll-py\":[`scroll-pbs`,`scroll-pbe`,`scroll-pt`,`scroll-pb`],contain:[`contain-size`,`contain-layout`,`contain-paint`,`contain-style`],\"contain-size\":[`contain`],\"contain-layout\":[`contain`],\"contain-paint\":[`contain`],\"contain-style\":[`contain`],touch:[`touch-x`,`touch-y`,`touch-pz`],\"touch-x\":[`touch`],\"touch-y\":[`touch`],\"touch-pz\":[`touch`]},conflictingClassGroupModifiers:{\"font-size\":[`leading`]},postfixLookupClassGroups:[`container-type`],orderSensitiveModifiers:[`*`,`**`,`after`,`backdrop`,`before`,`details-content`,`file`,`first-letter`,`first-line`,`marker`,`placeholder`,`selection`]}}),Ev=(...e)=>Tv(function(){for(var e,t,n=0,r=``,i=arguments.length;n<i;n++)(e=arguments[n])&&(t=x_(e))&&(r&&(r+=` `),r+=t);return r}(e));function ey(e,t){if(Object.is(e,t))return!0;if(e===null||t===null||typeof e!=`object`||typeof t!=`object`)return!1;if(e instanceof Date||t instanceof Date)return e instanceof Date&&t instanceof Date&&e.getTime()===t.getTime();let n=Object.keys(e);return n.length===Object.keys(t).length&&n.every(n=>n in t&&ey(e[n],t[n]))}X();var ty={key:2,class:`oui-btn-label`},ny=z({inheritAttrs:!1,__name:`Button`,props:{label:{},severity:{},size:{},variant:{},text:{type:Boolean},outlined:{type:Boolean},link:{type:Boolean},rounded:{type:Boolean},loading:{type:Boolean},disabled:{type:Boolean,default:void 0},fluid:{type:Boolean},type:{default:`button`},as:{default:`button`}},setup(e){let t=e,n=mo(),r=po(),i=Y(()=>t.disabled===void 0?t.loading:t.disabled),a=Y(()=>!t.label&&!!r.icon&&!r.default),o=Y(()=>Ev(`oui-btn`,t.severity&&t.severity!==`primary`&&`oui-btn-${t.severity}`,t.variant&&`oui-btn-${t.variant}`,{\"oui-btn-text\":t.text,\"oui-btn-outlined\":t.outlined,\"oui-btn-link\":t.link,\"oui-btn-rounded\":t.rounded,\"oui-btn-sm\":t.size===`small`,\"oui-btn-icon-only\":a.value,\"oui-btn-loading\":t.loading,\"oui-btn-fluid\":t.fluid},n.class));return(t,r)=>(V(),U(oo(e.as),tc(I(n),{class:o.value,type:e.as===`button`?e.type:void 0,disabled:i.value||void 0,\"aria-label\":I(n)[`aria-label`]??(e.label||void 0)}),{default:L(()=>[B(t.$slots,`default`,{},()=>[e.loading?(V(),U(b_,{key:0,name:`spinner`,class:`oui-btn-icon`})):B(t.$slots,`icon`,{class:`oui-btn-icon`},void 0,void 0,1),e.label?(V(),H(`span`,ty,N(e.label),1)):K(``,!0)])]),_:3},16,[`class`,`type`,`disabled`,`aria-label`]))}});function ry(e,t){return[n=>{let r=fa(t,n);if(r||r===null)return r;throw Error(`Injection \\`${t.toString()}\\` not found. Component must be used within ${Array.isArray(e)?`one of the following components: ${e.join(`, `)}`:`\\`${e}\\``}`)},e=>(da(t,e),e)]}function iy(e,t){return function(e,t,n){return ry(t,Symbol.for(`reka-ui@${e}:${function(e,t){return t??(typeof e==`string`?`${e}Context`:e.join(`/`))}(t,n)}`))}(ay,e,t)}var ay,oy=e((()=>{X(),ay=`2.12.0`}));function sy(e){return typeof e==`string`&&!e.includes(`-`)}function cy(e,t){let n=t.disabled;return n!=null&&n!==!1&&t[`aria-disabled`]===void 0&&t.ariaDisabled===void 0&&sy(e)&&e!==`template`&&!ly.includes(e)?`true`:void 0}var ly,uy=e((()=>{ly=[`button`,`input`,`select`,`textarea`,`fieldset`,`option`,`optgroup`]}));function dy(){let e=document.activeElement;if(e==null)return null;for(;e!=null&&e.shadowRoot!=null&&e.shadowRoot.activeElement!=null;)e=e.shadowRoot.activeElement;return e}function fy(e,t,n){let r=n.originalEvent.target,i=new CustomEvent(e,{bubbles:!1,cancelable:!0,detail:n});t&&r.addEventListener(e,t,{once:!0}),r.dispatchEvent(i)}function py(){var e,t;return gy&&!!((e=window)!=null&&(e=e.navigator)!=null&&e.userAgent)&&(/iP(?:ad|hone|od)/.test(window.navigator.userAgent)||((t=window)==null||(t=t.navigator)==null?void 0:t.maxTouchPoints)>2&&/iPad|Macintosh/.test(window?.navigator.userAgent))}function my(e){return Array.isArray(e)?e:[e]}function hy(e){if(!gy)return e;let t=0,n,r,i=()=>{--t,r&&t<=0&&(r.stop(),n=void 0,r=void 0)};return((...a)=>(t+=1,r||(r=nt(!0),n=r.run(()=>e(...a))),function(e,t){return rt()?(it(e,t),!0):!1}(i),n))}var gy,_y,vy,yy,by,xy=e((()=>{X(),gy=typeof window<`u`&&typeof document<`u`,typeof WorkerGlobalScope<`u`&&globalThis instanceof WorkerGlobalScope,_y=e=>e!==void 0,vy=Object.prototype.toString,yy=e=>vy.call(e)===`[object Object]`,by=py()}));function Sy(e){let t=bn(e);return t?.$el??t}function Cy(...e){let t=(e,t,n,r)=>(e.addEventListener(t,n,r),()=>e.removeEventListener(t,n,r)),n=Y(()=>{let t=my(bn(e[0])).filter(e=>e!=null);return t.every(e=>typeof e!=`string`)?t:void 0});return function(e,t,n){return R(e,t,{...n,immediate:!0})}(()=>[n.value?.map(e=>Sy(e))??[Ey].filter(e=>e!=null),my(bn(n.value?e[1]:e[0])),my(I(n.value?e[2]:e[1])),bn(n.value?e[3]:e[2])],([e,n,r,i],a,o)=>{if(!e?.length||!n?.length||!r?.length)return;let s=yy(i)?{...i}:i,c=e.flatMap(e=>n.flatMap(n=>r.map(r=>t(e,n,r,s))));o(()=>{c.forEach(e=>e())})},{flush:`post`})}function wy(...e){let t,n,r={};e.length===3?(t=e[0],n=e[1],r=e[2]):e.length===2?typeof e[1]==`object`?(t=!0,n=e[0],r=e[1]):(t=e[0],n=e[1]):(t=!0,n=e[0]);let{target:i=Ey,eventName:a=`keydown`,passive:o=!1,dedupe:s=!1}=r,c=function(e){return typeof e==`function`?e:typeof e==`string`?t=>t.key===e:Array.isArray(e)?t=>e.includes(t.key):()=>!0}(t);return Cy(i,a,e=>{e.repeat&&bn(s)||c(e)&&n(e)},o)}function Ty(e,t,n,r={}){var i,a;let{clone:o=!1,passive:s=!1,eventName:c,deep:l=!1,defaultValue:u,shouldEmit:d}=r,f=id(),p=n||f?.emit||(f==null||(i=f.$emit)==null?void 0:i.bind(f))||(f==null||(a=f.proxy)==null||(a=a.$emit)==null?void 0:a.bind(f?.proxy)),m=c;t||=`modelValue`,m||=`update:${t.toString()}`;let h=e=>o?typeof o==`function`?o(e):function(e){return JSON.parse(JSON.stringify(e))}(e):e,g=()=>_y(e[t])?h(e[t]):u,_=e=>{d?d(e)&&p(m,e):p(m,e)};if(s){let n=F(g()),r=!1;return R(()=>e[t],e=>{r||(r=!0,n.value=h(e),Ei(()=>r=!1))}),R(n,n=>{!r&&(n!==e[t]||l)&&_(n)},{deep:l}),n}return Y({get(){return g()},set(e){_(e)}})}var Ey,e2=e((()=>{xy(),X(),xy(),Ey=gy?window:void 0,gy&&window.document,gy&&window.navigator,gy&&window.location}));function t2(e){return e?e.flatMap(e=>e.type===q?t2(e.children):[e]):[]}var n2=e((()=>{X()})),r2,i2,a2=e((()=>{oy(),X(),[r2,i2]=iy(`ConfigProvider`)}));function o2(e,t){let n=c2.get(e);n||(n={owners:new Set,original:e.body.style.pointerEvents},c2.set(e,n)),n.owners.add(t),e.body.style.pointerEvents=`none`}function s2(e,t){let n=c2.get(e);n?.owners.delete(t)&&n.owners.size===0&&(c2.delete(e),e.body.style.pointerEvents=n.original)}var c2,l2=e((()=>{c2=new WeakMap}));function u2(e){let t=Math.random().toString(36).substring(2,7),n=p2();n.value.set(t,e??!1);let r=Y({get:()=>n.value.get(t)??!1,set:e=>n.value.set(t,e)});return function(e,t){id()&&bl(e,t)}(()=>{n.value.delete(t)}),r}function d2(e){let t=window.getComputedStyle(e);if(t.overflowX===`scroll`||t.overflowY===`scroll`||t.overflowX===`auto`&&e.clientWidth<e.scrollWidth||t.overflowY===`auto`&&e.clientHeight<e.scrollHeight)return!0;{let t=e.parentNode;return!(t instanceof Element)||t.tagName===`BODY`?!1:d2(t)}}var f2,p2,m2=e((()=>{a2(),l2(),X(),e2(),xy(),f2=Symbol(`useBodyScrollLock`),p2=hy(()=>{let e=F(new Map),t=F(),n,r=Y(()=>{for(let t of e.value.values())if(t)return!0;return!1}),i=r2({scrollBody:F(!0)}),a=null,o=()=>{n&&=(document.body.style.paddingRight=n.paddingRight,document.body.style.marginRight=n.marginRight,void 0),s2(document,f2),document.documentElement.style.removeProperty(`--scrollbar-width`),document.body.style.overflow=t.value??``,by&&a?.(),t.value=void 0};return R(r,(e,s)=>{if(!gy)return;if(!e){s&&o();return}t.value===void 0&&(t.value=document.body.style.overflow);let c=window.innerWidth-document.documentElement.clientWidth;if(c>0){let{style:e}=document.body;n??={paddingRight:e.paddingRight,marginRight:e.marginRight};let t=i.scrollBody?.value;if(t){let n=typeof t==`object`?t:{},{padding:r=n.margin!==!0,margin:i=!1}=n,a=getComputedStyle(document.body),o=(e,t)=>e===!0?`${(Number.parseFloat(t)||0)+c}px`:typeof e==`number`?`${e}px`:String(e),s=r===!1?void 0:o(r,a.paddingRight),l=i===!1?void 0:o(i,a.marginRight);s!==void 0&&(e.paddingRight=s),l!==void 0&&(e.marginRight=l)}document.documentElement.style.setProperty(`--scrollbar-width`,`${c}px`),document.body.style.overflow=`hidden`}if(by){let e,t=Cy(document,[`touchstart`,`touchend`,`touchcancel`],t=>{let n=t.touches[0];e=t.type===`touchstart`&&t.touches.length===1?{identifier:n.identifier,x:n.clientX,y:n.clientY}:void 0},{passive:!0}),n=Cy(document,`touchmove`,t=>{let n=t.touches[0];e&&t.touches.length===1&&n.identifier===e.identifier&&Math.hypot(n.clientX-e.x,n.clientY-e.y)<=.01||(e=void 0,function(e){let t=e||window.event,n=t.target;return n instanceof Element&&d2(n)?!1:t.touches.length>1||(t.preventDefault&&t.cancelable&&t.preventDefault(),!1)}(t))},{passive:!1});a=()=>{t(),n()}}Ei(()=>{r.value&&(o2(document,f2),document.body.style.overflow=`hidden`)})},{immediate:!0,flush:`sync`}),e})}));function h2(e){let t=id(),n=t?.type.emits,r={};return n?.length||console.warn(`No emitted event found. Please check component: ${t?.type.__name}`),n?.forEach(t=>{r[pe(A(t))]=(...n)=>e(t,...n)}),r}var g2=e((()=>{X()}));function _2(e){if(e&&`$el`in e&&[`#text`,`#comment`].includes(e.$el?.nodeName)){let t=e.$.subTree;for(;t.component;)t=t.component.subTree;let n=e.$el.nextElementSibling;return t.anchor&&n&&n.compareDocumentPosition(t.anchor)&4?n:void 0}return Sy(e)}var v2=e((()=>{e2()}));function y2(){let e=id(),t=F(),n=Y(()=>r());yl(()=>{n.value!==r()&&function(e){e.dep&&e.dep.trigger()}(t)});function r(){return _2(t.value)}if(!gy)return{forwardRef:e=>{t.value=e},currentRef:t,currentElement:n};let i=Object.assign({},e.exposed),a={};for(let t in e.props)Object.defineProperty(a,t,{enumerable:!0,configurable:!0,get:()=>e.props[t]});if(Object.keys(i).length>0)for(let e in i)Object.defineProperty(a,e,{enumerable:!0,configurable:!0,get:()=>i[e]});Object.defineProperty(a,\"$el\",{enumerable:!0,configurable:!0,get:()=>{let n=t.value;return n?n instanceof Element?n:n.$el:e.vnode.el}}),e.exposed=a;let o,s,c=[];function l(e){let t=0;for(let n in e)if(c[t++]!==n)return!1;return t===c.length}return{forwardRef:function(r){if(!(r&&r===o&&r===t.value&&r.$.exposed===s&&r.$el&&l(s))){if(t.value=r&&`$el`in r&&!r.$el?null:r,o=void 0,s=void 0,c=[],!r||!t.value)e.exposed=a,n.value;else if(!(r instanceof Element)&&!Object.hasOwn(r,`$el`)){let n=r.$.exposed,i=a;for(let e in n){c.push(e),i===a&&(i=Object.defineProperties({},Object.getOwnPropertyDescriptors(a)));let n=Object.getOwnPropertyDescriptor(a,e);Object.defineProperty(i,e,{enumerable:!0,configurable:!0,get:()=>{let r=t.value,i=r instanceof Element?void 0:r?.$?.exposed;return i&&e in i?i[e]:n?.get?.()}})}e.exposed=i,o=r,s=n}}},currentRef:t,currentElement:n}}var b2=e((()=>{v2(),X(),xy()}));function x2(e,t,n,r,i){C2.root?.(e,t,n,r,i)}var S2,C2,w2=e((()=>{S2=Symbol.for(`reka-ui:agent`),C2=globalThis[S2]||={}})),T2,E2,e4,t4,n4,r4,i4,a4,o4,s4=e((()=>{T2=function(e){return typeof document>`u`?null:(Array.isArray(e)?e[0]:e).ownerDocument.body},E2=new WeakMap,e4=new WeakMap,t4={},n4=0,r4=function(e){return e&&(e.host||r4(e.parentNode))},i4=function(e,t){return t.map(function(t){if(e.contains(t))return t;var n=r4(t);return n&&e.contains(n)?n:(console.error(`aria-hidden`,t,`in not contained inside`,e,`. Doing nothing`),null)}).filter(function(e){return!!e})},a4=function(e,t,n,r){var i=i4(t,Array.isArray(e)?e:[e]);t4[n]||(t4[n]=new WeakMap);var a=t4[n],o=[],s=new Set,c=new Set(i),l=function(e){e&&!s.has(e)&&(s.add(e),l(e.parentNode))};i.forEach(l);var u=function(e){e&&!c.has(e)&&Array.prototype.forEach.call(e.children,function(e){if(s.has(e))u(e);else try{var t=e.getAttribute(r),i=t!==null&&t!==`false`,c=(E2.get(e)||0)+1,l=(a.get(e)||0)+1;E2.set(e,c),a.set(e,l),o.push(e),c===1&&i&&e4.set(e,!0),l===1&&e.setAttribute(n,`true`),i||e.setAttribute(r,`true`)}catch(t){console.error(`aria-hidden: cannot operate on `,e,t)}})};return u(t),s.clear(),n4++,function(){o.forEach(function(e){var t=E2.get(e)-1,i=a.get(e)-1;E2.set(e,t),a.set(e,i),t||(e4.has(e)||e.removeAttribute(r),e4.delete(e)),i||e.removeAttribute(n)}),--n4||(E2=new WeakMap,E2=new WeakMap,e4=new WeakMap,t4={})}},o4=function(e,t,n){n===void 0&&(n=`data-aria-hidden`);var r=Array.from(Array.isArray(e)?e:[e]),i=t||T2(e);return i?(r.push.apply(r,Array.from(i.querySelectorAll(`[aria-live], script`))),a4(r,i,n,`aria-hidden`)):function(){return null}}}));function c4(e){let t;function n(){t?.(),t=void 0}R(()=>Sy(e),async(e,r,i)=>{if(n(),!e)return;let a=!1;if(i(()=>{a=!0}),await Ei(),await Ei(),a)return;let o=!1;try{o=!!e?.closest(`[popover]:not(:popover-open)`)}catch{}o||(C2.hiding?.(),t=o4(e))},{flush:`sync`}),bl(n)}var l4=e((()=>{w2(),X(),e2(),s4()}));function u4(e,t=`reka`){if(e)return e;let n=r2({useId:void 0}),r=n.useId?n.useId():Ea();return t?`${t}-${r}`:r}var d4=e((()=>{a2(),X()}));function f4(e,t,n){let r=x4.get(e);r||x4.set(e,r={});let i=r[t];if(i)return i;if(i=r[t]={claims:new Map,types:new Set,id:vn()},n){let n=Object.getOwnPropertyDescriptor(e,t),r=n?.value,a=n?.get?()=>n.get.call(e):()=>r,{types:o,id:s}=i;Object.defineProperty(e,t,{configurable:!0,enumerable:!0,get(){let e=id(),t=a();return e&&o.has(e.type)?t:s.value||t},set:n?.set?t=>{n.set.call(e,t)}:e=>{r=e}})}return i}function p4(e){let t=e.claims.values().next().value;e.id.value!==t&&(e.id.value=t)}function m4(e){let t=e.attrs.id;return typeof t==`string`&&t?t:void 0}function h4(e){return e.provides}function g4(e,t){for(let n=e.parent;n;n=n.parent){let e=h4(n);if(!(n.parent&&e===h4(n.parent))&&Object.getOwnPropertySymbols(e).some(n=>e[n]===t))return n}}function _4(e,t){if(e){if(e.component)t(e.component),_4(e.component.subTree,t);else if(e.suspense)_4(e.suspense.activeBranch,t),_4(e.suspense.pendingBranch,t);else if(Array.isArray(e.children))for(let n of e.children)_4(n,t)}}function v4(e){let t=e.subTree?.el?.id;return t&&t!==e.subTree.props?.id?t:void 0}function y4(e,t,n,r,i,a){let o=!x4.get(t)?.[n],s=f4(t,n,r);s.types.add(e.type);let c=()=>{let t=i&&v4(e)||m4(e);t?s.claims.set(e,t):s.claims.delete(e),p4(s)};c(),o&&r&&function(e,t){let n=g4(e,t);n&&n.update&&(n.proxy?.$forceUpdate(),_4(n.subTree,t=>{t!==e&&!t.isUnmounted&&t.update&&t.proxy?.$forceUpdate()}))}(e,t);let l,u;if(i){let t=()=>{c();let t=e.subTree?.el;t!==u&&typeof MutationObserver<`u`&&(u=t??void 0,(l??=new MutationObserver(c)).disconnect(),t instanceof Element&&l.observe(t,{attributes:!0,attributeFilter:[`id`]}))};a?_l(t,e):t(),yl(t,e)}else vl(c,e);bl(()=>{l?.disconnect(),s.claims.delete(e),p4(s)},e)}function b4(e,t,n=!0){let r=id();if(!r)return;let i=!!r.props.asChild;m4(r)?y4(r,e,t,n,i,!0):i&&_l(()=>{v4(r)&&y4(r,e,t,n,!0,!1)})}var x4,S4=e((()=>{X(),x4=new WeakMap}));function C4(e,t){let n=F(e);return{state:n,dispatch:e=>{n.value=function(e){return t[n.value][e]??n.value}(e)}}}var w4=e((()=>{X()}));function T4(e,t){for(let n of t){let t=F(e[n]);Object.defineProperty(e,n,{enumerable:!0,get:()=>t.value,set:e=>{t.value=e}})}return e}function E4(e,t,n){let r=mo(),i=r.id;typeof i==`string`&&i?e.triggerId=i:!e.triggerId&&n&&(e.triggerId=n()),vl(()=>{r.id!==i&&typeof(i=r.id)==`string`&&i&&(e.triggerId=i)});let a=()=>{let n=t.value?.id;n&&n!==e.triggerId&&(e.triggerId=n)};_l(a),yl(a)}function e3(e,t){E4({get triggerId(){return e.contentId},set triggerId(t){e.contentId=t}},t),function(e,t){R(t,t=>{t?.id&&t.id!==e.contentId&&(e.contentId=t.id)},{flush:`post`})}(e,t)}function t3(e,t){var n=n3.get(e);let r=(n||(n=F(0),n3.set(e,n)),n),i=id(),a=!1,o=e=>{e!==a&&(a=e,r.value+=e?1:-1)},s=!1,c=()=>{let e=t.value;return!!e&&(s?e.isConnected:!!e.parentNode)},l,u,d=()=>{if((l??=new MutationObserver(()=>{c()?!s&&t.value.parentNode!==u&&d():(o(!1),s?l.disconnect():i.proxy?.$forceUpdate())})).disconnect(),s){a&&l.observe(t.value.getRootNode(),{childList:!0,subtree:!0});return}u=t.value?.parentNode;let e=i.vnode.el;for(let t of u?[u]:[e,e?.parentNode])t&&l.observe(t,{childList:!0})},f=()=>{o(c()),d()};gl(()=>{for(let e=i.parent;e&&!s;e=e.parent)s=!!e.isDeactivated;o(!s)}),_l(f),R(t,f,{flush:`post`}),function(e,t){ro(e,`a`,t)}(()=>{s=!1,f()}),function(e,t){ro(e,`da`,t)}(()=>{s=!0,f()}),bl(()=>{l?.disconnect(),o(!1)})}var n3,r3=e((()=>{X(),n3=new WeakMap}));w4(),X(),e2(),xy();function i3(e,t){let n=F(),r=F(`none`),i=F(e),a=e.value?`mounted`:`unmounted`,o,s=t.value?.ownerDocument.defaultView??Ey,{state:c,dispatch:l}=C4(a,{mounted:{UNMOUNT:`unmounted`,ANIMATION_OUT:`unmountSuspended`},unmountSuspended:{MOUNT:`mounted`,ANIMATION_END:`unmounted`},unmounted:{MOUNT:`mounted`}}),u=e=>{if(gy){let n=new CustomEvent(e,{bubbles:!1,cancelable:!1});t.value?.dispatchEvent(n)}},d=!1,f=()=>{u(`enter`),a3(t.value)===`none`&&u(`after-enter`)};R(e,async(e,i)=>{let a=i!==e;if(await Ei(),a){d=!1;let a=r.value,o=a3(t.value);e?(l(`MOUNT`),t.value?f():d=!0):o===`none`||o===`undefined`||n.value?.display===`none`?(l(`UNMOUNT`),u(`leave`),u(`after-leave`)):i&&a!==o?(l(`ANIMATION_OUT`),u(`leave`)):(l(`UNMOUNT`),u(`after-leave`))}},{immediate:!0});let p=e=>{if(e.target!==t.value)return;let n=a3(t.value),r=n.includes(CSS.escape(e.animationName)),a=c.value===`mounted`?`enter`:`leave`;if(r&&(u(`after-${a}`),l(`ANIMATION_END`),!i.value)){let e=t.value.style.animationFillMode;t.value.style.animationFillMode=`forwards`,o=s?.setTimeout(()=>{t.value?.style.animationFillMode===`forwards`&&(t.value.style.animationFillMode=e)})}n===`none`&&l(`ANIMATION_END`)},m=e=>{e.target===t.value&&(r.value=a3(t.value))},h=R(t,(e,t,r)=>{e?(n.value=getComputedStyle(e),e.addEventListener(`animationstart`,m),e.addEventListener(`animationcancel`,p),e.addEventListener(`animationend`,p),r(()=>{n.value=void 0,o!==void 0&&s?.clearTimeout(o),e.removeEventListener(`animationstart`,m),e.removeEventListener(`animationcancel`,p),e.removeEventListener(`animationend`,p)}),d&&(d=!1,f())):l(`ANIMATION_END`)},{immediate:!0}),g=R(c,e=>{r.value=e===`mounted`?a3(t.value):`none`});return xl(()=>{h(),g(),o!==void 0&&s?.clearTimeout(o)}),{isPresent:Y(()=>[`mounted`,`unmountSuspended`].includes(c.value))}}function a3(e){return e&&getComputedStyle(e).animationName||`none`}n2(),X(),e2();var o3=z({name:`Presence`,props:{present:{type:Boolean,required:!0},forceMount:{type:Boolean}},slots:{},setup(e,{slots:t,expose:n}){let{present:r,forceMount:i}=Sn(e),a=F(),{isPresent:o}=i3(r,a);n({present:o});let s=t.default({present:o.value});s=t2(s||[]);let c=id();if(s&&s?.length>1){let e=c?.parent?.type.name?`<${c.parent.type.name} />`:`component`;throw Error([`Detected an invalid children for \\`${e}\\` for  \\`Presence\\` component.`,``,\"Note: Presence works similarly to `v-if` directly, but it waits for animation/transition to finished before unmounting. So it expect only one direct child of valid VNode type.\",`You can apply a few solutions:`,[\"Provide a single child element so that `presence` directive attach correctly.\",`Ensure the first child is an actual element instead of a raw text node or comment node.`].map(e=>`  - ${e}`).join(`\n"
    "`)].join(`\n"
    "`))}return()=>i.value||r.value||o.value?fc(t.default({present:o.value})[0],{ref:e=>{let t=Sy(e);return t?(t?.hasAttribute===void 0||(t?.hasAttribute(`data-reka-popper-content-wrapper`)?a.value=t.firstElementChild:a.value=t),t):(a.value=void 0,t)}}):null}});function s3(e,t){if(!t.default)return null;let n=t2(t.default()),r=n.findIndex(e=>e.type!==xu);if(r===-1)return n;let i=n[r],a=i.props?tc(e,i.props):e;a!==e&&delete a.ref;let o=ws({...i,props:{}},a);o.props.disabled===!1&&sy(o.type)&&(o.props.disabled=void 0);let s=cy(o.type,o.props);return s&&(o.props[`aria-disabled`]=s),n.length===1?o:(n[r]=o,n)}var c3=e((()=>{uy(),n2(),X()}));function l3(e){return!!e&&typeof e==`object`&&(!!e.template||l3(e.extends)||Array.isArray(e.mixins)&&e.mixins.some(l3))}function u3(e){if(!e||typeof e!=`object`)return!1;let t=e;return typeof t.render==`function`||typeof t.ssrRender==`function`||typeof t.setup==`function`?!1:(t.__v_isVNode||t.__isTeleport||t.__isSuspense||t.__isKeepAlive||Object.hasOwn(t,`__v_raw`))&&!Object.values(t).some(e=>typeof e==`function`)?!0:l3(t)}var d3,f3,p3,m3,h3,g3=e((()=>{uy(),c3(),X(),d3=[`area`,`img`,`input`],f3=/^[a-z][\\w.-]*$/i,p3=/^(?:script|iframe|frame|frameset|object|embed|applet|base|link|meta|noscript)$/i,m3=/[_.]/,h3=z({name:`Primitive`,inheritAttrs:!1,props:{asChild:{type:Boolean,default:!1},as:{type:[String,Object],default:`div`}},setup(e){let{attrs:t,slots:n}=id(),r=P(e),i=r.asChild?`template`:r.as;return typeof i==`string`&&d3.includes(i)?()=>fc(i,t):i===`template`?()=>s3(t,n):()=>{var e,i;let a=(typeof(e=r.as)==`string`?(i=e,!f3.test(i)||p3.test(i)||!i.includes(`-`)&&m3.test(i)):u3(e))?`div`:r.as,o=cy(a,t);return fc(a,o?{...t,\"aria-disabled\":o}:t,{default:n.default})}}})}));oy(),w2(),r3(),X(),e2();var[_3,v3]=iy(`DialogRoot`),y3=z({inheritAttrs:!1,__name:`DialogRoot`,props:{open:{type:Boolean,required:!1,default:void 0},defaultOpen:{type:Boolean,required:!1,default:!1},modal:{type:Boolean,required:!1,default:!0},unmountOnHide:{type:Boolean,required:!1,default:!0}},emits:[`update:open`],setup(e,{emit:t}){let n=e,r=Ty(n,`open`,t,{defaultValue:n.defaultOpen,passive:n.open===void 0}),i=F(),a=F(),o=F(!1),{modal:s,unmountOnHide:c}=Sn(n),l=_3(null),u=F(0),d;if(l){let e=Symbol(`nestedDialog`);R([r,u],([t,n])=>l.onNestedOpenChange(e,n+ +!!t),{immediate:!0}),bl(()=>l.onNestedOpenChange(e,0))}return x2(`dialog`,v3(T4({open:r,modal:s,unmountOnHide:c,openModal:()=>{r.value=!0},onOpenChange:e=>{r.value=e},onOpenToggle:()=>{r.value=!r.value},contentId:``,titleId:``,descriptionId:``,triggerElement:i,contentElement:a,overlayPresent:o,nestedOpenDialogCount:u,onNestedOpenChange:(e,t)=>{d??=new Map,t>0?d.set(e,t):d.delete(e);let n=0;for(let e of d.values())n+=e;u.value=n}},[`contentId`])),n),(e,t)=>B(e.$slots,`default`,{open:I(r),close:()=>r.value=!1})}});X();var b3=`kept`,x3=e=>e.arg===b3,S3=e=>({...e,transition:null}),C3=e=>e.transition?.persisted?e:S3(e),w3={name:`show`,beforeMount(e,t,n,r){x3(t)&&pp.beforeMount(e,t,C3(n),r)},mounted(e,t,n,r){x3(t)&&pp.mounted(e,t,C3(n),r)},updated(e,t,n,r){let i=r.dirs?.some(e=>e.dir===w3&&x3(e))??!1;x3(t)?i?pp.updated(e,t,n,r):pp.beforeMount(e,t,S3(n),null):i&&pp.updated(e,{...t,value:!0},n,r)},beforeUnmount(e,t,n,r){x3(t)&&pp.beforeUnmount(e,t,n,r)},getSSRProps(e){return x3(e)&&!e.value?{style:{display:`none`}}:{}}};function T3(e){let t=e?.ownerDocument;if(!t)return!1;let n=p6.get(e);for(let e=n?.parent;e;e=e.parent)if(e.focusLeftAtUnmount!==void 0)return e.focusLeftAtUnmount;let r=t.activeElement;for(;r?.shadowRoot?.activeElement;)r=r.shadowRoot.activeElement;if(!r||r===t.body||r===t.documentElement)return!1;for(let t=r;t;t=t.parentElement??t.getRootNode().host??null){if(t===e)return!1;for(let e=p6.get(t);e;e=e.parent)if(e===n)return!1}return!0}function E3(e,t){let n=t;for(;n;){if(e.contains(n))return!0;n=n.getRootNode().host??null}return!1}function e6(e,{select:t=!1}={}){let n=dy();for(let r of e)if(l6(r,{select:t}),dy()!==n)return!0}function t6(e,t=n6(e)){return[s6(t,e),s6([...t].reverse(),e)]}function n6(e){let t=[],n=document.createTreeWalker(e,NodeFilter.SHOW_ELEMENT,{acceptNode:e=>{let t=e.tagName===`INPUT`&&e.type===`hidden`;return e.disabled||e.matches(`:disabled`)||e.hidden||t?NodeFilter.FILTER_SKIP:e.tabIndex>=0?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_SKIP}});for(;n.nextNode();)t.push(n.currentNode);return a6(t,e).sort((e,t)=>e.tabIndex===t.tabIndex?0:e.tabIndex===0?1:t.tabIndex===0?-1:e.tabIndex-t.tabIndex)}function r6(e){return e?.tagName===`INPUT`&&e.type===`radio`}function i6(e,t){return r6(e)&&r6(t)&&e.name!==``&&e.name===t.name&&e.form===t.form&&e.getRootNode()===t.getRootNode()}function a6(e,t){let n=e.filter(e=>r6(e)&&e.checked&&e.name!==``&&!c6(e,{upTo:t}));if(!n.length)return e;let r=dy();return e.filter(e=>!r6(e)||e===r||n.includes(e)||!n.some(t=>i6(t,e)))}function o6(e,t){let n=e.indexOf(t);n===-1&&(n=e.findIndex(e=>i6(e,t)));let r=r6(t)?[t]:[];return e.filter((e,t)=>!r6(e)||e.name===``?t>n:c6(e,{})||!e.checked&&r.some(t=>i6(t,e))?!1:(r.push(e),t>n))}function s6(e,t){for(let n of e)if(!c6(n,{upTo:t}))return n}function c6(e,{upTo:t}){if(getComputedStyle(e).visibility===`hidden`)return!0;for(;e;){if(t!==void 0&&e===t)return!1;if(getComputedStyle(e).display===`none`)return!0;e=e.parentElement}return!1}function l6(e,{select:t=!1}={}){if(e&&e.focus){let n=dy();e.focus({preventScroll:!0}),e!==n&&function(e){return e instanceof HTMLInputElement&&`select`in e}(e)&&t&&e.select()}}var u6,d6,f6,p6,m6=e((()=>{u6=`focusScope.autoFocusOnMount`,d6=`focusScope.autoFocusOnUnmount`,f6={bubbles:!1,cancelable:!0},p6=new WeakMap})),h6,g6=e((()=>{X(),h6=un({layersRoot:new Set,layersWithOutsidePointerEventsDisabled:new Set,branches:new Set})}));function _6(e){if(typeof e!=`object`||!e)return!1;let t=e.ownerDocument?.defaultView;return typeof Element<`u`&&e instanceof Element||!!t&&e instanceof t.Element}function v6(e,t){if(!_6(t))return!1;if(e.contains(t))return!0;let n=t.closest(`[data-dismissable-layer]`),r=e.dataset.dismissableLayer===``?e:e.querySelector(`[data-dismissable-layer]`);if(r?.hasAttribute(`data-editable-root`)&&n?.hasAttribute(`data-editable-root`)&&![...h6.layersRoot].some(n=>n.contains(t)&&!n.contains(e)))return!1;let i=Array.from(e.ownerDocument.querySelectorAll(`[data-dismissable-layer]`));return!!(n&&(r===n||i.indexOf(r)<i.indexOf(n)))}function y6(e,t,n=!0,r=()=>!0){let i=F(!1),a=F(()=>{}),o=new WeakMap,s=!1,c=[],l=()=>{};function u(){s=!1,l();let e=c;c=[],e.forEach(e=>e())}return pa(d=>{if(!gy||!bn(n))return;let f=t?.value?.ownerDocument??globalThis.document,p=()=>u(),m=e=>{s&&u(),o.set(e,r())},h=async n=>{let c=n.target;if(t?.value&&c){if(!(o.get(n)??r()))f.removeEventListener(`click`,a.value),i.value=!1;else if(v6(t.value,c))f.removeEventListener(`click`,a.value),i.value=!1;else{if(n.target&&!i.value){let t={originalEvent:n};function r(){fy(x6,e,t)}if(n.pointerType===`touch`){f.removeEventListener(`click`,a.value),a.value=()=>{r(),u()},f.addEventListener(`click`,a.value,{once:!0}),s=!0,l();let e,t=()=>{window.clearTimeout(e),e=window.setTimeout(u)};f.addEventListener(`click`,t,!0),l=()=>{window.clearTimeout(e),f.removeEventListener(`click`,t,!0),l=()=>{}}}else r()}else f.removeEventListener(`click`,a.value);i.value=!1}}},g=window.setTimeout(()=>{f.addEventListener(`pointerdown`,m,!0),f.addEventListener(`pointerdown`,h),f.addEventListener(`pointercancel`,p,!0)},0);d(()=>{window.clearTimeout(g),f.removeEventListener(`pointerdown`,m,!0),f.removeEventListener(`pointerdown`,h),f.removeEventListener(`pointercancel`,p,!0),f.removeEventListener(`click`,a.value),s=!1,c=[],l()})}),{onPointerDownCapture:()=>{bn(n)&&(i.value=!0)},runAfterTouchPress:function(e){s?c.push(e):e()}}}function b6(e,t,n=!0){let r=F(!1);return pa(i=>{if(!gy||!bn(n))return;let a=t?.value?.ownerDocument??globalThis.document,o=async n=>{if(!t?.value)return;await Ei(),await Ei();let i=n.target;t.value&&i&&!v6(t.value,i)&&n.target&&!r.value&&fy(S6,e,{originalEvent:n})};a.addEventListener(`focusin`,o),i(()=>a.removeEventListener(`focusin`,o))}),{onFocusCapture:()=>{bn(n)&&(r.value=!0)},onBlurCapture:()=>{bn(n)&&(r.value=!1)}}}var x6,S6,C6=e((()=>{g6(),X(),xy(),x6=`dismissableLayer.pointerDownOutside`,S6=`dismissableLayer.focusOutside`})),w6,T6=e((()=>{l2(),b2(),g3(),g6(),C6(),X(),e2(),w6=z({__name:`DismissableLayer`,props:{disableOutsidePointerEvents:{type:Boolean,required:!1,default:!1},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!1,default:!0},exiting:{type:Boolean,required:!1,default:!1}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`dismiss`],setup(e,{emit:t}){let r=e,i=t,a=Y(()=>r.present&&!r.exiting),{forwardRef:o,currentElement:s}=y2(),c=Y(()=>s.value?.ownerDocument??globalThis.document),l=Y(()=>h6.layersRoot),u=Y(()=>s.value?Array.from(l.value).indexOf(s.value):-1),d=Y(()=>h6.layersWithOutsidePointerEventsDisabled.size>0),f=Y(()=>{let e=Array.from(l.value),[t]=e.filter(e=>h6.layersWithOutsidePointerEventsDisabled.has(e)).slice(-1),n=e.indexOf(t);return u.value>=n}),p=y6(async e=>{let t=[...h6.branches].some(t=>t?.contains(e.target));a.value&&!t&&(i(`pointerDownOutside`,e),i(`interactOutside`,e),await Ei(),e.defaultPrevented||i(`dismiss`))},s,()=>a.value,()=>f.value),m=b6(e=>p.runAfterTouchPress(()=>{let t=[...h6.branches].some(t=>t?.contains(e.target));a.value&&!t&&(i(`focusOutside`,e),i(`interactOutside`,e),e.defaultPrevented||i(`dismiss`))}),s);return wy(`Escape`,e=>{a.value&&u.value===l.value.size-1&&(i(`escapeKeyDown`,e),e.defaultPrevented||i(`dismiss`))},{target:()=>c.value?.defaultView??globalThis.window}),R([s,()=>r.disableOutsidePointerEvents,()=>r.present],([e,t,n],r,i)=>{if(e&&n&&t){let t=e.ownerDocument;o2(t,e),h6.layersWithOutsidePointerEventsDisabled.add(e),i(()=>{h6.layersWithOutsidePointerEventsDisabled.delete(e),s2(t,e)})}},{immediate:!0}),R([s,a],([e,t],n,r)=>{e&&t&&(l.value.add(e),r(()=>{l.value.delete(e)}))},{immediate:!0}),pa(e=>{e(()=>{s.value&&(l.value.delete(s.value),h6.layersWithOutsidePointerEventsDisabled.delete(s.value))})}),(t,r)=>(V(),U(I(h3),{ref:I(o),\"as-child\":e.asChild,as:e.as,\"data-dismissable-layer\":``,style:n({pointerEvents:d.value?f.value?`auto`:`none`:void 0}),onFocusCapture:I(m).onFocusCapture,onBlurCapture:I(m).onBlurCapture,onPointerdownCapture:I(p).onPointerDownCapture},{default:L(()=>[B(t.$slots,`default`)]),_:3},8,[`as-child`,`as`,`style`,`onFocusCapture`,`onBlurCapture`,`onPointerdownCapture`]))}})}));function E6(){let e=tb();return{add(t){let n=e.value[0];t!==n&&n?.pause(),e.value=eb(e.value,t),e.value.unshift(t),t.resume()},remove(t){e.value=eb(e.value,t),e.value[0]?.resume()}}}function eb(e,t){let n=[...e],r=n.indexOf(t);return r!==-1&&n.splice(r,1),n}var tb,nb=e((()=>{X(),e2(),tb=function(e){let t=!1,n,r=nt(!0);return((...i)=>(t||=(n=r.run(()=>e(...i)),!0),n))}(()=>F([]))})),rb,ib,ab=e((()=>{b2(),g3(),m6(),nb(),X(),xy(),rb=Symbol(`FocusScopeNode`),ib=z({__name:`FocusScope`,props:{loop:{type:Boolean,required:!1,default:!1},trapped:{type:Boolean,required:!1,default:!1},present:{type:Boolean,required:!1,default:!0},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1}},emits:[`mountAutoFocus`,`unmountAutoFocus`],setup(e,{emit:t}){let n=e,r=t,{currentRef:i,currentElement:a}=y2(),o=F(null),s=E6(),c={parent:fa(rb,void 0)};da(rb,c),R(a,e=>{e&&p6.set(e,c)},{immediate:!0});let l=un({paused:!1,pause(){this.paused=!0},resume(){this.paused=!1,u()}});function u(){let e=a.value,t=o.value;if(!n.trapped||l.paused||!e||t===null)return;let r=dy();r&&E3(e,r)?o.value=r:e.contains(t)||l6(e)}pa(e=>{if(!gy)return;let t=a.value;if(!n.trapped)return;let r=t?.ownerDocument??document,i=t?t.getRootNode():r;function s(e){if(l.paused||!t)return;let n=e.target;t.contains(n)?o.value=n:l6(o.value,{select:!0})}function c(e){if(l.paused||!t)return;let n=e.relatedTarget;n!==null&&(t.contains(n)||l6(o.value,{select:!0}))}function d(e){if(l.paused||!t)return;let n=e.composedPath()[0];E3(t,n)||l6(o.value,{select:!0})}i.addEventListener(`focusin`,s),i.addEventListener(`focusout`,c),i!==r&&r.addEventListener(`focusin`,d);let f=new MutationObserver(function(e){e.some(e=>e.removedNodes.length>0)&&u()});t&&f.observe(t,{childList:!0,subtree:!0}),e(()=>{i.removeEventListener(`focusin`,s),i.removeEventListener(`focusout`,c),i!==r&&r.removeEventListener(`focusin`,d),f.disconnect()})});function d(e,t){let n=new CustomEvent(u6,f6),i=e=>r(`mountAutoFocus`,e);e.addEventListener(u6,i),e.dispatchEvent(n),e.removeEventListener(u6,i),n.defaultPrevented||(e6(n6(e),{select:!0}),dy()===t&&l6(e))}pa(async e=>{let t=a.value,i=!1;if(e(()=>{i=!0}),await Ei(),!t||i)return;n.present!==!1&&s.add(l);let o=dy();!t.contains(o)&&n.present!==!1&&d(t,o),e(()=>{let e=new CustomEvent(d6,f6),n=e=>{r(`unmountAutoFocus`,e)};t.addEventListener(d6,n),c.focusLeftAtUnmount=T3(t),t.dispatchEvent(e),t.setAttribute(`data-focus-scope-unmounting`,``),setTimeout(()=>{!e.defaultPrevented&&!T3(t)&&l6(o??document.body,{select:!0}),t.removeEventListener(d6,n),s.remove(l),t.removeAttribute(`data-focus-scope-unmounting`),c.focusLeftAtUnmount=void 0},0)})}),R(()=>n.present,async(e,t)=>{if(!gy)return;if(e===!1&&t===!0){s.remove(l);return}if(e!==!0||t!==!1)return;s.add(l),await Ei();let n=a.value;if(!n)return;let r=dy();n.contains(r)||d(n,r)});function f(e){if(!n.loop&&!n.trapped||l.paused)return;let t=e.key===`Tab`&&!e.altKey&&!e.ctrlKey&&!e.metaKey,r=dy();if(t&&r){let t=e.currentTarget,i=n6(t),[a,o]=t6(t,i);a&&o?s6(o6(e.shiftKey?[...i].reverse():i,r),t)||(e.preventDefault(),n.loop&&l6(e.shiftKey?o:a,{select:!0})):r===t&&e.preventDefault()}}return(t,n)=>(V(),U(I(h3),{ref_key:`currentRef`,ref:i,tabindex:`-1`,\"as-child\":e.asChild,as:e.as,onKeydown:f},{default:L(()=>[B(t.$slots,`default`)]),_:3},8,[`as-child`,`as`]))}})})),ob=[`Enter`,` `],sb=[`ArrowDown`,`PageUp`,`Home`],cb=[`ArrowUp`,`PageDown`,`End`];[...sb,...cb],[...ob],[...ob];function lb(e){return e?`open`:`closed`}m6(),X();var ub=new WeakMap,db=new WeakSet;function fb(e,t){if(db.delete(e))return;let n=dy();n&&t&&E3(t,n)||ub.set(e,n&&n!==n.ownerDocument.body?n:null)}function pb(e){return ub.get(e)??void 0}function mb(e){return[pb(e),e.triggerElement.value].find(e=>e?.isConnected)}b2(),d4(),r3(),T6(),ab(),X(),xy();var hb=z({__name:`DialogContentImpl`,props:{forceMount:{type:Boolean,required:!1},trapFocus:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!1}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=t,i=_3(),{forwardRef:a,currentElement:o}=y2();return e3(i,o),t3(i,o),i.titleId||=u4(void 0,`reka-dialog-title`),i.descriptionId||=u4(void 0,`reka-dialog-description`),_l(()=>{i.contentElement=o}),R(i.open,e=>{e&&gy&&fb(i,o.value)},{immediate:!0,flush:`sync`}),xl(()=>{i.contentElement===o&&(i.contentElement=vn())}),(t,o)=>(V(),U(I(ib),{\"as-child\":``,loop:``,trapped:n.trapFocus,present:n.present,onMountAutoFocus:o[5]||=e=>r(`openAutoFocus`,e),onUnmountAutoFocus:o[6]||=e=>r(`closeAutoFocus`,e)},{default:L(()=>[J(I(w6),tc({id:I(i).contentId,ref:I(a),as:e.as,\"as-child\":e.asChild,present:I(i).open.value&&n.present,\"disable-outside-pointer-events\":e.disableOutsidePointerEvents,role:`dialog`,\"aria-describedby\":I(i).descriptionId,\"aria-labelledby\":I(i).titleId,\"data-state\":I(lb)(I(i).open.value),\"data-nested-dialog-open\":I(i).nestedOpenDialogCount.value>0?``:void 0,style:{\"--nested-dialogs\":I(i).nestedOpenDialogCount.value}},t.$attrs,{onDismiss:o[0]||=e=>I(i).onOpenChange(!1),onEscapeKeyDown:o[1]||=e=>r(`escapeKeyDown`,e),onFocusOutside:o[2]||=e=>r(`focusOutside`,e),onInteractOutside:o[3]||=e=>r(`interactOutside`,e),onPointerDownOutside:o[4]||=e=>r(`pointerDownOutside`,e)}),{default:L(()=>[B(t.$slots,`default`)]),_:3},16,[`id`,`as`,`as-child`,`present`,`disable-outside-pointer-events`,`aria-describedby`,`aria-labelledby`,`data-state`,`data-nested-dialog-open`,`style`])]),_:3},8,[`trapped`,`present`]))}});m2(),g2(),b2(),l4(),m6(),X();var gb=z({__name:`DialogContentModal`,props:{forceMount:{type:Boolean,required:!1},trapFocus:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1,default:!0},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!0}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=t,i=_3(),a=u2(!1);R([()=>n.present,i.overlayPresent,i.open],([e,t,n])=>{e?t?a.value=!0:n&&(a.value=!1):a.value=!1},{immediate:!0,flush:`post`});let o=h2(r),{forwardRef:s,currentElement:c}=y2();c4(Y(()=>i.open.value&&n.present?c.value:void 0));let l=Y(()=>{let{present:e,...t}=n;return t});return R(()=>n.present,(e,t)=>{!e&&t&&!T3(i.contentElement.value??null)&&mb(i)?.focus()}),(t,r)=>(V(),U(hb,tc({...l.value,...I(o)},{ref:I(s),present:e.present,\"trap-focus\":I(i).open.value,\"disable-outside-pointer-events\":n.disableOutsidePointerEvents,onCloseAutoFocus:r[0]||=e=>{e.defaultPrevented||(e.preventDefault(),I(T3)(e.target)||I(mb)(I(i))?.focus())},onPointerDownOutside:r[1]||=e=>{let t=e.detail.originalEvent,n=t.button===0&&t.ctrlKey===!0;(t.button===2||n)&&e.preventDefault()},onFocusOutside:r[2]||=e=>{e.preventDefault()}}),{default:L(()=>[B(t.$slots,`default`)]),_:3},16,[`present`,`trap-focus`,`disable-outside-pointer-events`]))}});g2(),b2(),m6(),X();var _b=z({__name:`DialogContentNonModal`,props:{forceMount:{type:Boolean,required:!1},trapFocus:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!0}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=h2(t);y2();let i=_3(),a=F(!1),o=F(!1),s=Y(()=>{let{present:e,...t}=n;return t});return R(()=>n.present,(e,t)=>{!e&&t&&(!a.value&&!T3(i.contentElement.value??null)&&mb(i)?.focus(),a.value=!1,o.value=!1)}),(t,n)=>(V(),U(hb,tc({...s.value,...I(r)},{present:e.present,\"trap-focus\":!1,\"disable-outside-pointer-events\":!1,onCloseAutoFocus:n[0]||=e=>{e.defaultPrevented||(!a.value&&!I(T3)(e.target)&&I(mb)(I(i))?.focus(),e.preventDefault()),a.value=!1,o.value=!1},onInteractOutside:n[1]||=e=>{e.defaultPrevented||(a.value=!0,e.detail.originalEvent.type===`pointerdown`&&(o.value=!0));let t=e.target;[I(i).triggerElement.value,I(pb)(I(i))].some(e=>e?.contains(t))&&e.preventDefault(),e.detail.originalEvent.type===`focusin`&&o.value&&e.preventDefault()}}),{default:L(()=>[B(t.$slots,`default`)]),_:3},16,[`present`]))}});g2(),b2(),X();var vb=z({__name:`DialogContent`,props:{forceMount:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1,default:void 0},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=t,i=_3(),a=h2(r),{forwardRef:o}=y2(),s=Y(()=>n.forceMount||!i.unmountOnHide.value),c=Y(()=>!n.forceMount&&!i.unmountOnHide.value),l=Y(()=>c.value?`kept`:null),u=Y(()=>i.modal.value?gb:_b);return(e,t)=>(V(),U(I(o3),{present:I(i).open.value,\"force-mount\":s.value},{default:L(({present:t})=>[la((V(),U(oo(u.value),tc({ref:I(o),present:!s.value||t},{...n,...I(a),...e.$attrs}),{default:L(()=>[B(e.$slots,`default`)]),_:3},16,[`present`])),[[I(w3),!c.value||t,l.value]])]),_:3},8,[`present`,`force-mount`]))}});a2(),w2(),X(),e2();var yb=z({__name:`Teleport`,props:{to:{type:null,required:!1},disabled:{type:Boolean,required:!1},defer:{type:Boolean,required:!1},forceMount:{type:Boolean,required:!1}},setup(e){let t=e,n=r2({}),r=Y(()=>t.to??n.teleportTo?.value??`body`),i=function(){let e=vn(!1),t=id();return t&&_l(()=>{e.value=!0},t),e}();return x2(`portal`,t,t),(t,n)=>I(i)||e.forceMount?(V(),U(sl,{key:0,to:r.value,disabled:e.disabled,defer:e.defer},[B(t.$slots,`default`)],8,[`to`,`disabled`,`defer`])):K(`v-if`,!0)}});X();var bb=z({__name:`DialogPortal`,props:{to:{type:null,required:!1},disabled:{type:Boolean,required:!1},defer:{type:Boolean,required:!1},forceMount:{type:Boolean,required:!1}},setup(e){let t=e;return(e,n)=>(V(),U(I(yb),a(Cs(t)),{default:L(()=>[B(e.$slots,`default`)]),_:3},16))}});b2(),S4(),g3(),X();var xb=z({__name:`DialogTitle`,props:{asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1,default:`h2`}},setup(e){let t=e,n=_3();return b4(n,`titleId`),y2(),(e,r)=>(V(),U(I(h3),tc(t,{id:I(n).titleId}),{default:L(()=>[B(e.$slots,`default`)]),_:3},16,[`id`]))}});X(),m2();var Sb={class:`oui-dialog-header`},Cb={class:`oui-dialog-header-actions`},wb={key:0,class:`oui-dialog-footer`},Tb=z({inheritAttrs:!1,__name:`Dialog`,props:{visible:{type:Boolean},header:{},modal:{type:Boolean,default:!0},closable:{type:Boolean,default:!0},closeOnEscape:{type:Boolean,default:!0},dismissableMask:{type:Boolean},draggable:{type:Boolean},closeButtonProps:{},maskClass:{},contentClass:{},contentStyle:{},pt:{}},emits:[`update:visible`,`show`,`hide`,`after-hide`],setup(e,{emit:t}){let r=e,a=t,o=mo(),s=po(),c=Y(()=>{let{iconOnly:e=!r.closeButtonProps,...t}=r.closeButtonProps??{};return{severity:`secondary`,text:!0,rounded:!0,...t,class:Ev(`oui-dialog-close-button`,!!e&&`oui-btn-icon-only`,t.class)}}),l=u2(!1);R(()=>!!r.visible&&r.modal,e=>{l.value=e},{immediate:!0});let u=F(),d=F(null),f=()=>d.value?.$el??null,p=()=>{a(`update:visible`,!1),a(`hide`)};function m(e){e.preventDefault();let t=f();t&&(t.contains(document.activeElement)||([`.oui-dialog-footer`,`.oui-dialog-content`,`.oui-dialog-header`].map(e=>t.querySelector(`${e} [autofocus]:not(:disabled)`)).find(Boolean)??t.querySelector(`.oui-dialog-close-button`)??t).focus({preventScroll:!0}),a(`show`),function(e){let t=()=>{e.isConnected&&r.pt?.transition?.onAfterAppear?.(e)},n=e.getAnimations?.()??[];n.length?Promise.all(n.map(e=>e.finished)).then(t,()=>{}):t()}(t))}let h=!1;R(d,async e=>{e?h=!0:h&&(h=!1,await Ei(),a(`after-hide`))});function g(e){!r.closeOnEscape||!r.closable?e.preventDefault():a(`hide`)}function _(e){let t=e.detail.originalEvent;r.dismissableMask&&r.closable&&t.button===0&&!t.ctrlKey&&t.target===u.value||e.preventDefault()}let v=Y(()=>Ev(`oui-dialog`,o.class)),y=Y(()=>{let{class:e,...t}=o;return t});return(t,r)=>(V(),U(I(y3),{open:!!e.visible,modal:!1,\"onUpdate:open\":r[2]||=e=>{e||a(`update:visible`,!1)}},{default:L(()=>[J(I(bb),null,{default:L(()=>[e.visible?(V(),H(`div`,{key:0,ref_key:`mask`,ref:u,class:i(I(Ev)(`oui-dialog-mask`,!e.modal&&`oui-dialog-mask-clear`,e.maskClass)),\"data-oui-overlay\":`dialog`,onPointerdown:r[1]||=dm(()=>{},[`left`,`self`,`prevent`])},[J(I(vb),tc({ref_key:`content`,ref:d},y.value,{class:v.value,\"aria-describedby\":void 0,\"aria-modal\":e.modal?`true`:void 0,onOpenAutoFocus:m,onEscapeKeyDown:g,onPointerDownOutside:_,onFocusOutside:r[0]||=dm(()=>{},[`prevent`])}),{default:L(()=>[W(`div`,Sb,[B(t.$slots,`header`,{},()=>[J(I(xb),{as:`span`,class:`oui-dialog-title`},{default:L(()=>[G(N(e.header),1)]),_:1})]),I(s).header?(V(),U(I(xb),{key:0,as:`span`,class:`oui-sr`},{default:L(()=>[G(N(e.header),1)]),_:1})):K(``,!0),W(`div`,Cb,[e.closable?(V(),U(ny,tc({key:0,\"aria-label\":I(th)().aria.close},c.value,{onClick:p}),{default:L(()=>[B(t.$slots,`closeicon`,{},()=>[J(b_,{name:`times`})])]),_:3},16,[`aria-label`])):K(``,!0)])]),W(`div`,{class:i(I(Ev)(`oui-dialog-content`,e.contentClass)),style:n(e.contentStyle)},[B(t.$slots,`default`)],6),I(s).footer?(V(),H(`div`,wb,[B(t.$slots,`footer`)])):K(``,!0)]),_:3},16,[`class`,`aria-modal`])],34)):K(``,!0)]),_:3})]),_:3},8,[`open`]))}}),Eb={transition:{onAfterAppear(e){let t=e.ownerDocument;t.activeElement===t.body&&e.querySelector(`[autofocus]`)?.focus()}}};X();var e8=[`tabindex`,`autofocus`,`aria-busy`],t8=z({__name:`OuiConfirm`,props:{visible:{type:Boolean},title:{},confirmLabel:{},cancelLabel:{},danger:{type:Boolean},busy:{type:Boolean}},emits:[`update:visible`,`confirm`,`cancel`,`closed`],setup(e,{emit:t}){let n=e,r=t;function i(){!n.busy&&n.visible&&(r(`cancel`),r(`update:visible`,!1))}function a(e){e.isComposing||(e.preventDefault(),i())}let o=F();R(()=>n.busy,e=>{let t=o.value?.closest(`[role=\"dialog\"]`);n.visible&&t?.contains(document.activeElement)&&Ei(()=>{n.visible&&(document.activeElement===document.body||t.contains(document.activeElement))&&(e?o.value?.focus():(document.activeElement===o.value||document.activeElement===document.body)&&t.querySelector(`button[autofocus]`)?.focus())})});let s=null,c=null;R(()=>n.visible,e=>{e&&(s=document.activeElement instanceof HTMLElement&&document.activeElement!==document.body?document.activeElement:null,c=s?.closest(`[role=\"dialog\"]`)??null)});function l(){let e=s,t=c;s=null,c=null,document.activeElement===document.body&&e?.isConnected&&e.getClientRects().length&&e.focus(),e&&document.activeElement===e&&e.scrollIntoView({block:`nearest`,inline:`nearest`}),r(`closed`),document.activeElement===document.body&&t?.isConnected&&t.querySelector(`button:enabled, input:enabled, [tabindex=\"0\"]:not([aria-hidden])`)?.focus()}return(t,n)=>(V(),U(Tb,{visible:e.visible,modal:``,pt:I(Eb),header:e.title,closable:!e.busy,\"close-on-escape\":!1,onKeydown:pm(dm(a,[`stop`]),[`esc`]),\"data-dlg\":``,\"onUpdate:visible\":n[1]||=e=>e||i(),onAfterHide:l},{footer:L(()=>[J(ny,{label:e.cancelLabel,severity:`secondary`,autofocus:e.danger&&!e.busy,disabled:e.busy,\"data-dlg\":`cancel`,onClick:i},null,8,[`label`,`autofocus`,`disabled`]),J(ny,{label:e.confirmLabel,severity:e.danger?`danger`:void 0,autofocus:!e.danger&&!e.busy,loading:e.busy,\"data-dlg\":`confirm`,onClick:n[0]||=e=>r(`confirm`)},null,8,[`label`,`severity`,`autofocus`,`loading`])]),default:L(()=>[W(`div`,{ref_key:`body`,ref:o,class:`oui-confirm-body`,tabindex:e.busy?0:void 0,autofocus:e.busy||void 0,\"aria-busy\":e.busy||void 0},[B(t.$slots,`default`)],8,e8)]),_:3},8,[`visible`,`pt`,`header`,`closable`,`onKeydown`]))}});X(),X(),X(),Tm.en.dashboard,X(),X();var n8=[`data-compact`,`data-stale`],r8=[`data-thumb`],i8={key:0,class:`oui-job-thumb`},a8={class:`oui-job-id`},o8={key:0,class:`oui-job-status`},s8=[`title`],c8={key:0},l8=[`title`],u8={class:`oui-job-progress`},d8={class:`oui-job-figure oui-num`},f8={key:2,\"aria-hidden\":`true`},p8=[`aria-label`,`aria-valuenow`,`aria-valuetext`,`data-indeterminate`],m8={key:1,class:`oui-job-stats`},h8={key:2,class:`oui-job-actions`},g8=z({__name:`OuiJob`,props:{name:{},progress:{},progressLabel:{},count:{},detail:{},progressText:{},detailTitle:{},compact:{type:Boolean},hero:{type:Boolean},stale:{type:Boolean}},setup(e){let t=e,r=Y(()=>typeof t.progress==`number`&&Number.isFinite(t.progress)),i=Y(()=>r.value?Math.max(0,Math.min(100,t.progress)):0),a=Y(()=>t.name.match(/[^_\\-. ]*[_\\-. ]*/g)?.filter(Boolean)??[t.name]);return(t,o)=>(V(),H(`div`,{class:`oui-job`,\"data-compact\":e.compact||void 0,\"data-stale\":e.stale||void 0},[W(`div`,{class:`oui-job-block`,\"data-thumb\":t.$slots.thumb?!0:void 0},[t.$slots.thumb?(V(),H(`div`,i8,[B(t.$slots,`thumb`)])):K(``,!0),W(`div`,a8,[t.$slots.status?(V(),H(`div`,o8,[B(t.$slots,`status`)])):K(``,!0),W(`p`,{class:`oui-job-name`,title:e.name},[(V(!0),H(q,null,lo(a.value,(e,t)=>(V(),H(q,{key:t},[t?(V(),H(`wbr`,c8)):K(``,!0),G(N(e),1)],64))),128))],8,s8),e.detail?(V(),H(`p`,{key:1,class:`oui-job-detail oui-num oui-truncate`,title:e.detailTitle??e.detail},N(e.detail),9,l8)):K(``,!0)]),W(`div`,u8,[W(`div`,d8,[e.count?(V(),H(q,{key:0},[G(N(e.count),1)],64)):r.value?(V(),H(q,{key:1},[G(N(Math.round(i.value)),1),o[0]||=W(`span`,null,`%`,-1)],64)):(V(),H(`span`,f8,`—`))]),W(`div`,{class:`oui-job-bar`,role:`progressbar`,\"aria-label\":e.progressLabel??e.name,\"aria-valuemin\":`0`,\"aria-valuemax\":`100`,\"aria-valuenow\":r.value?Math.round(i.value):void 0,\"aria-valuetext\":e.progressText,\"data-indeterminate\":!r.value||void 0},[W(`span`,{style:n(r.value?{width:i.value+`%`}:void 0)},null,4)],8,p8)]),t.$slots.default?(V(),H(`div`,m8,[B(t.$slots,`default`)])):K(``,!0),t.$slots.actions?(V(),H(`div`,h8,[B(t.$slots,`actions`)])):K(``,!0)],8,r8)],8,n8))}});X(),X();var _8=[`data-state`,`data-variant`],v8={key:1,class:`oui-status-dot`,\"aria-hidden\":`true`},y8={class:`oui-status-label`},b8=z({__name:`OuiStatus`,props:{state:{},label:{},variant:{}},setup(e){let t={warn:fg,error:ig,offline:ug,stale:ng,pending:ng};return(n,r)=>(V(),H(`span`,{class:`oui-status`,\"data-state\":e.state,\"data-variant\":e.variant??`badge`},[t[e.state]?(V(),U(uh,{key:0,icon:t[e.state],size:13},null,8,[`icon`])):(V(),H(`span`,v8)),W(`span`,y8,[B(n.$slots,`default`,{},()=>[G(N(e.label),1)])])],8,_8))}});X(),X(),X(),X(),X(),X();var x8=[`onKeydown`],S8=[`aria-label`,`aria-describedby`,`aria-expanded`],C8=[`id`],w8=8,T8=4,E8=z({__name:`OuiHint`,props:{label:{},text:{},id:{},end:{type:Boolean}},setup(e){let t=e,r=F(!1),i=Ea(),a=Y(()=>t.id??i),o=F(),s=F(),c=F();function l(){let e=o.value?.getBoundingClientRect(),n=s.value;if(!e||!n)return;let r=document.documentElement.clientWidth,i=document.documentElement.clientHeight,a=n.offsetWidth,l=n.offsetHeight,u=Math.max(w8,Math.min(t.end?e.right+w8-a:e.left-w8,r-w8-a)),d=e.bottom+T8+l<=i-w8||e.top-T8-l<w8;c.value={left:u-e.left+`px`,top:(d?e.height+T8:-(l+T8))+`px`}}async function u(){r.value||(r.value=!0,await Ei(),l())}function d(){r.value=!1}function f(){o.value?.querySelector(`:focus-visible`)||d()}return(t,i)=>(V(),H(`span`,{ref_key:`root`,ref:o,class:`oui-hint`,onMouseenter:u,onMouseleave:f,onFocusin:u,onFocusout:d,onKeydown:pm(dm(d,[`stop`]),[`esc`])},[W(`button`,{type:`button`,class:`oui-hint-btn`,\"aria-label\":e.label,\"aria-describedby\":a.value,\"aria-expanded\":r.value,onClick:u},[J(uh,{icon:I(cg),size:14},null,8,[`icon`])],8,S8),la(W(`span`,{id:a.value,ref_key:`bubble`,ref:s,class:`oui-hint-bubble`,role:`tooltip`,style:n(c.value)},[B(t.$slots,`default`,{},()=>[G(N(e.text),1)])],12,C8),[[pp,r.value]])],40,x8))}});X();var ex=[`data-flush`,`data-fill`],tx={key:0,class:`oui-panel-head`},nx={key:1,class:`oui-panel-title`},rx={key:3,class:`oui-panel-meta oui-meta`},ix={key:4,class:`oui-panel-actions`},ax={class:`oui-panel-body`},ox={key:1,class:`oui-panel-foot`},sx=z({__name:`OuiPanel`,props:{title:{},icon:{},tone:{},meta:{},hint:{},hintLabel:{},hintId:{},flush:{type:Boolean},fill:{type:Boolean}},setup(e){return(t,n)=>(V(),H(`section`,{class:`oui-panel`,\"data-flush\":e.flush||void 0,\"data-fill\":e.fill||void 0},[e.title||t.$slots.title||t.$slots.actions?(V(),H(`header`,tx,[e.icon?(V(),U(uh,{key:0,icon:e.icon,size:16,tone:e.tone??`neutral`,class:`oui-panel-icon`},null,8,[`icon`,`tone`])):K(``,!0),e.title||t.$slots.title?(V(),H(`h2`,nx,[B(t.$slots,`title`,{},()=>[G(N(e.title),1)])])):K(``,!0),e.hint||t.$slots.hint?(V(),U(E8,{key:2,id:e.hintId,label:e.hintLabel??e.title??``},{default:L(()=>[B(t.$slots,`hint`,{},()=>[G(N(e.hint),1)])]),_:3},8,[`id`,`label`])):K(``,!0),e.meta||t.$slots.meta?(V(),H(`span`,rx,[B(t.$slots,`meta`,{},()=>[G(N(e.meta),1)])])):K(``,!0),t.$slots.actions?(V(),H(`div`,ix,[B(t.$slots,`actions`)])):K(``,!0)])):K(``,!0),W(`div`,ax,[B(t.$slots,`default`)]),t.$slots.footer?(V(),H(`footer`,ox,[B(t.$slots,`footer`)])):K(``,!0)],8,ex))}});X(),X(),X(),X(),X(),X(),X(),X(),X();var cx=[`data-status`,`data-optional`],lx={class:`oui-req-id`},ux={class:`oui-req-name`},dx={key:0,class:`oui-meta`},fx={key:1,class:`oui-meta oui-req-detail`},px={key:2,class:`oui-req-install`},mx={key:0},hx={key:2,class:`oui-req-url`},gx={class:`oui-req-side`},_x=[`disabled`],vx=Symbol(`oui-req-list`),yx=z({__name:`OuiRequirement`,props:{name:{},why:{},status:{},statusLabel:{},detail:{},installText:{},installUrl:{},installLabel:{},checkLabel:{},hideCheck:{type:Boolean},checking:{type:Boolean},disabled:{type:Boolean},optional:{type:Boolean}},emits:[`check`,`open`],setup(e,{emit:t}){let n=fa(vx,void 0),r=t,i={found:`ok`,missing:`warn`,checking:`busy`,unknown:`idle`},a=!!id()?.vnode.props?.onOpen;return(t,o)=>(V(),H(`div`,{class:`oui-req`,\"data-status\":e.status,\"data-optional\":e.optional||void 0},[W(`div`,lx,[W(`p`,ux,N(e.name),1),e.why?(V(),H(`p`,dx,N(e.why),1)):K(``,!0),e.detail?(V(),H(`p`,fx,N(e.detail),1)):K(``,!0),e.status===`missing`&&(e.installText||e.installUrl)?(V(),H(`p`,px,[e.installText?(V(),H(`span`,mx,N(e.installText),1)):K(``,!0),e.installUrl&&a?(V(),H(`button`,{key:1,type:`button`,class:`oui-req-link`,onClick:o[0]||=t=>r(`open`,e.installUrl)},[J(uh,{icon:I(lg),size:13},null,8,[`icon`]),G(N(e.installLabel??e.installUrl),1)])):e.installUrl?(V(),H(`span`,hx,N(e.installUrl),1)):K(``,!0)])):K(``,!0)]),W(`div`,gx,[J(b8,{state:e.optional&&e.status===`missing`?`idle`:i[e.status]},{default:L(()=>[G(N(e.statusLabel),1)]),_:1},8,[`state`]),e.checkLabel&&!e.hideCheck&&!I(n)?(V(),H(`button`,{key:0,type:`button`,class:`oui-req-check`,disabled:e.disabled||e.checking||e.status===`checking`,onClick:o[1]||=e=>r(`check`)},[J(uh,{icon:I(dg),size:14},null,8,[`icon`]),W(`span`,null,N(e.checkLabel),1)],8,_x)):K(``,!0)])],8,cx))}});X();var bx={class:`oui-reqs`},xx={class:`oui-reqs-rows`},Sx={class:`oui-reqs-foot`},Cx=[`disabled`],wx=z({__name:`OuiRequirementList`,props:{checkLabel:{},checking:{type:Boolean},disabled:{type:Boolean}},emits:[`check`],setup(e,{emit:t}){let n=t;return da(vx,!0),(t,r)=>(V(),H(`div`,bx,[W(`div`,xx,[B(t.$slots,`default`)]),W(`div`,Sx,[W(`button`,{type:`button`,class:`oui-req-check`,disabled:e.disabled||e.checking,\"data-test\":`req-check`,onClick:r[0]||=e=>n(`check`)},[J(uh,{icon:I(dg),size:14},null,8,[`icon`]),W(`span`,null,N(e.checkLabel),1)],8,Cx)])]))}});X(),X(),X();var Tx=[`aria-labelledby`,`data-failed`,`data-bare`],Ex=[`id`],e5={class:`oui-saved-head`},t5=[`id`,`title`],n5={key:0,class:`oui-meta oui-saved-meta`},r5={class:`oui-saved-actions`},i5={key:1,class:`oui-saved-status`,role:`status`},a5={key:1,class:`oui-meta`},o5={key:2,class:`oui-saved-where`},s5={key:0,class:`oui-meta`},c5={key:3,class:`oui-saved-notes`},l5=z({__name:`OuiSavedCopy`,props:{title:{},labels:{},meta:{},file:{},path:{},failed:{type:Boolean},status:{},statusState:{},opening:{type:Boolean},disabled:{type:Boolean},asked:{type:Boolean},bare:{type:Boolean},openId:{}},emits:[`open`,`copied`],setup(e,{emit:t}){let n=e,r=t,i=Ea(),a=F(),o=F(!1),s=F(!1),c;async function l(){if(!n.path)return;let e=await wh(n.path);e||=(o.value=!0,await Ei(),await wh(n.path,a.value)),s.value=e,clearTimeout(c),c=setTimeout(()=>{s.value=!1},2e3),r(`copied`,e)}return bl(()=>clearTimeout(c)),(t,n)=>(V(),H(`section`,{class:`oui-saved`,\"aria-labelledby\":I(i),\"data-failed\":e.failed||void 0,\"data-bare\":e.bare||void 0},[e.labels.heading?(V(),H(`p`,{key:0,id:I(i),class:`oui-label`},N(e.labels.heading),9,Ex)):K(``,!0),W(`div`,e5,[W(`p`,{id:e.labels.heading?void 0:I(i),class:`oui-saved-title`,title:e.file??e.title},N(e.title),9,t5),e.meta?(V(),H(`span`,n5,N(e.meta),1)):K(``,!0)]),W(`div`,r5,[J(ny,{id:e.openId,label:e.labels.open,severity:e.asked?`secondary`:void 0,loading:e.opening,disabled:e.disabled,\"data-test\":`saved-open`,onClick:n[0]||=e=>r(`open`)},{icon:L(()=>[J(uh,{icon:I(ag),size:14},null,8,[`icon`])]),_:1},8,[`id`,`label`,`severity`,`loading`,`disabled`]),e.path&&e.labels.copyPath?(V(),U(ny,{key:0,label:s.value&&e.labels.copied?e.labels.copied:e.labels.copyPath,severity:`secondary`,text:``,size:`small`,\"data-test\":`saved-copy`,onClick:l},{icon:L(()=>[J(uh,{icon:s.value?I(eg):I(rg),size:14},null,8,[`icon`])]),_:1},8,[`label`])):K(``,!0),B(t.$slots,`actions`)]),e.status||t.$slots.status?(V(),H(`p`,i5,[B(t.$slots,`status`,{},()=>[e.statusState?(V(),U(b8,{key:0,variant:`plain`,state:e.statusState},{default:L(()=>[G(N(e.status),1)]),_:1},8,[`state`])):(V(),H(`span`,a5,N(e.status),1))])])):K(``,!0),e.path&&(e.failed||o.value)?(V(),H(`div`,o5,[e.labels.path?(V(),H(`p`,s5,N(e.labels.path),1)):K(``,!0),W(`code`,{ref_key:`pathEl`,ref:a,class:`oui-saved-path oui-mono`,\"data-test\":`saved-path`},N(e.path),513)])):K(``,!0),t.$slots.default?(V(),H(`div`,c5,[B(t.$slots,`default`)])):K(``,!0)],8,Tx))}}),u5=e=>e.replace(/[.*+?^${}()|[\\]\\\\]/g,`\\\\$&`);function d5(e){let t={style:e.mode===`currency`?`currency`:`decimal`,currency:e.mode===`currency`?e.currency:void 0,useGrouping:e.useGrouping??!0},n={...t,minimumFractionDigits:e.minFractionDigits,maximumFractionDigits:e.maxFractionDigits??(e.minFractionDigits!==void 0&&e.minFractionDigits>3?e.minFractionDigits:void 0)},r=new Intl.NumberFormat(e.locale,n),i=r.resolvedOptions().maximumFractionDigits??3,a=new Intl.NumberFormat(e.locale,{...t,minimumFractionDigits:0,maximumFractionDigits:0}),o=new Intl.NumberFormat(e.locale,{useGrouping:!0,minimumFractionDigits:1}).formatToParts(-11111.1),s=o.find(e=>e.type===`decimal`)?.value??`.`,c=o.find(e=>e.type===`group`)?.value??`,`,l=o.find(e=>e.type===`minusSign`)?.value??`-`,u=e.prefix??``,d=e.suffix??``,f=e.mode===`currency`?r.formatToParts(1).filter(e=>e.type===`currency`||e.type===`literal`).map(e=>e.value):[];function p(e,t=!1){let n=e;if(!t){if(u&&n.startsWith(u)?n=n.slice(u.length):u&&(n=n.replace(RegExp(`^`+u5(u.trim())),``)),d){for(let e=d.length;e>0;e--)if(n.endsWith(d.slice(0,e))){n=n.slice(0,-e);break}n&&d.includes(n)&&!/\\d/.test(n)&&(n=``)}for(let e of f)e.trim()&&(n=n.split(e).join(``))}let r=``;for(let e of n)/\\d/.test(e)?r+=e:e===s?r+=`.`:(e===`-`||e===l)&&(r+=`-`);return r}function m(t){let n=t.startsWith(`-`)&&(e.min===void 0||e.min<0),[r,...a]=t.replace(/-/g,``).split(`.`),o=i>0&&a.length>0;return(n?`-`:``)+r+(o?`.`+a.join(``).slice(0,i):``)}function h(e){return e==null||!Number.isFinite(e)?``:u+r.format(e)+d}return{decimalSign:s,decimals:i>0,negative:e.min===void 0||e.min<0,canonical:p,tidy:m,typed:function(e,t){let n=e.startsWith(`-`),[i=``,o]=e.replace(`-`,``).split(`.`);if(i===``&&o===void 0)return n?{shown:u+l+d,value:null}:t?{shown:``,value:null}:{shown:h(0),value:0};let c=i.replace(/^0+(?=\\d)/,``)||`0`,f=a.formatToParts(Number(c)).filter(e=>e.type===`integer`||e.type===`group`).map(e=>e.value).join(``);o!==void 0&&(f+=s+o);let p=r.formatToParts(n?-1:1).map(e=>e.type===`integer`?f:e.type===`fraction`||e.type===`decimal`?``:e.value).join(``),m=Number((n?`-`:``)+c+(o?`.`+o:``));return{shown:u+p+d,value:Number.isFinite(m)?m:null}},display:h,parse:function(e){let t=m(p(e.trim().replace(new RegExp(u5(c),`g`),``)));if(!/\\d/.test(t))return null;let n=Number(t);return Number.isFinite(n)?n:null},caretAfter:function(e,t){let n=0,r=e.startsWith(u)?u.length:0,i=e.endsWith(d)?e.length-d.length:e.length;for(;r<i&&n<t;){let t=e[r++];(/\\d/.test(t)||t===s||t===l||t===`-`)&&n++}return r},plain:e=>String(e).replace(`.`,s),tooLong:e=>(e.split(`.`)[1]?.length??0)>i}}X();var f5=[`id`,`inputmode`,`placeholder`,`disabled`,`readonly`,`aria-valuenow`,`aria-valuemin`,`aria-valuemax`,`aria-invalid`,`data-invalid`],p5={key:0,class:`oui-inputnumber-buttons`},m5=[`disabled`,`onMousedown`],h5=z({inheritAttrs:!1,__name:`InputNumber`,props:{modelValue:{default:null},min:{},max:{},step:{default:1},minFractionDigits:{},maxFractionDigits:{},useGrouping:{type:Boolean,default:!0},locale:{},mode:{default:`decimal`},currency:{},prefix:{},suffix:{},allowEmpty:{type:Boolean,default:!0},showButtons:{type:Boolean},size:{},invalid:{type:Boolean},disabled:{type:Boolean},readonly:{type:Boolean},fluid:{type:Boolean},placeholder:{},inputId:{},inputClass:{},inputStyle:{},inputProps:{},ariaLabel:{},ariaLabelledby:{},pt:{}},emits:[`update:modelValue`,`input`,`blur`,`focus`],setup(e,{expose:t,emit:n}){let r=e,a=n,o=mo(),s=F(null),c=Y(()=>d5(r)),l=e=>e===null?r.allowEmpty?null:Math.max(0,r.min??0):r.min!==void 0&&r.min!==null&&e<r.min?r.min:r.max!==void 0&&r.max!==null&&e>r.max?r.max:e,u=F(r.modelValue??null),d=F(c.value.display(u.value));function f(e){u.value=e,d.value=c.value.display(e),s.value&&(s.value.value=d.value)}R(()=>r.modelValue,e=>f(e??null)),R(c,()=>f(u.value));function p(e,t,n){let i=c.value,{shown:o,value:l}=i.typed(t,r.allowEmpty);d.value=o;let f=s.value;f.value=o;let p=i.caretAfter(o,/\\d/.test(t)?n:o.length);f.setSelectionRange(p,p),function(e,t){Object.is(t,u.value)||(u.value=t,a(`input`,{originalEvent:e,value:t}))}(e,l)}let m=()=>r.disabled||r.readonly;function h(e,t,n){let i=s.value,a=c.value,o=i.value,l=i.selectionStart??o.length,u=i.selectionEnd??l,d=a.canonical(o.slice(0,l)),f=a.canonical(o.slice(u));l===u&&n===`back`&&(d=d.slice(0,-1)),l===u&&n===`forward`&&(f=f.slice(1));let m=a.canonical(t,!0);if(m===`.`||m===`-`&&!n){if(m===`.`&&(!a.decimals||r.readonly))return;if(m===`.`&&(d+f).includes(`.`)){let e=a.caretAfter(o,(d+f).indexOf(`.`)+1);i.setSelectionRange(e,e);return}if(m===`-`&&(!a.negative||d!==``||f.startsWith(`-`)))return}let h=a.tidy(d+m+f);m&&!n&&a.tooLong(d+m+f)||p(e,h,Math.max(0,d.length+m.length))}function g(e){if(m()||e.ctrlKey||e.metaKey||e.altKey||e.key===`Enter`||e.key.length!==1)return;e.preventDefault();let t=c.value;(/\\d/.test(e.key)||e.key===`-`||e.key===t.decimalSign)&&h(e,e.key)}function _(e){if(r.disabled||e.defaultPrevented)return;let t=e.key;if(t===`Enter`){b();return}if(t===`ArrowUp`||t===`ArrowDown`){e.preventDefault(),r.readonly||S(e,t===`ArrowUp`?1:-1);return}let n=t===`Home`?r.min:t===`End`?r.max:void 0;n!=null&&!r.readonly&&!e.shiftKey?(e.preventDefault(),C(e,n)):r.readonly||t!==`Backspace`&&t!==`Delete`||e.ctrlKey||e.metaKey||e.altKey||(e.preventDefault(),h(e,``,t===`Backspace`?`back`:`forward`))}function v(e){if(e.preventDefault(),m())return;let t=e.clipboardData?.getData(`text/plain`)??``,n=c.value.parse(t);n!==null&&h(e,c.value.plain(n))}function y(e){let t=e.target,n=c.value;if(m()){t.value=d.value;return}let r=t.selectionStart??t.value.length;p(e,n.tidy(n.canonical(t.value)),n.canonical(t.value.slice(0,r)).length)}function b(){let e=c.value,t=l(e.parse(s.value.value));f(t),a(`update:modelValue`,t)}function x(e){if(r.readonly)a(`blur`,{originalEvent:e,value:s.value.value});else{let t=s.value.value;a(`blur`,{originalEvent:e,value:t}),b()}}function S(e,t){if(m())return;let n=c.value.parse(s.value.value)??0,i=10**Math.max(w(n),w(r.step));C(e,l((Math.round(n*i)+Math.round(r.step*i)*t)/i))}function C(e,t){let n=!Object.is(t,u.value);f(t),a(`update:modelValue`,t),n&&a(`input`,{originalEvent:e,value:t})}let w=e=>(String(e).split(`.`)[1]??``).length,T;function ee(){clearTimeout(T),T=void 0}function E(e,t){if(m()||e.button!==0)return;e.preventDefault(),s.value?.focus();let n=r=>{T=setTimeout(()=>{S(e,t),n(40)},r)};S(e,t),ee(),n(500)}bl(ee),_l(()=>{s.value&&(s.value.value=d.value),Ei()});let D=Y(()=>Object.fromEntries(Object.entries(o).filter(([e])=>!e.startsWith(`aria-`)&&e!==`class`))),te=Y(()=>({...Object.fromEntries(Object.entries(o).filter(([e])=>e.startsWith(`aria-`))),...r.ariaLabel?{\"aria-label\":r.ariaLabel}:{},...r.ariaLabelledby?{\"aria-labelledby\":r.ariaLabelledby}:{},...r.inputProps,...r.pt?.pcInputText?.root})),O=Y(()=>Ev(`oui-inputnumber`,{\"oui-inputnumber-fluid\":r.fluid,\"oui-inputnumber-stacked\":r.showButtons,\"oui-inputnumber-sm\":r.size===`small`,\"oui-invalid\":r.invalid},o.class)),ne=Y(()=>Ev(`oui-input oui-inputnumber-input`,{\"oui-input-sm\":r.size===`small`,\"oui-input-fluid\":r.fluid,\"oui-invalid\":r.invalid},r.inputClass));return t({input:s}),(t,n)=>(V(),H(`span`,tc(D.value,{class:O.value}),[W(`input`,tc({id:e.inputId,ref_key:`field`,ref:s,type:`text`,role:`spinbutton`,autocomplete:`off`,inputmode:e.min!==void 0&&e.min>=0?c.value.decimals?`decimal`:`numeric`:`text`,class:ne.value,style:e.inputStyle,placeholder:e.placeholder,disabled:e.disabled,readonly:e.readonly,\"aria-valuenow\":u.value??void 0,\"aria-valuemin\":e.min,\"aria-valuemax\":e.max,\"aria-invalid\":e.invalid||void 0,\"data-invalid\":e.invalid||void 0},te.value,{onKeypress:g,onKeydown:_,onPaste:v,onInput:y,onFocus:n[0]||=e=>a(`focus`,e),onBlur:x}),null,16,f5),e.showButtons?(V(),H(`span`,p5,[(V(),H(q,null,lo([[1,`up`],[-1,`down`]],([t,n])=>W(`button`,{key:n,type:`button`,tabindex:`-1`,\"aria-hidden\":`true`,class:i([`oui-inputnumber-button`,`oui-inputnumber-`+n]),disabled:e.disabled,onMousedown:e=>E(e,t),onMouseup:ee,onMouseleave:ee},[J(b_,{name:t>0?`angleUp`:`angleDown`,size:e.size===`small`?12:14},null,8,[`name`,`size`])],42,m5)),64))])):K(``,!0)],16))}});X(),X(),X();var g5={info:5e3,success:5e3,warn:8e3,error:0},_5=un({list:[]}),v5=new Map,y5=new Map,b5=new Set,x5=1,S5=typeof document<`u`,C5=()=>!S5||document.visibilityState!==`hidden`&&(typeof document.hasFocus!=`function`||document.hasFocus()),w5=C5();function T5(e){let t=v5.get(e),n=y5.get(e);t&&n&&(clearTimeout(t),v5.delete(e),n.ms=Math.max(1e3,n.ms-(Date.now()-n.since)))}function E5(e){let t=y5.get(e);t&&!v5.has(e)&&!b5.has(e)&&w5&&(t.since=Date.now(),v5.set(e,setTimeout(()=>t7(e),t.ms)))}function e7(){let e=C5();if(e!==w5){w5=e;for(let e of[...y5.keys()])(w5?E5:T5)(e)}}S5&&typeof window<`u`&&(document.addEventListener(`visibilitychange`,e7),window.addEventListener(`focus`,e7),window.addEventListener(`blur`,e7),window.addEventListener(`pointerdown`,e7,!0),window.addEventListener(`keydown`,e7,!0));function t7(e){clearTimeout(v5.get(e)),v5.delete(e),y5.delete(e),b5.delete(e),_5.list=_5.list.filter(t=>t.id!==e)}function n7(e){b5.add(e),T5(e)}function r7(e){let t=e.tone??`info`,n=t===`error`?0:e.timeout??(e.action?Math.max(8e3,g5[t]):g5[t]),r=e.key?_5.list.find(t=>t.key===e.key):void 0;for(r&&t7(r.id);_5.list.length>=4;)t7((_5.list.find(e=>e.tone!==`error`&&!e.action)??_5.list[0]).id);let i=x5++;return _5.list=[..._5.list,{id:i,tone:t,title:e.title,body:e.body,action:e.action,key:e.key,timeout:n}],n>0&&(y5.set(i,{ms:n,since:Date.now()}),E5(i)),i}var i7=dn(_5);X(),X(),X(),X(),X(),X(),X();var a7=[`data-position`,`aria-label`],o7=[`data-toast-id`,`data-tone`,`data-toast-tone`,`role`,`aria-live`,`onMouseenter`,`onMouseleave`,`onFocusin`,`onFocusout`],s7={class:`oui-toast-text`},c7={key:0,class:`oui-toast-body`},l7=[`onClick`],u7=[`aria-label`,`title`,`onClick`],d7=z({__name:`OuiToastHost`,props:{closeLabel:{},label:{},position:{}},setup(e){let t=e,n={info:`info`,success:`success`,warn:`warn`,error:`danger`},r={info:cg,success:eg,warn:fg,error:ig},a=new Map;function o(e,t){let n=t.currentTarget;queueMicrotask(()=>{!n.matches(`:hover`)&&!n.contains(document.activeElement)&&function(e){b5.delete(e),E5(e)}(e)})}return R(()=>i7.list.map(e=>e.id),e=>{let t=document.activeElement instanceof HTMLElement?document.activeElement.closest(`[data-toast-id]`):null,n=Number(t?.dataset.toastId);if(t&&!e.includes(n)){let e=a.get(n),t=e?.isConnected?e:document.querySelector(`main, #app`);t&&!t.hasAttribute(`tabindex`)&&!t.matches(`a[href], button, input, select, textarea`)&&t.setAttribute(`tabindex`,`-1`),t?.focus({preventScroll:!0})}for(let t of a.keys())e.includes(t)||a.delete(t)},{flush:`sync`}),(e,s)=>(V(),H(`section`,{class:`oui-toasts`,\"data-position\":t.position??`bottom-right`,\"aria-label\":t.label??I(Em)().common.notifications},[J(cm,{name:`oui-toast`},{default:L(()=>[(V(!0),H(q,null,lo(I(i7).list,e=>(V(),H(`div`,{key:e.id,class:i([`oui-toast`,{\"oui-toast-compact\":e.action&&I(i7).list.length>=3}]),\"data-toast-id\":e.id,\"data-tone\":n[e.tone],\"data-toast-tone\":e.tone,role:e.tone===`error`?`alert`:`status`,\"aria-live\":e.tone===`error`?`assertive`:`polite`,\"aria-atomic\":`true`,onMouseenter:t=>I(n7)(e.id),onMouseleave:t=>o(e.id,t),onFocusin:t=>function(e,t){n7(e);let n=t.relatedTarget;n instanceof HTMLElement&&!t.currentTarget.contains(n)&&a.set(e,n)}(e.id,t),onFocusout:t=>o(e.id,t)},[J(uh,{icon:r[e.tone],size:14,tile:``,tone:n[e.tone]},null,8,[`icon`,`tone`]),W(`p`,s7,[W(`strong`,null,N(e.title),1),e.body?(V(),H(`span`,c7,N(` `+e.body),1)):K(``,!0)]),e.action?(V(),H(`button`,{key:0,type:`button`,class:`oui-toast-action`,onClick:t=>function(e,t){try{t()}finally{t7(e)}}(e.id,e.action.run)},N(e.action.label),9,l7)):K(``,!0),W(`button`,{type:`button`,class:`oui-toast-close`,\"aria-label\":t.closeLabel??I(Em)().common.close,title:t.closeLabel??I(Em)().common.close,onClick:t=>I(t7)(e.id)},[J(uh,{icon:I(pg),size:14},null,8,[`icon`])],8,u7)],42,o7))),128))]),_:1})],8,a7))}});X(),X();var f7=Symbol(`organizer`);function p7(){let e=fa(f7);if(!e)throw Error(`Organizer store is not provided`);return e}X();var m7={class:`oui-message-content`},h7={class:`oui-message-text`},g7=[`aria-label`],_7=z({__name:`Message`,props:{severity:{default:`info`},closable:{type:Boolean},size:{}},emits:[`close`],setup(e,{emit:t}){let n=e,r=t,a=F(!0);function o(e){a.value=!1,r(`close`,e)}return(t,r)=>a.value?(V(),H(`div`,{key:0,class:i([`oui-message`,`oui-message-${n.severity}`,{\"oui-message-sm\":e.size===`small`}]),role:`alert`,\"aria-live\":`assertive`,\"aria-atomic\":`true`},[W(`div`,m7,[B(t.$slots,`icon`),W(`div`,h7,[B(t.$slots,`default`)]),e.closable?(V(),H(`button`,{key:0,type:`button`,class:`oui-message-close`,\"aria-label\":I(th)().aria.close,onClick:o},[B(t.$slots,`closeicon`,{},()=>[J(b_,{name:`times`,size:13})])],8,g7)):K(``,!0)])],2)):K(``,!0)}});X();var v7=[`data-checked`,`data-disabled`],y7=[`id`,`name`,`checked`,`data-checked`,`disabled`,`aria-invalid`],b7=z({inheritAttrs:!1,__name:`RadioButton`,props:{modelValue:{},value:{},binary:{type:Boolean},name:{},inputId:{},invalid:{type:Boolean},disabled:{type:Boolean},readonly:{type:Boolean},size:{}},emits:[`update:modelValue`,`change`],setup(e,{emit:t}){let n=e,r=t,i=mo(),a=F(null),o=Y(()=>n.binary?!!n.modelValue:n.modelValue!==void 0&&ey(n.modelValue,n.value));async function s(e){n.readonly||(r(`update:modelValue`,n.binary?!0:n.value),r(`change`,e)),await Ei();let t=a.value?.name?document.querySelectorAll(`input.oui-radio-input[name=\"${CSS.escape(a.value.name)}\"]`):a.value?[a.value]:[];for(let e of t)e.checked=e.dataset.checked===`true`}let c=()=>{a.value&&(a.value.checked=o.value)};R(o,c,{flush:`post`}),_l(c);let l=Y(()=>Object.fromEntries(Object.entries(i).filter(([e])=>e===`style`||e===`title`||e.startsWith(`data-`)))),u=Y(()=>Object.fromEntries(Object.entries(i).filter(([e])=>!(e===`class`||e===`style`||e===`title`||e.startsWith(`data-`))))),d=Y(()=>Ev(`oui-radio`,{\"oui-invalid\":n.invalid,\"oui-disabled\":n.disabled},i.class));return(t,n)=>(V(),H(`span`,tc(l.value,{class:d.value,\"data-checked\":o.value||void 0,\"data-disabled\":e.disabled||void 0}),[W(`input`,tc(u.value,{id:e.inputId,ref_key:`input`,ref:a,type:`radio`,class:`oui-radio-input`,name:e.name,checked:o.value,\"data-checked\":o.value,disabled:e.disabled,\"aria-invalid\":e.invalid||void 0,onChange:s}),null,16,y7),n[0]||=W(`span`,{class:`oui-radio-box`,\"aria-hidden\":`true`},[W(`span`,{class:`oui-radio-dot`})],-1)],16,v7))}}),x7=e=>e>0?Math.max(.1,Math.round(e/1e5)/10):0,S7=new Intl.PluralRules(`pl-PL`),C7=(e,t,n,r)=>{let i=S7.select(e);return i===`one`?t:i===`few`?n:r},w7=new Intl.PluralRules(`ru-RU`),T7=(e,t,n,r)=>{let i=w7.select(e);return i===`one`?t:i===`many`?r:n},E7=(e,t,n)=>e===1?t:n,e9=new Map([[`pt`,`pt-BR`],[`es`,`es`],[`de`,`de`],[`zh`,`zh-CN`],[`pl`,`pl`],[`ru`,`ru`]]),t9=e=>e9.get((e||``).toLowerCase().split(/[-_]/)[0])??`en`,n9={en:`en-US`,\"pt-BR\":`pt-BR`,es:`es`,de:`de`,\"zh-CN\":`zh-CN`,pl:`pl-PL`,ru:`ru-RU`};function r9(e){if(e===`es`||e===`de`){let t=(typeof navigator<`u`?navigator.languages??[]:[]).find(t=>t.toLowerCase().startsWith(e+`-`));if(t&&Intl.NumberFormat.supportedLocalesOf(t).length)return t}return n9[e]}var i9=new Map;function a9(e){let t=i9.get(e);t||(t=new Intl.NumberFormat(r9(e),{maximumFractionDigits:2}),i9.set(e,t));let n=t;return e=>n.format(e)}var o9={en:function(e){return{title:`Organizer`,sub:`Shape-Aware Arrange: fits and fills the plate by each part's outline.`,spacingLabel:`Spacing between parts`,spacingHelp:`Gap kept between each part's top-down outline, the bed edge and excluded areas. When the plate prints one object at a time, Orca's extruder clearance can raise it; the result says so.`,goHelp:`Fits the plate's objects and adds nothing. The result is a new file; your project is not changed.`,fillHelp:`Arranges the originals, then takes turns adding copies of parts that fit, up to 300 copies. Parts that did not fit are listed separately.`,busyHint:`A run is in progress. Wait for it to finish, or cancel it, to change these.`,adv:`Advanced`,advMeta:`rotation, copies, edge margin`,help:`How it works`,result:`Result`,nothingYet:`Nothing arranged yet`,nothingYetText:`Arrange fits the plate's objects by their real outline. Fill then adds copies until nothing more fits. The result is a new file; your project is not changed.`,again:`New arrangement`,statusOffline:`No answer`,statusProblem:`No project`,statusReading:`Reading…`,rotationLabel:`Rotation`,optAuto:`Any angle`,optRight:`Keep angle or align to bed axes`,copiesLabel:`Most copies to add when filling`,copiesHelp:`Fill stops after this many copies, or sooner when the plate is full. Leave it empty to fill the plate (up to 300).`,copiesEmpty:`Until full`,marginLabel:`Bed edge margin`,marginHelp:`Extra room kept free along every bed edge, on top of the spacing, so a skirt or brim fits. 0 mm keeps the usual layout (up to 50 mm).`,optKeep:`Do not rotate`,rotationHelp:`Any angle tries orientations in 1° steps. Axis alignment keeps the current angle or uses 0°, 90°, 180° or 270° relative to the bed. Do not rotate keeps the current angle.`,cancel:`Cancel`,cancelPending:`Cancelling…`,open:`Open in OrcaSlicer`,openAgain:`Open again`,copy:`Copy path`,retry:`Try again`,retrying:`Trying…`,foot:`Brims, supports and skirts are not counted. Check the plate before printing.`,barLabel:`Progress`,loadingLabel:`Loading the project`,go:e=>`Arrange plate `+e.plate,fill:e=>`Fill plate `+e.plate,goNone:`Arrange current plate`,fillNone:`Fill current plate`,untitled:`untitled`,untitledProject:`Untitled project`,ref:e=>e.name+`, plate `+e.plate,sep:`: `,list:`, `,ctx:t=>t.name+` · plate `+t.plate+` selected`+(t.objects==null?``:` · `+e(t.objects)+` `+E7(t.objects,`object`,`objects`)+` in the project`),ctxProblem:`Could not read the project. Open a project in OrcaSlicer, then try again.`,reading:`Reading project…`,emptyProject:`No objects found in the project. Add parts to a plate first.`,starting:`Starting…`,spacingErr:`Enter a spacing of 0 mm or more.`,spacingPasteErr:`Paste a number in millimetres with up to three decimal places. The only optional unit is mm.`,stale:e=>`The run below is for `+e.ref+`, not the current selection.`,offline:`Organizer is not answering.`,offlineHelp:`Check that it is enabled under Plugins in OrcaSlicer. Retrying automatically.`,bridgeMissing:`Waiting for the OrcaSlicer connection. Open Organizer in OrcaSlicer. This panel will reconnect automatically.`,launchMissing:`The plugin did not confirm the start. Check saved copies before starting again.`,checkRun:`Check status`,phase:{read:`Reading the project…`,footprint:`Measuring part outlines`,place:`Placing parts`,patterns:`Trying repeating patterns`,fill:`Adding copies`},plateLabel:e=>`Plate `+e.plate,countShort:t=>e(t.i+1)+` of `+e(t.n),count:t=>t.n==null?e(t.count??0)+` `+E7(t.count??0,`copy`,`copies`)+` added`:e(t.i+1)+` of `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: cancelling…`,cancelled:e=>e.ref+`: cancelled. No arranged copy was saved or opened.`,cancelRemaining:e=>e.ref+`: cancelled. A temporary file remains at`,retryCleanup:`Retry file removal`,saving:e=>e.ref+`: saving the arranged copy…`,act:{arrange:`arrange`,fill:`fill`},failed:e=>e.ref+`: could not `+e.act+`.`,startFailed:e=>`Could not start: `+e.why,next:`Next: `,detailsLabel:`Technical details`,detailsCopy:`Copy`,detailsCopied:`Copied`,err:{bad_number:[`Spacing must be a number, 0 mm or more.`,`Enter a value such as 2 and try again.`],bad_step:[`The rotation step must be a number, 0° or more.`,`Use a step such as 15, or 0 to keep each part's orientation, and try again.`],bad_res:[`The grid size must be a number above 0 mm.`,`Use a grid size such as 0.5 and try again.`],bad_copies:t=>[`The number of copies must be a whole number from 1 to `+e(t.max)+`.`,`Enter a number of copies such as 10, or leave it empty to fill the plate, and try again.`],bad_rotation:[`Choose a rotation mode that keeps the angle, aligns to the bed axes or allows any angle.`,`Choose one of the three options.`],selection_changed:[`The selected project or plate changed.`,`Check the current selection and click again.`],no_model:[`The project file has no 3D model.`,`Save the project again in OrcaSlicer and retry.`],bad_unit:e=>[`The project uses `+e.unit+` as its unit; only millimetres can be arranged.`,`Convert the model to millimetres in OrcaSlicer, save it and retry.`],no_build:[`The project file has no build section.`,`Save the project again in OrcaSlicer and retry.`],bad_settings:e=>[e.whole?`The project file has a setting that is not a number.`:`The project has an invalid setting.`,`Save the project again in OrcaSlicer and retry.`],build_layout:[`The project file's layout cannot be edited safely.`,`Save the project again in OrcaSlicer (this rewrites the file) and retry.`],plate_missing:e=>[`Plate `+e.plate+` is not in the project's plate list.`,`Select an existing plate and retry.`],plate_gone:e=>[`Plate `+e.plate+` does not exist: the project has `+e.plates+` `+E7(e.plates,`plate`,`plates`)+`.`,`Select one of the existing plates and retry.`],plate_locked:e=>[`Plate `+e.plate+` is locked in OrcaSlicer.`,`Unlock the plate in OrcaSlicer, then try again.`],plate_empty:e=>[`Plate `+e.plate+` has no printable objects.`,`Select another plate, or add parts to this one.`],bed_small:t=>[`The bed is smaller than the `+e(t.res)+` mm grid used to place parts.`,`Check the printer's bed shape in OrcaSlicer.`],spacing_large:t=>[`A spacing of `+e(t.spacing)+` mm leaves no room on this bed.`,`Enter a spacing below `+e(t.limit)+` mm and try again.`],bad_margin:t=>[`The bed edge margin must be a number from 0 to `+e(t.max)+` mm.`,`Enter a margin such as 5, or 0 for none, and try again.`],margin_large:t=>[`A bed edge margin of `+e(t.margin)+` mm leaves no room on this bed.`,`Enter a margin below `+e(t.limit)+` mm, or a smaller spacing, and try again.`],clearance_large:t=>[`The plate prints by object, and the printer's extruder clearance radius of `+e(t.clearance)+` mm leaves no room on this bed.`,`Set the extruder clearance radius below `+e(t.limit)+` mm in the printer settings, or print layer by layer, and try again.`],missing_requirements:e=>[`Arrange and Fill need `+e.names+`, which could not be loaded.`,`Reinstall the plugin from Orca Cloud, restart OrcaSlicer and try again.`],unexpected:[`Something unexpected went wrong.`,`Try again. If it keeps happening, the details below help to diagnose it.`]},saveBusy:`Another window is using the copies folder. Run Arrange or Fill again when it finishes.`,saveFailed:e=>e.ref+`: could not save the arranged copy.\n"
    "Nothing was opened; earlier copies are unchanged.`,res:{placed:t=>`Placed `+e(t.placed)+` `+E7(t.placed,`object`,`objects`)+`.`,added:t=>`Filled the plate with `+e(t.added)+` extra `+E7(t.added,`copy`,`copies`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Stopped at the `+e(t.max)+`-copy limit.`,tower:`Kept an estimated prime tower area free, brim included. Its real size is only known after slicing: check it in Orca.`,clearance:t=>`Print sequence is By object: kept `+e(t.clearance)+` mm XY clearance between parts. Orca still checks height and print order.`,keep:`Rotation was off: every part kept its orientation.`,right:`Parts kept their angle or aligned to the bed axes.`,unplaced:e=>`Did not fit (moved above the plate): `+e.names},resWhat:{arrange:e=>`Plate `+e.plate+` arranged`,fill:e=>`Plate `+e.plate+` filled`},checkTitle:`Check before printing`,open_:{asked:`OrcaSlicer was asked to open this copy, in a new window unless single-instance mode is on.`,dirty:`If the copy did not open, save or discard your changes in OrcaSlicer, then open it by hand.`,later:`Finished while the panel was closed. The copy is not open yet.`,failed:`Could not open it automatically. Open the file by hand.`,none:`Could not find OrcaSlicer to open it. Open the file by hand.`},copied:`Path copied.`,close:`Close`,savedTitle:`Saved copies`,savedRecovery:`Recovery folder`,savedBusy:`Close other OrcaSlicer windows to check which copies can be moved.`,savedUnavailable:`Could not check saved copies. Check access to the plugin folder and try again.`,savedChanged:`The list of eligible copies changed. Review it and confirm again.`,savedMeta:t=>e(t.count)+` `+E7(t.count,`copy`,`copies`)+`, `+e(x7(t.bytes))+` MB`,savedText:t=>`You can move copies older than `+e(t.days)+` `+E7(t.days,`day`,`days`)+` to a recovery folder. The open project and the last successful copy stay here. Check for edits first.`,savedRemove:t=>`Move copies older than `+e(t.days)+` `+E7(t.days,`day`,`days`)+` (`+e(t.old)+`)`,savedNone:t=>`No copies older than `+e(t.days)+` `+E7(t.days,`day`,`days`)+` are eligible to move.`,savedConfirmTitle:`Move old copies?`,savedConfirmText:t=>`Move `+e(t.old)+` `+E7(t.old,`copy`,`copies`)+` older than `+e(t.days)+` `+E7(t.days,`day`,`days`)+` (`+e(x7(t.bytes))+` MB) to a recovery folder in plugin storage? To free up disk space, delete the files there manually.`,savedConfirm:`Move`,savedKeep:`Keep them`,savedRemoved:t=>`Moved `+e(t.count)+` `+E7(t.count,`copy`,`copies`)+` (`+e(x7(t.bytes))+` MB).`,savedFailed:t=>`Could not move `+e(t.failed)+` `+E7(t.failed,`copy`,`copies`)+`. Close any open copies and try again.`,savedNothing:`Nothing was moved.`,notifications:`Notifications`,copyFail:`Copy failed. Path selected. Press Ctrl+C (⌘C on Mac).`,req:`Requirements`,reqBlocked:e=>`Arrange and Fill are off: `+e.names+` could not be loaded. See Requirements below.`,reqMissing:`Not found`,reqWhy:`Needed to measure part outlines.`,reqFix:`OrcaSlicer installs it with the plugin. Reinstall the plugin from Orca Cloud so OrcaSlicer installs its packages again, then restart OrcaSlicer.`,reqCheck:`Check again`,reqChecking:`Checking…`}},\"pt-BR\":function(e){return{title:`Organizer`,sub:`Shape-Aware Arrange: encaixa e preenche a placa pelo contorno de cada peça.`,spacingLabel:`Espaçamento entre peças`,spacingHelp:`Folga mantida entre o contorno de cada peça visto de cima, a borda da mesa e as áreas excluídas. Se a placa imprime um objeto por vez, a folga da extrusora do Orca pode aumentá-la; o resultado avisa.`,goHelp:`Encaixa os objetos da placa e não adiciona nada. O resultado é um arquivo novo; o seu projeto não é alterado.`,fillHelp:`Arruma os originais e adiciona em rodízio até 300 cópias das peças que couberam. As peças que não couberam aparecem em uma lista separada.`,busyHint:`Uma execução está em andamento. Aguarde o fim, ou cancele, para alterar estes campos.`,adv:`Avançado`,advMeta:`rotação, cópias, margem da borda`,help:`Como funciona`,result:`Resultado`,nothingYet:`Nada arrumado ainda`,nothingYetText:`Arrumar encaixa os objetos da placa pelo contorno real. Preencher depois adiciona cópias até não caber mais nada. O resultado é um arquivo novo; o seu projeto não é alterado.`,again:`Nova arrumação`,statusOffline:`Sem resposta`,statusProblem:`Sem projeto`,statusReading:`Lendo…`,rotationLabel:`Rotação`,optAuto:`Qualquer ângulo`,optRight:`Manter o ângulo ou alinhar aos eixos da mesa`,copiesLabel:`Máximo de cópias ao preencher`,copiesHelp:`O preenchimento para depois deste número de cópias, ou antes, se a placa encher. Deixe vazio para preencher a placa (até 300).`,copiesEmpty:`Até encher`,marginLabel:`Margem da borda da mesa`,marginHelp:`Espaço extra mantido livre ao longo de cada borda da mesa, além do espaçamento, para caber um skirt ou brim. 0 mm mantém o arranjo usual (até 50 mm).`,optKeep:`Não girar`,rotationHelp:`Qualquer ângulo testa orientações de 1° em 1°. O alinhamento aos eixos mantém o ângulo atual ou usa 0°, 90°, 180° ou 270° em relação à mesa. Não girar mantém o ângulo atual.`,cancel:`Cancelar`,cancelPending:`Cancelando…`,open:`Abrir no OrcaSlicer`,openAgain:`Abrir de novo`,copy:`Copiar caminho`,retry:`Tentar novamente`,retrying:`Tentando…`,foot:`Brim, suportes e skirt não entram na conta. Confira a placa antes de imprimir.`,barLabel:`Progresso`,loadingLabel:`Carregando o projeto`,go:e=>`Arrumar placa `+e.plate,fill:e=>`Preencher placa `+e.plate,goNone:`Arrumar placa atual`,fillNone:`Preencher placa atual`,untitled:`sem título`,untitledProject:`Projeto sem título`,ref:e=>e.name+`, placa `+e.plate,sep:`: `,list:`, `,ctx:t=>t.name+` · placa `+t.plate+` selecionada`+(t.objects==null?``:` · `+e(t.objects)+` `+E7(t.objects,`objeto`,`objetos`)+` no projeto`),ctxProblem:`Não foi possível ler o projeto. Abra um projeto no OrcaSlicer e tente novamente.`,reading:`Lendo o projeto…`,emptyProject:`Nenhum objeto encontrado no projeto. Adicione peças a uma placa primeiro.`,starting:`Iniciando…`,spacingErr:`Informe um espaçamento de 0 mm ou mais.`,spacingPasteErr:`Cole um número em milímetros com até três casas decimais. A única unidade opcional é mm.`,stale:e=>`A execução abaixo é de `+e.ref+`, não da seleção atual.`,offline:`O Organizer não está respondendo.`,offlineHelp:`Confira se ele está ativado em Plugins no OrcaSlicer. Tentando de novo automaticamente.`,bridgeMissing:`Aguardando a conexão com o OrcaSlicer. Abra o Organizer no OrcaSlicer. O painel vai se reconectar automaticamente.`,launchMissing:`O plugin não confirmou o início. Confira as cópias salvas antes de iniciar de novo.`,checkRun:`Verificar andamento`,phase:{read:`Lendo o projeto…`,footprint:`Medindo o contorno das peças`,place:`Posicionando as peças`,patterns:`Testando padrões repetidos`,fill:`Adicionando cópias`},plateLabel:e=>`Placa `+e.plate,countShort:t=>e(t.i+1)+` de `+e(t.n),count:t=>t.n==null?e(t.count??0)+` `+E7(t.count??0,`cópia adicionada`,`cópias adicionadas`):e(t.i+1)+` de `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: cancelando…`,cancelled:e=>e.ref+`: cancelado. Nenhuma cópia arrumada foi salva ou aberta.`,cancelRemaining:e=>e.ref+`: cancelado. Ainda há um arquivo temporário em`,retryCleanup:`Tentar remover o arquivo de novo`,saving:e=>e.ref+`: salvando a cópia arrumada…`,act:{arrange:`arrumar`,fill:`preencher`},failed:e=>e.ref+`: não foi possível `+e.act+`.`,startFailed:e=>`Não foi possível iniciar: `+e.why,next:`Próximo passo: `,detailsLabel:`Detalhes técnicos`,detailsCopy:`Copiar`,detailsCopied:`Copiado`,err:{bad_number:[`O espaçamento deve ser um número de 0 mm ou mais.`,`Digite um valor como 2 e tente novamente.`],bad_step:[`O passo de rotação deve ser um número de 0° ou mais.`,`Use um passo como 15, ou 0 para manter a orientação de cada peça, e tente novamente.`],bad_res:[`O tamanho da grade deve ser um número acima de 0 mm.`,`Use um tamanho de grade como 0,5 e tente novamente.`],bad_copies:t=>[`O número de cópias deve ser um número inteiro de 1 a `+e(t.max)+`.`,`Digite um número de cópias como 10, ou deixe vazio para preencher a placa, e tente novamente.`],bad_rotation:[`A rotação pode manter o ângulo, alinhar aos eixos da mesa ou permitir qualquer ângulo.`,`Escolha uma das três opções.`],selection_changed:[`O projeto ou a placa selecionada mudou.`,`Confira a seleção atual e clique de novo.`],no_model:[`O arquivo do projeto não tem modelo 3D.`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],bad_unit:e=>[`O projeto usa `+e.unit+` como unidade; só é possível arrumar em milímetros.`,`Converta o modelo para milímetros no OrcaSlicer, salve e tente novamente.`],no_build:[`O arquivo do projeto não tem a seção de montagem (build).`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],bad_settings:e=>[e.whole?`O arquivo do projeto tem uma configuração que não é um número.`:`O projeto tem uma configuração inválida.`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],build_layout:[`A estrutura do arquivo do projeto não pode ser editada com segurança.`,`Salve o projeto de novo no OrcaSlicer (isso reescreve o arquivo) e tente novamente.`],plate_missing:e=>[`A placa `+e.plate+` não está na lista de placas do projeto.`,`Selecione uma placa existente e tente novamente.`],plate_gone:e=>[`A placa `+e.plate+` não existe: o projeto tem `+e.plates+` `+E7(e.plates,`placa`,`placas`)+`.`,`Selecione uma das placas existentes e tente novamente.`],plate_locked:e=>[`A placa `+e.plate+` está travada no OrcaSlicer.`,`Destrave a placa no OrcaSlicer e tente novamente.`],plate_empty:e=>[`A placa `+e.plate+` não tem objetos imprimíveis.`,`Selecione outra placa ou adicione peças a esta.`],bed_small:t=>[`A mesa é menor que a grade de `+e(t.res)+` mm usada para posicionar as peças.`,`Confira o formato da mesa da impressora no OrcaSlicer.`],spacing_large:t=>[`Um espaçamento de `+e(t.spacing)+` mm não deixa espaço nesta mesa.`,`Digite um espaçamento menor que `+e(t.limit)+` mm e tente novamente.`],bad_margin:t=>[`A margem da borda da mesa deve ser um número de 0 a `+e(t.max)+` mm.`,`Digite uma margem como 5, ou 0 para nenhuma, e tente novamente.`],margin_large:t=>[`Uma margem da borda de `+e(t.margin)+` mm não deixa espaço nesta mesa.`,`Digite uma margem menor que `+e(t.limit)+` mm, ou um espaçamento menor, e tente novamente.`],clearance_large:t=>[`A placa imprime um objeto por vez, e o raio de folga da extrusora da impressora, de `+e(t.clearance)+` mm, não deixa espaço nesta mesa.`,`Defina o raio de folga da extrusora abaixo de `+e(t.limit)+` mm nas configurações da impressora, ou imprima camada por camada, e tente novamente.`],missing_requirements:e=>[`Arrumar e Preencher precisam de `+e.names+`, que não puderam ser carregados.`,`Reinstale o plugin pelo Orca Cloud, reinicie o OrcaSlicer e tente novamente.`],unexpected:[`Algo inesperado deu errado.`,`Tente novamente. Se continuar, o detalhe técnico abaixo ajuda a diagnosticar.`]},saveBusy:`Outra janela está usando a pasta de cópias. Quando ela terminar, use Arrumar ou Preencher de novo.`,saveFailed:e=>e.ref+`: não foi possível salvar a cópia arrumada.\n"
    "Nada foi aberto; as cópias anteriores continuam intactas.`,res:{placed:t=>e(t.placed)+` `+E7(t.placed,`objeto posicionado`,`objetos posicionados`)+`.`,added:t=>`Placa preenchida com `+e(t.added)+` `+E7(t.added,`cópia extra`,`cópias extras`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Parou no limite de `+e(t.max)+` `+E7(t.max,`cópia`,`cópias`)+`.`,tower:`Área estimada da torre de limpeza (prime tower) mantida livre, brim incluído. O tamanho real só é conhecido depois do fatiamento: confira no Orca.`,clearance:t=>`A sequência de impressão é Por objeto: mantida folga XY de `+e(t.clearance)+` mm entre as peças. O Orca ainda confere altura e ordem de impressão.`,keep:`Rotação desligada: cada peça manteve a orientação.`,right:`As peças mantiveram o ângulo ou foram alinhadas aos eixos da mesa.`,unplaced:e=>`Não couberam (movidas para fora da placa): `+e.names},resWhat:{arrange:e=>`Placa `+e.plate+` arrumada`,fill:e=>`Placa `+e.plate+` preenchida`},checkTitle:`Confira antes de imprimir`,open_:{asked:`O OrcaSlicer recebeu o pedido para abrir esta cópia em uma nova janela, a menos que o modo de instância única esteja ativado.`,dirty:`Se a cópia não abriu, salve ou descarte as suas alterações no OrcaSlicer e depois abra-a manualmente.`,later:`Concluído com o painel fechado. A cópia ainda não foi aberta.`,failed:`Não foi possível abrir automaticamente. Abra o arquivo manualmente.`,none:`Não foi possível encontrar o OrcaSlicer para abrir a cópia. Abra o arquivo manualmente.`},copied:`Caminho copiado.`,close:`Fechar`,savedTitle:`Cópias salvas`,savedRecovery:`Pasta de recuperação`,savedBusy:`Feche as outras janelas do OrcaSlicer para verificar quais cópias podem ser movidas.`,savedUnavailable:`Não foi possível verificar as cópias salvas. Confira o acesso à pasta do plugin e tente de novo.`,savedChanged:`A lista de cópias disponíveis mudou. Confira a lista e confirme de novo.`,savedMeta:t=>e(t.count)+` `+E7(t.count,`cópia`,`cópias`)+`, `+e(x7(t.bytes))+` MB`,savedText:t=>`É possível mover cópias com mais de `+e(t.days)+` `+E7(t.days,`dia`,`dias`)+` para uma pasta de recuperação. O projeto aberto e a última cópia criada com sucesso ficam aqui. Confira se houve edições.`,savedRemove:t=>`Mover cópias com mais de `+e(t.days)+` `+E7(t.days,`dia`,`dias`)+` (`+e(t.old)+`)`,savedNone:t=>`Não há cópias com mais de `+e(t.days)+` `+E7(t.days,`dia`,`dias`)+` disponíveis para mover.`,savedConfirmTitle:`Mover cópias antigas?`,savedConfirmText:t=>`Mover `+e(t.old)+` `+E7(t.old,`cópia`,`cópias`)+` com mais de `+e(t.days)+` `+E7(t.days,`dia`,`dias`)+` (`+e(x7(t.bytes))+` MB) para uma pasta de recuperação no armazenamento do plugin? Para liberar espaço, exclua os arquivos dessa pasta manualmente.`,savedConfirm:`Mover`,savedKeep:`Manter`,savedRemoved:t=>e(t.count)+` `+E7(t.count,`cópia movida`,`cópias movidas`)+` (`+e(x7(t.bytes))+` MB).`,savedFailed:t=>`Não foi possível mover `+e(t.failed)+` `+E7(t.failed,`cópia`,`cópias`)+`. Feche as cópias abertas e tente de novo.`,savedNothing:`Nada foi movido.`,notifications:`Notificações`,copyFail:`Falha ao copiar. Caminho selecionado. Use Ctrl+C. No Mac, ⌘C.`,req:`Requisitos`,reqBlocked:e=>`Arrumar e Preencher estão desativados: `+e.names+` não puderam ser carregados. Veja Requisitos abaixo.`,reqMissing:`Não encontrado`,reqWhy:`Necessário para medir o contorno das peças.`,reqFix:`O OrcaSlicer instala junto com o plugin. Reinstale o plugin pelo Orca Cloud para o OrcaSlicer instalar os pacotes de novo e reinicie o OrcaSlicer.`,reqCheck:`Verificar de novo`,reqChecking:`Verificando…`}},es:function(e,t){let n=n=>e(n)+` `+t(n,`objeto`,`objetos`);return{title:`Organizer`,sub:`Shape-Aware Arrange: organiza y llena la cama según el contorno de cada pieza.`,spacingLabel:`Separación entre piezas`,spacingHelp:`Distancia que se mantiene entre el contorno de cada pieza visto desde arriba, el borde de la cama y las áreas excluidas. Si la cama se imprime objeto por objeto, el margen del extrusor de Orca puede aumentarla; el resultado lo indica.`,goHelp:`Organiza los objetos de la cama y no añade nada. El resultado es un archivo nuevo; tu proyecto no se modifica.`,fillHelp:`Organiza los originales y después añade por turnos hasta 300 copias de las piezas que caben. Las piezas que no caben aparecen en una lista aparte.`,busyHint:`Hay una ejecución en curso. Espera a que termine, o cancélala, para cambiar estos ajustes.`,adv:`Avanzado`,advMeta:`rotación, copias, margen del borde`,help:`Cómo funciona`,result:`Resultado`,nothingYet:`Todavía no hay nada organizado`,nothingYetText:`Organizar acomoda los objetos de la cama según su contorno real. Llenar añade después copias hasta que no quepa nada más. El resultado es un archivo nuevo; tu proyecto no se modifica.`,again:`Nueva organización`,statusOffline:`Sin respuesta`,statusProblem:`Sin proyecto`,statusReading:`Leyendo…`,rotationLabel:`Rotación`,optAuto:`Cualquier ángulo`,optRight:`Mantener el ángulo o alinear con los ejes de la cama`,copiesLabel:`Máximo de copias al llenar`,copiesHelp:`Llenar se detiene al llegar a este número de copias, o antes si la cama se llena. Déjalo vacío para llenar la cama (hasta 300).`,copiesEmpty:`Hasta llenar`,marginLabel:`Margen del borde de la cama`,marginHelp:`Espacio extra que se deja libre a lo largo de cada borde de la cama, además de la separación, para que quepan una falda o un borde de adherencia. 0 mm mantiene la disposición habitual (hasta 50 mm).`,optKeep:`No girar`,rotationHelp:`Cualquier ángulo prueba orientaciones en pasos de 1°. La alineación con los ejes mantiene el ángulo actual o usa 0°, 90°, 180° o 270° respecto a la cama. No girar mantiene el ángulo actual.`,cancel:`Cancelar`,cancelPending:`Cancelando…`,open:`Abrir en OrcaSlicer`,openAgain:`Abrir de nuevo`,copy:`Copiar ruta`,retry:`Reintentar`,retrying:`Reintentando…`,foot:`El borde de adherencia, los soportes y la falda no se incluyen. Revisa la cama antes de imprimir.`,barLabel:`Progreso`,loadingLabel:`Cargando el proyecto`,go:e=>`Organizar cama `+e.plate,fill:e=>`Llenar cama `+e.plate,goNone:`Organizar la cama actual`,fillNone:`Llenar la cama actual`,untitled:`sin título`,untitledProject:`Proyecto sin título`,ref:e=>e.name+`, cama `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · cama `+e.plate+` seleccionada`+(e.objects==null?``:` · `+n(e.objects)+` en el proyecto`),ctxProblem:`No se pudo leer el proyecto. Abre un proyecto en OrcaSlicer e inténtalo de nuevo.`,reading:`Leyendo el proyecto…`,emptyProject:`No se encontraron objetos en el proyecto. Primero añade piezas a una cama.`,starting:`Iniciando…`,spacingErr:`Escribe una separación de 0 mm o más.`,spacingPasteErr:`Pega un número en milímetros con hasta tres decimales. La única unidad opcional es mm.`,stale:e=>`La ejecución de abajo es de `+e.ref+`, no de la selección actual.`,offline:`Organizer no responde.`,offlineHelp:`Comprueba que esté activado en Plugins de OrcaSlicer. Se reintenta automáticamente.`,bridgeMissing:`Esperando la conexión con OrcaSlicer. Abre Organizer en OrcaSlicer. El panel se volverá a conectar automáticamente.`,launchMissing:`El plugin no confirmó el inicio. Revisa las copias guardadas antes de volver a empezar.`,checkRun:`Comprobar estado`,phase:{read:`Leyendo el proyecto…`,footprint:`Midiendo el contorno de las piezas`,place:`Colocando las piezas`,patterns:`Probando patrones repetidos`,fill:`Añadiendo copias`},plateLabel:e=>`Cama `+e.plate,countShort:t=>e(t.i+1)+` de `+e(t.n),count:n=>n.n==null?e(n.count??0)+` `+t(n.count??0,`copia añadida`,`copias añadidas`):e(n.i+1)+` de `+e(n.n)+(n.subject?` · `+n.subject:``),cancelling:e=>e.ref+`: cancelando…`,cancelled:e=>e.ref+`: cancelado. No se guardó ni se abrió ninguna copia organizada.`,cancelRemaining:e=>e.ref+`: cancelado. Queda un archivo temporal en`,retryCleanup:`Volver a intentar eliminar el archivo`,saving:e=>e.ref+`: guardando la copia organizada…`,act:{arrange:`organizar`,fill:`llenar`},failed:e=>e.ref+`: no se pudo `+e.act+`.`,startFailed:e=>`No se pudo iniciar: `+e.why,next:`Siguiente paso: `,detailsLabel:`Detalles técnicos`,detailsCopy:`Copiar`,detailsCopied:`Copiado`,err:{bad_number:[`La separación debe ser un número de 0 mm o más.`,`Escribe un valor como 2 e inténtalo de nuevo.`],bad_step:[`El paso de rotación debe ser un número de 0° o más.`,`Usa un paso como 15, o 0 para mantener la orientación de cada pieza, e inténtalo de nuevo.`],bad_res:[`El tamaño de la cuadrícula debe ser un número mayor que 0 mm.`,`Usa un tamaño de cuadrícula como `+e(.5)+` e inténtalo de nuevo.`],bad_copies:t=>[`El número de copias debe ser un número entero de 1 a `+e(t.max)+`.`,`Escribe un número de copias como 10, o déjalo vacío para llenar la cama, e inténtalo de nuevo.`],bad_rotation:[`La rotación permite mantener el ángulo, alinear con los ejes de la cama o usar cualquier ángulo.`,`Elige una de las tres opciones.`],selection_changed:[`Ha cambiado el proyecto o la cama seleccionada.`,`Comprueba la selección actual y vuelve a pulsar el botón.`],no_model:[`El archivo del proyecto no tiene ningún modelo 3D.`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],bad_unit:e=>[`El proyecto usa `+e.unit+` como unidad; solo se puede organizar en milímetros.`,`Convierte el modelo a milímetros en OrcaSlicer, guárdalo y vuelve a intentarlo.`],no_build:[`El archivo del proyecto no tiene la sección de construcción (build).`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],bad_settings:e=>[e.whole?`El archivo del proyecto tiene un ajuste que no es un número.`:`El proyecto contiene un ajuste no válido.`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],build_layout:[`La estructura del archivo del proyecto no se puede editar de forma segura.`,`Guarda el proyecto de nuevo en OrcaSlicer (esto reescribe el archivo) y vuelve a intentarlo.`],plate_missing:e=>[`La cama `+e.plate+` no está en la lista de camas del proyecto.`,`Selecciona una cama existente y vuelve a intentarlo.`],plate_gone:e=>[`La cama `+e.plate+` no existe: el proyecto tiene `+e.plates+` `+t(e.plates,`cama`,`camas`)+`.`,`Selecciona una de las camas existentes y vuelve a intentarlo.`],plate_locked:e=>[`La cama `+e.plate+` está bloqueada en OrcaSlicer.`,`Desbloquea la cama en OrcaSlicer y vuelve a intentarlo.`],plate_empty:e=>[`La cama `+e.plate+` no tiene objetos imprimibles.`,`Selecciona otra cama o añade piezas a esta.`],bed_small:t=>[`La cama de impresión es más pequeña que la cuadrícula de `+e(t.res)+` mm que se usa para colocar las piezas.`,`Revisa la forma de la cama de impresión en OrcaSlicer.`],spacing_large:t=>[`Una separación de `+e(t.spacing)+` mm no deja espacio en esta cama.`,`Escribe una separación menor que `+e(t.limit)+` mm e inténtalo de nuevo.`],bad_margin:t=>[`El margen del borde de la cama debe ser un número de 0 a `+e(t.max)+` mm.`,`Escribe un margen como 5, o 0 para ninguno, e inténtalo de nuevo.`],margin_large:t=>[`Un margen del borde de `+e(t.margin)+` mm no deja espacio en esta cama.`,`Escribe un margen menor que `+e(t.limit)+` mm, o una separación menor, e inténtalo de nuevo.`],clearance_large:t=>[`La cama se imprime por objeto, y el radio del margen del extrusor de la impresora, de `+e(t.clearance)+` mm, no deja espacio en esta cama.`,`Define el radio del margen del extrusor por debajo de `+e(t.limit)+` mm en los ajustes de la impresora, o imprime por capa, e inténtalo de nuevo.`],missing_requirements:e=>[`Organizar y Llenar necesitan `+e.names+`, que no se pudieron cargar.`,`Reinstala el plugin desde Orca Cloud, reinicia OrcaSlicer y vuelve a intentarlo.`],unexpected:[`Algo inesperado salió mal.`,`Inténtalo de nuevo. Si sigue ocurriendo, los detalles de abajo ayudan a diagnosticarlo.`]},saveBusy:`Otra ventana está usando la carpeta de copias. Cuando termine, vuelve a organizar o rellenar la placa.`,saveFailed:e=>e.ref+`: no se pudo guardar la copia organizada.\n"
    "No se abrió nada; las copias anteriores no cambiaron.`,res:{placed:n=>e(n.placed)+` `+t(n.placed,`objeto colocado`,`objetos colocados`)+`.`,added:n=>`Se llenó la cama con `+e(n.added)+` `+t(n.added,`copia más`,`copias más`)+(n.per?` (`+n.per+`).`:`.`),limit:n=>`Se detuvo en el límite de `+e(n.max)+` `+t(n.max,`copia`,`copias`)+`.`,tower:`Se dejó libre un área estimada para la torre de purga, borde de adherencia incluido. Su tamaño real solo se conoce después de laminar: revísalo en Orca.`,clearance:t=>`La secuencia de impresión es “Por objeto”: se mantuvo un margen XY de `+e(t.clearance)+` mm entre las piezas. Orca aún comprueba la altura y el orden de impresión.`,keep:`Rotación desactivada: cada pieza mantuvo su orientación.`,right:`Las piezas mantuvieron su ángulo o se alinearon con los ejes de la cama.`,unplaced:e=>`No cupieron (se movieron fuera de la cama): `+e.names},resWhat:{arrange:e=>`Cama `+e.plate+` organizada`,fill:e=>`Cama `+e.plate+` llena`},checkTitle:`Revisa antes de imprimir`,open_:{asked:`Se pidió a OrcaSlicer que abriera esta copia, en una ventana nueva salvo que el modo de instancia única esté activado.`,dirty:`Si la copia no se abrió, guarda o descarta tus cambios en OrcaSlicer y luego ábrela a mano.`,later:`Terminó con el panel cerrado. La copia aún no se ha abierto.`,failed:`No se pudo abrir automáticamente. Abre el archivo manualmente.`,none:`No se encontró OrcaSlicer para abrir la copia. Abre el archivo manualmente.`},copied:`Ruta copiada.`,close:`Cerrar`,savedTitle:`Copias guardadas`,savedRecovery:`Carpeta de recuperación`,savedBusy:`Cierra las demás ventanas de OrcaSlicer para ver qué copias se pueden mover.`,savedUnavailable:`No se pudieron comprobar las copias guardadas. Revisa el acceso a la carpeta del plugin y vuelve a intentarlo.`,savedChanged:`La lista de copias disponibles ha cambiado. Revísala y vuelve a confirmar.`,savedMeta:n=>e(n.count)+` `+t(n.count,`copia`,`copias`)+`, `+e(x7(n.bytes))+` MB`,savedText:n=>`Puedes mover las copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` a una carpeta de recuperación. El proyecto abierto y la última copia creada correctamente se quedan aquí. Revisa los cambios antes de moverlas.`,savedRemove:n=>`Mover copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` (`+e(n.old)+`)`,savedNone:n=>`No hay copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` que se puedan mover.`,savedConfirmTitle:`¿Mover copias antiguas?`,savedConfirmText:n=>`¿Mover `+e(n.old)+` `+t(n.old,`copia`,`copias`)+` de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` (`+e(x7(n.bytes))+` MB) a una carpeta de recuperación del plugin? Para liberar espacio, borra los archivos de esa carpeta manualmente.`,savedConfirm:`Mover`,savedKeep:`Conservarlas`,savedRemoved:n=>e(n.count)+` `+t(n.count,`copia movida`,`copias movidas`)+` (`+e(x7(n.bytes))+` MB).`,savedFailed:n=>`No se pudo mover `+e(n.failed)+` `+t(n.failed,`copia`,`copias`)+`. Cierra las copias abiertas y vuelve a intentarlo.`,savedNothing:`No se movió nada.`,notifications:`Notificaciones`,copyFail:`La ruta no se copió. Está marcada. Pulsa Ctrl+C. En Mac, ⌘C.`,req:`Requisitos`,reqBlocked:e=>`Organizar y Llenar están desactivados: no se pudo cargar `+e.names+`. Consulta Requisitos más abajo.`,reqMissing:`No encontrado`,reqWhy:`Necesario para medir el contorno de las piezas.`,reqFix:`OrcaSlicer lo instala junto con el plugin. Reinstala el plugin desde Orca Cloud para que OrcaSlicer vuelva a instalar sus paquetes y reinicia OrcaSlicer.`,reqCheck:`Comprobar de nuevo`,reqChecking:`Comprobando…`}},de:function(e,t){let n=n=>e(n)+` `+t(n,`Objekt`,`Objekte`);return{title:`Organizer`,sub:`Shape-Aware Arrange: ordnet und füllt die Platte nach dem Umriss jedes Teils.`,spacingLabel:`Abstand zwischen Teilen`,spacingHelp:`Abstand zwischen dem Umriss jedes Teils (von oben gesehen), dem Rand des Druckbetts und ausgenommenen Bereichen. Wird die Platte nach Objekt gedruckt, kann Orcas Extruder-Freiraum ihn vergrößern; das Ergebnis weist darauf hin.`,goHelp:`Ordnet die Objekte der Platte an und fügt nichts hinzu. Das Ergebnis ist eine neue Datei; Ihr Projekt bleibt unverändert.`,fillHelp:`Ordnet die Originale an und fügt abwechselnd bis zu 300 Kopien der passenden Teile hinzu. Teile ohne Platz werden separat aufgeführt.`,busyHint:`Ein Durchlauf läuft gerade. Warten Sie, bis er fertig ist, oder brechen Sie ihn ab, um diese Einstellungen zu ändern.`,adv:`Erweitert`,advMeta:`Drehung, Kopien, Randabstand`,help:`So funktioniert es`,result:`Ergebnis`,nothingYet:`Noch nichts angeordnet`,nothingYetText:`Anordnen platziert die Objekte der Platte nach ihrem tatsächlichen Umriss. Füllen fügt danach Kopien hinzu, bis nichts mehr passt. Das Ergebnis ist eine neue Datei; Ihr Projekt bleibt unverändert.`,again:`Neue Anordnung`,statusOffline:`Keine Antwort`,statusProblem:`Kein Projekt`,statusReading:`Wird gelesen…`,rotationLabel:`Drehung`,optAuto:`Beliebiger Winkel`,optRight:`Winkel beibehalten oder an Bettachsen ausrichten`,copiesLabel:`Maximale Anzahl Kopien beim Füllen`,copiesHelp:`Füllen endet nach dieser Anzahl von Kopien oder früher, wenn die Platte voll ist. Leer lassen, um die Platte zu füllen (höchstens 300).`,copiesEmpty:`Bis voll`,marginLabel:`Abstand zum Druckbettrand`,marginHelp:`Zusätzlicher Freiraum entlang jedes Druckbettrands, über den Abstand hinaus, damit Umrandung oder Rand (Brim) passen. 0 mm behält die übliche Anordnung bei (bis 50 mm).`,optKeep:`Nicht drehen`,rotationHelp:`Beliebiger Winkel prüft Ausrichtungen in 1°-Schritten. Die Ausrichtung an den Bettachsen behält den aktuellen Winkel bei oder nutzt 0°, 90°, 180° oder 270° zum Druckbett. Nicht drehen behält den Winkel bei.`,cancel:`Abbrechen`,cancelPending:`Wird abgebrochen…`,open:`In OrcaSlicer öffnen`,openAgain:`Erneut öffnen`,copy:`Pfad kopieren`,retry:`Erneut versuchen`,retrying:`Neuer Versuch…`,foot:`Rand (Brim), Stützen und Umrandung sind nicht eingerechnet. Prüfen Sie die Platte vor dem Drucken.`,barLabel:`Fortschritt`,loadingLabel:`Projekt wird geladen`,go:e=>`Platte `+e.plate+` anordnen`,fill:e=>`Platte `+e.plate+` füllen`,goNone:`Aktuelle Platte anordnen`,fillNone:`Aktuelle Platte füllen`,untitled:`unbenannt`,untitledProject:`Unbenanntes Projekt`,ref:e=>e.name+`, Platte `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · Platte `+e.plate+` ausgewählt`+(e.objects==null?``:` · `+n(e.objects)+` im Projekt`),ctxProblem:`Das Projekt konnte nicht gelesen werden. Öffnen Sie ein Projekt in OrcaSlicer und versuchen Sie es erneut.`,reading:`Projekt wird gelesen…`,emptyProject:`Im Projekt wurden keine Objekte gefunden. Legen Sie zuerst Teile auf eine Platte.`,starting:`Wird gestartet…`,spacingErr:`Geben Sie einen Abstand von 0 mm oder mehr ein.`,spacingPasteErr:`Fügen Sie eine Zahl in Millimetern mit bis zu drei Nachkommastellen ein. Als Einheit ist nur mm zulässig.`,stale:e=>`Der Durchlauf unten gehört zu `+e.ref+`, nicht zur aktuellen Auswahl.`,offline:`Organizer antwortet nicht.`,offlineHelp:`Prüfen Sie, ob es in OrcaSlicer unter Plugins aktiviert ist. Es wird automatisch erneut versucht.`,bridgeMissing:`Warten auf die Verbindung mit OrcaSlicer. Öffnen Sie Organizer in OrcaSlicer. Die Verbindung wird automatisch wiederhergestellt.`,launchMissing:`Das Plugin hat den Start nicht bestätigt. Prüfen Sie vor einem erneuten Start die gespeicherten Kopien.`,checkRun:`Status prüfen`,phase:{read:`Projekt wird gelesen…`,footprint:`Umrisse der Teile werden gemessen`,place:`Teile werden platziert`,patterns:`Wiederholmuster werden ausprobiert`,fill:`Kopien werden hinzugefügt`},plateLabel:e=>`Platte `+e.plate,countShort:t=>e(t.i+1)+` von `+e(t.n),count:n=>n.n==null?e(n.count??0)+` `+t(n.count??0,`Kopie`,`Kopien`)+` hinzugefügt`:e(n.i+1)+` von `+e(n.n)+(n.subject?` · `+n.subject:``),cancelling:e=>e.ref+`: wird abgebrochen…`,cancelled:e=>e.ref+`: abgebrochen. Es wurde keine angeordnete Kopie gespeichert oder geöffnet.`,cancelRemaining:e=>e.ref+`: abgebrochen. Eine temporäre Datei ist noch vorhanden unter`,retryCleanup:`Datei erneut löschen`,saving:e=>e.ref+`: angeordnete Kopie wird gespeichert…`,act:{arrange:`Anordnen`,fill:`Füllen`},failed:e=>e.ref+`: `+e.act+` ist fehlgeschlagen.`,startFailed:e=>`Start nicht möglich: `+e.why,next:`Nächster Schritt: `,detailsLabel:`Technische Details`,detailsCopy:`Kopieren`,detailsCopied:`Kopiert`,err:{bad_number:[`Der Abstand muss eine Zahl von 0 mm oder mehr sein.`,`Geben Sie einen Wert wie 2 ein und versuchen Sie es erneut.`],bad_step:[`Der Drehschritt muss eine Zahl von 0° oder mehr sein.`,`Verwenden Sie einen Schritt wie 15, oder 0, um die Ausrichtung jedes Teils beizubehalten, und versuchen Sie es erneut.`],bad_res:[`Die Rastergröße muss eine Zahl über 0 mm sein.`,`Verwenden Sie eine Rastergröße wie `+e(.5)+` und versuchen Sie es erneut.`],bad_copies:t=>[`Die Anzahl der Kopien muss eine ganze Zahl von 1 bis `+e(t.max)+` sein.`,`Geben Sie eine Anzahl wie 10 ein, oder lassen Sie das Feld leer, um die Platte zu füllen, und versuchen Sie es erneut.`],bad_rotation:[`Die Drehung kann den Winkel beibehalten, an den Bettachsen ausrichten oder jeden Winkel zulassen.`,`Wählen Sie eine der drei Optionen.`],selection_changed:[`Das ausgewählte Projekt oder die Platte hat sich geändert.`,`Prüfen Sie die aktuelle Auswahl und klicken Sie erneut.`],no_model:[`Die Projektdatei enthält kein 3D-Modell.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],bad_unit:e=>[`Das Projekt verwendet `+e.unit+` als Einheit; angeordnet werden kann nur in Millimetern.`,`Wandeln Sie das Modell in OrcaSlicer in Millimeter um, speichern Sie es und versuchen Sie es noch einmal.`],no_build:[`Die Projektdatei enthält keinen Build-Abschnitt.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],bad_settings:e=>[e.whole?`Die Projektdatei enthält eine Einstellung, die keine Zahl ist.`:`Das Projekt enthält eine ungültige Einstellung.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],build_layout:[`Der Aufbau der Projektdatei lässt sich nicht sicher bearbeiten.`,`Speichern Sie das Projekt erneut in OrcaSlicer (dabei wird die Datei neu geschrieben) und versuchen Sie es noch einmal.`],plate_missing:e=>[`Platte `+e.plate+` steht nicht in der Plattenliste des Projekts.`,`Wählen Sie eine vorhandene Platte und versuchen Sie es noch einmal.`],plate_gone:e=>[`Platte `+e.plate+` gibt es nicht: Das Projekt hat `+e.plates+` `+t(e.plates,`Platte`,`Platten`)+`.`,`Wählen Sie eine der vorhandenen Platten und versuchen Sie es noch einmal.`],plate_locked:e=>[`Platte `+e.plate+` ist in OrcaSlicer gesperrt.`,`Entsperren Sie die Platte in OrcaSlicer und versuchen Sie es noch einmal.`],plate_empty:e=>[`Platte `+e.plate+` enthält keine druckbaren Objekte.`,`Wählen Sie eine andere Platte oder legen Sie Teile auf diese.`],bed_small:t=>[`Das Druckbett ist kleiner als das Raster von `+e(t.res)+` mm, mit dem Teile platziert werden.`,`Prüfen Sie die Druckbettform des Druckers in OrcaSlicer.`],spacing_large:t=>[`Ein Abstand von `+e(t.spacing)+` mm lässt auf diesem Druckbett keinen Platz.`,`Geben Sie einen Abstand unter `+e(t.limit)+` mm ein und versuchen Sie es erneut.`],bad_margin:t=>[`Der Abstand zum Druckbettrand muss eine Zahl von 0 bis `+e(t.max)+` mm sein.`,`Geben Sie einen Wert wie 5 ein, oder 0 für keinen, und versuchen Sie es erneut.`],margin_large:t=>[`Ein Abstand zum Druckbettrand von `+e(t.margin)+` mm lässt auf diesem Druckbett keinen Platz.`,`Geben Sie einen Randabstand unter `+e(t.limit)+` mm oder einen kleineren Teileabstand ein und versuchen Sie es erneut.`],clearance_large:t=>[`Die Platte wird nach Objekt gedruckt, und der Radius des Extruder-Freiraums des Druckers von `+e(t.clearance)+` mm lässt auf diesem Druckbett keinen Platz.`,`Stellen Sie den Radius des Extruder-Freiraums in den Drucker-Einstellungen unter `+e(t.limit)+` mm ein oder drucken Sie „Nach Ebene“, und versuchen Sie es erneut.`],missing_requirements:e=>[`Anordnen und Füllen benötigen `+e.names+`, konnten aber nicht geladen werden.`,`Installieren Sie das Plugin aus Orca Cloud neu, starten Sie OrcaSlicer neu und versuchen Sie es erneut.`],unexpected:[`Etwas Unerwartetes ist schiefgegangen.`,`Versuchen Sie es erneut. Tritt der Fehler weiter auf, helfen die Details unten bei der Diagnose.`]},saveBusy:`Ein anderes Fenster verwendet den Ordner für Kopien. Wiederhole das Anordnen oder Füllen, sobald der Ordner frei ist.`,saveFailed:e=>e.ref+`: Die angeordnete Kopie konnte nicht gespeichert werden.\n"
    "Es wurde nichts geöffnet; frühere Kopien sind unverändert.`,res:{placed:n=>e(n.placed)+` `+t(n.placed,`Objekt`,`Objekte`)+` platziert.`,added:n=>`Platte mit `+e(n.added)+` zusätzlichen `+t(n.added,`Kopie`,`Kopien`)+` gefüllt`+(n.per?` (`+n.per+`).`:`.`),limit:n=>`Bei der Grenze von `+e(n.max)+` `+t(n.max,`Kopie`,`Kopien`)+` angehalten.`,tower:`Eine geschätzte Fläche für den Reinigungsturm wurde freigehalten, Rand (Brim) eingeschlossen. Seine tatsächliche Größe steht erst nach dem Slicen fest: Prüfen Sie sie in Orca.`,clearance:t=>`Die Druckreihenfolge ist „Nach Objekt“: Zwischen den Teilen wurden `+e(t.clearance)+` mm XY-Freiraum eingehalten. Höhe und Reihenfolge der Objekte prüft Orca weiterhin.`,keep:`Die Drehung war deaktiviert: Jedes Teil hat seine Ausrichtung behalten.`,right:`Die Teile behielten ihren Winkel bei oder wurden an den Bettachsen ausgerichtet.`,unplaced:e=>`Kein Platz (neben die Platte verschoben): `+e.names},resWhat:{arrange:e=>`Platte `+e.plate+` angeordnet`,fill:e=>`Platte `+e.plate+` gefüllt`},checkTitle:`Vor dem Drucken prüfen`,open_:{asked:`OrcaSlicer wurde gebeten, diese Kopie in einem neuen Fenster zu öffnen, sofern der Einzelinstanzmodus nicht aktiv ist.`,dirty:`Falls sich die Kopie nicht geöffnet hat, speichern oder verwerfen Sie Ihre Änderungen in OrcaSlicer und öffnen Sie sie dann von Hand.`,later:`Fertig geworden, während das Panel geschlossen war. Die Kopie ist noch nicht geöffnet.`,failed:`Automatisches Öffnen ist fehlgeschlagen. Öffnen Sie die Datei von Hand.`,none:`OrcaSlicer wurde zum Öffnen nicht gefunden. Öffnen Sie die Datei von Hand.`},copied:`Pfad kopiert.`,close:`Schließen`,savedTitle:`Gespeicherte Kopien`,savedRecovery:`Wiederherstellungsordner`,savedBusy:`Schließen Sie andere OrcaSlicer-Fenster, um verschiebbare Kopien zu ermitteln.`,savedUnavailable:`Gespeicherte Kopien konnten nicht geprüft werden. Prüfen Sie den Zugriff auf den Plugin-Ordner und versuchen Sie es erneut.`,savedChanged:`Die Liste der verschiebbaren Kopien hat sich geändert. Prüfen und bestätigen Sie sie erneut.`,savedMeta:n=>e(n.count)+` `+t(n.count,`Kopie`,`Kopien`)+`, `+e(x7(n.bytes))+` MB`,savedText:n=>`Sie können Kopien, die älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` sind, in einen Wiederherstellungsordner verschieben. Das offene Projekt und die letzte erfolgreiche Kopie bleiben hier. Prüfen Sie vorher Ihre Änderungen.`,savedRemove:n=>`Kopien älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` verschieben (`+e(n.old)+`)`,savedNone:n=>`Keine Kopie älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` kann verschoben werden.`,savedConfirmTitle:`Alte Kopien verschieben?`,savedConfirmText:n=>e(n.old)+` `+t(n.old,`Kopie`,`Kopien`)+` älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` (`+e(x7(n.bytes))+` MB) in einen Wiederherstellungsordner des Plugins verschieben? Um Speicherplatz freizugeben, löschen Sie die Dateien dort manuell.`,savedConfirm:`Verschieben`,savedKeep:`Behalten`,savedRemoved:n=>e(n.count)+` `+t(n.count,`Kopie`,`Kopien`)+` verschoben (`+e(x7(n.bytes))+` MB).`,savedFailed:n=>`Verschieben fehlgeschlagen für `+e(n.failed)+` `+t(n.failed,`Kopie`,`Kopien`)+`. Schließen Sie geöffnete Kopien und versuchen Sie es erneut.`,savedNothing:`Es wurde nichts verschoben.`,notifications:`Benachrichtigungen`,copyFail:`Pfad nicht kopiert. Er ist markiert. Drücken Sie Strg+C (⌘C auf dem Mac).`,req:`Voraussetzungen`,reqBlocked:e=>`Anordnen und Füllen sind aus: `+e.names+` konnte nicht geladen werden. Siehe Voraussetzungen unten.`,reqMissing:`Nicht gefunden`,reqWhy:`Wird benötigt, um die Umrisse der Teile zu messen.`,reqFix:`OrcaSlicer installiert es mit dem Plugin. Installieren Sie das Plugin aus Orca Cloud neu, damit OrcaSlicer seine Pakete erneut installiert, und starten Sie OrcaSlicer neu.`,reqCheck:`Erneut prüfen`,reqChecking:`Wird geprüft…`}},\"zh-CN\":function(e){return{title:`Organizer`,sub:`Shape-Aware Arrange：按每个零件的轮廓摆放并铺满盘。`,spacingLabel:`零件间距`,spacingHelp:`每个零件的俯视轮廓与其他零件、热床边缘及不可打印区域之间保留的间隙。如果该盘逐件打印，Orca 的挤出机避让空间可能会加大间距，结果中会说明。`,goHelp:`摆放盘上的对象，不添加任何内容。结果是一个新文件，不会更改您的项目。`,fillHelp:`先排列原件，再轮流为能放下的零件添加副本，最多添加 300 个。放不下的零件会单独列出。`,busyHint:`任务正在运行。请等待完成或取消后再更改这些设置。`,adv:`高级`,advMeta:`旋转、副本、边缘留白`,help:`工作原理`,result:`结果`,nothingYet:`尚未摆放`,nothingYetText:`“自动摆放”按真实轮廓摆放盘上的对象。“铺满”随后添加副本，直到放不下为止。结果是一个新文件，不会更改您的项目。`,again:`重新摆放`,statusOffline:`无响应`,statusProblem:`无项目`,statusReading:`读取中…`,rotationLabel:`旋转`,optAuto:`任意角度`,optRight:`保留原角度或与热床坐标轴对齐`,copiesLabel:`铺满时最多添加的副本数`,copiesHelp:`达到此副本数后停止铺满；盘已满时会提前停止。留空则铺满整个盘（最多 300 个）。`,copiesEmpty:`直到铺满`,marginLabel:`热床边缘留白`,marginHelp:`在间距之外，沿热床各边额外保留的空白，用于放置裙边或 Brim。0 mm 保持原有摆放（最多 50 mm）。`,optKeep:`不旋转`,rotationHelp:`任意角度会以 1° 为步长尝试不同方向。与坐标轴对齐时会保留原角度，或相对于热床使用 0°、90°、180° 或 270°。不旋转会保留原角度。`,cancel:`取消`,cancelPending:`正在取消…`,open:`在 OrcaSlicer 中打开`,openAgain:`再次打开`,copy:`复制路径`,retry:`重试`,retrying:`正在重试…`,foot:`间距不包含 Brim、支撑和裙边。打印前请检查该盘。`,barLabel:`进度`,loadingLabel:`正在加载项目`,go:e=>`自动摆放盘 `+e.plate,fill:e=>`铺满盘 `+e.plate,goNone:`自动摆放当前盘`,fillNone:`铺满当前盘`,untitled:`未命名`,untitledProject:`未命名项目`,ref:e=>e.name+`，盘 `+e.plate,sep:`：`,list:`、`,ctx:t=>t.name+` · 已选择盘 `+t.plate+(t.objects==null?``:` · 项目中有 `+e(t.objects)+` 个对象`),ctxProblem:`无法读取项目。请在 OrcaSlicer 中打开项目后重试。`,reading:`正在读取项目…`,emptyProject:`项目中没有对象。请先向盘中添加零件。`,starting:`正在启动…`,spacingErr:`请输入不小于 0 mm 的间距。`,spacingPasteErr:`请粘贴以毫米为单位的数值，最多保留三位小数。可省略单位，也可在末尾加上 mm。`,stale:e=>`下方的任务属于“`+e.ref+`”，不属于当前选择。`,offline:`Organizer 无响应。`,offlineHelp:`请确认它已在 OrcaSlicer 的“插件”中启用。正在自动重试。`,bridgeMissing:`正在等待连接 OrcaSlicer。请在 OrcaSlicer 中打开 Organizer。此面板会自动重新连接。`,launchMissing:`插件尚未确认是否已开始。再次开始前，请检查已保存的副本。`,checkRun:`检查状态`,phase:{read:`正在读取项目…`,footprint:`正在测量零件轮廓`,place:`正在摆放零件`,patterns:`正在尝试重复排列`,fill:`正在添加副本`},plateLabel:e=>`盘 `+e.plate,countShort:t=>e(t.i+1)+` / `+e(t.n),count:t=>t.n==null?`已添加 `+e(t.count??0)+` 个副本`:e(t.i+1)+` / `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`：正在取消…`,cancelled:e=>e.ref+`：已取消。未保存或打开排列后的副本。`,cancelRemaining:e=>e.ref+`：已取消。临时文件仍保留在`,retryCleanup:`重试删除文件`,saving:e=>e.ref+`：正在保存摆放后的副本…`,act:{arrange:`自动摆放`,fill:`铺满`},failed:e=>e.ref+`：无法`+e.act+`。`,startFailed:e=>`无法开始：`+e.why,next:`下一步：`,detailsLabel:`技术详情`,detailsCopy:`复制`,detailsCopied:`已复制`,err:{bad_number:[`间距必须是不小于 0 mm 的数字。`,`请输入 2 之类的数值后重试。`],bad_step:[`旋转步长必须是不小于 0° 的数字。`,`请使用 15 之类的步长（0 表示保持每个零件的朝向）后重试。`],bad_res:[`网格大小必须是大于 0 mm 的数字。`,`请使用 `+e(.5)+` 之类的网格大小后重试。`],bad_copies:t=>[`副本数必须是 1 到 `+e(t.max)+` 之间的整数。`,`请输入 10 之类的副本数，或留空以铺满整个盘，然后重试。`],bad_rotation:[`旋转模式可保留原角度、与热床坐标轴对齐或允许任意角度。`,`请从三个选项中选择一个。`],selection_changed:[`所选项目或盘已更改。`,`请检查当前选择，然后再次点击。`],no_model:[`项目文件中没有 3D 模型。`,`请在 OrcaSlicer 中重新保存项目后重试。`],bad_unit:e=>[`项目使用的单位是 `+e.unit+`；只能摆放以毫米为单位的项目。`,`请在 OrcaSlicer 中将模型转换为毫米，保存后重试。`],no_build:[`项目文件中没有构建（build）部分。`,`请在 OrcaSlicer 中重新保存项目后重试。`],bad_settings:e=>[e.whole?`项目文件中有一项设置不是数字。`:`项目中存在无效设置。`,`请在 OrcaSlicer 中重新保存项目后重试。`],build_layout:[`无法安全地编辑该项目文件的结构。`,`请在 OrcaSlicer 中重新保存项目（这会重写文件）后重试。`],plate_missing:e=>[`盘 `+e.plate+` 不在项目的盘列表中。`,`请选择一个已有的盘后重试。`],plate_gone:e=>[`盘 `+e.plate+` 不存在：项目共有 `+e.plates+` 个盘。`,`请选择一个已有的盘后重试。`],plate_locked:e=>[`盘 `+e.plate+` 已在 OrcaSlicer 中锁定。`,`请在 OrcaSlicer 中解锁该盘，然后重试。`],plate_empty:e=>[`盘 `+e.plate+` 上没有可打印的对象。`,`请选择其他盘，或向该盘添加零件。`],bed_small:t=>[`热床小于摆放零件所用的 `+e(t.res)+` mm 网格。`,`请在 OrcaSlicer 中检查打印机的热床形状。`],spacing_large:t=>[e(t.spacing)+` mm 的间距在此热床上放不下任何零件。`,`请输入小于 `+e(t.limit)+` mm 的间距后重试。`],bad_margin:t=>[`热床边缘留白必须是 0 到 `+e(t.max)+` mm 之间的数字。`,`请输入 5 之类的数值（0 表示不留白）后重试。`],margin_large:t=>[e(t.margin)+` mm 的边缘留白在此热床上放不下任何零件。`,`请输入小于 `+e(t.limit)+` mm 的留白，或减小间距后重试。`],clearance_large:t=>[`该盘逐件打印，而打印机的挤出机避让半径为 `+e(t.clearance)+` mm，在此热床上放不下任何零件。`,`请在打印机设置中将挤出机避让半径设为小于 `+e(t.limit)+` mm，或改为逐层打印，然后重试。`],missing_requirements:e=>[`自动摆放和铺满需要 `+e.names+`，但无法加载。`,`请从 Orca Cloud 重新安装插件，重启 OrcaSlicer 后重试。`],unexpected:[`发生了意外错误。`,`请重试。如果问题仍然出现，下方的详情有助于诊断。`]},saveBusy:`另一个窗口正在使用副本文件夹。请等它完成后重新排列或铺满打印盘。`,saveFailed:e=>e.ref+`：无法保存摆放后的副本。\n"
    "未打开任何文件；之前的副本保持不变。`,res:{placed:t=>`已摆放 `+e(t.placed)+` 个对象。`,added:t=>`已用 `+e(t.added)+` 个额外副本铺满该盘`+(t.per?`（`+t.per+`）。`:`。`),limit:t=>`已达到 `+e(t.max)+` 个副本的上限，停止添加。`,tower:`已为擦拭塔预留估算区域（含 Brim）。其实际大小要在切片后才能确定，请在 Orca 中检查。`,clearance:t=>`打印顺序为“逐件”：零件之间保留了 `+e(t.clearance)+` mm 的 XY 间隙。高度和打印顺序仍由 Orca 检查。`,keep:`旋转已关闭：每个零件都保持了原有朝向。`,right:`零件保留了原角度或已与热床坐标轴对齐。`,unplaced:e=>`放不下（已移到盘外）：`+e.names},resWhat:{arrange:e=>`盘 `+e.plate+` 已摆放`,fill:e=>`盘 `+e.plate+` 已铺满`},checkTitle:`打印前请检查`,open_:{asked:`已请求 OrcaSlicer 打开此副本；除非已开启单实例模式，否则会在新窗口中打开。`,dirty:`如果副本没有打开，请在 OrcaSlicer 中保存或放弃更改，然后手动打开它。`,later:`任务在面板关闭期间完成。该副本尚未打开。`,failed:`无法自动打开。请手动打开文件。`,none:`未找到用于打开的 OrcaSlicer。请手动打开文件。`},copied:`路径已复制。`,close:`关闭`,savedTitle:`已保存的副本`,savedRecovery:`恢复文件夹`,savedBusy:`请关闭其他 OrcaSlicer 窗口，以检查可以移动哪些副本。`,savedUnavailable:`无法检查已保存的副本。请检查插件文件夹的访问权限后重试。`,savedChanged:`可移动的副本列表已更改。请检查并再次确认。`,savedMeta:t=>e(t.count)+` 个副本，`+e(x7(t.bytes))+` MB`,savedText:t=>`可以将超过 `+e(t.days)+` 天 的副本移至恢复文件夹。当前打开的项目和上次成功生成的副本会保留在这里。请先检查是否有修改。`,savedRemove:t=>`移动超过 `+e(t.days)+` 天 的副本（`+e(t.old)+` 个）`,savedNone:t=>`没有超过 `+e(t.days)+` 天 且可移动的副本。`,savedConfirmTitle:`移动旧副本？`,savedConfirmText:t=>`要将超过 `+e(t.days)+` 天 的 `+e(t.old)+` 个副本（`+e(x7(t.bytes))+` MB）移至插件存储区的恢复文件夹吗？如需释放磁盘空间，请手动删除该文件夹中的文件。`,savedConfirm:`移动`,savedKeep:`保留`,savedRemoved:t=>`已移动 `+e(t.count)+` 个副本（`+e(x7(t.bytes))+` MB）。`,savedFailed:t=>`无法移动 `+e(t.failed)+` 个副本。请关闭已打开的副本后重试。`,savedNothing:`未移动任何副本。`,notifications:`通知`,copyFail:`无法自动复制。路径已选中：请按 Ctrl+C（Mac 上按 ⌘C）。`,req:`依赖项`,reqBlocked:e=>`自动摆放和铺满已停用：无法加载 `+e.names+`。请查看下方的依赖项。`,reqMissing:`未找到`,reqWhy:`用于测量零件轮廓。`,reqFix:`OrcaSlicer 会随插件一起安装它。请从 Orca Cloud 重新安装插件，让 OrcaSlicer 重新安装所需的包，然后重启 OrcaSlicer。`,reqCheck:`重新检查`,reqChecking:`正在检查…`}},pl:function(e,t){let n=C7,r=t=>e(t)+` `+n(t,`obiekt`,`obiekty`,`obiektów`);return{title:`Organizer`,sub:`Shape-Aware Arrange: rozmieszcza i wypełnia płytę według konturu każdej części.`,spacingLabel:`Odstęp między częściami`,spacingHelp:`Odstęp zachowywany między konturem każdej części widzianym z góry, krawędzią stołu i obszarami wykluczonymi. Gdy płyta drukuje się obiekt po obiekcie, prześwit ekstrudera w Orca może go zwiększyć; wynik o tym informuje.`,goHelp:`Rozmieszcza obiekty z płyty i niczego nie dodaje. Wynik to nowy plik; twój projekt się nie zmieni.`,fillHelp:`Rozmieszcza oryginały, a następnie dodaje na zmianę do 300 kopii części, które się zmieściły. Pozostałe części są na osobnej liście.`,busyHint:`Trwa operacja. Poczekaj na jej zakończenie lub ją anuluj, aby zmienić te ustawienia.`,adv:`Zaawansowane`,advMeta:`obrót, kopie, margines`,help:`Jak to działa`,result:`Wynik`,nothingYet:`Nic jeszcze nie rozmieszczono`,nothingYetText:`Rozmieść układa obiekty z płyty według ich rzeczywistego konturu. Wypełnij dodaje potem kopie, aż nic więcej się nie zmieści. Wynik to nowy plik; twój projekt się nie zmieni.`,again:`Nowe rozmieszczenie`,statusOffline:`Brak odpowiedzi`,statusProblem:`Brak projektu`,statusReading:`Wczytywanie…`,rotationLabel:`Obrót`,optAuto:`Dowolny kąt`,optRight:`Zachowaj kąt lub wyrównaj do osi stołu`,copiesLabel:`Maksymalna liczba kopii przy wypełnianiu`,copiesHelp:`Wypełnianie kończy się po tylu kopiach albo wcześniej, gdy płyta jest pełna. Zostaw puste, aby wypełnić płytę (do 300).`,copiesEmpty:`Do pełna`,marginLabel:`Margines od krawędzi stołu`,marginHelp:`Dodatkowe wolne miejsce wzdłuż każdej krawędzi stołu, oprócz odstępu, aby zmieścił się skirt lub brim. 0 mm zachowuje zwykły układ (do 50 mm).`,optKeep:`Nie obracaj`,rotationHelp:`Dowolny kąt sprawdza ustawienia co 1°. Wyrównanie do osi zachowuje bieżący kąt lub ustawia 0°, 90°, 180° albo 270° względem stołu. Nie obracaj zachowuje bieżący kąt.`,cancel:`Anuluj`,cancelPending:`Anulowanie…`,open:`Otwórz w OrcaSlicer`,openAgain:`Otwórz ponownie`,copy:`Kopiuj ścieżkę`,retry:`Spróbuj ponownie`,retrying:`Ponawianie…`,foot:`Brim, podpory i skirt nie są uwzględniane. Przed drukiem sprawdź płytę.`,barLabel:`Postęp`,loadingLabel:`Wczytywanie projektu`,go:e=>`Rozmieść płytę `+e.plate,fill:e=>`Wypełnij płytę `+e.plate,goNone:`Rozmieść bieżącą płytę`,fillNone:`Wypełnij bieżącą płytę`,untitled:`bez nazwy`,untitledProject:`Projekt bez nazwy`,ref:e=>e.name+`, płyta `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · wybrana płyta `+e.plate+(e.objects==null?``:` · `+r(e.objects)+` w projekcie`),ctxProblem:`Nie można odczytać projektu. Otwórz projekt w OrcaSlicer i spróbuj ponownie.`,reading:`Wczytywanie projektu…`,emptyProject:`W projekcie nie znaleziono obiektów. Najpierw dodaj części na płytę.`,starting:`Uruchamianie…`,spacingErr:`Wpisz odstęp 0 mm lub większy.`,spacingPasteErr:`Wklej liczbę w milimetrach z maksymalnie trzema miejscami po przecinku. Opcjonalnie dodaj jednostkę mm.`,stale:e=>`Poniższa operacja dotyczy: `+e.ref+`, a nie bieżącego wyboru.`,offline:`Organizer nie odpowiada.`,offlineHelp:`Sprawdź, czy jest włączony w oknie Wtyczki w OrcaSlicer. Ponawianie odbywa się automatycznie.`,bridgeMissing:`Oczekiwanie na połączenie z OrcaSlicer. Otwórz Organizer w OrcaSlicer. Panel automatycznie wznowi połączenie.`,launchMissing:`Wtyczka nie potwierdziła rozpoczęcia. Przed ponownym uruchomieniem sprawdź zapisane kopie.`,checkRun:`Sprawdź stan`,phase:{read:`Wczytywanie projektu…`,footprint:`Mierzenie konturów części`,place:`Rozmieszczanie części`,patterns:`Sprawdzanie powtarzalnych wzorów`,fill:`Dodawanie kopii`},plateLabel:e=>`Płyta `+e.plate,countShort:t=>e(t.i+1)+` z `+e(t.n),count:t=>t.n==null?`Dodano `+e(t.count??0)+` `+n(t.count??0,`kopię`,`kopie`,`kopii`):e(t.i+1)+` z `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: anulowanie…`,cancelled:e=>e.ref+`: anulowano. Nie zapisano ani nie otwarto rozmieszczonej kopii.`,cancelRemaining:e=>e.ref+`: anulowano. Pozostał plik tymczasowy w`,retryCleanup:`Ponów usuwanie pliku`,saving:e=>e.ref+`: zapisywanie rozmieszczonej kopii…`,act:{arrange:`rozmieścić`,fill:`wypełnić`},failed:e=>e.ref+`: nie udało się `+e.act+`.`,startFailed:e=>`Nie można uruchomić: `+e.why,next:`Następny krok: `,detailsLabel:`Szczegóły techniczne`,detailsCopy:`Kopiuj`,detailsCopied:`Skopiowano`,err:{bad_number:[`Odstęp musi być liczbą równą 0 mm lub większą.`,`Wpisz wartość, np. 2, i spróbuj ponownie.`],bad_step:[`Krok obrotu musi być liczbą równą 0° lub większą.`,`Użyj kroku, np. 15, albo 0, aby zachować orientację każdej części, i spróbuj ponownie.`],bad_res:[`Rozmiar siatki musi być liczbą większą od 0 mm.`,`Użyj rozmiaru siatki, np. `+e(.5)+`, i spróbuj ponownie.`],bad_copies:t=>[`Liczba kopii musi być liczbą całkowitą od 1 do `+e(t.max)+`.`,`Wpisz liczbę kopii, np. 10, albo zostaw pole puste, aby wypełnić płytę, i spróbuj ponownie.`],bad_rotation:[`Obrót może zachować kąt, wyrównać do osi stołu lub dopuścić dowolny kąt.`,`Wybierz jedną z trzech opcji.`],selection_changed:[`Wybrany projekt lub płyta uległy zmianie.`,`Sprawdź bieżący wybór i kliknij ponownie.`],no_model:[`Plik projektu nie zawiera modelu 3D.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],bad_unit:e=>[`Projekt używa jednostki `+e.unit+`; rozmieszczać można tylko w milimetrach.`,`Przelicz model na milimetry w OrcaSlicer, zapisz go i spróbuj jeszcze raz.`],no_build:[`Plik projektu nie zawiera sekcji build.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],bad_settings:e=>[e.whole?`Plik projektu zawiera ustawienie, które nie jest liczbą.`:`Projekt zawiera nieprawidłowe ustawienie.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],build_layout:[`Układu pliku projektu nie da się bezpiecznie edytować.`,`Zapisz projekt ponownie w OrcaSlicer (plik zostanie zapisany od nowa) i spróbuj jeszcze raz.`],plate_missing:e=>[`Płyty `+e.plate+` nie ma na liście płyt projektu.`,`Wybierz istniejącą płytę i spróbuj jeszcze raz.`],plate_gone:e=>[`Płyta `+e.plate+` nie istnieje: projekt ma `+e.plates+` `+n(e.plates,`płytę`,`płyty`,`płyt`)+`.`,`Wybierz jedną z istniejących płyt i spróbuj jeszcze raz.`],plate_locked:e=>[`Płyta `+e.plate+` jest zablokowana w OrcaSlicer.`,`Odblokuj płytę w OrcaSlicer i spróbuj jeszcze raz.`],plate_empty:e=>[`Płyta `+e.plate+` nie ma obiektów do druku.`,`Wybierz inną płytę albo dodaj na nią części.`],bed_small:t=>[`Stół jest mniejszy niż siatka `+e(t.res)+` mm, na której rozmieszczane są części.`,`Sprawdź kształt stołu drukarki w OrcaSlicer.`],spacing_large:t=>[`Przy odstępie `+e(t.spacing)+` mm na tym stole nie zostaje miejsca.`,`Wpisz odstęp mniejszy niż `+e(t.limit)+` mm i spróbuj ponownie.`],bad_margin:t=>[`Margines od krawędzi stołu musi być liczbą od 0 do `+e(t.max)+` mm.`,`Wpisz margines, np. 5, albo 0, aby go nie stosować, i spróbuj ponownie.`],margin_large:t=>[`Przy marginesie `+e(t.margin)+` mm na tym stole nie zostaje miejsca.`,`Wpisz margines mniejszy niż `+e(t.limit)+` mm albo mniejszy odstęp i spróbuj ponownie.`],clearance_large:t=>[`Płyta drukuje się „Według obiektu”, a promień prześwitu ekstrudera drukarki wynoszący `+e(t.clearance)+` mm nie zostawia miejsca na tym stole.`,`Ustaw w ustawieniach drukarki promień prześwitu ekstrudera mniejszy niż `+e(t.limit)+` mm albo drukuj „Według warstwy” i spróbuj ponownie.`],missing_requirements:e=>[`Rozmieść i Wypełnij wymagają pakietów `+e.names+`, których nie udało się wczytać.`,`Zainstaluj ponownie wtyczkę z Orca Cloud, uruchom ponownie OrcaSlicer i spróbuj jeszcze raz.`],unexpected:[`Wystąpił nieoczekiwany błąd.`,`Spróbuj ponownie. Jeśli to się powtarza, szczegóły poniżej pomogą ustalić przyczynę.`]},saveBusy:`Inne okno korzysta z folderu kopii. Gdy skończy, ponów rozmieszczanie lub wypełnianie płyty.`,saveFailed:e=>e.ref+`: nie udało się zapisać rozmieszczonej kopii.\n"
    "Niczego nie otwarto; wcześniejsze kopie się nie zmieniły.`,res:{placed:e=>`Rozmieszczono `+r(e.placed)+`.`,added:t=>`Wypełniono płytę: dodano `+e(t.added)+` `+n(t.added,`kopię`,`kopie`,`kopii`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Zatrzymano na limicie `+e(t.max)+` kopii.`,tower:`Zostawiono wolny szacowany obszar na wieżę czyszczącą, razem z brimem. Jej rzeczywisty rozmiar będzie znany dopiero po cięciu: sprawdź go w Orca.`,clearance:t=>`Kolejność drukowania to „Według obiektu”: zachowano `+e(t.clearance)+` mm prześwitu XY między częściami. Wysokość i kolejność obiektów nadal sprawdza Orca.`,keep:`Obrót był wyłączony: każda część zachowała swoją orientację.`,right:`Części zachowały kąt lub zostały wyrównane do osi stołu.`,unplaced:e=>`Nie zmieściły się (przeniesione nad płytę): `+e.names},resWhat:{arrange:e=>`Płyta `+e.plate+` rozmieszczona`,fill:e=>`Płyta `+e.plate+` wypełniona`},checkTitle:`Sprawdź przed drukiem`,open_:{asked:`Poproszono OrcaSlicer o otwarcie tej kopii w nowym oknie, chyba że włączony jest tryb jednej instancji.`,dirty:`Jeśli kopia się nie otworzyła, zapisz lub odrzuć zmiany w OrcaSlicer, a potem otwórz ją ręcznie.`,later:`Zakończono, gdy panel był zamknięty. Kopia nie jest jeszcze otwarta.`,failed:`Nie udało się otworzyć automatycznie. Otwórz plik ręcznie.`,none:`Nie znaleziono OrcaSlicer, aby otworzyć kopię. Otwórz plik ręcznie.`},copied:`Skopiowano ścieżkę.`,close:`Zamknij`,savedTitle:`Zapisane kopie`,savedRecovery:`Folder odzyskiwania`,savedBusy:`Zamknij inne okna OrcaSlicer, aby sprawdzić, które kopie można przenieść.`,savedUnavailable:`Nie udało się sprawdzić zapisanych kopii. Sprawdź dostęp do folderu wtyczki i spróbuj ponownie.`,savedChanged:`Lista dostępnych kopii uległa zmianie. Sprawdź ją i potwierdź ponownie.`,savedMeta:t=>e(t.count)+` `+n(t.count,`kopia`,`kopie`,`kopii`)+`, `+e(x7(t.bytes))+` MB`,savedText:t=>`Kopie starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` można przenieść do folderu odzyskiwania. Otwarty projekt i ostatnia poprawnie utworzona kopia pozostaną tutaj. Najpierw sprawdź zmiany.`,savedRemove:t=>`Przenieś kopie starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` (`+e(t.old)+`)`,savedNone:t=>`Nie ma kopii starszych niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+`, które można przenieść.`,savedConfirmTitle:`Przenieść stare kopie?`,savedConfirmText:t=>`Przenieść `+e(t.old)+` `+n(t.old,`kopię`,`kopie`,`kopii`)+` starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` (`+e(x7(t.bytes))+` MB) do folderu odzyskiwania wtyczki? Aby zwolnić miejsce na dysku, ręcznie usuń pliki z tego folderu.`,savedConfirm:`Przenieś`,savedKeep:`Zachowaj`,savedRemoved:t=>`Przeniesiono `+e(t.count)+` `+n(t.count,`kopię`,`kopie`,`kopii`)+` (`+e(x7(t.bytes))+` MB).`,savedFailed:t=>`Nie udało się przenieść `+e(t.failed)+` `+n(t.failed,`kopii`,`kopii`,`kopii`)+`. Zamknij otwarte kopie i spróbuj ponownie.`,savedNothing:`Nic nie przeniesiono.`,notifications:`Powiadomienia`,copyFail:`Błąd kopiowania. Ścieżka zaznaczona. Użyj Ctrl+C. Na Macu ⌘C.`,req:`Wymagania`,reqBlocked:e=>`Rozmieść i Wypełnij są wyłączone: nie udało się wczytać `+e.names+`. Zobacz Wymagania poniżej.`,reqMissing:`Nie znaleziono`,reqWhy:`Potrzebne do pomiaru konturów części.`,reqFix:`OrcaSlicer instaluje je razem z wtyczką. Zainstaluj ponownie wtyczkę z Orca Cloud, aby OrcaSlicer znów zainstalował jej pakiety, a potem uruchom ponownie OrcaSlicer.`,reqCheck:`Sprawdź ponownie`,reqChecking:`Sprawdzanie…`}},ru:function(e,t){let n=T7,r=t=>e(t)+` `+n(t,`модель`,`модели`,`моделей`),i=t=>e(t)+` `+n(t,`копия`,`копии`,`копий`),a=e=>n(e,`добавлена`,`добавлено`,`добавлено`)+` `+i(e);return{title:`Organizer`,sub:`Shape-Aware Arrange: расставляет модели и заполняет стол по контуру каждой детали.`,spacingLabel:`Отступ между деталями`,spacingHelp:`Зазор между контуром каждой детали (вид сверху), краем стола и запретными зонами. Если модели печатаются по очереди, безопасная зона экструдера в Orca может его увеличить; результат об этом сообщит.`,goHelp:`Расставляет модели на столе и ничего не добавляет. Результат сохраняется в новый файл; ваш проект не меняется.`,fillHelp:`Сначала расставляет оригиналы, затем по очереди добавляет до 300 копий поместившихся деталей. Не поместившиеся детали перечислены отдельно.`,busyHint:`Задача выполняется. Дождитесь её завершения или отмените её, чтобы изменить эти настройки.`,adv:`Дополнительно`,advMeta:`вращение, копии, поле у края`,help:`Как это работает`,result:`Результат`,nothingYet:`Пока ничего не расставлено`,nothingYetText:`«Расставить» размещает модели на столе по их реальному контуру. «Заполнить» затем добавляет копии, пока они помещаются. Результат сохраняется в новый файл; ваш проект не меняется.`,again:`Новая расстановка`,statusOffline:`Нет ответа`,statusProblem:`Нет проекта`,statusReading:`Чтение…`,rotationLabel:`Вращение`,optAuto:`Любой угол`,optRight:`Сохранить угол или выровнять по осям стола`,copiesLabel:`Максимум копий при заполнении`,copiesHelp:`Заполнение остановится после этого числа копий или раньше, если стол заполнен. Оставьте поле пустым, чтобы заполнить стол (до 300).`,copiesEmpty:`Пока есть место`,marginLabel:`Поле у края стола`,marginHelp:`Дополнительное свободное место вдоль каждого края стола, сверх отступа, чтобы поместились юбка или кайма. 0 мм сохраняет обычную раскладку (до 50 мм).`,optKeep:`Не вращать`,rotationHelp:`В режиме «Любой угол» проверяются положения с шагом 1°. Выравнивание по осям сохраняет исходный угол или задаёт 0°, 90°, 180° или 270° относительно стола. Режим «Не вращать» сохраняет исходный угол.`,cancel:`Отмена`,cancelPending:`Отмена…`,open:`Открыть в OrcaSlicer`,openAgain:`Открыть снова`,copy:`Копировать путь`,retry:`Повторить`,retrying:`Повтор…`,foot:`Кайма, поддержки и юбка не учитываются. Проверьте стол перед печатью.`,barLabel:`Ход выполнения`,loadingLabel:`Загрузка проекта`,go:e=>`Расставить на столе `+e.plate,fill:e=>`Заполнить стол `+e.plate,goNone:`Расставить на текущем столе`,fillNone:`Заполнить текущий стол`,untitled:`без названия`,untitledProject:`Проект без названия`,ref:e=>e.name+`, стол `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · выбран стол `+e.plate+(e.objects==null?``:` · `+r(e.objects)+` в проекте`),ctxProblem:`Не удалось прочитать проект. Откройте проект в OrcaSlicer и повторите попытку.`,reading:`Чтение проекта…`,emptyProject:`В проекте нет моделей. Сначала добавьте детали на стол.`,starting:`Запуск…`,spacingErr:`Введите отступ 0 мм или больше.`,spacingPasteErr:`Вставьте число в миллиметрах с точностью до трёх знаков после запятой. Допустимо добавить только единицу mm.`,stale:e=>`Задача ниже относится к «`+e.ref+`», а не к текущему выбору.`,offline:`Organizer не отвечает.`,offlineHelp:`Проверьте, что он включён в разделе «Плагины» в OrcaSlicer. Повторная попытка выполняется автоматически.`,bridgeMissing:`Ожидание соединения с OrcaSlicer. Откройте Organizer в OrcaSlicer. Панель подключится автоматически.`,launchMissing:`Плагин не подтвердил запуск. Перед повторным запуском проверьте сохранённые копии.`,checkRun:`Проверить состояние`,phase:{read:`Чтение проекта…`,footprint:`Измерение контуров деталей`,place:`Размещение деталей`,patterns:`Перебор повторяющихся шаблонов`,fill:`Добавление копий`},plateLabel:e=>`Стол `+e.plate,countShort:t=>e(t.i+1)+` из `+e(t.n),count:t=>{if(t.n!=null)return e(t.i+1)+` из `+e(t.n)+(t.subject?` · `+t.subject:``);let r=t.count??0;return n(r,`Добавлена`,`Добавлено`,`Добавлено`)+` `+i(r)},cancelling:e=>e.ref+`: отмена…`,cancelled:e=>e.ref+`: отменено. Копия с расставленными деталями не сохранена и не открыта.`,cancelRemaining:e=>e.ref+`: отменено. Остался временный файл по пути`,retryCleanup:`Повторить удаление файла`,saving:e=>e.ref+`: сохранение расставленной копии…`,act:{arrange:`расставить модели`,fill:`заполнить стол`},failed:e=>e.ref+`: не удалось `+e.act+`.`,startFailed:e=>`Не удалось запустить: `+e.why,next:`Что делать: `,detailsLabel:`Технические подробности`,detailsCopy:`Копировать`,detailsCopied:`Скопировано`,err:{bad_number:[`Отступ должен быть числом не меньше 0 мм.`,`Введите значение, например 2, и повторите попытку.`],bad_step:[`Шаг вращения должен быть числом не меньше 0°.`,`Укажите шаг, например 15, или 0, чтобы сохранить ориентацию каждой детали, и повторите попытку.`],bad_res:[`Размер сетки должен быть числом больше 0 мм.`,`Укажите размер сетки, например `+e(.5)+`, и повторите попытку.`],bad_copies:t=>[`Количество копий должно быть целым числом от 1 до `+e(t.max)+`.`,`Введите число копий, например 10, или оставьте поле пустым, чтобы заполнить стол, и повторите попытку.`],bad_rotation:[`Можно сохранить угол, выровнять детали по осям стола или разрешить любой угол вращения.`,`Выберите один из трёх вариантов.`],selection_changed:[`Выбранный проект или стол изменился.`,`Проверьте текущий выбор и нажмите ещё раз.`],no_model:[`В файле проекта нет 3D-модели.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],bad_unit:e=>[`В проекте используются единицы `+e.unit+`; расставлять можно только модели в миллиметрах.`,`Переведите модель в миллиметры в OrcaSlicer, сохраните её и повторите попытку.`],no_build:[`В файле проекта нет раздела build.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],bad_settings:e=>[e.whole?`В файле проекта есть настройка, значение которой не является числом.`:`В проекте есть недопустимое значение параметра.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],build_layout:[`Структуру файла проекта нельзя безопасно изменить.`,`Сохраните проект в OrcaSlicer заново (файл будет перезаписан) и повторите попытку.`],plate_missing:e=>[`Стола `+e.plate+` нет в списке столов проекта.`,`Выберите существующий стол и повторите попытку.`],plate_gone:e=>[`Стола `+e.plate+` нет: в проекте `+e.plates+` `+n(e.plates,`стол`,`стола`,`столов`)+`.`,`Выберите один из существующих столов и повторите попытку.`],plate_locked:e=>[`Стол `+e.plate+` заблокирован в OrcaSlicer.`,`Разблокируйте стол в OrcaSlicer и повторите попытку.`],plate_empty:e=>[`На столе `+e.plate+` нет моделей для печати.`,`Выберите другой стол или добавьте детали на этот.`],bed_small:t=>[`Стол меньше сетки `+e(t.res)+` мм, по которой размещаются детали.`,`Проверьте форму стола принтера в OrcaSlicer.`],spacing_large:t=>[`При отступе `+e(t.spacing)+` мм на этом столе не остаётся места.`,`Введите отступ меньше `+e(t.limit)+` мм и повторите попытку.`],bad_margin:t=>[`Поле у края стола должно быть числом от 0 до `+e(t.max)+` мм.`,`Введите значение, например 5, или 0 без поля, и повторите попытку.`],margin_large:t=>[`При поле у края `+e(t.margin)+` мм на этом столе не остаётся места.`,`Введите поле меньше `+e(t.limit)+` мм или уменьшите отступ и повторите попытку.`],clearance_large:t=>[`Модели печатаются по очереди, а безопасная зона экструдера радиусом `+e(t.clearance)+` мм не оставляет места на этом столе.`,`Укажите в настройках принтера радиус безопасной зоны экструдера меньше `+e(t.limit)+` мм или печатайте послойно и повторите попытку.`],missing_requirements:e=>[`Для «Расставить» и «Заполнить» нужны компоненты: `+e.names+`. Их не удалось загрузить.`,`Переустановите плагин из Orca Cloud, перезапустите OrcaSlicer и повторите попытку.`],unexpected:[`Произошла непредвиденная ошибка.`,`Повторите попытку. Если ошибка повторяется, подробности ниже помогут найти причину.`]},saveBusy:`Другое окно использует папку с копиями. Когда оно закончит, повторите размещение или заполнение стола.`,saveFailed:e=>e.ref+`: не удалось сохранить расставленную копию.\n"
    "Ничего не открыто; предыдущие копии не изменились.`,res:{placed:e=>n(e.placed,`Размещена`,`Размещено`,`Размещено`)+` `+r(e.placed)+`.`,added:e=>`Стол заполнен: `+a(e.added)+(e.per?` (`+e.per+`).`:`.`),limit:t=>`Достигнут предел в `+e(t.max)+` `+n(t.max,`копию`,`копии`,`копий`)+`.`,tower:`Под черновую башню с каймой оставлено место примерного размера. Её реальный размер станет известен только после нарезки: проверьте его в Orca.`,clearance:t=>`Печать моделей по очереди: между деталями оставлено `+e(t.clearance)+` мм безопасного зазора по XY. Высоту и порядок печати по-прежнему проверяет Orca.`,keep:`Вращение было выключено: все детали сохранили ориентацию.`,right:`Детали сохранили исходный угол или были выровнены по осям стола.`,unplaced:e=>`Не поместились (вынесены за пределы стола): `+e.names},resWhat:{arrange:e=>`Стол `+e.plate+`: модели расставлены`,fill:e=>`Стол `+e.plate+` заполнен`},checkTitle:`Проверьте перед печатью`,open_:{asked:`OrcaSlicer получил запрос на открытие этой копии в новом окне, если не включён режим одного экземпляра.`,dirty:`Если копия не открылась, сохраните или отмените изменения в OrcaSlicer, затем откройте её вручную.`,later:`Завершено, пока панель была закрыта. Копия ещё не открыта.`,failed:`Не удалось открыть автоматически. Откройте файл вручную.`,none:`Не удалось найти OrcaSlicer, чтобы открыть копию. Откройте файл вручную.`},copied:`Путь скопирован.`,close:`Закрыть`,savedTitle:`Сохранённые копии`,savedRecovery:`Папка восстановления`,savedBusy:`Закройте другие окна OrcaSlicer, чтобы проверить, какие копии можно переместить.`,savedUnavailable:`Не удалось проверить сохранённые копии. Проверьте доступ к папке плагина и повторите попытку.`,savedChanged:`Список доступных копий изменился. Проверьте его и подтвердите снова.`,savedMeta:t=>i(t.count)+`, `+e(x7(t.bytes))+` МБ`,savedText:t=>`Копии старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` можно переместить в папку восстановления. Открытый проект и последняя успешно созданная копия останутся здесь. Сначала проверьте изменения.`,savedRemove:t=>`Переместить копии старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` (`+e(t.old)+`)`,savedNone:t=>`Нет доступных для перемещения копий старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+`.`,savedConfirmTitle:`Переместить старые копии?`,savedConfirmText:t=>`Переместить `+e(t.old)+` `+n(t.old,`копию`,`копии`,`копий`)+` старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` (`+e(x7(t.bytes))+` МБ) в папку восстановления плагина? Чтобы освободить место на диске, удалите файлы из этой папки вручную.`,savedConfirm:`Переместить`,savedKeep:`Оставить`,savedRemoved:t=>`Перемещено `+e(t.count)+` `+n(t.count,`копия`,`копии`,`копий`)+` (`+e(x7(t.bytes))+` МБ).`,savedFailed:t=>`Не удалось переместить `+e(t.failed)+` `+n(t.failed,`копию`,`копии`,`копий`)+`. Закройте открытые копии и повторите попытку.`,savedNothing:`Ничего не перемещено.`,notifications:`Уведомления`,copyFail:`Путь не скопирован, но выделен. Нажмите Ctrl+C (⌘C на Mac).`,req:`Требования`,reqBlocked:e=>`«Расставить» и «Заполнить» отключены: не удалось загрузить `+e.names+`. См. «Требования» ниже.`,reqMissing:`Не найдено`,reqWhy:`Нужно для измерения контуров деталей.`,reqFix:`OrcaSlicer устанавливает это вместе с плагином. Переустановите плагин из Orca Cloud, чтобы OrcaSlicer заново установил его пакеты, затем перезапустите OrcaSlicer.`,reqCheck:`Проверить снова`,reqChecking:`Проверка…`}}},s9=new Map;function c9(e){let t=s9.get(e);return t||(t=o9[e](a9(e),function(e){let t=new Intl.PluralRules(n9[e]);return(e,n,r)=>t.select(e)===`one`?n:r}(e)),s9.set(e,t)),t}var l9=c9(`en`);function u9(){let e=globalThis.orca;return!e||typeof e.postMessage!=`function`||typeof e.onMessage!=`function`?null:e}X();var d9={key:0,class:`saved-section`},f9={key:0,id:`saved-unavailable`,class:`oui-meta`,role:`status`},p9={class:`saved-body`},m9={class:`oui-meta`},h9={key:0,class:`oui-meta`},g9={key:2,id:`saved-none`,class:`oui-meta`},_9={key:2,id:`saved-recovery`,class:`oui-meta`,role:`status`},v9=z({__name:`SavedCopies`,setup(e){let{s:t,state:n,removeCopies:r,offerChanged:i}=p7(),a=F(!1),o=F(``);function s(){o.value=n.saved?.token??``,a.value=!!o.value}function c(){a.value=!1,r(o.value)}return R(()=>n.saved?.token,e=>{a.value&&o.value!==e&&(a.value=!1,i())}),(e,r)=>I(n).savedUnavailable||I(n).saved?.count||I(n).recovery?(V(),H(`div`,d9,[I(n).savedUnavailable?(V(),H(`p`,f9,N(I(t).savedUnavailable),1)):I(n).saved&&I(n).saved.count>0?(V(),U(I(o_),{key:1,id:`saved`,title:I(t).savedTitle,meta:I(t).savedMeta(I(n).saved)},{default:L(()=>[W(`div`,p9,[W(`p`,m9,N(I(t).savedText({days:I(n).saved.days})),1),I(n).saved.busy?(V(),H(`p`,h9,N(I(t).savedBusy),1)):I(n).saved.old>0&&I(n).saved.token?(V(),U(ny,{key:1,id:`saved-remove`,class:`saved-remove`,type:`button`,severity:`secondary`,size:`small`,label:I(t).savedRemove({old:I(n).saved.old,days:I(n).saved.days}),onClick:s},null,8,[`label`])):(V(),H(`p`,g9,N(I(t).savedNone({days:I(n).saved.days})),1))]),J(I(t8),{visible:a.value,\"onUpdate:visible\":r[0]||=e=>a.value=e,class:`saved-confirm`,title:I(t).savedConfirmTitle,\"confirm-label\":I(t).savedConfirm,\"cancel-label\":I(t).savedKeep,danger:``,onConfirm:c},{default:L(()=>[W(`p`,null,N(I(t).savedConfirmText({old:I(n).saved.old,bytes:I(n).saved.old_bytes,days:I(n).saved.days})),1)]),_:1},8,[`visible`,`title`,`confirm-label`,`cancel-label`])]),_:1},8,[`title`,`meta`])):K(``,!0),I(n).recovery?(V(),H(`p`,_9,[G(N(I(t).savedRecovery),1),r[1]||=W(`br`,null,null,-1),W(`code`,null,N(I(n).recovery),1)])):K(``,!0)])):K(``,!0)}}),y9=(e,t)=>{let n=e.__vccOpts||e;for(let[e,r]of t)n[e]=r;return n},b9=y9(v9,[[`__scopeId`,`data-v-a6ce5179`]]);X();var x9={id:`spacing-label`,for:`spacing`},S9=[`id`],C9={class:`actions`},w9={class:`more-body`},T9={class:`rotation`,\"aria-describedby\":`rotation-help`},E9={id:`rotation-label`},eS={id:`rotation-help`},tS=[`for`],nS={class:`oui-field`},rS={class:`labelled`},iS={for:`copies`},aS={id:`copies-help`},oS={class:`oui-field`},sS={class:`labelled`},cS={for:`margin`},lS={id:`margin-help`},uS={class:`more-body`},dS={id:`subtitle`,class:`oui-meta`},fS={class:`terms`},pS={id:`spacing-help`,class:`oui-meta`},mS={id:`go-help`,class:`oui-meta`},hS={id:`fill-help`,class:`oui-meta`},gS={key:1,class:`reqs`,\"aria-labelledby\":`req`},_S={id:`req`,class:`reqs-title`},vS=[`data-req`],yS={class:`oui-meta fix`},bS={key:2,id:`busy-hint`,class:`oui-sr`},xS={id:`foot`,class:`foot`},SS=y9(z({__name:`ArrangeForm`,setup(e){let{s:t,lang:n,state:r,goLabel:i,fillLabel:a,blockedBy:o,blockedText:s,ctxProblem:c,run:l,recheck:u,setSpacing:d,rejectPaste:f,setRotation:p,setCopies:m,setMargin:h}=p7(),g=Y(()=>r9(n.value)),_=Y(()=>new Intl.NumberFormat(g.value).formatToParts(1.5).find(e=>e.type===`decimal`)?.value??`.`);function v(e){e.key===`.`&&_.value!==`.`&&(e.preventDefault(),e.stopPropagation(),e.target?.dispatchEvent(new KeyboardEvent(`keypress`,{key:_.value,bubbles:!0,cancelable:!0})))}function y(e){if(/^(?:\\d+|\\d*[.,]\\d{1,3})$/.test(e))return Number(e.replace(`,`,`.`));let t=new Intl.NumberFormat(g.value).formatToParts(12345.6).find(e=>e.type===`group`)?.value;if(!t)return NaN;let[n,r,i]=e.split(_.value);if(i!==void 0||r!==void 0&&!/^\\d{1,3}$/.test(r))return NaN;let a=n.split(t.trim()?t:/[ \\u00a0\\u202f]/);return a.length<2||!/^\\d{1,3}$/.test(a[0])||a.slice(1).some(e=>!/^\\d{3}$/.test(e))?NaN:Number(a.join(``)+(r?`.`+r:``))}function b(e){e.preventDefault(),e.stopPropagation();let t=y((e.clipboardData?.getData(`text`)??``).trim().replace(/\\s*mm$/i,``));e.target instanceof HTMLInputElement&&(e.target.value=Number.isFinite(t)?t.toLocaleString(g.value)+` mm`:``),Number.isFinite(t)?d(t):f()}let x=Y(()=>[{value:`auto`,label:t.value.optAuto},{value:`right`,label:t.value.optRight},{value:`keep`,label:t.value.optKeep}]),S=Y(()=>({pcInputText:{root:{\"aria-describedby\":r.validation?`spacing-error spacing-help`:`spacing-help`}}})),C=Y(()=>o.value===`req-hint`?s.value:o.value===`context-problem`?c.value:o.value===`offline`?t.value.offline:``),w=e=>[e,C.value?o.value+`-reason`:o.value].filter(Boolean).join(` `),T=Y(()=>!!o.value),ee=Y(()=>r.requirements.filter(e=>e.status===`missing`));return(e,n)=>(V(),H(`form`,{class:`form`,novalidate:``,onSubmit:n[3]||=dm(()=>{},[`prevent`])},[W(`div`,{class:`oui-field`,onKeypressCapture:v,onPasteCapture:b},[W(`label`,x9,N(I(t).spacingLabel),1),J(h5,{\"input-id\":`spacing`,\"model-value\":I(r).spacing,min:0,step:.5,\"min-fraction-digits\":0,\"max-fraction-digits\":3,locale:g.value,suffix:` mm`,\"show-buttons\":``,disabled:I(r).busy,invalid:I(r).spacingInvalid,pt:S.value,title:I(t).spacingHelp,fluid:``,\"onUpdate:modelValue\":I(d)},null,8,[`model-value`,`locale`,`disabled`,`invalid`,`pt`,`title`,`onUpdate:modelValue`]),I(r).validation?(V(),U(_7,{key:0,id:`spacing-error`,severity:`error`,closable:!1},{default:L(()=>[G(N(I(r).pasteError?I(t).spacingPasteErr:I(t).spacingErr),1)]),_:1})):K(``,!0)],32),C.value?(V(),H(`span`,{key:0,id:I(o)+`-reason`,class:`oui-sr`},N(C.value),9,S9)):K(``,!0),W(`div`,C9,[J(ny,{id:`go`,label:I(i),disabled:T.value,\"aria-describedby\":w(`go-help`),title:I(t).goHelp,onClick:n[0]||=e=>I(l)(`arrange`)},{icon:L(()=>[J(I(uh),{icon:I(Th),size:14},null,8,[`icon`])]),_:1},8,[`label`,`disabled`,`aria-describedby`,`title`]),J(ny,{id:`fill`,label:I(a),severity:`secondary`,disabled:T.value,\"aria-describedby\":w(`fill-help`),title:I(t).fillHelp,onClick:n[1]||=e=>I(l)(`fill`)},{icon:L(()=>[J(I(uh),{icon:I(sg),size:14},null,8,[`icon`])]),_:1},8,[`label`,`disabled`,`aria-describedby`,`title`])]),J(I(o_),{id:`adv`,class:`more`,title:I(t).adv,meta:I(t).advMeta},{default:L(()=>[W(`div`,w9,[W(`fieldset`,T9,[W(`legend`,E9,N(I(t).rotationLabel),1),J(I(E8),{class:`hint`,label:I(t).rotationLabel},{default:L(()=>[W(`span`,eS,N(I(t).rotationHelp),1)]),_:1},8,[`label`]),(V(!0),H(q,null,lo(x.value,e=>(V(),H(`div`,{key:e.value,class:`choice`},[J(b7,{\"model-value\":I(r).rotation,\"input-id\":`rotation-`+e.value,name:`rotation`,value:e.value,disabled:I(r).busy,\"onUpdate:modelValue\":I(p)},null,8,[`model-value`,`input-id`,`value`,`disabled`,`onUpdate:modelValue`]),W(`label`,{for:`rotation-`+e.value},N(e.label),9,tS)]))),128))]),W(`div`,nS,[W(`div`,rS,[W(`label`,iS,N(I(t).copiesLabel),1),J(I(E8),{label:I(t).copiesLabel},{default:L(()=>[W(`span`,aS,N(I(t).copiesHelp),1)]),_:1},8,[`label`])]),J(h5,{\"input-id\":`copies`,\"model-value\":I(r).copies,min:1,max:I(300),\"max-fraction-digits\":0,\"use-grouping\":!1,disabled:I(r).busy,pt:{pcInputText:{root:{\"aria-describedby\":`copies-help`}}},placeholder:I(t).copiesEmpty,\"show-buttons\":``,fluid:``,\"onUpdate:modelValue\":I(m)},null,8,[`model-value`,`max`,`disabled`,`placeholder`,`onUpdate:modelValue`])]),W(`div`,oS,[W(`div`,sS,[W(`label`,cS,N(I(t).marginLabel),1),J(I(E8),{label:I(t).marginLabel},{default:L(()=>[W(`span`,lS,N(I(t).marginHelp),1)]),_:1},8,[`label`])]),J(h5,{\"input-id\":`margin`,\"model-value\":I(r).margin,min:0,max:I(50),step:1,\"min-fraction-digits\":0,\"max-fraction-digits\":1,locale:g.value,suffix:` mm`,disabled:I(r).busy,pt:{pcInputText:{root:{\"aria-describedby\":`margin-help`}}},\"show-buttons\":``,fluid:``,\"onUpdate:modelValue\":I(h)},null,8,[`model-value`,`max`,`locale`,`disabled`,`onUpdate:modelValue`])])])]),_:1},8,[`title`,`meta`]),J(I(o_),{id:`help`,class:`more`,title:I(t).help},{default:L(()=>[W(`div`,uS,[W(`p`,dS,N(I(t).sub),1),W(`dl`,fS,[W(`dt`,null,N(I(t).spacingLabel),1),W(`dd`,pS,N(I(t).spacingHelp),1),W(`dt`,null,N(I(i)),1),W(`dd`,mS,N(I(t).goHelp),1),W(`dt`,null,N(I(a)),1),W(`dd`,hS,N(I(t).fillHelp),1)])])]),_:1},8,[`title`]),J(b9,{class:`more`}),ee.value.length?(V(),H(`section`,gS,[W(`h2`,_S,N(I(t).req),1),J(I(wx),{\"check-label\":I(r).rechecking?I(t).reqChecking:I(t).reqCheck,checking:I(r).rechecking,onCheck:n[2]||=e=>I(u)()},{default:L(()=>[(V(!0),H(q,null,lo(ee.value,e=>(V(),H(`div`,{key:e.id,class:`req`,\"data-req\":e.id},[J(I(yx),{name:e.name,why:I(t).reqWhy,status:`missing`,\"status-label\":I(t).reqMissing},null,8,[`name`,`why`,`status-label`]),e.detail?(V(),U(I(vg),{key:0,label:I(t).detailsLabel,text:e.detail,\"copy-label\":I(t).detailsCopy,\"copied-label\":I(t).detailsCopied},null,8,[`label`,`text`,`copy-label`,`copied-label`])):K(``,!0)],8,vS))),128)),W(`p`,yS,N(I(t).reqFix),1)]),_:1},8,[`check-label`,`checking`])])):K(``,!0),I(r).busy?(V(),H(`p`,bS,N(I(t).busyHint),1)):K(``,!0),W(`p`,xS,[J(I(uh),{icon:I(fg),size:14,tone:`warn`},null,8,[`icon`]),W(`span`,null,N(I(t).foot),1)])],32))}}),[[`__scopeId`,`data-v-1c6adcee`]]);X();var CS=[`aria-label`],wS=y9(z({__name:`JobProgress`,setup(e){let{s:t,state:n,percent:r,jobView:a,countText:o,cancel:s}=p7();return(e,c)=>I(n).busy?(V(),H(`section`,{key:0,id:`job`,class:i([`job`,{\"count-detail\":I(r)==null}]),\"aria-label\":I(t).barLabel},[J(I(g8),{compact:``,name:I(a).name,progress:I(r),\"progress-label\":I(t).barLabel,count:I(a).figure,detail:I(a).detail,\"progress-text\":I(o)||void 0},{status:L(()=>[J(I(b8),{state:`busy`,label:I(a).phase},null,8,[`label`])]),actions:L(()=>[J(ny,{id:`cancel`,label:I(n).cancelling?I(t).cancelPending:I(t).cancel,severity:`secondary`,\"aria-disabled\":I(n).cancelling,\"aria-busy\":I(n).cancelling,fluid:``,onClick:c[0]||=e=>I(s)()},{icon:L(()=>[J(I(uh),{icon:I(pg),size:14},null,8,[`icon`])]),_:1},8,[`label`,`aria-disabled`,`aria-busy`])]),_:1},8,[`name`,`progress`,`progress-label`,`count`,`detail`,`progress-text`])],10,CS)):K(``,!0)}}),[[`__scopeId`,`data-v-f6b12717`]]);X();var TS=[`title`,`aria-busy`],ES=[`aria-label`],eC={class:`oui-sr`},tC={class:`context-where`,\"aria-hidden\":`true`},nC={class:`context-name oui-truncate`},rC=z({__name:`PanelHeader`,setup(e){let{s:t,state:n,ctxText:r,ctxProblem:i,plateText:a,projectName:o,loading:s,again:c}=p7();return(e,l)=>(V(),U(I(Ch),{name:I(t).title},uo({mark:L(()=>[l[1]||=W(`svg`,{viewBox:`0 0 24 24`,fill:`currentColor`},[W(`path`,{\"fill-rule\":`evenodd`,d:`M5.5 2.2h13a3.3 3.3 0 0 1 3.3 3.3v13a3.3 3.3 0 0 1-3.3 3.3h-13a3.3 3.3 0 0 1-3.3-3.3v-13a3.3 3.3 0 0 1 3.3-3.3zm0 1.5a1.8 1.8 0 0 0-1.8 1.8v13a1.8 1.8 0 0 0 1.8 1.8h13a1.8 1.8 0 0 0 1.8-1.8v-13a1.8 1.8 0 0 0-1.8-1.8z`}),W(`rect`,{x:`4.7`,y:`4.7`,width:`9.3`,height:`9.5`}),W(`rect`,{x:`14.8`,y:`4.7`,width:`4.5`,height:`9.5`}),W(`rect`,{x:`4.7`,y:`15`,width:`4.5`,height:`4.3`}),W(`rect`,{x:`10`,y:`15`,width:`9.3`,height:`4.3`})],-1)]),status:L(()=>[W(`span`,{id:`context`,class:`context oui-truncate`,title:I(s)?I(t).loadingLabel:I(r),\"aria-busy\":I(s)},[I(n).offline?(V(),U(I(b8),{key:0,state:`offline`,label:I(t).statusOffline},null,8,[`label`])):I(s)?(V(),H(q,{key:1},[J(I(b8),{state:`connecting`,label:I(t).statusReading},null,8,[`label`]),W(`span`,{id:`loading`,class:`oui-sr`,role:`progressbar`,\"aria-label\":I(t).loadingLabel},null,8,ES)],64)):I(i)?(V(),U(I(b8),{key:2,state:`warn`,label:I(t).statusProblem},null,8,[`label`])):I(a)?(V(),H(q,{key:3},[W(`span`,eC,N(I(r)),1),W(`span`,tC,[W(`strong`,nC,N(I(o)),1),G(` · `+N(I(a)),1)])],64)):(V(),H(q,{key:4},[G(N(I(r)),1)],64))],8,TS)]),_:2},[I(n).resultVisible&&!I(n).formOpen&&!I(n).busy?{name:`actions`,fn:L(()=>[J(ny,{id:`again`,class:`again`,\"aria-label\":I(t).again,title:I(t).again,severity:`secondary`,size:`small`,onClick:l[0]||=e=>I(c)()},{icon:L(()=>[J(I(uh),{icon:I(Th),size:14},null,8,[`icon`])]),_:1},8,[`aria-label`,`title`])]),key:`0`}:void 0]),1032,[`name`]))}});X();var iC={id:`offline-text`},aC=y9(z({__name:`PanelNotices`,setup(e){let{s:t,state:n,staleText:r,ctxProblem:i,ctxDetail:a,blockedText:o,empty:s,retry:c,poll:l}=p7();return(e,u)=>(V(),H(q,null,[J(I(Eg),{show:I(n).offline,id:`offline`,tone:`error`,title:I(t).offline,dismissible:!I(n).bridgeMissing,\"dismiss-key\":`offline:${I(n).offlineAt}`,\"close-label\":I(t).close},{actions:L(()=>[J(ny,{id:`retry`,label:I(n).retrying?I(t).retrying:I(t).retry,severity:`secondary`,text:``,size:`small`,loading:I(n).retrying,onClick:u[0]||=e=>I(c)()},{icon:L(()=>[J(I(uh),{icon:I(dg),size:14},null,8,[`icon`])]),_:1},8,[`label`,`loading`])]),default:L(()=>[W(`span`,iC,N(I(n).bridgeMissing?I(t).bridgeMissing:I(t).offlineHelp),1)]),_:1},8,[`show`,`title`,`dismissible`,`dismiss-key`,`close-label`]),J(I(Eg),{show:I(n).launchMissing,id:`launch-missing`,tone:`warn`,title:I(t).launchMissing},{actions:L(()=>[J(ny,{id:`check-run`,label:I(t).checkRun,severity:`secondary`,text:``,size:`small`,onClick:u[1]||=e=>I(l)()},null,8,[`label`])]),_:1},8,[`show`,`title`]),J(I(Eg),{show:!!I(i),id:`context-problem`,class:`context-problem`,tone:`warn`,role:`alert`,title:I(i),dismissible:``,\"dismiss-key\":`ctx-problem:${I(a)}`,\"close-label\":I(t).close,details:I(a),\"details-label\":I(t).detailsLabel,\"copy-label\":I(t).detailsCopy,\"copied-label\":I(t).detailsCopied},null,8,[`show`,`title`,`dismiss-key`,`close-label`,`details`,`details-label`,`copy-label`,`copied-label`]),J(I(Eg),{show:I(s),id:`empty`,tone:`info`,title:I(t).emptyProject},null,8,[`show`,`title`]),J(I(Eg),{show:!!I(o),id:`req-hint`,tone:`warn`,title:I(o),dismissible:``,\"dismiss-key\":`req:${I(o)}`,\"close-label\":I(t).close},null,8,[`show`,`title`,`dismiss-key`,`close-label`]),J(I(Eg),{show:!!(I(n).stale||I(n).staleRef),id:`stale`,tone:`warn`,title:I(r),dismissible:``,\"dismiss-key\":`stale:${I(r)}`,\"close-label\":I(t).close},null,8,[`show`,`title`,`dismiss-key`,`close-label`])],64))}}),[[`__scopeId`,`data-v-23309bff`]]);X();var oC={key:0,class:`outcome`,\"aria-hidden\":`true`},sC={key:1,class:`checks`},cC={id:`checks-title`,class:`checks-title`},lC={\"aria-labelledby\":`checks-title`},uC=[`data-i`],dC=[`data-i`],fC=y9(z({__name:`ResultCard`,setup(e){let{s:t,state:n,statusView:r,result:i,open:a,pathCopied:o}=p7(),s=Y(()=>r.value.lines.map((e,t)=>({...e,index:t}))),c=(...e)=>s.value.filter(t=>e.includes(t.kind)),l=Y(()=>c(`check`)),u=Y(()=>c(`note`)),d=Y(()=>c(`open`)[0]),f={asked:`pending`,later:`idle`,dirty:`warn`,failed:`warn`,none:`warn`},p=Y(()=>i.value.open===`failed`||i.value.open===`none`),m=Y(()=>i.value.open===`asked`),h=()=>typeof navigator<`u`&&!!navigator.clipboard&&typeof navigator.clipboard.writeText==`function`,g=()=>({open:m.value?t.value.openAgain:t.value.open,copyPath:h()?t.value.copy:void 0,copied:t.value.copied}),_=Y(()=>!r.value.error&&!!(n.stale||n.staleRef)),v=Y(()=>_.value?c(`main`,`info`):[]),y=Y(()=>_.value?c(`warn`):[]);return(e,r)=>I(n).resultVisible?(V(),U(I(l5),{id:`result`,key:I(n).path??``,class:`result`,title:I(i).name,file:I(i).file,meta:I(i).meta,path:I(n).path,failed:p.value||!h(),labels:g(),asked:m.value,bare:``,\"open-id\":`open`,onOpen:r[0]||=e=>I(a)(),onCopied:I(o)},uo({default:L(()=>[v.value.length||y.value.length?(V(),H(`div`,oC,[(V(!0),H(q,null,lo(v.value,e=>(V(),H(`p`,{key:e.key},N(e.text),1))),128)),(V(!0),H(q,null,lo(y.value,e=>(V(),U(I(b8),{key:e.key,state:`warn`,variant:`plain`},{default:L(()=>[G(N(e.text),1)]),_:2},1024))),128))])):K(``,!0),l.value.length?(V(),H(`div`,sC,[W(`p`,cC,[J(I(uh),{icon:I(fg),size:14,tone:`warn`},null,8,[`icon`]),G(N(I(t).checkTitle),1)]),W(`ul`,lC,[(V(!0),H(q,null,lo(l.value,e=>(V(),H(`li`,{key:e.key,\"data-i\":e.index},N(e.text),9,uC))),128))])])):K(``,!0),(V(!0),H(q,null,lo(u.value,e=>(V(),H(`p`,{key:e.key,class:`note`,\"data-i\":e.index},N(e.text),9,dC))),128))]),_:2},[d.value?{name:`status`,fn:L(()=>[J(I(b8),{id:`open-status`,state:f[I(i).open??`later`],variant:`plain`,\"data-i\":d.value.index},{default:L(()=>[G(N(d.value.text),1)]),_:1},8,[`state`,`data-i`])]),key:`0`}:void 0]),1032,[`title`,`file`,`meta`,`path`,`failed`,`labels`,`asked`,`onCopied`])):K(``,!0)}}),[[`__scopeId`,`data-v-63b7d02b`]]);X();var pC=[`aria-busy`],mC=[`data-i`],hC=[`data-i`],gC=[`data-i`],_C=[`data-i`],vC=y9(z({__name:`StatusBlock`,setup(e){let{s:t,state:n,statusView:r,retryCleanup:a}=p7(),o=e=>({head:e[0],rest:e.slice(1)}),s=Y(()=>r.value.lines.map((e,t)=>({...e,index:t}))),c=Y(()=>r.value.error),l=Y(()=>n.status?.kind===`job`&&n.status.msg?.remaining),u=Y(()=>s.value.filter(e=>e.kind===`main`||e.kind===`cause`||e.kind===`next`||e.kind===`info`)),d=Y(()=>s.value.filter(e=>e.kind===`warn`)),f=Y(()=>s.value.filter(e=>e.kind!==`detail`)),p=Y(()=>s.value.find(e=>e.kind===`detail`)),m=Y(()=>n.resultVisible&&!c.value&&!!(n.stale||n.staleRef)),h=(e,t=``)=>`status:${e}:${n.job??``}:${t}`;return R(Y(()=>c.value?[]:d.value.map(e=>h(`warn`,e.text))),(e,t)=>t.filter(t=>!e.includes(t)).forEach(e=>{try{sessionStorage.removeItem(`oui-banner:`+e)}catch{}})),(e,r)=>(V(),H(q,null,[W(`div`,{id:`status`,class:i([`status`,{\"oui-sr\":I(n).busy||m.value}]),role:`status`,\"aria-live\":`polite`,\"aria-atomic\":`true`,\"aria-busy\":I(n).busy},[I(n).busy||m.value?(V(!0),H(q,{key:0},lo([...u.value,...d.value],e=>(V(),H(`span`,{key:e.key,\"data-i\":e.index,class:`line`},N(e.text),9,mC))),128)):(V(),H(q,{key:1},[J(I(Eg),{show:!c.value&&u.value.length>0,role:`none`,tone:I(n).resultVisible?`success`:`neutral`,title:o(u.value).head?.text??``,\"data-i\":o(u.value).head?.index,dismissible:!l.value,\"dismiss-key\":h(`outcome`,o(u.value).head?.text),\"close-label\":I(t).close},uo({_:2},[o(u.value).rest.length?{name:`default`,fn:L(()=>[(V(!0),H(q,null,lo(o(u.value).rest,e=>(V(),H(`span`,{key:e.key,class:i([`line`,e.kind]),\"data-i\":e.index},N(e.text),11,hC))),128))]),key:`0`}:void 0,l.value?{name:`actions`,fn:L(()=>[J(ny,{id:`retry-cleanup`,label:I(t).retryCleanup,severity:`secondary`,text:``,size:`small`,onClick:r[0]||=e=>I(a)()},null,8,[`label`])]),key:`1`}:void 0]),1032,[`show`,`tone`,`title`,`data-i`,`dismissible`,`dismiss-key`,`close-label`]),(V(!0),H(q,null,lo(d.value,e=>(V(),U(I(Eg),{key:e.key,show:!c.value,role:`none`,tone:`warn`,title:e.text,\"data-i\":e.index,dismissible:``,\"dismiss-key\":h(`warn`,e.text),\"close-label\":I(t).close},null,8,[`show`,`title`,`data-i`,`dismiss-key`,`close-label`]))),128))],64))],10,pC),J(I(Eg),{show:c.value,id:`status-error`,tone:`error`,title:o(f.value).head?.text??``,\"data-i\":o(f.value).head?.index,dismissible:``,\"dismiss-key\":`${h(`error`,o(f.value).head?.text)}:${I(n).errorSeq}`,\"close-label\":I(t).close,details:p.value?.text,\"details-label\":I(t).detailsLabel,\"copy-label\":I(t).detailsCopy,\"copied-label\":I(t).detailsCopied},uo({_:2},[o(f.value).rest.length?{name:`default`,fn:L(()=>[(V(!0),H(q,null,lo(o(f.value).rest,e=>(V(),H(`span`,{key:e.key,class:i([`line`,e.kind]),\"data-i\":e.index},N(e.text),11,gC))),128))]),key:`0`}:void 0,p.value?{name:`details`,fn:L(()=>[W(`span`,{\"data-i\":p.value.index},N(p.value.text),9,_C)]),key:`1`}:void 0]),1032,[`show`,`title`,`data-i`,`dismiss-key`,`close-label`,`details`,`details-label`,`copy-label`,`copied-label`])],64))}}),[[`__scopeId`,`data-v-ea86d963`]]),yC=`data:image/webp;base64,UklGRnoJAABXRUJQVlA4WAoAAAAQAAAAPwEAPwEAQUxQSOkAAAARgFpt2/LmCeu4fFsENmCVCbAzcIcgG1vHEHZl/G1lZX5XZm7YP8UnIiYAABzBSeuzRdbblYzBQP+4/dki7Is15Opj1j9bpH0adgIwpRZvH4ddwHSLubdRRJrUac37ii3uXqdt8rQWWuwt02eDPq/0OaNPlT5l+atEn136nNKnLP/Jf/Lfb3AN+tzQ5/vvCX1K9CnLf/Kf/Cf/yX/yn/wn/8l/8p/8J//Jf/Kf/Cf/yX/y3w+UyjN75ufI85JNXXPn0HhmqXObAkyJOI/DLgCmRJunYSd6zVSTMm/WkAsDI0WbLp/WSAAcBgBWUDggaggAADBCAJ0BKkABQAE+YTCWRyQjIqEjtepIgAwJZ27dXWA646poWyjZ6dAH5gPOA9HnoAf1XqY/6X6gHlve05kZ3oOz7jtTc7qtOJVbN/4KH+ybDxxEiKBLAIvn1E6DlyRNVFlGy9NQnApqosrbEzolQphWGhsUCR3caiEHcVjPGXw4KqKWe/9EAflkKh1UPs+FElX2QBL5K8WDYiO5kA7CxcQtkoIpVLy1WYLVjOJvRru0Nn8s9pAA7qngy6zhmF8RRxzzolURsHbCAcpWtt2JhKY9EAY7Grv/iGL6Ll6IBYn02OzJraLXqSFfD0O4qPgT6DLfrOAA8meS/Pe418Pu3RlsiRCtRymolhp8QZZWiIlIVHHVQIdyIpQGXkKZMpFRoNqtjytobfHnkC8mZ16OLtUDkhCUud7UWVYm5Yck5tk911kALbYGGS6lJnNBwK+XwRFjBpNnRXLQ8KyUfT4A8Buo45eTwFvJU8jE3UwvrW3fap4ALGSuQ6bsRucFwudMaJceArE4FXiAhm/ATNAtmwtG0ly6M9PkwESJunrwbjVBsxIm46oJNL9bIGvnES2N3zWCQOtPvgNbAF9aMtCozBoEYnDY5WHgn+IWNJQTHjur8QxL6fMXEi7NlrUHvbi/iAosxo9XcX69ioyj5E5i8qjuL9dz4zfOw4uGlFK4T/GdanzU1UWVtiZ21vXKDrTQ4O0FGFAJbMpSxAAA/vKf1OJVSQU/i4zt7NHuXaJVqvsxoLpX6JR5YKU8la3dT0K/ic57jBqEe0lq9sg9uyo2m8KMQLjbhnPT/WZCAbCiUKoEZf2BO8A1vCP3O4fiJJrpAisEmQvVepQbP9UyvPs8+6uZW+BZ09O0kZobmpU8HHNsnPvYam2HKrpu+slB/cdMEWcluEdN91Kg2Xj/4WQ0RqUwwrQYEFVdaNZ63VA7jH6/P+9J5G9mf2dzDDKGQ3uUiWTcESlG0Sq8MDFcf7Mfgvz2DDIAL3Km/UFncuIdM3OAHAV/G8+VVfIcc6dW+E9P0HheaPKJ77xVgg0IG8HIGlE1Viu9Z1+fQKetmnGS+tjSlRKrLzwe7UpvoE16lkTubzD4dOGv/+kyM4tyhPWEwTXMDmoBiPpxZZfp1if356WZ5BUDEUEmyMc4/t8MncCfl8Ch7Tv2o6k89MuNazeAVC/VIjubNp6KhiWzNOAysXwSgpdTl0cF2Q8rg0pFFRke4XaTFld4ZPU0d2bEoI/l1emZjBBHNVXpNdczSZUAWZzv1CvQp9k2OqmUHDAWL+PFQRblfGn74ewLOfc31gpxNLHpd5rMI/f4vUtuSf8na6EhXm3gtrFejtjTNtgKgm7BdkXZUbMv4+mXXm4AJx0aHXFpGZqDqIEjl5Ht6AzRvr4NbxIb1DHzR38T6GPDMlxKrp8wzlXVTjMeMfL5NjnD5Us+3CysQgXdCl3RSS6LU59GkcA/I5s2fN3J8tn59/MwEYOVWtZAnxKmmKA+uey90Z0v4TPWlIP+O530C5vnyXptv8k87ARs1QKcB66XD9fV3CNu+jG6xjRo1hNkEzw3TYW5Kvw/tmzQd2bCN69h8md9uVIUjgEs9ZFa9sMbXqy1s6LvUPUbhhZ9jw4gMvsQmPkqAAPcqTr79LRZWJnlWOHhOEIBpsCH1VtGLr8X9Qbp/WwvTlpNn54NLL5da7t1ZDk3HS0qdFMx8vAUw9NmebTA8+aIKQ2i3266AZAlmxWOskmzHU7MQjl0f9agQwV2ey0kXp/9TRf/YjOq/xSaPO1oldCewsmnfuTHlpQRFxZ/6c+Rvsk7MRWr/vKd76Elp4zwKfkF62o7yQF/SqR9tsyAOHA4uAsHEv0eG3aEJytchmEusfkq9Ln1vJuVwI4UN3k30rq00hZrWN9OtMGCFL31HmJpdP1u033sHeweYEwHcHCKOlPg6v+LRywPu6t8sI0TMsD49zWfXOT5n9v/m+ZLjTOTZ56glo8dVXejJvl5nf8PMf8Q3YV22azLoHV8Hzwtg8YXR6QYnIoDoMGkYjAYRo1qJm69+8R74c1X46Qd7b06cFeCDTj9pe72flhn/d+W7vEJjriUT3sGxomH1Lug4d58QY12NGGvgJ0M6lHkbdlpejtHIJmDIv71SubVbg63NXNkpja88sUMhIqNhEADkUbEOB9qOJC0bXdB1q18bPrn8I0yBdiO40xQuKps63F0RjwjplRz7h5QrYrvsYsvh3uJhlPu4J77AvqS8eOw9mmmws0HilUtWpEyxom/8WRDIBIk9VlksX4KtJbmn6ISOMyYOEe8NJKXFJrKDFdHjisx+SeOvpDgwsaUHAKdFXrRDg0mxiAg3/laJTGUeh3sWNzGYkiPaZH/eMtQZXEAy08Farny0JHugXVuYEPFan2tNzjw5kwJbqB03OixN+uVMz01Hb9iRxjTFfKg6tFO0AG6yWpHD8j0bpGzmsTj4TMGBZBQbXJFL+44duJmY6rBDAOScS2yZzbv8Gk66I1lkMZtlMJzJ6JSFyJQH2wRzJdNQAQcNzpKI/iG6ZSQfdR5Z7P7IKJQ4HMcHy56Mhtkyzw7LAHaIplw3NHQ55+YPSd438zglX4s56/wMIOJT27gIx6N52KUAxiXRPGSZQYUFeSF4qJaoHOqfDdiSlECAfyXjghxT2oUuSyo9JUHNiVcnZtLplRfJfVFrhOqGHc+1e7hVpqd5oOBSG/GWy0HUTw5z4DMiFjdRnVgh2nVs0M+OSLIylitJK317RkNvkqPYWC7Ya/Q63VNMZX97zds4gUUy8Eb+NpvZ3XzMxesbt4PcFpvkBph4yhauq++1p6ACnMlVqlwuO6JfQB/jAMK9bGajFIyA3nwL1nf3UH8HjoW/sl/PzkX/AAAAA==`;X();var bC={class:`oui-page panel`},xC=[`data-view`,`data-result`],SC={class:`pane-side`},CC=z({__name:`App`,props:{organizer:{}},setup(e){let t=e;da(f7,t.organizer);let{s:n,lang:r,state:a,start:o,stop:s}=t.organizer,c=Y(()=>a.busy?`running`:a.resultVisible&&!a.formOpen?`result`:`form`),l=Y(()=>!a.busy&&!a.resultVisible);return pa(()=>{document.documentElement.lang=r.value,document.title=n.value.title,Sm(r.value)}),R(()=>a.focus,async e=>{e&&(await Ei(),document.getElementById(e.id)?.focus())}),_l(o),bl(s),(e,t)=>(V(),H(q,null,[J(rC),W(`main`,bC,[J(aC),W(`div`,{class:`grid`,\"data-view\":c.value,\"data-result\":I(a).resultVisible||void 0},[J(SS,{class:`pane-form`}),W(`div`,SC,[J(vC),J(I(sx),{class:i([`side`,{idle:l.value}]),title:I(n).result,icon:I(og),tone:`neutral`},{default:L(()=>[J(wS),J(fC),l.value?(V(),U(I(m_),{key:0,image:I(yC),title:I(n).nothingYet,text:I(n).nothingYetText},null,8,[`image`,`title`,`text`])):K(``,!0)]),_:1},8,[`class`,`title`,`icon`])])],8,xC)]),J(I(d7),{class:`arrange-notices`,position:`bottom-left`,\"close-label\":I(n).close,label:I(n).notifications},null,8,[`close-label`,`label`])],64))}});function wC(e){let t=e.trim(),n=/^rgba?\\(\\s*(\\d+)[ ,]+(\\d+)[ ,]+(\\d+)/i.exec(t);if(n)return[Number(n[1]),Number(n[2]),Number(n[3])];let r=/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(t);if(r){let e=r[1].length===3?[...r[1]].map(e=>e+e).join(``):r[1];return[0,2,4].map(t=>parseInt(e.slice(t,t+2),16))}return null}function TC([e,t,n]){let[r,i,a]=[e,t,n].map(e=>{let t=e/255;return t<=.03928?t/12.92:((t+.055)/1.055)**2.4});return .2126*r+.7152*i+.0722*a}function EC(e){let t=wC(e);if(t)return t;try{let t=document.createElement(`canvas`).getContext(`2d`);return t?(t.fillStyle=`#000`,t.fillStyle=e,wC(t.fillStyle)):null}catch{return null}}function ew(){try{for(let e of[document.documentElement,document.body]){let t=e?getComputedStyle(e).getPropertyValue(`--orca-bg`):``,n=t?EC(t):null;if(n)return TC(n)<.4?`dark`:`light`}return window.matchMedia&&window.matchMedia(`(prefers-color-scheme: dark)`).matches?`dark`:`light`}catch{return`light`}}function tw(e,t,n={}){let r=e=>t.split(`.`).reduce((e,t)=>e==null?e:e[t],e),i=r(c9(e))??r(l9);return typeof i==`function`?i(n):String(i)}function nw(e,t,n){return n.split(`\n"
    "`).map((n,r)=>({key:`${e}-${r}`,kind:t,text:n}))}function rw(e,t,n){let r=!!t&&t.code!==`unexpected`&&t.code in l9.err,[i,a]=function(e,t,n){let r=c9(e).err[t],i=typeof r==`function`?r(n??{code:t}):r;return[i[0],i[1]]}(e,r?t.code:`unexpected`,t),o=r||!n?[]:[{key:`detail`,kind:`detail`,text:n}];return{why:i,lines:[...nw(`next`,`next`,c9(e).next+a),...o]}}function iw(e,t,n){let r=c9(e),i=a9(e),a=n.plate==null?``:t(n),o={ref:a};switch(n.code){case`reading`:return{lines:nw(`info`,`info`,a+r.sep+r.reading),progress:null};case`progress`:{let e=n.phase&&l9.phase[n.phase]?r.phase[n.phase]:null;return e?{lines:nw(`info`,`info`,a+r.sep+e),progress:{i:n.i??0,n:n.n??null,count:n.count??null,subject:n.subject??``}}:null}case`cancelling`:return{lines:nw(`info`,`info`,r.cancelling(o)),progress:null};case`cancelled`:return{lines:nw(`info`,`info`,n.remaining?r.cancelRemaining(o)+` `+n.remaining:r.cancelled(o)),progress:null};case`saving`:return{lines:nw(`info`,`info`,r.saving(o)),progress:null};case`failed`:{let t=rw(e,n.cause,n.detail);return{lines:[...nw(`main`,`main`,r.failed({ref:a,act:r.act[n.action??`arrange`]})),...nw(`cause`,`cause`,t.why),...t.lines],progress:null}}case`save_failed`:{let[e,...t]=r.saveFailed({ref:a}).split(`\n"
    "`),i=n.detail?[{key:`detail`,kind:`detail`,text:n.detail}]:[],o=n.saveBusy?nw(`next`,`next`,r.saveBusy):[];return{lines:[...nw(`main`,`main`,e),...nw(`info`,`info`,t.join(`\n"
    "`)),...o,...i],progress:null}}case`start_failed`:{let t=rw(e,n.cause,n.detail);return{lines:[...nw(`main`,`main`,r.startFailed({why:t.why})),...t.lines],progress:null}}case`done`:{let e=[[`main`,r.res.placed({placed:n.placed??0})]];if(n.added){let t=Object.entries(n.by_object??{}).map(([e,t])=>e+` ×`+i(t)).join(r.list);e.push([`info`,r.res.added({added:n.added,per:t})]),n.limit&&e.push([`info`,r.res.limit({max:n.max??0})])}return n.tower&&e.push([`check`,r.res.tower]),n.clearance!=null&&e.push([`check`,r.res.clearance({clearance:n.clearance})]),n.keep&&e.push([`note`,r.res.keep]),n.right&&e.push([`note`,r.res.right]),n.unplaced&&n.unplaced.length&&e.push([`warn`,r.res.unplaced({names:n.unplaced.join(r.list)})]),n.open&&r.open_[n.open]&&e.push([`open`,r.open_[n.open]]),{lines:e.map(([e,t],n)=>({key:`res-${n}`,kind:e,text:t})),progress:null}}}return null}X();var aw=1e3,ow=3e3,sw=1e4,cw=e=>e.charAt(0).toLocaleUpperCase()+e.slice(1);X(),document.body.classList.add(`orca-ui`);var lw=null;function uw(){let e=ew();e!==lw&&(lw=e,oh(e))}uw();var dw=function(e,t={}){let n=t.now??Date.now,r=t.navigatorLanguage??(typeof navigator<`u`?navigator.language:null),i=un({hostLang:null,ctx:null,context:``,stale:``,staleRef:null,status:null,offline:!e,bridgeMissing:!e,launchMissing:!1,selection:``,offlineAt:0,retrying:!1,busy:!1,cancelling:!1,path:null,resultVisible:!1,formOpen:!1,job:null,errorSeq:0,spacing:2,rotation:`auto`,copies:null,margin:0,spacingInvalid:!1,pasteError:!1,validation:!1,focus:null,requirements:[],saved:null,savedUnavailable:!1,recovery:``,rechecking:!1}),a=null,o=null,s=null,c=new Set,l=-1,u=!1,d=n(),f=0,p=0,m=!1,h=!0,g,_=Y(()=>t9(i.hostLang||r)),v=Y(()=>c9(_.value)),y=(e,t)=>tw(_.value,e,t),b=e=>function(e,t){let n=c9(e);return n.ref({name:t.stem||n.untitled,plate:t.plate})}(_.value,e),x=Y(()=>!i.ctx&&!i.context||!!i.ctx?.plate&&!i.selection),S=Y(()=>i.ctx&&i.ctx.problem?v.value.ctxProblem:``),C=Y(()=>i.ctx?.problem??``),w=Y(()=>{let e=i.ctx;return e&&e.plate?v.value.ctx({name:e.name||v.value.untitledProject,plate:e.plate,objects:e.objects}):S.value?S.value:i.context||v.value.reading}),T=Y(()=>i.ctx&&i.ctx.plate?v.value.go({plate:i.ctx.plate}):v.value.goNone),ee=Y(()=>i.ctx&&i.ctx.plate?v.value.fill({plate:i.ctx.plate}):v.value.fillNone),E=Y(()=>i.ctx&&i.ctx.plate?v.value.plateLabel({plate:i.ctx.plate}):``),D=Y(()=>i.ctx&&i.ctx.plate?i.ctx.name||v.value.untitledProject:``),te=Y(()=>i.requirements.filter(e=>e.status===`missing`).map(e=>e.name)),O=Y(()=>te.value.length?v.value.reqBlocked({names:te.value.join(v.value.list)}):``),ne=Y(()=>i.staleRef?v.value.stale({ref:b(i.staleRef)}):i.stale),re=Y(()=>!!i.ctx&&!i.ctx.problem&&i.ctx.objects===0),ie=Y(()=>i.busy?`busy-hint`:te.value.length?`req-hint`:i.offline?`offline`:x.value?`context`:S.value?`context-problem`:re.value?`empty`:``),ae=Y(()=>{let e=(e,t=`info`)=>nw(`info`,t,e),t=i.status;if(t?.kind===`starting`)return{lines:e(v.value.starting),error:!1,progress:null};if(t?.kind===`job`){let n=t.msg?iw(_.value,b,t.msg):null;return n?{lines:n.lines,error:t.error,progress:i.busy?n.progress:null}:{lines:e(t.hasPath?t.text.split(`\n"
    "`).filter(e=>!e.startsWith(`Saved as: `)).join(`\n"
    "`):t.text),error:t.error,progress:null}}return{lines:[],error:!1,progress:null}}),oe=Y(()=>ae.value.progress),k=Y(()=>!!oe.value&&(oe.value.n!=null||oe.value.count!=null)),se=Y(()=>{let e=oe.value;return e&&e.n!=null&&e.n>0?Math.round(e.i/e.n*100):null}),ce=Y(()=>oe.value&&k.value?v.value.count(oe.value):``),le=e=>!i.offline&&!x.value&&!S.value&&i.ctx?.plate===e,ue=Y(()=>{let e=i.status,t=e?.kind===`job`?e.msg:null,n=t&&t.plate!=null?b(t)+v.value.sep:``,r=ae.value.lines[0]?.text??``,a=t?.plate??i.ctx?.plate??null,o=oe.value;return{phase:cw(n&&r.startsWith(n)?r.slice(n.length):r),name:t?.stem||i.ctx?.name||v.value.untitledProject,detail:[a!=null&&!le(a)?v.value.plateLabel({plate:a}):``,o?o.n==null?ce.value:o.subject:``].filter(Boolean).join(` · `),figure:o&&o.n!=null?v.value.countShort({i:o.i,n:o.n}):o&&o.count!=null?`+`+a9(_.value)(o.count):``}}),A=Y(()=>{let e=i.status,t=e?.kind===`job`&&e.msg?.code===`done`&&e.msg.plate!=null?e.msg:null,n=(i.path??``).split(/[\\\\/]/).pop()??``,r=/-arranged-(\\d{4})(\\d\\d)(\\d\\d)-(\\d\\d)(\\d\\d)\\d\\d-[^-]*$/.exec(n)?.slice(1).map(Number),a=r?new Intl.DateTimeFormat(r9(_.value),{hour:`numeric`,minute:`2-digit`}).format(new Date(r[0],r[1]-1,r[2],r[3],r[4])):``;return{file:n,name:t?t.stem||v.value.untitledProject:n,meta:[t?v.value.resWhat[t.action===`fill`&&t.added?`fill`:`arrange`]({plate:t.plate}):``,a].filter(Boolean).join(` · `),open:t?.open??null}}),j=()=>{let e=typeof document<`u`?document.activeElement:null;return!e||e===document.body?`body`:e.id},de=e=>{i.focus={id:e,seq:++p}};function fe(e){let t=i.busy,n=j();i.busy=e,e||(i.cancelling=!1);let r=typeof document<`u`&&!!document.activeElement?.closest(`.pane-form`);e&&!t&&(n===`go`||n===`fill`||r)&&de(`cancel`),!e&&t&&(n===`cancel`||n===`body`)&&de(i.resultVisible?`open`:`go`)}function pe(e){m=!0,typeof e.spacing==`number`&&Number.isFinite(e.spacing)&&e.spacing>=0&&(i.spacing=e.spacing),(e.rotation===`auto`||e.rotation===`right`||e.rotation===`keep`)&&(i.rotation=e.rotation),Number.isInteger(e.copies)&&e.copies>=1&&e.copies<=300&&(i.copies=e.copies),typeof e.margin==`number`&&Number.isFinite(e.margin)&&e.margin>=0&&e.margin<=50&&(i.margin=e.margin)}function M(t){if(!h||t.seq!=null&&t.seq<=l)return;if(t.seq!=null&&(l=t.seq),d=n(),i.bridgeMissing=!1,(i.offline||i.retrying)&&(i.offline=!1,i.retrying=!1),t.lang&&(i.hostLang=t.lang),`context`in t&&(i.context=t.context||``),t.ctx&&(i.ctx=t.ctx,i.selection=t.selection??``),t.requirements){let e=te.value.length>0&&t.requirements.some(e=>e.status===`unknown`);e||(i.requirements=t.requirements),i.rechecking=e}t.prefs&&!m&&!i.busy&&pe(t.prefs),`copies`in t&&(i.saved=t.copies??null,i.savedUnavailable=t.copies===null),t.removed&&he(t.removed);let r=i.status?.kind===`starting`,f=!!t.request&&s?.request===t.request,p=!!t.job&&!!t.request&&(f||c.has(t.request));if((!t.sync||t.start||t.busy||f||(t.job??null)!==a||!s&&!u)&&!(t.start_error&&t.request&&(c.delete(t.request),s&&!f))){if((f||t.start||t.busy||t.start_error||t.msg?.code===`start_failed`)&&(s=null,i.launchMissing=!1),t.sync||t.start||p)u=!1,(t.job!==a||r)&&(i.cancelling=!1),a=t.job??null,i.job=a,t.request&&a&&c.delete(t.request)&&t.busy&&(i.cancelling=!0,e?.postMessage({action:`cancel`,job:a})),t.path||(i.resultVisible=!1,i.path=null);else if(`job`in t&&t.job!==a)return;`stale`in t&&(i.stale=t.stale||``,i.staleRef=t.stale_ref||null),t.start&&(i.validation=!1,i.stale=``,i.staleRef=null),`text`in t&&(i.status={kind:`job`,msg:t.msg||null,text:t.text??``,error:!!t.error,hasPath:!!t.path},t.msg?.code===`start_failed`&&(i.cancelling=!1,u=!t.sync&&!t.busy&&(r||!!t.start_error))&&(i.resultVisible=!1,i.path=null,i.stale=``,i.staleRef=null),t.error&&!(`job`in t)&&i.errorSeq++),t.path&&(o=t.job??null,i.path!==t.path&&(i.formOpen=!1),i.path=t.path,i.resultVisible=!0),`busy`in t&&fe(!!t.busy),t.relay&&!i.cancelling&&e?.postMessage({action:t.relay,job:t.job??null})}}function me(){r7({tone:`warn`,title:v.value.savedChanged,key:`copies`})}function he(e){e.recovery&&(i.recovery=e.recovery),e.unavailable?r7({tone:`warn`,title:v.value.savedUnavailable,key:`copies`}):e.changed?me():e.failed?r7({tone:`warn`,title:v.value.savedFailed({failed:e.failed}),key:`copies`}):e.count?r7({tone:`success`,title:v.value.savedRemoved({count:e.count,bytes:e.bytes}),key:`copies`}):r7({tone:`info`,title:v.value.savedNothing,key:`copies`})}function ge(){e||(e=u9())?.onMessage(M),e?.postMessage({action:`hello`})}function _e(){document.hidden||(e?e.postMessage(s?{action:`poll`,request:s.request}:{action:`poll`}):ge())}function ve(){h&&(t.onTick?.(),s&&!i.launchMissing&&n()-s.at>=sw&&(i.launchMissing=!0,i.status=null,fe(!1)),!document.hidden&&n()-d>sw&&n()-f>sw&&(i.offline||(i.offlineAt=n()),i.offline=!0,i.retrying=!1),_e(),g=setTimeout(ve,i.busy?aw:ow))}let ye=()=>{document.hidden||(d=n(),_e())};return e?.onMessage(M),{state:i,lang:_,s:v,t:y,loading:x,ctxText:w,ctxProblem:S,ctxDetail:C,goLabel:T,fillLabel:ee,staleText:ne,missing:te,blockedText:O,blockedBy:ie,empty:re,plateText:E,projectName:D,statusView:ae,progress:oe,hasCount:k,percent:se,countText:ce,jobView:ue,result:A,run:function(t){if(ie.value||!i.ctx?.plate||!i.selection||!e)return;m=!0;let r=i.spacing;if(i.pasteError||r==null||!Number.isFinite(r)||r<0){i.validation=!0,i.spacingInvalid=!0,de(`spacing`);return}i.validation=!1,i.status={kind:`starting`},i.launchMissing=!1;let a=crypto.getRandomValues(new Uint32Array(4)).join(`-`);s={request:a,at:n()},i.path=null,i.stale=``,i.staleRef=null,i.resultVisible=!1,i.formOpen=!1,i.cancelling=!1,fe(!0);let o=t===`fill`&&i.copies!=null?{copies:i.copies}:{},c=i.margin?{margin:Math.min(Math.max(i.margin,0),50)}:{};e.postMessage({action:t,request:a,selection:i.selection,plate:i.ctx.plate,spacing:r,rotation:i.rotation,...o,...c})},poll:_e,rejectPaste:function(){m=!0,i.spacing=null,i.pasteError=i.spacingInvalid=i.validation=!0,de(`spacing`)},retryCleanup:function(){e?.postMessage({action:`retry_cleanup`,job:a})},setSpacing:function(e){m=!0,i.pasteError&&e==null||(i.pasteError=!1,i.spacing=e,i.spacingInvalid=!1,i.validation=!1)},setRotation:function(e){m=!0,i.rotation=e},setCopies:function(e){m=!0,i.copies=e},setMargin:function(e){m=!0,i.margin=e},cancel:function(){i.busy&&!i.cancelling&&(i.cancelling=!0,s?(c.add(s.request),_e()):e?.postMessage({action:`cancel`,job:a}))},open:function(){e?.postMessage({action:`open`,job:o})},pathCopied:function(e){r7(e?{tone:`success`,title:v.value.copied,key:`copy`}:{tone:`warn`,title:v.value.copyFail,key:`copy`})},again:function(){i.formOpen=!0,de(`spacing`)},recheck:function(){i.rechecking=!0,e?.postMessage({action:`recheck`})},removeCopies:function(t){i.saved?.token===t?e?.postMessage({action:`remove_copies`,token:t}):me()},offerChanged:me,retry:function(){let t=!!e;if(i.retrying=!0,f=n(),s&&e)return _e();ge(),e?t&&_e():i.retrying=!1},start:function(){t.onTick?.(),document.addEventListener(`visibilitychange`,ye),window.addEventListener(`focus`,_e),ge(),g=setTimeout(ve,1e3)},stop:function(){h=!1,g!==void 0&&clearTimeout(g),document.removeEventListener(`visibilitychange`,ye),window.removeEventListener(`focus`,_e)},onMessage:M}}(u9(),{onTick:uw}),fw=gm(CC,{organizer:dw});typeof document<`u`&&function(e=document){if(ih(e),rh.has(e)||typeof MutationObserver!=`function`||typeof Node!=`function`)return;rh.add(e);let t=new MutationObserver(()=>{ih(e),n()});function n(){e.head?t.observe(e.head,{childList:!0,subtree:!0,characterData:!0}):t.observe(e.documentElement,{childList:!0});let n=e.getElementById(`orca-plugin-defaults`);n&&!e.head?.contains(n)&&t.observe(n,{childList:!0,subtree:!0,characterData:!0})}n()}(),function(e){if(typeof document>`u`){Sm(e);return}let t=document.documentElement,n=bm(t.lang);Sm(bm(e)===`en`&&n?n:e),Cm||typeof MutationObserver>`u`||(Cm=!0,new MutationObserver(()=>{let e=bm(t.lang);e&&(xm.value=e)}).observe(t,{attributes:!0,attributeFilter:[`lang`]}))}(`en`),function(e,t=document.documentElement){ah=e;let n=t.dataset.orcaUiTheme;(n===`light`||n===`dark`)&&oh(n,t)}(`sky`),fw.mount(`#app`);</script>\n"
    "  <style rel=\"stylesheet\" crossorigin>/*! tailwindcss v4.3.5 | MIT License | https://tailwindcss.com */\n"
    "@layer properties{@supports (((-webkit-hyphens:none)) and (not (margin-trim:block))) or ((-moz-orient:inline) and (not (color:rgb(from red r g b)))){*,:before,:after,::backdrop{--tw-rotate-x:initial;--tw-rotate-y:initial;--tw-rotate-z:initial;--tw-skew-x:initial;--tw-skew-y:initial;--tw-border-style:solid;--tw-shadow:0 0 #0000;--tw-shadow-color:initial;--tw-shadow-alpha:100%;--tw-inset-shadow:0 0 #0000;--tw-inset-shadow-color:initial;--tw-inset-shadow-alpha:100%;--tw-ring-color:initial;--tw-ring-shadow:0 0 #0000;--tw-inset-ring-color:initial;--tw-inset-ring-shadow:0 0 #0000;--tw-ring-inset:initial;--tw-ring-offset-width:0px;--tw-ring-offset-color:#fff;--tw-ring-offset-shadow:0 0 #0000;--tw-outline-style:solid;--tw-blur:initial;--tw-brightness:initial;--tw-contrast:initial;--tw-grayscale:initial;--tw-hue-rotate:initial;--tw-invert:initial;--tw-opacity:initial;--tw-saturate:initial;--tw-sepia:initial;--tw-drop-shadow:initial;--tw-drop-shadow-color:initial;--tw-drop-shadow-alpha:100%;--tw-drop-shadow-size:initial}}}@layer orca-host;@layer theme{:root,:host{--text-lg--line-height:calc(1.75 / 1.125);--default-transition-duration:.15s;--default-transition-timing-function:cubic-bezier(.4, 0, .2, 1);--default-font-family:var(--oui-font);--default-mono-font-family:var(--oui-mono)}}@layer base{*,:after,:before,::backdrop{box-sizing:border-box;border:0 solid;margin:0;padding:0}::file-selector-button{box-sizing:border-box;border:0 solid;margin:0;padding:0}html,:host{-webkit-text-size-adjust:100%;tab-size:4;line-height:1.5;font-family:var(--default-font-family,-apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Helvetica Neue\", \"Noto Sans\", Arial, sans-serif, \"Apple Color Emoji\", \"Segoe UI Emoji\", \"Segoe UI Symbol\", \"Noto Color Emoji\");font-feature-settings:var(--default-font-feature-settings,normal);font-variation-settings:var(--default-font-variation-settings,normal);-webkit-tap-highlight-color:transparent}abbr:where([title]){-webkit-text-decoration:underline dotted;text-decoration:underline dotted}code,kbd,samp,pre{font-family:var(--default-mono-font-family,ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", \"Courier New\", monospace);font-feature-settings:var(--default-mono-font-feature-settings,normal);font-variation-settings:var(--default-mono-font-variation-settings,normal);font-size:1em}sub,sup{vertical-align:baseline;font-size:75%;line-height:0;position:relative}img,svg,video,canvas,audio,iframe,embed,object{vertical-align:middle;display:block}button,input,select,optgroup,textarea{font:inherit;font-feature-settings:inherit;font-variation-settings:inherit;letter-spacing:inherit;color:inherit;opacity:1;background-color:#0000;border-radius:0}::file-selector-button{font:inherit;font-feature-settings:inherit;font-variation-settings:inherit;letter-spacing:inherit;color:inherit;opacity:1;background-color:#0000;border-radius:0}::placeholder{opacity:1}@supports (not ((-webkit-appearance:-apple-pay-button))) or (contain-intrinsic-size:1px){::placeholder{color:currentColor}@supports (color:color-mix(in lab, red, red)){::placeholder{color:color-mix(in oklab, currentcolor 50%, transparent)}}}::-webkit-datetime-edit{display:inline-flex}::-webkit-datetime-edit{padding-block:0}[hidden]:where(:not([hidden=until-found])){display:none!important}*,:after,:before,::backdrop{margin:revert-layer;padding:revert-layer;border:revert-layer}::file-selector-button{margin:revert-layer;padding:revert-layer;border:revert-layer}*,:after,:before{box-sizing:border-box}html,:host{line-height:revert-layer;-webkit-text-size-adjust:revert-layer;tab-size:revert-layer;font-feature-settings:revert-layer;font-variation-settings:revert-layer;-webkit-tap-highlight-color:revert-layer;font-family:revert-layer}hr{height:revert-layer;color:revert-layer;border-top-width:revert-layer}abbr:where([title]){-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;text-decoration:revert-layer}h1,h2,h3,h4,h5,h6{font-size:revert-layer;font-weight:revert-layer}a{color:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;text-decoration:revert-layer}b,strong{font-weight:revert-layer}code,kbd,samp,pre{font-feature-settings:revert-layer;font-variation-settings:revert-layer;font-family:revert-layer;font-size:revert-layer}small{font-size:revert-layer}sub,sup{font-size:revert-layer;line-height:revert-layer;position:revert-layer;vertical-align:revert-layer}sub{bottom:revert-layer}sup{top:revert-layer}table{text-indent:revert-layer;border-color:revert-layer;border-collapse:revert-layer}:-moz-focusring:where(:not(iframe)){outline:revert-layer}progress{vertical-align:revert-layer}summary{display:revert-layer}ol,ul,menu{list-style:revert-layer}img,svg,video,canvas,audio,iframe,embed,object{display:revert-layer;vertical-align:revert-layer}img,video{max-width:revert-layer;height:revert-layer}button,input,select,optgroup,textarea{font:revert-layer;font-feature-settings:revert-layer;font-variation-settings:revert-layer;letter-spacing:revert-layer;color:revert-layer;border-radius:revert-layer;background-color:revert-layer;opacity:revert-layer}::file-selector-button{font:revert-layer;font-feature-settings:revert-layer;font-variation-settings:revert-layer;letter-spacing:revert-layer;color:revert-layer;border-radius:revert-layer;background-color:revert-layer;opacity:revert-layer}:where(select:is([multiple],[size])) optgroup{font-weight:revert-layer}:where(select:is([multiple],[size])) optgroup option{padding-inline-start:revert-layer}::file-selector-button{margin-inline-end:revert-layer}::placeholder{opacity:revert-layer;color:revert-layer}textarea{resize:revert-layer}::-webkit-search-decoration{-webkit-appearance:revert-layer}::-webkit-date-and-time-value{min-height:revert-layer;text-align:revert-layer}::-webkit-datetime-edit{display:revert-layer;padding-block:revert-layer}::-webkit-datetime-edit-fields-wrapper{padding:revert-layer}::-webkit-datetime-edit-year-field{padding-block:revert-layer}::-webkit-datetime-edit-month-field{padding-block:revert-layer}::-webkit-datetime-edit-day-field{padding-block:revert-layer}::-webkit-datetime-edit-hour-field{padding-block:revert-layer}::-webkit-datetime-edit-minute-field{padding-block:revert-layer}::-webkit-datetime-edit-second-field{padding-block:revert-layer}::-webkit-datetime-edit-millisecond-field{padding-block:revert-layer}::-webkit-datetime-edit-meridiem-field{padding-block:revert-layer}::-webkit-calendar-picker-indicator{line-height:revert-layer}:-moz-ui-invalid{box-shadow:revert-layer}button,input:where([type=button],[type=reset],[type=submit]){appearance:revert-layer}::file-selector-button{appearance:revert-layer}::-webkit-inner-spin-button{height:revert-layer}::-webkit-outer-spin-button{height:revert-layer}:root{--oui-system-font:system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Noto Sans\", \"Liberation Sans\", \"DejaVu Sans\", sans-serif;--oui-font:\"Manrope\", var(--oui-system-font);--oui-mono:ui-monospace, \"SF Mono\", \"Cascadia Mono\", Menlo, Consolas, monospace;--oui-text-xs:11px;--oui-text-sm:12px;--oui-text-md:13px;--oui-text-lg:15px;--oui-text-xl:20px;--oui-text-2xl:28px;--oui-text-3xl:40px;--oui-s1:4px;--oui-s2:8px;--oui-s3:12px;--oui-s4:16px;--oui-s5:20px;--oui-s6:24px;--oui-s8:32px;--oui-radius-sm:3px;--oui-radius:4px;--oui-radius-lg:6px;--oui-radius-xl:8px;--oui-control:32px;--oui-control-sm:26px;--oui-shadow-panel:0 1px 2px #0000000d;--oui-shadow-overlay:0 10px 28px #00000029;--oui-mask:#1018285c;--oui-ramp-0:#fff;--oui-ramp-50:#f8f8f8;--oui-ramp-100:#f4f4f4;--oui-ramp-200:#eee;--oui-ramp-300:#dbdbdb;--oui-ramp-400:#acacac;--oui-ramp-500:#7c8282;--oui-ramp-600:#5c5f61;--oui-ramp-700:#363636;--oui-ramp-800:#2c2c2e;--oui-ramp-900:#262e30;--oui-ramp-950:#1a1a1c;--oui-button-edge:var(--oui-control-border)}@supports (color:color-mix(in lab, red, red)){:root{--oui-button-edge:color-mix(in srgb, var(--oui-control-border) 45%, var(--oui-control))}}:root{--oui-fast:.12s;--oui-base:.18s;--oui-ease:cubic-bezier(.2, 0, 0, 1)}.orca-dark{--oui-shadow-panel:0 0 0 transparent;--oui-shadow-overlay:0 10px 28px #00000073;--oui-mask:#0009;--oui-ramp-0:#fff;--oui-ramp-50:#efeff0;--oui-ramp-100:#e5e5e6;--oui-ramp-200:#b2b3b5;--oui-ramp-300:#909090;--oui-ramp-400:#818183;--oui-ramp-500:#65656a;--oui-ramp-600:#4a4a51;--oui-ramp-700:#3e3e45;--oui-ramp-800:#36363b;--oui-ramp-900:#2d2d31;--oui-ramp-950:#242428;--oui-button-edge:var(--oui-control)}:root:lang(ru),:root:lang(pl),:root:lang(cs){--oui-font:var(--oui-system-font)}html{font-family:var(--oui-font);background:var(--oui-background);min-height:100%;font-size:13px}body.orca-ui{color:var(--oui-text);background:var(--oui-background);flex-direction:column;min-height:100dvh;margin:0;display:flex}body.orca-ui>#app{flex-direction:column;flex:1 0 auto;min-width:0;display:flex}body.orca-ui>#app>:where(:only-child,.oui-page,main){flex:1 0 auto}:where(body.orca-ui>#app>*){width:100%}.orca-ui{font-family:inherit;font-size:var(--oui-text-md);accent-color:var(--oui-primary-mark);caret-color:var(--oui-text);text-underline-offset:.2em;-webkit-font-smoothing:antialiased;text-rendering:optimizelegibility;line-height:1.4}.orca-ui *,.orca-ui :before,.orca-ui :after{box-sizing:border-box}.orca-ui [hidden]{display:none!important}.orca-ui :where(button,input,select,textarea){font:inherit}.orca-ui :where(h1,h2,h3,h4,p,dl,dd,ul,ol,figure){margin:0}.orca-ui :where(h1){font-size:var(--oui-text-lg);letter-spacing:-.005em;font-weight:650;line-height:1.3}.orca-ui :where(h2,h3){font-size:var(--oui-text-md);font-weight:650;line-height:1.4}.orca-ui a{color:var(--oui-primary-text)}.orca-ui ::selection{color:var(--oui-on-primary);background:var(--oui-primary)}.orca-ui :where(table,output,.oui-num,.oui-number,.oui-inputnumber-input){font-variant-numeric:tabular-nums}.orca-ui :where(th,td).oui-num,.orca-ui :where(th,td).oui-end{text-align:end}.orca-ui :where(button,a,input,select,textarea,summary,[tabindex]):focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.orca-ui :where(h1,h2,h3,h4,h5,h6)[tabindex=\"-1\"]:focus-visible{outline:none}.orca-ui :where(input,select,textarea){scroll-margin-block:80px}.orca-dark{--lightningcss-light: ;--lightningcss-dark:initial;color-scheme:dark}@media (prefers-reduced-motion:reduce){.orca-ui *,.orca-ui :before,.orca-ui :after{scroll-behavior:auto!important;transition:none!important;animation-duration:.01ms!important;animation-iteration-count:1!important}}@media (forced-colors:active){.orca-ui :where(button,a,input,select,textarea,summary,[tabindex]):focus-visible{outline:2px solid highlight}}}@layer components{.oui-label{font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);font-weight:600;line-height:1.3}.oui-meta{font-size:var(--oui-text-sm);color:var(--oui-muted);line-height:1.4}.oui-muted{color:var(--oui-muted)}.oui-strong{font-weight:600}.oui-mono{font-family:var(--oui-mono);font-size:.94em}.oui-truncate{text-overflow:ellipsis;white-space:nowrap;min-width:0;overflow:hidden}.oui-error-detail{white-space:pre-wrap;overflow-wrap:anywhere;font-family:var(--oui-mono);font-size:var(--oui-text-sm)}.oui-sr{clip-path:inset(50%);white-space:nowrap;width:1px;height:1px;position:absolute;overflow:hidden}.oui-page{gap:var(--oui-s3);padding:var(--oui-s3) var(--oui-s4) var(--oui-s6);align-content:start;display:grid;container:oui-page/inline-size}.oui-stack{gap:var(--oui-s3);align-content:start;min-width:0;display:grid}.oui-row{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-spacer{flex:1 1 0}.oui-divider{background:var(--oui-border);border:0;height:1px;margin:0}.oui-well{background:var(--oui-inset);border-radius:var(--oui-radius)}.oui-cards{--oui-cards-gap:var(--oui-s2);gap:var(--oui-cards-gap);grid-template-columns:repeat(auto-fit, minmax(clamp(25% - var(--oui-cards-gap), (var(--oui-cards-4,900px) - 100%) * 999, clamp(50% - var(--oui-cards-gap), (var(--oui-cards-2,440px) - 100%) * 999, 100%)), 1fr));display:grid}.oui-field{gap:var(--oui-s1);min-width:0;display:grid}.oui-field>label{font-size:var(--oui-text-sm);color:var(--oui-muted);font-weight:600}.oui-table-wrap{max-width:100%;position:relative;overflow:auto}.oui-table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}.oui-table th{padding:6px var(--oui-s3);text-align:start;font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;white-space:nowrap;color:var(--oui-muted);background:var(--oui-raised);border-bottom:1px solid var(--oui-border);font-weight:600}.oui-table td{height:40px;padding:6px var(--oui-s3);border-bottom:1px solid var(--oui-border)}.oui-table tbody tr:last-child td{border-bottom:0}.oui-table :is(th,td).oui-num{text-align:end}.oui-table[data-dense]{font-size:var(--oui-text-sm)}.oui-table[data-dense] :is(th,td){height:30px;padding-block:4px}:where([data-tone]){--oui-tone:var(--oui-muted);--oui-tone-soft:var(--oui-raised);--oui-tone-on:var(--oui-surface)}[data-tone=primary]{--oui-tone:var(--oui-primary-text);--oui-tone-soft:var(--oui-primary-soft);--oui-tone-on:var(--oui-surface)}[data-tone=accent]{--oui-tone:var(--oui-accent);--oui-tone-soft:var(--oui-accent-soft);--oui-tone-on:var(--oui-on-accent)}[data-tone=teal]{--oui-tone:var(--oui-teal);--oui-tone-soft:var(--oui-teal-soft);--oui-tone-on:var(--oui-on-teal)}[data-tone=sky]{--oui-tone:var(--oui-sky);--oui-tone-soft:var(--oui-sky-soft);--oui-tone-on:var(--oui-on-sky)}[data-tone=cobalt]{--oui-tone:var(--oui-cobalt);--oui-tone-soft:var(--oui-cobalt-soft);--oui-tone-on:var(--oui-on-cobalt)}[data-tone=violet]{--oui-tone:var(--oui-violet);--oui-tone-soft:var(--oui-violet-soft);--oui-tone-on:var(--oui-on-violet)}[data-tone=magenta]{--oui-tone:var(--oui-magenta);--oui-tone-soft:var(--oui-magenta-soft);--oui-tone-on:var(--oui-on-magenta)}[data-tone=lime]{--oui-tone:var(--oui-lime);--oui-tone-soft:var(--oui-lime-soft);--oui-tone-on:var(--oui-on-lime)}[data-tone=orange]{--oui-tone:var(--oui-orange);--oui-tone-soft:var(--oui-orange-soft);--oui-tone-on:var(--oui-on-orange)}[data-tone=success]{--oui-tone:var(--oui-success);--oui-tone-soft:var(--oui-success-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=warn]{--oui-tone:var(--oui-warning);--oui-tone-soft:var(--oui-warning-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=danger]{--oui-tone:var(--oui-danger);--oui-tone-soft:var(--oui-danger-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=info]{--oui-tone:var(--oui-info);--oui-tone-soft:var(--oui-info-bg);--oui-tone-on:var(--oui-on-state)}.oui-hero{gap:var(--oui-s3);min-width:0;padding:var(--oui-s4);border-radius:var(--oui-radius-lg);background:var(--oui-raised);display:grid}.oui-hero[data-tone]{background:var(--oui-tone-soft);box-shadow:inset 0 0 0 1px var(--oui-tone)}@supports (color:color-mix(in lab, red, red)){.oui-hero[data-tone]{box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 40%, transparent)}}.oui-dash{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}.oui-dash>:where(.oui-dash-top){grid-column:1/-1;min-width:0}.oui-dash-main,.oui-dash-side{gap:var(--oui-s3);align-content:start;min-width:0;display:grid}@container oui-page (width>=1000px){.oui-dash{grid-template-columns:minmax(0,2fr) minmax(320px,1fr)}}.oui-dash-pair{gap:var(--oui-s3);grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));align-items:start;min-width:0;display:grid}.oui-split{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}@container oui-page (width>=900px){.oui-split[data-rail]{grid-template-columns:260px minmax(0,1fr)}.oui-split[data-detail]{grid-template-columns:minmax(0,1fr) 320px}}@container oui-page (width>=1300px){.oui-split[data-rail][data-detail]{grid-template-columns:260px minmax(0,1fr) 320px}}.oui-skeleton{border-radius:var(--oui-radius-sm);background:var(--oui-border);height:12px;animation:1.6s ease-in-out infinite oui-pulse;display:block}@keyframes oui-pulse{50%{opacity:.45}}@keyframes oui-turn{to{transform:rotate(1turn)}}.oui-chip{align-items:center;gap:var(--oui-s1);border-radius:var(--oui-radius-sm);height:20px;font-size:var(--oui-text-xs);letter-spacing:.02em;white-space:nowrap;color:var(--oui-muted);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);padding:0 6px;font-weight:600;display:inline-flex}.oui-chip[data-tone]{color:var(--oui-tone);background:var(--oui-tone-soft);box-shadow:inset 0 0 0 1px var(--oui-tone)}@supports (color:color-mix(in lab, red, red)){.oui-chip[data-tone]{box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 30%, transparent)}}.oui-chip[data-solid]{color:var(--oui-tone-on);background:var(--oui-tone);box-shadow:none}.oui-slot-badge{border-radius:var(--oui-radius);min-width:26px;height:22px;font-size:var(--oui-text-sm);color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-control-border);place-items:center;padding:0 6px;font-weight:700;display:inline-grid}.oui-slot-badge[data-tool]{box-shadow:none;color:var(--oui-on-tool)}.oui-slot-badge[data-tool=\"1\"]{background:var(--oui-tool1)}.oui-slot-badge[data-tool=\"2\"]{background:var(--oui-tool2)}.oui-slot-badge[data-tool=\"3\"]{background:var(--oui-tool3)}.oui-slot-badge[data-tool=\"4\"]{background:var(--oui-tool4)}.oui-glyph{flex:none;display:block;overflow:visible}.oui-glyph[data-glyph=spinner]{animation:2s linear infinite oui-turn}.oui-btn{--oui-btn-bg:var(--oui-primary);--oui-btn-fg:var(--oui-on-primary);--oui-btn-edge:var(--oui-primary);--oui-btn-bg-hover:var(--oui-primary-hover);--oui-btn-edge-hover:var(--oui-primary-hover);--oui-btn-bg-active:var(--oui-btn-bg-hover);font:inherit;white-space:nowrap;color:var(--oui-btn-fg);background:var(--oui-btn-bg);border:1px solid var(--oui-btn-edge);cursor:pointer;-webkit-user-select:none;user-select:none;border-radius:4px;justify-content:center;align-items:center;gap:6px;margin:0;padding:6px 12px;font-size:13px;font-weight:400;line-height:18px;text-decoration:none;transition:background .12s,color .12s,border-color .12s,outline-color .12s,box-shadow .12s;display:inline-flex;position:relative;overflow:hidden}.oui-btn:not(:disabled):hover{background:var(--oui-btn-bg-hover);border-color:var(--oui-btn-edge-hover)}.oui-btn:not(:disabled):active{background:var(--oui-btn-bg-active);border-color:var(--oui-btn-edge-hover)}.oui-btn:disabled{opacity:.45;cursor:not-allowed}.oui-btn-label{font-weight:600}.oui-btn-sm{padding:3px 8px;font-size:12px}.oui-btn-icon-only{gap:0;width:32px;height:32px;padding-inline:0}.oui-btn-icon-only.oui-btn-sm{width:26px;height:26px}.oui-btn-rounded{border-radius:2rem}.oui-btn-rounded.oui-btn-icon-only{border-radius:50%}.oui-btn-fluid{width:100%}.oui-btn-danger{--oui-btn-bg:var(--oui-danger-solid);--oui-btn-fg:var(--oui-on-danger-solid);--oui-btn-edge:var(--oui-danger-solid);--oui-btn-bg-hover:var(--oui-danger-solid-hover);--oui-btn-edge-hover:var(--oui-danger-solid-hover)}.oui-btn-secondary{--oui-btn-bg:var(--oui-control);--oui-btn-fg:var(--oui-text);--oui-btn-edge:var(--oui-control-hover);--oui-btn-bg-hover:var(--oui-control-hover);--oui-btn-edge-hover:var(--oui-button-edge)}.oui-btn-success{--oui-btn-tone:var(--oui-success);--oui-btn-tint:var(--oui-success-bg)}.oui-btn-info,.oui-btn-help,.oui-btn-contrast{--oui-btn-tone:var(--oui-info);--oui-btn-tint:var(--oui-info-bg)}.oui-btn-warn{--oui-btn-tone:var(--oui-warning);--oui-btn-tint:var(--oui-warning-bg)}.oui-btn-success,.oui-btn-info,.oui-btn-help,.oui-btn-contrast,.oui-btn-warn{--oui-btn-bg:var(--oui-btn-tint);--oui-btn-fg:var(--oui-btn-tone);--oui-btn-edge:color-mix(in srgb, var(--oui-btn-tone) 32%, transparent);--oui-btn-bg-hover:var(--oui-btn-tint);--oui-btn-edge-hover:var(--oui-btn-tone)}.oui-btn-outlined{--oui-btn-bg:transparent;--oui-btn-fg:var(--oui-primary-text);--oui-btn-edge:color-mix(in srgb, var(--oui-primary-text) 56%, transparent);--oui-btn-bg-hover:var(--oui-primary-soft);--oui-btn-edge-hover:var(--oui-btn-edge)}.oui-btn-outlined.oui-btn-danger{--oui-btn-fg:var(--oui-danger);--oui-btn-edge:color-mix(in srgb, var(--oui-danger) 56%, transparent);--oui-btn-bg-hover:var(--oui-danger-bg)}.oui-btn-outlined.oui-btn-secondary{--oui-btn-fg:var(--oui-text);--oui-btn-edge:var(--oui-control-border);--oui-btn-bg-hover:var(--oui-raised)}.oui-btn-outlined:is(.oui-btn-success,.oui-btn-info,.oui-btn-help,.oui-btn-contrast,.oui-btn-warn){--oui-btn-fg:var(--oui-btn-tone);--oui-btn-edge:color-mix(in srgb, var(--oui-btn-tone) 56%, transparent);--oui-btn-bg-hover:var(--oui-btn-tint)}.oui-btn-text{--oui-btn-bg:transparent;--oui-btn-fg:var(--oui-primary-text);--oui-btn-edge:transparent;--oui-btn-bg-hover:var(--oui-primary-soft);--oui-btn-edge-hover:transparent}.oui-btn-text.oui-btn-danger{--oui-btn-fg:var(--oui-danger);--oui-btn-bg-hover:var(--oui-danger-bg)}.oui-btn-text.oui-btn-secondary{--oui-btn-fg:var(--oui-text);--oui-btn-bg-hover:var(--oui-control);--oui-btn-bg-active:var(--oui-control-hover)}.oui-btn-text:is(.oui-btn-success,.oui-btn-info,.oui-btn-help,.oui-btn-contrast,.oui-btn-warn){--oui-btn-fg:var(--oui-btn-tone);--oui-btn-bg-hover:var(--oui-btn-tint)}.oui-btn-link{--oui-btn-bg:transparent;--oui-btn-fg:var(--oui-primary);--oui-btn-edge:transparent;--oui-btn-bg-hover:transparent;--oui-btn-edge-hover:transparent}.oui-btn-link:not(:disabled):hover .oui-btn-label{text-decoration:underline}.oui-btn:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-dialog-mask{background:var(--oui-mask);z-index:1101;pointer-events:auto;color:var(--oui-text);animation:oui-fade-in .18s var(--oui-ease);justify-content:center;align-items:center;font-size:13px;line-height:1.4;display:flex;position:fixed;inset:0}.oui-dialog-mask-clear{pointer-events:none;background:0 0;animation:none}.oui-dialog{will-change:transform;pointer-events:auto;max-height:90%;color:var(--oui-text);background:var(--oui-surface);border:1px solid var(--oui-border);box-shadow:var(--oui-shadow-overlay);animation:oui-dialog-in .18s var(--oui-ease);border-radius:8px;outline:none;flex-direction:column;display:flex;transform:translate(0)}.oui-dialog-header{flex:none;justify-content:space-between;align-items:center;padding:16px 20px 12px;display:flex}.oui-dialog-title{font-size:15px;font-weight:600}.oui-dialog-header-actions{align-items:center;gap:6.5px;display:flex}.oui-dialog-content{flex:auto;padding:0 20px 20px;overflow:auto}.oui-dialog-footer{flex:none;justify-content:flex-end;gap:8px;padding:0 20px 16px;display:flex}.oui-input,.oui-textarea{font:inherit;color:var(--oui-text);background:var(--oui-surface);border:1px solid var(--oui-control-border);appearance:none;border-radius:4px;margin:0;padding:6px 10px;font-size:13px;font-weight:400;transition:background .12s,color .12s,border-color .12s,outline-color .12s,box-shadow .12s}.oui-input{line-height:1.4}.oui-textarea{line-height:inherit}:is(.oui-input,.oui-textarea).oui-invalid{border-color:var(--oui-danger)}:is(.oui-input,.oui-textarea):enabled:is(:hover,:focus){border-color:var(--oui-primary-mark)}:is(.oui-input,.oui-textarea):enabled:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:1px}:is(.oui-input,.oui-textarea):disabled{opacity:1;color:var(--oui-muted);background:var(--oui-raised)}:is(.oui-input,.oui-textarea)::placeholder{color:var(--oui-muted)}:is(.oui-input,.oui-textarea).oui-invalid::placeholder{color:var(--oui-danger)}:is(.oui-input,.oui-textarea).oui-mono{font-family:inherit;font-size:13px}.oui-input.oui-inputnumber-input,:is(.oui-input,.oui-textarea).oui-num{font-variant-numeric:tabular-nums}:is(.oui-input,.oui-textarea).oui-input-sm{padding:3px 8px;font-size:12px}:is(.oui-input,.oui-textarea).oui-input-fluid{width:100%}.oui-inputnumber{display:inline-flex;position:relative}.oui-inputnumber-input{flex:auto}.oui-inputnumber-fluid{width:100%}.oui-inputnumber-fluid>.oui-inputnumber-input{width:1%}.oui-inputnumber-stacked>.oui-inputnumber-input{padding-right:36px}.oui-inputnumber-buttons{z-index:1;flex-direction:column;width:26px;display:flex;position:absolute;top:1px;bottom:1px;right:1px}.oui-inputnumber-button{color:var(--oui-ramp-400);cursor:pointer;background:0 0;border:0;flex:auto;justify-content:center;align-items:center;margin:0;padding:0;transition:background .12s,color .12s;display:flex;position:relative}.oui-inputnumber-up{border-radius:0 3px 0 0}.oui-inputnumber-down{border-radius:0 0 3px}.oui-inputnumber-button:not(:disabled):hover{background:var(--oui-raised);color:var(--oui-control-border)}.oui-inputnumber-button:disabled{cursor:auto}.oui-message{--oui-msg-fg:var(--oui-info);--oui-msg-bg:var(--oui-info-bg);outline:1px solid color-mix(in srgb, var(--oui-msg-fg) 32%, transparent);background:var(--oui-msg-bg);color:var(--oui-text);border-radius:4px}.oui-message-success{--oui-msg-fg:var(--oui-success);--oui-msg-bg:var(--oui-success-bg)}.oui-message-warn{--oui-msg-fg:var(--oui-warning);--oui-msg-bg:var(--oui-warning-bg)}.oui-message-error{--oui-msg-fg:var(--oui-danger);--oui-msg-bg:var(--oui-danger-bg)}.oui-message-secondary,.oui-message-contrast{--oui-msg-fg:var(--oui-muted);--oui-msg-bg:var(--oui-raised)}.oui-message-content{align-items:center;gap:8px;padding:6px 10px;display:flex}.oui-message-text{min-width:0;font-weight:500}.oui-message-sm{font-size:.875rem}.oui-message-sm .oui-message-content{padding:4.875px 8.125px}.oui-message-close{width:22.8px;height:22.8px;color:inherit;cursor:pointer;transition:background var(--oui-transition);background:0 0;border:0;border-radius:50%;flex:none;justify-content:center;align-items:center;margin-inline-start:auto;padding:0;display:flex}.oui-message-close:hover{background:color-mix(in srgb, var(--oui-msg-fg) 16%, transparent)}.oui-radio{vertical-align:bottom;-webkit-user-select:none;user-select:none;flex:none;width:16px;height:16px;display:inline-flex;position:relative}.oui-radio-input{opacity:0;z-index:1;cursor:pointer;appearance:none;width:100%;height:100%;margin:0;padding:0;position:absolute;inset:0}.oui-radio-box{border:1px solid var(--oui-control-border);background:var(--oui-surface);border-radius:50%;justify-content:center;align-items:center;width:16px;height:16px;transition:background .12s,color .12s,border-color .12s,box-shadow .12s,outline-color .12s;display:flex}.oui-radio-dot{background:0 0;border-radius:50%;width:9.75px;height:9.75px;transition:transform .12s;transform:scale(.1)}.oui-radio[data-checked]>.oui-radio-box{border-color:var(--oui-primary);background:var(--oui-primary)}.oui-radio[data-checked] .oui-radio-dot{background:var(--oui-on-primary);transform:scale(1)}.oui-radio-input:enabled:hover+.oui-radio-box{border-color:var(--oui-primary-mark)}.oui-radio-input:focus-visible+.oui-radio-box{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-radio.oui-invalid>.oui-radio-box{border-color:var(--oui-danger)}.oui-radio.oui-disabled,.oui-radio-input:disabled{cursor:not-allowed}.oui-radio.oui-disabled>.oui-radio-box{border-color:var(--oui-control-border);background:var(--oui-raised)}.oui-radio.oui-disabled[data-checked] .oui-radio-dot{background:var(--oui-muted)}}@layer utilities{.\\@container{container-type:inline-size}.invisible{visibility:hidden}.visible{visibility:visible}.absolute{position:absolute}.fixed{position:fixed}.relative{position:relative}.static{position:static}.sticky{position:sticky}.container{width:100%}@media (width>=40rem){.container{max-width:40rem}}@media (width>=48rem){.container{max-width:48rem}}@media (width>=64rem){.container{max-width:64rem}}@media (width>=80rem){.container{max-width:80rem}}@media (width>=96rem){.container{max-width:96rem}}.\\!hidden{display:none!important}.block{display:block}.contents{display:contents}.flex{display:flex}.grid{display:grid}.hidden{display:none}.inline{display:inline}.table{display:table}.flex-shrink,.shrink{flex-shrink:1}.flex-grow,.grow{flex-grow:1}.border-collapse{border-collapse:collapse}.transform{transform:var(--tw-rotate-x, ) var(--tw-rotate-y, ) var(--tw-rotate-z, ) var(--tw-skew-x, ) var(--tw-skew-y, )}.resize{resize:both}.flex-wrap{flex-wrap:wrap}.rounded{border-radius:.25rem}.border{border-style:var(--tw-border-style);border-width:1px}.text-lg{font-size:var(--oui-text-lg);line-height:var(--tw-leading,var(--text-lg--line-height))}.text-md{font-size:var(--oui-text-md)}.underline{text-decoration-line:underline}.shadow{--tw-shadow:0 1px 3px 0 var(--tw-shadow-color,#0000001a), 0 1px 2px -1px var(--tw-shadow-color,#0000001a);box-shadow:var(--tw-inset-shadow), var(--tw-inset-ring-shadow), var(--tw-ring-offset-shadow), var(--tw-ring-shadow), var(--tw-shadow)}.ring{--tw-ring-shadow:var(--tw-ring-inset, ) 0 0 0 calc(1px + var(--tw-ring-offset-width)) var(--tw-ring-color,currentcolor);box-shadow:var(--tw-inset-shadow), var(--tw-inset-ring-shadow), var(--tw-ring-offset-shadow), var(--tw-ring-shadow), var(--tw-shadow)}.outline{outline-style:var(--tw-outline-style);outline-width:1px}.blur{--tw-blur:blur(8px);filter:var(--tw-blur, ) var(--tw-brightness, ) var(--tw-contrast, ) var(--tw-grayscale, ) var(--tw-hue-rotate, ) var(--tw-invert, ) var(--tw-saturate, ) var(--tw-sepia, ) var(--tw-drop-shadow, )}.\\!filter{filter:var(--tw-blur, ) var(--tw-brightness, ) var(--tw-contrast, ) var(--tw-grayscale, ) var(--tw-hue-rotate, ) var(--tw-invert, ) var(--tw-saturate, ) var(--tw-sepia, ) var(--tw-drop-shadow, )!important}.filter{filter:var(--tw-blur, ) var(--tw-brightness, ) var(--tw-contrast, ) var(--tw-grayscale, ) var(--tw-hue-rotate, ) var(--tw-invert, ) var(--tw-saturate, ) var(--tw-sepia, ) var(--tw-drop-shadow, )}.transition{transition-property:color,background-color,border-color,outline-color,text-decoration-color,fill,stroke,--tw-gradient-from,--tw-gradient-via,--tw-gradient-to,opacity,box-shadow,transform,translate,scale,rotate,filter,-webkit-backdrop-filter,backdrop-filter,display,content-visibility,overlay,pointer-events;transition-timing-function:var(--tw-ease,var(--default-transition-timing-function));transition-duration:var(--tw-duration,var(--default-transition-duration))}.select-all{-webkit-user-select:all;user-select:all}}@font-face{font-family:Manrope;src:url(data:font/woff2;base64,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)format(\"woff2\");font-weight:400 700;font-style:normal;font-display:swap}@property --tw-rotate-x{syntax:\"*\";inherits:false}@property --tw-rotate-y{syntax:\"*\";inherits:false}@property --tw-rotate-z{syntax:\"*\";inherits:false}@property --tw-skew-x{syntax:\"*\";inherits:false}@property --tw-skew-y{syntax:\"*\";inherits:false}@property --tw-border-style{syntax:\"*\";inherits:false;initial-value:solid}@property --tw-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-shadow-color{syntax:\"*\";inherits:false}@property --tw-shadow-alpha{syntax:\"<percentage>\";inherits:false;initial-value:100%}@property --tw-inset-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-inset-shadow-color{syntax:\"*\";inherits:false}@property --tw-inset-shadow-alpha{syntax:\"<percentage>\";inherits:false;initial-value:100%}@property --tw-ring-color{syntax:\"*\";inherits:false}@property --tw-ring-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-inset-ring-color{syntax:\"*\";inherits:false}@property --tw-inset-ring-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-ring-inset{syntax:\"*\";inherits:false}@property --tw-ring-offset-width{syntax:\"<length>\";inherits:false;initial-value:0}@property --tw-ring-offset-color{syntax:\"*\";inherits:false;initial-value:#fff}@property --tw-ring-offset-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-outline-style{syntax:\"*\";inherits:false;initial-value:solid}@property --tw-blur{syntax:\"*\";inherits:false}@property --tw-brightness{syntax:\"*\";inherits:false}@property --tw-contrast{syntax:\"*\";inherits:false}@property --tw-grayscale{syntax:\"*\";inherits:false}@property --tw-hue-rotate{syntax:\"*\";inherits:false}@property --tw-invert{syntax:\"*\";inherits:false}@property --tw-opacity{syntax:\"*\";inherits:false}@property --tw-saturate{syntax:\"*\";inherits:false}@property --tw-sepia{syntax:\"*\";inherits:false}@property --tw-drop-shadow{syntax:\"*\";inherits:false}@property --tw-drop-shadow-color{syntax:\"*\";inherits:false}@property --tw-drop-shadow-alpha{syntax:\"<percentage>\";inherits:false;initial-value:100%}@property --tw-drop-shadow-size{syntax:\"*\";inherits:false}.oui-icon{flex:none;display:block}.oui-icon[data-tone]{color:var(--oui-tone)}.oui-tile{border-radius:var(--oui-radius);color:var(--oui-tone);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);flex:none;place-items:center;display:inline-grid}.oui-appbar{z-index:10;background:var(--oui-surface);box-shadow:0 1px 0 var(--oui-border);position:sticky;top:0;container:oui-appbar/inline-size}.oui-appbar-row{align-items:stretch;gap:0 var(--oui-s4);min-height:44px;padding:0 var(--oui-s4);display:flex}.oui-appbar-id{align-items:center;gap:var(--oui-s2);flex:none;display:flex}.oui-appbar-mark{border-radius:var(--oui-radius-lg);width:26px;height:26px;color:var(--oui-on-solid);background:var(--oui-accent-solid);place-items:center;display:grid}.oui-appbar-mark :is(svg,img){width:17px;height:17px;display:block}.oui-appbar-name{letter-spacing:-.005em;white-space:nowrap;font-size:14px;font-weight:700}.oui-appbar-tabs{flex:none;align-items:stretch;display:flex}.oui-appbar-tab{cursor:pointer;color:var(--oui-muted);white-space:nowrap;transition:color var(--oui-fast);background:0 0;border:0;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex;position:relative}.oui-appbar-tab:hover{color:var(--oui-text)}.orca-ui .oui-appbar-tab:focus-visible{outline-offset:-3px;border-radius:var(--oui-radius)}.oui-appbar-tab[aria-selected=true]{color:var(--oui-text)}.oui-appbar-tab[aria-selected=true]:after{content:\"\";background:var(--oui-accent);border-radius:2px 2px 0 0;height:2px;position:absolute;inset:auto 8px 0}.oui-appbar-count{min-width:18px;font-size:var(--oui-text-xs);text-align:center;color:var(--oui-muted);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);border-radius:9px;padding:0 5px;line-height:18px}.oui-appbar-attention{background:var(--oui-warning);border-radius:50%;flex:none;width:7px;height:7px}.oui-appbar-status{justify-content:flex-end;align-items:center;gap:var(--oui-s2);min-width:0;font-size:var(--oui-text-sm);color:var(--oui-muted);white-space:nowrap;flex:0 auto;display:flex;overflow:hidden}.oui-appbar-status>.oui-status{flex:none}.oui-appbar-status>:not(.oui-status){text-overflow:ellipsis;min-width:0;overflow:hidden}.oui-appbar-actions{align-items:center;gap:var(--oui-s2);flex:none;display:flex}:where(.oui-appbar-row[data-stacked]){flex-wrap:wrap}:where(.oui-appbar-row[data-stacked])>:is(.oui-appbar-id,.oui-appbar-status,.oui-appbar-actions){min-height:40px}:where(.oui-appbar-row[data-stacked])>.oui-appbar-status{flex:999 1 0}:where(.oui-appbar-row[data-stacked]>.oui-appbar-status)>.oui-status{flex:0 auto}:where(.oui-appbar-row[data-crowded])>.oui-appbar-actions{padding-bottom:var(--oui-s2);flex-wrap:wrap;flex:1 0 100%;order:4;justify-content:flex-end}:where(.oui-appbar-row[data-crowded])>.oui-appbar-status>.oui-status{flex:none}:where(.oui-appbar-row[data-stacked])>.oui-appbar-tabs{min-width:0;box-shadow:inset 0 1px 0 var(--oui-border);flex-wrap:wrap;flex:1 0 100%;order:5;margin-inline:-10px}:where(.oui-appbar-row[data-stacked]) .oui-appbar-tab{min-height:36px}.oui-details{text-align:start;min-width:0}.oui-details-summary{border-radius:var(--oui-radius);min-height:24px;font-size:var(--oui-text-sm);color:var(--oui-muted);cursor:pointer;-webkit-user-select:none;user-select:none;align-items:center;gap:4px;padding:0 6px 0 2px;font-weight:600;list-style:none;display:inline-flex}.oui-details-summary::-webkit-details-marker{display:none}.oui-details-summary:hover{color:var(--oui-text)}.oui-details-summary>.oui-icon{transition:transform var(--oui-fast) var(--oui-ease)}.oui-details[open]>.oui-details-summary>.oui-icon{transform:rotate(90deg)}.oui-details-body{justify-items:start;gap:var(--oui-s2);margin-top:var(--oui-s1);display:grid}.oui-details-text{width:100%;max-height:180px;padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-inset);-webkit-user-select:text;user-select:text;overflow:auto}.oui-details-copy{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);font:inherit;font-size:var(--oui-text-sm);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-details-copy:hover{background:var(--oui-raised)}.oui-banner{border-radius:var(--oui-radius-lg);background:var(--oui-tone-soft);min-width:0;max-width:100%;min-height:36px;box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 40%, transparent);flex-wrap:wrap;align-content:center;align-items:flex-start;gap:4px 10px;padding:4px 8px 4px 12px;display:flex}.oui-banner[data-tone=info]{background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border)}.oui-banner-icon{margin-top:4px}.oui-banner-text{flex:150px;min-width:0;padding-block:3px}.oui-banner-text>strong{margin-inline-end:4px;font-weight:700}.oui-banner-actions{flex-wrap:wrap;gap:6px;margin-block:-1px;margin-inline-start:auto;display:flex}.oui-banner-details{flex:1 0 100%}.oui-banner[data-dismissible]{position:relative}.oui-banner[data-dismissible=actions]{padding-inline-end:40px}.oui-banner[data-dismissible=text]>.oui-banner-text:before{content:\"\";float:right;width:30px;height:18px}.oui-banner-close{border-radius:var(--oui-radius);width:28px;height:28px;color:var(--oui-muted);cursor:pointer;background:0 0;border:0;place-items:center;display:inline-grid;position:absolute;top:4px;right:6px}@media (width<=640px){.oui-banner-text{flex-basis:calc(100% - 26px)}.oui-banner-actions{margin-inline-start:26px}}.oui-banner[data-compact]{min-height:32px;padding-block:2px}.oui-banner[data-compact]:not([data-open]) .oui-banner-text{white-space:nowrap;align-items:baseline;min-width:0;padding-block:4px;display:flex}.oui-banner[data-compact]:not([data-open]) .oui-banner-text>strong{text-overflow:ellipsis;flex:0 auto;min-width:0;overflow:hidden}.oui-banner[data-compact]:not([data-open]) .oui-banner-body{text-overflow:ellipsis;flex:1 1 0;min-width:0;overflow:hidden}.oui-banner[data-compact]:not([data-open]) .oui-banner-body :is(p,ol,ul,li){margin:0;padding:0;display:inline}.oui-banner[data-compact]:not([data-open]) .oui-banner-body li+li:before{content:\" · \"}.oui-banner[data-compact][data-open] .oui-banner-body :is(p,ol,ul){margin:var(--oui-s1) 0 0}.oui-banner[data-compact][data-open] .oui-banner-body :is(ol,ul){padding-inline-start:1.25em}.oui-banner[data-compact] .oui-banner-actions{flex-wrap:nowrap}.oui-banner-more{border-radius:var(--oui-radius);min-height:24px;font:inherit;font-size:var(--oui-text-sm);color:var(--oui-text);cursor:pointer;text-underline-offset:2px;background:0 0;border:0;padding:2px 6px;text-decoration:underline}.oui-banner-close:hover{color:var(--oui-text)}.oui-banner-more:hover,.oui-banner-close:hover{background:color-mix(in srgb, var(--oui-tone) 14%, transparent)}.oui-disclosure{min-width:0}.oui-disclosure-summary{cursor:pointer;border-radius:var(--oui-radius);-webkit-user-select:none;user-select:none;list-style:none;display:block}.oui-disclosure-summary::-webkit-details-marker{display:none}.oui-disclosure-head{align-items:center;gap:var(--oui-s2);min-height:32px;padding:0 var(--oui-s2) 0 var(--oui-s1);display:flex}.oui-disclosure-summary:hover{background:var(--oui-raised)}.oui-disclosure-chevron{color:var(--oui-muted);transition:transform var(--oui-fast) var(--oui-ease);flex:none}.oui-disclosure[open]>.oui-disclosure-summary .oui-disclosure-chevron{transform:rotate(90deg)}.oui-disclosure-title{overflow-wrap:anywhere;flex:auto;min-width:0;font-weight:600}.oui-disclosure-meta{flex:none;margin-inline-start:auto}.oui-disclosure-body{padding:var(--oui-s2) 0 var(--oui-s1) calc(var(--oui-s1) + 14px + var(--oui-s2))}.oui-disclosure[data-boxed]{border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border)}.oui-disclosure[data-boxed]>.oui-disclosure-summary{border-radius:var(--oui-radius-lg)}.oui-disclosure[data-boxed]>.oui-disclosure-summary>.oui-disclosure-head{min-height:40px;padding-inline:var(--oui-s3)}.oui-disclosure[data-boxed][open]>.oui-disclosure-summary{box-shadow:inset 0 -1px 0 var(--oui-border)}.oui-disclosure[data-boxed]>.oui-disclosure-body{padding:var(--oui-s3)}@media (prefers-reduced-motion:reduce){.oui-disclosure-chevron{transition:none}}.oui-empty{align-content:center;justify-items:center;gap:var(--oui-s3);padding:var(--oui-s6) var(--oui-s4);text-align:center;min-height:100%;display:grid}.oui-empty-text{gap:2px;max-width:44ch;display:grid}.oui-empty-mark{border-radius:var(--oui-radius);width:34px;height:34px;color:var(--oui-muted);background:var(--oui-raised);place-items:center;display:grid}.oui-empty-image{object-fit:contain;width:144px;height:144px;display:block}.oui-empty[data-compact] .oui-empty-image{width:56px;height:56px}.oui-empty .oui-strong{font-weight:700}.oui-empty-spin{border:2px solid;border-right-color:#0000;border-radius:50%;width:16px;height:16px;animation:.9s linear infinite oui-turn}.oui-empty[data-compact]{text-align:start;padding:var(--oui-s3) var(--oui-s4);justify-content:center;place-items:center start;gap:var(--oui-s3);grid-template-columns:auto minmax(0,auto) auto}.oui-empty>.oui-empty-details{text-align:center;width:100%;max-width:60ch}.oui-empty[data-compact]>.oui-empty-details{text-align:start;grid-column:1/-1}.oui-empty[data-compact] .oui-empty-mark{width:30px;height:30px}.oui-camera{aspect-ratio:var(--oui-camera-w,16) / var(--oui-camera-h,9);background:var(--oui-inset);border-radius:0 0 var(--oui-radius-lg) var(--oui-radius-lg);min-height:120px;display:grid;position:relative;overflow:hidden}.oui-camera-picture{object-fit:cover;width:100%;height:100%;min-height:0;display:block}.oui-camera[data-fit=contain] .oui-camera-picture{object-fit:contain}.oui-camera>.oui-empty{min-height:0}.oui-camera-overlay{inset:auto var(--oui-s2) var(--oui-s2);gap:var(--oui-s1);pointer-events:none;flex-wrap:wrap;display:flex;position:absolute}.oui-camera-overlay>.oui-chip{color:#fff;box-shadow:none;background:#0000009e}@keyframes oui-fade-in{0%{opacity:0}}@keyframes oui-dialog-in{0%{opacity:0;transform:scale(.93)}}.oui-dialog[data-dlg]{width:420px;max-width:calc(100vw - 32px);overflow-y:auto}.oui-confirm-body{gap:var(--oui-s2);overflow-wrap:anywhere;color:var(--oui-text);display:grid}.orca-ui .oui-dialog[data-dlg] .oui-dialog-title{overflow-wrap:anywhere;min-width:0}.orca-ui .oui-dialog[data-dlg] .oui-dialog-footer{flex-wrap:wrap}.orca-ui .oui-dialog-footer .oui-btn[data-dlg]{white-space:normal;overflow-wrap:anywhere}@media (width<=240px),(height<=320px){.oui-dialog[data-dlg]{max-width:calc(100vw - 12px)}.orca-ui .oui-dialog[data-dlg] :is(.oui-dialog-header,.oui-dialog-content,.oui-dialog-footer){padding:var(--oui-s2)}.orca-ui .oui-dialog[data-dlg] .oui-dialog-footer .oui-btn{padding-inline:var(--oui-s1);flex-grow:1}}@media (height<=320px),(width<=128px){.orca-ui .oui-dialog[data-dlg] .oui-dialog-content{flex:none;overflow:visible}}.oui-control-row{align-items:center;gap:var(--oui-s2) var(--oui-s3);grid-template-columns:minmax(84px,1fr) minmax(0,auto) auto;min-height:44px;display:grid}.oui-control-row-label{align-items:center;gap:var(--oui-s2);min-width:0;display:flex}.oui-control-row-value{color:var(--oui-muted);text-align:end}.oui-control-row-control{justify-content:flex-end;align-items:center;gap:var(--oui-s1);display:flex}.oui-controls{gap:var(--oui-s3) var(--oui-s8);grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));align-items:start;display:grid}.oui-controls-group{min-width:0;display:grid}.oui-controls-group>.oui-label{align-items:center;gap:var(--oui-s1);min-height:22px;display:flex}.oui-controls-group>:where(.oui-control-row,.oui-setpoint)+:where(.oui-control-row,.oui-setpoint){border-top:1px solid var(--oui-border)}.oui-menu[role=menu]{z-index:1102;pointer-events:auto;box-sizing:border-box;border-radius:var(--oui-radius);background:var(--oui-raised);min-width:min(176px, var(--oui-menu-width));max-width:var(--oui-menu-width);overscroll-behavior:contain;box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-overlay);padding:4px;position:fixed;top:0;left:0;overflow:auto}.oui-menu[role=menu]>.oui-menu-item{align-items:center;gap:var(--oui-s2);border-radius:var(--oui-radius-sm);width:100%;min-height:30px;font:inherit;color:var(--oui-text);cursor:pointer;text-align:start;white-space:normal;overflow-wrap:anywhere;background:0 0;border:0;padding:4px 8px;display:flex}.oui-menu[role=menu]>.oui-menu-item>.oui-icon{color:var(--oui-muted);flex:none}.oui-menu[role=menu]>.oui-menu-item:hover,.oui-menu[role=menu]>.oui-menu-item:focus-visible{background:var(--oui-control)}.oui-menu[role=menu]>.oui-menu-item:hover>.oui-icon,.oui-menu[role=menu]>.oui-menu-item:focus-visible>.oui-icon{color:var(--oui-text)}.oui-menu[role=menu]>.oui-menu-item:disabled{opacity:.45;cursor:not-allowed}.oui-menu[role=menu]>.oui-menu-item[data-danger],.oui-menu[role=menu]>.oui-menu-item[data-danger]>.oui-icon{color:var(--oui-danger)}.oui-menu[role=menu]>.oui-menu-sep{background:var(--oui-border);border:0;height:1px;margin:4px 2px}.oui-dash-board{gap:var(--oui-s2);min-width:0;display:grid}.oui-dash-bar{align-items:center;gap:var(--oui-s1);min-height:var(--oui-control-sm);flex-wrap:wrap;display:flex}.oui-dash-bar[data-away]{flex-wrap:nowrap;display:inline-flex}.oui-dash-bar[data-away]>.oui-spacer{display:none}.oui-dash-pick{min-width:160px;max-width:260px}.oui-dash-strip{gap:var(--oui-s2);padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border);display:grid}.oui-dash-name{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}.oui-dash-error{color:var(--oui-danger);font-size:var(--oui-text-sm);flex-basis:100%}.oui-dash-cell[data-open]{z-index:4}.oui-dash-pop{z-index:2;gap:var(--oui-s2);width:max-content;min-width:200px;max-width:min(320px,100vw - 32px);padding:var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-overlay);cursor:default;-webkit-user-select:text;user-select:text;display:grid;position:absolute;top:44px}.oui-dash-pop[data-side=end]{right:6px}.oui-dash-pop[data-side=start]{left:6px}.oui-dash-set-row{align-items:center;gap:var(--oui-s2);cursor:pointer;min-height:28px;display:flex}.oui-dash-set-row[data-kind=choice]{gap:var(--oui-s1);cursor:default;display:grid}.oui-dash-set-row[data-kind=choice]>span{font-size:var(--oui-text-sm);color:var(--oui-muted);font-weight:600}.oui-dash-pop-close{justify-self:end}.oui-dash-cat{gap:var(--oui-s1) var(--oui-s3);grid-template-columns:repeat(auto-fill,minmax(min(100%,260px),1fr));display:grid}.oui-dash-cat-item{align-items:center;gap:var(--oui-s2);min-height:36px;display:flex}.oui-dash-cat-text{flex:auto;min-width:0;display:grid}.oui-dash-hint{margin:0}.oui-dash-empty{padding:var(--oui-s6);text-align:center;grid-column:1/-1;margin:0}.oui-dash-grid{grid-template-columns:repeat(12,minmax(0,1fr));grid-auto-rows:minmax(32px,auto);gap:12px;min-width:0;display:grid;position:relative}.oui-dash-cell{min-width:0;position:relative}.oui-dash-grid[data-packed]>.oui-dash-cell{align-self:start}.oui-dash-cell[data-fill]{min-height:0;container:oui-cell/size}.oui-dash-body,.oui-dash-body>.oui-panel{height:100%;min-height:0}.oui-dash-body>.oui-panel>.oui-panel-body{min-height:0;container:oui-widget/inline-size}.oui-dash-cell[data-fill] .oui-dash-body>.oui-panel>.oui-panel-body{overflow:auto;container:oui-widget/size}.oui-dash-grid[data-max] .oui-dash-body>.oui-panel>.oui-panel-body{overflow:auto}.oui-dash-grid[data-narrow]{flex-direction:column;display:flex}.oui-dash-grid[data-narrow]>.oui-dash-cell{container:oui-cell/inline-size}.oui-dash-grid[data-narrow] .oui-dash-body>.oui-panel>.oui-panel-body{overflow:visible;container:oui-widget/inline-size}.oui-dash-grid:not([data-narrow]) [data-fill] .oui-panel-body>.oui-camera{width:min(100%, 100cqh * var(--oui-camera-w,16) / var(--oui-camera-h,9));border-radius:0;min-height:0;margin:0 auto auto}.oui-dash-grid:not([data-narrow]) [data-fill] .oui-panel-body:has(>.oui-camera){background:var(--oui-inset);border-radius:0 0 var(--oui-radius-lg) var(--oui-radius-lg);display:flex}.oui-dash-grid[data-max]{display:block}.oui-dash-board[data-editing] .oui-dash-body>.oui-panel>.oui-panel-head>*{visibility:hidden}.oui-dash-board[data-editing] .oui-dash-grid{background-image:radial-gradient(circle, var(--oui-control-border) 1px, transparent 1.4px);background-position:-6px -6px;background-size:calc(8.33333% + 1px) 44px;min-height:160px}.oui-dash-frame{z-index:1;border-radius:var(--oui-radius-lg);background:color-mix(in srgb, var(--oui-background) 45%, transparent);box-shadow:inset 0 0 0 1px var(--oui-control-border);cursor:grab;touch-action:none;-webkit-user-select:none;user-select:none;position:absolute;inset:0}.oui-dash-frame:hover{box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-dash-frame:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-dash-frame-bar{align-items:center;gap:var(--oui-s1);border-radius:var(--oui-radius);background:var(--oui-raised);max-width:calc(100% - 12px);box-shadow:inset 0 0 0 1px var(--oui-border);padding:2px;display:flex;position:absolute;inset:6px 6px auto auto}.oui-dash-frame-name{text-overflow:ellipsis;white-space:nowrap;flex:0 auto;min-width:0;padding:2px 6px;font-weight:700;overflow:hidden}.oui-dash-frame-name>.oui-num{color:var(--oui-muted);margin-inline-start:var(--oui-s2);font-weight:400}.oui-dash-cell[data-dragged]{z-index:3}.oui-dash-cell[data-dragged] .oui-dash-frame{cursor:grabbing;background:color-mix(in srgb, var(--oui-surface) 60%, transparent);box-shadow:inset 0 0 0 1px var(--oui-primary-mark), var(--oui-shadow-overlay)}.oui-dash-slot{border-radius:var(--oui-radius-lg);background:var(--oui-primary-soft);box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-dash-handle{background:var(--oui-surface);width:10px;height:10px;box-shadow:inset 0 0 0 1px var(--oui-control-border);border-radius:2px;position:absolute}.oui-dash-frame:hover>.oui-dash-handle,.oui-dash-frame:focus-visible>.oui-dash-handle,.oui-dash-cell[data-dragged] .oui-dash-handle{box-shadow:inset 0 0 0 1.5px var(--oui-primary-mark)}.oui-dash-handle[data-handle=n],.oui-dash-handle[data-handle=s]{cursor:ns-resize;width:24px;height:6px;left:calc(50% - 12px)}.oui-dash-handle[data-handle=e],.oui-dash-handle[data-handle=w]{cursor:ew-resize;width:6px;height:24px;top:calc(50% - 12px)}.oui-dash-handle[data-handle=n]{top:0}.oui-dash-handle[data-handle=s]{bottom:0}.oui-dash-handle[data-handle=e]{right:0}.oui-dash-handle[data-handle=w]{left:0}.oui-dash-handle[data-handle=nw]{cursor:nwse-resize;top:0;left:0}.oui-dash-handle[data-handle=se]{cursor:nwse-resize;bottom:0;right:0}.oui-dash-handle[data-handle=ne]{cursor:nesw-resize;top:0;right:0}.oui-dash-handle[data-handle=sw]{cursor:nesw-resize;bottom:0;left:0}@media (prefers-reduced-motion:no-preference){.oui-dash-cell:not([data-dragged]){transition:transform var(--oui-fast) var(--oui-ease)}}@media (forced-colors:active){.oui-dash-frame{border:1px solid canvastext}.oui-dash-handle{background:canvastext}}.oui-job{min-width:0;container:oui-job/inline-size}.oui-job-block{align-items:center;gap:var(--oui-s3) var(--oui-s5);grid-template-columns:minmax(0,1fr);min-width:0;display:grid}.oui-job-block[data-thumb]{grid-template-columns:auto minmax(0,1fr)}.oui-job-block[data-thumb]>:not(.oui-job-thumb,.oui-job-id){grid-column:1/-1}.oui-job-thumb{border-radius:var(--oui-radius);background:var(--oui-inset);width:72px;height:72px;box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-job-thumb>:is(img,svg){object-fit:contain;max-width:100%;max-height:100%;display:block}.oui-job-id{gap:2px;min-width:0;display:grid}.oui-job-status{margin-bottom:2px}.oui-job-name{font-size:var(--oui-text-lg);overflow-wrap:anywhere;-webkit-line-clamp:2;line-clamp:2;-webkit-box-orient:vertical;font-weight:700;line-height:1.3;display:-webkit-box;overflow:hidden}.oui-job-detail{font-size:var(--oui-text-sm);color:var(--oui-muted)}.oui-job-progress{align-items:center;gap:var(--oui-s3);min-width:0;display:flex}.oui-job-figure{min-width:2.4ch;font-size:var(--oui-text-2xl);letter-spacing:-.02em;flex:none;font-weight:700;line-height:1}.oui-job-figure>span{letter-spacing:0;color:var(--oui-muted);margin-inline-start:.08em;font-size:.5em;font-weight:600}.oui-job-bar{background:var(--oui-border);border-radius:4px;flex:1 1 0;min-width:60px;height:8px;overflow:hidden}.oui-job-bar>span{border-radius:inherit;background:var(--oui-primary-mark);height:100%;transition:width .4s linear;display:block}.oui-job-bar[data-indeterminate]>span{width:32%;animation:oui-slide 1.4s var(--oui-ease) infinite}.oui-job-stats{align-items:center;gap:var(--oui-s2) var(--oui-s5);flex-wrap:wrap;display:flex}.oui-job-actions{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}@container oui-job (width>=640px){.oui-job:not([data-compact])>.oui-job-block{grid-template-columns:minmax(0,1fr) fit-content(48%);grid-template-areas:\"id actions\"\"stats actions\"\"progress progress\"}.oui-job:not([data-compact])>.oui-job-block[data-thumb]{grid-template-columns:auto minmax(0,1fr) fit-content(48%);grid-template-areas:\"thumb id actions\"\"thumb stats actions\"\"progress progress progress\"}.oui-job:not([data-compact])>.oui-job-block>.oui-job-thumb{grid-area:thumb;align-self:start}.oui-job:not([data-compact])>.oui-job-block>.oui-job-id{grid-area:id}.oui-job:not([data-compact])>.oui-job-block>.oui-job-stats{grid-area:stats}.oui-job:not([data-compact])>.oui-job-block>.oui-job-progress{grid-area:progress}.oui-job:not([data-compact])>.oui-job-block>.oui-job-actions{grid-area:actions;justify-content:flex-end;align-self:start}}@container oui-job (width>=1100px){.oui-job:not([data-compact])>.oui-job-block{grid-template-columns:minmax(180px,1fr) minmax(220px,1.1fr) auto auto;grid-template-areas:none}.oui-job:not([data-compact])>.oui-job-block[data-thumb]{grid-template-columns:auto minmax(180px,1fr) minmax(220px,1.1fr) auto auto;grid-template-areas:none}.oui-job:not([data-compact])>.oui-job-block>:is(.oui-job-thumb,.oui-job-id,.oui-job-progress,.oui-job-stats,.oui-job-actions){grid-area:auto;align-self:auto}}.oui-job[data-compact] .oui-job-block{gap:var(--oui-s2)}.oui-job[data-compact] .oui-job-name{font-size:var(--oui-text-md);-webkit-line-clamp:1;line-clamp:1}.oui-job[data-compact] .oui-job-figure{font-size:var(--oui-text-xl)}.oui-job[data-compact] .oui-job-thumb{width:44px;height:44px}.oui-job[data-stale] .oui-job-bar>span{background:var(--oui-control-border)}.oui-job[data-stale] .oui-job-figure{color:var(--oui-muted)}@keyframes oui-slide{0%{transform:translate(-100%)}to{transform:translate(320%)}}.oui-kv{gap:6px var(--oui-s4);grid-template-columns:max-content minmax(0,1fr);display:grid}.oui-kv-row{display:contents}.oui-kv dt{color:var(--oui-muted)}.oui-kv dd{overflow-wrap:anywhere;min-width:0}.oui-kv[data-inline]{gap:var(--oui-s3) var(--oui-s6);flex-wrap:wrap;display:flex}.oui-kv[data-inline] .oui-kv-row{gap:2px;display:grid}.oui-kv[data-inline] dt{font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;font-weight:600}.oui-kv[data-inline] dd{font-weight:600}.oui-status{--oui-status:var(--oui-muted);--oui-status-bg:var(--oui-raised);width:fit-content;min-width:0;max-width:100%;height:22px;font-size:var(--oui-text-sm);white-space:nowrap;color:var(--oui-status);background:var(--oui-status-bg);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-status) 32%, transparent);border-radius:11px;align-items:center;gap:5px;padding:0 9px 0 7px;font-weight:650;line-height:1;display:inline-flex}.oui-status[data-variant=plain]{height:auto;box-shadow:none;background:0 0;border-radius:0;padding:0;line-height:1.3}.oui-status[data-state=ok]{--oui-status:var(--oui-success);--oui-status-bg:var(--oui-success-bg)}.oui-status:is([data-state=busy],[data-state=pending]){--oui-status:var(--oui-info);--oui-status-bg:var(--oui-info-bg)}.oui-status:is([data-state=warn],[data-state=stale]){--oui-status:var(--oui-warning);--oui-status-bg:var(--oui-warning-bg)}.oui-status[data-state=error]{--oui-status:var(--oui-danger);--oui-status-bg:var(--oui-danger-bg)}.oui-status-label{text-overflow:ellipsis;overflow:hidden}.oui-status-dot{background:currentColor;border-radius:50%;flex:none;width:8px;height:8px}.oui-status[data-state=idle] .oui-status-dot{background:0 0;box-shadow:inset 0 0 0 1.5px}.oui-status[data-state=connecting] .oui-status-dot{background:0 0;border:1.5px solid;border-right-color:#0000;width:10px;height:10px;animation:.9s linear infinite oui-turn}.oui-status[data-state=busy] .oui-status-dot{position:relative}.oui-status[data-state=busy] .oui-status-dot:after{content:\"\";opacity:0;pointer-events:none;animation:oui-halo 2s var(--oui-ease) infinite;background:currentColor;border-radius:50%;position:absolute;inset:0}@keyframes oui-halo{0%{opacity:.5;transform:scale(1)}70%,to{opacity:0;transform:scale(2.25)}}@media (prefers-reduced-motion:reduce){.oui-status[data-state=busy] .oui-status-dot:after{animation:none}}.oui-fleet{gap:var(--oui-s3);grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));margin:0;padding:0;list-style:none;display:grid}.oui-fleet-card{align-content:start;gap:var(--oui-s3);min-width:0;padding:var(--oui-s3);background:var(--oui-surface);border:1px solid var(--oui-border);border-radius:var(--oui-radius-lg);display:grid}.oui-fleet-card[data-active]{border-color:var(--oui-primary-mark);box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-fleet-head{align-items:center;gap:var(--oui-s2);min-width:0;display:flex}.oui-fleet-id{flex:auto;min-width:0;display:grid}.oui-fleet-head>.oui-status{flex:none}.oui-fleet-pic{cursor:pointer;border-radius:var(--oui-radius);overflow:hidden}.oui-fleet-pic>.oui-camera{border-radius:var(--oui-radius)}.oui-fleet-foot{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-height:26px;display:flex}.oui-fleet-foot>.oui-status{flex:none}.oui-fleet-actions{justify-content:flex-end;gap:var(--oui-s2);flex-wrap:wrap;margin-inline-start:auto;display:flex}.oui-fleet-summary{gap:var(--oui-s2);margin:0 0 var(--oui-s3);flex-wrap:wrap;padding:0;list-style:none;display:flex}.oui-fleet-summary .oui-num{font-weight:700}.oui-fleet[data-dense]{gap:var(--oui-s2);grid-template-columns:repeat(auto-fill,minmax(min(100%,210px),1fr))}.oui-fleet[data-dense] .oui-fleet-card{gap:var(--oui-s2);padding:var(--oui-s2)}.oui-fleet[data-dense] .oui-kv[data-inline]{gap:var(--oui-s1) var(--oui-s4)}.oui-fleet[data-dense] .oui-camera{min-height:0}.oui-thumb{border-radius:var(--oui-radius-sm);color:var(--oui-muted);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);vertical-align:middle;flex:none;justify-content:center;align-items:center;display:inline-flex;overflow:hidden}.oui-thumb>img{object-fit:contain;flex:none;display:block}.oui-files{min-width:0;height:var(--oui-files-height,auto);min-height:min(360px, var(--oui-files-height,360px));padding-block-end:var(--oui-files-room,0px);container:oui-files/inline-size}.oui-files-grid{height:100%;min-height:inherit;background:var(--oui-surface);border-radius:var(--oui-radius-lg);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);grid-template-columns:232px minmax(0,1fr) 300px;display:grid;position:relative;overflow:hidden}.oui-files-grid[data-flat]{grid-template-columns:minmax(0,1fr) 300px}.oui-files-listfoot{padding:var(--oui-s2) var(--oui-s3);border-top:1px solid var(--oui-border)}.oui-files-rail{border-inline-end:1px solid var(--oui-border);background:var(--oui-raised);flex-direction:column;min-width:0;min-height:0;display:flex}.oui-files-railhead{padding:var(--oui-s3) var(--oui-s3) var(--oui-s1)}.oui-files-tree{min-height:0;padding:0 var(--oui-s1) var(--oui-s2);flex:auto;overflow-y:auto}.oui-files-folder{min-height:30px;border-radius:var(--oui-radius);cursor:pointer;color:var(--oui-text);align-items:center;gap:6px;padding-inline-end:var(--oui-s2);display:flex}.oui-files-folder:hover{background:var(--oui-control)}.oui-files-folder[aria-selected=true]{background:var(--oui-control);box-shadow:inset 2px 0 0 var(--oui-primary-mark);font-weight:650}.orca-ui .oui-files-folder:focus-visible{outline-offset:-2px}.oui-files-grid[data-dragging] .oui-files-folder[data-refused]{opacity:.45;background:0 0}.oui-files-grid[data-dragging] .oui-files-folder[data-drop]{background:var(--oui-primary-soft);box-shadow:inset 0 0 0 2px var(--oui-primary-mark)}html[data-oui-drag],html[data-oui-drag] *{-webkit-user-select:none;user-select:none;cursor:grabbing!important}html[data-oui-drag=refused],html[data-oui-drag=refused] *{cursor:not-allowed!important}.oui-files-twisty{width:18px;height:22px;color:var(--oui-muted);border-radius:var(--oui-radius-sm);flex:none;place-items:center;display:grid}.oui-files-twisty[data-branch]:hover{color:var(--oui-text);background:var(--oui-control-hover)}.oui-files-foldername{flex:1 1 0}.oui-files-newfolder{align-items:flex-start;gap:6px;padding-block:3px;padding-inline-end:var(--oui-s2);display:flex}.oui-files-newfolder>.oui-icon,.oui-files-newfolder>svg{margin-top:6px}.oui-files-newname{flex:1 1 0;gap:2px;min-width:0;display:grid}.oui-files-newname>input{width:100%;min-width:0}.oui-files-nameerror{font-size:var(--oui-text-xs);color:var(--oui-danger)}.oui-files-newname>.oui-files-nameerror{white-space:normal}.oui-files-hit{color:inherit;text-decoration:underline;-webkit-text-decoration-color:var(--oui-primary-mark);text-decoration-color:var(--oui-primary-mark);text-underline-offset:2px;background:0 0;padding:0;font-weight:800}.oui-files-views{border-radius:var(--oui-radius);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);margin-inline-start:auto;padding:2px;display:inline-flex}.oui-files-view{border-radius:var(--oui-radius-sm);width:28px;height:24px;color:var(--oui-muted);cursor:pointer;background:0 0;border:0;place-items:center;display:grid}.oui-files-view:hover{color:var(--oui-text)}.oui-files-view[aria-pressed=true]{color:var(--oui-text);background:var(--oui-control);box-shadow:inset 0 0 0 1px var(--oui-control-border)}.oui-files-cards{gap:var(--oui-s2);padding:var(--oui-s3);grid-template-columns:repeat(auto-fill,minmax(min(128px,100%),1fr));display:grid}.oui-files-card{border-radius:var(--oui-radius);grid-template-rows:auto auto;gap:6px;min-width:0;padding:6px;display:grid}.oui-files-cardpic{aspect-ratio:4/3;border-radius:var(--oui-radius-sm);color:var(--oui-muted);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-files-cardpic>img{object-fit:contain;-webkit-user-drag:none;width:100%;height:100%;display:block}@media (height<=420px){.oui-files-cardpic{width:100%;max-height:max(40px,25vh)}}.oui-files-cardtext{gap:2px;min-width:0;display:grid}.oui-files-cardname{overflow-wrap:break-word;word-break:normal;-webkit-line-clamp:2;-webkit-box-orient:vertical;font-weight:600;display:-webkit-box;overflow:hidden}.oui-files-card.oui-files-skeleton>.oui-skeleton:last-child{height:12px}.oui-files-moveto{width:100%}.oui-files-railfoot{padding:var(--oui-s3);border-top:1px solid var(--oui-border)}.oui-files-list{flex-direction:column;min-width:0;min-height:0;display:flex}.oui-files-toolbar,.oui-files-bar,.oui-files-listfoot{flex:none}.orca-ui .oui-files-list:focus-visible{outline-offset:-2px}.oui-files-toolbar{align-items:center;gap:var(--oui-s2) var(--oui-s3);min-height:48px;padding:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;display:flex}.oui-files-path{flex-wrap:wrap;flex:0 auto;align-items:center;gap:2px;min-width:0;margin:0;padding:0;list-style:none;display:flex}.oui-files-path>li{align-items:center;gap:2px;min-width:0;display:inline-flex}.oui-files-path strong{padding:0 4px;font-weight:700}.oui-files-crumb{border-radius:var(--oui-radius-sm);color:var(--oui-muted);cursor:pointer;background:0 0;border:0;padding:2px 4px}.oui-files-crumb:hover{color:var(--oui-text);background:var(--oui-control)}.oui-files-tools{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;margin-inline-start:auto;display:flex}.oui-files-tools>[role=group]{flex-wrap:wrap;max-width:100%}.oui-files-grid[data-flat] .oui-files-tools{flex:auto;margin-inline-start:0}.oui-files-folderactions{align-items:center;gap:var(--oui-s1);display:flex}.oui-files-bar{align-items:center;gap:var(--oui-s2);min-height:40px;padding:4px var(--oui-s3);background:var(--oui-raised);border-block:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-files-move{min-width:150px}.oui-files-scroll{min-height:0;flex:auto;padding-block-end:var(--oui-files-pane-room,0px);overflow:auto}.oui-files-table{border-collapse:collapse;table-layout:fixed;width:100%}.oui-files-table th{z-index:1;height:30px;padding:0 var(--oui-s3);text-align:start;background:var(--oui-surface);box-shadow:inset 0 -1px 0 var(--oui-border);position:sticky;top:0}.oui-files-table .oui-files-row{scroll-margin-block-start:30px}.oui-files-table th.oui-files-col-size{width:96px}.oui-files-table th.oui-files-col-modified{width:168px}.oui-files-table th.oui-files-extra{letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);white-space:nowrap;text-overflow:ellipsis;overflow:hidden}@container oui-files (width<=1100px){.oui-files-table .oui-files-extra{display:none}}@container oui-files (width>=880px){.oui-files-grid[data-flat] .oui-files-table .oui-files-extra{display:table-cell}}.oui-files-scroll[data-blank]>:is(.oui-files-table,.oui-files-cards){display:none}.oui-files-table th.oui-num,.oui-files-table td.oui-num{text-align:end}.oui-files-sort{cursor:pointer;font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);background:0 0;border:0;align-items:center;gap:2px;padding:0;font-weight:600;display:inline-flex}.oui-files-sort:hover{color:var(--oui-text)}.oui-files-table td{height:44px;padding:0 var(--oui-s3);border-bottom:1px solid var(--oui-border);white-space:nowrap;text-overflow:ellipsis;overflow:hidden}.oui-files-table :is(th,td).oui-files-check{width:36px;padding:0 0 0 var(--oui-s3);overflow:visible}.oui-files-check>input{cursor:pointer;width:16px;height:16px;margin:0;display:block}.oui-files-row{cursor:default;-webkit-user-select:none;user-select:none;-webkit-user-drag:none}.oui-files-row img{-webkit-user-drag:none}.oui-files-row:hover{background:var(--oui-raised)}.oui-files-row:is([aria-selected=true],[aria-current]){background:var(--oui-primary-soft)}.oui-files-row[data-dragged],.oui-files-folder[data-dragged]{opacity:.5}.orca-ui .oui-files-row:focus-visible{outline-offset:-2px}.oui-files-name{align-items:center;gap:var(--oui-s2);min-width:0;display:flex}.oui-files-name>.oui-truncate{font-weight:600}.oui-files-skeleton td{height:44px;padding:0 var(--oui-s3);border-bottom:1px solid var(--oui-border)}.oui-files-detail{align-content:start;gap:var(--oui-s3);min-width:0;min-height:0;padding:var(--oui-s3);border-inline-start:1px solid var(--oui-border);grid-auto-rows:max-content;display:grid;overflow-y:auto}.oui-files-preview{aspect-ratio:16/10;border-radius:var(--oui-radius);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-files-preview>img{object-fit:contain;width:100%;height:100%;display:block}.oui-files-detailhead{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.orca-ui .oui-files-detailname{min-width:0;font-size:var(--oui-text-lg);overflow-wrap:anywhere;font-weight:700}.oui-files-detailactions{gap:var(--oui-s2);padding-top:var(--oui-s1);flex-wrap:wrap;display:flex}.oui-files-detailactions button{scroll-margin-block:var(--oui-s2)}.oui-files-names{gap:2px;min-width:0;margin:0;padding:0;list-style:none;display:grid}.oui-files-names>.oui-mono{white-space:pre-wrap;overflow-wrap:anywhere}.oui-files-ghost{z-index:1000;align-items:center;gap:var(--oui-s2);pointer-events:none;opacity:.88;max-width:280px;color:var(--oui-text);background:var(--oui-raised);border-radius:var(--oui-radius);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-overlay);will-change:transform;padding:4px 10px 4px 4px;font-weight:600;display:flex;position:fixed;top:0;left:0}.oui-files-ghostcount{min-width:18px;height:18px;font-size:var(--oui-text-xs);text-align:center;color:var(--oui-on-primary);background:var(--oui-primary);border-radius:9px;padding:0 5px;font-weight:700;line-height:18px;position:absolute;top:-7px;left:26px}@container oui-files (width<=980px){.oui-files-grid{grid-template-rows:minmax(0,1fr) fit-content(40%);grid-template-columns:208px minmax(0,1fr)}.oui-files-grid[data-flat]{grid-template-columns:minmax(0,1fr)}.oui-files-detail{border-inline-start:0;border-top:1px solid var(--oui-border);grid-column:1/-1;grid-template-columns:160px minmax(0,1fr)}.oui-files-detail>.oui-files-preview{grid-row:span 3}.oui-files-detail>.oui-empty{padding-block:var(--oui-s3);grid-column:1/-1}.oui-files-detailactions{bottom:calc(-1 * var(--oui-s3));z-index:1;margin-inline:calc(-1 * var(--oui-s3));padding:var(--oui-s2) var(--oui-s3);background:var(--oui-surface);box-shadow:0 -1px 0 var(--oui-border);grid-column:1/-1;position:sticky}}@container oui-files (width<=620px){.oui-files-grid{grid-template-rows:fit-content(26%) minmax(0,1fr) fit-content(30%);grid-template-columns:minmax(0,1fr)}.oui-files-grid[data-flat]{grid-template-rows:minmax(0,1fr) fit-content(40%)}.oui-files-rail{border-inline-end:0;border-bottom:1px solid var(--oui-border)}.oui-files-table .oui-files-col-modified{display:none}.oui-files-detail{grid-template-columns:96px minmax(0,1fr)}}@container oui-files (width<=200px){.oui-files-toolbar,.oui-files-bar{padding-inline:6px}.orca-ui :is(.oui-files-tools,.oui-files-bar) .oui-btn{white-space:normal;overflow-wrap:anywhere;padding-inline:3px}.oui-files-table :is(th,td){padding-inline:2px}.oui-files-table :is(th,td).oui-files-check{width:22px;padding-inline-start:3px}.oui-files-table th.oui-files-col-size{width:min(44%,60px)}.oui-files-sort{overflow-wrap:anywhere;max-width:100%}.oui-files-name{grid-template-columns:minmax(0,1fr);gap:0;display:grid}.oui-files-name>.oui-thumb,.oui-files-name>.oui-thumb img{max-width:18px;max-height:18px}}.oui-files[data-grow] .oui-files-grid{grid-template-rows:none}.oui-files[data-grow] .oui-files-tree{overflow-y:visible}.oui-formrow{align-items:center;gap:var(--oui-s1) var(--oui-s4);min-height:48px;padding:var(--oui-s2) var(--oui-s4);grid-template-columns:minmax(140px,2fr) minmax(0,3fr);display:grid}.oui-formrow-label{gap:1px;min-width:0;display:grid}.oui-formrow-label>:first-child{font-weight:600}.oui-formrow-control{justify-content:flex-start;align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-formrow-control>:where(.oui-input,.oui-password){flex:160px;min-width:0;max-width:100%}.oui-formrow-control>:where(.oui-inputnumber){flex:0 220px;min-width:0;max-width:100%}.oui-formrow-control>:where(.oui-select){flex:220px;min-width:0;max-width:min(100%,340px)}.oui-formrow-control>:where(.oui-select-fluid,.oui-inputnumber-fluid){flex:160px;max-width:100%}.oui-formrow-error{font-size:var(--oui-text-sm);color:var(--oui-danger);flex:1 0 100%}.oui-formrow[data-end] .oui-formrow-control{justify-content:flex-end}.oui-formrow[data-end] .oui-formrow-error{text-align:end}.oui-formrow[data-stacked]{grid-template-columns:minmax(0,1fr)}.oui-formrow[data-stacked] .oui-formrow-control{justify-content:flex-start}@container oui-form (width<=420px){.oui-formrow{grid-template-columns:minmax(0,1fr)}.oui-formrow:is([data-end],:not([data-end])) .oui-formrow-control{justify-content:flex-start}.oui-formrow:is([data-end],:not([data-end])) .oui-formrow-error{text-align:start}}.oui-hint{flex:none;display:inline-flex;position:relative}.oui-hint-btn{width:22px;height:22px;color:var(--oui-muted);cursor:help;background:0 0;border:0;border-radius:50%;place-items:center;padding:0;display:inline-grid}.oui-hint-btn:hover,.oui-hint-btn[aria-expanded=true]{color:var(--oui-text);background:var(--oui-control)}.oui-hint-bubble{z-index:20;width:max-content;max-width:min(300px,100vw - 16px);padding:var(--oui-s2) 10px;border-radius:var(--oui-radius-lg);font-size:var(--oui-text-sm);text-align:start;white-space:normal;color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-control-border), var(--oui-shadow-overlay);font-weight:400;line-height:1.45;position:absolute;top:calc(100% + 4px);left:-8px}.oui-panel{background:var(--oui-surface);border-radius:var(--oui-radius-lg);min-width:0;box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);flex-direction:column;display:flex}.oui-panel[data-fill]{height:100%;min-height:0}.oui-panel-head{align-items:center;gap:var(--oui-s1) var(--oui-s2);min-height:40px;padding:4px var(--oui-s2) 4px var(--oui-s3);border-bottom:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-panel-title{overflow-wrap:anywhere;flex:none;max-width:100%;font-weight:700}.oui-panel-icon+.oui-panel-title{max-width:calc(100% - 16px - var(--oui-s2))}.oui-panel-meta{text-overflow:ellipsis;white-space:nowrap;flex:1 1 0;min-width:0;overflow:hidden}.oui-panel-meta:has(>.oui-status){flex:0 auto}.oui-panel-actions{justify-content:flex-end;align-items:center;gap:var(--oui-s1);flex-wrap:wrap;min-width:0;max-width:100%;margin-inline-start:auto;display:flex}.oui-panel-head>:last-child:not(.oui-panel-actions){margin-inline-end:var(--oui-s1)}.oui-panel-body{min-width:0;padding:var(--oui-s3);flex:auto}.oui-panel[data-flush]>.oui-panel-body{padding:0}.oui-panel[data-fill]>.oui-panel-body{min-height:0;overflow:auto}.oui-panel-foot{align-items:center;gap:var(--oui-s2);padding:var(--oui-s2) var(--oui-s3);border-top:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-formsection{container:oui-form/inline-size}.orca-ui .oui-formsection:focus{outline:none}.oui-formsection-desc{padding:var(--oui-s3) var(--oui-s4) 0;max-width:72ch}.oui-formsection-rows>*+*{border-top:1px solid var(--oui-border)}.oui-list{margin:0;padding:0;list-style:none}.oui-listrow{align-items:stretch;gap:var(--oui-s2);min-height:52px;border-bottom:1px solid var(--oui-border);padding-inline-end:var(--oui-s2);display:flex}.oui-list>.oui-listrow:last-child{border-bottom:0}.oui-listrow-main{align-items:center;gap:var(--oui-s3);min-width:0;padding:var(--oui-s2) 0 var(--oui-s2) var(--oui-s4);flex:1 1 0;display:flex}.orca-ui .oui-listrow-pick{appearance:none;font:inherit;color:inherit;text-align:start;cursor:pointer;background:0 0;border:0}.orca-ui .oui-listrow-pick:focus-visible{outline-offset:-2px}.oui-listrow-pick:hover{background:var(--oui-raised)}.oui-listrow[data-selected]{background:var(--oui-primary-soft);box-shadow:inset 3px 0 0 var(--oui-primary-mark)}.oui-listrow[data-selected] .oui-listrow-pick:hover{background:0 0}.oui-listrow-actions{align-items:center;gap:var(--oui-s1);flex:none;display:flex}.oui-level{background:var(--oui-border);border-radius:3px;min-width:32px;height:6px;display:block;overflow:hidden}.oui-level>span{background:var(--oui-success);border-radius:3px;min-width:3px;height:100%;display:block}.oui-level[data-tone=low]>span{background:var(--oui-warning)}.oui-level[data-tone=critical]>span{background:var(--oui-danger)}.oui-level[data-unknown]{background:repeating-linear-gradient(135deg, var(--oui-border) 0 3px, transparent 3px 6px)}.oui-level[data-unknown]>span{display:none}.oui-pagehead{align-items:center;gap:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;min-width:0;min-height:32px;display:flex}.oui-pagehead-lead{flex:none;align-items:center;display:flex}.oui-pagehead-id{align-items:baseline;gap:0 var(--oui-s3);flex-wrap:wrap;flex:200px;min-width:0;display:flex}.orca-ui .oui-pagehead-title{font-size:var(--oui-text-lg);letter-spacing:-.005em;font-weight:700}.oui-pagehead-meta{min-width:0}.oui-pagehead-actions{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;margin-inline-start:auto;display:flex}.oui-printers{padding:var(--oui-s2) var(--oui-s4) 0;flex:1 0 100%;margin:0;list-style:none;display:grid}.oui-formrow .oui-printers{padding:0}.oui-printer{align-items:center;gap:var(--oui-s2);border-bottom:1px solid var(--oui-border);min-height:48px;display:flex}.oui-printer:last-child{border-bottom:0}.oui-printer[data-editing]{padding-block:var(--oui-s2);display:block}.oui-printer-edit .oui-formrow{padding-inline:0}.oui-printer-editactions{justify-content:flex-end;gap:var(--oui-s2);padding-top:var(--oui-s1);flex-wrap:wrap;display:flex}.oui-printer>.oui-input{flex:140px;min-width:0}.oui-printer-id{flex:auto;min-width:0;display:grid}.oui-printer>:not(.oui-printer-id,.oui-input){flex:none}.oui-printer>[data-test=printer-use],.oui-printer>[data-test=printer-active]{justify-content:center;min-width:72px}@supports (grid-template-columns:subgrid){.oui-printers{column-gap:var(--oui-s2);grid-template-columns:minmax(0,1fr) repeat(3,auto)}.oui-printer{grid-column:1/-1;grid-template-columns:subgrid;display:grid}.oui-printer>.oui-input{grid-column:1/-1}.oui-printer>[data-test=printer-use],.oui-printer>[data-test=printer-active]{justify-self:stretch;width:auto}}.oui-printer-select{width:clamp(132px,30vw,200px)}.oui-printer-select .oui-select-label{min-width:0}.oui-printer-select-value{text-overflow:ellipsis;white-space:nowrap;min-width:0;display:block;overflow:hidden}.oui-printer-select-detail{color:var(--oui-muted)}.oui-printer-option{min-width:0;line-height:1.3;display:grid}.oui-printer-select-spin{border:2px solid;border-right-color:#0000;border-radius:50%;width:12px;height:12px;animation:.9s linear infinite oui-turn}.oui-match{align-content:start;gap:var(--oui-s2);flex:100%;min-width:0;display:grid}.oui-match-head{align-items:center;gap:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;display:flex}.oui-match-name{overflow-wrap:anywhere;flex:160px;align-items:center;gap:6px;min-width:0;font-weight:650;display:flex}.oui-match-name[data-none]{color:var(--oui-muted);font-weight:500}.oui-match-unsure{color:var(--oui-warning);cursor:help;flex:none;place-items:center;display:inline-grid}.oui-match-change{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);font:inherit;color:var(--oui-text);background:var(--oui-surface);cursor:pointer;flex:none;align-items:center;gap:6px;margin-inline-start:auto;padding:0 10px;font-weight:600;display:inline-flex}.oui-match-chevron{transition:transform .15s var(--oui-ease);flex:none}.oui-match[data-open] .oui-match-chevron{transform:rotate(180deg)}.oui-match-trigger{background:0 0;border-color:#0000;justify-self:start;min-width:0;max-width:100%;margin-inline:-6px 0;padding:0 6px;font-weight:650}.oui-match-trigger>[data-none]{color:var(--oui-muted);font-weight:500}.oui-match-trigger>.oui-match-chevron{color:var(--oui-muted)}.oui-match-change:hover:not(:disabled){background:var(--oui-raised)}.oui-match-change:disabled{opacity:.55;cursor:not-allowed}.oui-match-list{border-radius:var(--oui-radius);background:var(--oui-inset);gap:2px;margin:0;padding:4px;list-style:none;display:grid}.oui-match-option{border-radius:var(--oui-radius-sm);width:100%;font:inherit;color:var(--oui-text);cursor:pointer;text-align:start;background:0 0;border:0;gap:2px;padding:6px 8px;display:grid}.oui-match-option:hover:not(:disabled),.oui-match-option:focus-visible{background:var(--oui-control)}.oui-match-option[aria-current]{background:var(--oui-primary-soft)}.oui-match-option:disabled{opacity:.55;cursor:not-allowed}.oui-match-option-name{align-items:center;gap:6px;min-width:0;font-weight:600;display:flex}.oui-match-option-name>.oui-icon{color:var(--oui-primary-mark);flex:none}.oui-readout{align-content:start;gap:2px;min-width:0;display:grid}.oui-readout[data-icon]{column-gap:var(--oui-s2);grid-template-columns:auto minmax(0,1fr)}.oui-readout-icon{grid-row:1/span 2;align-self:center}.oui-readout[data-icon]>.oui-readout-sub{grid-column:2}.oui-readout-value[data-tone]{color:var(--oui-tone)}.oui-readout-value{font-size:var(--oui-text-xl);letter-spacing:-.01em;overflow-wrap:anywhere;font-weight:700;line-height:1.15}.oui-readout-value[data-unit]{white-space:nowrap;overflow-wrap:normal}.oui-readout[data-size=sm] .oui-readout-value{font-size:var(--oui-text-lg);letter-spacing:0;line-height:1.3}.oui-readout[data-size=lg] .oui-readout-value{font-size:var(--oui-text-2xl);letter-spacing:-.015em}.oui-readout[data-size=hero]{gap:6px}.oui-readout[data-size=hero] .oui-readout-value{font-size:var(--oui-text-3xl);letter-spacing:-.02em;line-height:1.05}.oui-readout-unit{letter-spacing:0;color:var(--oui-muted);margin-inline-start:.18em;font-size:.6em;font-weight:600}.oui-readout-value[data-tone] .oui-readout-unit{color:inherit}.oui-readout[data-size=hero] .oui-readout-value{font-weight:700}.oui-readout[data-size=sm] .oui-readout-unit{font-size:.8em}.oui-readout[data-incomplete] .oui-readout-value{color:var(--oui-muted);text-underline-offset:.16em;padding-bottom:.12em;-webkit-text-decoration:underline dashed;text-decoration:underline dashed;text-decoration-thickness:1px}.oui-readout[data-stale] .oui-readout-value{color:var(--oui-muted)}.oui-req{align-items:flex-start;gap:var(--oui-s2) var(--oui-s4);padding:var(--oui-s3) var(--oui-s4);flex-wrap:wrap;display:flex;container:oui-req/inline-size}.oui-req-id{flex:240px;gap:2px;min-width:0;display:grid}.oui-req-name{font-weight:650}.oui-req-detail{overflow-wrap:anywhere}.oui-req-install{align-items:center;gap:2px var(--oui-s2);flex-wrap:wrap;margin-top:2px;display:flex}.oui-req-link{font:inherit;color:var(--oui-primary-text);text-align:start;overflow-wrap:anywhere;cursor:pointer;background:0 0;border:0;align-items:center;gap:4px;padding:0;font-weight:600;display:inline-flex}.oui-req-link:hover{text-decoration:underline}.oui-req-url{font-family:var(--oui-mono);overflow-wrap:anywhere;-webkit-user-select:all;user-select:all}.oui-req-side{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;flex:none;margin-inline-start:auto;display:flex}.oui-req-check{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-req-check:hover:not(:disabled){background:var(--oui-raised)}.oui-req-check:disabled{opacity:.55;cursor:not-allowed}.oui-reqs-rows>*+*{border-top:1px solid var(--oui-border)}.oui-reqs-foot{padding:var(--oui-s2) var(--oui-s4) var(--oui-s3);border-top:1px solid var(--oui-border);justify-content:flex-end;display:flex}.oui-companions{display:grid}.oui-companion{align-items:flex-start;gap:var(--oui-s2) var(--oui-s4);padding:var(--oui-s3) var(--oui-s4);border-top:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-companion:first-child{border-top:0}.oui-companion-id{flex:220px;gap:2px;min-width:0;display:grid}.oui-companion-name{font-weight:650}.oui-companion-version{margin-inline-start:.5em;font-weight:400}.oui-companion-side{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;flex:none;margin-inline-start:auto;display:flex}.oui-companion-link{font:inherit;color:var(--oui-primary-text);cursor:pointer;background:0 0;border:0;align-items:center;gap:4px;padding:0;font-weight:600;display:inline-flex}.oui-companion-link:hover{text-decoration:underline}.oui-companion-url{font-family:var(--oui-mono);overflow-wrap:anywhere;-webkit-user-select:all;user-select:all}.oui-companion-btn{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-companion-btn:hover:not(:disabled){background:var(--oui-raised)}.oui-companion-btn:disabled{opacity:.55;cursor:not-allowed}.oui-companions-check{margin:var(--oui-s2) var(--oui-s4) var(--oui-s3);justify-self:end}.oui-savebar-state{flex:none;display:inline-flex}.oui-savebar-state:empty{width:0;margin-inline-end:calc(-1 * var(--oui-s3))}.oui-saved{gap:var(--oui-s2);min-width:0;padding:var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);display:grid;container:oui-saved/inline-size}.oui-saved-head{align-items:baseline;gap:0 var(--oui-s3);flex-wrap:wrap;min-width:0;display:flex}.oui-saved-title{overflow-wrap:anywhere;flex:auto;min-width:0;font-weight:650}.oui-saved-meta{flex:none}.oui-saved-actions{align-items:center;gap:var(--oui-s1) var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-saved-actions>.oui-btn{white-space:normal;max-width:100%}.oui-saved-actions .oui-btn-label{overflow-wrap:break-word;flex:0 auto;min-width:0}.oui-saved[data-bare]{box-shadow:none;background:0 0;border-radius:0;padding:0}.oui-saved-status>.oui-status{white-space:normal;align-items:flex-start;width:auto;font-weight:600}.oui-saved-status>.oui-status>:first-child{margin-top:2px}.oui-saved-status>.oui-status>.oui-status-dot{margin-top:5px}.oui-saved-status>.oui-status>.oui-status-label{overflow:visible}.oui-saved-where{gap:2px;min-width:0;display:grid}.oui-saved-path{padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius);overflow-wrap:anywhere;color:var(--oui-text);background:var(--oui-inset);-webkit-user-select:text;user-select:text;display:block}.oui-saved-notes{gap:var(--oui-s1);padding-top:var(--oui-s2);border-top:1px solid var(--oui-border);font-size:var(--oui-text-sm);color:var(--oui-muted);overflow-wrap:anywhere;display:grid}@container oui-saved (width<=240px){.oui-saved-actions>.oui-btn:first-child{flex:100%}}.oui-spark{flex:none;display:block;overflow:visible}.oui-spark-line{fill:none;stroke:var(--oui-tone);stroke-width:2px;stroke-linecap:round;stroke-linejoin:round}.oui-spark-area{fill:color-mix(in srgb, var(--oui-tone) 34%, transparent);stroke:none}.oui-spark-target{fill:none;stroke:var(--oui-tone);stroke-width:1px;stroke-dasharray:2 3}.oui-spark-dot{fill:var(--oui-tone);stroke:var(--oui-surface);stroke-width:1.5px}.oui-spark rect{fill:color-mix(in srgb, var(--oui-tone) 55%, var(--oui-tone-soft))}.oui-spark rect.oui-spark-last{fill:var(--oui-tone)}.oui-spark-none{stroke:var(--oui-control-border);stroke-width:1.5px;stroke-dasharray:3 4;fill:none}.oui-setpoint{container:oui-setpoint/inline-size}.oui-setpoint-row{align-items:center;gap:var(--oui-s2) var(--oui-s3);grid-template-columns:minmax(84px,1fr) minmax(160px,max-content) minmax(0,1fr) auto;min-height:44px;display:grid}.oui-setpoint-label{align-items:center;gap:var(--oui-s2);min-width:0;color:var(--oui-text);display:flex}.oui-setpoint-spark{justify-self:start}.oui-setpoint-phase{color:var(--oui-tone);font-weight:600}.oui-setpoint-read{display:grid}.oui-setpoint-now[data-tone=neutral]{color:var(--oui-text)}.oui-setpoint-now{color:var(--oui-tone);font-size:var(--oui-text-xl);letter-spacing:-.01em;font-weight:700;line-height:1.15}.oui-setpoint-unit{margin-inline-start:.2em;font-size:.6em;font-weight:600}.oui-setpoint-control{align-items:center;gap:var(--oui-s1);grid-column:-2/-1;display:flex}.oui-setpoint-error{padding-bottom:var(--oui-s2);font-size:var(--oui-text-sm);text-align:end;color:var(--oui-danger);grid-column:1/-1}@container oui-setpoint (width<=520px){.oui-setpoint-spark{display:none}.oui-setpoint-row{grid-template-columns:minmax(84px,2fr) minmax(140px,3fr) auto}}@container oui-setpoint (width<=400px){.oui-setpoint-row{grid-template-columns:minmax(0,1fr) auto}.oui-setpoint-control{grid-column:1/-1;justify-content:flex-end}}.oui-settings{--oui-settings-offset:44px;height:max(240px, calc(100vh - var(--oui-settings-offset)));height:max(240px, calc(100dvh - var(--oui-settings-offset)));container:oui-settings/inline-size}.oui-settings-grid{gap:0 var(--oui-s4);height:100%;padding:var(--oui-s3) var(--oui-s4) 0;grid-template:\"nav body\"minmax(0,1fr)\"foot foot\"/208px minmax(0,1fr);display:grid}.oui-settings-nav{grid-area:nav;min-height:0;overflow-y:auto}.oui-settings-tabs{align-content:start;gap:1px;display:grid}.oui-settings-link{align-items:center;gap:var(--oui-s2);border-radius:var(--oui-radius);text-align:start;cursor:pointer;width:100%;min-height:34px;transition:background var(--oui-fast), color var(--oui-fast);background:0 0;border:0;padding:0 10px;font-weight:600;display:flex}.orca-ui .oui-settings-link{color:var(--oui-muted)}.orca-ui .oui-settings-link:hover{color:var(--oui-text);background:var(--oui-raised)}.orca-ui .oui-settings-link[aria-selected=true]{color:var(--oui-text);background:var(--oui-control);box-shadow:inset 2px 0 0 var(--oui-primary-mark)}.oui-settings-flag{color:var(--oui-warning);margin-inline-start:auto}.oui-settings-link[data-state=error] .oui-settings-flag{color:var(--oui-danger)}.oui-settings-body{overscroll-behavior:contain;gap:var(--oui-s3);max-width:960px;min-height:0;padding-bottom:var(--oui-s4);grid-area:body;grid-template-columns:minmax(0,1fr);align-content:start;display:grid;overflow-y:auto}.orca-ui .oui-settings-body:focus{outline:none}.oui-settings-body>.oui-stack{display:contents}.oui-settings-foot{z-index:5;align-items:center;gap:var(--oui-s2) var(--oui-s3);margin-inline:calc(-1 * var(--oui-s4));padding:var(--oui-s2) var(--oui-s4);background:var(--oui-surface);border-top:1px solid var(--oui-border);flex-wrap:wrap;grid-area:foot;display:flex;position:sticky;bottom:0}.oui-settings-grid[data-layout=stack]{grid-template:\"body\"minmax(0,1fr)\"foot\"/minmax(0,1fr)}.oui-settings-grid[data-layout=stack]>.oui-settings-body{justify-self:center;width:100%;max-width:1280px}@container oui-settings (width>=1000px){.oui-settings-grid[data-layout=stack]>.oui-settings-body{grid-template-columns:repeat(2,minmax(0,1fr))}.oui-settings-grid[data-layout=stack]>.oui-settings-body>.oui-stack{display:grid}}@container oui-settings (width<=820px){.oui-settings-grid:not([data-layout=stack]){grid-template:\"nav\"\"body\"minmax(0,1fr)\"foot\"/minmax(0,1fr)}.oui-settings-nav{overflow:visible}.oui-settings-tabs{gap:var(--oui-s1);padding-bottom:var(--oui-s2);scrollbar-width:none;display:flex;overflow-x:auto}.oui-settings-link{flex:none;width:auto}}.spg-bar{display:none}@container oui-settings (width>=700px) and (width<=820px){.spg .oui-settings-grid{grid-template:\"nav body\"minmax(0,1fr)\"foot foot\"/208px minmax(0,1fr)}.spg .oui-settings-nav{overflow-y:auto}.spg .oui-settings-tabs{gap:1px;padding-bottom:0;display:grid;overflow:visible}.spg .oui-settings-link{width:100%}}@container oui-settings (width<=699.98px){.spg .oui-settings-tabs{gap:1px;padding-bottom:0;display:grid;overflow:visible}.spg .oui-settings-link{width:100%;min-height:44px}.spg:not([data-open]) .oui-settings-grid{grid-template-rows:minmax(0,1fr) auto;grid-template-areas:\"nav\"\"foot\"}.spg:not([data-open]) .oui-settings-nav{overflow-y:auto}.spg:not([data-open]) .oui-settings-body{display:none}.orca-ui .spg:not([data-open]) .oui-settings-link{color:var(--oui-text);background:var(--oui-surface);box-shadow:none;border-radius:0}.orca-ui .spg:not([data-open]) .oui-settings-link:hover{background:var(--oui-raised)}.spg:not([data-open]) .oui-settings-tabs{border-radius:var(--oui-radius-lg);box-shadow:inset 0 0 0 1px var(--oui-border);background:var(--oui-border);overflow:hidden}.spg:not([data-open]) .oui-settings-link:after{content:\"\";border:solid var(--oui-muted);border-width:0 2px 2px 0;flex:none;width:7px;height:7px;margin-inline:auto 4px;transform:rotate(-45deg)}.spg:not([data-open]) .oui-settings-link:has(.oui-settings-flag):after{margin-inline-start:0}.spg:not([data-open]) .oui-settings-flag{margin-inline-end:var(--oui-s1)}.spg[data-open] .oui-settings-grid{grid-template-rows:minmax(0,1fr) auto;grid-template-areas:\"body\"\"foot\"}.spg[data-open] .oui-settings-nav{display:none}.spg-bar{display:flex}.spg-back-icon{transform:scaleX(-1)}}.oui-spool{isolation:isolate;flex:none;display:block;position:relative}.oui-spool img{object-fit:contain;-webkit-user-select:none;user-select:none;width:100%;max-width:100%;height:100%;max-height:100%;display:block}.oui-spool-wind{background:var(--oui-spool-paint);-webkit-mask:var(--oui-spool-map) center / 100% 100% no-repeat;-webkit-mask:var(--oui-spool-map) center / 100% 100% no-repeat;mask:var(--oui-spool-map) center / 100% 100% no-repeat;position:absolute;inset:0}.oui-spool-wind img{mix-blend-mode:hard-light}.oui-spool-unknown{z-index:1;color:var(--oui-text);background:var(--oui-surface);box-shadow:0 0 0 1px color-mix(in srgb, var(--oui-text) 35%, transparent), 0 1px 2px #00000040;border-radius:50%;place-items:center;font-weight:700;line-height:1;display:grid;position:absolute;top:-2px;right:-2px}.oui-spool:after{content:\"\";z-index:-1;background:radial-gradient(closest-side,#00000047,#0000);border-radius:50%;height:8%;position:absolute;bottom:1%;left:14%;right:14%}.orca-dark .oui-spool-body{filter:drop-shadow(0 0 .6px #ffffff8c)drop-shadow(0 0 6px #ffffff1a)}.orca-dark .oui-spool[data-dark] .oui-spool-body{filter:drop-shadow(0 0 .7px #fffffff2)drop-shadow(0 0 1.2px #fff9)drop-shadow(0 0 6px #ffffff24)}.orca-dark .oui-spool[data-dark] .oui-spool-wind{background:linear-gradient(#ffffff29, #ffffff29), var(--oui-spool-paint)}.oui-slot{gap:var(--oui-s2);min-width:0;padding:var(--oui-s2) var(--oui-s1) var(--oui-s2);border-radius:var(--oui-radius-lg);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);flex-direction:column;display:flex}.oui-slot[data-active]{box-shadow:inset 0 0 0 2px var(--oui-primary-mark)}.oui-slot[data-empty]{min-height:48px;padding-block:var(--oui-s1);box-shadow:none;outline:1.5px dashed var(--oui-control-border);outline-offset:-1.5px;background:0 0;flex-flow:wrap;align-self:start;align-items:center}.oui-slot[data-empty]>.oui-slot-main{flex:auto}.oui-slot[data-empty]>.oui-slot-actions{margin-top:0;padding-top:0}.oui-slot[data-empty]>.oui-slot-extra{flex:1 0 100%}.oui-slot>:not(.oui-slot-strip){padding-inline:6px}.oui-slot-strip{border:1px solid color-mix(in srgb, var(--oui-text) 34%, transparent);background-clip:padding-box;border-radius:3px;height:6px;margin:-2px 2px 0;display:block}.oui-slot-strip[data-unknown]{background:repeating-linear-gradient(135deg, transparent 0 4px, color-mix(in srgb, var(--oui-control-border) 55%, transparent) 4px 5px)}.oui-slot-head{justify-content:space-between;align-items:center;gap:var(--oui-s2);min-height:22px;display:flex}.oui-slot-main{align-items:center;gap:var(--oui-s3);min-width:0;display:flex}.oui-slot-id{gap:1px;min-width:0;display:grid}.oui-slot-name{-webkit-line-clamp:2;line-clamp:2;overflow-wrap:anywhere;-webkit-box-orient:vertical;font-weight:700;display:-webkit-box;overflow:hidden}.oui-slot[data-empty] .oui-slot-name{color:var(--oui-muted);font-weight:500}.oui-slot-amount{gap:5px;line-height:20px;display:grid}.oui-slot-amount strong{font-size:var(--oui-text-lg);font-weight:700}.oui-slot-extra{gap:var(--oui-s2);display:grid}.oui-slot-actions{gap:var(--oui-s1);padding-top:var(--oui-s1);flex-wrap:wrap;margin-top:auto;display:flex}.oui-swatch{background:var(--oui-swatch);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-text) 38%, transparent);border-radius:50%;flex:none;display:inline-block}.oui-swatch[data-unknown]{background:repeating-linear-gradient(135deg, transparent 0 2px, color-mix(in srgb, var(--oui-muted) 60%, transparent) 2px 3px)}.oui-spick{gap:var(--oui-s2);min-width:0;display:grid}.oui-spick-q{width:100%;min-width:0}.oui-spick-mats{flex-wrap:wrap;gap:4px;display:flex}.orca-ui .oui-spick-mat{height:var(--oui-control-sm);border-radius:var(--oui-radius);font:inherit;font-size:var(--oui-text-sm);cursor:pointer;border:0;padding:0 10px;font-weight:600}.orca-ui .oui-spick-mat:hover{color:var(--oui-text)}.orca-ui .oui-spick-mat[aria-pressed=true]{background:var(--oui-primary-soft);color:var(--oui-text);box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-spick-grid{flex-wrap:wrap;gap:6px;max-height:240px;padding:2px;display:flex;overflow:auto}.orca-ui .oui-spick-c{border-radius:var(--oui-radius-sm);cursor:pointer;background:0 0;border:0;place-items:center;width:40px;height:40px;padding:0;display:grid;position:relative}.orca-ui .oui-spick-c:hover{background:var(--oui-control)}.orca-ui .oui-spick-c:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:0}.orca-ui .oui-spick-c[aria-current=true]{box-shadow:inset 0 0 0 2px var(--oui-primary-mark)}.oui-spick-dot{place-items:center;width:40px;height:36px;display:grid;position:relative}.oui-spick-grid[data-named]{max-height:320px}.orca-ui .oui-spick-grid[data-named] .oui-spick-c{align-content:start;justify-items:center;gap:1px;width:72px;height:auto;min-height:66px;padding:2px 2px 4px}.oui-spick-name{-webkit-line-clamp:2;line-clamp:2;max-width:100%;font-size:var(--oui-text-xs);text-align:center;overflow-wrap:anywhere;color:var(--oui-text);-webkit-box-orient:vertical;line-height:1.25;display:-webkit-box;overflow:hidden}.oui-spick-hint{margin:0}.oui-spick-n{background:var(--oui-raised);min-width:16px;color:var(--oui-text);text-align:center;box-shadow:0 0 0 1px var(--oui-border);border-radius:8px;padding:0 3px;font-size:10px;font-weight:700;line-height:16px;position:absolute;inset:auto 0 0 auto}.orca-ui .oui-spick-none{height:40px;padding:0 var(--oui-s2);border:1px dashed var(--oui-control-border);border-radius:var(--oui-radius-sm);color:var(--oui-text);font:inherit;font-size:var(--oui-text-sm);cursor:pointer;background:0 0}.orca-ui .oui-spick-none[aria-current=true]{border-style:solid;border-color:var(--oui-primary-mark)}.oui-spick-empty{padding:var(--oui-s2);margin:0}.oui-spick-sub{margin:0 0 var(--oui-s2);align-items:center;gap:6px;display:flex}.oui-spick-list{gap:2px;max-height:min(60vh,420px);display:grid;overflow:auto}.orca-ui .oui-spick-row{content-visibility:auto;contain-intrinsic-size:auto 46px;align-items:center;gap:var(--oui-s2);min-width:0;padding:6px var(--oui-s2);border-radius:var(--oui-radius-sm);color:var(--oui-text);font:inherit;text-align:start;cursor:pointer;background:0 0;border:0;display:flex}.orca-ui .oui-spick-row:hover,.orca-ui .oui-spick-row:focus-visible{background:var(--oui-control)}.orca-ui .oui-spick-row[aria-current=true]{background:var(--oui-primary-soft)}.oui-spick-t{flex:1;min-width:0;display:grid}.oui-spick-w{flex:none;justify-items:end;gap:4px;width:84px;display:grid}.oui-spick-w .oui-level{width:100%}.oui-toasts{right:16px;bottom:var(--oui-toast-bottom,16px);z-index:1100;gap:var(--oui-s2);width:min(380px,100% - 32px);max-height:calc(100% - var(--oui-toast-bottom,16px) - 16px);pointer-events:none;flex-direction:column;display:flex;position:fixed}.oui-toasts[data-position=bottom-left]{left:16px;right:auto}.oui-toasts[data-position=top-right]{bottom:auto;top:var(--oui-toast-top,56px);max-height:calc(100% - var(--oui-toast-top,56px) - 16px)}.oui-toast{pointer-events:auto;min-height:44px;max-height:max-content;scroll-padding-block:var(--oui-s1);align-items:start;gap:var(--oui-s2);border-radius:var(--oui-radius-lg);color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 50%, transparent), inset 3px 0 0 var(--oui-tone), var(--oui-shadow-overlay);flex-basis:100vh;grid-template-columns:auto minmax(0,1fr);grid-auto-flow:column;padding:8px 6px 8px 10px;display:grid;overflow-y:auto}.oui-toast>.oui-icon{margin-top:1px}.oui-toast-text{overflow-wrap:anywhere;max-height:100%;padding-top:2px;overflow-y:auto}.oui-toast-text:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-toast-text>strong{font-weight:700}.oui-toast-action,.oui-toast-close{border-radius:var(--oui-radius);cursor:pointer;background:0 0;border:0;place-items:center;min-height:28px;display:inline-grid}.oui-toast-action{overflow-wrap:anywhere;max-width:144px;color:var(--oui-primary-text);padding:0 8px;font-weight:650}@media (width<=420px){.oui-toast-action{grid-area:2/1/auto/4;justify-self:end;max-width:100%}}.oui-toast-close{width:28px;color:var(--oui-muted)}.oui-toast-action:hover,.oui-toast-close:hover{color:var(--oui-text);background:var(--oui-raised)}@media (width<=420px) and (height<=440px){.oui-toasts{gap:var(--oui-s1)}.oui-toast-compact{gap:2px var(--oui-s1);grid-template-rows:minmax(20px,1fr) auto;padding-block:3px 4px}.oui-toast-compact>.oui-tile{max-width:20px;max-height:20px}.oui-toast-compact .oui-toast-action{min-height:24px;padding-inline:var(--oui-s1);font-size:var(--oui-text-sm);grid-column:1/3}.oui-toast-compact .oui-toast-close{grid-area:1/3/3;align-self:center}.oui-toast-compact :is(.oui-toast-text,.oui-toast-action):focus-visible{outline-offset:0}}@media (width<=220px){.oui-toast{gap:2px var(--oui-s1);grid-template-rows:auto minmax(20px,1fr);grid-template-columns:minmax(0,1fr) auto;padding:4px 4px 4px 6px}.oui-toast .oui-toast-close{grid-area:1/2}.oui-toast-text{grid-area:2/1/3/-1}.oui-toast .oui-toast-action{font-size:var(--oui-text-sm);grid-area:3/1/4/-1;justify-self:stretch;padding:1px 0;line-height:1.2}.oui-toast :focus-visible{outline-offset:0}.oui-toasts:has(>.oui-toast+.oui-toast){pointer-events:auto;overflow-y:auto}.oui-toast:not(:only-child){min-height:60px}.oui-toast:not(:only-child):has(>.oui-toast-action){row-gap:1px;min-height:114px;padding-block:2px}}.oui-toast-enter-active,.oui-toast-leave-active{transition:opacity var(--oui-base) var(--oui-ease), transform var(--oui-base) var(--oui-ease)}.oui-toast-enter-from,.oui-toast-leave-to{opacity:0;transform:translate(12px)}.oui-toasts[data-position=bottom-left] :is(.oui-toast-enter-from,.oui-toast-leave-to){transform:translate(-12px)}.oui-toast-leave-active{width:100%;position:absolute}.oui-toast-move{transition:transform var(--oui-base) var(--oui-ease)}@media (prefers-reduced-motion:reduce){.oui-toast-enter-active,.oui-toast-leave-active,.oui-toast-move{transition:none}.oui-toasts[data-position] :is(.oui-toast-enter-from,.oui-toast-leave-to){transform:none}}.oui-toolbar{align-items:center;gap:var(--oui-s2);min-width:0;padding:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;display:flex}.oui-toolbar>:where(.oui-input,.oui-iconfield){flex:180px;min-width:0;max-width:320px}.oui-toolbar-summary{white-space:nowrap;margin-inline-start:var(--oui-s1)}.oui-toolbar-end{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;margin-inline-start:auto;display:flex}.saved-section[data-v-a6ce5179]{gap:var(--oui-s2);min-width:0;display:grid}.saved-body[data-v-a6ce5179]{gap:var(--oui-s2);justify-items:start;min-width:0;display:grid}.saved-body p[data-v-a6ce5179],#saved-recovery[data-v-a6ce5179]{overflow-wrap:anywhere}#saved-recovery code[data-v-a6ce5179]{-webkit-user-select:text;user-select:text}.saved-remove[data-v-a6ce5179]{white-space:normal;text-align:start;overflow-wrap:anywhere;max-width:100%}@media (width>=140px) and (width<=240px) and (height>=210px) and (height<=320px){.oui-dialog.saved-confirm[data-dlg]{max-width:100%;max-height:100%}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-header{padding:2px var(--oui-s1)}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-title{line-height:1.2}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-content{flex:auto;min-height:2.8em;padding-block:0;overflow-y:auto}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-footer{padding:var(--oui-s1) var(--oui-s4);row-gap:var(--oui-s1)}}.form[data-v-1c6adcee]{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-content:start;min-width:0;display:grid}.form p[data-v-1c6adcee],.form label[data-v-1c6adcee],.form legend[data-v-1c6adcee],.form dt[data-v-1c6adcee],.form dd[data-v-1c6adcee]{overflow-wrap:anywhere}.actions[data-v-1c6adcee]{gap:var(--oui-s2);grid-template-columns:minmax(0,1fr);display:grid}.actions>.oui-btn[data-v-1c6adcee]{min-height:calc(var(--oui-control) + var(--oui-s2));white-space:normal;font-size:14px}.actions[data-v-1c6adcee] .oui-btn-label{overflow-wrap:break-word;-webkit-hyphens:auto;hyphens:auto;flex:0 auto;min-width:0}.more[data-v-1c6adcee] .oui-disclosure-head{flex-wrap:wrap;row-gap:0}.more[data-v-1c6adcee] .oui-disclosure-meta{overflow-wrap:anywhere;flex:0 auto;margin-inline-start:0}.more[data-v-1c6adcee] .oui-disclosure-title{-webkit-hyphens:auto;hyphens:auto;flex:0 auto}#help[data-v-1c6adcee]:not([open])::details-content{display:none}#adv[data-v-1c6adcee] .oui-hint-bubble{overflow-wrap:anywhere;max-width:min(300px,100cqi)}@container oui-page (width<=180px){.more[data-v-1c6adcee] .oui-disclosure-head{grid-template-columns:auto minmax(0,1fr);display:grid}.more[data-v-1c6adcee] .oui-disclosure-meta{grid-column:1/-1}.more[data-v-1c6adcee] .oui-disclosure-body{padding-inline-start:0}.actions>.oui-btn[data-v-1c6adcee]{padding-inline:var(--oui-s1)}.actions[data-v-1c6adcee] .oui-icon{display:none}}.more+.more[data-v-1c6adcee]{margin-top:calc(-1 * var(--oui-s2))}.more-body[data-v-1c6adcee]{gap:var(--oui-s3);display:grid}.rotation[data-v-1c6adcee]{border:0;min-width:0;margin:0;padding:0}.rotation legend[data-v-1c6adcee]{float:left;font-size:var(--oui-text-sm);color:var(--oui-muted);margin-inline-end:var(--oui-s1);padding:0;font-weight:600;line-height:22px}.rotation>.choice[data-v-1c6adcee]{clear:both;padding-top:var(--oui-s2)}.labelled[data-v-1c6adcee]{align-items:center;gap:var(--oui-s1);min-width:0;display:flex}.choice[data-v-1c6adcee]{align-items:flex-start;gap:var(--oui-s2);display:flex}.terms[data-v-1c6adcee]{gap:calc(var(--oui-s1) / 2);display:grid}.reqs[data-v-1c6adcee]{padding-top:var(--oui-s3);border-top:1px solid var(--oui-border);grid-template-columns:minmax(0,1fr);display:grid}.reqs-title[data-v-1c6adcee]{font-weight:650}.reqs[data-v-1c6adcee] :is(.oui-req,.oui-reqs-foot){padding-inline:0}.req[data-v-1c6adcee]{gap:calc(var(--oui-s1) / 2);min-width:0;padding-bottom:var(--oui-s2);display:grid}.req[data-v-1c6adcee] .oui-req{padding-bottom:0}.req[data-v-1c6adcee] .oui-req-side{max-width:100%}.fix[data-v-1c6adcee]{padding-block:var(--oui-s2)}.foot[data-v-1c6adcee]{align-items:flex-start;gap:var(--oui-s1);font-size:var(--oui-text-sm);display:flex}.foot>.oui-icon[data-v-1c6adcee]{margin-top:calc(var(--oui-s1) / 2);flex:none}.terms dt[data-v-1c6adcee]{font-weight:600}.terms dd+dt[data-v-1c6adcee]{margin-top:var(--oui-s2)}.count-detail[data-v-f6b12717] .oui-job-detail,.job[data-v-f6b12717] .oui-btn{white-space:normal;overflow-wrap:anywhere}.job[data-v-f6b12717] .oui-job-status{max-width:100%}.job[data-v-f6b12717] .oui-job-progress{flex-wrap:wrap}@media (width<=240px){.job[data-v-f6b12717] .oui-btn>.oui-icon{display:none}}.job[data-v-f6b12717]{min-width:0;overflow:hidden}.context{display:block}.context>.oui-status{vertical-align:middle}.context-where{justify-content:flex-end;column-gap:var(--oui-s1);flex-wrap:wrap;display:flex}.context-name{color:var(--oui-text);font-weight:650}@container oui-appbar (width<=520px){.context-where{display:none}}#again{padding-inline:0}@container oui-appbar (width>=645px){.oui-appbar-actions:has(>#again){display:none}}@container oui-appbar (width<=644px){.oui-appbar-row:has(#again){gap:0 var(--oui-s2)}.oui-appbar-row:has(#again)>.oui-spacer{display:none}.oui-appbar-row:has(#again)>.oui-appbar-status{flex:1 1 0;justify-content:flex-end}}@container oui-appbar (width<=240px){.oui-appbar-row{padding-inline:var(--oui-s2);grid-template-columns:minmax(0,1fr) auto;column-gap:0;display:grid}.oui-appbar-id,.oui-appbar-row:has(#again){column-gap:var(--oui-s1)}.oui-appbar-row:has(#again) .oui-appbar-mark,.oui-appbar-row>.oui-spacer{display:none}.oui-appbar-name{white-space:normal;overflow-wrap:anywhere}.oui-appbar-actions{grid-area:1/2;padding-bottom:0}.oui-appbar-status{grid-area:2/1/auto/-1;justify-content:center;min-height:0}}@container oui-page (width<=180px){#retry[data-v-23309bff] .oui-icon{display:none}}.result[data-v-63b7d02b] .oui-saved-actions>.oui-btn:first-child{flex:100%}.result[data-v-63b7d02b] .oui-saved-meta{overflow-wrap:anywhere;flex:0 auto;min-width:0}.result[data-v-63b7d02b] .oui-saved-notes{color:inherit;font-size:inherit;border-top:0;padding-top:0}.outcome[data-v-63b7d02b]{gap:calc(var(--oui-s1) / 2);display:grid}.result[data-v-63b7d02b] .oui-status[data-variant=plain]{align-items:flex-start;gap:var(--oui-s1);white-space:normal;min-width:0;font-weight:400;display:flex}.result[data-v-63b7d02b] .oui-status[data-variant=plain]>:first-child{flex:none;margin-top:3px}.result[data-v-63b7d02b] .oui-status-label{overflow-wrap:anywhere;overflow:visible}.checks[data-v-63b7d02b]{gap:var(--oui-s1);padding-top:var(--oui-s2);border-top:1px solid var(--oui-border);display:grid}.checks-title[data-v-63b7d02b]{align-items:center;gap:var(--oui-s1);font-weight:650;display:flex}.checks ul[data-v-63b7d02b]{gap:var(--oui-s1);color:var(--oui-muted);font-size:var(--oui-text-sm);margin:0;padding-inline-start:var(--oui-s5);list-style:outside;display:grid}.note[data-v-63b7d02b]{color:var(--oui-muted);font-size:var(--oui-text-sm)}.status[data-v-ea86d963]{gap:var(--oui-s2);min-width:0;display:grid}.status[data-v-ea86d963]:empty{display:none}.line[data-v-ea86d963]{overflow-wrap:anywhere;display:block}[data-v-ea86d963] .oui-banner-text{overflow-wrap:anywhere}@container oui-page (width<=620px){.status[data-v-ea86d963]{gap:var(--oui-s1)}}@font-face{font-family:OuiCJKPunct;src:local(PingFang SC),local(PingFangSC-Regular),local(Hiragino Sans GB),local(HiraginoSansGB-W3),local(Microsoft YaHei),local(Noto Sans CJK SC),local(NotoSansCJKsc-Regular),local(Noto Sans SC);unicode-range:U+2018-201F,U+2026,U+3000-303F,U+FF00-FFEF}:root:lang(zh){--oui-font:\"OuiCJKPunct\", \"Manrope\", system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif}.panel{padding:var(--oui-s3)}.panel .oui-details-text{max-height:none;overflow:visible}.context>.oui-status,.panel .oui-status[data-variant=badge]{white-space:normal;overflow-wrap:anywhere;height:auto;min-height:22px;line-height:1.3}.panel .oui-banner-text,.panel .oui-banner-actions{overflow-wrap:anywhere}.panel .oui-banner-actions .oui-btn{white-space:normal;max-width:100%}@container oui-page (width<=180px){.panel .oui-banner{padding-inline:var(--oui-s2)}.panel .oui-banner-text{flex-basis:100%}.panel .oui-banner-text:before{display:none}.panel .oui-banner-actions{margin-inline-start:0}.panel .oui-banner-actions .oui-btn{padding-inline:var(--oui-s1)}.panel .oui-details-summary{overflow-wrap:anywhere}.panel .oui-details-copy,.panel .oui-req-check{height:auto;min-height:var(--oui-control-sm);overflow-wrap:anywhere;max-width:100%}}.panel>*{width:100%;min-width:0;max-width:936px}@container oui-page (width>=1200px){.panel>*{margin-inline:auto}}.grid{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}.pane-side{gap:var(--oui-s2);grid-template-columns:minmax(0,1fr);align-content:start;min-width:0;display:grid}.pane-side:not(:has(>:not(.oui-sr,:empty))){display:none}@container oui-page (width<=620px){.grid:not([data-result])>.pane-side,.grid[data-view=result]>.pane-side{order:-1}.grid[data-view=running]>.pane-form,.grid[data-view=result]>.pane-form,.grid .idle,.pane-side:not(:has(>:not(.oui-sr,:empty,.idle))){display:none}.pane-side{gap:var(--oui-s1)}.side>.oui-panel-head{display:none}.side>.oui-panel-body{padding:var(--oui-s2)}}@container oui-page (width>=621px){.grid{gap:var(--oui-s4);grid-template-columns:minmax(280px,360px) minmax(0,560px)}.pane-form{padding:var(--oui-s4);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel)}.grid .result .row{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}.grid .result .row>.oui-btn{white-space:nowrap}}@media (width<=220px){.arrange-notices .oui-toast{flex-wrap:wrap;justify-content:space-between;gap:2px;padding:4px 4px 4px 6px}.arrange-notices .oui-toast-text{flex-basis:100%;order:1}}\n"
    "/*$vite$:1*/</style>\n"
    "</head>\n"
    "<body class=\"orca-ui\"><div id=\"app\"></div></body>\n"
    "</html>\n"
)
# <<< PANEL_HTML

# >>> MESH_PY (generated by ui/scripts/embed.mjs from @orca-plugins/ui-foundation/python/mesh.py; do not edit by hand)
MESH_FOUNDATION = "6.1.0"
MESH_PY_SHA256 = "8076695f5dfec307a718b7b886b80f2aa49a1009e276b787cbee4147f7a0f19f"
MESH_PY = (
    "\"\"\"The plugin mesh: which companion plugins run in this OrcaSlicer, what they offer,\n"
    "and a mailbox to ask them for something. Shared by every Orca plugin of the family.\n"
    "\n"
    "Standard library only, no `orca` import, like filmatch.py. It ships in @orca-plugins/ui-foundation as python/mesh.py;\n"
    "each plugin's build copies it into its own package. Edit it here, release a tag, then bump the plugins.\n"
    "\n"
    "Two layers, one Peer object (docs: PLUGIN-MESH-DESIGN, section 2):\n"
    "A  The registry: OrcaSlicer runs every plugin in one Python interpreter, so a module in sys.modules\n"
    "   (\"orca_plugin_mesh\", REGISTRY) is shared by all of them. It holds plain data only (dicts, lists, text, numbers):\n"
    "   never a function, class or object of a plugin. OrcaSlicer's audit hook judges every file and network event by the\n"
    "   plugin whose callback is running, so a function of plugin B run on plugin A's thread is judged as A. Plugins\n"
    "   publish snapshots of their own state and ask each other through the mailbox; each acts on its own thread.\n"
    "B  Legacy files: <data folder>/<id>/presence.json, the format older plugin versions read and write. Only one\n"
    "   OrcaSlicer window (the leader: the process whose pid the file holds, or the first when it is absent, stopped or\n"
    "   stale) writes it, so two windows no longer alternate it.\n"
    "Not used: OrcaSlicer's .install_state.json beside each installed plugin would say which plugins are installed or turned\n"
    "off, but OrcaSlicer 2.5 refuses plugins every file of that name (PluginAuditManager default_denied_filenames) and tells\n"
    "the user it blocked the plugin. So mesh never opens one: a companion that is not loaded reads as \"absent\" (not running\n"
    "in this OrcaSlicer), never as \"not installed\", and its row keeps the Orca Cloud listing for Get.\n"
    "\n"
    "File access (OrcaSlicer's audit hook): nothing here writes before ready() (call it after request_permissions), and\n"
    "every file is opened by path inside the data folder: no os.fdopen, no tempfile, no subprocess. Layer A touches no\n"
    "file. No path component is named conf, config, secret or cert.\n"
    "\"\"\"\n"
    "\n"
    "import json\n"
    "import os\n"
    "import re\n"
    "import secrets\n"
    "import sys\n"
    "import threading\n"
    "import time\n"
    "import types\n"
    "\n"
    "API = 1                         # the registry's major version: a v2 would live in its own module\n"
    "REGISTRY = \"orca_plugin_mesh\"\n"
    "ENTRY_VERSION = 1               # an entry's \"mesh\" field\n"
    "ACTIONS = (\"open_window\", \"refresh\", \"wizard\")   # what one plugin may ask another; nothing else is delivered\n"
    "INBOX_MAX = 50                  # requests kept per plugin; the oldest go first\n"
    "ARG_TEXT_MAX = 200\n"
    "STALE = 60.0                    # s without a beat before a loaded plugin reads as not answering\n"
    "\n"
    "# Layer B: the legacy presence contract (u1control docs/spooler-contract.md), unchanged for older readers.\n"
    "LEGACY_SCHEMA = \"orca-plugin-presence\"\n"
    "LEGACY_VERSION = 1\n"
    "PRESENCE_FILE = \"presence.json\"\n"
    "FRESH = 20.0                    # a legacy presence older than this is gone\n"
    "FUTURE_SLACK = 5.0\n"
    "LOCK_WAIT = 2.0                 # s a legacy write waits for the other window's lock before skipping this beat\n"
    "\n"
    "ID_RE = re.compile(r\"[a-z][a-z0-9_]{1,31}\")\n"
    "UNSAFE_PART = re.compile(r\"(?i)conf|secret|cert\")\n"
    "\n"
    "# The family. \"plugin_name\" is the plugin's name in OrcaSlicer's Plugins dialog; \"url\" the Orca Cloud listing.\n"
    "CATALOG = {\n"
    "    \"spooler\": {\"name\": \"Spooler\", \"plugin_name\": \"Spooler\", \"url\": \"https://cloud.orcaslicer.com/p/50c35dcbd6f3\",\n"
    "                \"relevant\": [\"u1control\", \"kobracontrol\", \"print_calculator\"]},\n"
    "    \"u1control\": {\"name\": \"U1 Control\", \"plugin_name\": \"U1 Control\", \"url\": \"https://cloud.orcaslicer.com/p/55b8c347d443\",\n"
    "                  \"relevant\": [\"spooler\", \"kobracontrol\"], \"suggest_when\": [\"U1\"]},\n"
    "    \"kobracontrol\": {\"name\": \"Kobra Control\", \"plugin_name\": \"Kobra Control\",\n"
    "                     \"url\": \"https://cloud.orcaslicer.com/p/59c786285255\",\n"
    "                     \"relevant\": [\"spooler\", \"u1control\"], \"suggest_when\": [\"Kobra\", \"Anycubic\"]},\n"
    "    \"embedder\": {\"name\": \"Embedder\", \"plugin_name\": \"Embedder\", \"url\": \"https://cloud.orcaslicer.com/p/58222d4f9e52\",\n"
    "                 \"relevant\": []},\n"
    "    \"organizer\": {\"name\": \"Organizer\", \"plugin_name\": \"Organizer\", \"url\": \"https://cloud.orcaslicer.com/p/5bf381fd42d4\",\n"
    "                  \"relevant\": []},\n"
    "    \"print_calculator\": {\"name\": \"Print Calculator\", \"plugin_name\": \"Print Calculator\",\n"
    "                         \"url\": \"https://cloud.orcaslicer.com/p/521c07cf6de2\", \"relevant\": [\"spooler\"]},\n"
    "}\n"
    "\n"
    "# Peer.state and companion row states. English; a plugin words them through its own tr() by key.\n"
    "STATE_TEXT = {\n"
    "    \"running\": \"%s is running in this OrcaSlicer.\",\n"
    "    \"stale\": \"%s stopped answering.\",\n"
    "    \"other_process\": \"%s is running in another OrcaSlicer window, not this one.\",\n"
    "    \"stopped\": \"%s was unloaded or turned off.\",\n"
    "    \"incompatible\": \"This version of %s can't share its data.\",\n"
    "    \"newer\": \"%s is newer than this plugin understands: update this plugin.\",\n"
    "    \"update\": \"Update %s to use it here.\",\n"
    "    \"absent\": \"%s isn't running in this OrcaSlicer.\",\n"
    "}\n"
    "\n"
    "\n"
    "# --- Plain data ------------------------------------------------------------------------------------\n"
    "\n"
    "\n"
    "def plain(value, depth=0):\n"
    "    \"\"\"A deep copy that is plain JSON data (dict with text keys, list, text, finite number, bool, None); raises\n"
    "    TypeError or ValueError for anything else, a function or plugin object above all.\"\"\"\n"
    "    if depth > 32:\n"
    "        raise ValueError(\"nested too deep\")\n"
    "    if value is None or isinstance(value, (str, bool)):\n"
    "        return value\n"
    "    if isinstance(value, (int, float)):\n"
    "        if _num(value) is None:\n"
    "            raise ValueError(\"not a finite number\")\n"
    "        return value\n"
    "    if isinstance(value, dict):\n"
    "        if not all(isinstance(k, str) for k in value):\n"
    "            raise TypeError(\"a key that is not text\")\n"
    "        return {k: plain(v, depth + 1) for k, v in value.items()}\n"
    "    if isinstance(value, (list, tuple)):\n"
    "        return [plain(v, depth + 1) for v in value]\n"
    "    raise TypeError(\"not plain data: %s\" % type(value).__name__)\n"
    "\n"
    "\n"
    "def _registry():\n"
    "    \"\"\"The shared registry module, created by whichever plugin comes first. Its attributes are set with\n"
    "    dict.setdefault, which is atomic, so two plugins loading at once agree on one lock and one set of tables.\"\"\"\n"
    "    reg = sys.modules.setdefault(REGISTRY, types.ModuleType(REGISTRY))\n"
    "    d = reg.__dict__\n"
    "    d.setdefault(\"API\", API)\n"
    "    d.setdefault(\"lock\", threading.RLock())\n"
    "    d.setdefault(\"entries\", {})\n"
    "    d.setdefault(\"inbox\", {})\n"
    "    return reg\n"
    "\n"
    "\n"
    "def data_root(storage_path):\n"
    "    \"\"\"OrcaSlicer's data folder above a plugin's storage path: the parent of the nearest orca_plugins folder, only when\n"
    "    it holds the system/ preset folder OrcaSlicer makes at startup before any plugin loads. A source checkout that merely\n"
    "    sits in a folder named orca_plugins has none, so it is never taken for one (\"\" then, and when there is no\n"
    "    orca_plugins folder above it).\"\"\"\n"
    "    if not storage_path:\n"
    "        return \"\"\n"
    "    cur = os.path.abspath(storage_path)\n"
    "    while os.path.dirname(cur) != cur:\n"
    "        if os.path.basename(cur) == \"orca_plugins\":\n"
    "            parent = os.path.dirname(cur)\n"
    "            return parent if os.path.isdir(os.path.join(parent, \"system\")) else \"\"\n"
    "        cur = os.path.dirname(cur)\n"
    "    return \"\"\n"
    "\n"
    "\n"
    "def _num(value):\n"
    "    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value \\\n"
    "        and abs(value) != float(\"inf\") else None\n"
    "\n"
    "\n"
    "# --- Peer ------------------------------------------------------------------------------------------\n"
    "\n"
    "\n"
    "def _of(value, kind):\n"
    "    return value if isinstance(value, kind) else kind()\n"
    "\n"
    "\n"
    "class Peer:\n"
    "    \"\"\"What one plugin knows of another. source \"memory\" (layer A, exact) or \"file\" (layer B, an older version).\"\"\"\n"
    "\n"
    "    def __init__(self, pid, state, source, entry=None, legacy=None):\n"
    "        entry = entry or {}\n"
    "        self.id, self.state, self.source = pid, state, source\n"
    "        self.name = entry.get(\"name\") or CATALOG.get(pid, {}).get(\"name\") or pid\n"
    "        self.version = entry.get(\"version\") or (legacy or {}).get(\"plugin_version\") or \"\"\n"
    "        # Written by another plugin's copy of this module, maybe of another version: a field of the wrong shape is empty.\n"
    "        self.caps = _of(entry.get(\"caps\"), dict)\n"
    "        self.printers = _of(entry.get(\"printers\"), list)\n"
    "        self.page = _of(entry.get(\"page\"), dict)\n"
    "        self.wizard = _of(entry.get(\"wizard\"), dict)\n"
    "        self.session = entry.get(\"session\") or (legacy or {}).get(\"session\") or \"\"\n"
    "        self.legacy = legacy\n"
    "\n"
    "    @property\n"
    "    def running(self):\n"
    "        return self.state == \"running\"\n"
    "\n"
    "    @property\n"
    "    def text(self):\n"
    "        return STATE_TEXT.get(self.state, \"%s\") % self.name\n"
    "\n"
    "    def cap(self, name, v=1):\n"
    "        \"\"\"Capability `name` at version v: caps[name] when its \"v\" is v, else caps[\"name@v\"] (a provider that moved\n"
    "        to a new version publishes the old one there for a release), else None.\"\"\"\n"
    "        for value in (self.caps.get(name), self.caps.get(\"%s@%d\" % (name, v))):\n"
    "            if isinstance(value, dict) and value.get(\"v\") == v:\n"
    "                return value\n"
    "        return None\n"
    "\n"
    "    def cap_state(self, name, v=1):\n"
    "        \"\"\"\"ok\", \"update\" (the peer is older: no such capability, or an older version) or \"newer\".\"\"\"\n"
    "        if self.cap(name, v) is not None:\n"
    "            return \"ok\"\n"
    "        have = self.caps.get(name)\n"
    "        newer = isinstance(have, dict) and isinstance(have.get(\"v\"), int) and have[\"v\"] > v\n"
    "        return \"newer\" if newer else \"update\"\n"
    "\n"
    "\n"
    "# --- Mesh ------------------------------------------------------------------------------------------\n"
    "\n"
    "\n"
    "class Mesh:\n"
    "    \"\"\"One plugin's handle on the mesh. mesh = Mesh(\"u1control\", \"U1 Control\", VERSION, data_root(storage)) in\n"
    "    on_load; mesh.ready() after request_permissions; mesh.join(...); mesh.leave() in on_unload.\"\"\"\n"
    "\n"
    "    def __init__(self, pid, name, version, root=\"\", foundation=\"\", log=None, clock=time.time, pid_of_process=None):\n"
    "        if not isinstance(pid, str) or not ID_RE.fullmatch(pid):\n"
    "            raise ValueError(\"a mesh id is lower case letters, digits and _: %r\" % (pid,))\n"
    "        self.id, self.name, self.version, self.root = pid, name, str(version), root or \"\"\n"
    "        self.foundation, self.log, self.clock = foundation, log or (lambda text: None), clock\n"
    "        self.process = os.getpid() if pid_of_process is None else pid_of_process\n"
    "        self.session = secrets.token_hex(8)\n"
    "        self.started = clock()\n"
    "        self._writes = False\n"
    "        self._joined = False\n"
    "        self._left = False   # leave() ran: a beat already under way writes nothing more (until the next join)\n"
    "        self._fields = {}\n"
    "        self._beat = None\n"
    "        self._stop = threading.Event()\n"
    "\n"
    "    # Layer A: the registry\n"
    "\n"
    "    def ready(self):\n"
    "        \"\"\"Files may be written from now on (call after request_permissions).\"\"\"\n"
    "        self._writes = True\n"
    "\n"
    "    def join(self, caps=None, printers=None, page=None, wizard=None, state=\"ready\"):\n"
    "        \"\"\"Publish this plugin's entry. Every argument is plain data; a function or object raises TypeError.\"\"\"\n"
    "        with _registry().lock:\n"
    "            self._publish(dict(caps=caps or {}, printers=printers or [], page=page or {\"kind\": \"tab\"},\n"
    "                               wizard=wizard or {}, state=state), claim=True)\n"
    "            self._joined, self._left = True, False   # after the entry: a bad argument leaves it unjoined\n"
    "\n"
    "    def update(self, **fields):\n"
    "        \"\"\"Replace fields of the entry (caps, printers, page, wizard, state) and publish the whole entry again.\"\"\"\n"
    "        if not self._joined:\n"
    "            raise RuntimeError(\"join() first\")\n"
    "        self._publish(fields)\n"
    "\n"
    "    def _publish(self, fields, claim=False):\n"
    "        unknown = set(fields) - {\"caps\", \"printers\", \"page\", \"wizard\", \"state\"}\n"
    "        if unknown:\n"
    "            raise ValueError(\"not entry fields: %s\" % \", \".join(sorted(unknown)))\n"
    "        reg = _registry()\n"
    "        with reg.lock:   # the merge too: two threads updating different fields keep both\n"
    "            if not claim:\n"
    "                # leave() ran since the check above, or a reloaded instance of this plugin joined (or joined and\n"
    "                # left): the entry is not this instance's to write.\n"
    "                if not self._joined or reg.entries.get(self.id, {}).get(\"session\") != self.session:\n"
    "                    return\n"
    "            merged = plain({**self._fields, **fields})\n"
    "            entry = {\"mesh\": ENTRY_VERSION, \"id\": self.id, \"name\": self.name, \"version\": self.version,\n"
    "                     \"foundation\": self.foundation, \"session\": self.session, \"started\": self.started, \"ts\": self.clock(),\n"
    "                     \"pid\": self.process, **merged}\n"
    "            self._fields = merged\n"
    "            reg.entries = {**reg.entries, self.id: entry}   # whole-table replace: a reader's table never changes\n"
    "\n"
    "    def touch(self):\n"
    "        \"\"\"Refresh the entry's ts (the owner's beat): readers show \"not answering\" after STALE s without one.\"\"\"\n"
    "        reg = _registry()\n"
    "        with reg.lock:\n"
    "            entry = reg.entries.get(self.id)\n"
    "            if entry is not None and entry.get(\"session\") == self.session:\n"
    "                reg.entries = {**reg.entries, self.id: {**entry, \"ts\": self.clock()}}\n"
    "\n"
    "    def leave(self):\n"
    "        \"\"\"Remove the entry and its mailbox, stop the beat, and mark the legacy presence stopped (if this window\n"
    "        wrote it).\"\"\"\n"
    "        self._left = True\n"
    "        self._stop.set()\n"
    "        reg = _registry()\n"
    "        with reg.lock:\n"
    "            if reg.entries.get(self.id, {}).get(\"session\") == self.session:\n"
    "                reg.entries = {k: v for k, v in reg.entries.items() if k != self.id}\n"
    "                reg.inbox = {k: v for k, v in reg.inbox.items() if k != self.id}\n"
    "            self._joined = False   # under the lock: an update() already past its check sees it\n"
    "        try:\n"
    "            self.stop_legacy()\n"
    "        except OSError as e:\n"
    "            self.log(\"mesh: legacy presence not marked stopped (%s)\" % e)\n"
    "\n"
    "    def entry(self, pid):\n"
    "        \"\"\"A copy of another plugin's registry entry, or None.\"\"\"\n"
    "        reg = _registry()\n"
    "        with reg.lock:\n"
    "            entry = reg.entries.get(pid)\n"
    "        return plain(entry) if entry is not None else None\n"
    "\n"
    "    def peer(self, pid, legacy=True):\n"
    "        \"\"\"The Peer `pid` from the registry, else (legacy) from its presence file, else None.\"\"\"\n"
    "        entry = self.entry(pid)\n"
    "        if entry is not None:\n"
    "            if entry.get(\"mesh\") != ENTRY_VERSION:\n"
    "                state = \"newer\" if isinstance(entry.get(\"mesh\"), int) and entry[\"mesh\"] > ENTRY_VERSION else \"incompatible\"\n"
    "                return Peer(pid, state, \"memory\", entry)\n"
    "            ts = _num(entry.get(\"ts\")) or 0\n"
    "            return Peer(pid, \"stale\" if self.clock() - ts > STALE else \"running\", \"memory\", entry)\n"
    "        return self._legacy_peer(pid) if legacy else None\n"
    "\n"
    "    def peers(self):\n"
    "        \"\"\"Every other plugin in the registry, as Peers.\"\"\"\n"
    "        reg = _registry()\n"
    "        with reg.lock:\n"
    "            ids = sorted(k for k in reg.entries if k != self.id)\n"
    "        return [p for p in (self.peer(i, legacy=False) for i in ids) if p is not None]\n"
    "\n"
    "    # Mailbox\n"
    "\n"
    "    def send(self, to, action, args=None):\n"
    "        \"\"\"Ask plugin `to` for `action` (one of ACTIONS) with small text/number args. True when queued: the\n"
    "        receiver acts on its own thread, at its next beat. Never a path, a credential or a function.\"\"\"\n"
    "        if action not in ACTIONS:\n"
    "            raise ValueError(\"not a mesh action: %r\" % (action,))\n"
    "        clean = {}\n"
    "        for key, value in (args or {}).items():\n"
    "            if not isinstance(key, str) or not re.fullmatch(r\"[a-z_]{1,32}\", key) or UNSAFE_PART.search(key) \\\n"
    "                    or re.search(r\"path|file|dir|pass|token|key|auth\", key):\n"
    "                raise ValueError(\"not a mesh argument: %r\" % (key,))\n"
    "            if isinstance(value, str):\n"
    "                value = value[:ARG_TEXT_MAX]\n"
    "            elif value is not None and _num(value) is None and not isinstance(value, bool):\n"
    "                raise TypeError(\"a mesh argument is text, a number, true/false or null: %r\" % (key,))\n"
    "            clean[key] = value\n"
    "        reg = _registry()\n"
    "        with reg.lock:\n"
    "            if to not in reg.entries:\n"
    "                return False\n"
    "            queue = (reg.inbox.get(to) or [])[-(INBOX_MAX - 1):]\n"
    "            reg.inbox = {**reg.inbox, to: queue + [{\"from\": self.id, \"action\": action, \"args\": clean,\n"
    "                                                     \"ts\": self.clock()}]}\n"
    "        return True\n"
    "\n"
    "    def drain_inbox(self):\n"
    "        \"\"\"The requests sent to this plugin since the last call, oldest first (on its own thread).\"\"\"\n"
    "        reg = _registry()\n"
    "        with reg.lock:\n"
    "            if reg.entries.get(self.id, {}).get(\"session\") != self.session:\n"
    "                return []   # left, or replaced by a newer instance: its requests are for that one\n"
    "            queue = reg.inbox.get(self.id) or []\n"
    "            if queue:\n"
    "                reg.inbox = {**reg.inbox, self.id: []}\n"
    "        return [m for m in plain(queue) if m.get(\"action\") in ACTIONS]\n"
    "\n"
    "    def start(self, handle=None, every=5.0, legacy=None):\n"
    "        \"\"\"A beat thread of this plugin: touch(), sync_legacy(legacy()) when given, and handle(request) for each\n"
    "        mailbox request. handle and legacy are this plugin's own functions, run on its own thread.\"\"\"\n"
    "        self._stop.set()   # an older beat still inside beat() (a stop and restart) ends after it\n"
    "        stop = self._stop = threading.Event()   # each beat has its own stop\n"
    "\n"
    "        def beat():\n"
    "            while not stop.wait(every):\n"
    "                self.beat(handle, legacy)\n"
    "        self._left = False\n"
    "        self._beat = threading.Thread(target=beat, name=\"%s-mesh\" % self.id, daemon=True)\n"
    "        self._beat.start()\n"
    "        return self._beat\n"
    "\n"
    "    def beat(self, handle=None, legacy=None):\n"
    "        \"\"\"One beat (start() runs it every few seconds). Errors are logged, never raised.\"\"\"\n"
    "        try:\n"
    "            self.touch()\n"
    "            if legacy is not None:\n"
    "                self.sync_legacy(legacy())\n"
    "            requests = self.drain_inbox()\n"
    "        except Exception as e:\n"
    "            self.log(\"mesh: beat failed (%r)\" % (e,))\n"
    "            return\n"
    "        for request in requests:   # each on its own: drained requests are gone from the registry\n"
    "            if handle is None or self._left:\n"
    "                return\n"
    "            try:\n"
    "                handle(request)\n"
    "            except Exception as e:\n"
    "                self.log(\"mesh: request %r failed (%r)\" % (request.get(\"action\"), e))\n"
    "\n"
    "    # Layer B: the legacy presence file\n"
    "\n"
    "    def _presence_path(self, pid):\n"
    "        if not self.root or UNSAFE_PART.search(pid):\n"
    "            return \"\"\n"
    "        return os.path.join(self.root, pid, PRESENCE_FILE)\n"
    "\n"
    "    def _legacy_peer(self, pid):\n"
    "        path = self._presence_path(pid)\n"
    "        doc = _read_json(path) if path else None\n"
    "        if doc is None:\n"
    "            return None\n"
    "        return Peer(pid, legacy_state(doc, pid, self.clock(), self.process), \"file\", legacy=doc)\n"
    "\n"
    "    def sync_legacy(self, fields=None):\n"
    "        \"\"\"Write <root>/<id>/presence.json for older readers when this window is the leader: the file names this\n"
    "        process, or is absent, stopped, stale or unreadable. Returns True when written. Before ready(), never.\"\"\"\n"
    "        path = self._presence_path(self.id)\n"
    "        if not self._writes or not path:\n"
    "            return False\n"
    "        now = self.clock()\n"
    "        doc = {**plain(fields or {}), \"schema\": LEGACY_SCHEMA, \"version\": LEGACY_VERSION, \"plugin\": self.id,\n"
    "               \"plugin_version\": self.version, \"session\": self.session, \"pid\": self.process,\n"
    "               \"started\": int(self.started), \"ts\": now, \"state\": \"active\", \"mesh\": ENTRY_VERSION}\n"
    "        try:\n"
    "            with _file_lock(path, LOCK_WAIT):\n"
    "                if self._left or not self._leader(_read_json(path), now):   # left: stop_legacy() has the last word\n"
    "                    return False\n"
    "                _write_json(path, doc)\n"
    "        except TimeoutError:\n"
    "            return False\n"
    "        return True\n"
    "\n"
    "    def _leader(self, doc, now):\n"
    "        if not isinstance(doc, dict) or doc.get(\"pid\") == self.process or doc.get(\"state\") != \"active\":\n"
    "            return True\n"
    "        ts = _num(doc.get(\"ts\"))\n"
    "        return ts is None or now - ts > FRESH or ts > now + FUTURE_SLACK\n"
    "\n"
    "    def stop_legacy(self):\n"
    "        \"\"\"Mark this window's presence stopped, only when the file still names this process and session.\"\"\"\n"
    "        path = self._presence_path(self.id)\n"
    "        if not self._writes or not path:\n"
    "            return False\n"
    "        try:\n"
    "            with _file_lock(path, LOCK_WAIT):\n"
    "                doc = _read_json(path)\n"
    "                if not isinstance(doc, dict) or doc.get(\"pid\") != self.process or doc.get(\"session\") != self.session:\n"
    "                    return False\n"
    "                _write_json(path, {**doc, \"state\": \"stopped\", \"ts\": self.clock()})\n"
    "        except TimeoutError:\n"
    "            return False\n"
    "        return True\n"
    "\n"
    "    def installed(self, force=False):\n"
    "        \"\"\"{} always: OrcaSlicer 2.5 denies plugins its .install_state.json files, so which plugins are installed but not\n"
    "        loaded can't be known (kept for plugins written for 5.20 and 5.21).\"\"\"\n"
    "        return {}\n"
    "\n"
    "    def companions(self, ids=None, needs=None):\n"
    "        \"\"\"One row per companion (default: this plugin's catalog \"relevant\" list): {\"id\", \"name\", \"state\", \"text\",\n"
    "        \"version\", \"url\" (Orca Cloud listing), \"open\" (\"window\" | \"url\" | \"tab\" | None), \"page_url\", \"wizard_done\"}.\n"
    "        needs: {id: {capability: version}} that make a running companion read \"update\" when it lacks them. A companion\n"
    "        that is not loaded is \"absent\": installed and turned off, or not installed, can't be told apart (see above).\"\"\"\n"
    "        ids = CATALOG.get(self.id, {}).get(\"relevant\", []) if ids is None else ids\n"
    "        needs = needs or {}\n"
    "        rows = []\n"
    "        for pid in ids:\n"
    "            info = CATALOG.get(pid, {\"name\": pid})\n"
    "            peer = self.peer(pid)\n"
    "            version = \"\"\n"
    "            if peer is not None and peer.source == \"memory\":\n"
    "                state, version = peer.state, peer.version\n"
    "                for cap, v in (needs.get(pid) or {}).items():\n"
    "                    if state == \"running\" and peer.cap_state(cap, v) != \"ok\":\n"
    "                        state = \"newer\" if peer.cap_state(cap, v) == \"newer\" else \"update\"\n"
    "            elif peer is not None and peer.state in (\"running\", \"other_process\"):   # an old or stopped file: gone\n"
    "                state, version = peer.state, peer.version\n"
    "                if (needs.get(pid) or {}) and state == \"running\":\n"
    "                    state = \"update\"   # an older version, from its file only: it has none of the capabilities\n"
    "            else:\n"
    "                state = \"absent\"\n"
    "            page = peer.page if peer is not None else {}\n"
    "            opener = \"window\" if state == \"running\" and page.get(\"window\") else \\\n"
    "                \"url\" if state == \"running\" and page.get(\"url\") else \"tab\" if state == \"running\" else None\n"
    "            rows.append({\"id\": pid, \"name\": info.get(\"name\", pid), \"state\": state,\n"
    "                         \"text\": STATE_TEXT[state] % info.get(\"name\", pid), \"version\": version,\n"
    "                         \"url\": info.get(\"url\", \"\"), \"open\": opener, \"page_url\": page.get(\"url\", \"\") if opener == \"url\" else \"\",\n"
    "                         \"wizard_done\": bool((peer.wizard if peer is not None else {}).get(\"done\"))})\n"
    "        return rows\n"
    "\n"
    "\n"
    "def legacy_state(doc, plugin, now, pid):\n"
    "    \"\"\"The state of a legacy presence file for this process: running, other_process (fresh and active, another\n"
    "    process), stopped, stale, incompatible.\"\"\"\n"
    "    if doc.get(\"schema\") != LEGACY_SCHEMA or doc.get(\"plugin\") != plugin or doc.get(\"version\") != LEGACY_VERSION:\n"
    "        return \"incompatible\"\n"
    "    ts, session = _num(doc.get(\"ts\")), doc.get(\"session\")\n"
    "    if ts is None or not isinstance(session, str) or not session:\n"
    "        return \"incompatible\"\n"
    "    if doc.get(\"state\") == \"stopped\":\n"
    "        return \"stopped\"\n"
    "    if doc.get(\"state\") != \"active\":\n"
    "        return \"incompatible\"\n"
    "    if ts > now + FUTURE_SLACK or now - ts > FRESH:\n"
    "        return \"stale\"\n"
    "    # Only a fresh, active file of another pid is another window: an old or stopped one is a run that is gone.\n"
    "    return \"running\" if doc.get(\"pid\") == pid else \"other_process\"\n"
    "\n"
    "\n"
    "# --- Files (by path) -------------------------------------------------------------------------------\n"
    "\n"
    "\n"
    "def _read_json(path):\n"
    "    try:\n"
    "        with open(path, encoding=\"utf-8\") as f:\n"
    "            data = json.load(f)\n"
    "    except (OSError, ValueError, RecursionError):\n"
    "        return None\n"
    "    return data if isinstance(data, dict) else None\n"
    "\n"
    "\n"
    "def _replace(src, dst, tries=20):\n"
    "    \"\"\"os.replace, retried briefly: on Windows it is refused while another window reads or replaces the same file.\"\"\"\n"
    "    for n in range(tries):\n"
    "        try:\n"
    "            return os.replace(src, dst)\n"
    "        except PermissionError:\n"
    "            if n == tries - 1 or os.name != \"nt\":\n"
    "                raise\n"
    "            time.sleep(0.025)\n"
    "\n"
    "\n"
    "def _write_json(path, value):\n"
    "    \"\"\"Whole-file replace through a temporary named for the process and thread.\"\"\"\n"
    "    folder = os.path.dirname(path)\n"
    "    os.makedirs(folder, exist_ok=True)\n"
    "    tmp = os.path.join(folder, \".%s.%d.%d.tmp\" % (os.path.basename(path), os.getpid(), threading.get_ident()))\n"
    "    try:\n"
    "        with open(tmp, \"w\", encoding=\"utf-8\") as f:\n"
    "            json.dump(value, f, separators=(\",\", \":\"))\n"
    "        _replace(tmp, path)\n"
    "    except OSError:\n"
    "        try:\n"
    "            os.remove(tmp)\n"
    "        except OSError:\n"
    "            pass\n"
    "        raise\n"
    "\n"
    "\n"
    "try:\n"
    "    import fcntl\n"
    "except ImportError:   # Windows\n"
    "    fcntl = None\n"
    "    import msvcrt\n"
    "\n"
    "\n"
    "class _file_lock:\n"
    "    \"\"\"The lock file \".<name>.lock\" next to path, held against other threads and processes (opened by path; the\n"
    "    system lets go of it when its process ends). Raises TimeoutError after `wait` s.\"\"\"\n"
    "\n"
    "    def __init__(self, path, wait):\n"
    "        self.path = os.path.join(os.path.dirname(path), \".%s.lock\" % os.path.basename(path))\n"
    "        self.wait, self.f = wait, None\n"
    "\n"
    "    def __enter__(self):\n"
    "        os.makedirs(os.path.dirname(self.path), exist_ok=True)\n"
    "        deadline = time.monotonic() + self.wait\n"
    "        self.f = open(self.path, \"a+b\")\n"
    "        while True:\n"
    "            try:\n"
    "                _lock(self.f, True)\n"
    "                return self\n"
    "            except OSError:\n"
    "                if time.monotonic() >= deadline:\n"
    "                    self.f.close()\n"
    "                    raise TimeoutError(\"%s is busy in another window\" % os.path.basename(self.path))\n"
    "                time.sleep(0.02)\n"
    "\n"
    "    def __exit__(self, *exc):\n"
    "        try:\n"
    "            _lock(self.f, False)\n"
    "        finally:\n"
    "            self.f.close()\n"
    "\n"
    "\n"
    "def _lock(f, take):\n"
    "    if fcntl:\n"
    "        fcntl.flock(f.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if take else fcntl.LOCK_UN)\n"
    "    else:\n"
    "        f.seek(0)\n"
    "        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if take else msvcrt.LK_UNLCK, 1)\n"
)
# <<< MESH_PY


def _project_dirty() -> bool:
    """Whether the project open in OrcaSlicer has unsaved changes: asked to open a file then, OrcaSlicer may keep
    the current project (seen in the 2026-11-20 test). False when the host can't say."""
    try:
        return bool(_call(orca.host.plater(), "is_project_dirty"))
    except Exception:
        return False


def _open_in_orca(path: Path) -> bool:
    """Ask the running OrcaSlicer to open `path`. Returns False if no launcher was found."""

    if sys.platform == "darwin":
        app = next((p for p in Path(sys.prefix).resolve().parents if p.suffix == ".app"), None)
        cmd = ["open", "-a", str(app) if app else "OrcaSlicer", str(path)]
    elif sys.platform.startswith("linux"):
        exe = os.environ.get("APPIMAGE") or os.path.realpath("/proc/self/exe")
        cmd = [exe, str(path)]
    else:
        candidates = [Path(sys.executable)] + [Path(sys.prefix).parent / n
                                               for n in ("orca-slicer.exe", "OrcaSlicer.exe")]
        exe = next((c for c in candidates if c.is_file() and "orca" in c.name.lower()), None)
        if exe is None:
            return False
        cmd = [str(exe), str(path)]
    child = subprocess.Popen(cmd)
    threading.Thread(target=child.wait, daemon=True).start()  # reaped off the UI thread: no zombie, no warning
    return True


def _call(obj, name):
    attr = getattr(obj, name)
    return attr() if callable(attr) else attr


AUTO = dict(step=1.0, res=0.5, refine=True)  # plugin presets: 360 angles, 0.5 mm grid, 0.25 mm retry
ROTATIONS = {"auto": AUTO["step"], "right": 90.0, "keep": 0.0}  # panel option -> rotation step, degrees


def _current_plate() -> int:
    """1-based plate selected in Orca; falls back to plate 1."""
    for host in (orca.host.model(), orca.host.plater()):
        if hasattr(host, "current_plate_index"):
            return int(_call(host, "current_plate_index")) + 1  # Orca indexes plates from 0
    return 1


class Cancelled(Exception):
    """Raised at a progress checkpoint once the user cancelled the job."""


CANCELLED = "cancelled. No arranged copy was saved or opened."
CANCEL_REMAINS = "cancelled. A temporary file remains at"


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


# English cause and next step for the errors the page can explain. The page carries the same
# wording (and pt-BR, es, de, zh-CN, pl) keyed by `code`; tests keep the two in step.
ERRORS_EN = {
    "bad_number": ("Spacing must be a number, 0 mm or more.", "Enter a value such as 2 and try again."),
    "bad_step": ("The rotation step must be a number, 0° or more.",
                 "Use a step such as 15, or 0 to keep each part's orientation, and try again."),
    "bad_res": ("The grid size must be a number above 0 mm.", "Use a grid size such as 0.5 and try again."),
    "bad_copies": ("The number of copies must be a whole number from 1 to {max}.",
                   "Enter a number of copies such as 10, or leave it empty to fill the plate, and try again."),
    "selection_changed": ("The selected project or plate changed.", "Check the current selection and click again."),
    "bad_rotation": ("Choose a rotation mode that keeps the angle, aligns to the bed axes or allows any angle.",
                     "Choose one of the three options."),
    "no_model": ("The project file has no 3D model.", "Save the project again in OrcaSlicer and retry."),
    "bad_unit": ("The project uses {unit} as its unit; only millimetres can be arranged.",
                 "Convert the model to millimetres in OrcaSlicer, save it and retry."),
    "no_build": ("The project file has no build section.", "Save the project again in OrcaSlicer and retry."),
    "build_layout": ("The project file's layout cannot be edited safely.",
                     "Save the project again in OrcaSlicer (this rewrites the file) and retry."),
    "bad_settings": ("The project has an invalid setting.",
                     "Save the project again in OrcaSlicer and retry."),
    "plate_missing": ("Plate {plate} is not in the project's plate list.", "Select an existing plate and retry."),
    "plate_gone": ("Plate {plate} does not exist: the project has {plates} {plate_word}.",
                   "Select one of the existing plates and retry."),
    "plate_locked": ("Plate {plate} is locked in OrcaSlicer.", "Unlock the plate in OrcaSlicer, then try again."),
    "plate_empty": ("Plate {plate} has no printable objects.",
                    "Select another plate, or add parts to this one."),
    "bed_small": ("The bed is smaller than the {res:g} mm grid used to place parts.",
                  "Check the printer's bed shape in OrcaSlicer."),
    "spacing_large": ("A spacing of {spacing:g} mm leaves no room on this bed.",
                      "Enter a spacing below {limit:g} mm and try again."),
    "bad_margin": ("The bed edge margin must be a number from 0 to {max:g} mm.",
                   "Enter a margin such as 5, or 0 for none, and try again."),
    "margin_large": ("A bed edge margin of {margin:g} mm leaves no room on this bed.",
                     "Enter a margin below {limit:g} mm, or a smaller spacing, and try again."),
    "clearance_large": ("The plate prints by object, and the printer's extruder clearance radius of {clearance:g} mm "
                        "leaves no room on this bed.",
                        "Set the extruder clearance radius below {limit:g} mm in the printer settings, or print "
                        "layer by layer, and try again."),
    "missing_requirements": ("Arrange and Fill need {names}, which could not be loaded.",
                             "Reinstall the plugin from Orca Cloud, restart OrcaSlicer and try again."),
}
UNEXPECTED_EN = ("Something unexpected went wrong.", "Try again. If it keeps happening, the details below help to diagnose it.")


def error_args(e: BaseException) -> dict:
    """The structured cause of `e`: {'code', 'args'} for a PlanError, else the generic 'unexpected'."""
    if isinstance(e, PlanError):
        return {"code": e.code, **e.args_}
    return {"code": "unexpected"}


def error_en(cause: dict) -> tuple[str, str]:
    fmt = ERRORS_EN.get(cause.get("code"))
    if not fmt:
        return UNEXPECTED_EN
    if cause.get("whole"):
        return "The project file has a setting that is not a number.", fmt[1]
    args = {k: v for k, v in cause.items() if k != "code"}
    args["plate_word"] = _plural(args.get("plates", 0), "plate", "plates")
    return fmt[0].format(**args), fmt[1].format(**args)


def failure_text(action: str, label: str, cause: dict, detail: str) -> str:
    why, nxt = error_en(cause)
    lines = [f"{label}: could not {action}.", why, f"Next: {nxt}"]
    if cause.get("code") not in ERRORS_EN:  # known causes explain themselves; others keep the raw error
        lines.append(f"Details: {detail}")
    return "\n".join(lines)


OPEN_EN = {  # what happens after the copy is saved. Neutral: what Orca does with its open project is not known
    "asked": "OrcaSlicer was asked to open this copy, in a new window unless single-instance mode is on.",
    "dirty": "If the copy did not open, save or discard your changes in OrcaSlicer, then open it by hand.",
    "later": "Finished while the panel was closed. The copy is not open yet.",
    "failed": "Could not open it automatically. Open the file by hand.",  # the error itself goes to the Orca log
    "none": "Could not find OrcaSlicer to open it. Open the file by hand.",
}


def start_failed_text(cause: dict, detail: str) -> str:
    why, nxt = error_en(cause)
    text = f"Could not start: {why}\nNext: {nxt}"
    return text + (f"\nDetails: {detail}" if cause.get("code") not in ERRORS_EN else "")


def save_failed_text(label: str, detail: str) -> str:
    return (f"{label}: could not save the arranged copy.\n"
            f"Nothing was opened; earlier copies are unchanged.\nDetails: {detail}")


def result_msg(report: dict, p: Params) -> dict:
    """What the page needs to write the result in its own language. Names stay as they are."""
    return {"placed": report["placed"], "added": report["added"], "by_object": report.get("added_by_object", {}),
            "limit": report["added"] >= p.copies and bool(report["added"]), "max": p.copies,
            "tower": bool(report["prime_tower"]),
            "clearance": report["spacing"] if report["spacing"] > p.spacing else None,
            "keep": p.step == 0, "right": p.step == 90, "unplaced": list(report["unplaced"])}


def _summary(report: dict, p: Params) -> str:
    """Result text for the panel. Says what was checked and what is only an estimate."""
    lines = [f"Placed {report['placed']} {_plural(report['placed'], 'object', 'objects')}."]
    added = report["added"]
    if added:
        per = ", ".join(f"{name} ×{n}" for name, n in report.get("added_by_object", {}).items())
        lines.append(f"Filled the plate with {added} extra cop{'y' if added == 1 else 'ies'}"
                     + (f" ({per})." if per else "."))
        if added >= p.copies:
            lines.append(f"Stopped at the {p.copies}-copy limit.")
    if report["prime_tower"]:
        lines.append("Kept an estimated prime tower area free, brim included. Its real size is only "
                     "known after slicing: check it in Orca.")
    if report["spacing"] > p.spacing:
        lines.append(f"Print sequence is By object: kept {report['spacing']:g} mm XY clearance between parts. "
                     "Orca still checks height and print order.")
    if p.step == 0:
        lines.append("Rotation was off: every part kept its orientation.")
    if p.step == 90:
        lines.append("Parts kept their angle or aligned to the bed axes.")
    if report["unplaced"]:
        lines.append(f"Did not fit (moved above the plate): {', '.join(report['unplaced'])}")
    return "\n".join(lines)


class _Job:
    """The worker stages a ZIP. Only the UI thread publishes it, unless cancelled first."""

    ACTIVE = ("running", "ready", "writing")

    def __init__(self, session, job_id: str, p: Params, label: str, src: Path, dst: Path, project: str = ""):
        self.session, self.id, self.p, self.label, self.src, self.dst = session, job_id, p, label, src, dst
        self.stage, self._staged = src.with_name("arranged.tmp"), None
        self._checksum = None  # SHA-256 of the written stage
        self.stem = Path(project).stem if project else None  # None: the project is not saved yet
        self.done_msg: dict = {}
        self.msg = None  # structured twin of `text`: what the page translates
        self.state, self.text, self.result, self.path, self.thread = "running", "", None, None, None
        self.summary, self.project = "", project  # project: path of the exported project, "" if unsaved
        self.error = False
        self.seen = session.clock()  # last time a visible panel talked to this job
        self.cancelled = threading.Event()
        self.lock = threading.RLock()  # post() may reenter on the UI thread

    @property
    def active(self) -> bool:
        return self.state in self.ACTIVE

    @property
    def action(self) -> str:
        return "fill" if self.p.fill else "arrange"

    def _ref(self) -> dict:
        return {"stem": self.stem, "plate": self.p.plate, "action": self.action}

    def post(self, text: str, msg: dict | None = None, **extra):
        with self.lock:  # text and message change together, as snapshot() reads them; released before posting
            self.text = text
            self.msg = msg = {**self._ref(), **msg} if msg else None
            busy, error = self.active, self.error
        self.session.post(job=self.id, request=self.request, text=text, msg=msg, busy=busy, error=error,
                          lang=self.session.lang, **extra)

    def snapshot(self) -> dict:
        with self.lock:
            return {"job": self.id, "request": self.request, "text": self.text, "msg": self.msg, "busy": self.active,
                    "error": self.error, "path": str(self.path) if self.path else None}

    # A worker posting under the lock could deadlock with the UI thread waiting for it.
    def progress(self, i: int, n: int, msg: str):
        if self.cancelled.is_set():
            raise Cancelled()
        phase = getattr(msg, "code", "other")
        counted = getattr(msg, "counted", True) and n > 0
        # counts are only shown where the total is real; the page draws a determinate bar from them
        self.post(f"{self.label}: {msg}" + (f" ({i + 1}/{n})" if counted else ""),
                  {"code": "progress", "phase": phase, "subject": getattr(msg, "subject", ""),
                   "i": i, "n": n if counted else None, "count": i if phase == "fill" else None})

    def _end(self, state: str, text: str, msg: dict | None = None):
        """Final state. The caller must not hold the lock."""
        with self.lock:  # publish one consistent snapshot to polls
            self.state, self.error = state, state == "failed"
            self.text, self.msg = text, {**self._ref(), **msg} if msg else None
            final = self.msg
        if state == "cancelled":
            self._drop_snapshot()
        else:  # failed: the snapshot stays for diagnosis, as an old job any window may prune
            _unlink_quietly(self.src.parent / RUNNING_FILE)
        self.session.post(job=self.id, request=self.request, text=text, msg=final, busy=False, error=state == "failed",
                          lang=self.session.lang, done=True)

    def _drop_snapshot(self):
        """Leave locked files for _prune_jobs."""
        _unlink_quietly(self.src)
        _unlink_quietly(self.src.parent / RUNNING_FILE)
        try:
            self.src.parent.rmdir()
        except OSError:
            pass

    def _discard_stage(self):
        try:
            if _identity(self.stage.lstat()) != self._staged and not _verify(self.stage, self._staged, self._checksum):
                return False
            self.stage.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            return False
        return True

    def _save_failed(self, error, busy=False):
        detail = f"{error}. Run {self.action.title()} again later." if busy else str(error)
        if not self._discard_stage():
            detail += f"\nCheck the file at {self.stage}"
        self._end("failed", save_failed_text(self.label, detail), {"code": "save_failed", "detail": detail, "saveBusy": busy})

    def _cancelled(self):
        msg, text = {"code": "cancelled"}, f"{self.label}: {CANCELLED}"
        if not self._discard_stage():
            msg["remaining"] = str(self.stage)
            text = f"{self.label}: {CANCEL_REMAINS} {self.stage}"
            print(text, file=sys.stderr)
        self._end("cancelled", text, msg)

    def work(self):
        with self.lock:  # held by _Session.start() until the job is announced
            pass
        try:
            pkg, new, report = plan_3mf(self.src, self.p, progress=self.progress)
        except Cancelled:
            self._cancelled()
            return
        except Exception as e:
            traceback.print_exc()  # lands in OrcaSlicer's python log; the snapshot stays for diagnosis
            cause = error_args(e)
            self._end("failed", failure_text(self.action, self.label, cause, str(e)),
                      {"code": "failed", "cause": cause, "detail": str(e)})
            return
        text = f"{self.label}: saving the arranged copy…"
        if self.cancelled.is_set():
            pkg.close()
            self._cancelled()
            return
        self.post(text, {"code": "saving"})
        try:
            summary = _summary(report, self.p) + f"\nSaved as: {self.dst}"
            done_msg = {"code": "done", **result_msg(report, self.p)}
            original = None
            stream = self.stage.open("x+b")
            try:
                with stream:
                    original = os.fstat(stream.fileno())
                    pkg.write(self.dst, *new, self.p.plate, overwrite=False, stage=stream)
                    stream.seek(0)
                    self._checksum = hashlib.file_digest(stream, "sha256").digest()
            finally:
                saved = self.stage.lstat()  # Windows may defer updating mtime until close
                if original and os.path.samestat(original, saved):
                    self._staged = _identity(saved)
        except Exception as e:
            pkg.close()
            if self.cancelled.is_set():  # cancellation wins over a write error
                self._cancelled()
                return
            traceback.print_exc()
            self._save_failed(e)
            return
        with self.lock:  # serialize with cancel()
            cancelled = self.cancelled.is_set()
            if not cancelled:  # a poll may finish it immediately
                self.result, self.state = (summary, done_msg), "ready"
                self.text, self.msg = text, {**self._ref(), "code": "saving"}
                msg = self.msg
        if cancelled:
            self._cancelled()
            return
        if self.state == "ready":  # a poll may have finished it already
            self.session.post(job=self.id, request=self.request, text=text, msg=msg, busy=True, error=False, lang=self.session.lang,
                              relay="finish")

    def cancel(self):
        """UI thread. A running worker stops at its next progress checkpoint."""
        with self.lock:
            state = self.state
            if state in ("running", "ready"):
                self.cancelled.set()
            if state == "ready":
                self.result = None
            if state == "running":  # posted before the worker can see the flag and end the job
                self.post(f"{self.label}: cancelling…", {"code": "cancelling"})
        if state == "ready":  # staged, not published
            self._cancelled()

    def finish(self, open_now: bool):
        """Publish once on the UI thread."""
        with self.lock:
            if self.state != "ready":
                return
            self.state = "writing"
            (self.summary, self.done_msg), self.result = self.result, None
        folder = self.dst.parent
        marker = folder / f"last-copy.{self.id}"
        created = False
        try:
            with _file_lock(folder / "copies.lock", wait=0):
                staged = self.stage.lstat()
                if not _ours(staged, self._staged) or staged.st_nlink != self._staged[5]:
                    raise OSError("Temporary file changed")
                with marker.open("x", encoding="utf-8") as stream:
                    created = True
                    stream.write(self.dst.name)
                previous = list(folder.iterdir())
                _publish(self.stage, self.dst)
                try:
                    linked = _identity(self.dst.lstat())
                    if not _verify(self.dst, self._staged, self._checksum):
                        raise OSError("Temporary file changed")
                except OSError:
                    _unlink_alias(self.dst, self.stage)
                    raise
                self._staged = linked
                for f in previous:
                    if f != marker and re.fullmatch(r"last-copy\.[0-9a-f]{12}", f.name):
                        _unlink_quietly(f)
        except Exception as e:
            if created:
                _unlink_quietly(marker)
            self._save_failed(e, isinstance(e, _LockBusy))
            return
        self.path = self.dst
        self._discard_stage()
        self._drop_snapshot()
        if open_now:
            tail, how = self._launch()
        else:
            tail, how = "\n" + OPEN_EN["later"], {"open": "later"}
        with self.lock:
            self.state = "done"
            self.post(self.summary + tail, {**self.done_msg, **how}, done=True, path=str(self.dst))

    def _launch(self) -> tuple[str, dict]:
        """Report the request without assuming which window opens the copy."""
        try:
            opened = _open_in_orca(self.dst)
        except Exception as e:
            traceback.print_exc()
            return "\n" + OPEN_EN["failed"].format(detail=e), {"open": "failed", "detail": str(e)}
        if not opened:
            return "\n" + OPEN_EN["none"], {"open": "none"}
        how = "dirty" if _project_dirty() else "asked"
        return "\n" + OPEN_EN[how], {"open": how}

    def open(self):
        """Open the saved copy again (UI thread)."""
        tail, how = self._launch()
        with self.lock:
            self.post(self.summary + tail, {**self.done_msg, **how}, path=str(self.path))


def _unlink_quietly(path: Path):
    """Log removal failures without interrupting the job."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        traceback.print_exc()


JOBS_KEEP = 10  # including the new run
JOBS_MAX_AGE = 30 * 24 * 3600.0  # seconds
COPIES_OLD_DAYS = 7  # age threshold for confirmed moves
COPY_NAME = re.compile(r".+-arranged-\d{8}-\d{6}-[0-9a-f]{6}\.3mf")
RUNNING_FILE = "running"  # active in any window

PREFS_FILE = "settings.json"  # in the plugin's storage folder: the panel settings of the last run

WATCH_GAP = 5.0  # s. A page that polls every second while a run is busy has watched it; a longer silence has not

_checking = threading.Event()  # set while a worker loads or retries numpy and Pillow


def _check(refresh: bool):
    global _DEPS
    try:
        with _DEPS_LOCK:
            if _DEPS is None or (refresh and any(isinstance(v, Exception) for v in _DEPS.values())):
                _DEPS = _load_deps()
    finally:
        _checking.clear()


def _warm_deps(refresh: bool = False):
    """Load numpy and Pillow on a worker thread, so the UI thread never waits for the imports: once on the page's
    first sync, and again for Check again (`refresh`) while something is missing. The page reads the result on its
    next poll."""
    global _DEPS
    if _checking.is_set():
        return
    if _DEPS is not None and not (refresh and any(isinstance(v, Exception) for v in _DEPS.values())):
        return
    _checking.set()
    try:
        threading.Thread(target=_check, args=(refresh,), daemon=True).start()
    except Exception as e:  # e.g. threads denied: say why on the page, and let Check again try again
        _checking.clear()
        with _DEPS_LOCK:
            old = _DEPS or {}
            _DEPS = {rid: old[rid] if isinstance(old.get(rid), str) else e for rid, _ in REQUIREMENTS}


def requirements(wait: bool = True) -> list[dict]:
    """With wait=False, report unknown while loading without importing anything."""
    found_all = _deps() if wait else None if _checking.is_set() else _DEPS
    rows = []
    for rid, name in REQUIREMENTS:
        found = (found_all or {}).get(rid)
        ok = isinstance(found, str)
        status = "unknown" if found_all is None else "ok" if ok else "missing"
        rows.append({"id": rid, "name": name, "status": status, "version": found if ok else None,
                     "detail": f"{type(found).__name__}: {found}" if status == "missing" else None})
    return rows


def missing_requirements() -> list[str]:
    """Allow a run while Package can still load unknown dependencies."""
    return [r["name"] for r in requirements(wait=False) if r["status"] == "missing"]


LOCK_WAIT = 2.0  # seconds to wait for another window


class _LockBusy(TimeoutError):
    pass


@contextlib.contextmanager
def _file_lock(path: Path, wait: float | None = None):
    """Open by path for OrcaSlicer's audit hook."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":

            lock = lambda: msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            unlock = lambda: (os.lseek(fd, 0, 0), msvcrt.locking(fd, msvcrt.LK_UNLCK, 1))
        else:

            lock = lambda: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(fd, fcntl.LOCK_UN)
        end = time.monotonic() + (LOCK_WAIT if wait is None else wait)
        while True:
            try:
                lock()
                break
            except OSError as e:
                if e.errno not in (errno.EAGAIN, errno.EWOULDBLOCK) and not (os.name == "nt" and e.errno == errno.EACCES):
                    raise
                if time.monotonic() >= end:
                    raise _LockBusy(f"{path.name} is held by another OrcaSlicer window") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            unlock()
    finally:
        os.close(fd)


def _identity(st):
    # A rename changes ctime. A hard link also changes nlink.
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_mode, st.st_nlink, st.st_ctime_ns


def _ours(st, staged):
    # Same regular file and size. Scanners, sync clients and Windows change times and attributes, not bytes.
    return staged is not None and stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino, st.st_size) == staged[:3]


def _open_nofollow(p, flags):
    return os.open(p, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


def _verify(path, staged, checksum):
    """`path` is the staged file with exactly its bytes, read without following links and not written meanwhile."""
    if checksum is None or not _ours(path.lstat(), staged):
        return False
    with open(path, "rb", opener=lambda p, f: _shared_retry(_open_nofollow, p, f)) as stream:
        before = os.fstat(stream.fileno())
        if not _ours(before, staged):
            return False
        digest = hashlib.file_digest(stream, "sha256").digest()
        after = os.fstat(stream.fileno())
    return ((after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
            and _ours(path.lstat(), staged) and digest == checksum)


def _unlink_alias(path, other):
    if os.path.samestat(path.lstat(), other.lstat()):
        path.unlink()


def _digest(path, identity, *, moving=False):
    if _identity(path.lstat()) == identity:
        with open(path, "rb", opener=_open_nofollow) as stream:
            if _identity(os.fstat(stream.fileno())) != identity:
                return None
            if moving and fcntl is not None:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            digest = hashlib.file_digest(stream, "sha256").digest()
        if _identity(path.lstat()) == identity:
            return digest


class _Session:
    """One job shared across the tab, dock panel and page reloads."""

    def __init__(self, storage, clock=time.monotonic):
        self.storage, self.clock, self.sinks, self.job = storage, clock, [], None
        self.lang = None  # host UI language, e.g. "pt_BR"; read on the UI thread and cached for the worker
        self._prefs = None  # last run's panel settings, loaded once from settings.json
        self._warned: set = set()
        self._target = self._rejection = None
        self._seq = time.monotonic_ns() // 1000  # a reloaded plugin must outrank replies from the previous session
        self._window = self._offer = None
        self._locks = contextlib.ExitStack()

    def attach(self, sink):
        if sink not in self.sinks:
            self.sinks.append(sink)

    def detach(self, sink):
        if sink in self.sinks:
            self.sinks.remove(sink)

    def post(self, **msg):
        self._seq += 1
        msg["seq"] = self._seq
        for sink in list(self.sinks):
            try:
                if not sink.is_open():  # panel closed by the user
                    self.detach(sink)
                    continue
                sink.post(msg)
            except Exception:  # a failing page must not stop the job; say so once in the Orca log
                if id(sink) not in self._warned:

                    self._warned.add(id(sink))
                    traceback.print_exc()

    def on_message(self, data):

        try:
            self._dispatch(data if isinstance(data, dict) else {})
        except Exception as e:  # report every failure in the panel, never crash the host
            if not isinstance(e, ValueError):  # bad input needs no stack trace in the log
                traceback.print_exc()
            cause = error_args(e)
            reply = dict(text=start_failed_text(cause, str(e)),
                         msg={"code": "start_failed", "cause": cause, "detail": str(e)},
                         error=True, busy=bool(self.job and self.job.active), lang=self.lang)
            if isinstance(data, dict) and data.get("action") in ("arrange", "fill"):
                reply.update(start_error=True, request=data.get("request"))
                self._rejection = reply
                reply = {**reply, **self._form(_context_info())}
            self.post(**reply)

    def _dispatch(self, data: dict):
        action, job = data.get("action"), self.job
        mine = job is not None and data.get("job") == job.id  # stale ids are ignored
        if action == "hello":
            if job is not None:
                job.seen = self.clock()
            self.sync()
            if job is not None and job.state == "ready":  # its relay was lost with the old page
                job.finish(open_now=False)
        elif action == "poll":
            request = data.get("request")
            if request and self._rejection and request == self._rejection["request"]:
                self.post(**self._rejection, **self._form(_context_info()))
                return
            # the Organizer tab never receives posts made on the worker thread (the host does not
            # document post_message as thread-safe), so it asks. A ready job is finished here, on
            # the UI thread, and opened only if this page was watching it.
            if job is not None:
                watched = self.clock() - job.seen <= WATCH_GAP
                job.seen = self.clock()
                if job.state == "ready" and request != job.request:  # an unacknowledged start may have a queued Cancel
                    job.finish(open_now=watched)
            self.sync()
        elif action == "finish" and mine:
            if job.state == "ready":
                job.finish(open_now=True)
            else:  # a relay that arrived after a poll or Cancel ended the job: the page shows how it ended
                self.sync()
        elif action == "cancel" and mine:
            job.cancel()
        elif action == "retry_cleanup" and mine and job.state == "cancelled" and job.msg.get("remaining"):
            job._cancelled()
        elif action == "open" and mine and job.path:
            job.open()
        elif action == "remove_copies":
            self.remove_copies(data.get("token"))
        elif action == "recheck":
            _warm_deps(refresh=True)
            self.sync()
        elif action in ("arrange", "fill"):
            if job is not None and (job.active or data.get("request") == job.request):
                self.sync()  # busy or duplicate start
            else:
                self.start(action, data)

    def _stale(self, info: dict) -> str:
        """Non-empty when the job shown belongs to another project or plate than the selection now."""
        job = self.job
        if job is None or info.get("plate") is None:
            return ""
        # The arranged copy, once open in this window, is the run's own selection too.
        projects = (job.project, str(job.dst)) if job.state == "done" else (job.project,)
        if info["project"] in projects and job.p.plate == info["plate"]:
            return ""
        return f"The run below is for {job.label}, not the current selection."

    def prefs(self) -> dict | None:
        """The last run's panel settings from storage/settings.json; invalid values are dropped. None, uncached,
        while unknown (no storage yet, file unreadable just now): the page applies the first settings it gets."""
        if self._prefs is None:
            try:
                folder = Path(self.storage())
            except Exception:  # storage not known yet (outside a plugin callback): read it on a later call
                return None
            self._prefs = self._read_prefs(folder)
            if self._prefs is None:
                return None
        return dict(self._prefs)

    @staticmethod
    def _read_prefs(folder: Path) -> dict | None:
        """Valid settings in folder/settings.json: {} if missing or not JSON, None if unreadable just now."""
        try:
            raw = json.loads((folder / PREFS_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw = {}
        except Exception as e:  # unreadable or not JSON

            traceback.print_exc()
            if isinstance(e, OSError):
                return None
            raw = {}
        raw = raw if isinstance(raw, dict) else {}
        out = {}
        spacing, copies = raw.get("spacing"), raw.get("copies")
        if isinstance(spacing, (int, float)) and not isinstance(spacing, bool) and math.isfinite(spacing) \
                and spacing >= 0:
            out["spacing"] = spacing
        if isinstance(raw.get("rotation"), str) and raw["rotation"] in ROTATIONS:
            out["rotation"] = raw["rotation"]
        if isinstance(copies, int) and not isinstance(copies, bool) and 1 <= copies <= MAX_COPIES:
            out["copies"] = copies
        margin = raw.get("margin")
        if isinstance(margin, (int, float)) and not isinstance(margin, bool) and 0 < margin <= MAX_MARGIN:
            out["margin"] = margin
        return out

    def _remember(self, action: str, data: dict, p: Params):
        """Keep a starting run's settings (Arrange keeps the copy limit), re-read first: other windows save here
        too. A failed write is logged."""
        def merged(base: dict) -> dict:
            prefs = {**base, "spacing": p.spacing, "rotation": data.get("rotation", "auto")}
            prefs.pop("margin", None)
            if p.margin:
                prefs["margin"] = p.margin
            if action == "fill":
                prefs.pop("copies", None)
                if "copies" in data:
                    prefs["copies"] = p.copies
            return prefs

        tmp = None
        try:
            path = Path(self.storage()) / PREFS_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            # read, merge and replace as one step: other OrcaSlicer windows (other processes) save here too
            with _file_lock(path.with_name(path.name + ".lock")):
                current = self._read_prefs(path.parent)
                if current is None:  # cannot be read just now: keep what is saved, remember this run for this window
                    self._prefs = merged(self.prefs() or {})
                    return
                prefs = self._prefs = merged(current)
                tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
                tmp.write_text(json.dumps(prefs), encoding="utf-8")
                tmp.replace(path)
        except Exception:

            traceback.print_exc()
            if tmp is not None:
                _unlink_quietly(tmp)

    def _form(self, info):
        key = (info["project"], info["plate"], info["objects"])
        if not self._target or self._target[0] != key:
            self._target = key, secrets.token_hex(16)
        return {"context": info["text"], "selection": self._target[1],
                "ctx": {k: info.get(k) for k in ("plate", "objects", "name", "problem")}}

    def sync(self):
        _warm_deps()  # first sync: after the page loaded, off the UI thread; later polls carry the result
        self.lang = _host_language() or self.lang
        info = _context_info()
        stale = self._stale(info)
        msg = {"sync": True, **self._form(info), "lang": self.lang,
               "stale": stale, "stale_ref": self.job._ref() if stale else None, "job": None, "busy": False,
               "prefs": self.prefs(), "requirements": requirements(wait=False), "copies": self.copies()}
        if self.job is not None:
            msg.update({k: v for k, v in self.job.snapshot().items() if v is not None})
        self.post(**msg)

    def watch_window(self, folder: Path):
        """Hold the lock even while the page is hidden."""
        if self._window is None:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"window-{uuid.uuid4().hex}.lock"
            if os.name != "nt":  # publish an already locked file even during cleanup
                tmp = path.with_suffix(".tmp")
                self._locks.enter_context(_file_lock(tmp))
                try:
                    self._window = tmp.rename(path)
                    return
                except OSError:
                    self._locks.close()
                    _unlink_quietly(tmp)
            with _file_lock(folder / "copies.lock"):
                self._locks.enter_context(_file_lock(path))
                self._window = path

    def _other_windows(self, entries):
        return (f for f in entries if f != self._window and re.fullmatch(r"window-[0-9a-f]{32}\.lock", f.name))

    def _saved_copies(self, folder):
        project = _call(orca.host.plater(), "project_path")
        if not isinstance(project, str) or not self._window or self._window.parent != folder:
            raise OSError("Cannot verify open copies")
        entries = sorted(folder.iterdir())
        if self._window not in entries:
            raise OSError("Missing window lock")
        busy = False
        for f in self._other_windows(entries):
            try:
                with _file_lock(f, wait=0):
                    pass
                f.unlink()  # previous window closed
            except _LockBusy:
                busy = True
        keep = {self.job.dst.name} if self.job else set()
        for f in entries:
            if re.fullmatch(r"last-copy\.[0-9a-f]{12}", f.name):
                last = f.read_text(encoding="utf-8")
                if not COPY_NAME.fullmatch(last):
                    raise ValueError("Invalid last copy")
                keep.add(last)
        opened = os.path.normcase(os.path.realpath(project)) if project else ""
        active = None
        if opened:
            with contextlib.suppress(FileNotFoundError):
                active = _identity(os.stat(project))[:2]
        count = size = 0
        cutoff = time.time() - COPIES_OLD_DAYS * 86400
        eligible = {}
        for f in entries:
            if not COPY_NAME.fullmatch(f.name):
                continue
            st = f.lstat()
            if not stat.S_ISREG(st.st_mode):
                continue
            count += 1
            size += st.st_size
            if not busy and st.st_nlink == 1 and st.st_mtime < cutoff and f.name not in keep \
                    and _identity(st)[:2] != active and os.path.normcase(os.path.realpath(f)) != opened:
                eligible[f] = _identity(st)
        info = {"count": count, "bytes": size, "old": len(eligible), "old_bytes": sum(v[2] for v in eligible.values()),
                "days": COPIES_OLD_DAYS}
        if busy:
            info["busy"] = True
        return info, (opened, eligible)

    def copies(self):
        try:
            folder = Path(self.storage())
            with _file_lock(folder / "copies.lock", wait=0):
                info, snapshot = self._saved_copies(folder)
            if not self._offer or self._offer[1] != snapshot:
                self._offer = secrets.token_hex(16), snapshot
            if info["old"]:
                info["token"] = self._offer[0]
            return info
        except Exception:
            self._offer = None
            return None

    def remove_copies(self, token=None):
        """Consume one exact offer. Only move files, since an unregistered host window is invisible."""
        removed = {"count": 0, "bytes": 0, "failed": 0}
        offer, self._offer = self._offer, None
        try:
            folder = Path(self.storage())
            with _file_lock(folder / "copies.lock", wait=0):
                _, snapshot = self._saved_copies(folder)
                if not offer or (token, snapshot) != offer or not snapshot[1]:
                    removed["changed"] = True
                else:
                    self._move_copies(folder, snapshot[1], removed)
        except Exception:
            removed["unavailable"] = True
        self.post(removed=removed, copies=self.copies())

    def _move_copies(self, folder, eligible, removed):
        target = folder / f"removed-{uuid.uuid4().hex}"
        target.mkdir(mode=0o700)
        for path, identity in eligible.items():
            try:
                before = _digest(path, identity, moving=True)
                if before is None:
                    removed["changed"] = True
                    break
                moved = target / path.name
                path.rename(moved)
                removed["recovery"] = str(target)
                status = moved.lstat()
                after = _identity(status)
                try:  # rename masks ctime changes, including same-size edits with preserved mtime
                    same = after[:-1] == identity[:-1] and _digest(moved, after, moving=True) == before
                    same = same and not any(self._other_windows(folder.iterdir()))
                except OSError:
                    same = False
                if not same:
                    removed["changed"] = True
                    if stat.S_ISREG(status.st_mode):
                        _publish(moved, path)  # restore only to a free name
                        _unlink_alias(moved, path)
                    break
                removed["count"] += 1
                removed["bytes"] += identity[2]
            except OSError:
                removed["failed"] += 1
                if removed.get("changed"):
                    break
        if not removed["count"]:
            with contextlib.suppress(OSError):
                target.rmdir()
                removed.pop("recovery", None)

    def _prune_jobs(self, jobs: Path):
        """Prune inactive snapshots by age and count, reserving space for the new run."""

        active = self.job.src.parent if self.job is not None and self.job.active else None
        try:
            found = [(d.stat().st_mtime, d) for d in jobs.iterdir() if d.is_dir() and d != active]
        except FileNotFoundError:
            return
        except OSError:  # not a folder, or not listable: nothing to prune, and the run goes on
            traceback.print_exc()
            return
        found.sort(key=lambda t: t[0], reverse=True)
        cutoff = time.time() - JOBS_MAX_AGE
        for n, (mtime, folder) in enumerate(found):
            if (folder / RUNNING_FILE).exists() and mtime >= cutoff:  # running in another window (a crash's: by age)
                continue
            if n >= JOBS_KEEP - 1 or mtime < cutoff:
                try:
                    shutil.rmtree(folder)
                except OSError:
                    traceback.print_exc()

    def start(self, action: str, data: dict):
        missing = missing_requirements()
        if missing:  # the page disables both actions too; this covers an old or stale page
            raise _missing_error(", ".join(missing))
        spacing = _number(data.get("spacing"), "spacing")
        rotation = data.get("rotation", "auto")
        if not isinstance(rotation, str) or rotation not in ROTATIONS:
            raise PlanError(f"rotation must be one of {', '.join(ROTATIONS)}, got {rotation!r}", "bad_rotation")
        preset = dict(AUTO, step=ROTATIONS[rotation])
        p = check_params(Params(plate=_current_plate(), spacing=spacing, fill=action == "fill",
                                copies=data.get("copies", MAX_COPIES), margin=data.get("margin", 0.0), **preset))
        plater = orca.host.plater()
        project = _call(plater, "project_path") or ""
        stem = Path(project).stem if project else "untitled"
        # The plugin opens each copy, so the next run's project is often the last copy: replace its stamp, never stack them
        base = re.sub(r"(-arranged-\d{8}-\d{6}-[0-9a-f]{6})+$", "", stem) or stem
        job_id = uuid.uuid4().hex[:12]
        storage = Path(self.storage())
        self._prune_jobs(storage / "jobs")
        work = storage / "jobs" / job_id
        work.mkdir(mode=0o700, parents=True)  # private snapshot and staging area
        src = work / "source.3mf"
        dst = storage / f"{base}-arranged-{time.strftime('%Y%m%d-%H%M%S')}-{job_id[:6]}.3mf"
        try:
            info = _context_info()
            request = data.get("request")
            if (not isinstance(request, str) or not request or data.get("plate") != p.plate
                    or project != info["project"] or p.plate != info["plate"]
                    or data.get("selection") != self._form(info)["selection"]):
                raise PlanError("Selection changed", "selection_changed")
            self._target = None  # never reuse a launch authorization, even after a failed export
            plater.export_3mf_copy(str(src))
            (work / RUNNING_FILE).write_bytes(b"")
        except BaseException:
            src.unlink(missing_ok=True)
            work.rmdir()
            raise
        job = _Job(self, job_id, p, f"{stem}, plate {p.plate}", src, dst, project)
        job.request = request
        job.thread = threading.Thread(target=job.work, daemon=True)
        # The worker waits for this lock, so its first post follows the start. The job is announced only once its
        # thread runs: a failed start (threads denied) leaves no job id on any page to forget again.
        self.lang = _host_language() or self.lang
        info = _context_info()
        with job.lock:
            try:
                job.thread.start()
            except BaseException:
                job._drop_snapshot()
                raise
            self.job, self._rejection = job, None
            self._remember(action, data, p)
            job.post(f"{job.label}: reading project…", {"code": "reading"}, start=True, **self._form(info))


def _host_language():
    """OrcaSlicer's UI language (e.g. "pt_BR") or None: `app_info()["language"]` (2.5.0+, UI thread only), else a
    pre-2.5 nightly's `app_language()`. The page maps it to a supported language, else the browser's."""
    reads = (lambda: _call(orca.host, "app_info")["language"], lambda: _call(orca.host, "app_language"))
    for read in reads:
        try:
            lang = read()
        except Exception:
            continue
        if isinstance(lang, str) and lang:
            return lang
    return None


# The one sentence the plugin says outside its page: the Script's result, which Orca shows itself.
# Keyed by the first part of the host's language code; the page (ui/src/messages*.ts) has everything else.
PANEL_OPENED = {"en": "Panel opened", "pt": "Painel aberto", "es": "Panel abierto", "de": "Panel geöffnet",
                "zh": "面板已打开", "pl": "Otwarto panel", "ru": "Панель открыта"}


def panel_opened(lang) -> str:
    """`lang` as the host gives it ("pt_BR", "es", "de", "zh_CN", "zh_TW", "pl_PL", "ru_RU", ...); unknown or missing: English."""
    primary = lang.lower().replace("-", "_").split("_")[0] if isinstance(lang, str) else ""
    return PANEL_OPENED.get(primary, PANEL_OPENED["en"])


def _context_info() -> dict:
    """Project, selected plate and object count, shown above the controls."""
    try:
        project = _call(orca.host.plater(), "project_path") or ""
        plate = _current_plate()
    except Exception as e:
        return {"project": "", "plate": None, "objects": None, "name": None, "problem": str(e),
                "text": f"Could not read the project: {e}. Open a project in OrcaSlicer, then try again."}
    try:
        objects = len(_call(orca.host.model(), "objects"))
    except Exception:  # the count is a convenience; the host may not offer it
        objects = None
    name = Path(project).stem if project else "Untitled project"
    text = f"{name} · plate {plate} selected"
    if objects is not None:
        text += f" · {objects} {_plural(objects, 'object', 'objects')} in the project"
    return {"project": project, "plate": plate, "objects": objects, "text": text, "problem": None,
            "name": Path(project).stem if project else None}


def _context() -> str:
    return _context_info()["text"]


class _PageSink:
    """Session to tab. Only the UI thread posts (`post_message` is not documented thread-safe); worker posts and
    posts before the page exists are dropped, covered by `poll` and `hello`."""

    def __init__(self):
        self.page, self.ui_thread = None, None

    def bind(self, page):
        self.page, self.ui_thread = page, threading.get_ident()

    def unbind(self):
        self.page = None

    def is_open(self) -> bool:
        return self.page is not None

    def post(self, msg: dict):
        if self.page is not None and threading.get_ident() == self.ui_thread:
            self.page.post_message(msg)


def _pages_base():
    """The host's Pages capability base, or None on a host without usable Pages."""
    return getattr(getattr(orca, "pages", None), "PagesPluginCapabilityBase", None)


_storage_dir = {"path": None}


def _remember_storage():
    """Keep the storage folder: OrcaSlicer 2.5 answers plugin.storage() only inside plugin callbacks."""
    try:
        _storage_dir["path"] = orca.host.plugin.storage()
        _session.watch_window(Path(_storage_dir["path"]))
    except Exception:
        pass
    return _storage_dir["path"]


def _storage_path():
    if _storage_dir["path"]:
        return _storage_dir["path"]
    path = _remember_storage()
    if not path:
        raise RuntimeError("the plugin's storage folder is not known yet; reopen the Organizer and try again")
    return path


PAGE_NAME = "Organizer"  # tab label; must be unique within the plugin and have no ';'

# ---------------------------------------------------------------- the plugin mesh

MESH_ID = "organizer"
_mesh_state = {"module": None, "mesh": None}


def _mesh_module():
    """The embedded mesh.py as a private module of this plugin: run from its text (MESH_PY), never put in
    sys.modules, so its names never mix with this file's and OrcaSlicer's unload sweep has nothing extra to find."""
    if _mesh_state["module"] is None:
        mod = types.ModuleType("organizer_mesh")
        exec(compile(MESH_PY, "mesh.py (embedded, ui-foundation %s)" % MESH_FOUNDATION, "exec"), mod.__dict__)
        _mesh_state["module"] = mod
    return _mesh_state["module"]


def _mesh_log(text: str):
    print(f"Organizer: {text}", file=sys.stderr)  # lands in OrcaSlicer's python log


def _mesh_join():
    """Join the plugin mesh (a tab only) from on_load or the Script, after register_capabilities. Idempotent; a
    failure is logged and the plugin goes on."""
    if _mesh_state["mesh"] is not None:
        return
    try:
        mesh = _mesh_module()
        # Registry only (Layer A): no data root and no ready(), so leaving never touches a legacy presence file
        # outside the plugin's storage folder (OrcaSlicer 2.5 blocks writes there).
        m = mesh.Mesh(MESH_ID, PAGE_NAME, VERSION, "", foundation=MESH_FOUNDATION, log=_mesh_log)
        m.join(page={"kind": "tab", "label": PAGE_NAME})
        _mesh_state["mesh"] = m
    except Exception:

        traceback.print_exc()
        return
    try:
        m.start()  # the beat: keeps the entry fresh and drops requests (Organizer takes none)
    except Exception as e:  # threads denied: the page's polls keep the entry fresh while the tab is open
        _mesh_log(f"plugin mesh beat not started ({e!r}); the Organizer tab keeps it up to date while it is open")


def _mesh_touch():
    m = _mesh_state["mesh"]
    if m is not None:
        try:
            m.touch()
        except Exception:
            pass


def _mesh_leave():
    m, _mesh_state["mesh"] = _mesh_state["mesh"], None
    if m is not None:
        try:
            m.leave()
        except Exception:

            traceback.print_exc()


# The tab icon: the brand tile (assets/orca-cloud/orca_organizer-tile.png) at 40x40 RGBA, its white surround made
# transparent for the dark tab bar. OrcaSlicer reads a page icon from a file and draws it at 20 px (40 px on a 2x
# screen), so get_icon() writes it to the storage folder.
ICON_FILE = "organizer-icon.png"  # no organizer-icon.svg next to it: the host would load an .svg of the same name first
ICON_PNG = base64.b64decode(
    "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"
    "TkSuQmCC"
)


def _icon_path() -> str:
    """The tab icon file in the storage folder, written when missing or stale; "" when it cannot be written."""
    folder = _remember_storage()
    if not folder:
        return ""
    path = Path(folder) / ICON_FILE
    try:
        if not path.is_file() or path.read_bytes() != ICON_PNG:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")  # another window may be reading it
            try:
                tmp.write_bytes(ICON_PNG)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    except OSError:
        return ""
    return str(path)

if orca is not None:
    _panel = None
    _session = _Session(_storage_path)
    _page_sink = _PageSink()
    _PageBase = _pages_base()

    class ArrangeScript(orca.script.ScriptPluginCapabilityBase):
        def get_name(self):
            return "Shape-Aware Arrange"

        def execute(self):
            global _panel
            _remember_storage()
            _mesh_join()  # a host without Pages never calls the tab's on_load
            if _panel is not None and _panel.is_open():
                _panel.show()
            else:  # a new panel attaches to the same session, so a running job is not lost
                _panel = orca.host.ui.create_dock_panel(
                    html=PANEL_HTML, title="Organizer", width=280, height=360,
                    dock="right", on_message=_session.on_message)
                _session.attach(_panel)
            return orca.ExecutionResult.success(panel_opened(_host_language()))

    if _PageBase is not None:
        class OrganizerPage(_PageBase):
            """The Organizer tab: Arrange and Fill one click away, no Plugins window needed."""

            def get_name(self):
                return PAGE_NAME

            def get_icon(self):
                return _icon_path()

            def get_ui(self):  # called when the tab is first shown
                _remember_storage()
                _page_sink.bind(self)
                _session.attach(_page_sink)
                return PANEL_HTML

            def on_message(self, data):
                _page_sink.bind(self)  # the bridge calls on the UI thread
                _session.attach(_page_sink)
                _mesh_touch()
                _session.on_message(data)

            def on_load(self):
                # Never call the base on_load/on_unload: in OrcaSlicer they are C++ virtuals that dispatch back to
                # this override, so super().on_load() recurses until the stack overflows and Orca crashes on start.
                _page_sink.bind(self)
                _remember_storage()
                _mesh_join()

            def on_unload(self):
                # OrcaSlicer calls this only when the plugin is disabled, reloaded or removed. A Python thread
                # cannot be stopped from outside and the next load has a new session, so a run ends here: the
                # worker stops at its next checkpoint and discards its temporary output.
                job = _session.job
                if job is not None and job.active:
                    job.cancel()
                _session._locks.close()
                _session._window = None
                _session.detach(_page_sink)
                _page_sink.unbind()
                _mesh_leave()
    else:
        OrganizerPage = None  # old host: the Script and its dock panel are the only entry

    @orca.plugin
    class ShapeArrangePlugin(orca.base):
        def register_capabilities(self):
            orca.request_permissions(threading=True)  # nesting runs off the UI thread
            _remember_storage()
            orca.register_capability(ArrangeScript)
            if OrganizerPage is not None:
                try:
                    orca.register_capability(OrganizerPage)
                except Exception:  # a host whose Pages type is unusable keeps the Script working

                    traceback.print_exc()


# ---------------------------------------------------------------- CLI

def _preview(dst: Path, png: Path, p: Params, bed=None):
    """Top-down PNG of the arranged plate, for checking results by eye."""
    pkg = Package(dst)
    try:
        img = _draw_plate(pkg, p, bed)
    finally:
        pkg.close()
    img.save(png)


def _draw_plate(pkg: Package, p: Params, bed=None):
    poly = pkg.bed()[0] or bed or DEFAULT_BED
    xs, ys = zip(*poly)
    origin = plate_origin(p.plate, max(1, len(pkg.settings["plates"])), max(xs) - min(xs), max(ys) - min(ys))
    scale = 3
    img = Image.new("RGB", (int((max(xs) - min(xs)) * scale), int((max(ys) - min(ys)) * scale)), (40, 40, 48))
    draw = ImageDraw.Draw(img)
    for it in pkg.items():
        color = tuple(int(c) for c in np.random.default_rng(it.index).integers(90, 255, 3))
        for v, t in it.parts:
            px = (v[:, :2] - origin - (min(xs), min(ys))) * scale
            px[:, 1] = img.height - px[:, 1]
            for tri in px[t].tolist():
                draw.polygon([tuple(q) for q in tri], fill=color)
    return img


if __name__ == "__main__":
    import argparse

    def bed_size(text):
        try:
            w, h = (_number(v, "bed", strict=True) for v in text.lower().split("x"))
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected WxH in mm, e.g. 270x270, got {text!r}") from None
        return [(0, 0), (w, 0), (w, h), (0, h)]

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--plate", type=int, default=1)
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.0, help="mm kept free along the bed edge")
    ap.add_argument("--step", type=float, help="rotation step in degrees, 0 keeps orientation (default 30)")
    ap.add_argument("--res", type=float, help="grid size in mm (default 0.5)")
    ap.add_argument("--fill", action="store_true", help="after arranging, add copies until the plate is full")
    ap.add_argument("--copies", type=int, default=MAX_COPIES, help=f"with --fill: most copies to add (1 to {MAX_COPIES})")
    ap.add_argument("--auto", action="store_true", help="plugin presets: 1 deg steps on a 0.5 mm grid; if parts are left over, one retry on a 0.25 mm grid with 15 deg steps")
    ap.add_argument("--bed", type=bed_size, help="WxH in mm when the 3MF has no printer settings, e.g. 270x270")
    ap.add_argument("--preview", type=Path, help="write a top-down PNG of the result")
    a = ap.parse_args()
    if a.auto and (a.step is not None or a.res is not None):
        ap.error("--auto sets the rotation step and grid itself: leave out --step and --res")
    bed = a.bed
    params = Params(a.plate, a.spacing, 30.0 if a.step is None else a.step, 0.5 if a.res is None else a.res)
    if a.auto:
        params = Params(a.plate, a.spacing, **AUTO)
    params = replace(params, fill=a.fill, copies=a.copies, margin=a.margin)
    print(json.dumps(arrange_3mf(a.src, a.dst, params, bed=bed,
                                 progress=lambda i, n, m: print(f"[{i}/{n}] {m}", file=sys.stderr)), indent=2))
    if a.preview:
        _preview(a.dst, a.preview, params, bed)
