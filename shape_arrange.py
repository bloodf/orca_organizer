# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3", "pillow>=11,<14"]
#
# [tool.orcaslicer.plugin]
# name = "Shape-Aware Arrange"
# type = "script"
# description = "Arranges a plate using each object's real footprint, not its bounding box or convex hull. Irregular and concave parts interlock to fit more on the plate, or fill the whole plate with copies. Just set the spacing."
# author = "Heitor Ramon"
# version = "0.20.0"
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
    """Import numpy and Pillow into this module; never raises. When OrcaSlicer's install of them failed (offline,
    pip error) the plugin still loads, Arrange and Fill are refused and the page says why (see requirements()).
    Returns {id: version str, or the import error}. Call through _deps()."""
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
VERSION = "0.20.0"  # the metadata block's version; tests keep the two equal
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
    """Progress message that also says, in structured form, which phase it is. It is still the same
    string for the CLI and for any caller that prints it; the panel reads `code` and `subject`
    instead of parsing the wording. `counted` is False when `n` is not a stable total."""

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


def _publish(tmp, out):
    """A same-filesystem link creates the name atomically or fails without overwriting."""
    try:
        os.link(tmp, out)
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
    """ET.fromstring, with every namespace prefix the document uses but never declares bound to a placeholder.
    OrcaSlicer writes <slic3rpe:text> and <slic3rpe:shape> (text and SVG parts) into model_settings.config without
    declaring slic3rpe, which expat refuses as "unbound prefix"; this reader never looks at those elements."""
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
    """Square L-mode image of `tris` (coords relative to the part center) with the center
    at the exact image middle, sized so any rotation about it stays inside. The half size is
    a multiple of `k`, so the center sits on a corner of the k x k pooled cells.

    Every pixel whose center is within sqrt(2) of the part is set, so a NEAREST rotation of the
    image still covers the rotated part: a part point x lies in an output pixel whose center is
    within sqrt(2)/2 of x; rotated back that center is within sqrt(2)/2 of the part point, and
    NEAREST samples the source pixel whose center is within 0.5 per axis (sqrt(2)/2) of it. PIL
    fills pixel i over [i, i+1) but samples its scanlines so that centers up to about 0.45 px
    (along y) inside a polygon can stay unset (measured). So each triangle is filled and each
    edge is swept by SLOP: the sqrt(2) disc widened by 0.5 along y, each with 0.05 to spare."""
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


def _bed_grid(poly, excludes, res, obstacles=()):
    """Blocked-cell grid of the plate. `obstacles` are (K,3,2) plate-local triangles that stay put."""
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
    return origin, _dilate(blocked, 1)[1:-1, 1:-1]  # +1 cell margin against raster slop


# ---------------------------------------------------------------- nesting

def _hits(occ_f, occ_shape, kernel: np.ndarray) -> np.ndarray:
    """True where the kernel, top-left at [y, x], overlaps an occupied cell. Kernel must fit."""
    ny, nx = occ_shape
    kh, kw = kernel.shape
    kf = np.fft.rfft2(kernel.astype(np.float32), s=occ_shape)
    return np.fft.irfft2(occ_f * np.conj(kf), s=occ_shape)[: ny - kh + 1, : nx - kw + 1] >= 0.5


def _best_position(occ_f, occ_shape, kernel: np.ndarray, bbox, holes_f=None, again=None):
    """Free top-left (x, y) of `kernel` that keeps the layout's bounding box smallest, ties to
    the lowest x + y. `holes_f` (rfft2 of free cells enclosed by placed parts): among the
    positions with that same smallest box, the one with most of the kernel inside such holes
    wins first, so small parts still go into rings and frames. `again` (the _forbidden offsets of
    this shape, when an identical part comes next): then the spot that rules out the fewest
    in-hole spots for that part, so two can share a hole. Remaining ties: lowest x + y."""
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
    """Add copies round-robin, one object at a time, until no object fits anywhere.

    An object drops out of the rotation once a copy no longer fits; smaller
    objects keep filling the gaps left by bigger ones. `pattern` =
    (lead item, its center, [(shape, x, y)] spots, fits): on the lead object's
    turns the next free spot of its repeating pattern is used before searching.
    """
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
    """Try every angle on a 2x coarser grid (~4x cheaper), keep the best few.

    The current rotation is always kept. If nothing fits coarsely (the coarse grid is
    pessimistic), every angle is tried at full precision: a part that fits only in a narrow
    slot at one odd angle must not be declared "did not fit" by a 15-degree subset.
    """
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
    """Alternative to the greedy pass: tile copies of the largest group of identical parts
    in a repeating pattern, then place everything else greedily into the gaps.

    Identical = same _footprint_key. Returns
    (placed, failed, copies, bbox) like the greedy pass, or None.
    """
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
    """Keep at most two permitted axis grids as finalists, then fill their gaps normally.

    The densest lattice can drift across the bed and spoil a remaining row. An axis grid
    need not have the smallest cell area to win after residual filling. Pitches and every
    spot use the existing conservative collision masks; this never relaxes spacing.
    """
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
    """Best repeating patterns of one shape on the bed, each [(shape, x, y)] nearest the origin first:
    the fine-pixel one when it counts more copies, then the best on cells; [] when none fits.

    `twins` maps id(shape) to its half-turn twin; then patterns of pairs (shape + twin, nested)
    compete too, scored per part. A pair pattern wins only with more parts, or the same parts
    in a strictly smaller cell per part."""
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
    """Densest repeating pattern of `s`, with the pitch between copies measured on pixels up to
    LATTICE_FINE times smaller than a cell instead of on cells. On cells each copy's outline is
    rounded out to whole cells (about one cell more per pitch, see _shapes): over a plate of small
    parts that adds up to a whole row or column (24 mm discs on a 220 mm bed: 8 rows instead of 9).
    Each copy still goes on the cell grid, as the shape pooled at its fine offset (_phase), so it is
    stamped, and checked against the bed, obstacles and other parts, like any other part. Every
    direction is counted, not only the densest few: on a bounded bed the pattern square to its edges
    often fits more than one a hair denser on paper. Returns ((count, -area in cells), spots)."""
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
    """Nested pairs of `a` and its twin `b`, as one Shape each: [(motif, a's kernel corner, b's)].

    Candidate offsets of b are the free offsets next to the forbidden ones (the raster no-fit
    boundary): the PAIR_TOP with the smallest pair box and the PAIR_TOP whose spacing halos
    overlap most."""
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
    """Densest valid lattice bases ((dy, dx), (dy, dx), cell area) for copies of one shape.

    v1 is the nearest free offset in each of LATTICE_DIRS directions. v2 is the free offset,
    clear of the whole row of copies along v1, that gives the smallest cell area.
    """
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
    """Compute the arrangement without writing.

    Returns (package, ({item index: transform}, [(object id, transform)] copies to add), report).
    The package stays open for writing; it is closed if planning fails. `progress(i, n, msg)`
    is also the cancellation point: whatever it raises aborts the plan.
    """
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
        grid_origin, blocked = _bed_grid(poly, excludes, q.res, obstacles)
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
# Third-party notices for the code and font bundled in PANEL_HTML (Vue, PrimeVue, PrimeUIX, Lucide icons,
# Manrope font). They ship inside this file because the page does.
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
# ---- PrimeUIX (@orca-plugins/ui-foundation/licenses/PrimeUIX.txt)
# # PrimeUI License
#
# License: https://primeui.dev/licenses
#
# This package is part of **PrimeUI**, a family of commercial UI libraries by PrimeTek Informatics.
#
# ## How PrimeUI May Be Used
#
# PrimeUI may be used under one of two licenses. You choose the one that applies to you based on eligibility.
#
# ### Community License (Free)
#
# Free for organizations that meet all of the following criteria:
#
# - Less than $1,000,000 USD in annual gross revenue
# - Fewer than 5 developers
# - Fewer than 10 employees
# - Less than $3,000,000 USD in venture capital or outside funding
#
# Individuals, students, non-profits, and non-commercial open source projects also qualify.
#
# The Community License provides full access to the core libraries and supports up to 4 developers. It requires annual renewal by confirming continued eligibility.
#
# ### Commercial License (Paid)
#
# For organizations that do not qualify for the Community License.
#
# Licensed per developer, perpetual, with one year of updates included. Renewal is optional and extends access to new versions. The Commercial Suite also includes PrimeBlocks, Theme Designer, all PrimeUI Pro components, and Premium Support.
#
# ## License Key
#
# A valid license key is required to use this software. License verification is performed offline, with no telemetry and no remote connection. A missing, invalid, or expired key may cause the software to display a license notice.
#
# ## Full Terms
#
# The complete license terms, eligibility details, and renewal information are available at:
#
# - Community License: <https://primeui.dev/licenses/community>
# - Commercial License: <https://primeui.dev/licenses/commercial>
#
# ## Restrictions
#
# This software is distributed as a compiled package. You may not reverse-engineer, decompile, or extract its source code, redistribute it as a component library or development tool, or remove its license mechanisms. Redistributing the software so that third parties can develop with it requires a separate OEM License. See the full terms for details.
#
# ---
#
# © 2026 PrimeTek Informatics. All rights reserved.
# ---- PrimeVue (@orca-plugins/ui-foundation/licenses/PrimeVue.txt)
# # PrimeUI License
#
# License: https://primeui.dev/licenses
#
# This package is part of **PrimeUI**, a family of commercial UI libraries by PrimeTek Informatics.
#
# ## How PrimeUI May Be Used
#
# PrimeUI may be used under one of two licenses. You choose the one that applies to you based on eligibility.
#
# ### Community License (Free)
#
# Free for organizations that meet all of the following criteria:
#
# - Less than $1,000,000 USD in annual gross revenue
# - Fewer than 5 developers
# - Fewer than 10 employees
# - Less than $3,000,000 USD in venture capital or outside funding
#
# Individuals, students, non-profits, and non-commercial open source projects also qualify.
#
# The Community License provides full access to the core libraries and supports up to 4 developers. It requires annual renewal by confirming continued eligibility.
#
# ### Commercial License (Paid)
#
# For organizations that do not qualify for the Community License.
#
# Licensed per developer, perpetual, with one year of updates included. Renewal is optional and extends access to new versions. The Commercial Suite also includes PrimeBlocks, Theme Designer, all PrimeUI Pro components, and Premium Support.
#
# ## License Key
#
# A valid license key is required to use this software. License verification is performed offline, with no telemetry and no remote connection. A missing, invalid, or expired key may cause the software to display a license notice.
#
# ## Full Terms
#
# The complete license terms, eligibility details, and renewal information are available at:
#
# - Community License: https://primeui.dev/licenses/community
# - Commercial License: https://primeui.dev/licenses/commercial
#
# ## Restrictions
#
# This software is distributed as a compiled package. You may not reverse-engineer, decompile, or extract its source code, redistribute it as a component library or development tool, or remove its license mechanisms. Redistributing the software so that third parties can develop with it requires a separate OEM License. See the full terms for details.
#
# ---
#
# © 2026 PrimeTek Informatics. All rights reserved.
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
PANEL_HTML_SHA256 = "28c4fe5e9f4ff467c84fed034ead70bba87527e32bb0dff6966d9a68dfe43944"
PANEL_HTML = (
    "<!doctype html>\n"
    "<html lang=\"en\">\n"
    "<head>\n"
    "<meta charset=\"utf-8\">\n"
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
    "<title>Organizer</title>\n"
    "  <script type=\"module\" crossorigin>function e(e){let t=Object.create(null);for(let n of e.split(`,`))t[n]=1;return e=>e in t}var t={},n=[],r=()=>{},i=()=>!1,a=e=>e.charCodeAt(0)===111&&e.charCodeAt(1)===110&&(e.charCodeAt(2)>122||e.charCodeAt(2)<97),o=e=>e.startsWith(`onUpdate:`),s=Object.assign,c=(e,t)=>{let n=e.indexOf(t);n>-1&&e.splice(n,1)},l=Object.prototype.hasOwnProperty,u=(e,t)=>l.call(e,t),d=Array.isArray,f=e=>x(e)===`[object Map]`,p=e=>x(e)===`[object Set]`,m=e=>x(e)===`[object Date]`,h=e=>typeof e==`function`,g=e=>typeof e==`string`,_=e=>typeof e==`symbol`,v=e=>typeof e==`object`&&!!e,y=e=>(v(e)||h(e))&&h(e.then)&&h(e.catch),b=Object.prototype.toString,x=e=>b.call(e),S=e=>x(e).slice(8,-1),C=e=>x(e)===`[object Object]`,w=e=>g(e)&&e!==`NaN`&&e[0]!==`-`&&``+parseInt(e,10)===e,ee=e(`,key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted`),te=1e4,ne=e=>{let t=Object.create(null),n=0;return(r=>{let i=t[r];return i===void 0?(++n>te&&(t=Object.create(null),n=1),t[r]=e(r)):i})},re=/-\\w/g,T=ne(e=>e.replace(re,e=>e.slice(1).toUpperCase())),ie=/\\B([A-Z])/g,ae=ne(e=>e.replace(ie,`-$1`).toLowerCase()),oe=ne(e=>e.charAt(0).toUpperCase()+e.slice(1)),se=ne(e=>e?`on${oe(e)}`:``),E=(e,t)=>!Object.is(e,t),D=(e,...t)=>{for(let n=0;n<e.length;n++)e[n](...t)},ce=(e,t,n,r=!1)=>{Object.defineProperty(e,t,{configurable:!0,enumerable:!1,writable:r,value:n})},le=e=>{let t=parseFloat(e);return isNaN(t)?e:t},ue=e=>{let t=g(e)?Number(e):NaN;return isNaN(t)?e:t},de,fe=()=>de||=typeof globalThis<`u`?globalThis:typeof self<`u`?self:typeof window<`u`?window:typeof global<`u`?global:{};function pe(e){if(d(e)){let t={};for(let n=0;n<e.length;n++){let r=e[n],i=g(r)?_e(r):pe(r);if(i)for(let e in i)t[e]=i[e]}return t}if(g(e)||v(e))return e}var me=/;(?![^(]*\\))/g,he=/:([^]+)/,ge=/\"(?:[^\"\\\\]|\\\\[^])*\"|'(?:[^'\\\\]|\\\\[^])*'|\\\\[^]|\\/\\*[^]*?\\*\\//g;function _e(e){let t={};return e.replace(ge,e=>e.startsWith(`/*`)?``:e).split(me).forEach(e=>{if(e){let n=e.split(he);n.length>1&&(t[n[0].trim()]=n[1].trim())}}),t}function ve(e){let t=``;if(g(e))t=e;else if(d(e))for(let n=0;n<e.length;n++){let r=ve(e[n]);r&&(t+=r+` `)}else if(v(e))for(let n in e)e[n]&&(t+=n+` `);return t.trim()}function ye(e){if(!e)return null;let{class:t,style:n}=e;return t&&!g(t)&&(e.class=ve(t)),n&&(e.style=pe(n)),e}var be=`itemscope,allowfullscreen,disablepictureinpicture,disableremoteplayback,formnovalidate,ismap,nomodule,novalidate,playsinline,readonly`,xe=e(be);be+``;function Se(e){return!!e||e===``}function Ce(e,t,n){if(e.length!==t.length)return!1;let r=!0;for(let i=0;r&&i<e.length;i++)r=De(e[i],t[i],n);return r}function we(e,t,n){if(e.size!==t.size)return!1;let r=Array.from(t),i=new Uint8Array(r.length);for(let t of e){let e=-1;for(let a=0;a<r.length;a++)if(!i[a]&&De(t,r[a],n)){e=a;break}if(e<0)return!1;i[e]=1}return!0}function Te(e,t,n){let r=f(e),i=f(t);if(r||i||(r=p(e),i=p(t),r||i))return r&&i?we(e,t,n):!1;if(Object.keys(e).length!==Object.keys(t).length)return!1;for(let r in e){let i=u(e,r),a=u(t,r);if(i&&!a||!i&&a||!De(e[r],t[r],n))return!1}return Oe(e)===Oe(t)}function Ee(e,t,n,r){n||=[new Map,new Map];let[i,a]=n;if(i.has(e)||a.has(t))return i.get(e)===t&&a.get(t)===e;i.set(e,t),a.set(t,e);let o=r(e,t,n);return i.delete(e),a.delete(t),o}function De(e,t,n){if(e===t)return!0;let r=m(e),i=m(t);return r||i?r&&i?e.getTime()===t.getTime():!1:(r=_(e),i=_(t),r||i?e===t:(r=d(e),i=d(t),r||i?r&&i?Ee(e,t,n,Ce):!1:(r=v(e),i=v(t),r||i?!r||!i?!1:Ee(e,t,n,Te):String(e)===String(t))))}function Oe(e){return Object.getPrototypeOf(e)===null&&e[Symbol.toPrimitive]==null&&typeof e.toString!=`function`&&typeof e.valueOf!=`function`?x(e):String(e)}var ke=e=>!!(e&&e.__v_isRef===!0),O=e=>g(e)?e:e==null?``:d(e)||v(e)&&(e.toString===b||!h(e.toString))?ke(e)?O(e.value):JSON.stringify(e,Ae,2):String(e),Ae=(e,t)=>ke(t)?Ae(e,t.value):f(t)?{[`Map(${t.size})`]:[...t.entries()].reduce((e,[t,n],r)=>(e[je(t,r)+` =>`]=n,e),{})}:p(t)?{[`Set(${t.size})`]:[...t.values()].map(e=>je(e))}:_(t)?je(t):v(t)&&!d(t)&&!C(t)?String(t):t,je=(e,t=``)=>_(e)?`Symbol(${e.description??t})`:e,Me,Ne=class{constructor(e=!1){this.detached=e,this._active=!0,this._on=0,this.effects=[],this.cleanups=[],this._isPaused=!1,this._warnOnRun=!0,this.__v_skip=!0,!e&&Me&&(Me.active?(this.parent=Me,this.index=(Me.scopes||(Me.scopes=[])).push(this)-1):(this._active=!1,this._warnOnRun=!1))}get active(){return this._active}pause(){if(this._active){this._isPaused=!0;let e,t;if(this.scopes){let n=this.scopes.slice();for(e=0,t=n.length;e<t;e++)n[e].pause()}for(e=0,t=this.effects.length;e<t;e++)this.effects[e].pause()}}resume(){if(this._active&&this._isPaused){this._isPaused=!1;let e,t;if(this.scopes){let n=this.scopes.slice();for(e=0,t=n.length;e<t;e++)n[e].resume()}let n=this.effects.slice();for(e=0,t=n.length;e<t;e++)n[e].resume()}}run(e){if(this._active){let t=Me;try{return Me=this,e()}finally{Me=t}}}on(){++this._on===1&&(this.prevScope=Me,Me=this)}off(){if(this._on>0&&--this._on===0){if(Me===this)Me=this.prevScope;else{let e=Me;for(;e;){if(e.prevScope===this){e.prevScope=this.prevScope;break}e=e.prevScope}}this.prevScope=void 0}}stop(e){if(this._active){this._active=!1;let t,n;for(t=0,n=this.effects.length;t<n;t++)this.effects[t].stop();for(this.effects.length=0,t=0,n=this.cleanups.length;t<n;t++)this.cleanups[t]();if(this.cleanups.length=0,this.scopes){let e=this.scopes.slice();for(t=0,n=e.length;t<n;t++)e[t].stop(!0);this.scopes.length=0}if(!this.detached&&this.parent&&!e){let e=this.parent.scopes.pop();e&&e!==this&&(this.parent.scopes[this.index]=e,e.index=this.index)}this.parent=void 0}}};function Pe(){return Me}function Fe(e,t=!1){Me&&(Me.active?Me.cleanups.push(e):e())}var k,Ie=new WeakSet,Le=class{constructor(e){this.fn=e,this.deps=void 0,this.depsTail=void 0,this.flags=5,this.next=void 0,this.cleanup=void 0,this.scheduler=void 0,Me&&(Me.active?Me.effects.push(this):this.flags&=-2)}pause(){this.flags|=64}resume(){this.flags&64&&(this.flags&=-65,Ie.has(this)&&(Ie.delete(this),this.trigger()))}notify(){this.flags&2&&!(this.flags&32)||this.flags&8||Ve(this)}run(){if(!(this.flags&1))return this.fn();this.flags|=2,et(this),We(this);let e=k,t=Xe;k=this,Xe=!0;try{return this.fn()}finally{Ge(this),k=e,Xe=t,this.flags&=-3}}stop(){if(this.flags&1){for(let e=this.deps;e;e=e.nextDep)Je(e);this.deps=this.depsTail=void 0,et(this),this.onStop&&this.onStop(),this.flags&=-2}}trigger(){this.flags&64?Ie.add(this):this.scheduler?this.scheduler():this.runIfDirty()}runIfDirty(){Ke(this)&&this.run()}get dirty(){return Ke(this)}},Re=0,ze,Be;function Ve(e,t=!1){e.flags|=8,t?(e.next=Be,Be=e):(e.next=ze,ze=e)}function He(){Re++}function Ue(){if(--Re>0)return;if(Be){let e=Be;for(Be=void 0;e;){let t=e.next;e.next=void 0,e.flags&=-9,e=t}}let e;for(;ze;){let t=ze;for(ze=void 0;t;){let n=t.next;if(t.next=void 0,t.flags&=-9,t.flags&1)try{t.trigger()}catch(t){e||=t}t=n}}if(e)throw e}function We(e){for(let t=e.deps;t;t=t.nextDep)t.version=-1,t.prevActiveLink=t.dep.activeLink,t.dep.activeLink=t}function Ge(e){let t,n=e.depsTail,r=n;for(;r;){let e=r.prevDep;r.version===-1?(r===n&&(n=e),Je(r),Ye(r)):t=r,r.dep.activeLink=r.prevActiveLink,r.prevActiveLink=void 0,r=e}e.deps=t,e.depsTail=n}function Ke(e){for(let t=e.deps;t;t=t.nextDep)if(t.dep.version!==t.version||t.dep.computed&&(qe(t.dep.computed)||t.dep.version!==t.version))return!0;return!!e._dirty}function qe(e){if(e.flags&4&&!(e.flags&16)||(e.flags&=-17,e.globalVersion===tt)||(e.globalVersion=tt,!e.isSSR&&e.flags&128&&(!e.deps&&!e._dirty||!Ke(e))))return;e.flags|=2;let t=e.dep,n=k,r=Xe;k=e,Xe=!0;try{We(e);let n=e.fn(e._value);(t.version===0||E(n,e._value))&&(e.flags|=128,e._value=n,t.version++)}catch(e){throw t.version++,e}finally{k=n,Xe=r,Ge(e),e.flags&=-3}}function Je(e,t=!1){let{dep:n,prevSub:r,nextSub:i}=e;if(r&&(r.nextSub=i,e.prevSub=void 0),i&&(i.prevSub=r,e.nextSub=void 0),n.subs===e&&(n.subs=r,!r&&n.computed)){n.computed.flags&=-5;for(let e=n.computed.deps;e;e=e.nextDep)Je(e,!0)}!t&&!--n.sc&&n.map&&n.map.delete(n.key)}function Ye(e){let{prevDep:t,nextDep:n}=e;t&&(t.nextDep=n,e.prevDep=void 0),n&&(n.prevDep=t,e.nextDep=void 0)}var Xe=!0,Ze=[];function Qe(){Ze.push(Xe),Xe=!1}function $e(){let e=Ze.pop();Xe=e===void 0||e}function et(e){let{cleanup:t}=e;if(e.cleanup=void 0,t){let e=k;k=void 0;try{t()}finally{k=e}}}var tt=0,nt=class{constructor(e,t){this.sub=e,this.dep=t,this.version=t.version,this.nextDep=this.prevDep=this.nextSub=this.prevSub=this.prevActiveLink=void 0}},rt=class{constructor(e){this.computed=e,this.version=0,this.activeLink=void 0,this.subs=void 0,this.map=void 0,this.key=void 0,this.sc=0,this.__v_skip=!0}track(e){if(!k||!Xe||k===this.computed)return;let t=this.activeLink;if(t===void 0||t.sub!==k)t=this.activeLink=new nt(k,this),k.deps?(t.prevDep=k.depsTail,k.depsTail.nextDep=t,k.depsTail=t):k.deps=k.depsTail=t,it(t);else if(t.version===-1&&(t.version=this.version,t.nextDep)){let e=t.nextDep;e.prevDep=t.prevDep,t.prevDep&&(t.prevDep.nextDep=e),t.prevDep=k.depsTail,t.nextDep=void 0,k.depsTail.nextDep=t,k.depsTail=t,k.deps===t&&(k.deps=e)}return t}trigger(e){this.version++,tt++,this.notify(e)}notify(e){He();try{for(let e=this.subs;e;e=e.prevSub)e.sub.notify()&&e.sub.dep.notify()}finally{Ue()}}};function it(e){if(e.dep.sc++,e.sub.flags&4){let t=e.dep.computed;if(t&&!e.dep.subs){t.flags|=20;for(let e=t.deps;e;e=e.nextDep)it(e)}let n=e.dep.subs;n!==e&&(e.prevSub=n,n&&(n.nextSub=e)),e.dep.subs=e}}var at=new WeakMap,ot=Symbol(``),st=Symbol(``),ct=Symbol(``);function lt(e,t,n){if(Xe&&k){let t=at.get(e);t||at.set(e,t=new Map);let r=t.get(n);r||(t.set(n,r=new rt),r.map=t,r.key=n),r.track()}}function ut(e,t,n,r,i,a){let o=at.get(e);if(!o){tt++;return}let s=e=>{e&&e.trigger()};if(He(),t===`clear`)o.forEach(s);else{let i=d(e),a=i&&w(n);if(i&&n===`length`){let e=Number(r);o.forEach((t,n)=>{(n===`length`||n===ct||!_(n)&&n>=e)&&s(t)})}else switch((n!==void 0||o.has(void 0))&&s(o.get(n)),a&&s(o.get(ct)),t){case`add`:i?a&&s(o.get(`length`)):(s(o.get(ot)),f(e)&&s(o.get(st)));break;case`delete`:i||(s(o.get(ot)),f(e)&&s(o.get(st)));break;case`set`:f(e)&&s(o.get(ot))}}Ue()}function dt(e){let t=A(e);return t===e||(lt(t,`iterate`,ct),Qt(e))?t:Zt(e)?Xt(e)?t.map(e=>nn(tn(e))):t.map(nn):t.map(tn)}function ft(e){return lt(e=A(e),`iterate`,ct),e}var pt=e=>nn(tn(e));function mt(e){return Zt(e)?Xt(e)?pt:nn:tn}var ht={__proto__:null,[Symbol.iterator](){return gt(this,Symbol.iterator,mt(this))},concat(...e){return dt(this).concat(...e.map(e=>d(e)?dt(e):e))},entries(){let e=mt(this);return gt(this,`entries`,t=>(t[1]=e(t[1]),t))},every(e,t){return yt(this,`every`,e,t,void 0,arguments)},filter(e,t){return yt(this,`filter`,e,t,e=>e.map(mt(this)),arguments)},find(e,t){return yt(this,`find`,e,t,e=>mt(this)(e),arguments)},findIndex(e,t){return yt(this,`findIndex`,e,t,void 0,arguments)},findLast(e,t){return yt(this,`findLast`,e,t,e=>mt(this)(e),arguments)},findLastIndex(e,t){return yt(this,`findLastIndex`,e,t,void 0,arguments)},forEach(e,t){return yt(this,`forEach`,e,t,void 0,arguments)},includes(...e){return xt(this,`includes`,e)},indexOf(...e){return xt(this,`indexOf`,e)},join(e){return dt(this).join(e)},lastIndexOf(...e){return xt(this,`lastIndexOf`,e)},map(e,t){return yt(this,`map`,e,t,void 0,arguments)},pop(){return St(this,`pop`)},push(...e){return St(this,`push`,e)},reduce(e,...t){return bt(this,`reduce`,e,t)},reduceRight(e,...t){return bt(this,`reduceRight`,e,t)},shift(){return St(this,`shift`)},some(e,t){return yt(this,`some`,e,t,void 0,arguments)},splice(...e){return St(this,`splice`,e)},toReversed(){return dt(this).toReversed()},toSorted(e){return dt(this).toSorted(e)},toSpliced(...e){return dt(this).toSpliced(...e)},unshift(...e){return St(this,`unshift`,e)},values(){return gt(this,`values`,mt(this))}};function gt(e,t,n){let r=ft(e),i=r[t],a=i.call(r);if(r!==e&&!Qt(e)){if(a[Symbol.toStringTag]===`Array Iterator`){let e=Object.create(Object.getPrototypeOf(a));return e.next=()=>_t(a.next(),n),i!==vt[t]&&Object.defineProperties(e,{return:{get(){let e=a.return;return typeof e==`function`?e.bind(a):e}},throw:{get(){let e=a.throw;return typeof e==`function`?e.bind(a):e}}}),e}a._next=a.next,a.next=()=>_t(a._next(),n)}return a}function _t(e,t){return e.done||(e.value=t(e.value)),e}var vt=Array.prototype;function yt(e,t,n,r,i,a){let o=ft(e),s=o!==e&&!Qt(e),c=o[t];if(c!==vt[t]){let t=c.apply(e,a);return s?tn(t):t}let l=n;if(o!==e){if(s){let t=mt(e);l=function(r,i){return n.call(this,t(r),i,e)}}else n.length>2&&(l=function(t,r){return n.call(this,t,r,e)})}let u=c.call(o,l,r);return s&&i?i(u):u}function bt(e,t,n,r){let i=ft(e),a=i!==e&&!Qt(e),o=n,s=!1;if(i!==e){if(a){let t=mt(e);s=r.length===0,o=function(r,i,a){return s&&(s=!1,r=t(r)),n.call(this,r,t(i),a,e)}}else n.length>3&&(o=function(t,r,i){return n.call(this,t,r,i,e)})}let c=i[t](o,...r);return s?mt(e)(c):c}function xt(e,t,n){let r=A(e);lt(r,`iterate`,ct);let i=r[t](...n);return(i===-1||i===!1)&&$t(n[0])?(n[0]=A(n[0]),r[t](...n)):i}function St(e,t,n=[]){Qe(),He();let r=A(e)[t].apply(e,n);return Ue(),$e(),r}var Ct=e(`__proto__,__v_isRef,__isVue`),wt=new Set(Object.getOwnPropertyNames(Symbol).filter(e=>e!==`arguments`&&e!==`caller`).map(e=>Symbol[e]).filter(_));function Tt(e){_(e)||(e=String(e));let t=A(this);return lt(t,`has`,e),t.hasOwnProperty(e)}var Et=class{constructor(e=!1,t=!1){this._isReadonly=e,this._isShallow=t}get(e,t,n){if(t===`__v_skip`)return e.__v_skip;let r=this._isReadonly,i=this._isShallow;if(t===`__v_isReactive`)return!r;if(t===`__v_isReadonly`)return r;if(t===`__v_isShallow`)return i;if(t===`__v_raw`)return n===(r?i?Wt:Ut:i?Ht:Vt).get(e)||Object.getPrototypeOf(e)===Object.getPrototypeOf(n)?e:void 0;let a=d(e);if(!r){let e;if(a&&(e=ht[t]))return e;if(t===`hasOwnProperty`)return Tt}let o=Reflect.get(e,t,rn(e)?e:n);if((_(t)?wt.has(t):Ct(t))||(r||lt(e,`get`,t),i))return o;if(rn(o)){let e=a&&w(t)?o:o.value;return r&&v(e)?Jt(e):e}return v(o)?r?Jt(o):Kt(o):o}},Dt=class extends Et{constructor(e=!1){super(!1,e)}set(e,t,n,r){let i=e[t],a=d(e)&&w(t);if(!this._isShallow){let e=Zt(i);if(!Qt(n)&&!Zt(n)&&(i=A(i),n=A(n)),!a&&rn(i)&&!rn(n))return e||(i.value=n),!0}let o=a?Number(t)<e.length:u(e,t),s=Reflect.set(e,t,n,rn(e)?e:r);return e===A(r)&&s&&(o?E(n,i)&&ut(e,`set`,t,n,i):ut(e,`add`,t,n)),s}deleteProperty(e,t){let n=u(e,t),r=e[t],i=Reflect.deleteProperty(e,t);return i&&n&&ut(e,`delete`,t,void 0,r),i}has(e,t){let n=Reflect.has(e,t);return _(t)&&wt.has(t)||lt(e,`has`,t),n}ownKeys(e){return lt(e,`iterate`,d(e)?`length`:ot),Reflect.ownKeys(e)}},Ot=class extends Et{constructor(e=!1){super(!0,e)}set(e,t){return!0}deleteProperty(e,t){return!0}},kt=new Dt,At=new Ot,jt=new Dt(!0),Mt=e=>e,Nt=e=>Reflect.getPrototypeOf(e);function Pt(e,t,n){return function(...r){let i=this.__v_raw,a=A(i),o=f(a),c=e===`entries`||e===Symbol.iterator&&o,l=e===`keys`&&o,u=i[e](...r),d=n?Mt:t?nn:tn;return!t&&lt(a,`iterate`,l?st:ot),s(Object.create(u),{next(){let{value:e,done:t}=u.next();return t?{value:e,done:t}:{value:c?[d(e[0]),d(e[1])]:d(e),done:t}}})}}function Ft(e){return function(...t){return e===`delete`?!1:e===`clear`?void 0:this}}function It(e,t){let n={get(n){let r=this.__v_raw,i=A(r),a=A(n);e||(E(n,a)&&lt(i,`get`,n),lt(i,`get`,a));let{has:o}=Nt(i),s=t?Mt:e?nn:tn;if(o.call(i,n))return s(r.get(n));if(o.call(i,a))return s(r.get(a));r!==i&&r.get(n)},get size(){let t=this.__v_raw;return!e&&lt(A(t),`iterate`,ot),t.size},has(t){let n=this.__v_raw,r=A(n),i=A(t);return e||(E(t,i)&&lt(r,`has`,t),lt(r,`has`,i)),t===i?n.has(t):n.has(t)||n.has(i)},forEach(n,r){let i=this,a=i.__v_raw,o=A(a),s=t?Mt:e?nn:tn;return!e&&lt(o,`iterate`,ot),a.forEach((e,t)=>n.call(r,s(e),s(t),i))}};return s(n,e?{add:Ft(`add`),set:Ft(`set`),delete:Ft(`delete`),clear:Ft(`clear`)}:{add(e){let n=A(this),r=Nt(n),i=A(e),a=!t&&!Qt(e)&&!Zt(e)?i:e;return r.has.call(n,a)||E(e,a)&&r.has.call(n,e)||E(i,a)&&r.has.call(n,i)||(n.add(a),ut(n,`add`,a,a)),this},set(e,n){t||Qt(n)||Zt(n)||(n=A(n));let r=A(this),{has:i,get:a}=Nt(r),o=i.call(r,e);o||=(e=A(e),i.call(r,e));let s=a.call(r,e);return r.set(e,n),o?E(n,s)&&ut(r,`set`,e,n,s):ut(r,`add`,e,n),this},delete(e){let t=A(this),{has:n,get:r}=Nt(t),i=n.call(t,e);i||=(e=A(e),n.call(t,e));let a=r?r.call(t,e):void 0,o=t.delete(e);return i&&ut(t,`delete`,e,void 0,a),o},clear(){let e=A(this),t=e.size!==0,n=e.clear();return t&&ut(e,`clear`,void 0,void 0,void 0),n}}),[`keys`,`values`,`entries`,Symbol.iterator].forEach(r=>{n[r]=Pt(r,e,t)}),n}function Lt(e,t){let n=It(e,t);return(r,i,a)=>i===`__v_isReactive`?!e:i===`__v_isReadonly`?e:i===`__v_isShallow`?t:i===`__v_raw`?r:Reflect.get(u(n,i)&&i in r?n:r,i,a)}var Rt={get:Lt(!1,!1)},zt={get:Lt(!1,!0)},Bt={get:Lt(!0,!1)},Vt=new WeakMap,Ht=new WeakMap,Ut=new WeakMap,Wt=new WeakMap;function Gt(e){switch(e){case`Object`:case`Array`:return 1;case`Map`:case`Set`:case`WeakMap`:case`WeakSet`:return 2;default:return 0}}function Kt(e){return Zt(e)?e:Yt(e,!1,kt,Rt,Vt)}function qt(e){return Yt(e,!1,jt,zt,Ht)}function Jt(e){return Yt(e,!0,At,Bt,Ut)}function Yt(e,t,n,r,i){if(!v(e)||e.__v_raw&&!(t&&e.__v_isReactive)||e.__v_skip||!Object.isExtensible(e))return e;let a=i.get(e);if(a)return a;let o=Gt(S(e));if(o===0)return e;let s=new Proxy(e,o===2?r:n);return i.set(e,s),s}function Xt(e){return Zt(e)?Xt(e.__v_raw):!!(e&&e.__v_isReactive)}function Zt(e){return!!(e&&e.__v_isReadonly)}function Qt(e){return!!(e&&e.__v_isShallow)}function $t(e){return e?!!e.__v_raw:!1}function A(e){let t=e&&e.__v_raw;return t?A(t):e}function en(e){return!u(e,`__v_skip`)&&Object.isExtensible(e)&&ce(e,`__v_skip`,!0),e}var tn=e=>v(e)?Kt(e):e,nn=e=>v(e)?Jt(e):e;function rn(e){return e?e.__v_isRef===!0:!1}function j(e){return an(e,!1)}function an(e,t){return rn(e)?e:new on(e,t)}var on=class{constructor(e,t){this.dep=new rt,this.__v_isRef=!0,this.__v_isShallow=!1,this._rawValue=t?e:A(e),this._value=t?e:tn(e),this.__v_isShallow=t}get value(){return this.dep.track(),this._value}set value(e){let t=this._rawValue,n=this.__v_isShallow||Qt(e)||Zt(e);e=n?e:A(e),E(e,t)&&(this._rawValue=e,this._value=n?e:tn(e),this.dep.trigger())}};function M(e){return rn(e)?e.value:e}var sn={get:(e,t,n)=>t===`__v_raw`?e:M(Reflect.get(e,t,n)),set:(e,t,n,r)=>{let i=e[t];return rn(i)&&!rn(n)?(i.value=n,!0):Reflect.set(e,t,n,r)}};function cn(e){return Xt(e)?e:new Proxy(e,sn)}var ln=class{constructor(e){this.__v_isRef=!0,this._value=void 0;let t=this.dep=new rt,{get:n,set:r}=e(t.track.bind(t),t.trigger.bind(t));this._get=n,this._set=r}get value(){return this._value=this._get()}set value(e){this._set(e)}};function un(e){return new ln(e)}var dn=class{constructor(e,t,n){this.fn=e,this.setter=t,this._value=void 0,this.dep=new rt(this),this.__v_isRef=!0,this.deps=void 0,this.depsTail=void 0,this.flags=16,this.globalVersion=tt-1,this.next=void 0,this.effect=this,this.__v_isReadonly=!t,this.isSSR=n}notify(){if(this.flags|=16,!(this.flags&8)&&k!==this)return Ve(this,!0),!0}get value(){let e=this.dep.track();return qe(this),e&&(e.version=this.dep.version),this._value}set value(e){this.setter&&this.setter(e)}};function fn(e,t,n=!1){let r,i;return h(e)?r=e:(r=e.get,i=e.set),new dn(r,i,n)}var pn={},mn=new WeakMap,hn=void 0;function gn(e,t=!1,n=hn){if(n){let t=mn.get(n);t||mn.set(n,t=[]),t.push(e)}}function _n(e,n,i=t){let{immediate:a,deep:o,once:s,scheduler:l,augmentJob:u,call:f,onStop:p}=i,m=e=>o?e:Qt(e)||o===!1||o===0?vn(e,1):vn(e),g,_,v,y,b=!1,x=!1;if(rn(e)?(_=()=>e.value,b=Qt(e)):Xt(e)?(_=()=>m(e),b=!0):d(e)?(x=!0,b=e.some(e=>Xt(e)||Qt(e)),_=()=>e.map(e=>{if(rn(e))return e.value;if(Xt(e))return m(e);if(h(e))return f?f(e,2):e()})):_=h(e)?n?f?()=>f(e,2):e:()=>{if(v){Qe();try{v()}finally{$e()}}let t=hn;hn=g;try{return f?f(e,3,[y]):e(y)}finally{hn=t}}:r,n&&o){let e=_,t=o===!0?1/0:o;_=()=>vn(e(),x?t+1:t)}let S=Pe(),C=()=>{g.stop(),S&&S.active&&c(S.effects,g)},w=!1;if(s&&n){let e=n;n=(...t)=>{w=!0;try{return e(...t)}finally{C()}}}let ee=x?Array(e.length).fill(pn):pn,te=e=>{if(!w&&g.flags&1&&(g.dirty||e)){if(n){let t=g.run();if(e||o||b||(x?t.some((e,t)=>E(e,ee[t])):E(t,ee))){let e=hn;Qe();try{v&&v(),hn=g;let e=[t,ee===pn?void 0:x&&ee[0]===pn?[]:ee,y];ee=t,f?f(n,3,e):n(...e)}finally{hn=e,$e()}}}else g.run()}};return u&&u(te),g=new Le(_),g.scheduler=l?()=>l(te,!1):te,y=e=>gn(e,!1,g),v=g.onStop=()=>{let e=mn.get(g);if(e){if(f)f(e,4);else for(let t of e)t();mn.delete(g)}},p&&(g.onStop=()=>{v(),p()}),n?a?te(!0):ee=g.run():l?l(te.bind(null,!0),!0):g.run(),C.pause=g.pause.bind(g),C.resume=g.resume.bind(g),C.stop=C,C}function vn(e,t=1/0,n){if(t<=0||!v(e)||e.__v_skip||(n||=new Map,(n.get(e)||0)>=t))return e;if(n.set(e,t),t--,rn(e))vn(e.value,t,n);else if(d(e)){if(Xt(e)&&!Zt(e)&&!Qt(e)){let r=A(e);lt(r,`iterate`,ct);for(let e=0;e<r.length;e++){let i=r[e];vn(rn(i)?i:tn(i),t,n)}}else for(let r=0;r<e.length;r++)vn(e[r],t,n)}else if(p(e)||f(e))e.forEach(e=>{vn(e,t,n)});else if(C(e)){for(let r in e)vn(e[r],t,n);let r=A(e);for(let i of Object.getOwnPropertySymbols(r))Object.prototype.propertyIsEnumerable.call(r,i)&&vn(e[i],t,n)}return e}function yn(e,t,n,r){try{return r?e(...r):e()}catch(e){xn(e,t,n)}}function bn(e,t,n,r){if(h(e)){let i=yn(e,t,n,r);return i&&y(i)&&i.catch(e=>{xn(e,t,n,void 0,!0)}),i}if(d(e)){let i=[];for(let a=0;a<e.length;a++)i.push(bn(e[a],t,n,r));return i}}function xn(e,n,r,i=!0,a=!1){let o=n?n.vnode:null,{errorHandler:s,throwUnhandledErrorInProduction:c}=n&&n.appContext.config||t;if(n){let t=n.parent,i=n.proxy,o=`https://vuejs.org/error-reference/#runtime-${r}`;for(;t;){let n=t.ec;if(n&&!t.isUnmounted&&(!a||t.scope.active)){for(let t=0;t<n.length;t++)if(n[t](e,i,o)===!1)return}t=t.parent}if(s){Qe(),yn(s,null,10,[e,i,o]),$e();return}}Sn(e,r,o,i,c)}function Sn(e,t,n,r=!0,i=!1){if(i)throw e;console.error(e)}var Cn=[],wn=-1,Tn=[],En=null,Dn=0,On=Promise.resolve(),kn=null;function An(e){let t=kn||On;return e?t.then(this?e.bind(this):e):t}function jn(e){let t=wn+1,n=Cn.length;for(;t<n;){let r=t+n>>>1,i=Cn[r],a=zn(i);a<e||a===e&&i.flags&2?t=r+1:n=r}return t}function Mn(e){if(!(e.flags&1)){let t=zn(e),n=Cn[Cn.length-1];!n||!(e.flags&2)&&t>=zn(n)?Cn.push(e):Cn.splice(jn(t),0,e),e.flags|=1,Nn()}}function Nn(){kn||=On.then(Bn)}function Pn(e){if(!d(e))En&&e.id===-1?En.splice(Dn+1,0,e):e.flags&1||(Tn.push(e),e.flags|=1);else for(let t=0;t<e.length;t++)Tn.push(e[t]);Nn()}function Fn(e,t,n,r=wn+1){for(;r<Cn.length;r++){let n=Cn[r];if(n&&n.flags&2){if(e&&n.id!==e.uid||t!==void 0&&!(n.id>=t))continue;Cn.splice(r,1),r=e?r-1:wn,n.flags&4&&(n.flags&=-2),n(),n.flags&4||(n.flags&=-2)}}}function In(e,t,n=0){if(Tn.length){let e=Tn,r=0;if(t){e=[];for(let i=0;i<Tn.length;i++){let a=Tn[i];(a.i===void 0?t.has(a):!a.i||a.i.uid<n)?Tn[r++]=a:e.push(a)}}let i=[...new Set(e)].sort((e,t)=>zn(e)-zn(t));if(Tn.length=r,En){for(let e=0;e<i.length;e++)En.push(i[e]);return}for(En=i,Dn=0;Dn<En.length;Dn++){let e=En[Dn];e.flags&4&&(e.flags&=-2),e.flags&8||e(),e.flags&=-2}En=null,Dn=0}}var Ln=!1;function Rn(e,t){if(Ln){e();return}let n=t===void 0?void 0:new Set(Tn);e(),Ln=!0;try{Fn(void 0,t),In(void 0,n,t)}finally{Ln=!1}}var zn=e=>e.id==null?e.flags&2?-1:1/0:e.id;function Bn(e){try{for(wn=0;wn<Cn.length;wn++){let e=Cn[wn];e&&!(e.flags&8)&&(e.flags&4&&(e.flags&=-2),yn(e,e.i,e.i?15:14),e.flags&4||(e.flags&=-2))}}finally{for(;wn<Cn.length;wn++){let e=Cn[wn];e&&(e.flags&=-2)}wn=-1,Cn.length=0,In(e),kn=null,(Cn.length||Tn.length)&&Bn(e)}}var Vn=null,Hn=null;function Un(e){let t=Vn;return Vn=e,Hn=e&&e.type.__scopeId||null,t}function N(e,t=Vn,n){if(!t||e._n)return e;let r=(...n)=>{r._d&&La(-1);let i=Un(t),a=Na.length,o;try{o=e(...n)}finally{for(let e=Na.length;e>a;e--)Fa();Un(i),r._d&&La(1)}return o};return r._n=!0,r._c=!0,r._d=!0,r}function Wn(e,n){if(Vn===null)return e;let r=go(Vn),i=e.dirs||=[];for(let e=0;e<n.length;e++){let[a,o,s,c=t]=n[e];a&&(h(a)&&(a={mounted:a,updated:a}),a.deep&&vn(o),i.push({dir:a,instance:r,value:o,oldValue:void 0,arg:s,modifiers:c}))}return e}function Gn(e,t,n,r){let i=e;if(r===`beforeMount`)e._mount=e;else if(r===`beforeUpdate`){let n=t&&t._mount;n&&(n._latest=e,e._mount=n)}else if(r===`mounted`){let t=e._latest;e._mount=e._latest=void 0,t&&(i=t,t._mount=void 0)}let a=i.dirs,o=t&&t.dirs;for(let c=0;c<a.length;c++){let l=a[c];o?l.oldValue=o[c].value:r===`mounted`&&l.oldValue!==void 0&&(l=s({},l,{oldValue:void 0}));let u=l.dir[r];u&&(Qe(),bn(u,n,8,[e.el,l,i,t]),$e())}}function Kn(e,t){if(eo){let n=eo.provides,r=eo.parent&&eo.parent.provides;r===n&&(n=eo.provides=Object.create(r)),n[e]=t}}function qn(e,t,n=!1){let r=to();if(r||Li){let i=Li?Li._context.provides:r?r.parent==null||r.ce?r.vnode.appContext&&r.vnode.appContext.provides:r.parent.provides:void 0;if(i&&e in i)return i[e];if(arguments.length>1)return n&&h(t)?t.call(r&&r.proxy):t}}var Jn=Symbol.for(`v-scx`),Yn=()=>qn(Jn);function Xn(e,t){return $n(e,null,t)}function Zn(e,t){return $n(e,null,{flush:`sync`})}function Qn(e,t,n){return $n(e,t,n)}function $n(e,n,i=t){let{immediate:a,deep:o,flush:c,once:l}=i,u=s({},i),d=n&&a||!n&&c!==`post`,f;if(so){if(c===`sync`){let e=Yn();f=e.__watcherHandles||=[]}else if(!d){let e=()=>{};return e.stop=r,e.resume=r,e.pause=r,e}}let p=eo,m;if(p&&Pe()!==p.scope){if(p.scope.active){let e=p.scope.run(()=>new Ne);e.run(()=>Fe(()=>Promise.resolve().then(()=>{p=null,m&&(m.i=null)}))),u.onStop=()=>e.stop()}else p=null}u.call=(e,t,n)=>bn(e,p,t,n);let h=!1;c===`post`?u.scheduler=e=>{e.i=p,ga(e,p&&p.suspense)}:c!==`sync`&&(h=!0,u.scheduler=(e,t)=>{t?e():Mn(e)}),u.augmentJob=e=>{m=e,n&&(e.flags|=4),h&&(e.flags|=2,p&&(e.id=p.uid,e.i=p))};let g=_n(e,n,u);return so&&(f?f.push(g):d&&g()),g}function er(e,t,n){let r=this.proxy,i=g(e)?e.includes(`.`)?tr(r,e):()=>r[e]:e.bind(r,r),a;h(t)?a=t:(a=t.handler,n=t);let o=io(this),s=$n(i,a.bind(r),n);return o(),s}function tr(e,t){let n=t.split(`.`);return()=>{let t=e;for(let e=0;e<n.length&&t;e++)t=t[n[e]];return t}}var nr=new WeakMap,rr=Symbol(`_vte`),ir=e=>e.__isTeleport,ar=e=>e&&(e.disabled||e.disabled===``),or=e=>e&&(e.defer||e.defer===``),sr=e=>typeof SVGElement<`u`&&e instanceof SVGElement,cr=e=>typeof MathMLElement==`function`&&e instanceof MathMLElement,lr=(e,t)=>{let n=e&&e.to;return g(n)?t?t(n):null:n},ur={name:`Teleport`,__isTeleport:!0,process(e,t,n,r,i,a,o,s,c,l){let{mc:u,pc:d,pbc:f,o:{insert:p,querySelector:m,createText:h,createComment:g,parentNode:_}}=l,v=ar(t.props),{dynamicChildren:y}=t,b=(e,t,n)=>{e.shapeFlag&16&&u(e.children,t,n,i,a,o,s,c)},x=(e=t)=>{let n=ar(e.props),r=e.target=lr(e.props,m),a=hr(r,e,h,p);r&&(o!==`svg`&&sr(r)?o=`svg`:o!==`mathml`&&cr(r)&&(o=`mathml`),i&&i.isCE&&(i.ce._teleportTargets||(i.ce._teleportTargets=new Set)).add(r),n||(b(e,r,a),mr(e,!1)))},S=e=>{let t=()=>{if(nr.get(e)===t){if(nr.delete(e),ar(e.props)){let t=_(e.el)||n;b(e,t,e.anchor),mr(e,!0)}x(e)}};nr.set(e,t),ga(t,a)};if(e==null){let e=t.el=h(``),i=t.anchor=h(``);if(p(e,n,r),p(i,n,r),or(t.props)||a&&a.pendingBranch){S(t);return}v&&(b(t,n,i),mr(t,!0)),x()}else{t.el=e.el;let r=t.anchor=e.anchor,u=nr.get(e);if(u){u.flags|=8,nr.delete(e),S(t);return}t.targetStart=e.targetStart;let p=t.target=e.target,h=t.targetAnchor=e.targetAnchor,g=ar(e.props),_=g?n:p,b=g?r:h;if(o===`svg`||sr(p)?o=`svg`:(o===`mathml`||cr(p))&&(o=`mathml`),y?(f(e.dynamicChildren,y,_,i,a,o,s),Sa(e,t,!0)):c||d(e,t,_,b,i,a,o,s,!1),v)g?t.props&&e.props&&t.props.to!==e.props.to&&(t.props.to=e.props.to):dr(t,n,r,l,1);else if((t.props&&t.props.to)!==(e.props&&e.props.to)){let e=lr(t.props,m);e&&(t.target=e,dr(t,e,null,l,0))}else g&&dr(t,p,h,l,1);mr(t,v)}},remove(e,t,n,{um:r,o:{remove:i}},a){let{shapeFlag:o,children:s,anchor:c,targetStart:l,targetAnchor:u,target:d,props:f}=e,p=ar(f),m=a||!p,h=nr.get(e);if(h&&(h.flags|=8,nr.delete(e)),d&&(i(l),i(u)),a&&i(c),!h&&(p||d)&&o&16)for(let e=0;e<s.length;e++){let i=s[e];r(i,t,n,m,!!i.dynamicChildren)}},move:dr,hydrate:fr};function dr(e,t,n,{o:{insert:r},m:i},a=2){a===0&&(e.targetStart&&r(e.targetStart,t,n),r(e.targetAnchor,t,n),n=e.targetAnchor);let{el:o,anchor:s,shapeFlag:c,children:l,props:u}=e,d=a===2;if(d&&r(o,t,n),!nr.has(e)&&(!d||ar(u))&&c&16)for(let e=0;e<l.length;e++)i(l[e],t,n,2);d&&r(s,t,n)}function fr(e,t,n,r,i,a,{o:{nextSibling:o,parentNode:s,querySelector:c,insert:l,createText:u}},d){function f(e,n){let r=n;for(;r;){if(r&&r.nodeType===8){if(r.data===`teleport start anchor`)t.targetStart=r;else if(r.data===`teleport anchor`){t.targetAnchor=r,e._lpa=t.targetAnchor&&o(t.targetAnchor);break}}r=o(r)}}function p(e,t){t.anchor=d(o(e),t,s(e),n,r,i,a)}let m=t.target=lr(t.props,c),h=ar(t.props);if(m){let c=m._lpa||m.firstChild;if(t.shapeFlag&16){if(h)f(m,c),p(e,t),t.targetAnchor||hr(m,t,u,l,s(e)===m?e:null);else{t.anchor=o(e),f(m,c);let s=!!t.targetAnchor;s||hr(m,t,u,l),d(s?c&&o(c):null,t,m,n,r,i,a,t.targetAnchor)}}mr(t,h)}else h&&t.shapeFlag&16&&(p(e,t),t.targetStart=e,t.targetAnchor=o(e));return t.anchor&&o(t.anchor)}var pr=ur;function mr(e,t){let n=e.ctx;n&&n.ut&&(t?n.ut(e.el,e.anchor):n.ut(e.targetStart,e.targetAnchor))}function hr(e,t,n,r,i=null){let a=t.targetStart=n(``),o=t.targetAnchor=n(``);return a[rr]=o,e&&(r(a,e,i),r(o,e,i)),o}var gr=Symbol(`_leaveCb`),_r=Symbol(`_enterCb`);function vr(){let e={isMounted:!1,isLeaving:!1,isUnmounting:!1,leavingVNodes:new Map};return Kr(()=>{e.isMounted=!0}),Yr(()=>{e.isUnmounting=!0}),e}var yr=[Function,Array],br={mode:String,appear:Boolean,persisted:Boolean,onBeforeEnter:yr,onEnter:yr,onAfterEnter:yr,onEnterCancelled:yr,onBeforeLeave:yr,onLeave:yr,onAfterLeave:yr,onLeaveCancelled:yr,onBeforeAppear:yr,onAppear:yr,onAfterAppear:yr,onAppearCancelled:yr},xr={name:`BaseTransition`,props:br,setup(e,{slots:t}){let n=to(),r=vr();return()=>{let i=t.default&&kr(t.default(),!0),a=i&&i.length?Sr(i):n.subTree?U():void 0;if(!a)return;let o=A(e),{mode:s}=o;if(r.isLeaving)return Er(a);let c=Dr(a);if(!c)return Er(a);let l=Tr(c,o,r,n);c.type!==ja&&Or(c,l);let u=n.subTree&&Dr(n.subTree);if(u&&u.type!==ja&&!Ba(u,c)&&Ar(n.subTree)){let e=Tr(u,o,r,n);if(Or(u,e),s===`out-in`&&c.type!==ja)return r.isLeaving=!0,e.afterLeave=()=>{if(r.isLeaving=!1,!(n.job.flags&8)){if(n.effect.flags&2){let e=()=>{n.job.flags&8||n.update()};e.i=n,Mn(e)}else n.update()}delete e.afterLeave,u=void 0},Er(a);s===`in-out`&&c.type!==ja?e.delayLeave=(t,n,i)=>{let a=wr(r,u);a[String(u.key)]=u,t[gr]=()=>{n(),t[gr]=void 0,delete l.delayedLeave,delete e.delayLeave,u=void 0},l.delayedLeave=()=>{i(),delete l.delayedLeave,delete e.delayLeave,u=void 0}}:u=void 0}else u&&=void 0;return a}}};function Sr(e){let t=e[0];if(e.length>1){for(let n of e)if(n.type!==ja){t=n;break}}return t}var Cr=xr;function wr(e,t){let{leavingVNodes:n}=e,r=n.get(t.type);return r||(r=Object.create(null),n.set(t.type,r)),r}function Tr(e,t,n,r){let{appear:i,mode:a,persisted:o=!1,onBeforeEnter:s,onEnter:c,onAfterEnter:l,onEnterCancelled:u,onBeforeLeave:f,onLeave:p,onAfterLeave:m,onLeaveCancelled:h,onBeforeAppear:g,onAppear:_,onAfterAppear:v,onAppearCancelled:y}=t,b=String(e.key),x=wr(n,e),S=(e,t)=>{e&&bn(e,r,9,t)},C=(e,t)=>{let n=t[1];S(e,t),d(e)?e.every(e=>e.length<=1)&&n():e.length<=1&&n()},w={mode:a,persisted:o,beforeEnter(t){let r=s;if(!n.isMounted){if(i)r=g||s;else return}t[gr]&&t[gr](!0);let a=x[b];if(a&&Ba(e,a)){let e=a.el[gr];if(!e){let t=Ar(a);e=t&&t.el[gr]}e&&e()}S(r,[t])},enter(e){if(e[gr]){w.delayedLeave&&w.delayedLeave();return}let t=c,r=l,a=u;if(!n.isMounted){if(i)t=_||c,r=v||l,a=y||u;else return}let o=!1;e[_r]=t=>{o||(o=!0,S(t?a:r,[e]),w.delayedLeave&&w.delayedLeave(),e[_r]=void 0)};let s=e[_r].bind(null,!1);t?C(t,[e,s]):s()},leave(t,r){let i=String(e.key);if(t[_r]&&t[_r](!0),n.isUnmounting)return r();S(f,[t]);let a=!1;t[gr]=n=>{a||(a=!0,r(),S(n?h:m,[t]),t[gr]=void 0,x[i]===e&&delete x[i])};let o=t[gr].bind(null,!1);x[i]=e,p?C(p,[t,o]):o()},clone(e){let i=Tr(e,t,n,r);return i.afterLeave=()=>{w.afterLeave&&w.afterLeave()},i.delayLeave=(e,t,n)=>{w.delayLeave?w.delayLeave(e,t,n):n()},i.delayedLeave=()=>{w.delayedLeave&&w.delayedLeave()},i}};return w}function Er(e){if(Rr(e))return e=Ga(e),e.children=null,e}function Dr(e){if(!Rr(e))return ir(e.type)&&e.children?Sr(e.children):e;if(e.component)return e.component.subTree;let{shapeFlag:t,children:n}=e;if(n){if(t&16)return n[0];if(t&32&&h(n.default))return n.default()}}function Or(e,t){if(e.shapeFlag&6&&e.component){e.transition=t;let n=e.component.subTree;Or(ir(n.type)&&Dr(n)||n,t)}else if(e.shapeFlag&128){let n=e.suspense;if(n){let e=n.isHydrating?n.pendingBranch:n.activeBranch;e&&Or(e,t.clone(e))}else e.ssContent.transition=t.clone(e.ssContent),e.ssFallback.transition=t.clone(e.ssFallback)}else if(e.transition=t,e.type===I&&d(e.children)){let n=Gi(e.children,!1);n&&Or(n,t)}}function kr(e,t=!1,n){let r=[],i=0;for(let a=0;a<e.length;a++){let o=e[a],s=n==null?o.key:String(n)+String(o.key==null?a:o.key);o.type===I?(o.patchFlag&128&&i++,r=r.concat(kr(o.children,t,s))):(t||o.type!==ja)&&r.push(s==null?o:Ga(o,{key:s}))}if(i>1)for(let e=0;e<r.length;e++)r[e].patchFlag=-2;return r}function Ar(e){if(e.component)return Ar(e.component.subTree);if(e.type===I){let t=d(e.children)&&Gi(e.children,!1);return t?Ar(t):void 0}if(e.type!==ja)return e}function P(e,t){return h(e)?s({name:e.name},t,{setup:e}):e}function jr(){let e=to();return e?(e.appContext.config.idPrefix||`v`)+`-`+e.ids[0]+e.ids[1]++:``}function Mr(e){e.ids=[e.ids[0]+e.ids[2]+++`-`,0,0]}function Nr(e,t){let n;return!!((n=Object.getOwnPropertyDescriptor(e,t))&&!n.configurable)}var Pr=new WeakMap;function Fr(e,n,r,a,o=!1){if(d(e)){e.forEach((e,t)=>Fr(e,n&&(d(n)?n[t]:n),r,a,o));return}if(Lr(a)&&!o){a.shapeFlag&512&&a.type.__asyncResolved&&a.component.subTree.component&&Fr(e,n,r,a.component.subTree);return}let s=a.shapeFlag&4?go(a.component):a.el,l=o?null:s,{i:f,r:p}=e,m=n&&n.r,_=f.refs===t?f.refs={}:f.refs,v=f.setupState,y=A(v),b=v===t?i:e=>!Nr(_,e)&&u(y,e),x=(e,t)=>!(t&&Nr(_,t));if(m!=null&&m!==p){if(Ir(n),g(m))_[m]=null,b(m)&&(v[m]=null);else if(rn(m)){let e=n;x(m,e.k)&&(m.value=null),e.k&&(_[e.k]=null)}}if(h(p))yn(p,f,12,[l,_]);else{let t=g(p),n=rn(p);if(t||n){let i=()=>{if(e.f){let n=t?b(p)?v[p]:_[p]:x(p)||!e.k?p.value:_[e.k];if(o)d(n)&&c(n,s);else if(d(n))n.includes(s)||n.push(s);else if(t)_[p]=[s],b(p)&&(v[p]=_[p]);else{let t=[s];x(p,e.k)&&(p.value=t),e.k&&(_[e.k]=t)}}else t?(_[p]=l,b(p)&&(v[p]=l)):n&&(x(p,e.k)&&(p.value=l),e.k&&(_[e.k]=l))};if(l){let t=()=>{i(),Pr.delete(e)};t.id=-1,Pr.set(e,t),ga(t,r)}else Ir(e),i()}}}function Ir(e){let t=Pr.get(e);t&&(t.flags|=8,Pr.delete(e))}fe().requestIdleCallback,fe().cancelIdleCallback;var Lr=e=>!!e.type.__asyncLoader,Rr=e=>e.type.__isKeepAlive;function zr(e,t){Vr(e,`a`,t)}function Br(e,t){Vr(e,`da`,t)}function Vr(e,t,n=eo){let r=e.__wdc||=()=>{let t=n;for(;t;){if(t.isDeactivated)return;t=t.parent}return e()};if(Ur(t,r,n),n){let e=n.parent;for(;e&&e.parent;)Rr(e.parent.vnode)&&Hr(r,t,n,e),e=e.parent}}function Hr(e,t,n,r){let i=Ur(t,e,r,!0),a=Ur(`um`,()=>c(r[t],i),n);a.flags=16}function Ur(e,t,n=eo,r=!1){if(n){let i=n[e]||(n[e]=[]),a=t.__weh||=(...r)=>{Qe();let i=io(n),a=bn(t,n,e,r);return i(),$e(),a};return r?i.unshift(a):i.push(a),a}}var Wr=e=>(t,n=eo)=>{so&&e!==`sp`||Ur(e,(...e)=>t(...e),n)},Gr=Wr(`bm`),Kr=Wr(`m`),qr=Wr(`bu`),Jr=Wr(`u`),Yr=Wr(`bum`),Xr=Wr(`um`),Zr=Wr(`sp`),Qr=Wr(`rtg`),$r=Wr(`rtc`);function ei(e,t=eo){Ur(`ec`,e,t)}var ti=`components`,ni=`directives`;function ri(e,t){return si(ti,e,!0,t)||e}var ii=Symbol.for(`v-ndc`);function ai(e){return g(e)?si(ti,e,!1)||e:e||ii}function oi(e){return si(ni,e)}function si(e,t,n=!0,r=!1){let i=Vn||eo;if(i){let n=i.type;if(e===ti){let e=_o(n,!1);if(e&&(e===t||e===T(t)||e===oe(T(t))))return n}let a=ci(i[e]||n[e],t)||ci(i.appContext[e],t);return!a&&r?n:a}}function ci(e,t){return e&&(e[t]||e[T(t)]||e[oe(T(t))])}function li(e,t,n,r){let i,a=n&&n[r],o=d(e);if(o||g(e)){let n=o&&Xt(e),r=!1,s=!1;n&&(r=!Qt(e),s=Zt(e),e=ft(e)),i=Array(e.length);for(let n=0,o=e.length;n<o;n++)i[n]=t(r?s?nn(tn(e[n])):tn(e[n]):e[n],n,void 0,a&&a[n])}else if(typeof e==`number`){if(!Number.isInteger(e)||e<0)i=[];else{i=Array(e);for(let n=0;n<e;n++)i[n]=t(n+1,n,void 0,a&&a[n])}}else if(v(e)){if(e[Symbol.iterator])i=Array.from(e,(e,n)=>t(e,n,void 0,a&&a[n]));else{let n=Object.keys(e);i=Array(n.length);for(let r=0,o=n.length;r<o;r++){let o=n[r];i[r]=t(e[o],o,r,a&&a[r])}}}else i=[];return n&&(n[r]=i),i}function ui(e,t){for(let n=0;n<t.length;n++){let r=t[n];if(d(r))for(let t=0;t<r.length;t++)e[r[t].name]=r[t].fn;else r&&(e[r.name]=r.key?(...e)=>{let t=r.fn(...e);return t&&(t.key=r.key),t}:r.fn)}return e}function F(e,t,n,r,i,a){if(n??={},Vn.ce||Vn.parent&&Lr(Vn.parent)&&Vn.parent.ce){let e=a!=null&&n.key==null?s({},n,{key:a}):n,i=Object.keys(e).length>0;return t!==\"default\"&&(e.name=t),L(),z(I,null,[V(`slot`,e,r&&r())],i?-2:64)}let o=e[t];o&&o._c&&(o._d=!1);let c=Na.length;L();let l;try{let i=o&&di(o(n)),s=n.key||a||i&&i.key;l=z(I,{key:(s&&!_(s)?s:`_${t}`)+(!i&&r?`_fb`:``)},i||(r?r():[]),i&&e._===1?64:-2)}catch(e){for(let e=Na.length;e>c;e--)Fa();throw e}finally{o&&o._c&&(o._d=!0)}return!i&&l.scopeId&&(l.slotScopeIds=[l.scopeId+`-s`]),l}function di(e){return e.some(e=>!za(e)||!(e.type===ja||e.type===I&&!di(e.children)))?e:null}function fi(e,t){let n={};for(let r in e)n[t&&/[A-Z]/.test(r)?`on:${r}`:se(r)]=e[r];return n}var pi=e=>e?oo(e)?go(e):pi(e.parent):null,mi=s(Object.create(null),{$:e=>e,$el:e=>e.vnode.el,$data:e=>e.data,$props:e=>e.props,$attrs:e=>e.attrs,$slots:e=>e.slots,$refs:e=>e.refs,$parent:e=>pi(e.parent),$root:e=>pi(e.root),$host:e=>e.ce,$emit:e=>e.emit,$options:e=>wi(e),$forceUpdate:e=>e.f||=()=>{Mn(e.update)},$nextTick:e=>e.n||=An.bind(e.proxy),$watch:e=>er.bind(e)}),hi=(e,n)=>e!==t&&!e.__isScriptSetup&&u(e,n),gi={get({_:e},n){if(n===`__v_skip`)return!0;let{ctx:r,setupState:i,data:a,props:o,accessCache:s,type:c,appContext:l}=e;if(n[0]!==`$`){let e=s[n];if(e!==void 0)switch(e){case 1:return i[n];case 2:return a[n];case 4:return r[n];case 3:return o[n]}else if(hi(i,n))return s[n]=1,i[n];else if(a!==t&&u(a,n))return s[n]=2,a[n];else if(u(o,n))return s[n]=3,o[n];else if(r!==t&&u(r,n))return s[n]=4,r[n];else yi&&(s[n]=0)}let d=mi[n],f,p;if(d)return n===`$attrs`&&lt(e.attrs,`get`,``),d(e);if((f=c.__cssModules)&&(f=f[n]))return f;if(r!==t&&u(r,n))return s[n]=4,r[n];if(p=l.config.globalProperties,u(p,n))return p[n]},set({_:e},n,r){let{data:i,setupState:a,ctx:o}=e;return hi(a,n)?(a[n]=r,!0):i!==t&&u(i,n)?(i[n]=r,!0):u(e.props,n)||n[0]===`$`&&n.slice(1)in e?!1:(o[n]=r,!0)},has({_:{data:e,setupState:n,accessCache:r,ctx:i,appContext:a,props:o,type:s}},c){let l;return!!(r[c]||e!==t&&c[0]!==`$`&&u(e,c)||hi(n,c)||u(o,c)||u(i,c)||u(mi,c)||u(a.config.globalProperties,c)||(l=s.__cssModules)&&l[c])},defineProperty(e,t,n){return n.get==null?u(n,`value`)&&this.set(e,t,n.value,null):e._.accessCache[t]=0,Reflect.defineProperty(e,t,n)}};function _i(e){return d(e)?e.reduce((e,t)=>(e[t]=null,e),{}):e}function vi(e,t){return!e||!t?e||t:d(e)&&d(t)?e.concat(t):s({},_i(e),_i(t))}var yi=!0;function bi(e){let t=wi(e),n=e.proxy,i=e.ctx;yi=!1,t.beforeCreate&&Si(t.beforeCreate,e,`bc`);let{data:a,computed:o,methods:s,watch:c,provide:l,inject:u,created:f,beforeMount:p,mounted:m,beforeUpdate:g,updated:_,activated:y,deactivated:b,beforeDestroy:x,beforeUnmount:S,destroyed:C,unmounted:w,render:ee,renderTracked:te,renderTriggered:ne,errorCaptured:re,serverPrefetch:T,expose:ie,inheritAttrs:ae,components:oe,directives:se,filters:E}=t;if(u&&xi(u,i,null),s)for(let e in s){let t=s[e];h(t)&&(i[e]=t.bind(n))}if(a){let t=a.call(n,n);v(t)&&(e.data=Kt(t))}if(yi=!0,o)for(let e in o){let t=o[e],a=G({get:h(t)?t.bind(n,n):h(t.get)?t.get.bind(n,n):r,set:!h(t)&&h(t.set)?t.set.bind(n):r});Object.defineProperty(i,e,{enumerable:!0,configurable:!0,get:()=>a.value,set:e=>a.value=e})}if(c)for(let e in c)Ci(c[e],i,n,e);if(l){let e=h(l)?l.call(n):l;Reflect.ownKeys(e).forEach(t=>{Kn(t,e[t])})}f&&Si(f,e,`c`);function D(e,t){d(t)?t.forEach(t=>e(t.bind(n))):t&&e(t.bind(n))}if(D(Gr,p),D(Kr,m),D(qr,g),D(Jr,_),D(zr,y),D(Br,b),D(ei,re),D($r,te),D(Qr,ne),D(Yr,S),D(Xr,w),D(Zr,T),d(ie)){if(ie.length){let t=e.exposed||={};ie.forEach(e=>{Object.defineProperty(t,e,{get:()=>n[e],set:t=>n[e]=t,enumerable:!0})})}else e.exposed||={}}ee&&e.render===r&&(e.render=ee),ae!=null&&(e.inheritAttrs=ae),oe&&(e.components=oe),se&&(e.directives=se),T&&Mr(e)}function xi(e,t,n=r){d(e)&&(e=ki(e));for(let n in e){let r=e[n],i;i=v(r)?`default`in r?qn(r.from||n,r.default,!0):qn(r.from||n):qn(r),rn(i)?Object.defineProperty(t,n,{enumerable:!0,configurable:!0,get:()=>i.value,set:e=>i.value=e}):t[n]=i}}function Si(e,t,n){bn(d(e)?e.map(e=>e.bind(t.proxy)):e.bind(t.proxy),t,n)}function Ci(e,t,n,r){let i=r.includes(`.`)?tr(n,r):()=>n[r];if(g(e)){let n=t[e];h(n)&&Qn(i,n)}else if(h(e))Qn(i,e.bind(n));else if(v(e)){if(d(e))e.forEach(e=>Ci(e,t,n,r));else{let r=h(e.handler)?e.handler.bind(n):t[e.handler];h(r)&&Qn(i,r,e)}}}function wi(e){let t=e.type,{mixins:n,extends:r}=t,{mixins:i,optionsCache:a,config:{optionMergeStrategies:o}}=e.appContext,s=a.get(t),c;return s?c=s:!i.length&&!n&&!r?c=t:(c={},i.length&&i.forEach(e=>Ti(c,e,o,!0)),Ti(c,t,o)),v(t)&&a.set(t,c),c}function Ti(e,t,n,r=!1){let{mixins:i,extends:a}=t;a&&Ti(e,a,n,!0),i&&i.forEach(t=>Ti(e,t,n,!0));for(let i in t)if(!(r&&i===`expose`)){let r=Ei[i]||n&&n[i];e[i]=r?r(e[i],t[i]):t[i]}return e}var Ei={data:Di,props:Mi,emits:Mi,methods:ji,computed:ji,beforeCreate:Ai,created:Ai,beforeMount:Ai,mounted:Ai,beforeUpdate:Ai,updated:Ai,beforeDestroy:Ai,beforeUnmount:Ai,destroyed:Ai,unmounted:Ai,activated:Ai,deactivated:Ai,errorCaptured:Ai,serverPrefetch:Ai,components:ji,directives:ji,watch:Ni,provide:Di,inject:Oi};function Di(e,t){return t?e?function(){return s(h(e)?e.call(this,this):e,h(t)?t.call(this,this):t)}:t:e}function Oi(e,t){return ji(ki(e),ki(t))}function ki(e){if(d(e)){let t={};for(let n=0;n<e.length;n++)t[e[n]]=e[n];return t}return e}function Ai(e,t){return e?[...new Set([].concat(e,t))]:t}function ji(e,t){return e?s(Object.create(null),e,t):t}function Mi(e,t){return e?d(e)&&d(t)?[...new Set([...e,...t])]:s(Object.create(null),_i(e),_i(t??{})):t}function Ni(e,t){if(!e)return t;if(!t)return e;let n=s(Object.create(null),e);for(let r in t)n[r]=Ai(e[r],t[r]);return n}function Pi(){return{app:null,config:{isNativeTag:i,performance:!1,globalProperties:{},optionMergeStrategies:{},errorHandler:void 0,warnHandler:void 0,compilerOptions:{}},mixins:[],components:{},directives:{},provides:Object.create(null),optionsCache:new WeakMap,propsCache:new WeakMap,emitsCache:new WeakMap}}var Fi=0;function Ii(e,t){return function(n,r=null){h(n)||(n=s({},n)),r!=null&&!v(r)&&(r=null);let i=Pi(),a=new WeakSet,o=[],c=!1,l=i.app={_uid:Fi++,_component:n,_props:r,_container:null,_context:i,_instance:null,version:bo,get config(){return i.config},set config(e){},use(e,...t){return a.has(e)||(e&&h(e.install)?(a.add(e),e.install(l,...t)):h(e)&&(a.add(e),e(l,...t))),l},mixin(e){return i.mixins.includes(e)||i.mixins.push(e),l},component(e,t){return t?(i.components[e]=t,l):i.components[e]},directive(e,t){return t?(i.directives[e]=t,l):i.directives[e]},mount(a,o,s){if(!c){let u=l._ceVNode||V(n,r);return u.appContext=i,s===!0?s=`svg`:s===!1&&(s=void 0),o&&t?t(u,a):e(u,a,s),c=!0,l._container=a,a.__vue_app__=l,go(u.component)}},onUnmount(e){o.push(e)},unmount(){c&&(bn(o,l._instance,16),e(null,l._container),delete l._container.__vue_app__)},provide(e,t){return i.provides[e]=t,l},runWithContext(e){let t=Li;Li=l;try{return e()}finally{Li=t}}};return l}}var Li=null;function Ri(e,n,r=t){let i=to(),a=T(n),o=ae(n),s=zi(e,a),c=un((s,c)=>{let l,u=t,d;return Zn(()=>{let t=e[a];E(l,t)&&(l=t,c())}),{get(){return s(),r.get?r.get(l):l},set(e){let s=r.set?r.set(e):e;if(!E(s,l)&&!(u!==t&&E(e,u)))return;let f=i.vnode.props,p=!!(f&&(n in f||a in f||o in f)&&(`onUpdate:${n}`in f||`onUpdate:${a}`in f||`onUpdate:${o}`in f));p||(l=e,c()),i.emit(`update:${n}`,s),E(e,u)&&(E(e,s)&&!E(s,d)||p&&u!==t&&!E(s,l))&&c(),u=e,d=s}}});return c[Symbol.iterator]=()=>{let e=0;return{next(){return e<2?{value:e++?s||t:c,done:!1}:{done:!0}}}},c}var zi=(e,t)=>t===`modelValue`||t===`model-value`?e.modelModifiers:e[`${t}Modifiers`]||e[`${T(t)}Modifiers`]||e[`${ae(t)}Modifiers`];function Bi(e,n,...r){if(e.isUnmounted)return;let i=e.vnode.props||t,a=r,o=n.startsWith(`update:`),s=o&&zi(i,n.slice(7));s&&(s.trim&&(a=r.map(e=>g(e)?e.trim():e)),s.number&&(a=a.map(le)));let c,l=i[c=se(n)]||i[c=se(T(n))];!l&&o&&(l=i[c=se(ae(n))]),l&&bn(l,e,6,a);let u=i[c+`Once`];if(u){if(!e.emitted)e.emitted={};else if(e.emitted[c])return;e.emitted[c]=!0,bn(u,e,6,a)}}var Vi=new WeakMap;function Hi(e,t,n=!1){let r=n?Vi:t.emitsCache,i=r.get(e);if(i!==void 0)return i;let a=e.emits,o={},c=!1;if(!h(e)){let r=e=>{let n=Hi(e,t,!0);n&&(c=!0,s(o,n))};!n&&t.mixins.length&&t.mixins.forEach(r),e.extends&&r(e.extends),e.mixins&&e.mixins.forEach(r)}return!a&&!c?(v(e)&&r.set(e,null),null):(d(a)?a.forEach(e=>o[e]=null):s(o,a),v(e)&&r.set(e,o),o)}function Ui(e,t){return!e||!a(t)?!1:(t=t.slice(2),t=t===`Once`?t:t.replace(/Once$/,``),u(e,t[0].toLowerCase()+t.slice(1))||u(e,ae(t))||u(e,t))}function Wi(e){let{type:t,vnode:n,proxy:r,withProxy:i,propsOptions:[a],slots:s,attrs:c,emit:l,render:u,renderCache:d,props:f,data:p,setupState:m,ctx:h,inheritAttrs:g}=e,_=Un(e),v,y;try{if(n.shapeFlag&4){let e=i||r,t=e;v=Ka(u.call(t,e,d,f,m,p,h)),y=c}else{let e=t;v=Ka(e.length>1?e(f,{attrs:c,slots:s,emit:l}):e(f,null)),y=t.props?c:Ki(c)}}catch(t){Na.length=0,xn(t,e,1),v=V(ja)}let b=v;if(y&&g!==!1){let e=Object.keys(y),{shapeFlag:t}=b;e.length&&t&7&&(a&&e.some(o)&&(y=qi(y,a)),b=Ga(b,y,!1,!0))}return n.dirs&&(b=Ga(b,null,!1,!0),b.dirs=b.dirs?b.dirs.concat(n.dirs):n.dirs),n.transition&&Or(ir(b.type)&&Dr(b)||b,n.transition),v=b,Un(_),v}function Gi(e,t=!0){let n;for(let t=0;t<e.length;t++){let r=e[t];if(za(r)){if(r.type!==ja||r.children===`v-if`){if(n)return;n=r}}else return}return n}var Ki=e=>{let t;for(let n in e)(n===`class`||n===`style`||a(n))&&((t||={})[n]=e[n]);return t},qi=(e,t)=>{let n={};for(let r in e)o(r)&&r.slice(9)in t||(n[r]=e[r]);return n};function Ji(e,t,n){let{props:r,children:i,component:a}=e,{props:o,children:s,patchFlag:c}=t,l=a.emitsOptions;if(t.dirs||t.transition)return!0;if(n&&c>=0){if(c&1024)return!0;if(c&16)return r?Yi(r,o,l):!!o;if(c&8){let e=t.dynamicProps;for(let t=0;t<e.length;t++){let n=e[t];if(Xi(o,r,n)&&!Ui(l,n))return!0}}}else return(i||s)&&(!s||!s.$stable)?!0:r===o?!1:r?!o||Yi(r,o,l):!!o;return!1}function Yi(e,t,n){let r=Object.keys(t);if(r.length!==Object.keys(e).length)return!0;for(let i=0;i<r.length;i++){let a=r[i];if(!u(e,a)||Xi(t,e,a)&&!Ui(n,a))return!0}return!1}function Xi(e,t,n){let r=e[n],i=t[n];return n===`style`&&v(r)&&v(i)?!De(r,i):r!==i}function Zi({vnode:e,parent:t,suspense:n},r){for(;t;){let n=t.subTree;if(n.suspense&&n.suspense.activeBranch===e&&(n.suspense.vnode.el=n.el=r,e=n),n===e)(e=t.vnode).el=r,t=t.parent;else break}n&&n.activeBranch===e&&(n.vnode.el=r)}var Qi={},$i=()=>Object.create(Qi),ea=e=>Object.getPrototypeOf(e)===Qi;function ta(e,t,n,r=!1){let i={},a=$i();e.propsDefaults=Object.create(null),ra(e,t,i,a);for(let t in e.propsOptions[0])t in i||(i[t]=void 0);e.props=n?r?i:qt(i):e.type.props?i:a,e.attrs=a}function na(e,t,n,r){let{props:i,attrs:a,vnode:{patchFlag:o}}=e,s=A(i),[c]=e.propsOptions,l=!1;if((r||o>0)&&!(o&16)){if(o&8){let n=e.vnode.dynamicProps;for(let r=0;r<n.length;r++){let o=n[r];if(Ui(e.emitsOptions,o))continue;let d=t[o];if(c){if(u(a,o))d!==a[o]&&(a[o]=d,l=!0);else{let t=T(o);i[t]=ia(c,s,t,d,e,!1)}}else d!==a[o]&&(a[o]=d,l=!0)}}}else{ra(e,t,i,a)&&(l=!0);let r;for(let a in s)t&&(u(t,a)||(r=ae(a))!==a&&u(t,r))||(c?n&&(n[a]!==void 0||n[r]!==void 0)&&(i[a]=ia(c,s,a,void 0,e,!0)):delete i[a]);if(a!==s)for(let e in a)t&&u(t,e)||(delete a[e],l=!0)}l&&ut(e.attrs,`set`,``)}function ra(e,n,r,i){let[a,o]=e.propsOptions,s=!1,c;if(n)for(let t in n){if(ee(t))continue;let l=n[t],d;a&&u(a,d=T(t))?!o||!o.includes(d)?r[d]=l:(c||={})[d]=l:Ui(e.emitsOptions,t)||t in i&&l===i[t]||(i[t]=l,s=!0)}if(o){let n=A(r),i=c||t;for(let t=0;t<o.length;t++){let s=o[t];r[s]=ia(a,n,s,i[s],e,!u(i,s))}}return s}function ia(e,t,n,r,i,a){let o=e[n];if(o!=null){let e=u(o,`default`);if(e&&r===void 0){let e=o.default;if(o.type!==Function&&!o.skipFactory&&h(e)){let{propsDefaults:a}=i;if(n in a)r=a[n];else{let o=io(i);r=a[n]=e.call(null,t),o()}}else r=e;i.ce&&i.ce._setProp(n,r)}o[0]&&(a&&!e?r=!1:o[1]&&(r===``||r===ae(n))&&(r=!0))}return r}var aa=new WeakMap;function oa(e,r,i=!1){let a=i?aa:r.propsCache,o=a.get(e);if(o)return o;let c=e.props,l={},f=[],p=!1;if(!h(e)){let t=e=>{p=!0;let[t,n]=oa(e,r,!0);s(l,t),n&&f.push(...n)};!i&&r.mixins.length&&r.mixins.forEach(t),e.extends&&t(e.extends),e.mixins&&e.mixins.forEach(t)}if(!c&&!p)return v(e)&&a.set(e,n),n;if(d(c))for(let e=0;e<c.length;e++){let n=T(c[e]);sa(n)&&(l[n]=t)}else if(c)for(let e in c){let t=T(e);if(sa(t)){let n=c[e],r=l[t]=d(n)||h(n)?{type:n}:s({},n),i=r.type,a=!1,o=!0;if(d(i))for(let e=0;e<i.length;++e){let t=i[e],n=h(t)&&t.name;if(n===`Boolean`){a=!0;break}n===`String`&&(o=!1)}else a=h(i)&&i.name===`Boolean`;r[0]=a,r[1]=o,(a||u(r,`default`))&&f.push(t)}}let m=[l,f];return v(e)&&a.set(e,m),m}function sa(e){return e[0]!==`$`&&!ee(e)}var ca=e=>e===`_`||e===`_ctx`||e===`$stable`,la=e=>d(e)?e.map(Ka):[Ka(e)],ua=(e,t,n)=>{if(t._n)return t;let r=N((...e)=>la(t(...e)),n);return r._c=!1,r},da=(e,t,n)=>{let r=e._ctx;for(let n in e){if(ca(n))continue;let i=e[n];if(h(i))t[n]=ua(n,i,r);else if(i!=null){let e=la(i);t[n]=()=>e}}},fa=(e,t)=>{let n=la(t);e.slots.default=()=>n},pa=(e,t,n)=>{for(let r in t)(n||!ca(r))&&(e[r]=t[r])},ma=(e,t,n)=>{let r=e.slots=$i();if(e.vnode.shapeFlag&32){let e=t._;e?(pa(r,t,n),n&&ce(r,`_`,e,!0)):da(t,r)}else t&&fa(e,t)},ha=(e,n,r)=>{let{vnode:i,slots:a}=e,o=!0,s=t;if(i.shapeFlag&32){let e=n._;e?r&&e===1?o=!1:pa(a,n,r):(o=!n.$stable,da(n,a)),s=n}else n&&(fa(e,n),s={default:1});if(o)for(let e in a)!ca(e)&&s[e]==null&&delete a[e]},ga=ka;function _a(e){return va(e)}function va(e,i){let a=fe();a.__VUE__=!0;let{insert:o,remove:s,patchProp:c,createElement:l,createText:u,createComment:d,setText:f,setElementText:p,parentNode:m,nextSibling:h,setScopeId:g=r,insertStaticContent:_}=e,v=(e,t,r,i=null,a=null,o=null,s=void 0,c=null,l=!!t.dynamicChildren)=>{if(e===t)return;e&&!Ba(e,t)&&(i=xe(e),ge(e,a,o,!0),e=null),t.patchFlag===-2&&(l=!1,t.dynamicChildren=null),t.dynamicChildren&&e&&e.dynamicChildren&&e.dynamicChildren.hasOnce&&(t.dynamicChildren===n&&(t.dynamicChildren=[]),t.dynamicChildren.hasOnce=!0);let{type:u,ref:d,shapeFlag:f}=t;switch(u){case Aa:y(e,t,r,i);break;case ja:b(e,t,r,i);break;case Ma:e??x(t,r,i,s);break;case I:oe(e,t,r,i,a,o,s,c,l);break;default:f&1?w(e,t,r,i,a,o,s,c,l):f&6?se(e,t,r,i,a,o,s,c,l):(f&64||f&128)&&u.process(e,t,r,i,a,o,s,c,l,Ce)}d!=null&&a?Fr(d,e&&e.ref,o,t||e,!t):d==null&&e&&e.ref!=null&&Fr(e.ref,null,o,e,!0)},y=(e,t,n,r)=>{if(e==null)o(t.el=u(t.children),n,r);else{let n=t.el=e.el;t.children!==e.children&&f(n,t.children)}},b=(e,t,n,r)=>{e==null?o(t.el=d(t.children||``),n,r):t.el=e.el},x=(e,t,n,r)=>{[e.el,e.anchor]=_(e.children,t,n,r,e.el,e.anchor)},S=({el:e,anchor:t},n,r)=>{let i;for(;e&&e!==t;)i=h(e),o(e,n,r),e=i;o(t,n,r)},C=({el:e,anchor:t})=>{let n;for(;e&&e!==t;)n=h(e),s(e),e=n;s(t)},w=(e,t,n,r,i,a,o,s,c)=>{if(t.type===`svg`?o=`svg`:t.type===`math`&&(o=`mathml`),e==null)te(t,n,r,i,a,o,s,c);else{let n=e.el&&e.el._isVueCE?e.el:null;try{n&&n._beginPatch(),T(e,t,i,a,o,s,c)}finally{n&&n._endPatch()}}},te=(e,t,n,r,i,a,s,u)=>{let d,f,{props:m,shapeFlag:h,transition:g,dirs:_}=e;if(d=e.el=l(e.type,a,m&&m.is,m),h&8?p(d,e.children):h&16&&re(e.children,d,null,r,i,ya(e,a),s,u),_&&Gn(e,null,r,`created`),ne(d,e,e.scopeId,s,r),m){for(let e in m)e!==`value`&&!ee(e)&&c(d,e,null,m[e],a,r);`value`in m&&c(d,`value`,null,m.value,a),(f=m.onVnodeBeforeMount)&&Ya(f,r,e)}_&&Gn(e,null,r,`beforeMount`);let v=xa(i,g);v?g.beforeEnter(d):g&&!g.persisted&&(d[Oa]=!0),o(d,t,n),((f=m&&m.onVnodeMounted)||v||_)&&ga(()=>{try{f&&Ya(f,r,e),v&&g.enter(d),_&&Gn(e,null,r,`mounted`)}finally{}},i)},ne=(e,t,n,r,i)=>{if(n&&g(e,n),r)for(let t=0;t<r.length;t++)g(e,r[t]);if(i){let n=i.subTree;if(t===n||Da(n.type)&&(n.ssContent===t||n.ssFallback===t)){let t=i.vnode;ne(e,t,t.scopeId,t.slotScopeIds,i.parent)}}},re=(e,t,n,r,i,a,o,s,c=0)=>{for(let l=c;l<e.length;l++){let c=e[l]=s?qa(e[l]):Ka(e[l]);v(null,c,t,n,r,i,a,o,s)}},T=(e,n,r,i,a,o,s)=>{let l=n.el=e.el,{patchFlag:u,dynamicChildren:d,dirs:f}=n;u|=e.patchFlag&16;let m=e.props||t,h=n.props||t,g;if(r&&ba(r,!1),(g=h.onVnodeBeforeUpdate)&&Ya(g,r,n,e),f&&Gn(n,e,r,`beforeUpdate`),r&&ba(r,!0),d&&(!e.dynamicChildren||e.dynamicChildren.length!==d.length)&&(u=0,s=!1,d=null),(m.innerHTML&&h.innerHTML==null||m.textContent&&h.textContent==null)&&p(l,``),d?ie(e.dynamicChildren,d,l,r,i,ya(n,a),o):s||de(e,n,l,null,r,i,ya(n,a),o,!1),u>0){if(u&16)ae(l,m,h,r,a);else if(u&2&&m.class!==h.class&&c(l,`class`,null,h.class,a),u&4&&c(l,`style`,m.style,h.style,a),u&8){let e=n.dynamicProps;for(let t=0;t<e.length;t++){let n=e[t],i=m[n],o=h[n];(o!==i||n===`value`)&&c(l,n,i,o,a,r)}}u&1&&e.children!==n.children&&p(l,n.children)}else!s&&d==null&&ae(l,m,h,r,a);((g=h.onVnodeUpdated)||f)&&ga(()=>{g&&Ya(g,r,n,e),f&&Gn(n,e,r,`updated`)},i)},ie=(e,t,n,r,i,a,o)=>{for(let s=0;s<t.length;s++){let c=e[s],l=t[s],u=c.el||Ea(c),d=u&&(c.type===I||!Ba(c,l)||c.shapeFlag&198)?m(u):n;v(c,l,d,null,r,i,a,o,!0)}},ae=(e,n,r,i,a)=>{if(n!==r){if(n!==t)for(let t in n)!ee(t)&&!(t in r)&&c(e,t,n[t],null,a,i);for(let t in r){if(ee(t))continue;let o=r[t],s=n[t];o!==s&&t!==`value`&&c(e,t,s,o,a,i)}`value`in r&&c(e,`value`,n.value,r.value,a)}},oe=(e,t,n,r,i,a,s,c,l)=>{let d=t.el=e?e.el:u(``),f=t.anchor=e?e.anchor:u(``),{patchFlag:p,dynamicChildren:m,slotScopeIds:h}=t;h&&(c=c?c.concat(h):h),e==null?(o(d,n,r),o(f,n,r),re(t.children||[],n,f,i,a,s,c,l)):p>0&&p&64&&m&&e.dynamicChildren&&e.dynamicChildren.length===m.length?(ie(e.dynamicChildren,m,n,i,a,s,c),(t.key!=null||i&&t===i.subTree)&&Sa(e,t,!0)):de(e,t,n,f,i,a,s,c,l)},se=(e,t,n,r,i,a,o,s,c)=>{t.slotScopeIds=s,e==null?t.shapeFlag&512?i.ctx.activate(t,n,r,o,c):E(t,n,r,i,a,o,c):ce(e,t,c)},E=(e,t,n,r,i,a,o)=>{let s=e.component=$a(e,r,i);if(Rr(e)&&(s.ctx.renderer=Ce),co(s,!1,o),s.asyncDep){if(i&&i.registerDep(s,le,o,a),!e.el){let r=s.subTree=V(ja);b(null,r,t,n),e.placeholder=r.el}}else le(s,e,t,n,i,a,o)},ce=(e,t,n)=>{let r=t.component=e.component;if(Ji(e,t,n)){if(r.asyncDep&&!r.asyncResolved){t.el=e.el,t.placeholder=e.placeholder,ue(r,t,n);return}r.next=t,r.update()}else t.el=e.el,t.placeholder=e.placeholder,r.vnode=t},le=(e,t,n,r,i,a,o)=>{let s=()=>{if(e.isMounted){let{next:t,bu:n,u:r,parent:s,vnode:c}=e;{let n=wa(e);if(n){t&&(t.el=c.el,ue(e,t,o)),n.asyncDep.then(()=>{let t=()=>{e.job.flags&8||(i&&i.pendingBranch?ga(t,i):l())};t.flags=48,ga(t,i)});return}}let u=t,d;ba(e,!1),t?(t.el=c.el,ue(e,t,o)):t=c,n&&D(n),(d=t.props&&t.props.onVnodeBeforeUpdate)&&Ya(d,s,t,c),ba(e,!0);let f=Wi(e),p=e.subTree;e.subTree=f,v(p,f,m(p.el||Ea(p)),xe(p),e,i,a),t.el=f.el,u===null&&Zi(e,f.el),r&&ga(r,i),(d=t.props&&t.props.onVnodeUpdated)&&ga(()=>Ya(d,s,t,c),i)}else{let o,{el:s,props:c}=t,{bm:l,m:u,parent:d,root:f,type:p}=e,m=Lr(t);if(ba(e,!1),l&&D(l),!m&&(o=c&&c.onVnodeBeforeMount)&&Ya(o,d,t),ba(e,!0),s&&Te){let t=()=>{e.subTree=Wi(e),Te(s,e.subTree,e,i,null)};m&&p.__asyncHydrate?p.__asyncHydrate(s,e,t):t()}else{f.ce&&f.ce._hasShadowRoot()&&f.ce._injectChildStyle(p,e.parent?e.parent.type:void 0);let o=e.subTree=Wi(e);v(null,o,n,r,e,i,a),t.el=o.el}if(u&&ga(u,i),!m&&(o=c&&c.onVnodeMounted)){let e=t;ga(()=>Ya(o,d,e),i)}(t.shapeFlag&256||d&&Lr(d.vnode)&&d.vnode.shapeFlag&256)&&e.a&&ga(e.a,i),e.isMounted=!0,t=n=r=null}};e.scope.on();let c=e.effect=new Le(s);e.scope.off();let l=e.update=c.run.bind(c),u=e.job=c.runIfDirty.bind(c);u.i=e,u.id=e.uid,c.scheduler=()=>Mn(u),ba(e,!0),l()},ue=(e,t,n)=>{t.component=e;let r=e.vnode.props;e.vnode=t,e.next=null,na(e,t.props,r,n),ha(e,t.children,n),Qe(),Fn(e),$e()},de=(e,t,n,r,i,a,o,s,c=!1)=>{let l=e&&e.children,u=e?e.shapeFlag:0,d=t.children,{patchFlag:f,shapeFlag:m}=t;if(f>0){if(f&128){me(l,d,n,r,i,a,o,s,c);return}if(f&256){pe(l,d,n,r,i,a,o,s,c);return}}m&8?(u&16&&be(l,i,a),d!==l&&p(n,d)):u&16?m&16?me(l,d,n,r,i,a,o,s,c):be(l,i,a,!0):(u&8&&p(n,``),m&16&&re(d,n,r,i,a,o,s,c))},pe=(e,t,r,i,a,o,s,c,l)=>{e||=n,t||=n;let u=e.length,d=t.length,f=Math.min(u,d),p=0;for(;p<f;p++){let n=t[p]=l?qa(t[p]):Ka(t[p]);v(e[p],n,r,null,a,o,s,c,l)}u>d?be(e,a,o,!0,!1,f):re(t,r,i,a,o,s,c,l,f)},me=(e,t,r,i,a,o,s,c,l)=>{let u=0,d=t.length,f=e.length-1,p=d-1;for(;u<=f&&u<=p;){let n=e[u],i=t[u]=l?qa(t[u]):Ka(t[u]);if(Ba(n,i))v(n,i,r,null,a,o,s,c,l);else break;u++}for(;u<=f&&u<=p;){let n=e[f],i=t[p]=l?qa(t[p]):Ka(t[p]);if(Ba(n,i))v(n,i,r,null,a,o,s,c,l);else break;f--,p--}if(u>f){if(u<=p){let e=p+1,n=e<d?t[e].el:i;for(;u<=p;)v(null,t[u]=l?qa(t[u]):Ka(t[u]),r,n,a,o,s,c,l),u++}}else if(u>p)for(;u<=f;)ge(e[u],a,o,!0),u++;else{let m=u,h=u,g=new Map;for(u=h;u<=p;u++){let e=t[u]=l?qa(t[u]):Ka(t[u]);e.key!=null&&g.set(e.key,u)}let _,y=0,b=p-h+1,x=!1,S=0,C=Array(b);for(u=0;u<b;u++)C[u]=0;for(u=m;u<=f;u++){let n=e[u];if(y>=b){ge(n,a,o,!0);continue}let i;if(n.key!=null)i=g.get(n.key);else for(_=h;_<=p;_++)if(C[_-h]===0&&Ba(n,t[_])){i=_;break}i===void 0?ge(n,a,o,!0):(C[i-h]=u+1,i>=S?S=i:x=!0,v(n,t[i],r,null,a,o,s,c,l),y++)}let w=x?Ca(C):n;for(_=w.length-1,u=b-1;u>=0;u--){let e=h+u,n=t[e],f=t[e+1],p=e+1<d?f.el||Ea(f):i;C[u]===0?v(null,n,r,p,a,o,s,c,l):x&&(_<0||u!==w[_]?he(n,r,p,2):_--)}}},he=(e,t,n,r,i=null)=>{let{el:a,type:c,transition:l,children:u,shapeFlag:d}=e;if(d&6)he(e.component.subTree,t,n,r);else if(d&128)e.suspense.move(t,n,r);else if(d&64)c.move(e,t,n,Ce);else if(c===I){o(a,t,n);for(let e=0;e<u.length;e++)he(u[e],t,n,r);o(e.anchor,t,n)}else if(c===Ma)S(e,t,n);else if(r!==2&&d&1&&l){if(r===0)l.persisted&&!a[gr]?o(a,t,n):(l.beforeEnter(a),o(a,t,n),ga(()=>l.enter(a),i));else{let{leave:r,delayLeave:i,afterLeave:c}=l,u=()=>{e.ctx.isUnmounted?s(a):o(a,t,n)},d=()=>{let e=a._isLeaving||!!a[gr];a._isLeaving&&a[gr](!0),l.persisted&&!e?u():r(a,()=>{u(),c&&c()})};i?i(a,u,d):d()}}else o(a,t,n)},ge=(e,t,n,r=!1,i=!1)=>{let{type:a,props:o,ref:s,children:c,dynamicChildren:l,shapeFlag:u,patchFlag:d,dirs:f,cacheIndex:p,memo:m}=e;if((d===-2||l&&l.hasOnce)&&(i=!1),s!=null&&(Qe(),Fr(s,null,n,e,!0),$e()),p==null||e.ctx&&e.ctx!==t||(t.renderCache[p]=void 0),u&256&&t.ctx.deactivate(e))return;let h=u&1&&f,g=!Lr(e),_;if(g&&(_=o&&o.onVnodeBeforeUnmount)&&Ya(_,t,e),u&6)ye(e.component,n,r);else{if(u&128){e.suspense.unmount(n,r);return}h&&Gn(e,null,t,`beforeUnmount`),u&64?e.type.remove(e,t,n,Ce,r):l&&!l.hasOnce&&(a!==I||d>0&&d&64)?be(l,t,n,!1,!0):(a===I&&d&384||!i&&u&16)&&be(c,t,n),r&&_e(e)}let v=m!=null&&p==null;(g&&(_=o&&o.onVnodeUnmounted)||h||v)&&ga(()=>{_&&Ya(_,t,e),h&&Gn(e,null,t,`unmounted`),v&&(e.el=null)},n)},_e=e=>{let{type:t,el:n,anchor:r,transition:i}=e,a=t===I;if(a&&!i){ve(n,r);return}if(t===Ma){C(e),i&&!i.persisted&&i.afterLeave&&i.afterLeave();return}let o=a?Ar(e):e,c=()=>{a?m(n)&&ve(n,r):s(n),i&&!i.persisted&&i.afterLeave&&i.afterLeave()};if(o&&o.shapeFlag&1&&i&&!i.persisted){let{leave:e,delayLeave:t}=i,n=o.el,r=()=>e(n,c);t?t(n,c,r):r()}else c()},ve=(e,t)=>{let n;for(;e!==t;)n=h(e),s(e),e=n;s(t)},ye=(e,t,n)=>{let{bum:r,scope:i,job:a,subTree:o,um:s,m:c,a:l}=e;Ta(c),Ta(l),r&&D(r),i.stop(),a?(a.flags|=8,ge(o,e,t,n)):o&&(o.transition=e.vnode.transition,ge(o,e,t,n)),s&&ga(s,t);let u=()=>{e.isUnmounted=!0};u.flags=16,ga(u,t)},be=(e,t,n,r=!1,i=!1,a=0)=>{for(let o=a;o<e.length;o++)ge(e[o],t,n,r,i)},xe=e=>{if(e.shapeFlag&6)return xe(e.component.subTree);if(e.shapeFlag&128)return e.suspense.next();let t=h(e.anchor||e.el),n=t&&t[rr];return n?h(n):t},Se=(e,t,n)=>{Rn(()=>{e==null?t._vnode&&ge(t._vnode,null,null,!0):v(t._vnode||null,e,t,null,null,null,n),t._vnode=e},e&&t._vnode?void 0:e&&e.component?e.component.uid:Qa())},Ce={p:v,um:ge,m:he,r:_e,mt:E,mc:re,pc:de,pbc:ie,n:xe,o:e},we,Te;return i&&([we,Te]=i(Ce)),{render:Se,hydrate:we,createApp:Ii(Se,we)}}function ya({type:e,props:t},n){return n===`svg`&&e===`foreignObject`||n===`mathml`&&e===`annotation-xml`&&t&&t.encoding&&t.encoding.includes(`html`)?void 0:n}function ba({effect:e,job:t},n){n?(e.flags|=32,t.flags|=4):(e.flags&=-33,t.flags&=-5)}function xa(e,t){return(!e||e&&!e.pendingBranch)&&t&&!t.persisted}function Sa(e,t,n=!1){let r=e.children,i=t.children;if(d(r)&&d(i))for(let e=0;e<r.length;e++){let t=r[e],a=i[e];a.shapeFlag&1&&!a.dynamicChildren&&((a.patchFlag<=0||a.patchFlag===32)&&(a=i[e]=qa(i[e]),a.el=t.el),!n&&a.patchFlag!==-2&&Sa(t,a)),a.type===Aa&&(a.patchFlag===-1&&(a=i[e]=qa(a)),a.el=t.el),a.type===ja&&!a.el&&(a.el=t.el)}}function Ca(e){let t=e.slice(),n=[0],r,i,a,o,s,c=e.length;for(r=0;r<c;r++){let c=e[r];if(c!==0){if(i=n[n.length-1],e[i]<c){t[r]=i,n.push(r);continue}for(a=0,o=n.length-1;a<o;)s=a+o>>1,e[n[s]]<c?a=s+1:o=s;c<e[n[a]]&&(a>0&&(t[r]=n[a-1]),n[a]=r)}}for(a=n.length,o=n[a-1];a-->0;)n[a]=o,o=t[o];return n}function wa(e){let t=e.subTree.component;if(t)return t.asyncDep&&!t.asyncResolved?t:wa(t)}function Ta(e){if(e)for(let t=0;t<e.length;t++)e[t].flags|=8}function Ea(e){if(e.placeholder)return e.placeholder;let t=e.component;if(t)return Ea(t.subTree);let n=e.suspense;return n&&n.activeBranch?Ea(n.activeBranch):null}var Da=e=>e.__isSuspense,Oa=Symbol(`_deferredEnter`);function ka(e,t){t&&t.pendingBranch?d(e)?t.effects.push(...e):t.effects.push(e):Pn(e)}var I=Symbol.for(`v-fgt`),Aa=Symbol.for(`v-txt`),ja=Symbol.for(`v-cmt`),Ma=Symbol.for(`v-stc`),Na=[],Pa=null;function L(e=!1){Na.push(Pa=e?null:[])}function Fa(){Na.pop(),Pa=Na[Na.length-1]||null}var Ia=1;function La(e,t=!1){Ia+=e,e<0&&Pa&&t&&(Pa.hasOnce=!0)}function Ra(e){return e.dynamicChildren=Ia>0?Pa||n:null,Fa(),Ia>0&&Pa&&Pa.push(e),e}function R(e,t,n,r,i,a){return Ra(B(e,t,n,r,i,a,!0))}function z(e,t,n,r,i){return Ra(V(e,t,n,r,i,!0))}function za(e){return e?e.__v_isVNode===!0:!1}function Ba(e,t){return e.type===t.type&&e.key===t.key}var Va=({key:e})=>e??null,Ha=({ref:e,ref_key:t,ref_for:n})=>(typeof e==`number`&&(e=``+e),e==null?null:g(e)||rn(e)||h(e)?{i:Vn,r:e,k:t,f:!!n}:e);function B(e,t=null,n=null,r=0,i=null,a=e===I?0:1,o=!1,s=!1){let c={__v_isVNode:!0,__v_skip:!0,type:e,props:t,key:t&&Va(t),ref:t&&Ha(t),scopeId:Hn,slotScopeIds:null,children:n,component:null,suspense:null,ssContent:null,ssFallback:null,dirs:null,transition:null,el:null,anchor:null,target:null,targetStart:null,targetAnchor:null,staticCount:0,shapeFlag:a,patchFlag:r,dynamicProps:i,dynamicChildren:null,appContext:null,ctx:Vn};return s?(Ja(c,n),a&128&&e.normalize(c)):n&&(c.shapeFlag|=g(n)?8:16),Ia>0&&!o&&Pa&&(c.patchFlag>0||a&6)&&c.patchFlag!==32&&Pa.push(c),c}var V=Ua;function Ua(e,t=null,n=null,r=0,i=null,a=!1){if(e&&e!==ii||(e=ja),za(e)){let r=Ga(e,t,!0);return n&&Ja(r,n),Ia>0&&!a&&Pa&&(r.shapeFlag&6?Pa[Pa.indexOf(e)]=r:Pa.push(r)),r.patchFlag=-2,r}if(vo(e)&&(e=e.__vccOpts),t){t=Wa(t);let{class:e,style:n}=t;e&&!g(e)&&(t.class=ve(e)),v(n)&&($t(n)&&!d(n)&&(n=s({},n)),t.style=pe(n))}let o=g(e)?1:Da(e)?128:ir(e)?64:v(e)?4:h(e)?2:0;return B(e,t,n,r,i,o,a,!0)}function Wa(e){return e?$t(e)?s({},e):ea(e)?s({},e[po]||e):e:null}function Ga(e,t,n=!1,r=!1){let{props:i,ref:a,patchFlag:o,children:s,transition:c}=e,l=t?W(i||{},t):i,u={__v_isVNode:!0,__v_skip:!0,type:e.type,props:l,key:l&&Va(l),ref:t&&t.ref?n&&a?d(a)?a.concat(Ha(t)):[a,Ha(t)]:Ha(t):a,scopeId:e.scopeId,slotScopeIds:e.slotScopeIds,children:s,target:e.target,targetStart:e.targetStart,targetAnchor:e.targetAnchor,staticCount:e.staticCount,shapeFlag:e.shapeFlag,patchFlag:t&&e.type!==I?o===-1?16:o|16:o,dynamicProps:e.dynamicProps,dynamicChildren:e.dynamicChildren,appContext:e.appContext,dirs:e.dirs,transition:c,component:e.component,suspense:e.suspense,ssContent:e.ssContent&&Ga(e.ssContent),ssFallback:e.ssFallback&&Ga(e.ssFallback),placeholder:e.placeholder,el:e.el,anchor:e.anchor,ctx:e.ctx,ce:e.ce,cacheIndex:e.cacheIndex};return c&&r&&Or(u,c.clone(u)),u}function H(e=` `,t=0){return V(Aa,null,e,t)}function U(e=``,t=!1){return t?(L(),z(ja,null,e)):V(ja,null,e)}function Ka(e){return e==null||typeof e==`boolean`?V(ja):d(e)?V(I,null,e.slice()):za(e)?qa(e):V(Aa,null,String(e))}function qa(e){return e.el===null&&e.patchFlag!==-1||e.memo?e:Ga(e)}function Ja(e,t){let n=0,{shapeFlag:r}=e;if(t==null)t=null;else if(d(t))n=16;else if(typeof t==`object`){if(r&65){let n=t.default;n&&(n._c&&(n._d=!1),Ja(e,n()),n._c&&(n._d=!0));return}{n=32;let r=t._;!r&&!ea(t)?t._ctx=Vn:r===3&&Vn&&(Vn.slots._===1?t._=1:(t._=2,e.patchFlag|=1024))}}else if(h(t)){if(r&65){Ja(e,{default:t});return}t={default:t,_ctx:Vn},n=32}else t=String(t),r&64?(n=16,t=[H(t)]):n=8;e.children=t,e.shapeFlag|=n}function W(...e){let t={};for(let n=0;n<e.length;n++){let r=e[n];for(let e in r)if(e===`class`)t.class!==r.class&&(t.class=ve([t.class,r.class]));else if(e===`style`)t.style=pe([t.style,r.style]);else if(a(e)){let n=t[e],i=r[e];i&&n!==i&&!(d(n)&&n.includes(i))?t[e]=n?[].concat(n,i):i:i==null&&n==null&&!o(e)&&(t[e]=i)}else e!==``&&(t[e]=r[e])}return t}function Ya(e,t,n,r=null){bn(e,t,7,[n,r])}var Xa=Pi(),Za=0;function Qa(){return Za}function $a(e,n,r){let i=e.type,a=(n?n.appContext:e.appContext)||Xa,o={uid:Za++,vnode:e,type:i,parent:n,appContext:a,root:null,next:null,subTree:null,effect:null,update:null,job:null,scope:new Ne(!0),render:null,proxy:null,exposed:null,exposeProxy:null,withProxy:null,provides:n?n.provides:Object.create(a.provides),ids:n?n.ids:[``,0,0],accessCache:null,renderCache:[],components:null,directives:null,propsOptions:oa(i,a),emitsOptions:Hi(i,a),emit:null,emitted:null,propsDefaults:t,inheritAttrs:i.inheritAttrs,ctx:t,data:t,props:t,attrs:t,slots:t,refs:t,setupState:t,setupContext:null,suspense:r,suspenseId:r?r.pendingId:0,asyncDep:null,asyncResolved:!1,isMounted:!1,isUnmounted:!1,isDeactivated:!1,bc:null,c:null,bm:null,m:null,bu:null,u:null,um:null,bum:null,da:null,a:null,rtg:null,rtc:null,ec:null,sp:null};return o.ctx={_:o},o.root=n?n.root:o,o.emit=Bi.bind(null,o),e.ce&&e.ce(o),o}var eo=null,to=()=>eo||Vn,no,ro;{let e=fe(),t=(t,n)=>{let r;return(r=e[t])||(r=e[t]=[]),r.push(n),e=>{r.length>1?r.forEach(t=>t(e)):r[0](e)}};no=t(`__VUE_INSTANCE_SETTERS__`,e=>eo=e),ro=t(`__VUE_SSR_SETTERS__`,e=>so=e)}var io=e=>{let t=eo;return no(e),e.scope.on(),()=>{e.scope.off(),no(t)}},ao=()=>{eo&&eo.scope.off(),no(null)};function oo(e){return e.vnode.shapeFlag&4}var so=!1;function co(e,t=!1,n=!1){t&&ro(t);let{props:r,children:i}=e.vnode,a=oo(e);ta(e,r,a,t),ma(e,i,n||t);let o=a?lo(e,t):void 0;return t&&ro(!1),o}function lo(e,t){let n=e.type;e.accessCache=Object.create(null),e.proxy=new Proxy(e.ctx,gi);let{setup:r}=n;if(r){Qe();let n=e.setupContext=r.length>1?ho(e):null,i=io(e),a=yn(r,e,0,[e.props,n]),o=y(a);if($e(),i(),(o||e.sp)&&!Lr(e)&&Mr(e),o){if(a.then(ao,ao),t)return a.then(n=>{ro(!0);try{uo(e,n,t)}finally{ro(!1)}}).catch(t=>{xn(t,e,0,void 0,!0),e.ssrRender=(e,t)=>t(`\\x3C!---->`)});e.asyncDep=a}else uo(e,a,t)}else fo(e,t)}function uo(e,t,n){h(t)?e.type.__ssrInlineRender?e.ssrRender=t:e.render=t:v(t)&&(e.setupState=cn(t)),fo(e,n)}function fo(e,t,n){let i=e.type;e.render||=i.render||r;{let t=io(e);Qe();try{bi(e)}finally{$e(),t()}}}var po=Symbol(),mo={get(e,t){return lt(e,`get`,``),t===po?e:e[t]}};function ho(e){return{attrs:new Proxy(e.attrs,mo),slots:e.slots,emit:e.emit,expose:t=>{e.exposed=t||{}}}}function go(e){return e.exposed?e.exposeProxy||=new Proxy(cn(en(e.exposed)),{get(t,n){if(n in t)return t[n];if(n in mi)return mi[n](e)},has(e,t){return t in e||t in mi}}):e.proxy}function _o(e,t=!0){return h(e)?e.displayName||e.name:e.name||t&&e.__name}function vo(e){return h(e)&&`__vccOpts`in e}var G=(e,t)=>fn(e,t,so);function yo(e,t,n){try{La(-1);let r=arguments.length;return r===2?v(t)&&!d(t)?za(t)?V(e,null,[t]):V(e,t):V(e,null,t):(r>3?n=Array.prototype.slice.call(arguments,2):r===3&&za(n)&&(n=[n]),V(e,t,n))}finally{La(1)}}var bo=`3.5.47`,xo=void 0,So=typeof window<`u`&&window.trustedTypes;if(So)try{xo=So.createPolicy(`vue`,{createHTML:e=>e})}catch{}var Co=xo?e=>xo.createHTML(e):e=>e,wo=`http://www.w3.org/2000/svg`,To=`http://www.w3.org/1998/Math/MathML`,Eo=typeof document<`u`?document:null,Do=Eo&&Eo.createElement(`template`),Oo={insert:(e,t,n)=>{t.insertBefore(e,n||null)},remove:e=>{let t=e.parentNode;t&&t.removeChild(e)},createElement:(e,t,n,r)=>{let i=t===`svg`?Eo.createElementNS(wo,e):t===`mathml`?Eo.createElementNS(To,e):n?Eo.createElement(e,{is:n}):Eo.createElement(e);return e===`select`&&r&&r.multiple!=null&&i.setAttribute(`multiple`,r.multiple),i},createText:e=>Eo.createTextNode(e),createComment:e=>Eo.createComment(e),setText:(e,t)=>{e.nodeValue=t},setElementText:(e,t)=>{e.textContent=t},parentNode:e=>e.parentNode,nextSibling:e=>e.nextSibling,querySelector:e=>Eo.querySelector(e),setScopeId(e,t){e.setAttribute(t,``)},insertStaticContent(e,t,n,r,i,a){let o=n?n.previousSibling:t.lastChild;if(i&&(i===a||i.nextSibling))for(;t.insertBefore(i.cloneNode(!0),n),i!==a&&(i=i.nextSibling););else{Do.innerHTML=Co(r===`svg`?`<svg>${e}</svg>`:r===`mathml`?`<math>${e}</math>`:e);let i=Do.content;if(r===`svg`||r===`mathml`){let e=i.firstChild;for(;e.firstChild;)i.appendChild(e.firstChild);i.removeChild(e)}t.insertBefore(i,n)}return[o?o.nextSibling:t.firstChild,n?n.previousSibling:t.lastChild]}},ko=`transition`,Ao=`animation`,jo=Symbol(`_vtc`),Mo={name:String,type:String,css:{type:Boolean,default:!0},duration:[String,Number,Object],enterFromClass:String,enterActiveClass:String,enterToClass:String,appearFromClass:String,appearActiveClass:String,appearToClass:String,leaveFromClass:String,leaveActiveClass:String,leaveToClass:String},No=s({},br,Mo),Po=(e=>(e.displayName=`Transition`,e.props=No,e))((e,{slots:t})=>yo(Cr,Lo(e),t)),Fo=(e,t=[])=>{d(e)?e.forEach(e=>e(...t)):e&&e(...t)},Io=e=>e?d(e)?e.some(e=>e.length>1):e.length>1:!1;function Lo(e){let t={};for(let n in e)n in Mo||(t[n]=e[n]);if(e.css===!1)return t;let{name:n=`v`,type:r,duration:i,enterFromClass:a=`${n}-enter-from`,enterActiveClass:o=`${n}-enter-active`,enterToClass:c=`${n}-enter-to`,appearFromClass:l=a,appearActiveClass:u=o,appearToClass:d=c,leaveFromClass:f=`${n}-leave-from`,leaveActiveClass:p=`${n}-leave-active`,leaveToClass:m=`${n}-leave-to`}=e,h=Ro(i),g=h&&h[0],_=h&&h[1],{onBeforeEnter:v,onEnter:y,onEnterCancelled:b,onLeave:x,onLeaveCancelled:S,onBeforeAppear:C=v,onAppear:w=y,onAppearCancelled:ee=b}=t,te=(e,t,n,r)=>{e._enterResolve=void 0,e._enterCancelled=r,Vo(e,t?d:c),Vo(e,t?u:o),n&&n()},ne=(e,t)=>{e._leaveResolve=void 0,e._isLeaving=!1,Vo(e,f),Vo(e,m),Vo(e,p),t&&t()},re=e=>(t,n)=>{let i=e?w:y,o=()=>{t._enterResolve===o&&te(t,e,n)};t._enterResolve=o,Fo(i,[t,o]),Ho(()=>{Vo(t,e?l:a),t._enterResolve===o&&(Bo(t,e?d:c),Io(i)||Wo(t,r,g,o))})};return s(t,{onBeforeEnter(e){Fo(v,[e]),Bo(e,a),Bo(e,o)},onBeforeAppear(e){Fo(C,[e]),Bo(e,l),Bo(e,u)},onEnter:re(!1),onAppear:re(!0),onLeave(e,t){e._isLeaving=!0;let n=()=>{e._leaveResolve===n&&ne(e,t)};e._leaveResolve=n,Bo(e,f),e._enterCancelled?(Bo(e,p),Jo(e)):(Jo(e),Bo(e,p)),Ho(()=>{e._leaveResolve===n&&(Vo(e,f),Bo(e,m),Io(x)||Wo(e,r,_,n))}),Fo(x,[e,n])},onEnterCancelled(e){te(e,!1,void 0,!0),Fo(b,[e])},onAppearCancelled(e){te(e,!0,void 0,!0),Fo(ee,[e])},onLeaveCancelled(e){ne(e),Fo(S,[e])}})}function Ro(e){if(e==null)return null;if(v(e))return[zo(e.enter),zo(e.leave)];{let t=zo(e);return[t,t]}}function zo(e){return ue(e)}function Bo(e,t){t.split(/\\s+/).forEach(t=>t&&e.classList.add(t)),(e[jo]||(e[jo]=new Set)).add(t)}function Vo(e,t){t.split(/\\s+/).forEach(t=>t&&e.classList.remove(t));let n=e[jo];n&&(n.delete(t),n.size||(e[jo]=void 0))}function Ho(e){requestAnimationFrame(()=>{requestAnimationFrame(e)})}var Uo=0;function Wo(e,t,n,r){let i=e._endId=++Uo,a=()=>{i===e._endId&&r()};if(n!=null)return setTimeout(a,n);let{type:o,timeout:s,propCount:c}=Go(e,t);if(!o)return r();let l=o+`end`,u=0,d=()=>{e.removeEventListener(l,f),a()},f=t=>{t.target===e&&++u>=c&&d()};setTimeout(()=>{u<c&&d()},s+1),e.addEventListener(l,f)}function Go(e,t){let n=window.getComputedStyle(e),r=e=>(n[e]||``).split(`, `),i=r(`${ko}Delay`),a=r(`${ko}Duration`),o=Ko(i,a),s=r(`${Ao}Delay`),c=r(`${Ao}Duration`),l=Ko(s,c),u=null,d=0,f=0;t===ko?o>0&&(u=ko,d=o,f=a.length):t===Ao?l>0&&(u=Ao,d=l,f=c.length):(d=Math.max(o,l),u=d>0?o>l?ko:Ao:null,f=u?u===ko?a.length:c.length:0);let p=u===ko&&/\\b(?:transform|all)(?:,|$)/.test(r(`${ko}Property`).toString());return{type:u,timeout:d,propCount:f,hasTransform:p}}function Ko(e,t){for(;e.length<t.length;)e=e.concat(e);return Math.max(...t.map((t,n)=>qo(t)+qo(e[n])))}function qo(e){return e===`auto`?0:Number(e.slice(0,-1).replace(`,`,`.`))*1e3}function Jo(e){return(e?e.ownerDocument:document).body.offsetHeight}function Yo(e,t,n){let r=e[jo];r&&(t=(t?[t,...r]:[...r]).join(` `)),t==null?e.removeAttribute(`class`):n?e.setAttribute(`class`,t):e.className=t}var Xo=Symbol(`_vod`),Zo=Symbol(`_vsh`),Qo={name:`show`,beforeMount(e,{value:t},{transition:n}){e[Xo]=e.style.display===`none`?``:e.style.display,n&&t?n.beforeEnter(e):$o(e,t)},mounted(e,{value:t},{transition:n}){n&&t&&n.enter(e)},updated(e,{value:t,oldValue:n},{transition:r}){!t!=!n&&(r?t?(r.beforeEnter(e),$o(e,!0),r.enter(e)):r.leave(e,()=>{$o(e,!1)}):$o(e,t))},beforeUnmount(e,{value:t}){$o(e,t)}};function $o(e,t){e.style.display=t?e[Xo]:`none`,e[Zo]=!t}var es=Symbol(``),ts=/(?:^|;)\\s*display\\s*:/;function ns(e,t,n){let r=e.style,i=g(n),a=!1;if(n&&!i){if(t){if(g(t))for(let e of t.split(`;`)){let t=e.slice(0,e.indexOf(`:`)).trim();n[t]??is(r,t,``)}else for(let e in t)n[e]??is(r,e,``)}for(let i in n){i===`display`&&(a=!0);let o=n[i];o==null?is(r,i,``):cs(e,i,!g(t)&&t?t[i]:void 0,o)||is(r,i,o)}}else if(i){if(t!==n){let e=r[es];e&&(n+=`;`+e),r.cssText=n,a=ts.test(n)}}else t&&e.removeAttribute(`style`);Xo in e&&(i&&t===n||(e[Xo]=a?r.display:``),e[Zo]&&(r.display=`none`))}var rs=/\\s*!important$/;function is(e,t,n){if(d(n))n.forEach(n=>is(e,t,n));else if(n??=``,t.startsWith(`--`))rs.test(n)?e.setProperty(t,n.replace(rs,``),`important`):e.setProperty(t,n);else{let r=ss(e,t);rs.test(n)?e.setProperty(ae(r),n.replace(rs,``),`important`):e[r]=n}}var as=[`Webkit`,`Moz`,`ms`],os={};function ss(e,t){let n=os[t];if(n)return n;let r=T(t);if(r!==`filter`&&r in e)return os[t]=r;r=oe(r);for(let n=0;n<as.length;n++){let i=as[n]+r;if(i in e)return os[t]=i}return t}function cs(e,t,n,r){return e.tagName===`TEXTAREA`&&(t===`width`||t===`height`)&&g(r)&&n===r}var ls=`http://www.w3.org/1999/xlink`;function us(e,t,n,r,i,a=xe(t)){r&&t.startsWith(`xlink:`)?n==null?e.removeAttributeNS(ls,t.slice(6,t.length)):e.setAttributeNS(ls,t,n):n==null||a&&!Se(n)?e.removeAttribute(t):e.setAttribute(t,a?``:_(n)?String(n):n)}function ds(e,t,n,r,i){if(t===`innerHTML`||t===`textContent`){n!=null&&(e[t]=t===`innerHTML`?Co(n):n);return}let a=e.tagName;if(t===`value`&&a!==`PROGRESS`&&!a.includes(`-`)){let r=a===`OPTION`?e.getAttribute(`value`)||``:e.value,i=n==null?e.type===`checkbox`?`on`:``:String(n);r===i&&`_value`in e||(e.value=i),n??e.removeAttribute(t),e._value=n;return}let o=!1;if(n===``||n==null){let r=typeof e[t];r===`boolean`?n=Se(n):n==null&&r===`string`?(n=``,o=!0):r===`number`&&(n=0,o=!0)}try{e[t]=n}catch{}o&&e.removeAttribute(i||t)}function fs(e,t,n,r){e.addEventListener(t,n,r)}function ps(e,t,n,r){e.removeEventListener(t,n,r)}var ms=Symbol(`_vei`);function hs(e,t,n,r,i=null){let a=e[ms]||(e[ms]={}),o=a[t];if(r&&o)o.value=r;else{let[n,s]=vs(t);r?fs(e,n,a[t]=Ss(r,i),s):o&&(ps(e,n,o,s),a[t]=void 0)}}var gs=/(Once|Passive|Capture)$/,_s=/^on:?(?:Once|Passive|Capture)$/;function vs(e){let t,n;for(;(n=e.match(gs))&&!_s.test(e);)t||={},e=e.slice(0,e.length-n[1].length),t[n[1].toLowerCase()]=!0;return[e[2]===`:`?e.slice(3):ae(e.slice(2)),t]}var ys=0,bs=Promise.resolve(),xs=()=>ys||=(bs.then(()=>ys=0),Date.now());function Ss(e,t){let n=e=>{if(!e._vts)e._vts=Date.now();else if(e._vts<=n.attached)return;let r=n.value;if(d(r)){let n=e.stopImmediatePropagation;e.stopImmediatePropagation=()=>{n.call(e),e._stopped=!0};let i=r.slice(),a=[e];for(let n=0;n<i.length&&!e._stopped;n++){let e=i[n];e&&bn(e,t,5,a)}}else bn(r,t,5,[e])};return n.value=e,n.attached=xs(),n}var Cs=e=>e.charCodeAt(0)===111&&e.charCodeAt(1)===110&&e.charCodeAt(2)>96&&e.charCodeAt(2)<123,ws=(e,t,n,r,i,s)=>{let c=i===`svg`;t===`class`?Yo(e,r,c):t===`style`?ns(e,n,r):a(t)?o(t)||hs(e,t,n,r,s):(t[0]===`.`?(t=t.slice(1),1):t[0]===`^`?(t=t.slice(1),0):Ts(e,t,r,c))?(ds(e,t,r),e.tagName.includes(`-`)||t!==`value`&&t!==`checked`&&t!==`selected`||us(e,t,r,c,s,t!==`value`)):e._isVueCE&&(Es(e,t)||e._def.__asyncLoader&&(/[A-Z]/.test(t)||!g(r)))?ds(e,T(t),r,s,t):(t===`true-value`?e._trueValue=r:t===`false-value`&&(e._falseValue=r),us(e,t,r,c))};function Ts(e,t,n,r){if(r)return!!(t===`innerHTML`||t===`textContent`||t in e&&Cs(t)&&h(n));if(t===`spellcheck`||t===`draggable`||t===`translate`||t===`autocorrect`||t===`sandbox`&&e.tagName===`IFRAME`||t===`form`||t===`list`&&e.tagName===`INPUT`||t===`type`&&e.tagName===`TEXTAREA`)return!1;if(t===`width`||t===`height`){let t=e.tagName;if(t===`IMG`||t===`VIDEO`||t===`CANVAS`||t===`SOURCE`)return!1}return Cs(t)&&g(n)?!1:t in e}function Es(e,t){let n=e._def.props;if(!n)return!1;let r=T(t);return Array.isArray(n)?n.some(e=>T(e)===r):Object.keys(n).some(e=>T(e)===r)}var Ds=new WeakMap,Os=new WeakMap,ks=Symbol(`_moveCb`),As=Symbol(`_enterCb`),js=new WeakMap,Ms=(e=>(delete e.props.mode,e))({name:`TransitionGroup`,props:s({},No,{tag:String,moveClass:String}),setup(e,{slots:t}){let n=to(),r=vr(),i,a,o,s,c=()=>(s===void 0&&(s=i.length>0&&Vs(i[0].el,n.vnode.el,Ps(e))),s);return Jr(()=>{if(js.delete(n),!c()){i=[],o=void 0;return}let t=Ps(e);i.forEach(Ns);let r=o&&Bs(o,n.vnode.el);o=void 0,i.forEach(e=>Fs(e,r));let a=i.filter(Is);Jo(n.vnode.el),a.forEach(e=>{let n=e.el,r=n.style;Bo(n,t),r.transform=r.webkitTransform=r.transitionDuration=``;let i=n[ks]=e=>{e&&e.target!==n||(!e||e.propertyName.endsWith(`transform`))&&(n.removeEventListener(`transitionend`,i),n[ks]=null,Vo(n,t))};n.addEventListener(`transitionend`,i)}),i=[]}),()=>{let l=A(e),u=Lo(l),d=l.tag||I;if(i=[],s=void 0,a)for(let e=0;e<a.length;e++){let t=a[e];t.el&&t.el instanceof Element&&!t.el[Zo]&&(i.push(t),Or(t,Tr(t,u,r,n)),Ds.set(t,Ls(t.el)))}a=t.default?kr(t.default()):[];for(let e=0;e<a.length;e++){let t=a[e];t.key!=null&&Or(t,Tr(t,u,r,n))}return i.length&&(o=Rs(n),js.set(n,c)),V(d,null,a)}}});function Ns(e){let t=e.el;t[ks]&&t[ks](),t[As]&&t[As]()}function Ps(e){return e.moveClass||`${e.name||`v`}-move`}function Fs(e,t){Os.set(e,Ls(e.el,t))}function Is(e){let t=Ds.get(e),n=Os.get(e),r=t.left-n.left,i=t.top-n.top;if(r||i){let t=e.el,n=t.style,a=t.getBoundingClientRect(),o=1,s=1;return t.offsetWidth&&(o=a.width/t.offsetWidth),t.offsetHeight&&(s=a.height/t.offsetHeight),Number.isFinite(o)&&o!==0||(o=1),Number.isFinite(s)&&s!==0||(s=1),Math.abs(o-1)<.01&&(o=1),Math.abs(s-1)<.01&&(s=1),n.transform=n.webkitTransform=`translate(${r/o}px,${i/s}px)`,n.transitionDuration=`0s`,e}}function Ls(e,t){let n=e.getBoundingClientRect();return{left:n.left-(t?t.left:0),top:n.top-(t?t.top:0)}}function Rs(e){let t;for(let n=e.parent;n;n=n.parent){let r=js.get(n);if(r){let i=zs(n.vnode.el,e.vnode.el);i&&(t||=[]).push(s(Ls(i),{item:i,willMove:r}))}}return t}function zs(e,t){let n=e.nodeType===1?e:e.parentNode;for(;t&&t.parentNode!==n;)t=t.parentNode;if(t&&t.nodeType===1)return t}function Bs(e,t){let n=e.find(e=>e.willMove()&&e.item.contains(t));return n&&Ls(n.item,n)}function Vs(e,t,n){let r=e.cloneNode(),i=e[jo];i&&i.forEach(e=>{e.split(/\\s+/).forEach(e=>e&&r.classList.remove(e))}),n.split(/\\s+/).forEach(e=>e&&r.classList.add(e)),r.style.display=`none`;let a=t.nodeType===1?t:t.parentNode;a.appendChild(r);let{hasTransform:o}=Go(r);return a.removeChild(r),o}var Hs=[`ctrl`,`shift`,`alt`,`meta`],Us={stop:e=>e.stopPropagation(),prevent:e=>e.preventDefault(),self:e=>e.target!==e.currentTarget,ctrl:e=>!e.ctrlKey,shift:e=>!e.shiftKey,alt:e=>!e.altKey,meta:e=>!e.metaKey,left:e=>`button`in e&&e.button!==0,middle:e=>`button`in e&&e.button!==1,right:e=>`button`in e&&e.button!==2,exact:(e,t)=>Hs.some(n=>e[`${n}Key`]&&!t.includes(n))},Ws=(e,t)=>{if(!e)return e;let n=e._withMods||={},r=t.join(`.`);return n[r]||(n[r]=((n,...r)=>{for(let e=0;e<t.length;e++){let r=Us[t[e]];if(r&&r(n,t))return}return e(n,...r)}))},Gs={esc:`escape`,space:` `,up:`arrow-up`,left:`arrow-left`,right:`arrow-right`,down:`arrow-down`,delete:`backspace`},Ks=(e,t)=>{let n=e._withKeys||={},r=t.join(`.`),i=n[r];if(i)return i;let a=t.some(e=>e===`left`||e===`right`);return n[r]=(n=>{if(!(`key`in n))return a?e(n):void 0;let r=ae(n.key);if(t.some(e=>e===r||Gs[e]===r))return e(n)})},qs=s({patchProp:ws},Oo),Js;function Ys(){return Js||=_a(qs)}var Xs=((...e)=>{let t=Ys().createApp(...e),{mount:n}=t;return t.mount=e=>{let r=Qs(e);if(!r)return;let i=t._component;h(i)||i.render||i.template||(i.template=r.innerHTML),r.nodeType===1&&(r.textContent=``);let a=n(r,!1,Zs(r));return r instanceof Element&&(r.removeAttribute(`v-cloak`),r.setAttribute(`data-v-app`,``)),a},t});function Zs(e){if(e instanceof SVGElement)return`svg`;if(typeof MathMLElement==`function`&&e instanceof MathMLElement)return`mathml`}function Qs(e){return g(e)?document.querySelector(e):e}var $s=Object.defineProperty,ec=Object.getOwnPropertySymbols,tc=Object.prototype.hasOwnProperty,nc=Object.prototype.propertyIsEnumerable,rc=(e,t,n)=>t in e?$s(e,t,{enumerable:!0,configurable:!0,writable:!0,value:n}):e[t]=n,ic=(e,t)=>{for(var n in t||={})tc.call(t,n)&&rc(e,n,t[n]);if(ec)for(var n of ec(t))nc.call(t,n)&&rc(e,n,t[n]);return e},ac=(e,t,n)=>new Promise((r,i)=>{var a=e=>{try{s(n.next(e))}catch(e){i(e)}},o=e=>{try{s(n.throw(e))}catch(e){i(e)}},s=e=>e.done?r(e.value):Promise.resolve(e.value).then(a,o);s((n=n.apply(e,t)).next())}),oc=class extends Error{},sc=e=>e===` `||e===`\n"
    "`||e===`\\r`||e===`\t`,cc=e=>e!==void 0&&e>=`0`&&e<=`9`;function lc(e){if(e===void 0)throw new oc(`Bad escape`);if(e>=`0`&&e<=`9`)return e.charCodeAt(0)-48;if(e>=`a`&&e<=`f`)return e.charCodeAt(0)-87;if(e>=`A`&&e<=`F`)return e.charCodeAt(0)-55;throw new oc(`Bad escape`)}var uc=(()=>{let e=Object.create(null);for(let t=0;t<64;t++)e[`ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_`[t]]=t;return e})();function dc(e){if(e.length%4==1)throw Error(`Invalid base64url length`);let t=Math.floor(6*e.length/8),n=new Uint8Array(t),r=0,i=0,a=0;for(let t=0;t<e.length;t++){let o=uc[e[t]];if(o===void 0)throw Error(`Invalid base64url character`);r=r<<6|o,i+=6,i>=8&&(i-=8,n[a++]=r>>i&255)}if(i>0&&r&(1<<i)-1)throw Error(`Invalid base64url trailing bits`);return n}var fc=Object.freeze({primeui:`primeui`,scheduler:`primeui-pro:scheduler`,texteditor:`primeui-pro:text-editor`,charts:`primeui-pro:charts`,diagram:`primeui-pro:diagram`,pdfviewer:`primeui-pro:pdf-viewer`,taskboard:`primeui-pro:task-board`,datagrid:`primeui-pro:datagrid`,ganttchart:`primeui-pro:gantt-chart`,filemanager:`primeui-pro:file-manager`}),pc=16,mc=65536,hc=()=>Array(pc).fill(0);function gc(e){let t=hc(),n=e;for(let e=0;e<pc&&n!==0;e++)t[e]=n%mc,n=Math.floor(n/mc);return t}var _c=hc(),vc=gc(1),yc=(()=>{let e=hc();e[0]=65517;for(let t=1;t<15;t++)e[t]=65535;return e[15]=32767,e})();function bc(e,t){let n=t;for(;n!==0;){let t=38*n;n=0;for(let n=0;n<pc;n++){let r=e[n]+t;if(t=Math.floor(r/mc),e[n]=r-t*mc,t===0)break}n=t}}function K(e,t){let n=Array(32).fill(0);for(let r=0;r<pc;r++){let i=e[r];if(i!==0){for(let e=0;e<pc;e++)n[r+e]=n[r+e]+i*t[e];if(r%4==3){let e=0;for(let t=0;t<32;t++){let r=n[t]+e;e=Math.floor(r/mc),n[t]=r-e*mc}}}}return function(e){for(let t=pc;t<e.length;t++)e[t-pc]=e[t-pc]+38*e[t],e[t]=0;let t=0;for(let n=0;n<pc;n++){let r=e[n]+t;t=Math.floor(r/mc),e[n]=r-t*mc}let n=e.slice(0,pc);return bc(n,t),n}(n)}function xc(e){return K(e,e)}function Sc(e,t){let n=hc(),r=0;for(let i=0;i<pc;i++){let a=e[i]+t[i]+r;r=+(a>=mc),n[i]=a-r*mc}return bc(n,r),n}function Cc(e,t){let n=hc(),r=0;for(let i=0;i<pc;i++){let a=e[i]-t[i]-r;r=+(a<0),n[i]=a+r*mc}return bc(n,-r),n}function wc(e){return Cc(_c,e)}function Tc(e){for(let t=15;t>=0;t--){if(e[t]>yc[t])return!0;if(e[t]<yc[t])return!1}return!0}function Ec(e){let t=function(e){let t=e.slice(),n=0;for(let e=0;e<pc;e++){let r=t[e]+n;n=Math.floor(r/mc),t[e]=r-n*mc}bc(t,n);for(let e=0;e<2&&Tc(t);e++){let e=0;for(let n=0;n<pc;n++){let r=t[n]-yc[n]-e;e=+(r<0),t[n]=r+e*mc}}return t}(e),n=new Uint8Array(32);for(let e=0;e<pc;e++)n[2*e]=255&t[e],n[2*e+1]=t[e]>>8&255;return n}function Dc(e){let t=Ec(e),n=0;for(let e=0;e<32;e++)n|=t[e];return n===0}function Oc(e,t){return Dc(Cc(e,t))}function kc(e,t){let n=e;for(let e=0;e<t;e++)n=xc(n);return n}function Ac(e){let t=xc(e),n=K(e,kc(t,2)),r=K(t,n),i=K(n,xc(r)),a=K(kc(i,5),i),o=K(kc(a,10),a),s=K(kc(K(kc(o,20),o),10),a),c=K(kc(s,50),s);return{z11:r,z250:K(kc(K(kc(c,100),c),50),s)}}function jc(e){let{z11:t,z250:n}=Ac(e);return K(kc(n,5),t)}var Mc=K(wc(gc(121665)),jc(gc(121666))),Nc=(()=>{let e=new Uint8Array(32);e[0]=251;for(let t=1;t<31;t++)e[t]=255;e[31]=31;let t=vc,n=gc(2);for(let r=0;r<32;r++)for(let i=0;i<8;i++)(e[r]>>i&1)==1&&(t=K(t,n)),n=xc(n);return t})();function Pc(e,t){let n=K(Cc(e.y,e.x),Cc(t.y,t.x)),r=K(Sc(e.y,e.x),Sc(t.y,t.x)),i=K(K(Sc(Mc,Mc),e.t),t.t),a=K(Sc(e.z,e.z),t.z),o=Cc(r,n),s=Cc(a,i),c=Sc(a,i),l=Sc(r,n);return{x:K(o,s),y:K(c,l),z:K(s,c),t:K(o,l)}}function Fc(e){return Pc(e,e)}function Ic(e,t){let n={x:_c.slice(),y:vc.slice(),z:vc.slice(),t:_c.slice()},r=!1;for(let i=e.length-1;i>=0;i--)for(let a=7;a>=0;a--)r&&(n=Fc(n)),(e[i]>>a&1)==1&&(r?n=Pc(n,t):(n={x:t.x.slice(),y:t.y.slice(),z:t.z.slice(),t:t.t.slice()},r=!0));return n}function Lc(e){if(e.length!==32)return null;let t=Uint8Array.from(e),n=(t[31]>>7&1)==1;t[31]=127&t[31];let r=function(e){let t=hc();for(let n=0;n<pc;n++)t[n]=e[2*n]|e[2*n+1]<<8;return t}(t);if(Tc(r))return null;let i=xc(r),a=Cc(i,vc),o=Sc(K(Mc,i),vc),s=K(xc(o),o),c=K(xc(s),o),l=K(K(a,s),function(e){let{z250:t}=Ac(e);return K(kc(t,2),e)}(K(a,c)));return Oc(K(xc(l),o),a)||(l=K(l,Nc),Oc(K(xc(l),o),a))?Dc(l)&&n?null:(!(1&~Ec(l)[0])!==n&&(l=wc(l)),{x:l,y:r,z:vc.slice(),t:K(l,r)}):null}var Rc=(()=>{let e=Lc(Ec(K(gc(4),jc(gc(5)))));if(!e)throw Error(`[@primeui/license-manager] Ed25519 base point failed to initialise`);return e})();function zc(e){let t=Fc(Fc(Fc(e)));return Dc(K(t.x,t.z))&&Oc(t.y,t.z)}var Bc=new Uint8Array([237,211,245,92,26,99,18,88,214,156,247,162,222,249,222,20,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,16]);function Vc(e){for(let t=31;t>=0;t--){if(e[t]<Bc[t])return!0;if(e[t]>Bc[t])return!1}return!1}var Hc=Object.freeze({primeui:`PrimeUI`,scheduler:`Scheduler`,texteditor:`TextEditor`,charts:`Charts`,diagram:`Diagram`,pdfviewer:`PDF Viewer`,taskboard:`Task Board`,datagrid:`DataGrid`,ganttchart:`Gantt`,filemanager:`File Manager`}),Uc=(e,t)=>Object.prototype.hasOwnProperty.call(e,t);function Wc(e){return Uc(Hc,e)?Hc[e]:`PrimeUI`}function Gc(e){return Uc(fc,e)?fc[e]:void 0}function Kc(e,t=`PrimeUI`){switch(e){case`active`:return`${t} license is active.`;case`grace`:return`${t} license is in its grace period. Renew soon to keep using this version.`;case`expired`:return`${t} license does not cover this version. Renew at primeui.store, or downgrade to a version released within your updates window.`;case`tampered`:return`${t} license signature is invalid.`;case`wrong-product`:return`License does not cover ${t}.`;case`missing`:return`No license key configured for ${t}.`;case`invalid`:return`${t} license is malformed.`;case`unconfigured`:return`${t} license is not configured.`;default:return`${t} license status unknown.`}}var qc=[[0x428a2f98,0xd728ae22],[0x71374491,602891725],[0xb5c0fbcf,0xec4d3b2f],[0xe9b5dba5,0x8189dbbc],[961987163,0xf348b538],[0x59f111f1,0xb605d019],[0x923f82a4,0xaf194f9b],[0xab1c5ed5,0xda6d8118],[0xd807aa98,0xa3030242],[310598401,0x45706fbe],[607225278,0x4ee4b28c],[0x550c7dc3,0xd5ffb4e2],[0x72be5d74,0xf27b896f],[0x80deb1fe,991336113],[0x9bdc06a7,633803317],[0xc19bf174,0xcf692694],[0xe49b69c1,0x9ef14ad2],[0xefbe4786,944711139],[0xfc19dc6,0x8b8cd5b5],[604807628,0x77ac9c65],[770255983,0x592b0275],[0x4a7484aa,0x6ea6e483],[0x5cb0a9dc,0xbd41fbd4],[0x76f988da,0x831153b5],[0x983e5152,0xee66dfab],[0xa831c66d,766784016],[0xb00327c8,0x98fb213f],[0xbf597fc7,0xbeef0ee4],[0xc6e00bf3,0x3da88fc2],[0xd5a79147,0x930aa725],[0x6ca6351,0xe003826f],[338241895,0xa0e6e70],[666307205,0x46d22ffc],[773529912,0x5c26c926],[0x4d2c6dfc,0x5ac42aed],[0x53380d13,0x9d95b3df],[0x650a7354,0x8baf63de],[0x766a0abb,0x3c77b2a8],[0x81c2c92e,0x47edaee6],[0x92722c85,344077627],[0xa2bfe8a1,0x4cf10364],[0xa81a664b,0xbc423001],[0xc24b8b70,0xd0f89791],[0xc76c51a3,0x654be30],[0xd192e819,0xd6ef5218],[0xd6990624,0x5565a910],[0xf40e3585,0x5771202a],[275423344,851169720],[430227734,0xb8d2d0c8],[506948616,0x5141ab53],[659060556,0xdf8eeb99],[883997877,0xe19b48a8],[958139571,0xc5c95a63],[0x4ed8aa4a,0xe3418acb],[0x5b9cca4f,0x7763e373],[0x682e6ff3,0xd6b2b8a3],[0x748f82ee,0x5defb2fc],[0x78a5636f,0x43172f60],[0x84c87814,0xa1f0ab72],[0x8cc70208,442776044],[0x90befffa,593698344],[0xa4506ceb,0xde82bde9],[0xbef9a3f7,0xb2c67915],[0xc67178f2,0xe372532b],[0xca273ece,0xea26619c],[0xd186b8c7,566280711],[0xeada7dd6,0xcde0eb1e],[0xf57d4f7f,0xee6ed178],[0x6f067aa,0x72176fba],[0xa637dc5,0xa2c898a6],[289380356,0xbef90dae],[460393269,320620315],[685471733,587496836],[852142971,0x40c72493],[0x3c9ebe0a,365543100],[0x431d67c4,0x9c100d4c],[0x4cc5d4be,0xcb3e42b6],[0x597f299c,0xfc657e2a],[0x5fcb6fab,987167468],[0x6c44198c,0x4a475817]],Jc=[[0x6a09e667,0xf3bcc908],[0xbb67ae85,0x84caa73b],[0x3c6ef372,0xfe94f82b],[0xa54ff53a,0x5f1d36f1],[0x510e527f,0xade682d1],[0x9b05688c,725511199],[528734635,0xfb41bd6b],[0x5be0cd19,327033209]];function Yc(e,t,n){return n===32?[0|t,0|e]:n<32?[e>>>n|t<<32-n,t>>>n|e<<32-n]:[t>>>n-32|e<<64-n,e>>>n-32|t<<64-n]}function Xc(e,t,n){return n<32?[e>>>n,t>>>n|e<<32-n]:[0,e>>>n-32]}function Zc(e,t,n,r){let i=(t>>>0)+(r>>>0);return[e+n+(i/4294967296|0)|0,0|i]}function Qc(e){let t=e.length,n=Math.floor(t/536870912),r=t<<3>>>0,i=128*Math.ceil((t+17)/128),a=new Uint8Array(i);a.set(e),a[t]=128;let o=new DataView(a.buffer);o.setUint32(i-8,n),o.setUint32(i-4,r);let s=Jc.map(e=>[e[0],e[1]]),c=Array(160);for(let e=0;e<i;e+=128){for(let t=0;t<16;t++)c[2*t]=o.getUint32(e+8*t),c[2*t+1]=o.getUint32(e+8*t+4);for(let e=16;e<80;e++){let t=c[2*(e-15)],n=c[2*(e-15)+1],[r,i]=Yc(t,n,1),[a,o]=Yc(t,n,8),[s,l]=Xc(t,n,7),u=r^a^s,d=i^o^l,f=c[2*(e-2)],p=c[2*(e-2)+1],[m,h]=Yc(f,p,19),[g,_]=Yc(f,p,61),[v,y]=Xc(f,p,6),b=m^g^v,x=h^_^y,[S,C]=Zc(c[2*(e-16)],c[2*(e-16)+1],u,d);[S,C]=Zc(S,C,c[2*(e-7)],c[2*(e-7)+1]),[S,C]=Zc(S,C,b,x),c[2*e]=S,c[2*e+1]=C}let[t,n]=s[0],[r,i]=s[1],[a,l]=s[2],[u,d]=s[3],[f,p]=s[4],[m,h]=s[5],[g,_]=s[6],[v,y]=s[7];for(let e=0;e<80;e++){let[o,s]=Yc(f,p,14),[b,x]=Yc(f,p,18),[S,C]=Yc(f,p,41),w=o^b^S,ee=s^x^C,te=f&m^~f&g,ne=p&h^~p&_,[re,T]=Zc(v,y,w,ee);[re,T]=Zc(re,T,te,ne),[re,T]=Zc(re,T,qc[e][0],qc[e][1]),[re,T]=Zc(re,T,c[2*e],c[2*e+1]);let[ie,ae]=Yc(t,n,28),[oe,se]=Yc(t,n,34),[E,D]=Yc(t,n,39),[ce,le]=Zc(ie^oe^E,ae^se^D,t&r^t&a^r&a,n&i^n&l^i&l);v=g,y=_,g=m,_=h,m=f,h=p,[f,p]=Zc(u,d,re,T),u=a,d=l,a=r,l=i,r=t,i=n,[t,n]=Zc(re,T,ce,le)}s[0]=Zc(s[0][0],s[0][1],t,n),s[1]=Zc(s[1][0],s[1][1],r,i),s[2]=Zc(s[2][0],s[2][1],a,l),s[3]=Zc(s[3][0],s[3][1],u,d),s[4]=Zc(s[4][0],s[4][1],f,p),s[5]=Zc(s[5][0],s[5][1],m,h),s[6]=Zc(s[6][0],s[6][1],g,_),s[7]=Zc(s[7][0],s[7][1],v,y)}let l=new Uint8Array(64),u=new DataView(l.buffer);for(let e=0;e<8;e++)u.setUint32(8*e,s[e][0]>>>0),u.setUint32(8*e+4,s[e][1]>>>0);return l}var $c=864e5,el=Date.UTC(2025,0,1),tl=Object.assign(Object.create(null),{community:!0,commercial:!0}),nl=Object.create(null),rl=[];function il(e){let t=``;for(let n=0;n<e.length;n++)t+=(256|e[n]).toString(16).slice(1);return t}function al(e,t,n={}){return ic({valid:e===`active`||e===`grace`,status:e,message:Kc(e,t)},n)}function ol(e){return e.tier===`community`}function sl(e,t){return ac(this,null,function*(){let n=t.productLabel;if(typeof e!=`string`||e.length>2048||!e.includes(`.`))return al(`invalid`,n);let r=e.split(`.`);if(r.length!==2)return al(`invalid`,n);let[i,a]=r,o;try{o=function(e){let t=0,n=()=>{for(;t<e.length&&sc(e[t]);)t++},r=n=>{if(e.substr(t,n.length)!==n)throw new oc(`Unexpected token`);t+=n.length},i=()=>{let n=``;for(;;){if(t>=e.length)throw new oc(`Unterminated string`);let r=e[t++];if(r===`\"`)return n;if(r<` `)throw new oc(`Control character in string`);if(r!==`\\\\`){n+=r;continue}let i=e[t++];switch(i){case`\"`:case`\\\\`:case`/`:n+=i;break;case`b`:n+=`\\b`;break;case`f`:n+=`\\f`;break;case`n`:n+=`\n"
    "`;break;case`r`:n+=`\\r`;break;case`t`:n+=`\t`;break;case`u`:{let r=lc(e[t])<<12|lc(e[t+1])<<8|lc(e[t+2])<<4|lc(e[t+3]);t+=4,n+=String.fromCharCode(r);break}default:throw new oc(`Bad escape`)}}},a=o=>{if(o>16)throw new oc(`Too deep`);n();let s=e[t];if(s===void 0)throw new oc(`Unexpected end`);if(s===`{`){t++;let r={};if(n(),e[t]===`}`)return t++,r;for(;;){if(n(),e[t]!==`\"`)throw new oc(`Expected key`);t++;let s=i();if(s===`__proto__`||Object.prototype.hasOwnProperty.call(r,s))throw new oc(`Bad key`);if(n(),e[t]!==`:`)throw new oc(`Expected colon`);if(t++,r[s]=a(o+1),n(),e[t]!==`,`){if(e[t]===`}`)return t++,r;throw new oc(`Expected , or }`)}t++}}if(s===`[`){t++;let r=[];if(n(),e[t]===`]`)return t++,r;for(;;){if(r.push(a(o+1)),n(),e[t]!==`,`){if(e[t]===`]`)return t++,r;throw new oc(`Expected , or ]`)}t++}}if(s===`\"`)return t++,i();if(s===`t`)return r(`true`),!0;if(s===`f`)return r(`false`),!1;if(s===`n`)return r(`null`),null;if(s===`-`||cc(s))return(()=>{let n=t;if(e[t]===`-`&&t++,e[t]===`0`)t++;else{if(!cc(e[t]))throw new oc(`Bad number`);for(;cc(e[t]);)t++}if(e[t]===`.`){if(t++,!cc(e[t]))throw new oc(`Bad number`);for(;cc(e[t]);)t++}if(e[t]===`e`||e[t]===`E`){if(t++,e[t]!==`+`&&e[t]!==`-`||t++,!cc(e[t]))throw new oc(`Bad number`);for(;cc(e[t]);)t++}return Number(e.slice(n,t))})();throw new oc(`Unexpected token`)},o=a(0);if(n(),t!==e.length)throw new oc(`Trailing characters`);return o}(function(e){let t=[],n=0;for(;n<e.length;){let r=e[n++];if(r<128){t.push(r);continue}let i,a,o;if(r>=194&&r<=223)i=31&r,a=1,o=128;else if(r>=224&&r<=239)i=15&r,a=2,o=2048;else{if(!(r>=240&&r<=244))throw new oc(`Invalid UTF-8`);i=7&r,a=3,o=65536}if(n+a>e.length)throw new oc(`Invalid UTF-8`);for(let t=0;t<a;t++){let t=e[n++];if((192&t)!=128)throw new oc(`Invalid UTF-8`);i=i<<6|63&t}if(i<o||i>1114111||i>=55296&&i<=57343)throw new oc(`Invalid UTF-8`);i>=65536?(i-=65536,t.push(55296|i>>10,56320|1023&i)):t.push(i)}let r=``;for(let e=0;e<t.length;e+=4096)r+=String.fromCharCode.apply(null,t.slice(e,e+4096));return r}(dc(i)))}catch{return al(`invalid`,n)}if(!o||typeof o!=`object`||Array.isArray(o))return al(`invalid`,n);let s=o,c=e=>Object.prototype.hasOwnProperty.call(s,e)?s[e]:void 0,l={id:c(`id`),product:c(`product`),tier:c(`tier`),type:c(`type`),iat:c(`iat`),exp:c(`exp`)};if(typeof l.product!=`string`||typeof l.type!=`string`||!Number.isFinite(l.exp)||!Number.isFinite(l.iat)||typeof l.id!=`string`||l.tier!==void 0&&(typeof l.tier!=`string`||!0!==tl[l.tier])||l.product===`primeui`&&l.tier===void 0)return al(`invalid`,n);let u,d,f;try{u=dc(a),d=new TextEncoder().encode(i)}catch{return al(`invalid`,n)}try{f=function(e){if(!/^[0-9a-fA-F]*$/.test(e))throw Error(`Invalid hex character`);let t=new Uint8Array(32);for(let n=0;n<t.length;n++)t[n]=parseInt(e.slice(2*n,2*n+2),16);return t}(`dae75e66b9f59bebf87d4bb29ca6494f37deccfcc2b132b98ee159ee7505373b`)}catch{return al(`invalid`,n)}let p=!1;try{p=yield function(e,t,n){return ac(this,null,function*(){if(!function(e,t,n){let r=il(n)+`:`+il(e)+`:`+il(t),i=nl[r];if(!0===i||!1===i)return i;let a=function(e,t,n,r){if(e.length!==64||n.length!==32)return!1;let i=e.slice(32,64);if(!Vc(i))return!1;let a=Lc(n);if(!a||zc(a))return!1;let o=e.slice(0,32),s=Lc(o);if(!s||zc(s))return!1;let c=new Uint8Array(64+t.length);c.set(o,0),c.set(n,32),c.set(t,64);let l=function(e){let t=new Uint8Array(32);for(let n=e.length-1;n>=0;n--){let r=e[n];for(let e=0;e<32;e++){let n=256*t[e]+r;t[e]=255&n,r=n>>8}for(;r>0||!Vc(t);){let e=0;for(let n=0;n<32;n++){let r=t[n]-Bc[n]-e;e=+(r<0),t[n]=r+256*e}r-=e,r<0&&(r=0)}}return t}(r(c)),u=Ic(i,Rc);return f=Pc(s,Ic(l,a)),Oc(K((d=u).x,f.z),K(f.x,d.z))&&Oc(K(d.y,f.z),K(f.y,d.z));var d,f}(e,t,n,Qc);return rl.length>=32&&delete nl[rl.shift()],rl.push(r),nl[r]=!0===a,!0===a}(e,t,n))return!1;let r=yield function(e,t,n){return ac(this,null,function*(){let r=(typeof globalThis<`u`?globalThis:typeof self<`u`?self:typeof window<`u`?window:void 0)?.crypto?.subtle;if(r)try{let i=yield r.importKey(`raw`,n,{name:`Ed25519`},!1,[`verify`]);return yield r.verify({name:`Ed25519`},i,e,t)}catch{return}})}(e,t,n);return r===void 0||!0===r})}(u,d,f)}catch{return al(`tampered`,n,{payload:l})}if(!p)return al(`tampered`,n,{payload:l});if(!function(e,t){return e.product===t||!(!t.startsWith(`primeui-pro:`)||e.product!==`primeui`||e.tier!==`commercial`)}(l,t.product))return al(`wrong-product`,n,{payload:l});let m=1e3*l.exp,h=Date.now(),g=Math.floor((m-h)/$c),_=function(e){let t=function(e){if(typeof e==`number`)return Number.isFinite(e)?1e3*e:null;if(typeof e!=`string`||e===``)return null;let t=Date.parse(e);return Number.isNaN(t)?null:t}(e);return t!==null&&t>=el?t:null}(t.releaseDate);if(_===null&&!ol(l))return al(`invalid`,n,{daysUntilExpiry:g,payload:l});if(_!==null&&_>m)return al(`expired`,n,{daysUntilExpiry:g,payload:l});if(ol(l)){if(h>m+30*$c)return al(`expired`,n,{daysUntilExpiry:g,payload:l});if(h>m)return al(`grace`,n,{daysUntilExpiry:g,payload:l})}return al(`active`,n,{daysUntilExpiry:g,payload:l})})}function cl(e,t){let n=Object.prototype.hasOwnProperty.call(e,t)?e[t]:void 0;return typeof n==`string`?n:void 0}function ll(e,t){return{valid:!1,status:e,message:Kc(e,t)}}function ul(e,t){let n={};return{verify(t,r){return ac(this,null,function*(){let i=Gc(t),a=Wc(t),o=r?.releaseDate;if(!i)return ll(`invalid`,a);let s=cl(e,t),c=cl(e,`primeui`);if(s){let e=yield sl(s,ic({product:i,productLabel:a,releaseDate:o},n));if(e.valid||e.status!==`wrong-product`)return e}return c&&t!==`primeui`&&i.startsWith(`primeui-pro:`)?sl(c,ic({product:i,productLabel:a,releaseDate:o},n)):ll(s?`wrong-product`:`missing`,a)})},has(t){let n=Gc(t);return!!n&&(!!cl(e,t)||t!==`primeui`&&n.startsWith(`primeui-pro:`)&&!!cl(e,`primeui`))}}}var dl=null;function fl(e,t){if(!e)throw Error(`[@primeui/license-manager] registerLicense: keys argument is required.`);return dl=ul(e)}function pl(e,t){if(!dl){let t=Wc(e);return Promise.resolve({valid:!1,status:`unconfigured`,message:Kc(`unconfigured`,t)})}return dl.verify(e,t)}function ml(){let e=new Map,t={on(n,r){let i=e.get(n);return i?i.push(r):i=[r],e.set(n,i),t},off(n,r){let i=e.get(n);if(i){let e=i.indexOf(r);e!==-1&&i.splice(e,1)}return t},emit(t,...n){let r=e.get(t);r&&r.forEach(e=>{e(n[0])})},clear(){e.clear()}};return t}var hl=Object.defineProperty,gl=Object.getOwnPropertySymbols,_l=Object.prototype.hasOwnProperty,vl=Object.prototype.propertyIsEnumerable,yl=(e,t,n)=>t in e?hl(e,t,{enumerable:!0,configurable:!0,writable:!0,value:n}):e[t]=n,bl=(e,t)=>{for(var n in t||={})_l.call(t,n)&&yl(e,n,t[n]);if(gl)for(var n of gl(t))vl.call(t,n)&&yl(e,n,t[n]);return e};function xl(e){return e==null||e===``||Array.isArray(e)&&e.length===0||!(e instanceof Date)&&typeof e==`object`&&Object.keys(e).length===0}function Sl(e,t,n){if(e===t||e!==e&&t!==t)return!0;if(!e||!t||typeof e!=`object`||typeof t!=`object`)return!1;n||=new WeakMap;let r=n.get(e);if(r!=null&&r.has(t))return!0;r||n.set(e,r=new WeakSet),r.add(t);let i=Array.isArray(e),a=Array.isArray(t),o=!0;if(i&&a){if(e.length!==t.length)o=!1;else for(let r=e.length;r--!==0;)if(!Sl(e[r],t[r],n)){o=!1;break}}else if(i!==a)o=!1;else{let r=e instanceof Date,i=t instanceof Date;if(r!==i)o=!1;else if(r&&i)o=e.getTime()===t.getTime();else{let r=e instanceof RegExp,i=t instanceof RegExp;if(r!==i)o=!1;else if(r&&i)o=e.toString()===t.toString();else if(e instanceof Map||t instanceof Map){if(!(e instanceof Map&&t instanceof Map)||e.size!==t.size)o=!1;else for(let[r,i]of e)if(!t.has(r)||!Sl(i,t.get(r),n)){o=!1;break}}else if(e instanceof Set||t instanceof Set){if(!(e instanceof Set&&t instanceof Set)||e.size!==t.size)o=!1;else for(let n of e)if(!t.has(n)){o=!1;break}}else{let r=Object.keys(e),i=r.length;if(i!==Object.keys(t).length)o=!1;else{for(let e=i;e--!==0;)if(!Object.prototype.hasOwnProperty.call(t,r[e])){o=!1;break}if(o)for(let a=i;a--!==0;){let i=r[a];if(!Sl(e[i],t[i],n)){o=!1;break}}}}}}return o||r.delete(t),o}function Cl(e,t){return Sl(e,t)}function wl(e){return typeof e==`function`&&`call`in e&&`apply`in e}function q(e){return!xl(e)}function Tl(e,t){if(!e||!t)return null;let n=e;try{let e=n[t];if(q(e))return e}catch{}if(Object.keys(n).length){if(wl(t))return t(e);if(t.indexOf(`.`)===-1)return n[t];{let n=t.split(`.`),r=e;for(let e=0,t=n.length;e<t;++e){if(r==null)return null;r=r[n[e]]}return r}}return null}function El(e,t,n){return n?Tl(e,n)===Tl(t,n):Cl(e,t)}function Dl(e,t=!0){return e instanceof Object&&e.constructor===Object&&(t||Object.keys(e).length!==0)}var Ol=new Set([`__proto__`,`constructor`,`prototype`]);function kl(e,t,n,r=new WeakSet){let i=bl({},e);Object.keys(i).length===0&&!n.has(t)&&n.set(t,i);let a=!r.has(t);return a&&r.add(t),Object.keys(t).forEach(a=>{if(Ol.has(a))return;let o=a,s=t[o];Dl(s)&&o in e&&Dl(e[o])?i[o]=r.has(s)?n.get(s)??kl({},s,n,r):kl(e[o],s,n,r):Dl(s)?i[o]=n.get(s)??kl({},s,n,r):i[o]=s}),a&&r.delete(t),i}function Al(...e){return e.reduce((e,t)=>kl(e,t||{},new WeakMap),{})}function jl(e,...t){return wl(e)?e(...t):e}function Ml(e,t=!0){return typeof e==`string`&&(t||e!==``)}function Nl(e){return Ml(e)?e.replace(/(-|_)/g,``).toLowerCase():e}function Pl(e,t=``,n={}){let r=Nl(t).split(`.`),i=r.shift();return i?Dl(e)||Array.isArray(e)?Pl(jl(e[Object.keys(e).find(e=>Nl(e)===i)||``],n),r.join(`.`),n):void 0:jl(e,n)}function Fl(e,t=!0){return Array.isArray(e)&&(t||e.length!==0)}function Il(e){return q(e)&&!isNaN(e)}function Ll(e,t){if(t){t.lastIndex=0;let n=t.test(e);return t.lastIndex=0,n}return!1}function Rl(...e){return Al(...e)}function zl(e,t){let n=0;for(;t-1-n>=0&&e[t-1-n]===`\\\\`;)n++;return n%2==1}function Bl(e){return e.replace(/[\\r\\n\\t]+/g,``).replace(/ {2,}/g,` `).replace(/ ([{:}]) /g,`$1`).replace(/([;,]) /g,`$1`).replace(/ !/g,`!`).replace(/: /g,`:`)}function Vl(e){if(!e)return e;let t=``,n=``,r=0;for(;r<e.length;){let i=e[r];if(i===`/`&&e[r+1]===`*`){let t=e.indexOf(`*/`,r+2);r=t===-1?e.length:t+2}else if(i===`\"`||i===`'`){t+=Bl(n),n=``;let a=r+1;for(;a<e.length&&(e[a]!==i||zl(e,a));)a++;t+=e.slice(r,Math.min(a+1,e.length)),r=a+1}else n+=i,r++}return(t+Bl(n)).trim()}function Hl(e={},t=``){return Object.entries(e).reduce((e,[n,r])=>{let i=t?`${t}.${n}`:n;return Dl(r)?e=e.concat(Hl(r,i)):e.push(i),e},[])}function Ul(e){return Ml(e,!1)?e[0].toUpperCase()+e.slice(1):e}function Wl(e){return Ml(e)?e.replace(/(_)/g,`-`).replace(/([a-z])([A-Z])/g,`$1-$2`).toLowerCase():e}function Gl(e){return Ml(e)?e.replace(/[A-Z]/g,(e,t)=>t===0?e:`.`+e.toLowerCase()).toLowerCase():e}function Kl(...e){let t=[];for(let n=0;n<e.length;n++){let r=e[n];if(!r)continue;let i=typeof r;if(i===`string`||i===`number`)t.push(r);else if(i===`object`){let e=Array.isArray(r)?[Kl(...r)]:Object.entries(r).map(([e,t])=>t?e:void 0);t=e.length?t.concat(e.filter(e=>!!e)):t}}return t.join(` `).trim()}var ql,Jl=e=>e.replace(/[.*+?^${}()|[\\]\\\\]/g,`\\\\$&`);function Yl(e){let{prefix:t,from:n=`p`,keep:r=[]}=typeof e==`object`&&e?e:{prefix:e};return{prefix:t&&t!==n?t:void 0,from:n,keep:r}}function Xl(e,t,n){let r=`${t}\n"
    "${e}\n"
    "${n.join(`\n"
    "`)}`;ql??=new Map;let i=ql.get(r);if(!i){let a=n.length?`(?!${Jl(t)}-(?:${n.map(Jl).join(`|`)})(?!\\\\w))`:``,o=`(?!${Jl(`${e}-`)})${a}`,s=Jl(`${t}-`);i={token:RegExp(`(^|\\\\s)${o}${s}(?=[a-z])`,`g`),dot:RegExp(`\\\\.${o}${s}(?=[a-z])`,`g`),attribute:/\\[\\s*class\\s*([~|^$*]?=)\\s*(?:\"([^\"]*)\"|'([^']*)'|([^\\s\"'\\]]+))/gi,value:RegExp(`(^|\\\\s)${o}${s}(?=[a-z]|$)`,`g`)},ql.size>32&&ql.clear(),ql.set(r,i)}return i}function Zl(e,...t){let n=Kl(...t),{prefix:r,from:i,keep:a}=Yl(e);return!n||!r?n:n.replace(Xl(r,i,a).token,`$1${r}-`)}function Ql(e,t){let{prefix:n,from:r,keep:i}=Yl(e);if(!t||!n)return t;let{dot:a,attribute:o,value:s}=Xl(n,r,i),c=e=>e.replace(s,`$1${n}-`);return t.replace(a,`.${n}-`).replace(o,(e,t,n,r,i)=>{let a=n??r??i??``,o=n===void 0?r===void 0?``:`'`:`\"`;return e.slice(0,e.length-a.length-o.length*2)+o+c(a)+o})}function $l(e,t){return e?e.classList?e.classList.contains(t):RegExp(`(^| )`+t+`( |$)`,`gi`).test(e.className):!1}function eu(e,t){if(e&&t){let n=t=>{$l(e,t)||(e.classList?e.classList.add(t):e.className+=` `+t)};[t].flat().filter(Boolean).forEach(e=>e.split(` `).forEach(n))}}function tu(){return window.innerWidth-document.documentElement.offsetWidth}function nu(e){typeof e==`string`?eu(document.body,e||`p-overflow-hidden`):(e!=null&&e.variableName&&document.body.style.setProperty(e.variableName,tu()+`px`),eu(document.body,e?.className||`p-overflow-hidden`))}function ru(e,t){if(e&&t){let n=t=>{e.classList?e.classList.remove(t):e.className=e.className.replace(RegExp(`(^|\\\\b)`+t.split(` `).join(`|`)+`(\\\\b|$)`,`gi`),` `)};[t].flat().filter(Boolean).forEach(e=>e.split(` `).forEach(n))}}function iu(e){typeof e==`string`?ru(document.body,e||`p-overflow-hidden`):(e!=null&&e.variableName&&document.body.style.removeProperty(e.variableName),ru(document.body,e?.className||`p-overflow-hidden`))}function au(){let e=window,t=document,n=t.documentElement,r=t.getElementsByTagName(`body`)[0];return{width:e.innerWidth||n.clientWidth||r.clientWidth,height:e.innerHeight||n.clientHeight||r.clientHeight}}function ou(e){return e?Math.abs(e.scrollLeft):0}var su=/expression\\s*\\(|url\\s*\\(\\s*['\"]?\\s*(?:javascript|vbscript):|@import\\s+['\"]?\\s*(?:javascript|vbscript|data):/i,cu=/url\\s*\\(\\s*['\"]?\\s*(data:[^'\")]*)/gi,lu=new Set([`href`,`src`,`xlink:href`,`action`,`formaction`]),uu=new Set([`http`,`https`,`mailto`,`tel`,`sms`,`ftp`,`ftps`,`blob`]),du=/^data:image\\/(?:png|gif|jpeg|jpg|webp|bmp|avif);base64,[a-z0-9+/=\\s]+$/i;function fu(e){if(typeof e!=`string`)return!1;if(su.test(e))return!0;cu.lastIndex=0;let t;for(;t=cu.exec(e);)if(!du.test(t[1].trim()))return!0;return!1}function pu(e){let t=``;for(let n of e){let e=n.charCodeAt(0);e<=31||e===127||/\\s/.test(n)||(t+=n)}return t}function mu(e,t){let n=pu(e),r=t.toLowerCase();if(n.startsWith(`#`)||n.startsWith(`/`)||n.startsWith(`./`)||n.startsWith(`../`)||n.startsWith(`?`))return!0;let i=(n.match(/^([a-z][a-z0-9+.-]*):/i)?.[1])?.toLowerCase();return i?i===`data`?(r===`src`||r===`xlink:href`)&&du.test(e.trim()):uu.has(i):!0}function hu(e,t){return typeof t==`string`&&lu.has(e.toLowerCase())&&!mu(t,e)}function gu(e,t){return e.toLowerCase()===`srcdoc`&&typeof t==`string`&&/<\\s*script\\b|on\\w+\\s*=|javascript:|data:text\\/html/i.test(t)}function _u(e){return e.startsWith(`--`)?e:e.replace(/([a-z])([A-Z])/g,`$1-$2`).toLowerCase()}function vu(e,t,n={}){n.clear&&(e.style.cssText=``),t.forEach(t=>{let n=t.indexOf(`:`);if(n<0)return;let r=t.slice(0,n).trim(),i=t.slice(n+1).trim();if(!r||fu(i))return;let a=``;/!\\s*important$/i.test(i)&&(i=i.replace(/!\\s*important$/i,``).trim(),a=`important`),e.style.setProperty(r,i,a)})}function yu(e,t){let n=0;for(;t-1-n>=0&&e[t-1-n]===`\\\\`;)n++;return n%2==1}function bu(e){let t=[],n=0,r=``,i=0;for(let a=0;a<e.length;a++){let o=e[a];r?o===r&&!yu(e,a)&&(r=``):o===`'`||o===`\"`?r=o:o===`(`?i++:o===`)`?i=Math.max(0,i-1):o===`;`&&i===0&&(t.push(e.slice(n,a)),n=a+1)}return t.push(e.slice(n)),t}function xu(e,t,n={}){typeof t==`string`?vu(e,bu(t),n):(n.clear&&(e.style.cssText=``),Object.entries(t).forEach(([t,n])=>{if(n==null||fu(n))return;let r=String(n),i=``;/!\\s*important$/i.test(r)&&(r=r.replace(/!\\s*important$/i,``).trim(),i=`important`),e.style.setProperty(_u(t),r,i)}))}function Su(e,t){e&&(typeof t==`string`?xu(e,t,{clear:!0}):xu(e,t||{}))}function Cu(e,t){if(e instanceof HTMLElement){let n=e.offsetWidth;if(t){let t=getComputedStyle(e);n+=parseFloat(t.marginLeft)+parseFloat(t.marginRight)}return n}return 0}function wu(e){if(e){let t=e.parentNode;return t&&t instanceof ShadowRoot&&t.host&&(t=t.host),t}return null}function Tu(e){return!!(e!=null&&e.nodeName&&wu(e))}function Eu(e){return typeof Element<`u`?e instanceof Element:typeof e==`object`&&!!e&&e.nodeType===1&&typeof e.nodeName==`string`}function Du(e,t,n){if(typeof n!=`function`&&!(typeof n==`object`&&n&&`handleEvent`in n))return;let r=e,i=r._pListeners||=[],a=!1;for(let r=i.length-1;r>=0;r--)i[r][0]===t&&(i[r][1]===n?a=!0:(e.removeEventListener(t,i[r][1]),i.splice(r,1)));a||(e.addEventListener(t,n),i.push([t,n]))}function Ou(){if(window.getSelection){let e=window.getSelection()||{};e.empty?e.empty():e.removeAllRanges&&e.rangeCount&&e.rangeCount>0&&e.getRangeAt&&e.getRangeAt(0).getClientRects().length>0&&e.removeAllRanges()}}function ku(e,t={}){if(Eu(e)){let n=e?.$attrs,r=(e,t)=>{let i=n!=null&&n[e]?[n[e]]:[];return[t].flat().reduce((t,n)=>{if(n!=null){let i=typeof n;if(i===`string`||i===`number`)t.push(n);else if(i===`object`){let i=Array.isArray(n)?r(e,n):Object.entries(n).map(([t,n])=>e===`style`&&(n||n===0)?`${t.replace(/([a-z])([A-Z])/g,`$1-$2`).toLowerCase()}:${n}`:n?t:void 0);t=i.length?t.concat(i.filter(e=>!!e)):t}}return t},i)},i=t=>{vu(e,r(`style`,t))},a=e;Object.entries(t).forEach(([t,n])=>{if(n!=null){let o=t.match(/^on(.+)/);if(o)Du(e,o[1].toLowerCase(),n);else if(t===`p-bind`||t===`pBind`)ku(e,n);else if(t===`style`)i(n),a.$attrs=a.$attrs||{},a.$attrs[t]=e.style.cssText;else{if(hu(t,n)||gu(t,n))return;n=t===`class`?[...new Set(r(`class`,n))].join(` `).trim():n,a.$attrs=a.$attrs||{},a.$attrs[t]=n,e.setAttribute(t,n)}}})}}function Au(e,t={},...n){if(e){let r=document.createElement(e);return ku(r,t),r.append(...n),r}}function ju(e){return(e??``).replace(/<\\/(style)/gi,`<\\\\/$1`)}function Mu(e){return String(e).replace(/&/g,`&amp;`).replace(/\"/g,`&quot;`).replace(/</g,`&lt;`).replace(/>/g,`&gt;`)}function Nu(e={}){return Object.keys(e).filter(e=>/^[^\\s\"'<>/=]+$/.test(e)).map(t=>`${t}=\"${Mu(e[t])}\"`)}function Pu(e,t){return Eu(e)?Array.from(e.querySelectorAll(t)):[]}function Fu(e){var t;if(e&&e.nodeType!==9){let t=e.getRootNode?.call(e);if(t?.nodeType===9||t?.nodeType===11)return t.activeElement??null;e=void 0}let n=(e??(typeof document>`u`?void 0:document))?.activeElement??null;for(;(t=n?.shadowRoot)!=null&&t.activeElement;)n=n.shadowRoot.activeElement;return n}function Iu(e,t){e&&Fu(e)!==e&&e.focus(t)}function Lu(e,t){if(Eu(e)){let n=e.getAttribute(t);return n!==null&&n.trim()!==``&&!isNaN(n)?+n:n===`true`||n===`false`?n===`true`:n}}function Ru(e,t=``){let n=Pu(e,`button:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            [href]:not([tabindex = \"-1\"]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            input:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            select:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            textarea:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            [tabIndex]:not([tabIndex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            [contenteditable]:not([tabIndex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t}`),r=[];for(let e of n){let t=getComputedStyle(e);t.display!=`none`&&t.visibility!=`hidden`&&r.push(e)}return r}function zu(e,t){let n=Ru(e,t);return n.length>0?n[0]:null}function Bu(e){if(e){let t=e.offsetHeight,n=getComputedStyle(e);return t-=parseFloat(n.paddingTop)+parseFloat(n.paddingBottom)+parseFloat(n.borderTopWidth)+parseFloat(n.borderBottomWidth),t}return 0}function Vu(e,t){let n=Ru(e,t);return n.length>0?n[n.length-1]:null}function Hu(e){if(e){let t=e.getBoundingClientRect();return{top:t.top+(window.pageYOffset||document.documentElement.scrollTop||document.body.scrollTop||0),left:t.left+(window.pageXOffset||ou(document.documentElement)||ou(document.body)||0)}}return{top:`auto`,left:`auto`}}function Uu(e,t){if(e){let n=e.offsetHeight;if(t){let t=getComputedStyle(e);n+=parseFloat(t.marginTop)+parseFloat(t.marginBottom)}return n}return 0}function Wu(){if(window.getSelection)return window.getSelection().toString();if(document.getSelection)return document.getSelection().toString()}function Gu(e){let t=(e?.getRootNode)?.call(e);return t&&t.nodeType===11&&`host`in t?t:null}function Ku(e){if(e){let t=e.offsetWidth,n=getComputedStyle(e);return t-=parseFloat(n.paddingLeft)+parseFloat(n.paddingRight)+parseFloat(n.borderLeftWidth)+parseFloat(n.borderRightWidth),t}return 0}function qu(){return!!(typeof window<`u`&&window.document&&window.document.createElement)}function Ju(e,t=``){return Eu(e)?e.matches(`button:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            [href]:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            input:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            select:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            textarea:not([tabindex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            [tabIndex]:not([tabIndex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t},\n"
    "            [contenteditable]:not([tabIndex = \"-1\"]):not([disabled]):not([style*=\"display:none\"]):not([hidden])${t}`):!1}function Yu(e,t=``,n){if(Eu(e)&&n!=null){let r=t.toLowerCase();if(/^on[a-z]/.test(r)){Du(e,r.slice(2),n);return}if(r===`style`){typeof n==`string`?xu(e,n,{clear:!0}):typeof n==`object`&&xu(e,n);return}if(hu(t,n)||gu(t,n))return;e.setAttribute(t,n)}}function Xu(e){return`\"${String(e).replace(/[\"\\\\]/g,`\\\\$&`).replace(/[\\n\\r\\f]/g,e=>`\\\\${e.charCodeAt(0).toString(16)} `)}\"`}var Zu={};function Qu(e=`pui_id_`){return Object.hasOwn(Zu,e)||(Zu[e]=0),Zu[e]++,`${e}${Zu[e]}`}function $u(){let e=[],t=(t,n,r=999)=>{let a=i(t,n,r),o=a.value+(a.key===t?0:r)+1;return e.push({key:t,value:o}),o},n=t=>{e=e.filter(e=>e.value!==t)},r=(e,t)=>i(e,t).value,i=(t,n,r=0)=>[...e].reverse().find(e=>n?!0:e.key===t)||{key:t,value:r},a=e=>e&&parseInt(e.style.zIndex,10)||0;return{get:a,set:(e,n,r)=>{n&&(n.style.zIndex=String(t(e,!0,r)))},clear:e=>{e&&(n(a(e)),e.style.zIndex=``)},getCurrent:e=>r(e,!1)}}var ed=$u(),td=Object.defineProperty,nd=Object.defineProperties,rd=Object.getOwnPropertyDescriptors,id=Object.getOwnPropertySymbols,ad=Object.prototype.hasOwnProperty,od=Object.prototype.propertyIsEnumerable,sd=(e,t,n)=>t in e?td(e,t,{enumerable:!0,configurable:!0,writable:!0,value:n}):e[t]=n,cd=(e,t)=>{for(var n in t||={})ad.call(t,n)&&sd(e,n,t[n]);if(id)for(var n of id(t))od.call(t,n)&&sd(e,n,t[n]);return e},ld=(e,t)=>nd(e,rd(t)),ud=(e,t)=>{var n={};for(var r in e)ad.call(e,r)&&t.indexOf(r)<0&&(n[r]=e[r]);if(e!=null&&id)for(var r of id(e))t.indexOf(r)<0&&od.call(e,r)&&(n[r]=e[r]);return n},dd=ml(),fd=/{([^{}]*)}/g,pd=/(?:^|\\D)(\\d+\\s+[+*/-]\\s+\\d+)/g,md=/var\\((?:(?!var\\()[^)])+\\)/g;function hd(e){return Ml(e)?e.replace(/[A-Z]/g,(e,t)=>t===0?e:`.`+e.toLowerCase()).toLowerCase():e}function gd(e){return Dl(e)&&Object.prototype.hasOwnProperty.call(e,`$value`)&&Object.prototype.hasOwnProperty.call(e,`$type`)?e.$value:e}function _d(e){return/[^\\w-]/.test(e)?e.replace(/ /g,``).replace(/[^\\w]/g,`-`):e}function vd(e=``,t=``){return _d(`${Ml(e,!1)&&Ml(t,!1)?`${e}-`:e}${t}`)}function yd(e=``,t=``){return`--${vd(e,t)}`}function bd(e=``){let t=0;for(let n=0;n<e.length;n++){let r=e.charCodeAt(n);r!==123&&r!==125||t++}return t%2!=0}var xd=e=>e.indexOf(`\\r`)===-1&&e.indexOf(`\\f`)===-1?e:e.replace(/\\r\\n?|\\f/g,`\n"
    "`),Sd=e=>e===32||e===9||e===10||e===12||e===13,Cd=e=>e>=48&&e<=57||(32|e)>=97&&(32|e)<=102,wd=e=>e>=128||e===45||e===95||e>=48&&e<=57||(32|e)>=97&&(32|e)<=122;function Td(e){if(e.indexOf(`\\0`)!==-1)return!1;let t=xd(e),n=t.length,r=0,i=0,a=!1,o=0;for(;o<n;){let e=t[o++];if(e===`\\\\`){if(o>=n)return!1;let e=0;for(;e<6&&Cd(t.charCodeAt(o));)o++,e++;e?Sd(t.charCodeAt(o))&&o++:o++,a=!0}else if(e===`\"`||e===`'`)for(;;){if(o>=n)return!1;let r=t[o++];if(r===e)break;if(r===`\\\\`)o++;else if(r===`\n"
    "`||r===`\\r`||r===`\\f`)return!1}else if(e===`(`){if(a)return!1;if((32|t.charCodeAt(o-2))==108&&(32|t.charCodeAt(o-3))==114&&(32|t.charCodeAt(o-4))==117&&!wd(t.charCodeAt(o-5))&&t[o-5]!==`#`&&t[o-5]!==`@`){let e=o;for(;e<n&&Sd(t.charCodeAt(e));)e++;if(t[e]!==`\"`&&t[e]!==`'`){for(;;){if(e>=n)return!1;let r=t.charCodeAt(e++);if(r===41)break;if(Sd(r)){for(;e<n&&Sd(t.charCodeAt(e));)e++;if(t.charCodeAt(e++)!==41)return!1;break}if(r===34||r===39||r===40||r<=8||r===11||r>=14&&r<=31||r===127)return!1;if(r===92){if(e>=n||t.charCodeAt(e)===10)return!1;let r=0;for(;r<6&&Cd(t.charCodeAt(e));)e++,r++;r?Sd(t.charCodeAt(e))&&e++:e++}}o=e;continue}}if(i++>29)return!1;r<<=1}else if(e===`[`){if(i++>29)return!1;r=r<<1|1}else if(e===`)`||e===`]`){if(i--<1||(1&r)!=+(e===`]`))return!1;r>>=1}else if(e===`/`&&t[o]===`*`){let e=t.indexOf(`*/`,o+1);if(e<0)return!1;o=e+2}else{if(e===`;`||e===`{`||e===`}`||e===`<`)return!1;wd(t.charCodeAt(o-1))||(a=!1)}}return i===0}function Ed(e,t=``,n=``,r=[],i){if(Ml(e)){if(e.length>1e5)return;let t=e.trim();if(bd(t))return;if(Ll(t,fd)){let e=t.replace(fd,e=>`var(${yd(n,Wl(e.replace(/{|}/g,``).split(`.`).filter(e=>!r.some(t=>Ll(e,t))).join(`-`)))}${q(i)?`, ${i}`:``})`);return Td(e)?Ll(e.replace(md,`0`),pd)?`calc(${e})`:e:void 0}return Td(t)?t:void 0}if(Il(e))return e}function Dd(e,t,n){Ml(t,!1)&&e.push(`${t}:${n};`)}function Od(e,t){return e?`${e}{${t}}`:``}var kd,Ad=[`icon`];function jd(e,t){if(!t||t===`p`||typeof e!=`string`||!e)return e;let n=/^p-[a-z]/.test(t)?`p\\\\-${t.slice(2)}`:t,{css:r,attribute:i}=kd??(()=>{let e=`(?!(?:${Ad.join(`|`)})(?!\\\\w))`,t=new RegExp(String.raw`\\/\\*[\\s\\S]*?(?:\\*\\/|$)|\"(?:[^\"\\\\\\n\\r\\f]|\\\\[\\s\\S])*\"?|'(?:[^'\\\\\\n\\r\\f]|\\\\[\\s\\S])*'?|\\\\[\\s\\S]|(?:^|[^\\w\\\\-])[uU][rR][lL]\\((?!\\s*[\"'])[^)]*\\)?|(\\.p-${e}(?=[a-z]))|(\\[\\s*[cC][lL][aA][sS][sS]\\s*[~^*]=\\s*(?:\"[ \\t]*p-(?:[^\"\\\\\\n\\r\\f]|\\\\[\\s\\S])*\"?|'[ \\t]*p-(?:[^'\\\\\\n\\r\\f]|\\\\[\\s\\S])*'?|p-))`,`g`);return kd??={css:t,attribute:new RegExp(String.raw`(=\\s*[\"']?[ \\t]*)p-${e}`)}})();return e.replace(r,(e,t,r)=>t?`.${n}-`:r?r.replace(i,(e,t)=>`${t}${n}-`):e)}function Md(e,t){let n=e.indexOf(`dt(`);if(n===-1)return e;let r=[];for(;n!==-1;){let t=1,i=e.indexOf(`dt(`,n+3),a=e.indexOf(`)`,n+3);for(;a!==-1;)if(i!==-1&&i<a)t++,i=e.indexOf(`dt(`,i+3);else{if(--t===0)break;a=e.indexOf(`)`,a+1)}if(a===-1)break;r.push([n,a]),n=e.indexOf(`dt(`,a+1)}if(!r.length)return e;let i=Array(r.length);for(let n=r.length-1;n>=0;n--){let[a,o]=r[n];i[n]=String(t(...Nd(e.slice(a+3,o),t)))}let a=``,o=0;for(let t=0;t<r.length;t++)a+=e.slice(o,r[t][0])+i[t],o=r[t][1]+1;return a+e.slice(o)}function Nd(e,t){let n=[],r=0,i=null,a=0;for(let o=0;o<=e.length;o++){let s=e[o];if(s!==`\"`&&s!==`'`&&s!==\"`\"||e[o-1]===`\\\\`||(i=i===s?null:s),!i&&(s===`(`&&a++,s===`)`&&a--,(s===`,`||o===e.length)&&a===0)){let i=e.slice(r,o).trim();n.push(i.startsWith(`dt(`)?Md(i,t):Pd(i)),r=o+1}}return n}function Pd(e){let t=e[0];if((t===`\"`||t===`'`||t===\"`\")&&e[e.length-1]===t)return e.slice(1,-1);let n=Number(e);return isNaN(n)?e:n}var Fd=`primeui.base`;function Id(e,t){let n=t?.replace(/^@layer\\s*/,``).replace(/;\\s*$/,``).trim();if(e&&n){let t=n.split(`,`).map(e=>e.trim()),r=t.indexOf(e.slice(0,e.lastIndexOf(`.`)));if(r>0)return t.splice(r+1,0,e),`@layer ${t.join(`,`)};`}let r=[e,n].filter(q).join(`,`);return q(r)?`@layer ${r};`:t}var Ld={variable:{prefix:`p`,selector:`:root,:host`,excludedKeyRegex:/^(primitive|semantic|components|directives|variables|colorscheme|light|dark|common|root|states|extend|css)$/gi},options:{prefix:`p`,darkModeSelector:`system`,cssLayer:!1,cssVariables:!0,scoped:!1}},Rd=(e,t,n)=>({name:t,theme:e.theme,params:n,defaults:e.defaults,region:e._region(),set:{layerNames:e.setLayerNames.bind(e)},dt:e._dt}),zd=/^[A-Za-z_][\\w-]*$/,Bd=e=>{if(e!==void 0&&e!==``&&(typeof e!=`string`||!zd.test(e)))throw TypeError(`[primeuix] classPrefix takes letters, digits, \"_\" or \"-\".`)},Vd=new class{constructor(e){this.defaults=Ld,this._theme=void 0,this._layerNames=new Set,this._loadedStyleNames=new Set,this._loadingStyles=new Set,this._tokens={},this._scopedTokenPaths=new Set;for(let e=Object.getPrototypeOf(this);e&&e!==Object.prototype;e=Object.getPrototypeOf(e))for(let t of Object.getOwnPropertyNames(e))t===`constructor`||Object.prototype.hasOwnProperty.call(this,t)||Object.defineProperty(this,t,ld(cd({},Object.getOwnPropertyDescriptor(e,t)),{enumerable:!0}));this.service=e}static get defaults(){return Ld}_styleId(){return this.key?this.styleName.bind(this):void 0}_region(){}styleName(e){let{prefix:t=`p`,classPrefix:n=`p`}=this.options,r=this.key??(n===`p`?``:`${t}-${n}`);return r?`${e}@${r}`:e}update(e={}){let{theme:t}=e;if(t){let e=cd(cd({},this.defaults.options),t.options);Bd(e.classPrefix),this._theme=ld(cd({},t),{options:e}),this._tokens=tf.createTokens(this.preset,this.defaults),this.resetCaches()}}get theme(){return this._theme}get preset(){return this.theme?.preset||{}}get options(){return this.theme?.options||{}}get tokens(){return this._tokens}hasScopedTokenPath(e){return this._scopedTokenPaths.has(e)}getScopedTokenPaths(){return[...this._scopedTokenPaths]}addScopedToken(e){let t=!1;return q(e)&&Hl(e).forEach(e=>{let n=Gl(e);this._scopedTokenPaths.has(n)||(this._scopedTokenPaths.add(n),t=!0)}),t}clearScopedTokenPaths(){this._scopedTokenPaths.clear()}getTheme(){return this.theme}setTheme(e){this.update({theme:e}),this.service.emit(`theme:change`,e)}getPreset(){return this.preset}setPreset(e){this._theme=ld(cd({},this.theme),{preset:e}),this._tokens=tf.createTokens(e,this.defaults),this.resetCaches(),this.service.emit(`preset:change`,e),this.service.emit(`theme:change`,this.theme)}getOptions(){return this.options}setOptions(e){Bd(e?.classPrefix),this._theme=ld(cd({},this.theme),{options:e}),this.resetStyleCaches(),this.service.emit(`options:change`,e),this.service.emit(`theme:change`,this.theme)}resetStyleCaches(){this.clearLoadedStyleNames(),this.clearLayerNames()}resetCaches(){this.resetStyleCaches(),this.clearScopedTokenPaths()}getLayerNames(){return[...this._layerNames]}setLayerNames(e){this._layerNames.add(e)}clearLayerNames(){this._layerNames.clear()}getLoadedStyleNames(){return this._loadedStyleNames}isStyleNameLoaded(e){return this._loadedStyleNames.has(e)}setLoadedStyleName(e){this._loadedStyleNames.add(e)}deleteLoadedStyleName(e){this._loadedStyleNames.delete(e)}clearLoadedStyleNames(){this._loadedStyleNames.clear()}getTokenValue(e){return tf.getTokenValue(this.tokens,e,this.defaults)}getCommon(e=``,t){return tf.getCommon(Rd(this,e,t))}getComponent(e=``,t){return tf.getPresetC(Rd(this,e,t))}getDirective(e=``,t){return tf.getPresetD(Rd(this,e,t))}getCustomPreset(e=``,t,n,r){let i=cd({},this._region());return n&&Object.assign(i,{selector:i.within?.call(i,n)??n,darkSelector:i.within?.call(i,n,!0)}),tf.getPreset(ld(cd({},Rd(this,e,r)),{preset:t,options:this.options,region:i,isScopedTokenPaths:!0}))}getLayerOrderCSS(e=``){return tf.getLayerOrder(e,this.options,{names:this.getLayerNames()},this.defaults)}transformCSS(e=``,t,n=`style`,r){return tf.transformCSS(e,t,r,n,this.options,{layerNames:this.setLayerNames.bind(this)},this.defaults,void 0,this._region())}getCommonStyleSheet(e=``,t,n={},r){return tf.getCommonStyleSheet(ld(cd({},Rd(this,e,t)),{props:n,styleId:r??this._styleId()}))}getStyleSheet(e,t,n={},r){return tf.getStyleSheet(ld(cd({},Rd(this,e,t)),{props:n,styleId:r??this._styleId()}))}onStyleMounted(e){this._loadingStyles.add(e)}onStyleUpdated(e){this._loadingStyles.add(e)}onStyleLoaded(e,{name:t}){this._loadingStyles.size&&(this._loadingStyles.delete(t),this.service.emit(`theme:${t}:load`,e),this._loadingStyles.size||this.service.emit(`theme:load`))}}(dd),Hd=(e,t,n,r,i,a)=>{if(typeof t!=`string`)return t??e.getTokenValue(n);if(fd.lastIndex=0,!fd.test(t))return t;let o=n.slice(0,n.indexOf(`.`));return Ed(t.replace(fd,t=>{let n=t.slice(1,-1),r=n.indexOf(`.`);if((r===-1?n:n.slice(0,r))!==o)return t;let i=e.getTokenValue(n);return i==null?t:`${i}`}),void 0,r,[i],a)},Ud=(e,t,n,r,i)=>{let a=((e,t)=>{let n=e.split(`.`),r=``;for(let e=0;e<n.length;e++){let i=hd(n[e]);t.lastIndex=0,t.test(i)||(r=r?`${r}.${i}`:i)}return r})(t,r),o=e.tokens,s=tf._caches.strict.get(o);s||tf._caches.strict.set(o,s=new Map);let c=typeof i!=`object`||!i,l=c&&i!=null?`${n}|${a}|${i}`:`${n}|${a}`,u=c?s.get(l):void 0;if(!(u!==void 0||c&&s.has(l))){let t=o[a]?.paths,d=t?.find(e=>e.scheme===`none`),f=t?.find(e=>e.scheme===`light`)??d,p=t?.find(e=>e.scheme===`dark`)??d;if(f&&p&&f!==p){let t=Hd(e,f.value,a,n,r,i),o=Hd(e,p.value,a,n,r,i);u=t===o?t:`light-dark(${t},${o})`}else u=Hd(e,(f??p)?.value,a,n,r,i);typeof u!=`string`||Td(u)||(u=void 0),c&&s.set(l,u)}return e.hasScopedTokenPath(a)?Ed(`{${a}}`,void 0,n,[r],u):u},Wd=e=>Gd(Vd,e),Gd=(e,t)=>{let n=e.getTheme(),r=`${qd(e,n,t,void 0,`variable`)??``}`;return{name:r.match(/--[\\w-]+/g)?.[0]??``,variable:r,value:qd(e,n,t,void 0,`value`)}},Kd=(e,t,n)=>qd(Vd,Vd.getTheme(),e,t,n),qd=(e,t={},n,r,i)=>{var a;if(!n)return``;let o=e.defaults,s=t?.options,c=o?.variable,l=s?.prefix??o?.options?.prefix,u=(a=s?.cssVariables??o?.options?.cssVariables)==null||a;if(i===`value`)return e.getTokenValue(n);if(xl(i)&&!u)return Ud(e,n,l,c.excludedKeyRegex,r);let d=typeof r==`object`&&r||!c.excludedKeyRegex?void 0:Xd(c.excludedKeyRegex),f=d&&`${l}\\0${n}\\0${r??``}\\0${r===void 0?0:typeof r==`number`?1:2}`,p=d?.get(f);return p===void 0&&!d?.has(f)&&(p=Ed(Ll(n,fd)?n:`{${n}}`,void 0,l,[c.excludedKeyRegex],r),d&&(d.size>=Jd&&d.clear(),d.set(f,p))),p},Jd=4096,Yd=new WeakMap,Xd=e=>{let t=Yd.get(e);return t||Yd.set(e,t=new Map),t},Zd=(...e)=>`${Kd(...e)??``}`;function Qd(e,...t){let n=Vd.getOptions()?.classPrefix;return e instanceof Array?jd(Md(e.reduce((e,n,r)=>e+n+(jl(t[r],{dt:Kd})??``),``),Zd),n):jd(jl(e,{dt:Kd}),n)}function $d(e,t={}){let n=Vd.defaults.variable,{prefix:r=n.prefix,selector:i=n.selector,excludedKeyRegex:a=n.excludedKeyRegex}=t,o=[],s=[],c=[{node:e,path:r}];for(;c.length;){let{node:e,path:t}=c.pop();for(let n of Object.keys(e)){let i=gd(e[n]),l=Ll(n,a)?vd(t):vd(t,Wl(n));if(Dl(i))c.push({node:i,path:l});else{let e=yd(l),t=Ed(i,l,r,[a]);t===void 0&&typeof i==`string`||Dd(s,e,t==null?t:`${t}`);let n=l;r&&n.startsWith(r+`-`)&&(n=n.slice(r.length+1)),o.push(n.replace(/-/g,`.`))}}}let l=s.join(``);return{value:s,tokens:o,declarations:l,css:Od(i,l)}}var ef=(...e)=>[...new Set(e.flatMap(e=>e??[]))],tf={_caches:{value:new WeakMap,strict:new WeakMap},regex:{rules:{class:{pattern:/^\\.([a-zA-Z][\\w-]*)$/,resolve(e){return{type:`class`,selector:e,matched:this.pattern.test(e.trim())}}},attr:{pattern:/^\\[(.*)\\]$/,resolve(e){return{type:`attr`,selector:`:root${e},${/^(\\[[^\\]]*\\])+$/.test(e.trim())?`:host(${e})`:`:host${e}`}`,matched:this.pattern.test(e.trim())}}},media:{pattern:/^@media (.*)$/,resolve(e){return{type:`media`,selector:e,matched:this.pattern.test(e.trim())}}},system:{pattern:/^system$/,resolve(e){return{type:`system`,selector:`@media (prefers-color-scheme: dark)`,matched:this.pattern.test(e.trim())}}},custom:{resolve:e=>({type:`custom`,selector:e,matched:!0})}},resolve(e){let t=Object.keys(this.rules).filter(e=>e!==`custom`).map(e=>this.rules[e]);return[e].flat().map(e=>t.map(t=>t.resolve(e)).find(e=>e.matched)??this.rules.custom.resolve(e))}},_toVariables:(e,t)=>$d(e,{prefix:t?.prefix}),getCommon({name:e=``,theme:t={},params:n,set:r,defaults:i,selector:a,region:o,dt:s}){let{preset:c,options:l}=t,u,d,f,p,m,h,g;if(q(c)){let{primitive:t,semantic:n,extend:_}=c,v=n||{},{colorScheme:y}=v,b=ud(v,[`colorScheme`]),x=_||{},{colorScheme:S}=x,C=ud(x,[`colorScheme`]),w=y||{},{dark:ee}=w,te=ud(w,[`dark`]),ne=S||{},{dark:re}=ne,T=ud(ne,[`dark`]),ie=(e,t)=>{let n=q(t)?this._toVariables({[e]:t},l):{};return[n.declarations??``,n.tokens]},[ae,oe]=ie(`primitive`,t),[se,E]=ie(`semantic`,b),[D,ce]=ie(`light`,te),[le,ue]=ie(`dark`,ee),[de,fe]=ie(`semantic`,C),[pe,me]=ie(`light`,T),[he,ge]=ie(`dark`,re);u=this.transformCSS(e,ae,`light`,`variable`,l,r,i,a,o),d=oe,f=`${this.transformCSS(e,`${se}${D}`,`light`,`variable`,l,r,i,a,o)}${this.transformCSS(e,`${le}`,`dark`,`variable`,l,r,i,a,o)}`,p=ef(E,ce,ue),m=`${this.transformCSS(e,`${de}${pe}color-scheme:light`,`light`,`variable`,l,r,i,a,o)}${this.transformCSS(e,`${he}color-scheme:dark`,`dark`,`variable`,l,r,i,a,o)}`,h=ef(fe,me,ge),g=jd(jl(c.css,{dt:s??Kd}),l?.classPrefix)}return{primitive:{css:u,tokens:d},semantic:{css:f,tokens:p},global:{css:m,tokens:h},style:g}},getPreset({name:e=``,preset:t={},options:n,params:r,set:i,defaults:a,selector:o,region:s,isScopedTokenPaths:c,dt:l}){var u;let d,f,p;if(q(t)&&((u=n?.cssVariables)==null||u||c)){let r=e.replace(`-directive`,``),c=t,{colorScheme:u,extend:m,css:h}=c,g=ud(c,[`colorScheme`,`extend`,`css`]),_=m||{},{colorScheme:v}=_,y=ud(_,[`colorScheme`]),b=u||{},{dark:x}=b,S=ud(b,[`dark`]),C=v||{},{dark:w}=C,ee=ud(C,[`dark`]),te=q(g)?this._toVariables({[r]:cd(cd({},g),y)},n):{},ne=q(S)?this._toVariables({[r]:cd(cd({},S),ee)},n):{},re=q(x)?this._toVariables({[r]:cd(cd({},x),w)},n):{};d=`${this.transformCSS(r,`${te.declarations??``}${ne.declarations??``}`,`light`,`variable`,n,i,a,o,s)}${this.transformCSS(r,re.declarations??``,`dark`,`variable`,n,i,a,o,s)}`,f=ef(te.tokens,ne.tokens,re.tokens),p=jd(jl(h,{dt:l??Kd}),n?.classPrefix)}return{css:d,tokens:f,style:p}},getScopedSelector(e,t){if(t?.scoped&&e)return`[data-styled=\"${e}\"]`},withinRuntime:(e,t)=>e&&t?`${t} ${e}`:e??t,withinRegion(e,t,n={}){let r=e&&!t&&n.within?.call(n,e);return ld(cd({},n),r?{selector:r,darkSelector:n.within(e,!0)}:{selector:this.withinRuntime(e,t??n.selector),darkSelector:n.darkSelector&&this.withinRuntime(e,n.darkSelector)})},getPresetC({name:e=``,theme:t={},params:n,set:r,defaults:i,selector:a,region:o,dt:s}){let{preset:c,options:l}=t,u=c?.components?.[e],d=this.getScopedSelector(e,l);return this.getPreset({name:e,preset:u,options:l,params:n,set:r,defaults:i,region:this.withinRegion(d,a,o),dt:s})},getPresetD({name:e=``,theme:t={},params:n,set:r,defaults:i,selector:a,region:o,dt:s}){let c=e.replace(`-directive`,``),{preset:l,options:u}=t,d=l?.components?.[c]||l?.directives?.[c],f=this.getScopedSelector(c,u);return this.getPreset({name:c,preset:d,options:u,params:n,set:r,defaults:i,region:this.withinRegion(f,a,o),dt:s})},applyDarkColorScheme(e){let t=e.darkModeSelector;return t!==`none`&&!1!==t},getColorSchemeOption(e,t){return this.applyDarkColorScheme(e)?this.regex.resolve(!0===e.darkModeSelector?t.options.darkModeSelector:e.darkModeSelector??t.options.darkModeSelector):[]},getLayerOrder(e,t={},n,r){let{cssLayer:i}=t;return i?`@layer ${jl(i.order||i.name||`primeui`,n)}`:``},getCommonStyleSheet({name:e=``,theme:t={},params:n,props:r={},set:i,defaults:a,selector:o,region:s,styleId:c=e=>e,dt:l}){let u=this.getCommon({name:e,theme:t,params:n,set:i,defaults:a,selector:o,region:s,dt:l}),d=Nu(r).join(` `);return Object.entries(u||{}).reduce((e,[t,n])=>{if(Dl(n)&&Object.prototype.hasOwnProperty.call(n,`css`)){let r=Vl(n.css);e.push(`<style type=\"text/css\" ${this.styleIdAttributes(c(`${t}-variables`))} ${d}>${ju(r)}</style>`)}return e},[]).join(``)},getStyleSheet({name:e=``,theme:t={},params:n,props:r={},set:i,defaults:a,selector:o,region:s,styleId:c=e=>e,dt:l}){let u={name:e,theme:t,params:n,set:i,defaults:a,selector:o,region:s,dt:l},d=(e.includes(`-directive`)?this.getPresetD(u):this.getPresetC(u))?.css,f=Nu(r).join(` `);return d?`<style type=\"text/css\" ${this.styleIdAttributes(c(`${e}-variables`))} ${f}>${ju(Vl(d))}</style>`:``},styleIdAttributes:e=>`data-primevue-style-id=\"${Mu(e)}\"`,createTokens(e={},t,n=``,r=``,i=Object.create(null)){let a=function(e,t,n,r){return e.replace(fd,e=>{let i=e.slice(1,-1),a=this.tokens[i];if(!a)return console.warn(`Token not found for path: ${i}`),`__UNRESOLVED__`;let o=a.computed(t,n,r);if(Array.isArray(o)&&o.length===2){let e=o[0].value,t=o[1].value;return e===t?e??`__UNRESOLVED__`:`light-dark(${e},${t})`}return o?.value??`__UNRESOLVED__`})},o=function(e,t,n,r){if(e.indexOf(`light-dark(`)===-1)return e;let i=[],s=e.length,c=0;for(;c<s;){let l=e.indexOf(`light-dark(`,c);if(l===-1){i.push(e.slice(c));break}i.push(e.slice(c,l));let u=1,d=l+11,f=-1;for(;d<s&&u>0;){let t=e.charCodeAt(d);t===40?u++:t===41?u--:t===44&&u===1&&f===-1&&(f=d),d++}if(u!==0||f===-1){i.push(e.slice(l));break}let p=e.slice(l+11,f).trim(),m=e.slice(f+1,d-1).trim();if(t===`light`||t===`dark`)i.push(o.call(this,t===`light`?p:m,t,n,r));else{let e=a.call(this,o.call(this,p,`light`,n,r),`light`,n,r),t=a.call(this,o.call(this,m,`dark`,n,r),`dark`,n,r);i.push(e===t?e:`light-dark(${e},${t})`)}c=d}return i.join(``)},s=function(e,t={},n=[]){if(n.includes(this.path))return console.warn(`Circular reference detected at ${this.path}`),{colorScheme:e,path:this.path,paths:t,value:void 0};n.push(this.path),t.name=this.path,t.binding||={};let r=this.value;if(typeof this.value==`string`){let i=this.value.trim(),s=i.indexOf(`light-dark(`)!==-1,c=i.indexOf(`{`)!==-1;if(s||c){let c=s?o.call(this,i,e,t,n):i,l=c.indexOf(`{`)===-1?c:a.call(this,c,e,t,n);pd.lastIndex=0,md.lastIndex=0,r=pd.test(l.replace(md,`0`))?`calc(${l})`:l}}return xl(t.binding)&&delete t.binding,n.pop(),{colorScheme:e,path:this.path,paths:t,value:typeof r==`string`&&r.indexOf(`__UNRESOLVED__`)!==-1?void 0:r}},c=(e,n,r)=>{Object.entries(e).forEach(([e,a])=>{let o=Ll(e,t.variable.excludedKeyRegex)?n:n?`${n}.${hd(e)}`:hd(e),l=r?[r,e].join(`.`):e;if(Dl(a))c(a,o,l);else{let e={path:l,value:a,scheme:l.includes(`colorScheme.light`)?`light`:l.includes(`colorScheme.dark`)?`dark`:`none`,computed:s,tokens:i},t=i[o];if(t)t.paths.push(e);else{let t={paths:[e]};t.computed=(e=>(t,n={},r=[])=>{let i=e.paths;if(i.length===1){let e=i[0],a=e.scheme===`none`?t:e.scheme;return e.computed(a,n.binding,r)}if(t&&t!==`none`)for(let e=0;e<i.length;e++){let a=i[e];if(a.scheme===t)return a.computed(t,n.binding,r)}return i.map(e=>e.computed(e.scheme,n[e.scheme],r))})(t),i[o]=t}}})};return c(e,n,r),i},getTokenValue(e,t,n){let r=this._caches.value.get(e);r||this._caches.value.set(e,r=new Map);let i=r.get(t);if(i!==void 0||r.has(t))return i;let a=n.variable.excludedKeyRegex,o=t.split(`.`),s=[];for(let e=0;e<o.length;e++){let t=o[e];a.lastIndex=0,a.test(t.toLowerCase())||s.push(t)}let c=s.join(`.`),l=t.indexOf(`colorScheme.light`)===-1?t.indexOf(`colorScheme.dark`)===-1?void 0:`dark`:`light`,u=e[c];if(!u?.paths)return void r.set(t,void 0);let d=e=>{let t=u.computed(e);return Array.isArray(t)?t.find(t=>t?.colorScheme===e)?.value:t?.value},f;if(l)f=d(l);else{let e=d(`light`),t=d(`dark`);f=e===void 0&&t===void 0?void 0:e===void 0?t:t===void 0||e===t?e:`light-dark(${e},${t})`}return r.set(t,f),f},getSelectorRule(e,t,n,r,i=`:root,:host`,a){if(n===`class`||n===`attr`){if(!t)return Od(e,r);let i=e.split(/,(?=:host\\()/).flatMap(e=>e.startsWith(`:host`)?[`${e} ${t}`]:[(n===`attr`&&/^:root(\\[[^\\]]*\\])+$/.test(e)?e.slice(5):e)+t,`${e} ${t}`]);return Od(a?.darkSelector?[...i,a.darkSelector].join(`,`):i.join(`,`),r)}return Od(e,Od(t??i,r))},transformCSS(e,t,n,r,i={},a,o,s,c){if(q(t)){let{cssLayer:l}=i;if(r===`style`)t=jd(t,i.classPrefix),c!=null&&c.scope&&(t=c.scope(t));else{let e=this.getColorSchemeOption(i,o),r=o?.variable?.selector??`:root,:host`,a=s??c?.selector;t=n===`dark`?e.reduce((e,{type:n,selector:i})=>(q(i)&&(e+=i.includes(`[CSS]`)?i.replace(`[CSS]`,()=>t):this.getSelectorRule(i,a,n,t,r,c)),e),``):Od(a??r,t)}if(l){let n={name:`primeui`,order:`primeui`};Dl(l)&&(n.name=jl(l.name,{name:e,type:r})),q(n.name)&&(t=Od(`@layer ${n.name}`,t),a?.layerNames(n.name))}return t}return``}};function nf(e,...t){return Al(e,...t)}var rf={STARTS_WITH:`startsWith`,CONTAINS:`contains`,NOT_CONTAINS:`notContains`,ENDS_WITH:`endsWith`,EQUALS:`equals`,NOT_EQUALS:`notEquals`,IN:`in`,LESS_THAN:`lt`,LESS_THAN_OR_EQUAL_TO:`lte`,GREATER_THAN:`gt`,GREATER_THAN_OR_EQUAL_TO:`gte`,BETWEEN:`between`,DATE_IS:`dateIs`,DATE_IS_NOT:`dateIsNot`,DATE_BEFORE:`dateBefore`,DATE_AFTER:`dateAfter`},af={_loadedStyleNames:new Set,getLoadedStyleNames:function(){return this._loadedStyleNames},isStyleNameLoaded:function(e){return this._loadedStyleNames.has(e)},setLoadedStyleName:function(e){this._loadedStyleNames.add(e)},deleteLoadedStyleName:function(e){this._loadedStyleNames.delete(e)},clearLoadedStyleNames:function(){this._loadedStyleNames.clear()}},of=new WeakMap;function sf(e,t,n){var r,i=of.get(e);(!e.isStyleNameLoaded(t)||(r=i)!=null&&(r=r.get(t))!=null&&r.some(function(e){var t;return(e==null||(t=e.isLoaded)==null?void 0:t.value)===!1}))&&(i||of.set(e,i=new Map),i.set(t,[n()].flat()),e.setLoadedStyleName(t))}var cf=`\n"
    "@layer primeui.base {\n"
    "    :where(:is([data-scope], [data-pc-section])),\n"
    "    :where(:is([data-scope], [data-pc-section]))::before,\n"
    "    :where(:is([data-scope], [data-pc-section]))::after {\n"
    "        box-sizing: border-box;\n"
    "    }\n"
    "\n"
    "    :where(button:is([data-scope], [data-pc-section])),\n"
    "    :where([type='button']:is([data-scope], [data-pc-section])),\n"
    "    :where([type='reset']:is([data-scope], [data-pc-section])),\n"
    "    :where([type='submit']:is([data-scope], [data-pc-section])) {\n"
    "        appearance: button;\n"
    "        background-color: transparent;\n"
    "        background-image: none;\n"
    "        border: 0 solid;\n"
    "        border-radius: 0;\n"
    "        padding: 0;\n"
    "        margin: 0;\n"
    "        font: inherit;\n"
    "        font-feature-settings: inherit;\n"
    "        font-variation-settings: inherit;\n"
    "        letter-spacing: inherit;\n"
    "        color: inherit;\n"
    "        text-align: inherit;\n"
    "        text-transform: none;\n"
    "        cursor: pointer;\n"
    "    }\n"
    "\n"
    "    :where(button:disabled:is([data-scope], [data-pc-section])) {\n"
    "        cursor: default;\n"
    "    }\n"
    "\n"
    "    :where(input:is([data-scope], [data-pc-section])),\n"
    "    :where(select:is([data-scope], [data-pc-section])),\n"
    "    :where(textarea:is([data-scope], [data-pc-section])),\n"
    "    :where(optgroup:is([data-scope], [data-pc-section])) {\n"
    "        appearance: none;\n"
    "        background-color: transparent;\n"
    "        background-image: none;\n"
    "        border: 0 solid;\n"
    "        border-radius: 0;\n"
    "        padding: 0;\n"
    "        margin: 0;\n"
    "        font: inherit;\n"
    "        font-feature-settings: inherit;\n"
    "        font-variation-settings: inherit;\n"
    "        letter-spacing: inherit;\n"
    "        color: inherit;\n"
    "        opacity: 1;\n"
    "    }\n"
    "\n"
    "    :where(textarea:is([data-scope], [data-pc-section])) {\n"
    "        resize: vertical;\n"
    "    }\n"
    "\n"
    "    :where(:is([data-scope], [data-pc-section]))::placeholder {\n"
    "        opacity: 1;\n"
    "        color: color-mix(in oklab, currentcolor 50%, transparent);\n"
    "    }\n"
    "\n"
    "    :where(:is([data-scope], [data-pc-section]))::-webkit-inner-spin-button,\n"
    "    :where(:is([data-scope], [data-pc-section]))::-webkit-outer-spin-button {\n"
    "        height: auto;\n"
    "    }\n"
    "\n"
    "    :where(:is([data-scope], [data-pc-section]))::-webkit-search-decoration {\n"
    "        -webkit-appearance: none;\n"
    "    }\n"
    "\n"
    "    :where(:is([data-scope], [data-pc-section]))::-webkit-datetime-edit {\n"
    "        display: inline-flex;\n"
    "    }\n"
    "\n"
    "    :where(:is([data-scope], [data-pc-section]))::-webkit-datetime-edit-fields-wrapper {\n"
    "        padding: 0;\n"
    "    }\n"
    "\n"
    "    :where(:-moz-ui-invalid:is([data-scope], [data-pc-section])) {\n"
    "        box-shadow: none;\n"
    "    }\n"
    "\n"
    "    :where(ul:is([data-scope], [data-pc-section])),\n"
    "    :where(ol:is([data-scope], [data-pc-section])),\n"
    "    :where(menu:is([data-scope], [data-pc-section])) {\n"
    "        list-style: none;\n"
    "        margin: 0;\n"
    "        padding: 0;\n"
    "    }\n"
    "\n"
    "    :where(table:is([data-scope], [data-pc-section])) {\n"
    "        border-collapse: collapse;\n"
    "        border-color: inherit;\n"
    "        text-indent: 0;\n"
    "    }\n"
    "\n"
    "    :where(caption:is([data-scope], [data-pc-section])),\n"
    "    :where(th:is([data-scope], [data-pc-section])),\n"
    "    :where(td:is([data-scope], [data-pc-section])) {\n"
    "        text-align: inherit;\n"
    "        font-weight: inherit;\n"
    "        padding: 0;\n"
    "    }\n"
    "\n"
    "    :where(h1:is([data-scope], [data-pc-section])),\n"
    "    :where(h2:is([data-scope], [data-pc-section])),\n"
    "    :where(h3:is([data-scope], [data-pc-section])),\n"
    "    :where(h4:is([data-scope], [data-pc-section])),\n"
    "    :where(h5:is([data-scope], [data-pc-section])),\n"
    "    :where(h6:is([data-scope], [data-pc-section])),\n"
    "    :where(p:is([data-scope], [data-pc-section])),\n"
    "    :where(figure:is([data-scope], [data-pc-section])),\n"
    "    :where(blockquote:is([data-scope], [data-pc-section])),\n"
    "    :where(dl:is([data-scope], [data-pc-section])),\n"
    "    :where(dd:is([data-scope], [data-pc-section])) {\n"
    "        font-size: inherit;\n"
    "        font-weight: inherit;\n"
    "        margin: 0;\n"
    "    }\n"
    "\n"
    "    :where(a:is([data-scope], [data-pc-section])) {\n"
    "        color: inherit;\n"
    "        -webkit-text-decoration: inherit;\n"
    "        text-decoration: inherit;\n"
    "    }\n"
    "\n"
    "    :where(fieldset:is([data-scope], [data-pc-section])),\n"
    "    :where(legend:is([data-scope], [data-pc-section])) {\n"
    "        border: 0 solid;\n"
    "        margin: 0;\n"
    "        padding: 0;\n"
    "    }\n"
    "\n"
    "    :where(img:is([data-scope], [data-pc-section])),\n"
    "    :where(svg:is([data-scope], [data-pc-section])),\n"
    "    :where(video:is([data-scope], [data-pc-section])),\n"
    "    :where(canvas:is([data-scope], [data-pc-section])),\n"
    "    :where(iframe:is([data-scope], [data-pc-section])),\n"
    "    :where(embed:is([data-scope], [data-pc-section])),\n"
    "    :where(object:is([data-scope], [data-pc-section])) {\n"
    "        display: block;\n"
    "        vertical-align: middle;\n"
    "    }\n"
    "\n"
    "    :where(img:is([data-scope], [data-pc-section])),\n"
    "    :where(video:is([data-scope], [data-pc-section])) {\n"
    "        max-width: 100%;\n"
    "    }\n"
    "\n"
    "    :where(img:is([data-scope], [data-pc-section]):not([height])),\n"
    "    :where(video:is([data-scope], [data-pc-section]):not([height])) {\n"
    "        height: auto;\n"
    "    }\n"
    "\n"
    "    :where(hr:is([data-scope], [data-pc-section])) {\n"
    "        height: 0;\n"
    "        color: inherit;\n"
    "        border-top-width: 1px;\n"
    "    }\n"
    "\n"
    "    :where(summary:is([data-scope], [data-pc-section])) {\n"
    "        display: list-item;\n"
    "    }\n"
    "\n"
    "    :where(dialog:is([data-scope], [data-pc-section])) {\n"
    "        border: 0 solid;\n"
    "        padding: 0;\n"
    "        margin: 0;\n"
    "        max-width: none;\n"
    "        max-height: none;\n"
    "        background-color: transparent;\n"
    "        color: inherit;\n"
    "    }\n"
    "\n"
    "    :where(:-moz-focusring:is([data-scope], [data-pc-section])) {\n"
    "        outline: auto;\n"
    "    }\n"
    "}\n"
    "`,lf=`\n"
    "    *,\n"
    "    ::before,\n"
    "    ::after {\n"
    "        box-sizing: border-box;\n"
    "    }\n"
    "\n"
    "    .p-component {\n"
    "        font-family: dt('typography.font.family');\n"
    "        font-feature-settings: inherit;\n"
    "        line-height: dt('typography.line.height');\n"
    "    }\n"
    "\n"
    "    .p-collapsible-enter-active {\n"
    "        animation: p-animate-collapsible-expand 0.2s ease-out;\n"
    "        overflow: hidden;\n"
    "    }\n"
    "\n"
    "    .p-collapsible-leave-active {\n"
    "        animation: p-animate-collapsible-collapse 0.2s ease-out;\n"
    "        overflow: hidden;\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-collapsible-expand {\n"
    "        from {\n"
    "            grid-template-rows: 0fr;\n"
    "        }\n"
    "        to {\n"
    "            grid-template-rows: 1fr;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-collapsible-collapse {\n"
    "        from {\n"
    "            grid-template-rows: 1fr;\n"
    "        }\n"
    "        to {\n"
    "            grid-template-rows: 0fr;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    .p-disabled,\n"
    "    .p-disabled * {\n"
    "        cursor: default;\n"
    "        pointer-events: none;\n"
    "        user-select: none;\n"
    "    }\n"
    "\n"
    "    .p-disabled,\n"
    "    .p-component:disabled {\n"
    "        opacity: dt('disabled.opacity');\n"
    "    }\n"
    "\n"
    "    .pi {\n"
    "        font-size: dt('icon.size');\n"
    "    }\n"
    "\n"
    "    .p-icon {\n"
    "        width: var(--px-icon-size, dt('icon.size'));\n"
    "        height: var(--px-icon-size, dt('icon.size'));\n"
    "        flex-shrink: 0;\n"
    "    }\n"
    "\n"
    "    .p-icon-spin {\n"
    "        -webkit-animation: p-icon-spin 2s infinite linear;\n"
    "        animation: p-icon-spin 2s infinite linear;\n"
    "    }\n"
    "\n"
    "    @-webkit-keyframes p-icon-spin {\n"
    "        0% {\n"
    "            -webkit-transform: rotate(0deg);\n"
    "            transform: rotate(0deg);\n"
    "        }\n"
    "        100% {\n"
    "            -webkit-transform: rotate(359deg);\n"
    "            transform: rotate(359deg);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    @keyframes p-icon-spin {\n"
    "        0% {\n"
    "            -webkit-transform: rotate(0deg);\n"
    "            transform: rotate(0deg);\n"
    "        }\n"
    "        100% {\n"
    "            -webkit-transform: rotate(359deg);\n"
    "            transform: rotate(359deg);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    .p-overlay-mask {\n"
    "        background: var(--px-mask-background, dt('mask.background'));\n"
    "        color: dt('mask.color');\n"
    "        position: fixed;\n"
    "        top: 0;\n"
    "        left: 0;\n"
    "        width: 100%;\n"
    "        height: 100%;\n"
    "    }\n"
    "\n"
    "    .p-overlay-mask-enter-active {\n"
    "        animation: p-animate-overlay-mask-enter dt('mask.transition.duration') forwards;\n"
    "    }\n"
    "\n"
    "    .p-overlay-mask-leave-active {\n"
    "        animation: p-animate-overlay-mask-leave dt('mask.transition.duration') forwards;\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-overlay-mask-enter {\n"
    "        from {\n"
    "            background: transparent;\n"
    "        }\n"
    "        to {\n"
    "            background: var(--px-mask-background, dt('mask.background'));\n"
    "        }\n"
    "    }\n"
    "    @keyframes p-animate-overlay-mask-leave {\n"
    "        from {\n"
    "            background: var(--px-mask-background, dt('mask.background'));\n"
    "        }\n"
    "        to {\n"
    "            background: transparent;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    .p-anchored-overlay-enter-active {\n"
    "        animation: p-animate-anchored-overlay-enter 300ms cubic-bezier(.19,1,.22,1);\n"
    "    }\n"
    "\n"
    "    .p-anchored-overlay-leave-active {\n"
    "        animation: p-animate-anchored-overlay-leave 300ms cubic-bezier(.19,1,.22,1);\n"
    "        pointer-events: none;\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-anchored-overlay-enter {\n"
    "        from {\n"
    "            opacity: 0;\n"
    "            transform: scale(0.93);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-anchored-overlay-leave {\n"
    "        to {\n"
    "            opacity: 0;\n"
    "            transform: scale(0.93);\n"
    "        }\n"
    "    }\n"
    "`;function uf(e){\"@babel/helpers - typeof\";return uf=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},uf(e)}function df(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function ff(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?df(Object(n),!0).forEach(function(t){pf(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):df(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function pf(e,t,n){return(t=mf(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function mf(e){var t=hf(e,`string`);return uf(t)==`symbol`?t:t+``}function hf(e,t){if(uf(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(uf(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}function gf(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:!0,n=to();if(n!=null&&n.components&&!n.isMounted){var r=!1,i=function(){return!r&&(r=!0,e())};Kr(i),Yr(i),Br(i)}else t?e():An(e)}var _f=0,vf=function(){},yf=`data-primevue-style-id`,bf=new WeakMap,xf=!1;function Sf(e,t,n){xf&&e.querySelectorAll(`style[${yf}=${Xu(t)}],style[${yf}^=${Xu(`${t}@`)}]`).forEach(function(e){var t=e.getAttribute(yf);if(t!==n&&bf.has(e)){var r;(r=Cf)==null||r.unset(t),e.remove()}})}var Cf;function wf(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=j(!1),r=j(e),i=j(null),a=qu()?window.document:void 0,o=t.document,s=o===void 0?a:o,c=t.immediate,l=c===void 0||c,u=t.manual,d=u!==void 0&&u,f=t.name,p=f===void 0?`style_${++_f}`:f,m=t.id,h=m===void 0?void 0:m,g=t.media,_=g===void 0?void 0:g,v=t.nonce,y=v===void 0?void 0:v,b=t.first,x=b!==void 0&&b,S=t.onMounted,C=S===void 0?void 0:S,w=t.onUpdated,ee=w===void 0?void 0:w,te=t.onLoad,ne=te===void 0?void 0:te,re=t.props,T=re===void 0?{}:re,ie=t.isolation,ae=ie===void 0?void 0:ie,oe=vf,se,E=function(e,t){var n=oe=Qn(e,t,{immediate:!0});Pe()&&Fe(function(){return oe===n&&(oe=vf)})},D=function(t){var a=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};if(s){var o=ff(ff({},T),a),c=o.name||p,l=o.id||h,u=o.nonce||y;if(ae){if(n.value)return;r.value=t||r.value,se=c,E(r,function(e){ae.scope.set(c,e,{first:x,media:_,nonce:u}),ee?.(c)}),n.value=!0}else{var d=Vd.styleName?.call(Vd,c)??c;xf||=d!==c,Sf(s,c,d),i.value=s.querySelector(`style[data-primevue-style-id=${Xu(d)}]`)||s.getElementById(l)||s.createElement(`style`),bf.set(i.value,x),i.value.isConnected||(r.value=t||e,ku(i.value,{type:`text/css`,id:l,media:_,nonce:u}),x?s.head.prepend(i.value):s.head.appendChild(i.value),Yu(i.value,yf,d),ku(i.value,o),i.value.onload=function(e){return ne?.(e,{name:c})},C?.(c)),n.value||=(se=d,E(r,function(e){var t;i.value.textContent!==e&&(i.value.textContent=e),(t=Cf)==null||t.set(i.value),ee?.(c)}),!0)}}};return l&&!d&&(ae?D():gf(D)),{id:h,name:p,el:i,css:r,unload:function(){var e;s&&n.value&&(oe(),ae?(ae.scope.delete(se),n.value=!1):((e=Cf)==null||e.unset(se),Tu(i.value)&&s.head.removeChild(i.value),n.value=!1,i.value=null))},load:D,isLoaded:Jt(n)}}function Tf(e){\"@babel/helpers - typeof\";return Tf=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},Tf(e)}var Ef,Df,Of,kf;function Af(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function jf(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?Af(Object(n),!0).forEach(function(t){Mf(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):Af(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function Mf(e,t,n){return(t=Nf(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function Nf(e){var t=Pf(e,`string`);return Tf(t)==`symbol`?t:t+``}function Pf(e,t){if(Tf(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(Tf(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}function Ff(e,t){return t||=e.slice(0),Object.freeze(Object.defineProperties(e,{raw:{value:Object.freeze(t)}}))}var If=function(e){return`\n"
    ".p-hidden-accessible {\n"
    "    border: 0;\n"
    "    clip: rect(0 0 0 0);\n"
    "    height: 1px;\n"
    "    margin: -1px;\n"
    "    opacity: 0;\n"
    "    overflow: hidden;\n"
    "    padding: 0;\n"
    "    pointer-events: none;\n"
    "    position: absolute;\n"
    "    white-space: nowrap;\n"
    "    width: 1px;\n"
    "}\n"
    "\n"
    ".p-overflow-hidden {\n"
    "    overflow: hidden;\n"
    "    padding-right: ${(0,e.dt)(`scrollbar.width`)};\n"
    "}\n"
    "`},Lf={},Rf={},zf=function(e){return`${yf}=\"${Mu(Vd.styleName?.call(Vd,e)??e)}\"`},J={name:`base`,css:If,style:lf,classes:Lf,inlineStyles:Rf,load:function(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=(arguments.length>2&&arguments[2]!==void 0?arguments[2]:function(e){return e})(t.raw?e:(t.isolation?.css||Qd)(Ef||=Ff([``,``]),e));return q(n)?wf(Vl(n),jf({name:this.name},t)):{}},loadCSS:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=e.isolation?.theme;return t?this.load(this.css,e,function(e){return t.scopeCSS(e)}):this.load(this.css,e)},loadPreflight:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=e.isolation?.theme;return this.load(cf,jf(jf({},e),{},{name:`preflight-style`,raw:!0}),function(e){return t?t.scopeCSS(e):e})},loadStyle:function(){var e=this,t=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},n=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,r=t.isolation;return this.load(this.style,t,function(){var i=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``;return(r?.theme||Vd).transformCSS(t.name||e.name,`${i}${(r?.css||Qd)(Df||=Ff([``,``]),n)}`)})},getCommonTheme:function(e){return(arguments.length>1&&arguments[1]!==void 0?arguments[1]:Vd).getCommon(this.name,e)},getComponentTheme:function(e){return(arguments.length>1&&arguments[1]!==void 0?arguments[1]:Vd).getComponent(this.name,e)},getDirectiveTheme:function(e){return(arguments.length>1&&arguments[1]!==void 0?arguments[1]:Vd).getDirective(this.name,e)},getPresetTheme:function(e,t,n){return(arguments.length>3&&arguments[3]!==void 0?arguments[3]:Vd).getCustomPreset(this.name,e,t,n)},getLayerOrderThemeCSS:function(){return(arguments.length>0&&arguments[0]!==void 0?arguments[0]:Vd).getLayerOrderCSS(this.name)},getStyleSheet:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};if(this.css){var n=jl(this.css,{dt:Kd})||``,r=Vl(Qd(Of||=Ff([``,``,``]),n,e)),i=Nu(t).join(` `);return q(r)?`<style type=\"text/css\" ${zf(this.name)} ${i}>${ju(r)}</style>`:``}return``},getLayerOrderStyleSheet:function(){var e=arguments.length>0&&arguments[0]!==void 0&&arguments[0],t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=Id(e?Fd:void 0,Vd.getLayerOrderCSS(this.name)),r=Nu(t).join(` `);return q(n)?`<style type=\"text/css\" ${zf(`layer-order`)} ${r}>${ju(n)}</style>`:``},getPreflightStyleSheet:function(){var e=Nu(arguments.length>0&&arguments[0]!==void 0?arguments[0]:{}).join(` `);return`<style type=\"text/css\" ${zf(`preflight-style`)} ${e}>${ju(Vl(cf))}</style>`},getCommonThemeStyleSheet:function(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};return Vd.getCommonStyleSheet(this.name,e,t,function(e){return Vd.styleName?.call(Vd,e)??e})},getThemeStyleSheet:function(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=[Vd.getStyleSheet(this.name,e,t,function(e){return Vd.styleName?.call(Vd,e)??e})];if(this.style){var r=this.name===`base`?`global-style`:`${this.name}-style`,i=Qd(kf||=Ff([``,``]),jl(this.style,{dt:Kd})),a=Vl(Vd.transformCSS(r,i)),o=Nu(t).join(` `);q(a)&&n.push(`<style type=\"text/css\" ${zf(r)} ${o}>${ju(a)}</style>`)}return n.join(``)},extend:function(e){return jf(jf({},this),{},{css:void 0,style:void 0},e)}},Bf=null;function Vf(){var e;if(!(typeof document>`u`||(e=Bf)!=null&&e.isConnected)){Bf=document.createElement(`div`),Bf.id=`p-license-host`,Bf.style.cssText=`all:initial;position:fixed;bottom:16px;right:16px;z-index:2147483647;pointer-events:none;`;var t=Bf.attachShadow({mode:`closed`});t.innerHTML=`<div role=\"alert\" style=\"padding:10px 14px;background:#991b1b;color:#fff;font:600 13px/1.2 system-ui,-apple-system,sans-serif;border-radius:6px;box-shadow:0 4px 12px rgba(0,0,0,0.2);\">Invalid PrimeUI License</div>`,document.body.appendChild(Bf)}}var Hf=ml();function Uf(e){\"@babel/helpers - typeof\";return Uf=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},Uf(e)}var Wf=[`license`];function Gf(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function Kf(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?Gf(Object(n),!0).forEach(function(t){qf(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):Gf(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function qf(e,t,n){return(t=Jf(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function Jf(e){var t=Yf(e,`string`);return Uf(t)==`symbol`?t:t+``}function Yf(e,t){if(Uf(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(Uf(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}function Xf(e,t){if(e==null)return{};var n,r,i=Zf(e,t);if(Object.getOwnPropertySymbols){var a=Object.getOwnPropertySymbols(e);for(r=0;r<a.length;r++)n=a[r],t.indexOf(n)===-1&&{}.propertyIsEnumerable.call(e,n)&&(i[n]=e[n])}return i}function Zf(e,t){if(e==null)return{};var n={};for(var r in e)if({}.hasOwnProperty.call(e,r)){if(t.indexOf(r)!==-1)continue;n[r]=e[r]}return n}var Qf=`2026-11-27`,$f={ripple:!1,inputVariant:null,license:null,locale:{startsWith:`Starts with`,contains:`Contains`,notContains:`Not contains`,endsWith:`Ends with`,equals:`Equals`,notEquals:`Not equals`,noFilter:`No Filter`,lt:`Less than`,lte:`Less than or equal to`,gt:`Greater than`,gte:`Greater than or equal to`,dateIs:`Date is`,dateIsNot:`Date is not`,dateBefore:`Date is before`,dateAfter:`Date is after`,clear:`Clear`,apply:`Apply`,matchAll:`Match All`,matchAny:`Match Any`,addRule:`Add Rule`,removeRule:`Remove Rule`,accept:`Yes`,reject:`No`,choose:`Choose`,upload:`Upload`,cancel:`Cancel`,completed:`Completed`,pending:`Pending`,fileSizeTypes:[`B`,`KB`,`MB`,`GB`,`TB`,`PB`,`EB`,`ZB`,`YB`],dayNames:[`Sunday`,`Monday`,`Tuesday`,`Wednesday`,`Thursday`,`Friday`,`Saturday`],dayNamesShort:[`Sun`,`Mon`,`Tue`,`Wed`,`Thu`,`Fri`,`Sat`],dayNamesMin:[`Su`,`Mo`,`Tu`,`We`,`Th`,`Fr`,`Sa`],monthNames:[`January`,`February`,`March`,`April`,`May`,`June`,`July`,`August`,`September`,`October`,`November`,`December`],monthNamesShort:[`Jan`,`Feb`,`Mar`,`Apr`,`May`,`Jun`,`Jul`,`Aug`,`Sep`,`Oct`,`Nov`,`Dec`],chooseYear:`Choose Year`,chooseMonth:`Choose Month`,chooseDate:`Choose Date`,prevDecade:`Previous Decade`,nextDecade:`Next Decade`,prevYear:`Previous Year`,nextYear:`Next Year`,prevMonth:`Previous Month`,nextMonth:`Next Month`,prevHour:`Previous Hour`,nextHour:`Next Hour`,prevMinute:`Previous Minute`,nextMinute:`Next Minute`,prevSecond:`Previous Second`,nextSecond:`Next Second`,am:`am`,pm:`pm`,today:`Today`,weekHeader:`Wk`,firstDayOfWeek:0,showMonthAfterYear:!1,dateFormat:`mm/dd/yy`,weak:`Weak`,medium:`Medium`,strong:`Strong`,passwordPrompt:`Enter a password`,emptyFilterMessage:`No results found`,searchMessage:`{0} results are available`,selectionMessage:`{0} items selected`,emptySelectionMessage:`No selected item`,emptySearchMessage:`No results found`,fileChosenMessage:`{0} files`,noFileChosenMessage:`No file chosen`,emptyMessage:`No available options`,aria:{trueLabel:`True`,falseLabel:`False`,nullLabel:`Not Selected`,star:`1 star`,stars:`{star} stars`,selectAll:`All items selected`,unselectAll:`All items unselected`,close:`Close`,previous:`Previous`,next:`Next`,navigation:`Navigation`,scrollTop:`Scroll Top`,moveTop:`Move Top`,moveUp:`Move Up`,moveDown:`Move Down`,moveBottom:`Move Bottom`,moveToTarget:`Move to Target`,moveToSource:`Move to Source`,moveAllToTarget:`Move All to Target`,moveAllToSource:`Move All to Source`,pageLabel:`Page {page}`,firstPageLabel:`First Page`,lastPageLabel:`Last Page`,nextPageLabel:`Next Page`,prevPageLabel:`Previous Page`,rowsPerPageLabel:`Rows per page`,jumpToPageDropdownLabel:`Jump to Page Dropdown`,jumpToPageInputLabel:`Jump to Page Input`,selectRow:`Row Selected`,unselectRow:`Row Unselected`,expandRow:`Row Expanded`,collapseRow:`Row Collapsed`,showFilterMenu:`Show Filter Menu`,hideFilterMenu:`Hide Filter Menu`,filter:`Filter`,filterOperator:`Filter Operator`,filterConstraint:`Filter Constraint`,editRow:`Row Edit`,saveEdit:`Save Edit`,cancelEdit:`Cancel Edit`,listView:`List View`,gridView:`Grid View`,slide:`Slide`,slideNumber:`{slideNumber}`,zoomImage:`Zoom Image`,zoomIn:`Zoom In`,zoomOut:`Zoom Out`,rotateRight:`Rotate Right`,rotateLeft:`Rotate Left`,listLabel:`Option List`}},filterMatchModeOptions:{text:[rf.STARTS_WITH,rf.CONTAINS,rf.NOT_CONTAINS,rf.ENDS_WITH,rf.EQUALS,rf.NOT_EQUALS],numeric:[rf.EQUALS,rf.NOT_EQUALS,rf.LESS_THAN,rf.LESS_THAN_OR_EQUAL_TO,rf.GREATER_THAN,rf.GREATER_THAN_OR_EQUAL_TO],date:[rf.DATE_IS,rf.DATE_IS_NOT,rf.DATE_BEFORE,rf.DATE_AFTER]},zIndex:{modal:1100,overlay:1e3,menu:1e3,tooltip:1100},theme:void 0,unstyled:!1,preflight:!1,pt:void 0,ptOptions:{mergeSections:!0,mergeProps:!1},csp:{nonce:void 0}},ep=Symbol();function tp(){var e=qn(ep);if(!e)throw Error(`PrimeVue is not installed!`);return e}function np(e,t){var n=j(null),r=t.license,i=Xf(t,Wf);r&&fl({primeui:r}),pl(`primeui`,{releaseDate:Qf}).then(function(e){n.value=e.valid,e.valid||(console.warn(`[PrimeUI] ${e.message}`),Vf())});var a={config:Kt(i),verified:Jt(n)};if(t.isolation){var o;if(!((o=t.isolation)!=null&&o[Symbol.for(`primevue.isolation`)]))throw TypeError(\"[PrimeVue] `isolation` takes the value of `withIsolation()` from `@primevue/core/isolation`.\");a.isolation=t.isolation(e,a)}if(t.shadowRoot&&!t.shadowRoot[Symbol.for(`primevue.shadowroot`)])throw TypeError(\"[PrimeVue] `shadowRoot` takes the value of `withShadowRoot()` from `@primevue/core/shadowroot`.\");return a.shadowRoot=a.isolation?void 0:t.shadowRoot?.call(t),e.config.globalProperties.$primevue=a,e.provide(ep,a),a.isolation||ip(),ap(e,a),a}var rp=[];function ip(){dd.clear(),rp.forEach(function(e){return e?.()}),rp=[]}function ap(e,t){var n=j(!1),r=t.isolation,i=r?.theme||Vd,a=i.service??dd,o=r?.events||Hf,s=function(){if(t.config?.theme!==`none`&&!i.isStyleNameLoaded(`common`)){var e,n=J.getCommonTheme?.call(J,void 0,i)||{},a=n.primitive,o=n.semantic,s=n.global,c=n.style,l={nonce:(e=t.config)==null||(e=e.csp)==null?void 0:e.nonce,isolation:r};J.load(a?.css,Kf({name:`primitive-variables`,raw:!0},l)),J.load(o?.css,Kf({name:`semantic-variables`,raw:!0},l)),J.load(s?.css,Kf({name:`global-variables`,raw:!0},l)),J.loadStyle(Kf({name:`global-style`},l),c),i.setLoadedStyleName(`common`)}};a.on(`theme:change`,function(){return(r?.base||af).clearLoadedStyleNames()}),a.on(`theme:change`,function(t){!n.value&&!(r!=null&&r.settling)&&(e.config.globalProperties.$primevue.config.theme=t,n.value=!0)});var c=Qn(t.config,function(e,t){o.emit(`config:change`,{newValue:e,oldValue:t})},{immediate:!0,deep:!0}),l=Qn(function(){return t.config.ripple},function(e,t){o.emit(`config:ripple:change`,{newValue:e,oldValue:t})},{immediate:!0,deep:!0}),u=Qn(function(){return t.config.theme},function(e,r){n.value||i.setTheme(e),t.config.unstyled||s(),n.value=!1,o.emit(`config:theme:change`,{newValue:e,oldValue:r})},{immediate:!0,deep:!1}),d=Qn(function(){return t.config.unstyled},function(e,n){!e&&t.config.theme&&s(),o.emit(`config:unstyled:change`,{newValue:e,oldValue:n})},{immediate:!0,deep:!0});r&&(r.reload=function(){return t.config.unstyled||s()});var f=r?r.stops:rp;f.push(c),f.push(l),f.push(u),f.push(d)}var op={install:function(e,t){np(e,Rl($f,t))}},sp=(e,...t)=>nf(e,...t),cp={root:{transitionDuration:`{transition.duration}`},panel:{borderWidth:`0 0 1px 0`,borderColor:`{content.border.color}`},header:{color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{text.color}`,activeHoverColor:`{text.color}`,padding:`1.125rem`,fontWeight:`600`,borderRadius:`0`,borderWidth:`0`,borderColor:`{content.border.color}`,background:`{content.background}`,hoverBackground:`{content.background}`,activeBackground:`{content.background}`,activeHoverBackground:`{content.background}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`},toggleIcon:{color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{text.color}`,activeHoverColor:`{text.color}`},first:{topBorderRadius:`{content.border.radius}`,borderWidth:`0`},last:{bottomBorderRadius:`{content.border.radius}`,activeBottomBorderRadius:`0`},fontSize:`{typography.font.size}`},content:{borderWidth:`0`,borderColor:`{content.border.color}`,background:`{content.background}`,color:`{text.color}`,padding:`0 1.125rem 1.125rem 1.125rem`}},lp={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`},overlay:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`},list:{padding:`{list.padding}`,gap:`{list.gap}`},option:{focusBackground:`{list.option.focus.background}`,selectedBackground:`{list.option.selected.background}`,selectedFocusBackground:`{list.option.selected.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,selectedColor:`{list.option.selected.color}`,selectedFocusColor:`{list.option.selected.focus.color}`,padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`,fontWeight:`{list.option.font.weight}`,fontSize:`{list.option.font.size}`},optionGroup:{background:`{list.option.group.background}`,color:`{list.option.group.color}`,fontWeight:`{list.option.group.font.weight}`,padding:`{list.option.group.padding}`,fontSize:`{list.option.group.font.size}`},dropdown:{width:`2.5rem`,sm:{width:`2rem`},lg:{width:`3rem`},borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.border.color}`,activeBorderColor:`{form.field.border.color}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},background:`light-dark({surface.100}, {surface.800})`,hoverBackground:`light-dark({surface.200}, {surface.700})`,activeBackground:`light-dark({surface.300}, {surface.600})`,color:`light-dark({surface.600}, {surface.300})`,hoverColor:`light-dark({surface.700}, {surface.200})`,activeColor:`light-dark({surface.800}, {surface.100})`},chip:{borderRadius:`{border.radius.sm}`,focusBackground:`light-dark({surface.200}, {surface.700})`,focusColor:`light-dark({surface.800}, {surface.0})`},emptyMessage:{padding:`{list.option.padding}`}},up={root:{width:`2rem`,height:`2rem`,fontSize:`1rem`,background:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`,fontWeight:`{typography.font.weight}`},icon:{size:`1rem`},group:{borderColor:`{content.background}`,offset:`-0.75rem`},lg:{width:`3rem`,height:`3rem`,fontSize:`1.5rem`,icon:{size:`1.5rem`},group:{offset:`-1rem`}},xl:{width:`4rem`,height:`4rem`,fontSize:`2rem`,icon:{size:`2rem`},group:{offset:`-1.5rem`}}},dp={root:{borderRadius:`{border.radius.md}`,padding:`0 0.5rem`,fontSize:`0.75rem`,fontWeight:`700`,minWidth:`1.5rem`,height:`1.5rem`},dot:{size:`0.5rem`},sm:{fontSize:`0.625rem`,minWidth:`1.25rem`,height:`1.25rem`},lg:{fontSize:`0.875rem`,minWidth:`1.75rem`,height:`1.75rem`},xl:{fontSize:`1rem`,minWidth:`2rem`,height:`2rem`},primary:{background:`{primary.color}`,color:`{primary.contrast.color}`},secondary:{background:`light-dark({surface.100}, {surface.800})`,color:`light-dark({surface.600}, {surface.300})`},success:{background:`light-dark({green.500}, {green.400})`,color:`light-dark({surface.0}, {green.950})`},info:{background:`light-dark({sky.500}, {sky.400})`,color:`light-dark({surface.0}, {sky.950})`},warn:{background:`light-dark({orange.500}, {orange.400})`,color:`light-dark({surface.0}, {orange.950})`},danger:{background:`light-dark({red.500}, {red.400})`,color:`light-dark({surface.0}, {red.950})`},contrast:{background:`light-dark({surface.950}, {surface.0})`,color:`light-dark({surface.0}, {surface.950})`}},fp={primitive:{borderRadius:{none:`0`,xs:`2px`,sm:`4px`,md:`6px`,lg:`8px`,xl:`12px`},emerald:{50:`#ecfdf5`,100:`#d1fae5`,200:`#a7f3d0`,300:`#6ee7b7`,400:`#34d399`,500:`#10b981`,600:`#059669`,700:`#047857`,800:`#065f46`,900:`#064e3b`,950:`#022c22`},green:{50:`#f0fdf4`,100:`#dcfce7`,200:`#bbf7d0`,300:`#86efac`,400:`#4ade80`,500:`#22c55e`,600:`#16a34a`,700:`#15803d`,800:`#166534`,900:`#14532d`,950:`#052e16`},lime:{50:`#f7fee7`,100:`#ecfccb`,200:`#d9f99d`,300:`#bef264`,400:`#a3e635`,500:`#84cc16`,600:`#65a30d`,700:`#4d7c0f`,800:`#3f6212`,900:`#365314`,950:`#1a2e05`},red:{50:`#fef2f2`,100:`#fee2e2`,200:`#fecaca`,300:`#fca5a5`,400:`#f87171`,500:`#ef4444`,600:`#dc2626`,700:`#b91c1c`,800:`#991b1b`,900:`#7f1d1d`,950:`#450a0a`},orange:{50:`#fff7ed`,100:`#ffedd5`,200:`#fed7aa`,300:`#fdba74`,400:`#fb923c`,500:`#f97316`,600:`#ea580c`,700:`#c2410c`,800:`#9a3412`,900:`#7c2d12`,950:`#431407`},amber:{50:`#fffbeb`,100:`#fef3c7`,200:`#fde68a`,300:`#fcd34d`,400:`#fbbf24`,500:`#f59e0b`,600:`#d97706`,700:`#b45309`,800:`#92400e`,900:`#78350f`,950:`#451a03`},yellow:{50:`#fefce8`,100:`#fef9c3`,200:`#fef08a`,300:`#fde047`,400:`#facc15`,500:`#eab308`,600:`#ca8a04`,700:`#a16207`,800:`#854d0e`,900:`#713f12`,950:`#422006`},teal:{50:`#f0fdfa`,100:`#ccfbf1`,200:`#99f6e4`,300:`#5eead4`,400:`#2dd4bf`,500:`#14b8a6`,600:`#0d9488`,700:`#0f766e`,800:`#115e59`,900:`#134e4a`,950:`#042f2e`},cyan:{50:`#ecfeff`,100:`#cffafe`,200:`#a5f3fc`,300:`#67e8f9`,400:`#22d3ee`,500:`#06b6d4`,600:`#0891b2`,700:`#0e7490`,800:`#155e75`,900:`#164e63`,950:`#083344`},sky:{50:`#f0f9ff`,100:`#e0f2fe`,200:`#bae6fd`,300:`#7dd3fc`,400:`#38bdf8`,500:`#0ea5e9`,600:`#0284c7`,700:`#0369a1`,800:`#075985`,900:`#0c4a6e`,950:`#082f49`},blue:{50:`#eff6ff`,100:`#dbeafe`,200:`#bfdbfe`,300:`#93c5fd`,400:`#60a5fa`,500:`#3b82f6`,600:`#2563eb`,700:`#1d4ed8`,800:`#1e40af`,900:`#1e3a8a`,950:`#172554`},indigo:{50:`#eef2ff`,100:`#e0e7ff`,200:`#c7d2fe`,300:`#a5b4fc`,400:`#818cf8`,500:`#6366f1`,600:`#4f46e5`,700:`#4338ca`,800:`#3730a3`,900:`#312e81`,950:`#1e1b4b`},violet:{50:`#f5f3ff`,100:`#ede9fe`,200:`#ddd6fe`,300:`#c4b5fd`,400:`#a78bfa`,500:`#8b5cf6`,600:`#7c3aed`,700:`#6d28d9`,800:`#5b21b6`,900:`#4c1d95`,950:`#2e1065`},purple:{50:`#faf5ff`,100:`#f3e8ff`,200:`#e9d5ff`,300:`#d8b4fe`,400:`#c084fc`,500:`#a855f7`,600:`#9333ea`,700:`#7e22ce`,800:`#6b21a8`,900:`#581c87`,950:`#3b0764`},fuchsia:{50:`#fdf4ff`,100:`#fae8ff`,200:`#f5d0fe`,300:`#f0abfc`,400:`#e879f9`,500:`#d946ef`,600:`#c026d3`,700:`#a21caf`,800:`#86198f`,900:`#701a75`,950:`#4a044e`},pink:{50:`#fdf2f8`,100:`#fce7f3`,200:`#fbcfe8`,300:`#f9a8d4`,400:`#f472b6`,500:`#ec4899`,600:`#db2777`,700:`#be185d`,800:`#9d174d`,900:`#831843`,950:`#500724`},rose:{50:`#fff1f2`,100:`#ffe4e6`,200:`#fecdd3`,300:`#fda4af`,400:`#fb7185`,500:`#f43f5e`,600:`#e11d48`,700:`#be123c`,800:`#9f1239`,900:`#881337`,950:`#4c0519`},slate:{50:`#f8fafc`,100:`#f1f5f9`,200:`#e2e8f0`,300:`#cbd5e1`,400:`#94a3b8`,500:`#64748b`,600:`#475569`,700:`#334155`,800:`#1e293b`,900:`#0f172a`,950:`#020617`},gray:{50:`#f9fafb`,100:`#f3f4f6`,200:`#e5e7eb`,300:`#d1d5db`,400:`#9ca3af`,500:`#6b7280`,600:`#4b5563`,700:`#374151`,800:`#1f2937`,900:`#111827`,950:`#030712`},zinc:{50:`#fafafa`,100:`#f4f4f5`,200:`#e4e4e7`,300:`#d4d4d8`,400:`#a1a1aa`,500:`#71717a`,600:`#52525b`,700:`#3f3f46`,800:`#27272a`,900:`#18181b`,950:`#09090b`},neutral:{50:`#fafafa`,100:`#f5f5f5`,200:`#e5e5e5`,300:`#d4d4d4`,400:`#a3a3a3`,500:`#737373`,600:`#525252`,700:`#404040`,800:`#262626`,900:`#171717`,950:`#0a0a0a`},stone:{50:`#fafaf9`,100:`#f5f5f4`,200:`#e7e5e4`,300:`#d6d3d1`,400:`#a8a29e`,500:`#78716c`,600:`#57534e`,700:`#44403c`,800:`#292524`,900:`#1c1917`,950:`#0c0a09`}},semantic:{transitionDuration:`0.2s`,focusRing:{width:`1px`,style:`solid`,color:`{primary.color}`,offset:`2px`,shadow:`none`},disabledOpacity:`0.6`,iconSize:`1rem`,anchorGutter:`2px`,primary:{50:`{emerald.50}`,100:`{emerald.100}`,200:`{emerald.200}`,300:`{emerald.300}`,400:`{emerald.400}`,500:`{emerald.500}`,600:`{emerald.600}`,700:`{emerald.700}`,800:`{emerald.800}`,900:`{emerald.900}`,950:`{emerald.950}`,color:`light-dark({primary.500}, {primary.400})`,contrastColor:`light-dark(#ffffff, {surface.900})`,hoverColor:`light-dark({primary.600}, {primary.300})`,activeColor:`light-dark({primary.700}, {primary.200})`},formField:{paddingX:`0.75rem`,paddingY:`0.5rem`,sm:{fontSize:`0.875rem`,paddingX:`0.625rem`,paddingY:`0.375rem`},lg:{fontSize:`1.125rem`,paddingX:`0.875rem`,paddingY:`0.625rem`},borderRadius:`{border.radius.md}`,focusRing:{width:`0`,style:`none`,color:`transparent`,offset:`0`,shadow:`none`},transitionDuration:`{transition.duration}`,background:`light-dark({surface.0}, {surface.950})`,disabledBackground:`light-dark({surface.200}, {surface.700})`,filledBackground:`light-dark({surface.50}, {surface.800})`,filledHoverBackground:`light-dark({surface.50}, {surface.800})`,filledFocusBackground:`light-dark({surface.50}, {surface.800})`,borderColor:`light-dark({surface.300}, {surface.600})`,hoverBorderColor:`light-dark({surface.400}, {surface.500})`,focusBorderColor:`{primary.color}`,invalidBorderColor:`light-dark({red.400}, {red.300})`,color:`light-dark({surface.700}, {surface.0})`,disabledColor:`light-dark({surface.500}, {surface.400})`,placeholderColor:`light-dark({surface.500}, {surface.400})`,invalidPlaceholderColor:`light-dark({red.600}, {red.400})`,floatLabelColor:`light-dark({surface.500}, {surface.400})`,floatLabelFocusColor:`light-dark({primary.600}, {primary.color})`,floatLabelActiveColor:`light-dark({surface.500}, {surface.400})`,floatLabelInvalidColor:`{form.field.invalid.placeholder.color}`,iconColor:`{surface.400}`,shadow:`0 0 #0000, 0 0 #0000, 0 1px 2px 0 rgba(18, 18, 23, 0.05)`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},list:{padding:`0.25rem 0.25rem`,gap:`2px`,header:{padding:`0.5rem 1rem 0.25rem 1rem`},option:{padding:`0.5rem 0.75rem`,borderRadius:`{border.radius.sm}`,focusBackground:`light-dark({surface.100}, {surface.800})`,selectedBackground:`{highlight.background}`,selectedFocusBackground:`{highlight.focus.background}`,color:`{text.color}`,focusColor:`{text.hover.color}`,selectedColor:`{highlight.color}`,selectedFocusColor:`{highlight.focus.color}`,icon:{color:`light-dark({surface.400}, {surface.500})`,focusColor:`light-dark({surface.500}, {surface.400})`},fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`,transitionDuration:`0s`,selectedFontWeight:`{typography.font.weight}`},optionGroup:{padding:`0.5rem 0.75rem`,fontWeight:`600`,background:`transparent`,color:`{text.muted.color}`,fontSize:`{typography.font.size}`}},content:{borderRadius:`{border.radius.md}`,background:`light-dark({surface.0}, {surface.900})`,hoverBackground:`light-dark({surface.100}, {surface.800})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`{text.color}`,hoverColor:`{text.hover.color}`},mask:{transitionDuration:`0.3s`,background:`light-dark(rgba(0,0,0,0.4), rgba(0,0,0,0.6))`,color:`{surface.200}`},navigation:{list:{padding:`0.25rem 0.25rem`,gap:`2px`},item:{padding:`0.5rem 0.75rem`,borderRadius:`{border.radius.sm}`,gap:`0.5rem`,focusBackground:`light-dark({surface.100}, {surface.800})`,activeBackground:`light-dark({surface.100}, {surface.800})`,color:`{text.color}`,focusColor:`{text.hover.color}`,activeColor:`{text.hover.color}`,icon:{color:`light-dark({surface.400}, {surface.500})`,focusColor:`light-dark({surface.500}, {surface.400})`,activeColor:`light-dark({surface.500}, {surface.400})`,size:`{icon.size}`},label:{fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},transitionDuration:`0s`},submenuLabel:{padding:`0.5rem 0.75rem`,fontWeight:`600`,background:`transparent`,color:`{text.muted.color}`,fontSize:`{typography.font.size}`},submenuIcon:{size:`0.875rem`,color:`light-dark({surface.400}, {surface.500})`,focusColor:`light-dark({surface.500}, {surface.400})`,activeColor:`light-dark({surface.500}, {surface.400})`}},overlay:{select:{borderRadius:`{border.radius.md}`,shadow:`0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1)`,background:`light-dark({surface.0}, {surface.900})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`{text.color}`},popover:{borderRadius:`{border.radius.md}`,padding:`0.75rem`,shadow:`0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1)`,background:`light-dark({surface.0}, {surface.900})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`{text.color}`},modal:{borderRadius:`{border.radius.xl}`,padding:`1.25rem`,shadow:`0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.1)`,background:`light-dark({surface.0}, {surface.900})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`{text.color}`},navigation:{shadow:`0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1)`}},surface:{0:`#ffffff`,50:`light-dark({slate.50}, {zinc.50})`,100:`light-dark({slate.100}, {zinc.100})`,200:`light-dark({slate.200}, {zinc.200})`,300:`light-dark({slate.300}, {zinc.300})`,400:`light-dark({slate.400}, {zinc.400})`,500:`light-dark({slate.500}, {zinc.500})`,600:`light-dark({slate.600}, {zinc.600})`,700:`light-dark({slate.700}, {zinc.700})`,800:`light-dark({slate.800}, {zinc.800})`,900:`light-dark({slate.900}, {zinc.900})`,950:`light-dark({slate.950}, {zinc.950})`},highlight:{background:`light-dark({primary.50}, color-mix(in srgb, {primary.400}, transparent 84%))`,focusBackground:`light-dark({primary.100}, color-mix(in srgb, {primary.400}, transparent 76%))`,color:`light-dark({primary.700}, rgba(255,255,255,.87))`,focusColor:`light-dark({primary.800}, rgba(255,255,255,.87))`},text:{color:`light-dark({surface.700}, {surface.0})`,hoverColor:`light-dark({surface.800}, {surface.0})`,mutedColor:`light-dark({surface.500}, {surface.400})`,hoverMutedColor:`light-dark({surface.600}, {surface.300})`},typography:{lineHeight:`normal`,fontFamily:`inherit`,fontWeight:`normal`,fontSize:`1rem`}}},pp={root:{borderRadius:`{content.border.radius}`}},mp={root:{padding:`1rem`,background:`{content.background}`,gap:`0.5rem`,transitionDuration:`{transition.duration}`},item:{color:`{text.muted.color}`,hoverColor:`{text.color}`,borderRadius:`{content.border.radius}`,gap:`{navigation.item.gap}`,icon:{color:`{navigation.item.icon.color}`,hoverColor:`{navigation.item.icon.focus.color}`,size:`{navigation.item.icon.size}`},focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},separator:{color:`{navigation.item.icon.color}`}},hp={root:{borderRadius:`{form.field.border.radius}`,roundedBorderRadius:`2rem`,gap:`0.5rem`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,iconOnlyWidth:`2.5rem`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`,iconOnlyWidth:`2rem`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`,iconOnlyWidth:`3rem`},label:{fontWeight:`500`},raisedShadow:`0 3px 1px -2px rgba(0, 0, 0, 0.2), 0 2px 2px 0 rgba(0, 0, 0, 0.14), 0 1px 5px 0 rgba(0, 0, 0, 0.12)`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,offset:`{focus.ring.offset}`},badgeSize:`1rem`,transitionDuration:`{form.field.transition.duration}`,primary:{background:`{primary.color}`,hoverBackground:`{primary.hover.color}`,activeBackground:`{primary.active.color}`,borderColor:`{primary.color}`,hoverBorderColor:`{primary.hover.color}`,activeBorderColor:`{primary.active.color}`,color:`{primary.contrast.color}`,hoverColor:`{primary.contrast.color}`,activeColor:`{primary.contrast.color}`,focusRing:{color:`{primary.color}`,shadow:`none`}},secondary:{background:`light-dark({surface.100}, {surface.800})`,hoverBackground:`light-dark({surface.200}, {surface.700})`,activeBackground:`light-dark({surface.300}, {surface.600})`,borderColor:`light-dark({surface.100}, {surface.800})`,hoverBorderColor:`light-dark({surface.200}, {surface.700})`,activeBorderColor:`light-dark({surface.300}, {surface.600})`,color:`light-dark({surface.600}, {surface.300})`,hoverColor:`light-dark({surface.700}, {surface.200})`,activeColor:`light-dark({surface.800}, {surface.100})`,focusRing:{color:`light-dark({surface.600}, {surface.300})`,shadow:`none`}},info:{background:`light-dark({sky.500}, {sky.400})`,hoverBackground:`light-dark({sky.600}, {sky.300})`,activeBackground:`light-dark({sky.700}, {sky.200})`,borderColor:`light-dark({sky.500}, {sky.400})`,hoverBorderColor:`light-dark({sky.600}, {sky.300})`,activeBorderColor:`light-dark({sky.700}, {sky.200})`,color:`light-dark(#ffffff, {sky.950})`,hoverColor:`light-dark(#ffffff, {sky.950})`,activeColor:`light-dark(#ffffff, {sky.950})`,focusRing:{color:`light-dark({sky.500}, {sky.400})`,shadow:`none`}},success:{background:`light-dark({green.500}, {green.400})`,hoverBackground:`light-dark({green.600}, {green.300})`,activeBackground:`light-dark({green.700}, {green.200})`,borderColor:`light-dark({green.500}, {green.400})`,hoverBorderColor:`light-dark({green.600}, {green.300})`,activeBorderColor:`light-dark({green.700}, {green.200})`,color:`light-dark(#ffffff, {green.950})`,hoverColor:`light-dark(#ffffff, {green.950})`,activeColor:`light-dark(#ffffff, {green.950})`,focusRing:{color:`light-dark({green.500}, {green.400})`,shadow:`none`}},warn:{background:`light-dark({orange.500}, {orange.400})`,hoverBackground:`light-dark({orange.600}, {orange.300})`,activeBackground:`light-dark({orange.700}, {orange.200})`,borderColor:`light-dark({orange.500}, {orange.400})`,hoverBorderColor:`light-dark({orange.600}, {orange.300})`,activeBorderColor:`light-dark({orange.700}, {orange.200})`,color:`light-dark(#ffffff, {orange.950})`,hoverColor:`light-dark(#ffffff, {orange.950})`,activeColor:`light-dark(#ffffff, {orange.950})`,focusRing:{color:`light-dark({orange.500}, {orange.400})`,shadow:`none`}},help:{background:`light-dark({purple.500}, {purple.400})`,hoverBackground:`light-dark({purple.600}, {purple.300})`,activeBackground:`light-dark({purple.700}, {purple.200})`,borderColor:`light-dark({purple.500}, {purple.400})`,hoverBorderColor:`light-dark({purple.600}, {purple.300})`,activeBorderColor:`light-dark({purple.700}, {purple.200})`,color:`light-dark(#ffffff, {purple.950})`,hoverColor:`light-dark(#ffffff, {purple.950})`,activeColor:`light-dark(#ffffff, {purple.950})`,focusRing:{color:`light-dark({purple.500}, {purple.400})`,shadow:`none`}},danger:{background:`light-dark({red.500}, {red.400})`,hoverBackground:`light-dark({red.600}, {red.300})`,activeBackground:`light-dark({red.700}, {red.200})`,borderColor:`light-dark({red.500}, {red.400})`,hoverBorderColor:`light-dark({red.600}, {red.300})`,activeBorderColor:`light-dark({red.700}, {red.200})`,color:`light-dark(#ffffff, {red.950})`,hoverColor:`light-dark(#ffffff, {red.950})`,activeColor:`light-dark(#ffffff, {red.950})`,focusRing:{color:`light-dark({red.500}, {red.400})`,shadow:`none`}},contrast:{background:`light-dark({surface.950}, {surface.0})`,hoverBackground:`light-dark({surface.900}, {surface.100})`,activeBackground:`light-dark({surface.800}, {surface.200})`,borderColor:`light-dark({surface.950}, {surface.0})`,hoverBorderColor:`light-dark({surface.900}, {surface.100})`,activeBorderColor:`light-dark({surface.800}, {surface.200})`,color:`light-dark({surface.0}, {surface.950})`,hoverColor:`light-dark({surface.0}, {surface.950})`,activeColor:`light-dark({surface.0}, {surface.950})`,focusRing:{color:`light-dark({surface.950}, {surface.0})`,shadow:`none`}},fontSize:`{form.field.font.size}`},outlined:{primary:{hoverBackground:`light-dark({primary.50}, color-mix(in srgb, {primary.color}, transparent 96%))`,activeBackground:`light-dark({primary.100}, color-mix(in srgb, {primary.color}, transparent 84%))`,borderColor:`light-dark({primary.200}, {primary.700})`,color:`{primary.color}`},secondary:{hoverBackground:`light-dark({surface.50}, rgba(255,255,255,0.04))`,activeBackground:`light-dark({surface.100}, rgba(255,255,255,0.16))`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`light-dark({surface.500}, {surface.400})`},success:{hoverBackground:`light-dark({green.50}, color-mix(in srgb, {green.400}, transparent 96%))`,activeBackground:`light-dark({green.100}, color-mix(in srgb, {green.400}, transparent 84%))`,borderColor:`light-dark({green.200}, {green.700})`,color:`light-dark({green.500}, {green.400})`},info:{hoverBackground:`light-dark({sky.50}, color-mix(in srgb, {sky.400}, transparent 96%))`,activeBackground:`light-dark({sky.100}, color-mix(in srgb, {sky.400}, transparent 84%))`,borderColor:`light-dark({sky.200}, {sky.700})`,color:`light-dark({sky.500}, {sky.400})`},warn:{hoverBackground:`light-dark({orange.50}, color-mix(in srgb, {orange.400}, transparent 96%))`,activeBackground:`light-dark({orange.100}, color-mix(in srgb, {orange.400}, transparent 84%))`,borderColor:`light-dark({orange.200}, {orange.700})`,color:`light-dark({orange.500}, {orange.400})`},help:{hoverBackground:`light-dark({purple.50}, color-mix(in srgb, {purple.400}, transparent 96%))`,activeBackground:`light-dark({purple.100}, color-mix(in srgb, {purple.400}, transparent 84%))`,borderColor:`light-dark({purple.200}, {purple.700})`,color:`light-dark({purple.500}, {purple.400})`},danger:{hoverBackground:`light-dark({red.50}, color-mix(in srgb, {red.400}, transparent 96%))`,activeBackground:`light-dark({red.100}, color-mix(in srgb, {red.400}, transparent 84%))`,borderColor:`light-dark({red.200}, {red.700})`,color:`light-dark({red.500}, {red.400})`},contrast:{hoverBackground:`light-dark({surface.50}, {surface.800})`,activeBackground:`light-dark({surface.100}, {surface.700})`,borderColor:`light-dark({surface.700}, {surface.500})`,color:`light-dark({surface.950}, {surface.0})`},plain:{hoverBackground:`light-dark({surface.50}, {surface.800})`,activeBackground:`light-dark({surface.100}, {surface.700})`,borderColor:`light-dark({surface.200}, {surface.600})`,color:`light-dark({surface.700}, {surface.0})`}},text:{primary:{hoverBackground:`light-dark({primary.50}, color-mix(in srgb, {primary.color}, transparent 96%))`,activeBackground:`light-dark({primary.100}, color-mix(in srgb, {primary.color}, transparent 84%))`,color:`{primary.color}`},secondary:{hoverBackground:`light-dark({surface.50}, {surface.800})`,activeBackground:`light-dark({surface.100}, {surface.700})`,color:`light-dark({surface.500}, {surface.400})`},success:{hoverBackground:`light-dark({green.50}, color-mix(in srgb, {green.400}, transparent 96%))`,activeBackground:`light-dark({green.100}, color-mix(in srgb, {green.400}, transparent 84%))`,color:`light-dark({green.500}, {green.400})`},info:{hoverBackground:`light-dark({sky.50}, color-mix(in srgb, {sky.400}, transparent 96%))`,activeBackground:`light-dark({sky.100}, color-mix(in srgb, {sky.400}, transparent 84%))`,color:`light-dark({sky.500}, {sky.400})`},warn:{hoverBackground:`light-dark({orange.50}, color-mix(in srgb, {orange.400}, transparent 96%))`,activeBackground:`light-dark({orange.100}, color-mix(in srgb, {orange.400}, transparent 84%))`,color:`light-dark({orange.500}, {orange.400})`},help:{hoverBackground:`light-dark({purple.50}, color-mix(in srgb, {purple.400}, transparent 96%))`,activeBackground:`light-dark({purple.100}, color-mix(in srgb, {purple.400}, transparent 84%))`,color:`light-dark({purple.500}, {purple.400})`},danger:{hoverBackground:`light-dark({red.50}, color-mix(in srgb, {red.400}, transparent 96%))`,activeBackground:`light-dark({red.100}, color-mix(in srgb, {red.400}, transparent 84%))`,color:`light-dark({red.500}, {red.400})`},contrast:{hoverBackground:`light-dark({surface.50}, {surface.800})`,activeBackground:`light-dark({surface.100}, {surface.700})`,color:`light-dark({surface.950}, {surface.0})`},plain:{hoverBackground:`light-dark({surface.50}, {surface.800})`,activeBackground:`light-dark({surface.100}, {surface.700})`,color:`light-dark({surface.700}, {surface.0})`}},link:{color:`{primary.color}`,hoverColor:`{primary.color}`,activeColor:`{primary.color}`}},gp={root:{background:`{content.background}`,borderRadius:`{border.radius.xl}`,color:`{content.color}`,shadow:`0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px -1px rgba(0, 0, 0, 0.1)`},body:{padding:`1.25rem`,gap:`0.5rem`},caption:{gap:`0.5rem`},title:{fontSize:`1.25rem`,fontWeight:`500`},subtitle:{color:`{text.muted.color}`,fontSize:`1.125rem`,fontWeight:`{typography.font.weight}`}},_p={root:{transitionDuration:`{transition.duration}`},content:{gap:`0.25rem`},indicatorList:{padding:`1rem`,gap:`0.5rem`},indicator:{width:`2rem`,height:`0.5rem`,borderRadius:`{content.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},background:`light-dark({surface.200}, {surface.700})`,hoverBackground:`light-dark({surface.300}, {surface.600})`,activeBackground:`{primary.color}`}},vp={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`},fontWeight:`{form.field.font.weight}`,fontSize:`{form.field.font.size}`},dropdown:{width:`2.5rem`,color:`{form.field.icon.color}`},overlay:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`},list:{padding:`{list.padding}`,gap:`{list.gap}`,mobileIndent:`1rem`},option:{focusBackground:`{list.option.focus.background}`,selectedBackground:`{list.option.selected.background}`,selectedFocusBackground:`{list.option.selected.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,selectedColor:`{list.option.selected.color}`,selectedFocusColor:`{list.option.selected.focus.color}`,padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`,icon:{color:`{list.option.icon.color}`,focusColor:`{list.option.icon.focus.color}`,size:`0.875rem`},selectedFontWeight:`{list.option.selected.font.weight}`,fontWeight:`{list.option.font.weight}`,fontSize:`{list.option.font.size}`},clearIcon:{color:`{form.field.icon.color}`}},yp={root:{borderRadius:`{border.radius.sm}`,width:`1.25rem`,height:`1.25rem`,background:`{form.field.background}`,checkedBackground:`{primary.color}`,checkedHoverBackground:`{primary.hover.color}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.border.color}`,checkedBorderColor:`{primary.color}`,checkedHoverBorderColor:`{primary.hover.color}`,checkedFocusBorderColor:`{primary.color}`,checkedDisabledBorderColor:`{form.field.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,shadow:`{form.field.shadow}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{width:`1rem`,height:`1rem`},lg:{width:`1.5rem`,height:`1.5rem`}},icon:{size:`0.875rem`,color:`{form.field.color}`,checkedColor:`{primary.contrast.color}`,checkedHoverColor:`{primary.contrast.color}`,disabledColor:`{form.field.disabled.color}`,sm:{size:`0.75rem`},lg:{size:`1rem`}}},bp={root:{borderRadius:`16px`,paddingX:`0.75rem`,paddingY:`0.5rem`,gap:`0.5rem`,transitionDuration:`{transition.duration}`,background:`light-dark({surface.100}, {surface.800})`,color:`light-dark({surface.800}, {surface.0})`,focusBackground:`light-dark({surface.200}, {surface.700})`},image:{width:`2rem`,height:`2rem`},icon:{size:`1rem`,color:`light-dark({surface.800}, {surface.0})`},removeIcon:{size:`1rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},color:`light-dark({surface.800}, {surface.0})`},label:{fontWeight:`{typography.font.weight}`,fontSize:`0.875rem`}},xp={root:{transitionDuration:`{transition.duration}`},preview:{width:`1.5rem`,height:`1.5rem`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},panel:{shadow:`{overlay.popover.shadow}`,borderRadius:`{overlay.popover.borderRadius}`,background:`light-dark({surface.800}, {surface.900})`,borderColor:`light-dark({surface.900}, {surface.700})`},handle:{color:`{surface.0}`}},Sp={root:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,height:`28.625rem`},header:{padding:`0.375rem 1.25rem`,background:`{content.background}`,borderColor:`{content.border.color}`},input:{padding:`0.375rem 0`,fontSize:`1.125rem`,fontWeight:`{typography.font.weight}`,color:`{form.field.color}`,placeholderColor:`{form.field.placeholder.color}`},list:{padding:`0.375rem`},empty:{padding:`2.25rem 0`,color:`{content.color}`},footer:{padding:`0.75rem 1.25rem`,background:`{content.background}`,borderColor:`{content.border.color}`}},Cp={root:{borderRadius:`{content.border.radius}`},handle:{background:`{content.background}`,size:`1px`},indicator:{size:`1.75rem`,background:`{content.background}`,borderRadius:`{content.border.radius}`,focusRing:{width:`2px`,style:`solid`,color:`{content.background}`,offset:`2px`},icon:{color:`{text.muted.color}`,size:`{icon.size}`}}},wp={icon:{size:`2rem`,color:`{overlay.modal.color}`},content:{gap:`1rem`},message:{color:`{content.color}`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`}},Tp={root:{background:`{overlay.popover.background}`,borderColor:`{overlay.popover.border.color}`,color:`{overlay.popover.color}`,borderRadius:`{overlay.popover.border.radius}`,shadow:`{overlay.popover.shadow}`,gutter:`10px`,arrowOffset:`1.25rem`},content:{padding:`{overlay.popover.padding}`,gap:`1rem`},icon:{size:`1.5rem`,color:`{overlay.popover.color}`},footer:{gap:`0.5rem`,padding:`0 {overlay.popover.padding} {overlay.popover.padding} {overlay.popover.padding}`},message:{color:`{content.color}`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`}},Ep={root:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`,shadow:`{overlay.navigation.shadow}`,transitionDuration:`{transition.duration}`},list:{padding:`{navigation.list.padding}`,gap:`{navigation.list.gap}`},item:{focusBackground:`{navigation.item.focus.background}`,activeBackground:`{navigation.item.active.background}`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,activeColor:`{navigation.item.active.color}`,padding:`{navigation.item.padding}`,borderRadius:`{navigation.item.border.radius}`,gap:`{navigation.item.gap}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,activeColor:`{navigation.item.icon.active.color}`,size:`{navigation.item.icon.size}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},submenu:{mobileIndent:`1rem`},submenuIcon:{size:`{navigation.submenu.icon.size}`,color:`{navigation.submenu.icon.color}`,focusColor:`{navigation.submenu.icon.focus.color}`,activeColor:`{navigation.submenu.icon.active.color}`},separator:{borderColor:`{content.border.color}`},submenuLabel:{padding:`{navigation.submenu.label.padding}`,fontWeight:`{navigation.submenu.label.font.weight}`,fontSize:`{navigation.submenu.label.font.size}`,background:`{navigation.submenu.label.background}`,color:`{navigation.submenu.label.color}`}},Dp=`\n"
    "    li.p-autocomplete-option,\n"
    "    div.p-cascadeselect-option-content,\n"
    "    li.p-listbox-option,\n"
    "    li.p-multiselect-option,\n"
    "    li.p-select-option,\n"
    "    li.p-listbox-option,\n"
    "    div.p-tree-node-content,\n"
    "    li.p-datatable-filter-constraint,\n"
    "    .p-datatable .p-datatable-tbody > tr,\n"
    "    .p-treetable .p-treetable-tbody > tr,\n"
    "    div.p-menu-item-content,\n"
    "    div.p-tieredmenu-item-content,\n"
    "    div.p-contextmenu-item-content,\n"
    "    div.p-menubar-item-content,\n"
    "    div.p-megamenu-item-content,\n"
    "    div.p-panelmenu-header-content,\n"
    "    div.p-panelmenu-item-content,\n"
    "    th.p-datatable-header-cell,\n"
    "    th.p-treetable-header-cell,\n"
    "    thead.p-datatable-thead > tr > th,\n"
    "    .p-treetable thead.p-treetable-thead>tr>th {\n"
    "        transition: none;\n"
    "    }\n"
    "`,Op={root:{transitionDuration:`{transition.duration}`,borderColor:`light-dark({content.border.color}, {surface.800})`},header:{background:`{content.background}`,borderColor:`{datatable.border.color}`,color:`{content.color}`,borderWidth:`0 0 1px 0`,padding:`0.75rem 1rem`,sm:{padding:`0.375rem 0.5rem`},lg:{padding:`1rem 1.25rem`}},headerCell:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,selectedBackground:`{content.background}`,borderColor:`{datatable.border.color}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,selectedColor:`{content.color}`,gap:`0.5rem`,padding:`0.75rem 1rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`},sm:{padding:`0.375rem 0.5rem`},lg:{padding:`1rem 1.25rem`}},columnTitle:{fontWeight:`600`,fontSize:`{typography.font.size}`},row:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,selectedBackground:`{highlight.background}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,selectedColor:`{highlight.color}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`},stripedBackground:`light-dark({surface.50}, {surface.950})`},bodyCell:{borderColor:`{datatable.border.color}`,padding:`0.75rem 1rem`,sm:{padding:`0.375rem 0.5rem`},lg:{padding:`1rem 1.25rem`},selectedBorderColor:`light-dark({primary.100}, {primary.900})`,fontWeight:`{typography.font.size}`,fontSize:`{typography.font.size}`},footerCell:{background:`{content.background}`,borderColor:`{datatable.border.color}`,color:`{content.color}`,padding:`0.75rem 1rem`,sm:{padding:`0.375rem 0.5rem`},lg:{padding:`1rem 1.25rem`}},columnFooter:{fontWeight:`600`,fontSize:`{typography.font.size}`},footer:{background:`{content.background}`,borderColor:`{datatable.border.color}`,color:`{content.color}`,borderWidth:`0 0 1px 0`,padding:`0.75rem 1rem`,sm:{padding:`0.375rem 0.5rem`},lg:{padding:`1rem 1.25rem`}},dropPoint:{color:`{primary.color}`},columnResizer:{width:`0.5rem`},resizeIndicator:{width:`1px`,color:`{primary.color}`},sortIcon:{color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,size:`0.875rem`},loadingIcon:{size:`2rem`},rowToggleButton:{hoverBackground:`{content.hover.background}`,selectedHoverBackground:`{content.background}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,selectedHoverColor:`{primary.color}`,size:`1.75rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},filter:{inlineGap:`0.5rem`,overlaySelect:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`},overlayPopover:{background:`{overlay.popover.background}`,borderColor:`{overlay.popover.border.color}`,borderRadius:`{overlay.popover.border.radius}`,color:`{overlay.popover.color}`,shadow:`{overlay.popover.shadow}`,padding:`{overlay.popover.padding}`,gap:`0.5rem`},rule:{borderColor:`{content.border.color}`},constraintList:{padding:`{list.padding}`,gap:`{list.gap}`},constraint:{focusBackground:`{list.option.focus.background}`,selectedBackground:`{list.option.selected.background}`,selectedFocusBackground:`{list.option.selected.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,selectedColor:`{list.option.selected.color}`,selectedFocusColor:`{list.option.selected.focus.color}`,separator:{borderColor:`{content.border.color}`},padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`}},paginatorTop:{borderColor:`{datatable.border.color}`,borderWidth:`0 0 1px 0`},paginatorBottom:{borderColor:`{datatable.border.color}`,borderWidth:`0 0 1px 0`},css:`\n"
    "    .p-datatable-mask.p-overlay-mask {\n"
    "        --px-mask-background: light-dark(rgba(255,255,255,0.5),rgba(0,0,0,0.3));\n"
    "    }\n"
    "`},kp={root:{borderColor:`transparent`,borderWidth:`0`,borderRadius:`0`,padding:`0`},header:{background:`{content.background}`,color:`{content.color}`,borderColor:`{content.border.color}`,borderWidth:`0 0 1px 0`,padding:`0.75rem 1rem`,borderRadius:`0`},content:{background:`{content.background}`,color:`{content.color}`,borderColor:`transparent`,borderWidth:`0`,padding:`0`,borderRadius:`0`},footer:{background:`{content.background}`,color:`{content.color}`,borderColor:`{content.border.color}`,borderWidth:`1px 0 0 0`,padding:`0.75rem 1rem`,borderRadius:`0`},paginatorTop:{borderColor:`{content.border.color}`,borderWidth:`0 0 1px 0`},paginatorBottom:{borderColor:`{content.border.color}`,borderWidth:`1px 0 0 0`}},Ap={root:{transitionDuration:`{transition.duration}`},panel:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`,shadow:`{overlay.popover.shadow}`,padding:`{overlay.popover.padding}`},header:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,padding:`0 0 0.5rem 0`},title:{gap:`0.5rem`,fontWeight:`500`,fontSize:`{typography.font.size}`},dropdown:{width:`2.5rem`,sm:{width:`2rem`},lg:{width:`3rem`},borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.border.color}`,activeBorderColor:`{form.field.border.color}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},background:`light-dark({surface.100}, {surface.800})`,hoverBackground:`light-dark({surface.200}, {surface.700})`,activeBackground:`light-dark({surface.300}, {surface.600})`,color:`light-dark({surface.600}, {surface.300})`,hoverColor:`light-dark({surface.700}, {surface.200})`,activeColor:`light-dark({surface.800}, {surface.100})`},inputIcon:{color:`{form.field.icon.color}`},selectMonth:{hoverBackground:`{content.hover.background}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,padding:`0.25rem 0.5rem`,borderRadius:`{content.border.radius}`,fontWeight:`500`,fontSize:`{typography.font.size}`},selectYear:{hoverBackground:`{content.hover.background}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,padding:`0.25rem 0.5rem`,borderRadius:`{content.border.radius}`,fontWeight:`500`,fontSize:`{typography.font.size}`},group:{borderColor:`{content.border.color}`,gap:`{overlay.popover.padding}`},dayView:{margin:`0.5rem 0 0 0`},weekDay:{padding:`0.25rem`,fontWeight:`500`,color:`{content.color}`,fontSize:`{typography.font.size}`},date:{hoverBackground:`{content.hover.background}`,selectedBackground:`{primary.color}`,rangeSelectedBackground:`{highlight.background}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,selectedColor:`{primary.contrast.color}`,rangeSelectedColor:`{highlight.color}`,width:`2rem`,height:`2rem`,borderRadius:`50%`,padding:`0.25rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},monthView:{margin:`0.5rem 0 0 0`},month:{padding:`0.375rem`,borderRadius:`{content.border.radius}`},yearView:{margin:`0.5rem 0 0 0`},year:{padding:`0.375rem`,borderRadius:`{content.border.radius}`},buttonbar:{padding:`0.5rem 0 0 0`,borderColor:`{content.border.color}`},timePicker:{padding:`0.5rem 0 0 0`,borderColor:`{content.border.color}`,gap:`0.5rem`,buttonGap:`0.25rem`,color:`{content.color}`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},today:{background:`light-dark({surface.200}, {surface.700})`,color:`light-dark({surface.900}, {surface.0})`}},jp={root:{background:`{overlay.modal.background}`,borderColor:`{overlay.modal.border.color}`,color:`{overlay.modal.color}`,borderRadius:`{overlay.modal.border.radius}`,shadow:`{overlay.modal.shadow}`},header:{padding:`{overlay.modal.padding}`,gap:`0.5rem`},title:{fontSize:`1.25rem`,fontWeight:`600`},content:{padding:`0 {overlay.modal.padding} {overlay.modal.padding} {overlay.modal.padding}`},footer:{padding:`0 {overlay.modal.padding} {overlay.modal.padding} {overlay.modal.padding}`,gap:`0.5rem`}},Mp={root:{borderColor:`{content.border.color}`},content:{background:`{content.background}`,color:`{text.color}`},horizontal:{margin:`1rem 0`,padding:`0 1rem`,content:{padding:`0 0.5rem`}},vertical:{margin:`0 1rem`,padding:`0.5rem 0`,content:{padding:`0.5rem 0`}}},Np={root:{background:`rgba(255, 255, 255, 0.1)`,borderColor:`rgba(255, 255, 255, 0.2)`,padding:`0.5rem`,borderRadius:`{border.radius.xl}`},item:{borderRadius:`{content.border.radius}`,padding:`0.5rem`,size:`3rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},Pp={root:{background:`{overlay.modal.background}`,borderColor:`{overlay.modal.border.color}`,color:`{overlay.modal.color}`,shadow:`{overlay.modal.shadow}`},header:{padding:`{overlay.modal.padding}`},title:{fontSize:`1.5rem`,fontWeight:`600`},content:{padding:`0 {overlay.modal.padding} {overlay.modal.padding} {overlay.modal.padding}`},footer:{padding:`{overlay.modal.padding}`}},Fp={toolbar:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`},toolbarItem:{color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{primary.color}`},overlay:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`,padding:`{list.padding}`},overlayOption:{focusBackground:`{list.option.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`},content:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`}},Ip={root:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,color:`{content.color}`,padding:`0 1.125rem 1.125rem 1.125rem`,transitionDuration:`{transition.duration}`},legend:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,borderRadius:`{content.border.radius}`,borderWidth:`1px`,borderColor:`transparent`,padding:`0.5rem 0.75rem`,gap:`0.5rem`,fontWeight:`600`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},fontSize:`{typography.font.size}`},toggleIcon:{color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`},content:{padding:`0`}},Lp={root:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`,transitionDuration:`{transition.duration}`},header:{background:`transparent`,color:`{text.color}`,padding:`1.125rem`,borderColor:`unset`,borderWidth:`0`,borderRadius:`0`,gap:`0.5rem`},content:{highlightBorderColor:`{primary.color}`,padding:`0 1.125rem 1.125rem 1.125rem`,gap:`1rem`},file:{padding:`1rem`,gap:`1rem`,borderColor:`{content.border.color}`,info:{gap:`0.5rem`}},fileList:{gap:`0.5rem`},progressbar:{height:`0.25rem`},basic:{gap:`0.5rem`},fileName:{color:`{text.color}`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},fileSize:{color:`{text.muted.color}`,fontWeight:`{typography.font.weight}`,fontSize:`0.875rem`}},Rp={root:{color:`{form.field.float.label.color}`,focusColor:`{form.field.float.label.focus.color}`,activeColor:`{form.field.float.label.active.color}`,invalidColor:`{form.field.float.label.invalid.color}`,transitionDuration:`0.2s`,positionX:`{form.field.padding.x}`,positionY:`{form.field.padding.y}`,fontWeight:`500`,active:{fontSize:`0.75rem`,fontWeight:`400`},fontSize:`{form.field.font.size}`},over:{active:{top:`-1.25rem`}},in:{input:{paddingTop:`1.5rem`,paddingBottom:`{form.field.padding.y}`},active:{top:`{form.field.padding.y}`}},on:{borderRadius:`{border.radius.xs}`,active:{background:`{form.field.background}`,padding:`0 0.125rem`}}},zp={root:{borderWidth:`1px`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,transitionDuration:`{transition.duration}`},navButton:{background:`rgba(255, 255, 255, 0.1)`,hoverBackground:`rgba(255, 255, 255, 0.2)`,color:`{surface.100}`,hoverColor:`{surface.0}`,size:`3rem`,gutter:`0.5rem`,prev:{borderRadius:`50%`},next:{borderRadius:`50%`},focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},navIcon:{size:`1.5rem`},thumbnailsContent:{background:`{content.background}`,padding:`1rem 0.25rem`},thumbnailNavButton:{size:`2rem`,borderRadius:`{content.border.radius}`,gutter:`0.5rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},hoverBackground:`light-dark({surface.100}, {surface.700})`,color:`light-dark({surface.600}, {surface.400})`,hoverColor:`light-dark({surface.700}, {surface.0})`},thumbnailNavButtonIcon:{size:`1rem`},caption:{background:`rgba(0, 0, 0, 0.5)`,color:`{surface.100}`,padding:`1rem`},indicatorList:{gap:`0.5rem`,padding:`1rem`},indicatorButton:{width:`1rem`,height:`1rem`,activeBackground:`{primary.color}`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},background:`light-dark({surface.200}, {surface.700})`,hoverBackground:`light-dark({surface.300}, {surface.600})`},insetIndicatorList:{background:`rgba(0, 0, 0, 0.5)`},insetIndicatorButton:{background:`rgba(255, 255, 255, 0.4)`,hoverBackground:`rgba(255, 255, 255, 0.6)`,activeBackground:`rgba(255, 255, 255, 0.9)`},closeButton:{size:`3rem`,gutter:`0.5rem`,background:`rgba(255, 255, 255, 0.1)`,hoverBackground:`rgba(255, 255, 255, 0.2)`,color:`{surface.50}`,hoverColor:`{surface.0}`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},closeButtonIcon:{size:`1.5rem`}},Bp={backdrop:{background:`{surface.950}`},header:{padding:`0.875rem 1.125rem`,background:`{surface.950}`},footer:{padding:`0.25rem 0`,background:`{surface.950}`,borderColor:`{surface.800}`},item:{transitionDuration:`0.3s`},action:{size:`2.625rem`,borderRadius:`50%`,color:`{surface.400}`,hoverBackground:`{surface.800}`,hoverColor:`{surface.0}`,disabledOpacity:`{disabled.opacity}`,transitionDuration:`{transition.duration}`,icon:{size:`1.125rem`}},navigation:{background:`color-mix(in srgb, {surface.800}, transparent 40%)`,size:`2.625rem`,borderRadius:`50%`,color:`{surface.400}`,hoverBackground:`{surface.800}`,hoverColor:`{surface.0}`,offset:`0.625rem`,transitionDuration:`{transition.duration}`,icon:{size:`1.125rem`}},thumbnail:{size:`5.75rem`,padding:`0.25rem`,background:`{surface.800}`,borderRadius:`0.25rem`,borderWidth:`3px`,hoverBorderColor:`{surface.700}`,activeBorderColor:`{primary.color}`,activeScale:`0.85`,transitionDuration:`{transition.duration}`},thumbnailContent:{padding:`0.25rem 0`}},Vp={icon:{color:`{form.field.icon.color}`}},Hp={root:{color:`{form.field.float.label.color}`,focusColor:`{form.field.float.label.focus.color}`,invalidColor:`{form.field.float.label.invalid.color}`,transitionDuration:`0.2s`,positionX:`{form.field.padding.x}`,top:`{form.field.padding.y}`,fontSize:`0.75rem`,fontWeight:`400`},input:{paddingTop:`1.5rem`,paddingBottom:`{form.field.padding.y}`}},Up={root:{transitionDuration:`{transition.duration}`},preview:{icon:{size:`1.5rem`},mask:{background:`{mask.background}`,color:`{mask.color}`}},toolbar:{position:{left:`auto`,right:`1rem`,top:`1rem`,bottom:`auto`},blur:`8px`,background:`rgba(255,255,255,0.1)`,borderColor:`rgba(255,255,255,0.2)`,borderWidth:`1px`,borderRadius:`30px`,padding:`.5rem`,gap:`0.5rem`},action:{hoverBackground:`rgba(255,255,255,0.1)`,color:`{surface.50}`,hoverColor:`{surface.0}`,size:`3rem`,iconSize:`1.5rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},Wp={handle:{size:`15px`,hoverSize:`30px`,background:`rgba(255,255,255,0.3)`,hoverBackground:`rgba(255,255,255,0.3)`,borderColor:`unset`,hoverBorderColor:`unset`,borderWidth:`0`,borderRadius:`50%`,transitionDuration:`{transition.duration}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`rgba(255,255,255,0.3)`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},Gp={root:{padding:`{form.field.padding.y} {form.field.padding.x}`,borderRadius:`{content.border.radius}`,gap:`0.5rem`},text:{fontWeight:`500`},icon:{size:`1rem`},info:{background:`light-dark(color-mix(in srgb, {blue.50}, transparent 5%), color-mix(in srgb, {blue.500}, transparent 84%))`,borderColor:`light-dark({blue.200}, color-mix(in srgb, {blue.700}, transparent 64%))`,color:`light-dark({blue.600}, {blue.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {blue.500}, transparent 96%)`},success:{background:`light-dark(color-mix(in srgb, {green.50}, transparent 5%), color-mix(in srgb, {green.500}, transparent 84%))`,borderColor:`light-dark({green.200}, color-mix(in srgb, {green.700}, transparent 64%))`,color:`light-dark({green.600}, {green.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {green.500}, transparent 96%)`},warn:{background:`light-dark(color-mix(in srgb,{yellow.50}, transparent 5%), color-mix(in srgb, {yellow.500}, transparent 84%))`,borderColor:`light-dark({yellow.200}, color-mix(in srgb, {yellow.700}, transparent 64%))`,color:`light-dark({yellow.600}, {yellow.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {yellow.500}, transparent 96%)`},error:{background:`light-dark(color-mix(in srgb, {red.50}, transparent 5%), color-mix(in srgb, {red.500}, transparent 84%))`,borderColor:`light-dark({red.200}, color-mix(in srgb, {red.700}, transparent 64%))`,color:`light-dark({red.600}, {red.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {red.500}, transparent 96%)`},secondary:{background:`light-dark({surface.100}, {surface.800})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`light-dark({surface.600}, {surface.300})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {surface.500}, transparent 96%)`},contrast:{background:`light-dark({surface.900}, {surface.0})`,borderColor:`light-dark({surface.950}, {surface.100})`,color:`light-dark({surface.50}, {surface.950})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {surface.950}, transparent 96%)`}},Kp={root:{padding:`{form.field.padding.y} {form.field.padding.x}`,borderRadius:`{content.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},transitionDuration:`{transition.duration}`},display:{hoverBackground:`{content.hover.background}`,hoverColor:`{content.hover.color}`}},qp={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`},chip:{borderRadius:`{border.radius.sm}`,focusBackground:`light-dark({surface.200}, {surface.700})`,color:`light-dark({surface.800}, {surface.0})`}},Jp={root:{borderColor:`{content.border.color}`},area:{borderRadius:`{content.border.radius}`},slider:{borderRadius:`{content.border.radius}`,size:`1.125rem`},handle:{size:`1.125rem`,borderColor:`#ffffff`,borderWidth:`3px`,shadow:`0px 0.5px 0px 0px rgba(0, 0, 0, 0.08), 0px 1px 1px 0px rgba(0, 0, 0, 0.14)`,transitionDuration:`{transition.duration}`,focusRing:{borderWidth:`2px`,borderColor:`#ffffff`,outlineWidth:`2px`,outlineColor:`rgba(255, 255, 255, 0.3)`,outlineOffset:`2px`}},transparencyGrid:{color:`{surface.100}`,background:`#ffffff`,tileSize:`0.625rem`},swatch:{size:`2.625rem`,borderRadius:`{content.border.radius}`}},Yp={addon:{background:`{form.field.background}`,borderColor:`{form.field.border.color}`,color:`{form.field.icon.color}`,borderRadius:`{form.field.border.radius}`,padding:`0.5rem`,minWidth:`2.5rem`,fontWeight:`{form.field.font.weight}`,fontSize:`{form.field.font.size}`}},Xp={root:{transitionDuration:`{transition.duration}`},button:{width:`2.5rem`,borderRadius:`{form.field.border.radius}`,verticalPadding:`{form.field.padding.y}`,background:`transparent`,hoverBackground:`light-dark({surface.100}, {surface.800})`,activeBackground:`light-dark({surface.200}, {surface.700})`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.border.color}`,activeBorderColor:`{form.field.border.color}`,color:`{surface.400}`,hoverColor:`light-dark({surface.500}, {surface.300})`,activeColor:`light-dark({surface.600}, {surface.200})`}},Zp={root:{gap:`0.5rem`},input:{width:`2.5rem`,sm:{width:`2rem`},lg:{width:`3rem`}}},Qp={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,gap:`0.25rem`},item:{borderRadius:`{form.field.border.radius}`}},$p={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`},fontSize:`{form.field.font.size}`,fontWeight:`{form.field.font.weight}`}},em={root:{transitionDuration:`{transition.duration}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},value:{background:`{primary.color}`},range:{background:`{content.border.color}`},text:{color:`{text.muted.color}`,fontSize:`1.25rem`,fontWeight:`normal`}},tm={root:{gap:`0.375rem`,fontSize:`{typography.font.size}`,fontWeight:`500`,textColor:`{text.color}`,disabledOpacity:`{disabled.opacity}`}},nm={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,borderColor:`{form.field.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,shadow:`{form.field.shadow}`,borderRadius:`{form.field.border.radius}`,transitionDuration:`{form.field.transition.duration}`},list:{padding:`{list.padding}`,gap:`{list.gap}`,header:{padding:`{list.header.padding}`}},option:{focusBackground:`{list.option.focus.background}`,selectedBackground:`{list.option.selected.background}`,selectedFocusBackground:`{list.option.selected.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,selectedColor:`{list.option.selected.color}`,selectedFocusColor:`{list.option.selected.focus.color}`,padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`,stripedBackground:`light-dark({surface.50}, {surface.900})`,fontWeight:`{list.option.font.weight}`,fontSize:`{list.option.font.size}`,selectedFontWeight:`{list.option.selected.font.weight}`},optionGroup:{background:`{list.option.group.background}`,color:`{list.option.group.color}`,fontWeight:`{list.option.group.font.weight}`,padding:`{list.option.group.padding}`,fontSize:`{list.option.group.font.size}`},checkmark:{color:`{list.option.color}`,gutterStart:`-0.375rem`,gutterEnd:`0.375rem`},emptyMessage:{padding:`{list.option.padding}`}},rm={root:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,color:`{content.color}`,gap:`0.5rem`,verticalOrientation:{padding:`{navigation.list.padding}`,gap:`{navigation.list.gap}`},horizontalOrientation:{padding:`0.5rem 0.75rem`,gap:`0.5rem`},transitionDuration:`{transition.duration}`},baseItem:{borderRadius:`{content.border.radius}`,padding:`{navigation.item.padding}`},item:{focusBackground:`{navigation.item.focus.background}`,activeBackground:`{navigation.item.active.background}`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,activeColor:`{navigation.item.active.color}`,padding:`{navigation.item.padding}`,borderRadius:`{navigation.item.border.radius}`,gap:`{navigation.item.gap}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,activeColor:`{navigation.item.icon.active.color}`,size:`{navigation.item.icon.size}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},overlay:{padding:`0`,background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,color:`{content.color}`,shadow:`{overlay.navigation.shadow}`,gap:`0.5rem`},submenu:{padding:`{navigation.list.padding}`,gap:`{navigation.list.gap}`},submenuLabel:{padding:`{navigation.submenu.label.padding}`,fontWeight:`{navigation.submenu.label.font.weight}`,background:`{navigation.submenu.label.background}`,color:`{navigation.submenu.label.color}`,fontSize:`{navigation.submenu.label.font.size}`},submenuIcon:{size:`{navigation.submenu.icon.size}`,color:`{navigation.submenu.icon.color}`,focusColor:`{navigation.submenu.icon.focus.color}`,activeColor:`{navigation.submenu.icon.active.color}`},separator:{borderColor:`{content.border.color}`},mobileButton:{borderRadius:`50%`,size:`1.75rem`,color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,hoverBackground:`{content.hover.background}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},im={root:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`,shadow:`{overlay.navigation.shadow}`,transitionDuration:`{transition.duration}`},list:{padding:`{navigation.list.padding}`,gap:`{navigation.list.gap}`},item:{focusBackground:`{navigation.item.focus.background}`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,padding:`{navigation.item.padding}`,borderRadius:`{navigation.item.border.radius}`,gap:`{navigation.item.gap}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,size:`{navigation.item.icon.size}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},submenuLabel:{padding:`{navigation.submenu.label.padding}`,fontWeight:`{navigation.submenu.label.font.weight}`,background:`{navigation.submenu.label.background}`,color:`{navigation.submenu.label.color}`,fontSize:`{navigation.submenu.label.font.size}`},separator:{borderColor:`{content.border.color}`},submenuIcon:{size:`{navigation.submenu.icon.size}`,color:`{navigation.submenu.icon.color}`,focusColor:`{navigation.submenu.icon.focus.color}`}},am={root:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,color:`{content.color}`,gap:`0.5rem`,padding:`0.5rem 0.75rem`,transitionDuration:`{transition.duration}`},baseItem:{borderRadius:`{content.border.radius}`,padding:`{navigation.item.padding}`},item:{focusBackground:`{navigation.item.focus.background}`,activeBackground:`{navigation.item.active.background}`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,activeColor:`{navigation.item.active.color}`,padding:`{navigation.item.padding}`,borderRadius:`{navigation.item.border.radius}`,gap:`{navigation.item.gap}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,activeColor:`{navigation.item.icon.active.color}`,size:`{navigation.item.icon.size}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},submenu:{padding:`{navigation.list.padding}`,gap:`{navigation.list.gap}`,background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,shadow:`{overlay.navigation.shadow}`,mobileIndent:`1rem`,icon:{size:`{navigation.submenu.icon.size}`,color:`{navigation.submenu.icon.color}`,focusColor:`{navigation.submenu.icon.focus.color}`,activeColor:`{navigation.submenu.icon.active.color}`}},separator:{borderColor:`{content.border.color}`},mobileButton:{borderRadius:`50%`,size:`1.75rem`,color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,hoverBackground:`{content.hover.background}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},om={root:{borderRadius:`{content.border.radius}`,borderWidth:`1px`,transitionDuration:`{transition.duration}`},content:{padding:`0.5rem 0.75rem`,gap:`0.5rem`,sm:{padding:`0.375rem 0.625rem`},lg:{padding:`0.625rem 0.875rem`}},text:{fontSize:`1rem`,fontWeight:`500`,sm:{fontSize:`0.875rem`},lg:{fontSize:`1.125rem`}},icon:{size:`1.125rem`,sm:{size:`1rem`},lg:{size:`1.25rem`}},closeButton:{width:`1.75rem`,height:`1.75rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,offset:`{focus.ring.offset}`}},closeIcon:{size:`1rem`,sm:{size:`0.875rem`},lg:{size:`1.125rem`}},outlined:{root:{borderWidth:`1px`}},simple:{content:{padding:`0`}},info:{background:`light-dark(color-mix(in srgb, {blue.50}, transparent 5%), color-mix(in srgb, {blue.500}, transparent 84%))`,borderColor:`light-dark({blue.200}, color-mix(in srgb, {blue.700}, transparent 64%))`,color:`light-dark({blue.600}, {blue.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {blue.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({blue.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({blue.600}, {blue.500})`,shadow:`none`}},outlined:{color:`light-dark({blue.600}, {blue.500})`,borderColor:`light-dark({blue.600}, {blue.500})`},simple:{color:`light-dark({blue.600}, {blue.500})`}},success:{background:`light-dark(color-mix(in srgb, {green.50}, transparent 5%), color-mix(in srgb, {green.500}, transparent 84%))`,borderColor:`light-dark({green.200}, color-mix(in srgb, {green.700}, transparent 64%))`,color:`light-dark({green.600}, {green.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {green.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({green.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({green.600}, {green.500})`,shadow:`none`}},outlined:{color:`light-dark({green.600}, {green.500})`,borderColor:`light-dark({green.600}, {green.500})`},simple:{color:`light-dark({green.600}, {green.500})`}},warn:{background:`light-dark(color-mix(in srgb,{yellow.50}, transparent 5%), color-mix(in srgb, {yellow.500}, transparent 84%))`,borderColor:`light-dark({yellow.200}, color-mix(in srgb, {yellow.700}, transparent 64%))`,color:`light-dark({yellow.600}, {yellow.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {yellow.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({yellow.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({yellow.600}, {yellow.500})`,shadow:`none`}},outlined:{color:`light-dark({yellow.600}, {yellow.500})`,borderColor:`light-dark({yellow.600}, {yellow.500})`},simple:{color:`light-dark({yellow.600}, {yellow.500})`}},error:{background:`light-dark(color-mix(in srgb, {red.50}, transparent 5%), color-mix(in srgb, {red.500}, transparent 84%))`,borderColor:`light-dark({red.200}, color-mix(in srgb, {red.700}, transparent 64%))`,color:`light-dark({red.600}, {red.500})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {red.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({red.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({red.600}, {red.500})`,shadow:`none`}},outlined:{color:`light-dark({red.600}, {red.500})`,borderColor:`light-dark({red.600}, {red.500})`},simple:{color:`light-dark({red.600}, {red.500})`}},secondary:{background:`light-dark({surface.100}, {surface.800})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`light-dark({surface.600}, {surface.300})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {surface.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({surface.200}, {surface.700})`,focusRing:{color:`light-dark({surface.600}, {surface.300})`,shadow:`none`}},outlined:{color:`light-dark({surface.500}, {surface.400})`,borderColor:`light-dark({surface.500}, {surface.400})`},simple:{color:`light-dark({surface.500}, {surface.400})`}},contrast:{background:`light-dark({surface.900}, {surface.0})`,borderColor:`light-dark({surface.950}, {surface.100})`,color:`light-dark({surface.50}, {surface.950})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {surface.950}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({surface.800}, {surface.100})`,focusRing:{color:`light-dark({surface.50}, {surface.950})`,shadow:`none`}},outlined:{color:`light-dark({surface.950}, {surface.0})`,borderColor:`light-dark({surface.950}, {surface.0})`},simple:{color:`light-dark({surface.950}, {surface.0})`}}},sm={root:{borderRadius:`{content.border.radius}`,gap:`1rem`},meters:{background:`{content.border.color}`,size:`0.5rem`},label:{gap:`0.5rem`},labelMarker:{size:`0.5rem`},labelIcon:{size:`1rem`},labelList:{verticalGap:`0.5rem`,horizontalGap:`1rem`},labelText:{fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`}},cm={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`},fontSize:`{form.field.font.size}`,fontWeight:`{form.field.font.weight}`},dropdown:{width:`2.5rem`,color:`{form.field.icon.color}`},overlay:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`},list:{padding:`{list.padding}`,gap:`{list.gap}`,header:{padding:`{list.header.padding}`}},option:{focusBackground:`{list.option.focus.background}`,selectedBackground:`{list.option.selected.background}`,selectedFocusBackground:`{list.option.selected.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,selectedColor:`{list.option.selected.color}`,selectedFocusColor:`{list.option.selected.focus.color}`,padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`,gap:`0.5rem`,fontSize:`{list.option.font.size}`,fontWeight:`{list.option.font.weight}`,selectedFontWeight:`{list.option.selected.font.weight}`},optionGroup:{background:`{list.option.group.background}`,color:`{list.option.group.color}`,fontWeight:`{list.option.group.font.weight}`,padding:`{list.option.group.padding}`,fontSize:`{list.option.group.font.size}`},chip:{borderRadius:`{border.radius.sm}`},clearIcon:{color:`{form.field.icon.color}`},emptyMessage:{padding:`{list.option.padding}`}},lm={root:{padding:`0.375rem 0.75rem`,gap:`0.25rem`},baseItem:{padding:`{navigation.item.padding}`,borderRadius:`{content.border.radius}`,gap:`{navigation.item.gap}`,fontSize:`{navigation.item.label.font.size}`,fontWeight:`500`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,focusBackground:`{navigation.item.focus.background}`,activeColor:`{navigation.item.active.color}`,activeBackground:`{navigation.item.active.background}`,transitionDuration:`{navigation.item.transition.duration}`}},um={root:{gap:`1.125rem`},controls:{gap:`0.5rem`}},dm={root:{gutter:`0.75rem`,transitionDuration:`{transition.duration}`},node:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,selectedBackground:`{highlight.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,selectedColor:`{highlight.color}`,hoverColor:`{content.hover.color}`,padding:`0.75rem 1rem`,toggleablePadding:`0.75rem 1rem 1.25rem 1rem`,borderRadius:`{content.border.radius}`,fontSize:`{typography.font.size}`,fontWeight:`{typography.font.weight}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},nodeToggleButton:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,borderColor:`{content.border.color}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,size:`1.5rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},icon:{size:`0.875rem`}},connector:{color:`{content.border.color}`,borderRadius:`{content.border.radius}`,height:`24px`}},fm={root:{outline:{width:`2px`,color:`{content.background}`}}},pm={root:{padding:`0.5rem 1rem`,gap:`0.25rem`,borderRadius:`{content.border.radius}`,background:`{content.background}`,color:`{content.color}`,transitionDuration:`{transition.duration}`},navButton:{background:`transparent`,hoverBackground:`{content.hover.background}`,selectedBackground:`{highlight.background}`,color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,selectedColor:`{highlight.color}`,width:`2.5rem`,height:`2.5rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},currentPageReport:{color:`{text.muted.color}`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},jumpToPageInput:{maxWidth:`2.5rem`}},mm={root:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`},header:{background:`transparent`,color:`{text.color}`,padding:`1.125rem`,borderColor:`{content.border.color}`,borderWidth:`0`,borderRadius:`0`},toggleableHeader:{padding:`0.375rem 1.125rem`},title:{fontWeight:`600`,fontSize:`{typography.font.size}`},content:{padding:`0 1.125rem 1.125rem 1.125rem`},footer:{padding:`0 1.125rem 1.125rem 1.125rem`}},hm={root:{gap:`0.5rem`,transitionDuration:`{transition.duration}`},panel:{background:`{content.background}`,borderColor:`{content.border.color}`,borderWidth:`1px`,color:`{content.color}`,padding:`0.25rem 0.25rem`,borderRadius:`{content.border.radius}`,first:{borderWidth:`1px`,topBorderRadius:`{content.border.radius}`},last:{borderWidth:`1px`,bottomBorderRadius:`{content.border.radius}`}},item:{focusBackground:`{navigation.item.focus.background}`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,gap:`0.5rem`,padding:`{navigation.item.padding}`,borderRadius:`{content.border.radius}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,size:`{navigation.item.icon.size}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},submenu:{indent:`1rem`},submenuIcon:{color:`{navigation.submenu.icon.color}`,focusColor:`{navigation.submenu.icon.focus.color}`}},gm={meter:{background:`{content.border.color}`,borderRadius:`{content.border.radius}`,height:`.75rem`},icon:{color:`{form.field.icon.color}`},overlay:{background:`{overlay.popover.background}`,borderColor:`{overlay.popover.border.color}`,borderRadius:`{overlay.popover.border.radius}`,color:`{overlay.popover.color}`,padding:`{overlay.popover.padding}`,shadow:`{overlay.popover.shadow}`},content:{gap:`0.5rem`},strength:{weakBackground:`light-dark({red.500}, {red.400})`,mediumBackground:`light-dark({amber.500}, {amber.400})`,strongBackground:`light-dark({green.500}, {green.400})`},meterText:{fontSize:`{typography.font.size}`,fontWeight:`{typography.font.weight}`}},_m={root:{gap:`1.125rem`},controls:{gap:`0.5rem`}},vm={root:{background:`{overlay.popover.background}`,borderColor:`{overlay.popover.border.color}`,color:`{overlay.popover.color}`,borderRadius:`{overlay.popover.border.radius}`,shadow:`{overlay.popover.shadow}`,gutter:`10px`,arrowOffset:`1.25rem`},content:{padding:`{overlay.popover.padding}`}},ym={root:{background:`{content.border.color}`,borderRadius:`{content.border.radius}`,height:`1.25rem`},value:{background:`{primary.color}`},label:{color:`{primary.contrast.color}`,fontSize:`0.75rem`,fontWeight:`600`}},bm={root:{colorOne:`light-dark({red.500}, {red.400})`,colorTwo:`light-dark({blue.500}, {blue.400})`,colorThree:`light-dark({green.500}, {green.400})`,colorFour:`light-dark({yellow.500}, {yellow.400})`}},xm={root:{width:`1.25rem`,height:`1.25rem`,background:`{form.field.background}`,checkedBackground:`{primary.color}`,checkedHoverBackground:`{primary.hover.color}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.border.color}`,checkedBorderColor:`{primary.color}`,checkedHoverBorderColor:`{primary.hover.color}`,checkedFocusBorderColor:`{primary.color}`,checkedDisabledBorderColor:`{form.field.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,shadow:`{form.field.shadow}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{width:`1rem`,height:`1rem`},lg:{width:`1.5rem`,height:`1.5rem`}},icon:{size:`0.75rem`,checkedColor:`{primary.contrast.color}`,checkedHoverColor:`{primary.contrast.color}`,disabledColor:`{form.field.disabled.color}`,sm:{size:`0.5rem`},lg:{size:`1rem`}}},Sm={root:{gap:`0.25rem`,transitionDuration:`{transition.duration}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},icon:{size:`1rem`,color:`{text.muted.color}`,hoverColor:`{primary.color}`,activeColor:`{primary.color}`}},Cm={root:{background:`light-dark(rgba(0,0,0,0.1), rgba(255,255,255,0.3))`}},wm={root:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},viewport:{padding:`1.125rem`},scrollbar:{background:`transparent`,margin:`0.25rem`,size:`0.25rem`,transitionDuration:`{transition.duration}`},handle:{background:`{content.border.color}`},mask:{fadeSize:`40px`}},Tm={root:{transitionDuration:`{transition.duration}`},bar:{size:`9px`,borderRadius:`{border.radius.sm}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},background:`light-dark({surface.100}, {surface.800})`}},Em={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`},fontSize:`{form.field.font.size}`,fontWeight:`{form.field.font.weight}`},dropdown:{width:`2.5rem`,color:`{form.field.icon.color}`},overlay:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`},list:{padding:`{list.padding}`,gap:`{list.gap}`,header:{padding:`{list.header.padding}`}},option:{focusBackground:`{list.option.focus.background}`,selectedBackground:`{list.option.selected.background}`,selectedFocusBackground:`{list.option.selected.focus.background}`,color:`{list.option.color}`,focusColor:`{list.option.focus.color}`,selectedColor:`{list.option.selected.color}`,selectedFocusColor:`{list.option.selected.focus.color}`,padding:`{list.option.padding}`,borderRadius:`{list.option.border.radius}`,fontSize:`{list.option.font.size}`,fontWeight:`{list.option.font.weight}`,selectedFontWeight:`{list.option.selected.font.weight}`},optionGroup:{background:`{list.option.group.background}`,color:`{list.option.group.color}`,fontWeight:`{list.option.group.font.weight}`,padding:`{list.option.group.padding}`,fontSize:`{list.option.group.font.size}`},clearIcon:{color:`{form.field.icon.color}`},checkmark:{color:`{list.option.color}`,gutterStart:`-0.375rem`,gutterEnd:`0.375rem`},emptyMessage:{padding:`{list.option.padding}`}},Dm={root:{borderRadius:`{form.field.border.radius}`,invalidBorderColor:`{form.field.invalid.border.color}`}},Om={root:{borderColor:`{content.border.color}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},layout:{background:`light-dark({surface.50}, {surface.900})`},header:{padding:`0.625rem`,gap:`0.625rem`},footer:{padding:`0.625rem`,gap:`0.625rem`},content:{gap:`0.125rem`},aside:{padding:`0.625rem`},panel:{background:`{content.background}`,color:`{content.color}`,floatingBorderRadius:`{content.border.radius}`,floatingShadow:`0 1px 2px 0 rgb(0 0 0 / 0.05)`},group:{padding:`0.625rem`},groupLabel:{padding:`0 0.625rem`,height:`2.25rem`,borderRadius:`{content.border.radius}`,fontSize:`0.875rem`,fontWeight:`500`,color:`{text.muted.color}`},groupAction:{top:`1rem`,right:`0.875rem`,size:`1.375rem`,borderRadius:`{content.border.radius}`,color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,focusBackground:`{navigation.item.focus.background}`,icon:{size:`{navigation.item.icon.size}`}},menu:{gap:`{navigation.list.gap}`},menuButton:{padding:`0.25rem 0.75rem`,gap:`{navigation.item.gap}`,height:`2.25rem`,borderRadius:`{navigation.item.border.radius}`,fontSize:`{navigation.item.label.font.size}`,fontWeight:`{navigation.item.label.font.weight}`,color:`{navigation.item.color}`,focusBackground:`{navigation.item.focus.background}`,focusColor:`{navigation.item.focus.color}`,activeBackground:`{navigation.item.active.background}`,activeColor:`{navigation.item.active.color}`,iconOnlyWidth:`2.25rem`,withActionPaddingEnd:`2.25rem`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,size:`{navigation.item.icon.size}`}},menuAction:{top:`0.375rem`,right:`0.25rem`,width:`1.375rem`,borderRadius:`{content.border.radius}`,color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,focusBackground:`{navigation.item.focus.background}`,icon:{size:`{navigation.item.icon.size}`}},menuBadge:{top:`0.375rem`,right:`0.25rem`,height:`1.375rem`,minWidth:`1.375rem`,borderRadius:`0.375rem`,padding:`0 0.25rem`,fontSize:`0.875rem`,fontWeight:`500`,background:`{content.hover.background}`,borderColor:`{content.border.color}`,color:`{text.muted.color}`},menuSub:{paddingBlock:`0.125rem`,gap:`0.125rem`,indentMargin:`1rem`,indentPadding:`0.75rem`,collapsibleIndent:`1.75rem`,collapsibleTopMargin:`0.125rem`,collapsibleBorderRadius:`0.375rem`},menuSubButton:{padding:`{navigation.item.padding}`,gap:`{navigation.item.gap}`,height:`2.25rem`,borderRadius:`{navigation.item.border.radius}`,fontSize:`{navigation.item.label.font.size}`,fontWeight:`{navigation.item.label.font.weight}`,color:`{navigation.item.color}`,focusBackground:`{navigation.item.focus.background}`,focusColor:`{navigation.item.focus.color}`,activeBackground:`{navigation.item.active.background}`,activeColor:`{navigation.item.active.color}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,size:`{navigation.item.icon.size}`}},main:{background:`light-dark({surface.50}, {surface.900})`,floatingBackground:`light-dark({surface.50}, {surface.900})`,insetBackground:`light-dark({surface.0}, {surface.950})`,margin:`0.625rem`,borderRadius:`{content.border.radius}`,shadow:`0 1px 2px 0 rgb(0 0 0 / 0.05)`}},km={root:{borderRadius:`{content.border.radius}`,background:`light-dark({surface.200}, rgba(255, 255, 255, 0.06))`,animationBackground:`light-dark(rgba(255,255,255,0.4), rgba(255, 255, 255, 0.04))`}},Am={root:{transitionDuration:`{transition.duration}`},track:{background:`{content.border.color}`,borderRadius:`{content.border.radius}`,size:`3px`},range:{background:`{primary.color}`},handle:{width:`20px`,height:`20px`,borderRadius:`50%`,background:`{content.border.color}`,hoverBackground:`{content.border.color}`,content:{borderRadius:`50%`,hoverBackground:`{content.background}`,width:`16px`,height:`16px`,shadow:`0px 0.5px 0px 0px rgba(0, 0, 0, 0.08), 0px 1px 1px 0px rgba(0, 0, 0, 0.14)`,background:`light-dark({surface.0}, {surface.950})`},focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},jm={root:{gap:`0.5rem`,transitionDuration:`{transition.duration}`}},Mm={root:{borderRadius:`{form.field.border.radius}`,roundedBorderRadius:`2rem`,raisedShadow:`0 3px 1px -2px rgba(0, 0, 0, 0.2), 0 2px 2px 0 rgba(0, 0, 0, 0.14), 0 1px 5px 0 rgba(0, 0, 0, 0.12)`}},Nm={root:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,transitionDuration:`{transition.duration}`},gutter:{background:`{content.border.color}`},handle:{size:`24px`,background:`transparent`,borderRadius:`{content.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}}},Pm={root:{transitionDuration:`{transition.duration}`},separator:{background:`{content.border.color}`,activeBackground:`{primary.color}`,margin:`0 0 0 1.625rem`,size:`2px`},step:{padding:`0.5rem`,gap:`1rem`},stepHeader:{padding:`0`,borderRadius:`{content.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},gap:`0.5rem`},stepTitle:{color:`{text.muted.color}`,activeColor:`{primary.color}`,fontWeight:`500`,fontSize:`{typography.font.size}`},stepNumber:{background:`{content.background}`,activeBackground:`{content.background}`,borderColor:`{content.border.color}`,activeBorderColor:`{content.border.color}`,color:`{text.muted.color}`,activeColor:`{primary.color}`,size:`2rem`,fontSize:`1.143rem`,fontWeight:`500`,borderRadius:`50%`,shadow:`0px 0.5px 0px 0px rgba(0, 0, 0, 0.06), 0px 1px 1px 0px rgba(0, 0, 0, 0.12)`},steppanels:{padding:`0.875rem 0.5rem 1.125rem 0.5rem`},steppanel:{background:`{content.background}`,color:`{content.color}`,padding:`0`,indent:`1rem`}},Fm={root:{transitionDuration:`{transition.duration}`},separator:{background:`{content.border.color}`},itemLink:{borderRadius:`{content.border.radius}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},gap:`0.5rem`},itemLabel:{color:`{text.muted.color}`,activeColor:`{primary.color}`,fontWeight:`500`},itemNumber:{background:`{content.background}`,activeBackground:`{content.background}`,borderColor:`{content.border.color}`,activeBorderColor:`{content.border.color}`,color:`{text.muted.color}`,activeColor:`{primary.color}`,size:`2rem`,fontSize:`1.143rem`,fontWeight:`500`,borderRadius:`50%`,shadow:`0px 0.5px 0px 0px rgba(0, 0, 0, 0.06), 0px 1px 1px 0px rgba(0, 0, 0, 0.12)`}},Im={root:{transitionDuration:`{transition.duration}`},tablist:{borderWidth:`0 0 1px 0`,background:`{content.background}`,borderColor:`{content.border.color}`},item:{background:`transparent`,hoverBackground:`transparent`,activeBackground:`transparent`,borderWidth:`0 0 1px 0`,borderColor:`{content.border.color}`,hoverBorderColor:`{content.border.color}`,activeBorderColor:`{primary.color}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{primary.color}`,padding:`1rem 1.125rem`,fontWeight:`600`,margin:`0 0 -1px 0`,gap:`0.5rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},itemIcon:{color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{primary.color}`},activeBar:{height:`1px`,bottom:`-1px`,background:`{primary.color}`}},Lm={root:{transitionDuration:`{transition.duration}`},tablist:{borderWidth:`0 0 1px 0`,background:`{content.background}`,borderColor:`{content.border.color}`},tab:{background:`transparent`,hoverBackground:`transparent`,activeBackground:`transparent`,borderWidth:`0 0 1px 0`,borderColor:`{content.border.color}`,hoverBorderColor:`{content.border.color}`,activeBorderColor:`{primary.color}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{primary.color}`,padding:`1rem 1.125rem`,fontWeight:`600`,margin:`0 0 -1px 0`,gap:`0.5rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`},fontSize:`{typography.font.size}`},tabpanel:{background:`{content.background}`,color:`{content.color}`,padding:`0.875rem 1.125rem 1.125rem 1.125rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`inset {focus.ring.shadow}`}},navButton:{background:`{content.background}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,width:`2.5rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`},shadow:`light-dark(0px 0px 10px 50px rgba(255, 255, 255, 0.6), 0px 0px 10px 50px color-mix(in srgb, {content.background}, transparent 50%))`},activeBar:{height:`1px`,bottom:`0`,background:`{primary.color}`}},Rm={root:{transitionDuration:`{transition.duration}`},tabList:{background:`{content.background}`,borderColor:`{content.border.color}`},tab:{borderColor:`{content.border.color}`,activeBorderColor:`{primary.color}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,activeColor:`{primary.color}`},tabPanel:{background:`{content.background}`,color:`{content.color}`},navButton:{background:`{content.background}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,shadow:`light-dark(0px 0px 10px 50px rgba(255, 255, 255, 0.6), 0px 0px 10px 50px color-mix(in srgb, {content.background}, transparent 50%))`}},zm={root:{fontSize:`0.875rem`,fontWeight:`700`,padding:`0.25rem 0.5rem`,gap:`0.25rem`,borderRadius:`{content.border.radius}`,roundedBorderRadius:`{border.radius.xl}`},icon:{size:`0.75rem`},primary:{background:`light-dark({primary.100}, color-mix(in srgb, {primary.500}, transparent 84%))`,color:`light-dark({primary.700}, {primary.300})`},secondary:{background:`light-dark({surface.100}, {surface.800})`,color:`light-dark({surface.600}, {surface.300})`},success:{background:`light-dark({green.100}, color-mix(in srgb, {green.500}, transparent 84%))`,color:`light-dark({green.700}, {green.300})`},info:{background:`light-dark({sky.100}, color-mix(in srgb, {sky.500}, transparent 84%))`,color:`light-dark({sky.700}, {sky.300})`},warn:{background:`light-dark({orange.100}, color-mix(in srgb, {orange.500}, transparent 84%))`,color:`light-dark({orange.700}, {orange.300})`},danger:{background:`light-dark({red.100}, color-mix(in srgb, {red.500}, transparent 84%))`,color:`light-dark({red.700}, {red.300})`},contrast:{background:`light-dark({surface.950}, {surface.0})`,color:`light-dark({surface.0}, {surface.950})`}},Bm={root:{background:`{form.field.background}`,borderColor:`{form.field.border.color}`,color:`{form.field.color}`,height:`18rem`,padding:`{form.field.padding.y} {form.field.padding.x}`,borderRadius:`{form.field.border.radius}`,fontWeight:`{typography.font.weight}`,fontSize:`{typography.font.size}`},prompt:{gap:`0.25rem`},commandResponse:{margin:`2px 0`}},Vm={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`},fontSize:`{form.field.font.size}`,fontWeight:`{form.field.font.weight}`}},Hm={root:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{content.color}`,borderRadius:`{content.border.radius}`,shadow:`{overlay.navigation.shadow}`,transitionDuration:`{transition.duration}`},list:{padding:`{navigation.list.padding}`,gap:`{navigation.list.gap}`},item:{focusBackground:`{navigation.item.focus.background}`,activeBackground:`{navigation.item.active.background}`,color:`{navigation.item.color}`,focusColor:`{navigation.item.focus.color}`,activeColor:`{navigation.item.active.color}`,padding:`{navigation.item.padding}`,borderRadius:`{navigation.item.border.radius}`,gap:`{navigation.item.gap}`,icon:{color:`{navigation.item.icon.color}`,focusColor:`{navigation.item.icon.focus.color}`,activeColor:`{navigation.item.icon.active.color}`,size:`{navigation.item.icon.size}`},label:{fontWeight:`{navigation.item.label.font.weight}`,fontSize:`{navigation.item.label.font.size}`}},submenu:{mobileIndent:`1rem`},submenuIcon:{size:`{navigation.submenu.icon.size}`,color:`{navigation.submenu.icon.color}`,focusColor:`{navigation.submenu.icon.focus.color}`,activeColor:`{navigation.submenu.icon.active.color}`},separator:{borderColor:`{content.border.color}`}},Um={event:{minHeight:`5rem`},horizontal:{eventContent:{padding:`1rem 0`}},vertical:{eventContent:{padding:`0 1rem`}},eventMarker:{size:`1.125rem`,borderRadius:`50%`,borderWidth:`2px`,background:`{content.background}`,borderColor:`{content.border.color}`,content:{borderRadius:`50%`,size:`0.375rem`,background:`{primary.color}`,insetShadow:`0px 0.5px 0px 0px rgba(0, 0, 0, 0.06), 0px 1px 1px 0px rgba(0, 0, 0, 0.12)`}},eventConnector:{color:`{content.border.color}`,size:`2px`}},Wm={root:{width:`25rem`,borderRadius:`{content.border.radius}`,borderWidth:`1px`,transitionDuration:`{transition.duration}`,blur:`10px`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},icon:{size:`1.125rem`,margin:`1px 0 0 0`},content:{padding:`{overlay.popover.padding}`,gap:`0.5rem`},text:{gap:`0.5rem`},summary:{fontWeight:`500`,fontSize:`1rem`},detail:{fontWeight:`500`,fontSize:`0.875rem`},closeButton:{width:`1.75rem`,height:`1.75rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,offset:`{focus.ring.offset}`}},closeIcon:{size:`1rem`},info:{background:`light-dark(color-mix(in srgb, {blue.50}, transparent 5%), color-mix(in srgb, {blue.500}, transparent 84%))`,borderColor:`light-dark({blue.200}, color-mix(in srgb, {blue.700}, transparent 64%))`,color:`light-dark({blue.600}, {blue.500})`,detailColor:`light-dark({surface.700}, {surface.0})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {blue.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({blue.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({blue.600}, {blue.500})`,shadow:`none`}}},success:{background:`light-dark(color-mix(in srgb, {green.50}, transparent 5%), color-mix(in srgb, {green.500}, transparent 84%))`,borderColor:`light-dark({green.200}, color-mix(in srgb, {green.700}, transparent 64%))`,color:`light-dark({green.600}, {green.500})`,detailColor:`light-dark({surface.700}, {surface.0})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {green.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({green.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({green.600}, {green.500})`,shadow:`none`}}},warn:{background:`light-dark(color-mix(in srgb,{yellow.50}, transparent 5%), color-mix(in srgb, {yellow.500}, transparent 84%))`,borderColor:`light-dark({yellow.200}, color-mix(in srgb, {yellow.700}, transparent 64%))`,color:`light-dark({yellow.600}, {yellow.500})`,detailColor:`light-dark({surface.700}, {surface.0})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {yellow.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({yellow.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({yellow.600}, {yellow.500})`,shadow:`none`}}},error:{background:`light-dark(color-mix(in srgb, {red.50}, transparent 5%), color-mix(in srgb, {red.500}, transparent 84%))`,borderColor:`light-dark({red.200}, color-mix(in srgb, {red.700}, transparent 64%))`,color:`light-dark({red.600}, {red.500})`,detailColor:`light-dark({surface.700}, {surface.0})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {red.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({red.100}, rgba(255, 255, 255, 0.05))`,focusRing:{color:`light-dark({red.600}, {red.500})`,shadow:`none`}}},secondary:{background:`light-dark({surface.100}, {surface.800})`,borderColor:`light-dark({surface.200}, {surface.700})`,color:`light-dark({surface.600}, {surface.300})`,detailColor:`light-dark({surface.700}, {surface.0})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {surface.500}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({surface.200}, {surface.700})`,focusRing:{color:`light-dark({surface.600}, {surface.300})`,shadow:`none`}}},contrast:{background:`light-dark({surface.900}, {surface.0})`,borderColor:`light-dark({surface.950}, {surface.100})`,color:`light-dark({surface.50}, {surface.950})`,detailColor:`light-dark({surface.0}, {surface.950})`,shadow:`0px 4px 8px 0px color-mix(in srgb, {surface.950}, transparent 96%)`,closeButton:{hoverBackground:`light-dark({surface.800}, {surface.100})`,focusRing:{color:`light-dark({surface.50}, {surface.950})`,shadow:`none`}}},normal:{background:`{content.background}`,borderColor:`{content.border.color}`,color:`{text.color}`,detailColor:`{text.muted.color}`,shadow:`{overlay.popover.shadow}`,closeButton:{hoverBackground:`{content.hover.background}`,focusRing:{color:`{focus.ring.color}`,shadow:`none`}}}},Gm={root:{padding:`0.25rem`,borderRadius:`{content.border.radius}`,gap:`0.5rem`,fontWeight:`500`,disabledBackground:`{form.field.disabled.background}`,disabledBorderColor:`{form.field.disabled.background}`,disabledColor:`{form.field.disabled.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,padding:`0.25rem`},lg:{fontSize:`{form.field.lg.font.size}`,padding:`0.25rem`},background:`light-dark({surface.100}, {surface.950})`,checkedBackground:`light-dark({surface.100}, {surface.950})`,hoverBackground:`light-dark({surface.100}, {surface.950})`,borderColor:`light-dark({surface.100}, {surface.950})`,color:`light-dark({surface.500}, {surface.400})`,hoverColor:`light-dark({surface.700}, {surface.300})`,checkedColor:`light-dark({surface.900}, {surface.0})`,checkedBorderColor:`light-dark({surface.100}, {surface.950})`,fontSize:`{form.field.font.size}`},icon:{disabledColor:`{form.field.disabled.color}`,color:`light-dark({surface.500}, {surface.400})`,hoverColor:`light-dark({surface.700}, {surface.300})`,checkedColor:`light-dark({surface.900}, {surface.0})`},content:{padding:`0.25rem 0.75rem`,borderRadius:`{content.border.radius}`,checkedShadow:`0px 1px 2px 0px rgba(0, 0, 0, 0.02), 0px 1px 2px 0px rgba(0, 0, 0, 0.04)`,sm:{padding:`0.25rem 0.75rem`},lg:{padding:`0.25rem 0.75rem`},checkedBackground:`light-dark({surface.0}, {surface.800})`}},Km={root:{width:`2.5rem`,height:`1.5rem`,borderRadius:`30px`,gap:`0.25rem`,shadow:`{form.field.shadow}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`},borderWidth:`1px`,borderColor:`transparent`,hoverBorderColor:`transparent`,checkedBorderColor:`transparent`,checkedHoverBorderColor:`transparent`,invalidBorderColor:`{form.field.invalid.border.color}`,transitionDuration:`{form.field.transition.duration}`,slideDuration:`0.2s`,background:`light-dark({surface.300}, {surface.700})`,disabledBackground:`light-dark({form.field.disabled.background}, {surface.600})`,hoverBackground:`light-dark({surface.400}, {surface.600})`,checkedBackground:`{primary.color}`,checkedHoverBackground:`{primary.hover.color}`},handle:{borderRadius:`50%`,size:`1rem`,background:`light-dark({surface.0}, {surface.400})`,disabledBackground:`light-dark({form.field.disabled.color}, {surface.900})`,hoverBackground:`light-dark({surface.0}, {surface.300})`,checkedBackground:`light-dark({surface.0}, {surface.900})`,checkedHoverBackground:`light-dark({surface.0}, {surface.900})`,color:`light-dark({text.muted.color}, {surface.900})`,hoverColor:`light-dark({text.color}, {surface.800})`,checkedColor:`{primary.color}`,checkedHoverColor:`{primary.hover.color}`}},qm={root:{background:`{content.background}`,borderColor:`{content.border.color}`,borderRadius:`{content.border.radius}`,color:`{content.color}`,gap:`0.5rem`,padding:`0.75rem`}},Jm={root:{maxWidth:`12.5rem`,gutter:`0.25rem`,shadow:`{overlay.popover.shadow}`,padding:`0.5rem 0.75rem`,borderRadius:`{overlay.popover.border.radius}`,background:`{surface.700}`,color:`{surface.0}`,fontWeight:`{typography.font.weight}`,fontSize:`0.875rem`}},Ym={root:{background:`{content.background}`,color:`{content.color}`,padding:`1rem`,gap:`2px`,indent:`1rem`,transitionDuration:`{transition.duration}`},node:{padding:`0.25rem 0.5rem`,borderRadius:`{content.border.radius}`,hoverBackground:`{content.hover.background}`,selectedBackground:`{highlight.background}`,color:`{text.color}`,hoverColor:`{text.hover.color}`,selectedColor:`{highlight.color}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`},gap:`0.25rem`},nodeIcon:{color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,selectedColor:`{highlight.color}`},nodeToggleButton:{borderRadius:`50%`,size:`1.75rem`,hoverBackground:`{content.hover.background}`,selectedHoverBackground:`{content.background}`,color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,selectedHoverColor:`{primary.color}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},loadingIcon:{size:`2rem`},filter:{margin:`0 0 0.5rem 0`},css:`\n"
    "    .p-tree-mask.p-overlay-mask {\n"
    "        --px-mask-background: light-dark(rgba(255,255,255,0.5),rgba(0,0,0,0.3));\n"
    "    }\n"
    "`,nodeLabel:{fontWeight:`{typography.font.weight}`,selectedFontWeight:`{list.option.selected.font.weight}`,fontSize:`{typography.font.size}`}},Xm={root:{background:`{form.field.background}`,disabledBackground:`{form.field.disabled.background}`,filledBackground:`{form.field.filled.background}`,filledHoverBackground:`{form.field.filled.hover.background}`,filledFocusBackground:`{form.field.filled.focus.background}`,borderColor:`{form.field.border.color}`,hoverBorderColor:`{form.field.hover.border.color}`,focusBorderColor:`{form.field.focus.border.color}`,invalidBorderColor:`{form.field.invalid.border.color}`,color:`{form.field.color}`,disabledColor:`{form.field.disabled.color}`,placeholderColor:`{form.field.placeholder.color}`,invalidPlaceholderColor:`{form.field.invalid.placeholder.color}`,shadow:`{form.field.shadow}`,paddingX:`{form.field.padding.x}`,paddingY:`{form.field.padding.y}`,borderRadius:`{form.field.border.radius}`,focusRing:{width:`{form.field.focus.ring.width}`,style:`{form.field.focus.ring.style}`,color:`{form.field.focus.ring.color}`,offset:`{form.field.focus.ring.offset}`,shadow:`{form.field.focus.ring.shadow}`},transitionDuration:`{form.field.transition.duration}`,sm:{fontSize:`{form.field.sm.font.size}`,paddingX:`{form.field.sm.padding.x}`,paddingY:`{form.field.sm.padding.y}`},lg:{fontSize:`{form.field.lg.font.size}`,paddingX:`{form.field.lg.padding.x}`,paddingY:`{form.field.lg.padding.y}`},fontSize:`{form.field.font.size}`,fontWeight:`{form.field.font.weight}`},dropdown:{width:`2.5rem`,color:`{form.field.icon.color}`},overlay:{background:`{overlay.select.background}`,borderColor:`{overlay.select.border.color}`,borderRadius:`{overlay.select.border.radius}`,color:`{overlay.select.color}`,shadow:`{overlay.select.shadow}`},tree:{padding:`{list.padding}`},emptyMessage:{padding:`{list.option.padding}`},chip:{borderRadius:`{border.radius.sm}`},clearIcon:{color:`{form.field.icon.color}`}},Zm={root:{transitionDuration:`{transition.duration}`,borderColor:`light-dark({content.border.color}, {surface.800})`},header:{background:`{content.background}`,borderColor:`{treetable.border.color}`,color:`{content.color}`,borderWidth:`0 0 1px 0`,padding:`0.75rem 1rem`},headerCell:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,selectedBackground:`{highlight.background}`,borderColor:`{treetable.border.color}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,selectedColor:`{highlight.color}`,gap:`0.5rem`,padding:`0.75rem 1rem`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`}},columnTitle:{fontWeight:`600`,fontSize:`{typography.font.size}`},row:{background:`{content.background}`,hoverBackground:`{content.hover.background}`,selectedBackground:`{highlight.background}`,color:`{content.color}`,hoverColor:`{content.hover.color}`,selectedColor:`{highlight.color}`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`-1px`,shadow:`{focus.ring.shadow}`}},bodyCell:{borderColor:`{treetable.border.color}`,padding:`0.75rem 1rem`,gap:`0.5rem`,selectedBorderColor:`light-dark({primary.100}, {primary.900})`,fontWeight:`{typography.font.size}`,fontSize:`{typography.font.size}`},footerCell:{background:`{content.background}`,borderColor:`{treetable.border.color}`,color:`{content.color}`,padding:`0.75rem 1rem`},columnFooter:{fontWeight:`600`,fontSize:`{typography.font.size}`},footer:{background:`{content.background}`,borderColor:`{treetable.border.color}`,color:`{content.color}`,borderWidth:`0 0 1px 0`,padding:`0.75rem 1rem`},columnResizer:{width:`0.5rem`},resizeIndicator:{width:`1px`,color:`{primary.color}`},sortIcon:{color:`{text.muted.color}`,hoverColor:`{text.hover.muted.color}`,size:`0.875rem`},loadingIcon:{size:`2rem`},nodeToggleButton:{hoverBackground:`{content.hover.background}`,selectedHoverBackground:`{content.background}`,color:`{text.muted.color}`,hoverColor:`{text.color}`,selectedHoverColor:`{primary.color}`,size:`1.75rem`,borderRadius:`50%`,focusRing:{width:`{focus.ring.width}`,style:`{focus.ring.style}`,color:`{focus.ring.color}`,offset:`{focus.ring.offset}`,shadow:`{focus.ring.shadow}`}},paginatorTop:{borderColor:`{content.border.color}`,borderWidth:`0 0 1px 0`},paginatorBottom:{borderColor:`{content.border.color}`,borderWidth:`0 0 1px 0`},css:`\n"
    "    .p-treetable-mask.p-overlay-mask {\n"
    "        --px-mask-background: light-dark(rgba(255,255,255,0.5),rgba(0,0,0,0.3));\n"
    "    }\n"
    "`},Qm={loader:{mask:{background:`{content.background}`,color:`{text.muted.color}`},icon:{size:`2rem`}}},$m=Object.defineProperty,eh=Object.defineProperties,th=Object.getOwnPropertyDescriptors,nh=Object.getOwnPropertySymbols,rh=Object.prototype.hasOwnProperty,ih=Object.prototype.propertyIsEnumerable,ah=(e,t,n)=>t in e?$m(e,t,{enumerable:!0,configurable:!0,writable:!0,value:n}):e[t]=n,oh=eh(((e,t)=>{for(var n in t||={})rh.call(t,n)&&ah(e,n,t[n]);if(nh)for(var n of nh(t))ih.call(t,n)&&ah(e,n,t[n]);return e})({},fp),th({components:{accordion:cp,autocomplete:lp,avatar:up,badge:dp,blockui:pp,breadcrumb:mp,button:hp,card:gp,carousel:_p,cascadeselect:vp,checkbox:yp,chip:bp,colorpicker:xp,commandmenu:Sp,compare:Cp,confirmdialog:wp,confirmpopup:Tp,contextmenu:Ep,datatable:Op,dataview:kp,datepicker:Ap,dialog:jp,divider:Mp,dock:Np,drawer:Pp,editor:Fp,fieldset:Ip,fileupload:Lp,floatlabel:Rp,galleria:zp,gallery:Bp,iconfield:Vp,iftalabel:Hp,image:Up,imagecompare:Wp,inlinemessage:Gp,inplace:Kp,inputchips:qp,inputcolor:Jp,inputgroup:Yp,inputnumber:Xp,inputotp:Zp,inputtags:Qp,inputtext:$p,knob:em,label:tm,listbox:nm,megamenu:rm,menu:im,menubar:am,message:om,metergroup:sm,multiselect:cm,navigationmenu:lm,orderlist:um,organizationchart:dm,overlaybadge:fm,paginator:pm,panel:mm,panelmenu:hm,password:gm,picklist:_m,popover:vm,progressbar:ym,progressspinner:bm,radiobutton:xm,rating:Sm,ripple:Cm,scrollarea:wm,scrollpanel:Tm,select:Em,selectbutton:Dm,sidebar:Om,skeleton:km,slider:Am,speeddial:jm,splitbutton:Mm,splitter:Nm,stepper:Pm,steps:Fm,tabmenu:Im,tabs:Lm,tabview:Rm,tag:zm,terminal:Bm,textarea:Vm,tieredmenu:Hm,timeline:Um,toast:Wm,togglebutton:Gm,toggleswitch:Km,toolbar:qm,tooltip:Jm,tree:Ym,treeselect:Xm,treetable:Zm,virtualscroller:Qm},css:Dp})),sh={light:{text:`#262e30`,muted:`#5c5f61`,background:`#f0f0f0`,surface:`#ffffff`,raised:`#f4f4f4`,inset:`#eeeeee`,control:`#dfdfdf`,controlHover:`#d4d4d4`,border:`#dbdbdb`,controlBorder:`#7c8282`,primary:`#008172`,primaryHover:`#00675b`,onPrimary:`#ffffff`,primarySoft:`#bfe1de`,primaryText:`#00675b`,primaryMark:`#009688`,onState:`#ffffff`,danger:`#b42318`,dangerBg:`#fde4e1`,dangerSolid:`#c4281c`,dangerSolidHover:`#9c1f15`,onDangerSolid:`#ffffff`,warning:`#7a4f00`,warningBg:`#fdefc4`,success:`#0b6b3a`,successBg:`#d9f2e3`,info:`#1b5bb0`,infoBg:`#dbe9fb`,tool1:`#ff997d`,tool2:`#f4cf78`,tool3:`#a99bff`,tool4:`#78cfd5`,onTool:`#14181f`,onSolid:`#ffffff`,teal:`#00675b`,tealSoft:`#dbeae8`,onTeal:`#ffffff`,tealSolid:`#00675b`,sky:`#00628c`,skySoft:`#dbe9ef`,onSky:`#ffffff`,skySolid:`#00628c`,cobalt:`#2b55c5`,cobaltSoft:`#e1e7f7`,onCobalt:`#ffffff`,cobaltSolid:`#2b55c5`,violet:`#6240c8`,violetSoft:`#e9e4f7`,onViolet:`#ffffff`,violetSolid:`#6240c8`,magenta:`#a3247a`,magentaSoft:`#f2e0ec`,onMagenta:`#ffffff`,magentaSolid:`#a3247a`,lime:`#446600`,limeSoft:`#e5eadb`,onLime:`#ffffff`,limeSolid:`#446600`,orange:`#964700`,orangeSoft:`#f0e5db`,onOrange:`#ffffff`,orangeSolid:`#964700`},dark:{text:`#efeff0`,muted:`#b2b3b5`,background:`#242428`,surface:`#2d2d31`,raised:`#36363b`,inset:`#27272a`,control:`#3e3e45`,controlHover:`#4d4d54`,border:`#4a4a51`,controlBorder:`#818183`,primary:`#00675b`,primaryHover:`#008172`,onPrimary:`#ffffff`,primarySoft:`#223c3c`,primaryText:`#5eead4`,primaryMark:`#009688`,onState:`#10141a`,danger:`#ffaaa4`,dangerBg:`#4a2320`,dangerSolid:`#de3428`,dangerSolidHover:`#b42318`,onDangerSolid:`#ffffff`,warning:`#f3cc70`,warningBg:`#40321a`,success:`#7fdbab`,successBg:`#17392a`,info:`#9cc4ff`,infoBg:`#1c3050`,tool1:`#ff997d`,tool2:`#f4cf78`,tool3:`#a99bff`,tool4:`#78cfd5`,onTool:`#14181f`,onSolid:`#ffffff`,teal:`#79d8c7`,tealSoft:`#103d3c`,onTeal:`#1a2a2a`,tealSolid:`#00675b`,sky:`#72cdf4`,skySoft:`#103b51`,onSky:`#192931`,skySolid:`#00628c`,cobalt:`#9db8ff`,cobaltSoft:`#223569`,onCobalt:`#1f2632`,cobaltSolid:`#2b55c5`,violet:`#c0acff`,violetSoft:`#392c6a`,onViolet:`#242432`,violetSolid:`#6240c8`,magenta:`#f5a0d4`,magentaSoft:`#542149`,onMagenta:`#2c222c`,magentaSolid:`#a3247a`,lime:`#b9dc6c`,limeSoft:`#2c3c16`,onLime:`#232b1e`,limeSolid:`#446600`,orange:`#ffb27d`,orangeSoft:`#4f2f16`,onOrange:`#2d2520`,orangeSolid:`#964700`}},Y=e=>`var(--oui-${e.replace(/[A-Z]/g,e=>`-`+e.toLowerCase())})`,ch=(e,t)=>`color-mix(in srgb, ${Y(e)} ${t}%, transparent)`,lh=Object.fromEntries([0,50,100,200,300,400,500,600,700,800,900,950].map(e=>[e,`var(--oui-ramp-${e})`])),uh=(e,t,n)=>({background:Y(e),borderColor:Y(e),color:Y(t),hoverBackground:Y(n),hoverBorderColor:Y(n),hoverColor:Y(t),activeBackground:Y(n),activeBorderColor:Y(n),activeColor:Y(t),focusRing:{color:Y(`primaryMark`),shadow:`none`}}),dh=(e,t)=>({background:Y(t),borderColor:ch(e,32),color:Y(e),hoverBackground:Y(t),hoverBorderColor:Y(e),hoverColor:Y(e),activeBackground:Y(t),activeBorderColor:Y(e),activeColor:Y(e),focusRing:{color:Y(`primaryMark`),shadow:`none`}}),fh={background:Y(`control`),borderColor:`var(--oui-button-edge)`,color:Y(`text`),hoverBackground:Y(`controlHover`),hoverBorderColor:`var(--oui-button-edge)`,hoverColor:Y(`text`),activeBackground:Y(`controlHover`),activeBorderColor:`var(--oui-button-edge)`,activeColor:Y(`text`),focusRing:{color:Y(`primaryMark`),shadow:`none`}},ph=(e,t)=>({background:Y(t),borderColor:ch(e,32),color:Y(`text`),shadow:`none`,closeButton:{hoverBackground:ch(e,16),focusRing:{color:Y(`primaryMark`),shadow:`none`}},outlined:{color:Y(e),borderColor:Y(e)},simple:{color:Y(e)}}),mh=`var(--oui-shadow-overlay)`,hh=sp(oh,{semantic:{typography:{fontFamily:`inherit`,lineHeight:`inherit`,fontSize:`13px`},transitionDuration:`0.12s`,disabledOpacity:`0.45`,iconSize:`14px`,focusRing:{width:`2px`,style:`solid`,color:Y(`primaryMark`),offset:`2px`,shadow:`none`},surface:lh,primary:{color:Y(`primary`),contrastColor:Y(`onPrimary`),hoverColor:Y(`primaryHover`),activeColor:Y(`primaryHover`)},highlight:{background:Y(`primarySoft`),focusBackground:Y(`primarySoft`),color:Y(`text`),focusColor:Y(`text`)},text:{color:Y(`text`),hoverColor:Y(`text`),mutedColor:Y(`muted`),hoverMutedColor:Y(`text`)},content:{borderRadius:`6px`,background:Y(`surface`),hoverBackground:Y(`raised`),borderColor:Y(`border`),color:Y(`text`),hoverColor:Y(`text`)},formField:{paddingX:`10px`,paddingY:`6px`,borderRadius:`4px`,fontSize:`13px`,sm:{fontSize:`12px`,paddingX:`8px`,paddingY:`3px`},focusRing:{width:`2px`,style:`solid`,color:Y(`primaryMark`),offset:`1px`,shadow:`none`},background:Y(`surface`),disabledBackground:Y(`raised`),filledBackground:Y(`surface`),filledHoverBackground:Y(`surface`),filledFocusBackground:Y(`surface`),borderColor:Y(`controlBorder`),hoverBorderColor:Y(`primaryMark`),focusBorderColor:Y(`primaryMark`),invalidBorderColor:Y(`danger`),color:Y(`text`),disabledColor:Y(`muted`),placeholderColor:Y(`muted`),invalidPlaceholderColor:Y(`danger`),iconColor:Y(`muted`),shadow:`none`},list:{padding:`4px`,gap:`1px`,option:{padding:`6px 8px`,borderRadius:`4px`,focusBackground:Y(`control`),selectedBackground:Y(`primarySoft`),selectedFocusBackground:Y(`primarySoft`),color:Y(`text`),focusColor:Y(`text`),selectedColor:Y(`text`),selectedFocusColor:Y(`text`)}},overlay:{select:{borderRadius:`6px`,shadow:mh,background:Y(`surface`),borderColor:Y(`border`),color:Y(`text`)},popover:{borderRadius:`6px`,padding:`12px`,shadow:mh,background:Y(`surface`),borderColor:Y(`border`),color:Y(`text`)},modal:{borderRadius:`8px`,padding:`20px`,shadow:mh,background:Y(`surface`),borderColor:Y(`border`),color:Y(`text`)}},mask:{background:`var(--oui-mask)`,color:Y(`text`)}},components:{button:{root:{borderRadius:`4px`,gap:`6px`,paddingX:`12px`,paddingY:`6px`,iconOnlyWidth:`32px`,fontSize:`13px`,sm:{fontSize:`12px`,paddingX:`8px`,paddingY:`3px`,iconOnlyWidth:`26px`},label:{fontWeight:`600`},primary:uh(`primary`,`onPrimary`,`primaryHover`),danger:uh(`dangerSolid`,`onDangerSolid`,`dangerSolidHover`),secondary:fh,info:dh(`info`,`infoBg`),success:dh(`success`,`successBg`),warn:dh(`warning`,`warningBg`)},outlined:{primary:{color:Y(`primaryText`),borderColor:ch(`primaryText`,56),hoverBackground:Y(`primarySoft`),activeBackground:Y(`primarySoft`)},danger:{color:Y(`danger`),borderColor:ch(`danger`,56),hoverBackground:Y(`dangerBg`),activeBackground:Y(`dangerBg`)},secondary:{color:Y(`text`),borderColor:Y(`controlBorder`),hoverBackground:Y(`raised`),activeBackground:Y(`raised`)}},text:{primary:{color:Y(`primaryText`),hoverBackground:Y(`primarySoft`),activeBackground:Y(`primarySoft`)},secondary:{color:Y(`text`),hoverBackground:Y(`control`),activeBackground:Y(`controlHover`)},danger:{color:Y(`danger`),hoverBackground:Y(`dangerBg`),activeBackground:Y(`dangerBg`)}}},message:{root:{borderWidth:`1px`,borderRadius:`4px`},content:{padding:`6px 10px`,gap:`8px`},text:{fontSize:`13px`,fontWeight:`500`},icon:{size:`14px`},error:ph(`danger`,`dangerBg`),warn:ph(`warning`,`warningBg`),success:ph(`success`,`successBg`),info:ph(`info`,`infoBg`),secondary:ph(`muted`,`raised`)},dialog:{root:{borderRadius:`8px`},header:{padding:`16px 20px 12px`},title:{fontSize:`15px`,fontWeight:`600`},content:{padding:`0 20px 20px`},footer:{padding:`0 20px 16px`,gap:`8px`}},datatable:{root:{borderColor:Y(`border`)},headerCell:{background:Y(`raised`),hoverBackground:Y(`raised`),selectedBackground:Y(`raised`),color:Y(`muted`),hoverColor:Y(`text`),selectedColor:Y(`text`),padding:`8px 12px`,sm:{padding:`6px 12px`},gap:`4px`},columnTitle:{fontWeight:`600`,fontSize:`11px`},row:{background:`transparent`,hoverBackground:Y(`raised`),selectedBackground:Y(`primarySoft`),selectedColor:Y(`text`)},bodyCell:{padding:`8px 12px`,sm:{padding:`5px 12px`},selectedBorderColor:Y(`border`),fontSize:`13px`,fontWeight:`inherit`},sortIcon:{size:`12px`}},tabs:{tablist:{background:`transparent`,borderWidth:`0`},tab:{padding:`0 12px`,fontWeight:`600`,borderWidth:`0`,margin:`0`,gap:`6px`,color:Y(`muted`),hoverColor:Y(`text`),activeColor:Y(`text`)},tabpanel:{background:`transparent`,padding:`0`},activeBar:{height:`2px`,background:Y(`primaryMark`)},navButton:{background:Y(`surface`),shadow:`none`}},progressbar:{root:{background:Y(`border`),borderRadius:`4px`,height:`8px`},value:{background:Y(`primaryMark`)}},toggleswitch:{root:{width:`32px`,height:`18px`,background:Y(`controlBorder`),hoverBackground:Y(`muted`),shadow:`none`,checkedBackground:Y(`primaryMark`),checkedHoverBackground:Y(`primaryMark`)},handle:{size:`12px`,background:Y(`surface`),hoverBackground:Y(`surface`),checkedBackground:Y(`onPrimary`),checkedHoverBackground:Y(`onPrimary`)}},checkbox:{root:{width:`16px`,height:`16px`,borderRadius:`4px`,checkedBackground:Y(`primaryMark`),checkedHoverBackground:Y(`primaryMark`),checkedBorderColor:Y(`primaryMark`),checkedHoverBorderColor:Y(`primaryMark`),checkedFocusBorderColor:Y(`primaryMark`)},icon:{size:`11px`}},togglebutton:{root:{padding:`2px`,borderRadius:`4px`,fontWeight:`600`,background:Y(`inset`),checkedBackground:Y(`inset`),hoverBackground:Y(`inset`),borderColor:Y(`border`),checkedBorderColor:Y(`border`),color:Y(`muted`),hoverColor:Y(`text`),checkedColor:Y(`onPrimary`)},content:{padding:`3px 10px`,borderRadius:`3px`,checkedBackground:Y(`primary`),checkedShadow:`none`}},select:{dropdown:{width:`28px`}},inputnumber:{button:{width:`26px`}},tooltip:{root:{background:Y(`text`),color:Y(`background`),fontSize:`12px`,padding:`4px 8px`}}}}),gh=`eyJpZCI6IjRmYWE0NzViLTk3NjMtNDFlMi1iODgzLTJkZTdjMTI4M2QzNCIsInByb2R1Y3QiOiJwcmltZXVpIiwidGllciI6ImNvbW11bml0eSIsInR5cGUiOiJkZXYiLCJpYXQiOjE3OTQ2MTUxNzAsImV4cCI6MTgyNjE1MTE3MH0.mUdvhWuQBDmiTBEqJ2aj6VVPs8-_C7INSX-YoF1TQ-3Zhq9xNvHXp95Taru5A0qbtPg6b4Gh0O9l8KRwBEdlCg`,_h={en:`en`,pt:`pt-BR`,es:`es`,de:`de`,zh:`zh-CN`,pl:`pl`,cs:`cs`,ru:`ru`};function vh(e){return e?_h[e.trim().toLowerCase().split(/[-_]/)[0]]:void 0}var yh=j(`en`);function bh(e){yh.value=vh(e)??`en`}var xh=!1;function Sh(e){if(typeof document>`u`){bh(e);return}let t=document.documentElement,n=vh(t.lang);bh(vh(e)===`en`&&n?n:e),xh||typeof MutationObserver>`u`||(xh=!0,new MutationObserver(()=>{let e=vh(t.lang);e&&(yh.value=e)}).observe(t,{attributes:!0,attributeFilter:[`lang`]}))}var Ch=`192.0.2.10`,wh={en:{common:{details:`Details`,close:`Close`,back:`Back`,notifications:`Notifications`,more:`More`,less:`Less`,unknown:`Unknown`},printers:{printer:`Printer`,inUse:`In use`,use:`Use`,rename:`Rename`,remove:`Remove`,removeTitle:`Remove {name}?`,cancel:`Cancel`,none:`No saved printers`,name:`Name`,namePlaceholder:`Printer`,address:`Printer address`,addressPlaceholder:Ch,add:`Add printer`,edit:`Edit`,save:`Save`,nameEmpty:`Type a name.`,addressEmpty:`Type the printer’s address.`,nameTaken:`Another printer has this name.`,addressTaken:`Another printer has this address.`},files:{newFolder:`New folder`,rename:`Rename`,refresh:`Refresh`,name:`Name`,move:`Move`,listView:`List`,gridView:`Grid`,removeFolderText:`Everything in it is deleted too. This can’t be undone.`,removeFolderTitle:e=>`Delete ${e}?`,folderError:{empty:`Type a name.`,invalid:`A name can't contain / or be . or ..`,spaces:`A name can't start or end with a space.`,long:`A name has at most 255 characters.`,taken:`This folder already has one with that name.`}},dashboard:{toolbar:`Dashboard layout`,layout:`Layout`,edit:`Edit layout`,save:`Save layout`,cancel:`Cancel`,add:`Add widget`,addTitle:`Widgets`,added:`On the dashboard`,close:`Close`,newLayout:`New layout`,rename:`Rename layout`,remove:`Delete layout`,reset:`Reset to default`,create:`Create`,apply:`Rename`,keep:`Keep it`,removeAsk:e=>`Delete the layout “${e}”? This cannot be undone.`,nameEmpty:`Type a name.`,nameTaken:`Another layout has this name.`,settings:e=>`${e} settings`,removeWidget:e=>`Remove ${e}`,widget:e=>`${e}: drag to move, arrow keys move, Shift and arrow keys resize, Delete removes`,place:(e,t,n,r,i)=>`${e}: column ${t}, row ${n}, ${r} by ${i}`,removed:e=>`${e} removed`,hint:`Drag a widget to move it and its edges or corners to resize it. Keyboard: arrow keys move, Shift and arrow keys resize, Delete removes.`,narrow:`Widen the window to edit the layout.`,empty:`No widgets on this layout. Edit the layout to add some.`,maximize:`Maximise`,restore:`Restore`,layoutMenu:`Layout actions`}},\"pt-BR\":{common:{details:`Detalhes`,close:`Fechar`,back:`Voltar`,notifications:`Notificações`,more:`Mais`,less:`Menos`,unknown:`Desconhecido`},printers:{printer:`Impressora`,inUse:`Em uso`,use:`Usar`,rename:`Renomear`,remove:`Remover`,removeTitle:`Remover {name}?`,cancel:`Cancelar`,none:`Nenhuma impressora salva`,name:`Nome`,namePlaceholder:`Impressora`,address:`Endereço da impressora`,addressPlaceholder:Ch,add:`Adicionar impressora`,edit:`Editar`,save:`Salvar`,nameEmpty:`Digite um nome.`,addressEmpty:`Digite o endereço da impressora.`,nameTaken:`Outra impressora já tem este nome.`,addressTaken:`Outra impressora já tem este endereço.`},files:{newFolder:`Nova pasta`,rename:`Renomear`,refresh:`Atualizar`,name:`Nome`,move:`Mover`,listView:`Lista`,gridView:`Grade`,removeFolderText:`Tudo o que está dentro também é excluído. Isso não pode ser desfeito.`,removeFolderTitle:e=>`Excluir ${e}?`,folderError:{empty:`Digite um nome.`,invalid:`Um nome não pode conter / nem ser . ou ..`,spaces:`Um nome não pode começar nem terminar com espaço.`,long:`Um nome tem no máximo 255 caracteres.`,taken:`Esta pasta já tem um item com esse nome.`}},dashboard:{toolbar:`Layout do painel`,layout:`Layout`,edit:`Editar layout`,save:`Salvar layout`,cancel:`Cancelar`,add:`Adicionar widget`,addTitle:`Widgets`,added:`No painel`,close:`Fechar`,newLayout:`Novo layout`,rename:`Renomear layout`,remove:`Excluir layout`,reset:`Restaurar o padrão`,create:`Criar`,apply:`Renomear`,keep:`Manter`,removeAsk:e=>`Excluir o layout “${e}”? Isso não pode ser desfeito.`,nameEmpty:`Digite um nome.`,nameTaken:`Já existe um layout com este nome.`,settings:e=>`Configurações de ${e}`,removeWidget:e=>`Remover ${e}`,widget:e=>`${e}: arraste para mover; as setas movem, Shift e setas redimensionam, Delete remove`,place:(e,t,n,r,i)=>`${e}: coluna ${t}, linha ${n}, ${r} por ${i}`,removed:e=>`${e} removido`,hint:`Arraste um widget para movê-lo e as bordas ou os cantos para redimensioná-lo. Teclado: as setas movem, Shift e setas redimensionam, Delete remove.`,narrow:`Aumente a janela para editar o layout.`,empty:`Nenhum widget neste layout. Edite o layout para adicionar.`,maximize:`Maximizar`,restore:`Restaurar`,layoutMenu:`Ações do layout`}},es:{common:{details:`Detalles`,close:`Cerrar`,back:`Atrás`,notifications:`Notificaciones`,more:`Más`,less:`Menos`,unknown:`Desconocido`},printers:{printer:`Impresora`,inUse:`En uso`,use:`Usar`,rename:`Cambiar nombre`,remove:`Quitar`,removeTitle:`¿Quitar {name}?`,cancel:`Cancelar`,none:`No hay impresoras guardadas`,name:`Nombre`,namePlaceholder:`Impresora`,address:`Dirección de la impresora`,addressPlaceholder:Ch,add:`Añadir impresora`,edit:`Editar`,save:`Guardar`,nameEmpty:`Escribe un nombre.`,addressEmpty:`Escribe la dirección de la impresora.`,nameTaken:`Otra impresora ya tiene este nombre.`,addressTaken:`Otra impresora ya tiene esta dirección.`},files:{newFolder:`Nueva carpeta`,rename:`Cambiar nombre`,refresh:`Actualizar`,name:`Nombre`,move:`Mover`,listView:`Lista`,gridView:`Cuadrícula`,removeFolderText:`También se elimina todo lo que contiene. No se puede deshacer.`,removeFolderTitle:e=>`¿Eliminar ${e}?`,folderError:{empty:`Escribe un nombre.`,invalid:`Un nombre no puede contener / ni ser . o ..`,spaces:`Un nombre no puede empezar ni terminar con un espacio.`,long:`Un nombre tiene como máximo 255 caracteres.`,taken:`Esta carpeta ya tiene un elemento con ese nombre.`}},dashboard:{toolbar:`Diseño del panel`,layout:`Diseño`,edit:`Editar diseño`,save:`Guardar diseño`,cancel:`Cancelar`,add:`Añadir widget`,addTitle:`Widgets`,added:`En el panel`,close:`Cerrar`,newLayout:`Nuevo diseño`,rename:`Cambiar nombre del diseño`,remove:`Eliminar diseño`,reset:`Restablecer el predeterminado`,create:`Crear`,apply:`Cambiar nombre`,keep:`Conservarlo`,removeAsk:e=>`¿Eliminar el diseño «${e}»? No se puede deshacer.`,nameEmpty:`Escribe un nombre.`,nameTaken:`Ya hay otro diseño con este nombre.`,settings:e=>`Ajustes de ${e}`,removeWidget:e=>`Quitar ${e}`,widget:e=>`${e}: arrastra para mover; las flechas mueven, Mayús y flechas cambian el tamaño, Supr lo quita`,place:(e,t,n,r,i)=>`${e}: columna ${t}, fila ${n}, ${r} por ${i}`,removed:e=>`${e} quitado`,hint:`Arrastra un widget para moverlo y sus bordes o esquinas para cambiar su tamaño. Teclado: las flechas mueven, Mayús y flechas cambian el tamaño, Supr lo quita.`,narrow:`Amplía la ventana para editar el diseño.`,empty:`Este diseño no tiene widgets. Edita el diseño para añadir alguno.`,maximize:`Maximizar`,restore:`Restaurar`,layoutMenu:`Acciones del diseño`}},de:{common:{details:`Details`,close:`Schließen`,back:`Zurück`,notifications:`Benachrichtigungen`,more:`Mehr`,less:`Weniger`,unknown:`Unbekannt`},printers:{printer:`Drucker`,inUse:`In Verwendung`,use:`Verwenden`,rename:`Umbenennen`,remove:`Entfernen`,removeTitle:`{name} entfernen?`,cancel:`Abbrechen`,none:`Keine gespeicherten Drucker`,name:`Name`,namePlaceholder:`Drucker`,address:`Druckeradresse`,addressPlaceholder:Ch,add:`Drucker hinzufügen`,edit:`Bearbeiten`,save:`Speichern`,nameEmpty:`Gib einen Namen ein.`,addressEmpty:`Gib die Adresse des Druckers ein.`,nameTaken:`Ein anderer Drucker hat diesen Namen.`,addressTaken:`Ein anderer Drucker hat diese Adresse.`},files:{newFolder:`Neuer Ordner`,rename:`Umbenennen`,refresh:`Aktualisieren`,name:`Name`,move:`Verschieben`,listView:`Liste`,gridView:`Raster`,removeFolderText:`Alles darin wird ebenfalls gelöscht. Das kann nicht rückgängig gemacht werden.`,removeFolderTitle:e=>`${e} löschen?`,folderError:{empty:`Gib einen Namen ein.`,invalid:`Ein Name darf kein / enthalten und nicht . oder .. sein.`,spaces:`Ein Name darf nicht mit einem Leerzeichen beginnen oder enden.`,long:`Ein Name hat höchstens 255 Zeichen.`,taken:`In diesem Ordner gibt es schon etwas mit diesem Namen.`}},dashboard:{toolbar:`Dashboard-Layout`,layout:`Layout`,edit:`Layout bearbeiten`,save:`Layout speichern`,cancel:`Abbrechen`,add:`Widget hinzufügen`,addTitle:`Widgets`,added:`Auf dem Dashboard`,close:`Schließen`,newLayout:`Neues Layout`,rename:`Layout umbenennen`,remove:`Layout löschen`,reset:`Auf Standard zurücksetzen`,create:`Erstellen`,apply:`Umbenennen`,keep:`Behalten`,removeAsk:e=>`Layout „${e}“ löschen? Das kann nicht rückgängig gemacht werden.`,nameEmpty:`Gib einen Namen ein.`,nameTaken:`Ein anderes Layout hat diesen Namen.`,settings:e=>`Einstellungen: ${e}`,removeWidget:e=>`${e} entfernen`,widget:e=>`${e}: ziehen zum Verschieben, Pfeiltasten verschieben, Umschalt und Pfeiltasten ändern die Größe, Entf entfernt`,place:(e,t,n,r,i)=>`${e}: Spalte ${t}, Zeile ${n}, ${r} × ${i}`,removed:e=>`${e} entfernt`,hint:`Ziehe ein Widget, um es zu verschieben, und seine Kanten oder Ecken, um die Größe zu ändern. Tastatur: Pfeiltasten verschieben, Umschalt und Pfeiltasten ändern die Größe, Entf entfernt.`,narrow:`Vergrößere das Fenster, um das Layout zu bearbeiten.`,empty:`Keine Widgets in diesem Layout. Bearbeite das Layout, um welche hinzuzufügen.`,maximize:`Maximieren`,restore:`Wiederherstellen`,layoutMenu:`Layout-Aktionen`}},\"zh-CN\":{common:{details:`详情`,close:`关闭`,back:`返回`,notifications:`通知`,more:`展开`,less:`收起`,unknown:`未知`},printers:{printer:`打印机`,inUse:`使用中`,use:`使用`,rename:`重命名`,remove:`移除`,removeTitle:`移除 {name}？`,cancel:`取消`,none:`没有已保存的打印机`,name:`名称`,namePlaceholder:`打印机`,address:`打印机地址`,addressPlaceholder:Ch,add:`添加打印机`,edit:`编辑`,save:`保存`,nameEmpty:`请输入名称。`,addressEmpty:`请输入打印机地址。`,nameTaken:`已有打印机使用此名称。`,addressTaken:`已有打印机使用此地址。`},files:{newFolder:`新建文件夹`,rename:`重命名`,refresh:`刷新`,name:`名称`,move:`移动`,listView:`列表`,gridView:`网格`,removeFolderText:`其中的所有内容也会被删除。此操作无法撤销。`,removeFolderTitle:e=>`删除 ${e}？`,folderError:{empty:`请输入名称。`,invalid:`名称不能包含 /，也不能是 . 或 ..`,spaces:`名称不能以空格开头或结尾。`,long:`名称最多 255 个字符。`,taken:`此文件夹中已有同名项目。`}},dashboard:{toolbar:`仪表板布局`,layout:`布局`,edit:`编辑布局`,save:`保存布局`,cancel:`取消`,add:`添加小组件`,addTitle:`小组件`,added:`已在仪表板上`,close:`关闭`,newLayout:`新建布局`,rename:`重命名布局`,remove:`删除布局`,reset:`恢复默认`,create:`创建`,apply:`重命名`,keep:`保留`,removeAsk:e=>`删除布局“${e}”？此操作无法撤销。`,nameEmpty:`请输入名称。`,nameTaken:`已有其他布局使用此名称。`,settings:e=>`${e} 设置`,removeWidget:e=>`移除 ${e}`,widget:e=>`${e}：拖动以移动，方向键移动，Shift 加方向键调整大小，Delete 移除`,place:(e,t,n,r,i)=>`${e}：第 ${t} 列，第 ${n} 行，${r} × ${i}`,removed:e=>`已移除 ${e}`,hint:`拖动小组件可移动它，拖动其边缘或角落可调整大小。键盘：方向键移动，Shift 加方向键调整大小，Delete 移除。`,narrow:`请加宽窗口以编辑布局。`,empty:`此布局中没有小组件。编辑布局以添加。`,maximize:`最大化`,restore:`还原`,layoutMenu:`布局操作`}},pl:{common:{details:`Szczegóły`,close:`Zamknij`,back:`Wstecz`,notifications:`Powiadomienia`,more:`Więcej`,less:`Mniej`,unknown:`Nieznane`},printers:{printer:`Drukarka`,inUse:`W użyciu`,use:`Użyj`,rename:`Zmień nazwę`,remove:`Usuń`,removeTitle:`Usunąć {name}?`,cancel:`Anuluj`,none:`Brak zapisanych drukarek`,name:`Nazwa`,namePlaceholder:`Drukarka`,address:`Adres drukarki`,addressPlaceholder:Ch,add:`Dodaj drukarkę`,edit:`Edytuj`,save:`Zapisz`,nameEmpty:`Wpisz nazwę.`,addressEmpty:`Wpisz adres drukarki.`,nameTaken:`Inna drukarka ma już tę nazwę.`,addressTaken:`Inna drukarka ma już ten adres.`},files:{newFolder:`Nowy folder`,rename:`Zmień nazwę`,refresh:`Odśwież`,name:`Nazwa`,move:`Przenieś`,listView:`Lista`,gridView:`Siatka`,removeFolderText:`Cała zawartość też zostanie usunięta. Tego nie można cofnąć.`,removeFolderTitle:e=>`Usunąć ${e}?`,folderError:{empty:`Wpisz nazwę.`,invalid:`Nazwa nie może zawierać / ani być . lub ..`,spaces:`Nazwa nie może zaczynać się ani kończyć spacją.`,long:`Nazwa może mieć najwyżej 255 znaków.`,taken:`W tym folderze jest już element o tej nazwie.`}},dashboard:{toolbar:`Układ pulpitu`,layout:`Układ`,edit:`Edytuj układ`,save:`Zapisz układ`,cancel:`Anuluj`,add:`Dodaj widżet`,addTitle:`Widżety`,added:`Na pulpicie`,close:`Zamknij`,newLayout:`Nowy układ`,rename:`Zmień nazwę układu`,remove:`Usuń układ`,reset:`Przywróć domyślny`,create:`Utwórz`,apply:`Zmień nazwę`,keep:`Zachowaj`,removeAsk:e=>`Usunąć układ „${e}”? Tego nie można cofnąć.`,nameEmpty:`Wpisz nazwę.`,nameTaken:`Inny układ ma już tę nazwę.`,settings:e=>`Ustawienia: ${e}`,removeWidget:e=>`Usuń: ${e}`,widget:e=>`${e}: przeciągnij, aby przenieść; strzałki przenoszą, Shift i strzałki zmieniają rozmiar, Delete usuwa`,place:(e,t,n,r,i)=>`${e}: kolumna ${t}, wiersz ${n}, ${r} na ${i}`,removed:e=>`Usunięto: ${e}`,hint:`Przeciągnij widżet, aby go przenieść, a jego krawędzie lub narożniki, aby zmienić rozmiar. Klawiatura: strzałki przenoszą, Shift i strzałki zmieniają rozmiar, Delete usuwa.`,narrow:`Poszerz okno, aby edytować układ.`,empty:`Ten układ nie ma widżetów. Edytuj układ, aby je dodać.`,maximize:`Maksymalizuj`,restore:`Przywróć`,layoutMenu:`Działania układu`}},cs:{common:{details:`Podrobnosti`,close:`Zavřít`,back:`Zpět`,notifications:`Oznámení`,more:`Více`,less:`Méně`,unknown:`Neznámé`},printers:{printer:`Tiskárna`,inUse:`Používá se`,use:`Použít`,rename:`Přejmenovat`,remove:`Odebrat`,removeTitle:`Odebrat {name}?`,cancel:`Zrušit`,none:`Žádné uložené tiskárny`,name:`Název`,namePlaceholder:`Tiskárna`,address:`Adresa tiskárny`,addressPlaceholder:Ch,add:`Přidat tiskárnu`,edit:`Upravit`,save:`Uložit`,nameEmpty:`Zadejte název.`,addressEmpty:`Zadejte adresu tiskárny.`,nameTaken:`Jiná tiskárna už má tento název.`,addressTaken:`Jiná tiskárna už má tuto adresu.`},files:{newFolder:`Nová složka`,rename:`Přejmenovat`,refresh:`Obnovit`,name:`Název`,move:`Přesunout`,listView:`Seznam`,gridView:`Mřížka`,removeFolderText:`Smaže se i vše, co obsahuje. Tuto akci nelze vrátit.`,removeFolderTitle:e=>`Smazat ${e}?`,folderError:{empty:`Zadejte název.`,invalid:`Název nesmí obsahovat / ani být . nebo ..`,spaces:`Název nesmí začínat ani končit mezerou.`,long:`Název může mít nejvýše 255 znaků.`,taken:`V této složce už je položka s tímto názvem.`}},dashboard:{toolbar:`Rozvržení nástěnky`,layout:`Rozvržení`,edit:`Upravit rozvržení`,save:`Uložit rozvržení`,cancel:`Zrušit`,add:`Přidat widget`,addTitle:`Widgety`,added:`Na nástěnce`,close:`Zavřít`,newLayout:`Nové rozvržení`,rename:`Přejmenovat rozvržení`,remove:`Smazat rozvržení`,reset:`Obnovit výchozí`,create:`Vytvořit`,apply:`Přejmenovat`,keep:`Ponechat`,removeAsk:e=>`Smazat rozvržení „${e}“? Tuto akci nelze vrátit.`,nameEmpty:`Zadejte název.`,nameTaken:`Jiné rozvržení už má tento název.`,settings:e=>`Nastavení: ${e}`,removeWidget:e=>`Odebrat: ${e}`,widget:e=>`${e}: přetažením přesunete, šipky přesouvají, Shift a šipky mění velikost, Delete odebere`,place:(e,t,n,r,i)=>`${e}: sloupec ${t}, řádek ${n}, ${r} × ${i}`,removed:e=>`Odebráno: ${e}`,hint:`Přetažením widget přesunete, tažením jeho okrajů nebo rohů změníte velikost. Klávesnice: šipky přesouvají, Shift a šipky mění velikost, Delete odebere.`,narrow:`Pro úpravu rozvržení okno rozšiřte.`,empty:`Toto rozvržení nemá žádné widgety. Upravte rozvržení a nějaké přidejte.`,maximize:`Maximalizovat`,restore:`Obnovit`,layoutMenu:`Akce rozvržení`}},ru:{common:{details:`Подробности`,close:`Закрыть`,back:`Назад`,notifications:`Уведомления`,more:`Ещё`,less:`Скрыть`,unknown:`Неизвестно`},printers:{printer:`Принтер`,inUse:`Используется`,use:`Использовать`,rename:`Переименовать`,remove:`Удалить`,removeTitle:`Удалить {name}?`,cancel:`Отмена`,none:`Нет сохранённых принтеров`,name:`Название`,namePlaceholder:`Принтер`,address:`Адрес принтера`,addressPlaceholder:Ch,add:`Добавить принтер`,edit:`Изменить`,save:`Сохранить`,nameEmpty:`Введите название.`,addressEmpty:`Введите адрес принтера.`,nameTaken:`У другого принтера уже есть такое название.`,addressTaken:`У другого принтера уже есть такой адрес.`},files:{newFolder:`Новая папка`,rename:`Переименовать`,refresh:`Обновить`,name:`Имя`,move:`Переместить`,listView:`Список`,gridView:`Сетка`,removeFolderText:`Всё её содержимое тоже будет удалено. Это действие нельзя отменить.`,removeFolderTitle:e=>`Удалить ${e}?`,folderError:{empty:`Введите имя.`,invalid:`Имя не может содержать «/» и не может быть «.» или «..»`,spaces:`Имя не может начинаться или заканчиваться пробелом.`,long:`Имя может содержать не более 255 символов.`,taken:`В этой папке уже есть элемент с таким именем.`}},dashboard:{toolbar:`Макет панели`,layout:`Макет`,edit:`Изменить макет`,save:`Сохранить макет`,cancel:`Отмена`,add:`Добавить виджет`,addTitle:`Виджеты`,added:`На панели`,close:`Закрыть`,newLayout:`Новый макет`,rename:`Переименовать макет`,remove:`Удалить макет`,reset:`Сбросить по умолчанию`,create:`Создать`,apply:`Переименовать`,keep:`Оставить`,removeAsk:e=>`Удалить макет «${e}»? Это действие нельзя отменить.`,nameEmpty:`Введите название.`,nameTaken:`Макет с таким названием уже есть.`,settings:e=>`Настройки: ${e}`,removeWidget:e=>`Удалить: ${e}`,widget:e=>`${e}: перетащите, чтобы переместить; стрелки перемещают, Shift и стрелки меняют размер, Delete удаляет`,place:(e,t,n,r,i)=>`${e}: столбец ${t}, строка ${n}, ${r} × ${i}`,removed:e=>`Удалено: ${e}`,hint:`Перетащите виджет, чтобы переместить его, а его края или углы — чтобы изменить размер. Клавиатура: стрелки перемещают, Shift и стрелки меняют размер, Delete удаляет.`,narrow:`Расширьте окно, чтобы изменить макет.`,empty:`В этом макете нет виджетов. Измените макет, чтобы добавить их.`,maximize:`Развернуть`,restore:`Восстановить`,layoutMenu:`Действия с макетом`}}},Th=()=>wh[yh.value],Eh={\"pt-BR\":{accept:`Confirmar`,reject:`Voltar`,choose:`Selecionar`,upload:`Enviar`,cancel:`Cancelar`,emptyMessage:`Nenhum item encontrado`,emptyFilterMessage:`Nenhum resultado para estes filtros`,emptySearchMessage:`Nenhum resultado encontrado`,searchMessage:`{0} resultados encontrados`,selectionMessage:`{0} itens selecionados`,emptySelectionMessage:`Nenhum item selecionado`,fileSizeTypes:[`B`,`KB`,`MB`,`GB`,`TB`,`PB`,`EB`,`ZB`,`YB`],dayNames:[`domingo`,`segunda-feira`,`terça-feira`,`quarta-feira`,`quinta-feira`,`sexta-feira`,`sábado`],dayNamesShort:[`dom`,`seg`,`ter`,`qua`,`qui`,`sex`,`sáb`],dayNamesMin:[`D`,`S`,`T`,`Q`,`Q`,`S`,`S`],monthNames:[`janeiro`,`fevereiro`,`março`,`abril`,`maio`,`junho`,`julho`,`agosto`,`setembro`,`outubro`,`novembro`,`dezembro`],monthNamesShort:[`jan`,`fev`,`mar`,`abr`,`mai`,`jun`,`jul`,`ago`,`set`,`out`,`nov`,`dez`],dateFormat:`dd/mm/yy`,firstDayOfWeek:0,aria:{close:`Fechar`,previous:`Anterior`,next:`Próximo`,firstPageLabel:`Primeira página`,lastPageLabel:`Última página`,nextPageLabel:`Próxima página`,prevPageLabel:`Página anterior`,selectRow:`Selecionar linha`,unselectRow:`Desmarcar linha`}},es:{accept:`Confirmar`,reject:`Volver`,choose:`Seleccionar`,upload:`Subir`,cancel:`Cancelar`,emptyMessage:`No hay elementos`,emptyFilterMessage:`Ningún resultado con estos filtros`,emptySearchMessage:`No se encontraron resultados`,searchMessage:`{0} resultados encontrados`,selectionMessage:`{0} elementos seleccionados`,emptySelectionMessage:`Ningún elemento seleccionado`,aria:{close:`Cerrar`,previous:`Anterior`,next:`Siguiente`,firstPageLabel:`Primera página`,lastPageLabel:`Última página`,nextPageLabel:`Página siguiente`,prevPageLabel:`Página anterior`,selectRow:`Seleccionar fila`,unselectRow:`Deseleccionar fila`}},de:{accept:`Bestätigen`,reject:`Zurück`,choose:`Auswählen`,upload:`Hochladen`,cancel:`Abbrechen`,emptyMessage:`Keine Einträge`,emptyFilterMessage:`Keine Ergebnisse für diese Filter`,emptySearchMessage:`Keine Ergebnisse gefunden`,searchMessage:`{0} Ergebnisse gefunden`,selectionMessage:`{0} Einträge ausgewählt`,emptySelectionMessage:`Kein Eintrag ausgewählt`,aria:{close:`Schließen`,previous:`Zurück`,next:`Weiter`,firstPageLabel:`Erste Seite`,lastPageLabel:`Letzte Seite`,nextPageLabel:`Nächste Seite`,prevPageLabel:`Vorherige Seite`,selectRow:`Zeile auswählen`,unselectRow:`Zeilenauswahl aufheben`}},\"zh-CN\":{accept:`确定`,reject:`返回`,choose:`选择`,upload:`上传`,cancel:`取消`,emptyMessage:`没有项目`,emptyFilterMessage:`没有符合这些筛选条件的结果`,emptySearchMessage:`未找到结果`,searchMessage:`找到 {0} 个结果`,selectionMessage:`已选择 {0} 项`,emptySelectionMessage:`未选择任何项目`,aria:{close:`关闭`,previous:`上一个`,next:`下一个`,firstPageLabel:`第一页`,lastPageLabel:`最后一页`,nextPageLabel:`下一页`,prevPageLabel:`上一页`,selectRow:`选择行`,unselectRow:`取消选择行`}},pl:{accept:`Potwierdź`,reject:`Wróć`,choose:`Wybierz`,upload:`Wyślij`,cancel:`Anuluj`,emptyMessage:`Brak elementów`,emptyFilterMessage:`Brak wyników dla tych filtrów`,emptySearchMessage:`Nie znaleziono wyników`,searchMessage:`Znalezione wyniki: {0}`,selectionMessage:`Zaznaczone elementy: {0}`,emptySelectionMessage:`Nie zaznaczono żadnego elementu`,aria:{close:`Zamknij`,previous:`Poprzedni`,next:`Następny`,firstPageLabel:`Pierwsza strona`,lastPageLabel:`Ostatnia strona`,nextPageLabel:`Następna strona`,prevPageLabel:`Poprzednia strona`,selectRow:`Zaznacz wiersz`,unselectRow:`Odznacz wiersz`}},cs:{accept:`Potvrdit`,reject:`Zpět`,choose:`Vybrat`,upload:`Nahrát`,cancel:`Zrušit`,emptyMessage:`Žádné položky`,emptyFilterMessage:`Těmto filtrům nic neodpovídá`,emptySearchMessage:`Nic nenalezeno`,searchMessage:`Nalezené výsledky: {0}`,selectionMessage:`Vybrané položky: {0}`,emptySelectionMessage:`Není vybrána žádná položka`,aria:{close:`Zavřít`,previous:`Předchozí`,next:`Další`,firstPageLabel:`První stránka`,lastPageLabel:`Poslední stránka`,nextPageLabel:`Další stránka`,prevPageLabel:`Předchozí stránka`,selectRow:`Vybrat řádek`,unselectRow:`Zrušit výběr řádku`}},ru:{accept:`Подтвердить`,reject:`Назад`,choose:`Выбрать`,upload:`Загрузить`,cancel:`Отмена`,emptyMessage:`Нет элементов`,emptyFilterMessage:`Ничего не найдено по этим фильтрам`,emptySearchMessage:`Ничего не найдено`,searchMessage:`Найдено результатов: {0}`,selectionMessage:`Выбрано элементов: {0}`,emptySelectionMessage:`Ничего не выбрано`,aria:{close:`Закрыть`,previous:`Предыдущий`,next:`Следующий`,firstPageLabel:`Первая страница`,lastPageLabel:`Последняя страница`,nextPageLabel:`Следующая страница`,prevPageLabel:`Предыдущая страница`,selectRow:`Выбрать строку`,unselectRow:`Снять выбор строки`}}};function Dh(e){return Eh[e]}function Oh(e){return{ripple:!1,license:gh,theme:{preset:hh,options:{darkModeSelector:`.orca-dark`,cssLayer:!1}},...Dh(e)?{locale:Dh(e)}:{}}}var kh={mounted(){if(this.$options.name!==`TabList`||`tabs`in this.$refs)return;let e=this.$refs;Object.defineProperty(e,\"tabs\",{configurable:!0,enumerable:!1,get:()=>e.content})}};function Ah(e,t,n){Sh(t),n&&Mh(n),e.use(op,Oh(t)),e.mixin(kh)}var jh=`teal`;function Mh(e,t=document.documentElement){jh=e;let n=t.dataset.orcaUiTheme;(n===`light`||n===`dark`)&&Nh(n,t)}function Nh(e,t=document.documentElement){t.classList.toggle(`orca-dark`,e===`dark`),t.dataset.orcaUiTheme=e,t.dataset.orcaUiAccent=jh,t.style.colorScheme=e;let n=sh[e],r={...n,accent:n[jh],accentSoft:n[jh+`Soft`],accentSolid:n[jh+`Solid`],onAccent:n[`on`+jh[0].toUpperCase()+jh.slice(1)]};for(let[e,n]of Object.entries(r))t.style.setProperty(`--oui-${e.replace(/[A-Z]/g,e=>`-`+e.toLowerCase())}`,n)}var Ph=[`data-tone`],Fh=[`width`,`height`],Ih=[`data-tone`,`width`,`height`],Lh=P({__name:`OuiIcon`,props:{icon:{},size:{},tone:{},tile:{type:Boolean},soft:{type:Boolean}},setup(e){return(t,n)=>e.tile?(L(),R(`span`,{key:0,class:`oui-tile`,\"data-tone\":e.tone??`neutral`,style:pe({width:(e.size??16)+12+`px`,height:(e.size??16)+12+`px`}),\"aria-hidden\":`true`},[(L(),R(`svg`,{class:`oui-icon`,width:e.size??16,height:e.size??16,viewBox:`0 0 24 24`,fill:`none`,stroke:`currentColor`,\"stroke-width\":`2`,\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,focusable:`false`},[(L(!0),R(I,null,li(e.icon,([e,t],n)=>(L(),z(ai(e),W({key:n},{ref_for:!0},t),null,16))),128))],8,Fh))],12,Ph)):(L(),R(`svg`,{key:1,class:`oui-icon`,\"data-tone\":e.tone,width:e.size??16,height:e.size??16,viewBox:`0 0 24 24`,fill:`none`,stroke:`currentColor`,\"stroke-width\":`2`,\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,\"aria-hidden\":`true`,focusable:`false`},[(L(!0),R(I,null,li(e.icon,([e,t],n)=>(L(),z(ai(e),W({key:n},{ref_for:!0},t),null,16))),128))],8,Ih))}}),Rh={class:`oui-appbar`},zh=[`data-stacked`,`data-crowded`],Bh={class:`oui-appbar-id`},Vh={key:0,class:`oui-appbar-mark`,\"aria-hidden\":`true`},Hh={class:`oui-appbar-name`},Uh=[`aria-label`],Wh=[`data-tab`,`id`,`aria-selected`,`tabindex`,`onClick`],Gh={key:1,class:`oui-appbar-count oui-num`},Kh=[`title`],qh={class:`oui-sr`},Jh={key:1,class:`oui-appbar-status`},Yh={key:2,class:`oui-appbar-actions`},Xh=P({__name:`OuiAppBar`,props:{name:{},tabs:{},modelValue:{},tabsLabel:{}},emits:[`update:modelValue`],setup(e,{emit:t}){let n=e,r=t,i=j(),a=j(!1),o=j(!1),s;function c(e){let t=e.querySelector(`.oui-appbar-actions`);if(!t||!t.children.length)return 0;let n=parseFloat(getComputedStyle(t).columnGap)||0;return[...t.children].reduce((e,t)=>e+t.getBoundingClientRect().width,0)+n*(t.children.length-1)}function l(){let e=i.value;if(!e)return;let t=e=>e?.getBoundingClientRect().width??0,n=e=>[...e].reduce((e,n)=>e+t(n),0),r=getComputedStyle(e),s=parseFloat(r.columnGap)||0,l=e.querySelector(`.oui-appbar-status`),u=l?[...l.querySelectorAll(`:scope > .oui-status`)]:[],d=l?Math.min(160,n(u))+(l.childElementCount>u.length||!u.length?48:0):0,f=[t(e.querySelector(`.oui-appbar-id`)),n(e.querySelectorAll(`.oui-appbar-tab`)),d,c(e)].filter(Boolean),p=f.reduce((e,t)=>e+t,0)+s*Math.max(0,f.length-1)+(parseFloat(r.paddingLeft)||0)+(parseFloat(r.paddingRight)||0);a.value=p>e.clientWidth+.5;let m=u.reduce((e,n)=>{let r=n.querySelector(`.oui-status-label`);return e+t(n)+(r?Math.max(0,r.scrollWidth-r.clientWidth):0)},0),h=[t(e.querySelector(`.oui-appbar-id`)),m,c(e)].filter(Boolean);o.value=a.value&&h.reduce((e,t)=>e+t,0)+s*(Math.max(0,h.length-1)+ +!!e.querySelector(`:scope > .oui-spacer`))+(parseFloat(r.paddingLeft)||0)+(parseFloat(r.paddingRight)||0)>e.clientWidth+.5}function u(){if(l(),s&&i.value){s.disconnect(),s.observe(i.value);for(let e of i.value.querySelectorAll(`.oui-appbar-id, .oui-appbar-tab, .oui-appbar-status > *, .oui-appbar-actions`))s.observe(e)}}let d=0;function f(){d||=requestAnimationFrame(()=>{d=0,l()})}Kr(()=>{typeof ResizeObserver<`u`&&(s=new ResizeObserver(f)),u()}),Jr(u),Yr(()=>{s?.disconnect(),cancelAnimationFrame(d)});function p(e){let t=n.tabs??[],i=t.findIndex(e=>e.value===n.modelValue),a={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:t.length-1}[e.key];if(a==null||!t.length)return;e.preventDefault();let o=t[(a+t.length)%t.length];r(`update:modelValue`,o.value);let s=e.currentTarget;requestAnimationFrame(()=>s.querySelector(`[data-tab=\"${CSS.escape(o.value)}\"]`)?.focus())}return(t,n)=>(L(),R(`header`,Rh,[B(`div`,{ref_key:`row`,ref:i,class:`oui-appbar-row`,\"data-stacked\":a.value||void 0,\"data-crowded\":o.value||void 0},[B(`div`,Bh,[t.$slots.mark?(L(),R(`span`,Vh,[F(t.$slots,`mark`)])):U(``,!0),B(`h1`,Hh,O(e.name),1)]),e.tabs?.length?(L(),R(`nav`,{key:0,class:`oui-appbar-tabs`,role:`tablist`,\"aria-label\":e.tabsLabel??e.name,onKeydown:p},[(L(!0),R(I,null,li(e.tabs,t=>(L(),R(`button`,W({key:t.value},{ref_for:!0},t.attrs,{type:`button`,role:`tab`,class:`oui-appbar-tab`,\"data-tab\":t.value,id:`oui-tab-`+t.value,\"aria-selected\":t.value===e.modelValue,tabindex:t.value===e.modelValue?0:-1,onClick:e=>r(`update:modelValue`,t.value)}),[t.icon?(L(),z(Lh,{key:0,icon:t.icon,size:15},null,8,[`icon`])):U(``,!0),B(`span`,null,O(t.label),1),t.count==null?U(``,!0):(L(),R(`span`,Gh,[n[0]||=B(`span`,{class:`oui-sr`},O(` `),-1),H(O(t.count),1)])),t.attention?(L(),R(`span`,{key:2,class:`oui-appbar-attention`,title:t.attention},[B(`span`,qh,`, `+O(t.attention),1)],8,Kh)):U(``,!0)],16,Wh))),128))],40,Uh)):U(``,!0),n[1]||=B(`span`,{class:`oui-spacer`},null,-1),t.$slots.status?(L(),R(`div`,Jh,[F(t.$slots,`status`)])):U(``,!0),t.$slots.actions?(L(),R(`div`,Yh,[F(t.$slots,`actions`)])):U(``,!0)],8,zh)]))}});async function Zh(e,t){try{return await navigator.clipboard.writeText(e),!0}catch{}let n=document.activeElement instanceof HTMLElement?document.activeElement:null;try{let t=document.createElement(`textarea`);t.value=e,t.setAttribute(`readonly`,``),t.style.cssText=`position:fixed;top:0;left:0;opacity:0;pointer-events:none`,document.body.appendChild(t),t.select();let r=document.execCommand(`copy`);if(t.remove(),n?.focus({preventScroll:!0}),r)return!0}catch{n?.focus({preventScroll:!0})}let r=t&&getSelection();if(t&&r){let e=document.createRange();e.selectNodeContents(t),r.removeAllRanges(),r.addRange(e)}return!1}var Qh=[[`rect`,{x:3,y:3,width:18,height:18,rx:2}],[`path`,{d:`M3 12h9v9M12 3v9h9`}]],$h=[[`path`,{d:`M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z`}],[`path`,{d:`m3.3 7 8.7 5 8.7-5`}],[`path`,{d:`M12 22V12`}]],eg=[[`path`,{d:`M20 6 9 17l-5-5`}]],tg=[[`path`,{d:`m9 18 6-6-6-6`}]],ng=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`M12 6v6l4 2`}]],rg=[[`rect`,{width:`14`,height:`14`,x:`8`,y:`8`,rx:`2`,ry:`2`}],[`path`,{d:`M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2`}]],ig=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`m15 9-6 6`}],[`path`,{d:`m9 9 6 6`}]],ag=[[`path`,{d:`M15 3h6v6`}],[`path`,{d:`M10 14 21 3`}],[`path`,{d:`M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6`}]],og=[[`path`,{d:`M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z`}],[`path`,{d:`M14 2v5a1 1 0 0 0 1 1h5`}],[`path`,{d:`M10 9H8`}],[`path`,{d:`M16 13H8`}],[`path`,{d:`M16 17H8`}]],sg=[[`rect`,{width:`18`,height:`18`,x:`3`,y:`3`,rx:`2`}],[`path`,{d:`M3 9h18`}],[`path`,{d:`M3 15h18`}],[`path`,{d:`M9 3v18`}],[`path`,{d:`M15 3v18`}]],cg=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`M12 16v-4`}],[`path`,{d:`M12 8h.01`}]],lg=[[`path`,{d:`m11 6 1.5-1.5a5 5 0 0 1 8.415 3.51A5 5 0 0 1 19.5 11.5L18 13`}],[`path`,{d:`m13 18-1.5 1.5a5 5 0 0 1-8.415-3.51A5 5 0 0 1 4.5 12.5L6 11`}],[`path`,{d:`m9 15 6-6`}]],ug=[[`path`,{d:`M12 20h.01`}],[`path`,{d:`M8.5 16.429a5 5 0 0 1 7 0`}],[`path`,{d:`M5 12.859a10 10 0 0 1 5.17-2.69`}],[`path`,{d:`M19 12.859a10 10 0 0 0-2.007-1.523`}],[`path`,{d:`M2 8.82a15 15 0 0 1 4.177-2.643`}],[`path`,{d:`M22 8.82a15 15 0 0 0-11.288-3.764`}],[`path`,{d:`m2 2 20 20`}]],dg=[[`path`,{d:`M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8`}],[`path`,{d:`M21 3v5h-5`}],[`path`,{d:`M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16`}],[`path`,{d:`M8 16H3v5`}]],fg=[[`path`,{d:`m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3`}],[`path`,{d:`M12 9v4`}],[`path`,{d:`M12 17h.01`}]],pg=[[`path`,{d:`M18 6 6 18`}],[`path`,{d:`m6 6 12 12`}]],mg=[`open`],hg={class:`oui-details-summary`},gg={class:`oui-details-body`},_g={\"aria-live\":`polite`},vg=P({__name:`OuiDetails`,props:{label:{},text:{},copyLabel:{},copiedLabel:{},open:{type:Boolean}},emits:[`copied`],setup(e,{emit:t}){let n=e,r=t,i=j(),a=j(!1),o;async function s(){let e=await Zh(n.text??i.value?.textContent??``,i.value);a.value=e,clearTimeout(o),o=setTimeout(()=>{a.value=!1},2e3),r(`copied`,e)}return Yr(()=>clearTimeout(o)),(t,n)=>(L(),R(`details`,{class:`oui-details`,open:e.open||void 0},[B(`summary`,hg,[V(Lh,{icon:M(tg),size:13},null,8,[`icon`]),B(`span`,null,O(e.label),1)]),B(`div`,gg,[B(`div`,{ref_key:`body`,ref:i,class:`oui-error-detail oui-details-text`},[F(t.$slots,`default`,{},()=>[H(O(e.text),1)])],512),e.copyLabel?(L(),R(`button`,{key:0,type:`button`,class:`oui-details-copy`,onClick:s},[V(Lh,{icon:a.value?M(eg):M(rg),size:13},null,8,[`icon`]),B(`span`,_g,O(a.value&&e.copiedLabel?e.copiedLabel:e.copyLabel),1)])):U(``,!0)])],8,mg))}});function yg(e,t){let n=j(!1),r;return Qn(e,e=>{clearTimeout(r);let i=t()??0;e&&i>0?r=setTimeout(()=>{n.value=!0},i):n.value=e},{immediate:!0}),Yr(()=>clearTimeout(r)),n}var bg=[`id`,`data-compact`,`data-open`,`data-dismissible`,`data-tone`,`role`],xg={class:`oui-banner-text`},Sg=[`id`],Cg={key:0,class:`oui-banner-actions`},wg=[`aria-expanded`,`aria-controls`],Tg=[`aria-label`,`title`],Eg=P({__name:`OuiBanner`,props:{tone:{},title:{},icon:{},id:{},dismissible:{type:Boolean},dismissKey:{},closeLabel:{},show:{type:Boolean,default:!0},delay:{},details:{},detailsLabel:{},copyLabel:{},copiedLabel:{},compact:{type:Boolean},expanded:{type:Boolean},moreLabel:{},lessLabel:{}},emits:[`dismiss`],setup(e,{emit:t}){let n=e,r=t,i={info:`info`,warn:`warn`,error:`danger`,success:`success`,neutral:`neutral`},a={info:cg,warn:fg,error:ig,success:eg,neutral:cg},o=e=>`oui-banner:`+e;function s(e){if(!e)return!1;try{return sessionStorage.getItem(o(e))===`1`}catch{return!1}}function c(e){if(e)try{sessionStorage.removeItem(o(e))}catch{}}n.show||c(n.dismissKey);let l=j(n.show&&s(n.dismissKey)),u=yg(()=>n.show,()=>n.delay);Qn(()=>n.dismissKey,(e,t)=>{t&&t!==e&&c(t),l.value=s(e)}),Qn(()=>n.show,e=>{e||(c(n.dismissKey),l.value=!1)});let d=j(!!n.expanded);Qn(()=>n.expanded,e=>{d.value=!!e});let f=j(!1),p=jr(),m=j(),h,g;function _(){let e=m.value?.querySelector(`.oui-banner-text`);f.value=!!e&&[e,...e.children].some(e=>e.scrollWidth>e.clientWidth+1)}function v(){h?.disconnect(),g?.disconnect(),h=g=void 0}Qn(()=>[n.compact,m.value],async([e,t])=>{v(),e&&t&&(await An(),m.value===t&&n.compact&&(v(),typeof ResizeObserver<`u`&&(h=new ResizeObserver(_),h.observe(t)),typeof MutationObserver<`u`&&(g=new MutationObserver(_),g.observe(t,{subtree:!0,characterData:!0,childList:!0})),_()))},{flush:`post`}),Yr(v);function y(){if(l.value=!0,n.dismissKey)try{sessionStorage.setItem(o(n.dismissKey),`1`)}catch{}r(`dismiss`)}return(t,r)=>e.show&&M(u)&&!l.value?(L(),R(`div`,{key:0,ref_key:`root`,ref:m,id:e.id,class:`oui-banner`,\"data-compact\":e.compact||void 0,\"data-open\":e.compact&&d.value||void 0,\"data-dismissible\":e.dismissible?t.$slots.actions||e.compact?`actions`:`text`:void 0,\"data-tone\":i[n.tone??`info`],role:n.tone===`error`?`alert`:`status`},[V(Lh,{class:`oui-banner-icon`,icon:e.icon??a[n.tone??`info`],size:16,tone:i[n.tone??`info`]},null,8,[`icon`,`tone`]),B(`p`,xg,[B(`strong`,null,O(e.title),1),r[1]||=H(),t.$slots.default?(L(),R(`span`,{key:0,id:M(p),class:`oui-banner-body`},[F(t.$slots,`default`)],8,Sg)):U(``,!0)]),t.$slots.actions||e.compact&&t.$slots.default&&(f.value||d.value)?(L(),R(`div`,Cg,[F(t.$slots,`actions`),e.compact&&t.$slots.default&&(f.value||d.value)?(L(),R(`button`,{key:0,type:`button`,class:`oui-banner-more`,\"aria-expanded\":d.value,\"aria-controls\":M(p),\"data-test\":`banner-more`,onClick:r[0]||=e=>d.value=!d.value},O(d.value?e.lessLabel??M(Th)().common.less:e.moreLabel??M(Th)().common.more),9,wg)):U(``,!0)])):U(``,!0),e.details||t.$slots.details?(L(),z(vg,{key:1,class:`oui-banner-details`,label:e.detailsLabel??M(Th)().common.details,text:e.details,\"copy-label\":e.copyLabel,\"copied-label\":e.copiedLabel},{default:N(()=>[t.$slots.details?F(t.$slots,`details`,{},void 0,void 0,0):U(``,!0)]),_:3},8,[`label`,`text`,`copy-label`,`copied-label`])):U(``,!0),e.dismissible?(L(),R(`button`,{key:2,type:`button`,class:`oui-banner-close`,\"aria-label\":e.closeLabel??M(Th)().common.close,title:e.closeLabel??M(Th)().common.close,onClick:y},[V(Lh,{icon:M(pg),size:14},null,8,[`icon`])],8,Tg)):U(``,!0)],8,bg)):U(``,!0)}}),Dg=[`data-boxed`,`open`],Og={class:`oui-disclosure-summary`},kg={class:`oui-disclosure-head`},Ag={class:`oui-disclosure-title`},jg={key:1,class:`oui-disclosure-meta oui-meta`},Mg={class:`oui-disclosure-body`},Ng=P({__name:`OuiDisclosure`,props:vi({title:{},meta:{},icon:{},boxed:{type:Boolean}},{open:{type:Boolean,default:!1},openModifiers:{}}),emits:[`update:open`],setup(e){let t=Ri(e,`open`);return(n,r)=>(L(),R(`details`,{class:`oui-disclosure`,\"data-boxed\":e.boxed||void 0,open:t.value||void 0,onToggle:r[0]||=e=>t.value=e.target.open},[B(`summary`,Og,[B(`span`,kg,[V(Lh,{class:`oui-disclosure-chevron`,icon:M(tg),size:14},null,8,[`icon`]),e.icon?(L(),z(Lh,{key:0,icon:e.icon,size:15},null,8,[`icon`])):U(``,!0),B(`span`,Ag,[F(n.$slots,`title`,{},()=>[H(O(e.title),1)])]),e.meta||n.$slots.meta?(L(),R(`span`,jg,[F(n.$slots,`meta`,{},()=>[H(O(e.meta),1)])])):U(``,!0)])]),B(`div`,Mg,[F(n.$slots,`default`)])],40,Dg))}}),Pg=[`data-state`,`data-compact`,`role`,`aria-busy`],Fg=[`src`],Ig={key:1,class:`oui-empty-mark`},Lg={class:`oui-empty-text`},Rg={class:`oui-strong`},zg={key:0,class:`oui-meta`},Bg={key:3,class:`oui-row`},Vg=P({__name:`OuiEmpty`,props:{title:{},text:{},icon:{},tone:{},image:{},state:{},compact:{type:Boolean},delay:{},details:{},detailsLabel:{},copyLabel:{},copiedLabel:{}},setup(e){let t=e,n=yg(()=>!0,()=>t.delay),r={empty:$h,error:ig,offline:ug};return(t,i)=>M(n)?(L(),R(`div`,{key:0,class:`oui-empty`,\"data-state\":e.state??`empty`,\"data-compact\":e.compact||void 0,role:e.state===`error`?`alert`:void 0,\"aria-busy\":e.state===`loading`||void 0},[e.image&&e.state!==`loading`?(L(),R(`img`,{key:0,class:`oui-empty-image`,src:e.image,alt:``,width:`144`,height:`144`,draggable:`false`},null,8,Fg)):e.state===`loading`?(L(),R(`span`,Ig,[...i[0]||=[B(`span`,{class:`oui-empty-spin`},null,-1)]])):(L(),z(Lh,{key:2,tile:``,tone:e.state===`error`?`danger`:e.state===`offline`?`neutral`:e.tone??`neutral`,icon:e.icon??r[e.state??`empty`],size:e.compact?18:22},null,8,[`tone`,`icon`,`size`])),B(`div`,Lg,[B(`p`,Rg,O(e.title),1),e.text||t.$slots.default?(L(),R(`p`,zg,[F(t.$slots,`default`,{},()=>[H(O(e.text),1)])])):U(``,!0)]),t.$slots.actions?(L(),R(`div`,Bg,[F(t.$slots,`actions`)])):U(``,!0),e.details||t.$slots.details?(L(),z(vg,{key:4,class:`oui-empty-details`,label:e.detailsLabel??M(Th)().common.details,text:e.details,\"copy-label\":e.copyLabel,\"copied-label\":e.copiedLabel},{default:N(()=>[t.$slots.details?F(t.$slots,`details`,{},void 0,void 0,0):U(``,!0)]),_:3},8,[`label`,`text`,`copy-label`,`copied-label`])):U(``,!0)],8,Pg)):U(``,!0)}}),Hg={name:`spinner`,meta:{tags:[`spinner`,`loading`,`process`,`wait`,`buffering`]},svg:{xmlns:`http://www.w3.org/2000/svg`,width:20,height:20,viewBox:`0 0 20 20`,fill:`none`},nodes:[[`path`,{d:`M1 10C1 5.02579 5.02579 1 10 1C12.3905 1 14.562 1.9393 16.1738 3.45312C16.4756 3.73669 16.4905 4.21178 16.207 4.51367C15.9235 4.81558 15.4484 4.83039 15.1465 4.54688C13.7983 3.2807 11.9895 2.5 10 2.5C5.85421 2.5 2.5 5.85421 2.5 10C2.5 14.1458 5.85421 17.5 10 17.5C14.1458 17.5 17.5 14.1458 17.5 10C17.5 9.58579 17.8358 9.25 18.25 9.25C18.6642 9.25 19 9.58579 19 10C19 14.9742 14.9742 19 10 19C5.02579 19 1 14.9742 1 10Z`,fill:`currentColor`,key:`p4wko0`}]]};function Ug(e){if(e!=null&&e!==``)return typeof e==`number`||/^\\d+(\\.\\d+)?$/.test(e)?`${e}px`:`${e}`}var Wg=([e,t])=>{let{key:n,...r}=t,i={};for(let[e,t]of Object.entries(r))i[Wl(e)]=t;return yo(e,{key:n,...i})},Gg=e=>{let t={size:{type:[Number,String],default:void 0},color:{type:String,default:void 0},spin:{type:Boolean,default:!1}};return{Icon:P({name:e.name.split(`-`).map(e=>e.charAt(0).toUpperCase()+e.slice(1)).join(``),props:t,setup(t,{attrs:n}){let r=G(()=>t.size??20),i=G(()=>({...Ug(t.size)&&{\"--px-icon-size\":Ug(t.size)},...t.color&&{color:t.color}})),a=G(()=>[`p-icon`,`p-icon-${e.name}`,t.spin&&`p-icon-spin`].filter(Boolean));return()=>yo(`svg`,{...e.svg,width:r.value,height:r.value,\"aria-hidden\":`true`,...n,style:i.value,class:a.value},e.nodes.map(Wg))}}),props:t}},Kg=P({name:`Spinner`,inheritAttrs:!1,__name:`spinner`,setup(e){let{Icon:t}=Gg(Hg);return(e,n)=>(L(),z(M(t),ye(Wa(e.$attrs)),null,16))}});function qg(){return`${arguments.length>0&&arguments[0]!==void 0?arguments[0]:`pc`}${jr().replace(`v-`,``).replaceAll(`-`,`_`)}`}function Jg(e,t){return!t||t===`p`||!e?e:Zl({prefix:t,keep:Ad},e)}function Yg(e,t){return!t||t===`p`||!e?e:Ql({prefix:t,keep:Ad},e)}var Xg=!1,Zg=function(){try{return!1}catch{return!0}};function Qg(e){var t,n=e==null||(t=e.getOptions)==null||(t=t.call(e))==null?void 0:t.classPrefix;if(!n||n===`p`||e.styleName)return n;!Xg&&Zg()&&(Xg=!0,console.warn(`[PrimeVue] The theme option classPrefix \"${n}\" needs a newer @primeuix/styled; class names keep the \"p-\" prefix.`))}function $g(e){return e?.theme||Vd}function e_(e){return $g(e).service??dd}var t_=new WeakMap;function n_(e){if(e){var t=t_.get(e);return t||t_.set(e,t=G(function(){var t;return(t=e.config)!=null&&t.theme?Qg($g(e.isolation)):void 0})),t.value}}var r_=J.extend({name:`common`});function i_(e){\"@babel/helpers - typeof\";return i_=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},i_(e)}function a_(e){return f_(e)||o_(e)||l_(e)||c_()}function o_(e){if(typeof Symbol<`u`&&e[Symbol.iterator]!=null||e[`@@iterator`]!=null)return Array.from(e)}function s_(e,t){return f_(e)||d_(e,t)||l_(e,t)||c_()}function c_(){throw TypeError(`Invalid attempt to destructure non-iterable instance.\n"
    "In order to be iterable, non-array objects must have a [Symbol.iterator]() method.`)}function l_(e,t){if(e){if(typeof e==`string`)return u_(e,t);var n={}.toString.call(e).slice(8,-1);return n===`Object`&&e.constructor&&(n=e.constructor.name),n===`Map`||n===`Set`?Array.from(e):n===`Arguments`||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(n)?u_(e,t):void 0}}function u_(e,t){(t==null||t>e.length)&&(t=e.length);for(var n=0,r=Array(t);n<t;n++)r[n]=e[n];return r}function d_(e,t){var n=e==null?null:typeof Symbol<`u`&&e[Symbol.iterator]||e[`@@iterator`];if(n!=null){var r,i,a,o,s=[],c=!0,l=!1;try{if(a=(n=n.call(e)).next,t===0){if(Object(n)!==n)return;c=!1}else for(;!(c=(r=a.call(n)).done)&&(s.push(r.value),s.length!==t);c=!0);}catch(e){l=!0,i=e}finally{try{if(!c&&n.return!=null&&(o=n.return(),Object(o)!==o))return}finally{if(l)throw i}}return s}}function f_(e){if(Array.isArray(e))return e}function p_(e,t,n){return e.apply(t,n)}function m_(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function X(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?m_(Object(n),!0).forEach(function(t){h_(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):m_(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function h_(e,t,n){return(t=g_(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function g_(e){var t=__(e,`string`);return i_(t)==`symbol`?t:t+``}function __(e,t){if(i_(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(i_(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var v_={name:`BaseComponent`,props:{pt:{type:Object,default:void 0},ptOptions:{type:Object,default:void 0},unstyled:{type:Boolean,default:void 0},dt:{type:Object,default:void 0}},inject:{$parentInstance:{default:void 0}},watch:{isUnstyled:{immediate:!0,handler:function(e){e_(this.$isolation).off(`theme:change`,this._loadCoreStyles),e||(this._loadCoreStyles(),this._themeChangeListener(this._loadCoreStyles))}},dt:{immediate:!0,handler:function(e){var t=this;e_(this.$isolation).off(`theme:change`,this._themeScopedListener),e?(this._loadScopedThemeStyles(e),this._themeScopedListener=function(){return t._loadScopedThemeStyles(e)},this._themeChangeListener(this._themeScopedListener)):this._unloadScopedThemeStyles()}}},scopedStyleEl:void 0,uid:void 0,$attrSelector:void 0,$isolation:void 0,$styleHost:void 0,beforeCreate:function(){var e,t,n,r,i,a,o,s,c,l,u=this.pt?._usept,d=u?(e=this.pt)==null||(e=e.originalValue)==null?void 0:e[this.$.type.name]:void 0;(n=(u?(t=this.pt)==null||(t=t.value)==null?void 0:t[this.$.type.name]:this.pt)||d)==null||(n=n.hooks)==null||(r=n.onBeforeCreate)==null||r.call(n);var f=(i=this.$primevueConfig)==null||(i=i.pt)==null?void 0:i._usept,p=f?(a=this.$primevue)==null||(a=a.config)==null||(a=a.pt)==null?void 0:a.originalValue:void 0;(c=(f?(o=this.$primevue)==null||(o=o.config)==null||(o=o.pt)==null?void 0:o.value:(s=this.$primevue)==null||(s=s.config)==null?void 0:s.pt)||p)==null||(c=c[this.$.type.name])==null||(c=c.hooks)==null||(l=c.onBeforeCreate)==null||l.call(c),this.$isolation=this.$primevue?.isolation,this.$styleHost=this.$isolation||this.$primevue?.shadowRoot,this.$attrSelector=qg(),this.uid=this.$attrs.id||this.$attrSelector.replace(`pc`,`pv_id_`)},created:function(){this._hook(`onCreated`)},beforeMount:function(){this._loadStyles(),this._hook(`onBeforeMount`)},mounted:function(){var e;(e=this.$styleHost)==null||e.attach(this),this._hook(`onMounted`),this.$primevue&&this.$primevue.verified?.value!==!1||Vf()},beforeUpdate:function(){this._hook(`onBeforeUpdate`)},updated:function(){this._hook(`onUpdated`)},beforeUnmount:function(){this._hook(`onBeforeUnmount`)},unmounted:function(){var e;this._removeThemeListeners(),this._unloadScopedThemeStyles(),(e=this.$styleHost)==null||e.detach(this),this._hook(`onUnmounted`)},methods:{_hook:function(e){if(!this.$options.hostName){var t=this._usePT(this._getPT(this.pt,this.$.type.name),this._getOptionValue,`hooks.${e}`),n=this._useDefaultPT(this._getOptionValue,`hooks.${e}`);t?.(),n?.()}},_mergeProps:function(e){var t=[...arguments].slice(1);return wl(e)?e.apply(void 0,t):W.apply(void 0,t)},_load:function(){var e=this,t=function(){sf(e.$isolation?.base||af,`base`,function(){return[J.loadCSS(e.$styleOptions),e._loadGlobalStyles()]}),e.$preflight&&sf(e.$isolation?.base||af,`preflight`,function(){return J.loadPreflight(e.$styleOptions)}),e._loadThemeStyles()};this.$isolation?this.$isolation.scope.batch(t):t()},_loadStyles:function(){this._load(),this._themeChangeListener(this._load)},_loadCoreStyles:function(){var e=this,t,n=function(){return sf(e.$isolation?.base||af,e.$style.name,function(){return[r_.loadCSS(e.$styleOptions),e.$options.style&&e.$style.loadCSS(e.$styleOptions)]})};(t=this.$style)!=null&&t.name&&(this.$isolation?this.$isolation.scope.batch(n):n())},_loadGlobalStyles:function(){var e=this._useGlobalPT(this._getOptionValue,`global.css`,this.$params);return q(e)?J.load(e,X({name:`global`},this.$styleOptions)):void 0},_loadThemeStyles:function(){if(!this.isUnstyled){var e=$g(this.$isolation);if(this.$theme!==`none`&&this._loadThemeSheets(e),!e.isStyleNameLoaded(`layer-order`)){var t,n,r=Id(this.$preflight?Fd:void 0,(t=this.$style)==null||(n=t.getLayerOrderThemeCSS)==null?void 0:n.call(t,e));J.load(r,X({name:`layer-order`,first:!0,raw:!0},this.$styleOptions)),e.setLoadedStyleName(`layer-order`)}}},_loadThemeSheets:function(e){var t;if(!e.isStyleNameLoaded(`common`)){var n,r,i=((n=this.$style)==null||(r=n.getCommonTheme)==null?void 0:r.call(n,void 0,e))||{},a=i.primitive,o=i.semantic,s=i.global,c=i.style;J.load(a?.css,X({name:`primitive-variables`,raw:!0},this.$styleOptions)),J.load(o?.css,X({name:`semantic-variables`,raw:!0},this.$styleOptions)),J.load(s?.css,X({name:`global-variables`,raw:!0},this.$styleOptions)),J.loadStyle(X({name:`global-style`},this.$styleOptions),c),e.setLoadedStyleName(`common`)}if(!e.isStyleNameLoaded(this.$style?.name)&&(t=this.$style)!=null&&t.name){var l,u,d,f,p=((l=this.$style)==null||(u=l.getComponentTheme)==null?void 0:u.call(l,void 0,e))||{},m=p.css,h=p.style;(d=this.$style)==null||d.load(m,X({name:`${this.$style.name}-variables`,raw:!0},this.$styleOptions)),(f=this.$style)==null||f.loadStyle(X({name:`${this.$style.name}-style`},this.$styleOptions),h),e.setLoadedStyleName(this.$style.name)}},_loadScopedThemeStyles:function(e){var t,n,r,i,a=$g(this.$isolation);((t=this.$theme)==null||(t=t.options)==null?void 0:t.cssVariables)===!1&&(n=this.$style)!=null&&n.name&&a.addScopedToken(h_({},this.$style.name,e))&&(a.deleteLoadedStyleName(this.$style.name),this._loadThemeStyles());var o=(((r=this.$style)==null||(i=r.getPresetTheme)==null?void 0:i.call(r,e,this.$instanceSelector,void 0,a))||{}).css,s=`${this.$attrSelector}-${this.$style.name}`,c=this.$style?.load(o,X({name:s,raw:!0},this.$styleOptions));this.scopedStyleEl=c?.el,this._scopedStyleName=s},_unloadScopedThemeStyles:function(){var e,t;(e=this.scopedStyleEl)==null||(e=e.value)==null||e.remove(),this._scopedStyleName&&((t=this.$styleHost)==null||t.drop(this._scopedStyleName))},_themeChangeListener:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:function(){};e_(this.$isolation).on(`theme:change`,e)},_removeThemeListeners:function(){var e=e_(this.$isolation);e.off(`theme:change`,this._loadCoreStyles),e.off(`theme:change`,this._load),e.off(`theme:change`,this._themeScopedListener)},_getHostInstance:function(e){return e?this.$options.hostName?e.$.type.name===this.$options.hostName?e:this._getHostInstance(e.$parentInstance):e.$parentInstance:void 0},_getPropValue:function(e){return this[e]||this._getHostInstance(this)?.[e]},_getOptionValue:function(e){return Pl(e,arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,arguments.length>2&&arguments[2]!==void 0?arguments[2]:{})},_getPTValue:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,n=arguments.length>2&&arguments[2]!==void 0?arguments[2]:{},r=arguments.length>3&&arguments[3]!==void 0?arguments[3]:!0,i=/./g.test(t)&&!!n[t.split(`.`)[0]],a=this._getPropValue(`ptOptions`)||this.$primevueConfig?.ptOptions||{},o=a.mergeSections,s=o===void 0||o,c=a.mergeProps,l=c!==void 0&&c,u=r?i?this._useGlobalPT(this._getPTClassValue,t,n):this._useDefaultPT(this._getPTClassValue,t,n):void 0,d=i?void 0:this._getPTSelf(e,this._getPTClassValue,t,X(X({},n),{},{global:u||{}})),f=this._getPTDatasets(t),p=s||!s&&d?l?this._mergeProps(l,u,d,f):X(X(X({},u),d),f):X(X({},d),f),m=t===`root`?d?.[`data-pc-id`]??this.$attrs[`data-pc-id`]:void 0;return m&&p&&m!==this.$attrSelector?X(X({},p),{},{\"data-pc-id\":`${m} ${this.$attrSelector}`}):p},_getPTSelf:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=[...arguments].slice(1);return W(p_(this._usePT,this,[this._getPT(e,this.$name)].concat(t)),p_(this._usePT,this,[this.$_attrsPT].concat(t)))},_getPTDatasets:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,t=`data-pc-`,n=e===`root`&&q(this.pt?.[`data-pc-section`]);return e!==`transition`&&X(X({},e===`root`&&X(X(h_({},`${t}name`,Nl(n?this.pt?.[`data-pc-section`]:this.$.type.name)),n&&h_({},`${t}extend`,Nl(this.$.type.name))),{},h_({\"data-pc-id\":this.$attrSelector},this.$attrSelector,``))),{},h_({},`${t}section`,Nl(e)))},_getPTClassValue:function(){var e=this._getOptionValue.apply(this,arguments);return Ml(e)||Fl(e)?{class:e}:e},_getPT:function(e){var t=this,n=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,r=arguments.length>2?arguments[2]:void 0,i=function(e){var i=arguments.length>1&&arguments[1]!==void 0&&arguments[1],a=r?r(e):e,o=Nl(n),s=Nl(t.$name);return(i&&o===s?void 0:a?.[o])??a};return e!=null&&Object.prototype.hasOwnProperty.call(e,`_usept`)?{_usept:e._usept,originalValue:i(e.originalValue),value:i(e.value)}:i(e,!0)},_usePT:function(e,t,n,r){var i=function(e){return t(e,n,r)};if(e!=null&&Object.prototype.hasOwnProperty.call(e,`_usept`)){var a=e._usept||this.$primevueConfig?.ptOptions||{},o=a.mergeSections,s=o===void 0||o,c=a.mergeProps,l=c!==void 0&&c,u=i(e.originalValue),d=i(e.value);return u===void 0&&d===void 0?void 0:Ml(d)?d:Ml(u)?u:s||!s&&d?l?this._mergeProps(l,u,d):X(X({},u),d):d}return i(e)},_useGlobalPT:function(e,t,n){return this._usePT(this.globalPT,e,t,n)},_useDefaultPT:function(e,t,n){return this._usePT(this.defaultPT,e,t,n)},$markInstance:function(e){e.setAttribute(`data-pc-id`,this.$attrSelector),e.setAttribute(this.$attrSelector,``)},ptm:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};return this._getPTValue(this.pt,e,X(X({},this.$params),t))},ptmi:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=W(this.$_attrsWithoutPT,this.ptm(e,t));return n!=null&&Object.prototype.hasOwnProperty.call(n,`id`)&&(n.id??=this.$id),n},ptmo:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,n=arguments.length>2&&arguments[2]!==void 0?arguments[2]:{};return this._getPTValue(e,t,X({instance:this},n),!1)},cx:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};return this.isUnstyled?void 0:Jg(this._getOptionValue(this.$style.classes,e,X(X({},this.$params),t)),n_(this.$primevue))},pcn:function(){var e=[...arguments];return Jg(e.length>1?e:e[0],n_(this.$primevue))},psel:function(e){return Yg(e,n_(this.$primevue))},sx:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:!0,n=arguments.length>2&&arguments[2]!==void 0?arguments[2]:{};if(t){var r=this._getOptionValue(this.$style.inlineStyles,e,X(X({},this.$params),n));return[this._getOptionValue(r_.inlineStyles,e,X(X({},this.$params),n)),r]}}},computed:{globalPT:function(){var e=this;return this._getPT(this.$primevueConfig?.pt,void 0,function(t){return jl(t,{instance:e})})},defaultPT:function(){var e=this;return this._getPT(this.$primevueConfig?.pt,void 0,function(t){return e._getOptionValue(t,e.$name,X({},e.$params))||jl(t,X({},e.$params))})},isUnstyled:function(){return this.unstyled===void 0?this.$primevueConfig?.unstyled:this.unstyled},$preflight:function(){return!this.isUnstyled&&this.$primevueConfig?.preflight===!0},$id:function(){return this.$attrs.id||this.uid},$inProps:function(){var e=Object.keys(this.$.vnode?.props||{});return Object.fromEntries(Object.entries(this.$props).filter(function(t){var n=s_(t,1)[0];return e?.includes(n)}))},$theme:function(){return this.$primevueConfig?.theme},$style:function(){return X(X({classes:void 0,inlineStyles:void 0,load:function(){},loadCSS:function(){},loadStyle:function(){}},(this._getHostInstance(this)||{}).$style),this.$options.style)},$instanceSelector:function(){return`[data-pc-id~=\"${this.$attrSelector}\"]`},$styleOptions:function(){var e;return{nonce:(e=this.$primevueConfig)==null||(e=e.csp)==null?void 0:e.nonce,isolation:this.$isolation}},$primevueConfig:function(){return this.$primevue?.config},$name:function(){return this.$options.hostName||this.$.type.name},$params:function(){var e=this._getHostInstance(this)||this.$parent;return{instance:this,props:this.$props,state:this.$data,attrs:this.$attrs,parent:{instance:e,props:e?.$props,state:e?.$data,attrs:e?.$attrs}}},$_attrsPT:function(){return Object.entries(this.$attrs||{}).filter(function(e){return s_(e,1)[0]?.startsWith(`pt:`)}).reduce(function(e,t){var n=s_(t,2),r=n[0],i=n[1];return u_(a_(r.split(`:`))).slice(1)?.reduce(function(e,t,n,r){return!e[t]&&(e[t]=n===r.length-1?i:{}),e[t]},e),e},{})},$_attrsWithoutPT:function(){return Object.entries(this.$attrs||{}).filter(function(e){var t=s_(e,1)[0];return!(t!=null&&t.startsWith(`pt:`))}).reduce(function(e,t){var n=s_(t,2),r=n[0];return e[r]=n[1],e},{})}}},y_=J.extend({name:`badge`,style:`\n"
    "    .p-badge {\n"
    "        display: inline-flex;\n"
    "        border-radius: dt('badge.border.radius');\n"
    "        align-items: center;\n"
    "        justify-content: center;\n"
    "        padding: dt('badge.padding');\n"
    "        background: dt('badge.primary.background');\n"
    "        color: dt('badge.primary.color');\n"
    "        font-size: dt('badge.font.size');\n"
    "        font-weight: dt('badge.font.weight');\n"
    "        min-width: dt('badge.min.width');\n"
    "        height: dt('badge.height');\n"
    "    }\n"
    "\n"
    "    .p-badge-dot {\n"
    "        width: dt('badge.dot.size');\n"
    "        min-width: dt('badge.dot.size');\n"
    "        height: dt('badge.dot.size');\n"
    "        border-radius: 50%;\n"
    "        padding: 0;\n"
    "    }\n"
    "\n"
    "    .p-badge-circle {\n"
    "        padding: 0;\n"
    "        border-radius: 50%;\n"
    "    }\n"
    "\n"
    "    .p-badge-secondary {\n"
    "        background: dt('badge.secondary.background');\n"
    "        color: dt('badge.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-badge-success {\n"
    "        background: dt('badge.success.background');\n"
    "        color: dt('badge.success.color');\n"
    "    }\n"
    "\n"
    "    .p-badge-info {\n"
    "        background: dt('badge.info.background');\n"
    "        color: dt('badge.info.color');\n"
    "    }\n"
    "\n"
    "    .p-badge-warn {\n"
    "        background: dt('badge.warn.background');\n"
    "        color: dt('badge.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-badge-danger {\n"
    "        background: dt('badge.danger.background');\n"
    "        color: dt('badge.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-badge-contrast {\n"
    "        background: dt('badge.contrast.background');\n"
    "        color: dt('badge.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-badge-sm {\n"
    "        font-size: dt('badge.sm.font.size');\n"
    "        min-width: dt('badge.sm.min.width');\n"
    "        height: dt('badge.sm.height');\n"
    "    }\n"
    "\n"
    "    .p-badge-lg {\n"
    "        font-size: dt('badge.lg.font.size');\n"
    "        min-width: dt('badge.lg.min.width');\n"
    "        height: dt('badge.lg.height');\n"
    "    }\n"
    "\n"
    "    .p-badge-xl {\n"
    "        font-size: dt('badge.xl.font.size');\n"
    "        min-width: dt('badge.xl.min.width');\n"
    "        height: dt('badge.xl.height');\n"
    "    }\n"
    "`,classes:{root:function(e){var t=e.props,n=e.instance;return[`p-badge p-component`,{\"p-badge-circle\":q(t.value)&&String(t.value).length===1,\"p-badge-dot\":xl(t.value)&&!n.$slots.default,\"p-badge-sm\":t.size===`small`,\"p-badge-lg\":t.size===`large`,\"p-badge-xl\":t.size===`xlarge`,\"p-badge-info\":t.severity===`info`,\"p-badge-success\":t.severity===`success`,\"p-badge-warn\":t.severity===`warn`,\"p-badge-danger\":t.severity===`danger`,\"p-badge-secondary\":t.severity===`secondary`,\"p-badge-contrast\":t.severity===`contrast`}]}}}),b_={name:`BaseBadge`,extends:v_,props:{value:{type:[String,Number],default:null},severity:{type:String,default:null},size:{type:String,default:null}},style:y_,provide:function(){return{$pcBadge:this,$parentInstance:this}}};function x_(e){\"@babel/helpers - typeof\";return x_=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},x_(e)}function S_(e,t,n){return(t=C_(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function C_(e){var t=w_(e,`string`);return x_(t)==`symbol`?t:t+``}function w_(e,t){if(x_(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(x_(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var T_={name:`Badge`,extends:b_,inheritAttrs:!1,computed:{dataP:function(){return Kl(S_(S_({circle:this.value!=null&&String(this.value).length===1,empty:this.value==null&&!this.$slots.default},this.severity,this.severity),this.size,this.size))}}},E_=[`data-p`];T_.render=function(e,t,n,r,i,a){return L(),R(`span`,W({class:e.cx(`root`),\"data-p\":a.dataP},e.ptmi(`root`)),[F(e.$slots,`default`,{},function(){return[H(O(e.value),1)]})],16,E_)};function D_(e){\"@babel/helpers - typeof\";return D_=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},D_(e)}function O_(e,t){return N_(e)||M_(e,t)||A_(e,t)||k_()}function k_(){throw TypeError(`Invalid attempt to destructure non-iterable instance.\n"
    "In order to be iterable, non-array objects must have a [Symbol.iterator]() method.`)}function A_(e,t){if(e){if(typeof e==`string`)return j_(e,t);var n={}.toString.call(e).slice(8,-1);return n===`Object`&&e.constructor&&(n=e.constructor.name),n===`Map`||n===`Set`?Array.from(e):n===`Arguments`||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(n)?j_(e,t):void 0}}function j_(e,t){(t==null||t>e.length)&&(t=e.length);for(var n=0,r=Array(t);n<t;n++)r[n]=e[n];return r}function M_(e,t){var n=e==null?null:typeof Symbol<`u`&&e[Symbol.iterator]||e[`@@iterator`];if(n!=null){var r,i,a,o,s=[],c=!0,l=!1;try{if(a=(n=n.call(e)).next,t!==0)for(;!(c=(r=a.call(n)).done)&&(s.push(r.value),s.length!==t);c=!0);}catch(e){l=!0,i=e}finally{try{if(!c&&n.return!=null&&(o=n.return(),Object(o)!==o))return}finally{if(l)throw i}}return s}}function N_(e){if(Array.isArray(e))return e}function P_(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function Z(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?P_(Object(n),!0).forEach(function(t){F_(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):P_(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function F_(e,t,n){return(t=I_(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function I_(e){var t=L_(e,`string`);return D_(t)==`symbol`?t:t+``}function L_(e,t){if(D_(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(D_(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var R_=new WeakSet,Q={_getMeta:function(){return[Dl(arguments.length<=0?void 0:arguments[0])||arguments.length<=0?void 0:arguments[0],jl(Dl(arguments.length<=0?void 0:arguments[0])?arguments.length<=0?void 0:arguments[0]:arguments.length<=1?void 0:arguments[1])]},_getPrimeVue:function(e,t){var n,r;return(e==null||(n=e.instance)==null?void 0:n.$primevue)||(t==null||(r=t.ctx)==null||(r=r.appContext)==null||(r=r.config)==null||(r=r.globalProperties)==null?void 0:r.$primevue)},_getConfig:function(e,t){return Q._getPrimeVue(e,t)?.config},_getIsolation:function(e,t){return Q._getPrimeVue(e,t)?.isolation},_getOptionValue:Pl,_getPTValue:function(){var e,t=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},n=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},r=arguments.length>2&&arguments[2]!==void 0?arguments[2]:``,i=arguments.length>3&&arguments[3]!==void 0?arguments[3]:{},a=arguments.length>4&&arguments[4]!==void 0?arguments[4]:!0,o=function(){var e=Q._getOptionValue.apply(Q,arguments);return Ml(e)||Fl(e)?{class:e}:e},s=((e=t.binding)==null||(e=e.value)==null?void 0:e.ptOptions)||t.$primevueConfig?.ptOptions||{},c=s.mergeSections,l=c===void 0||c,u=s.mergeProps,d=u!==void 0&&u,f=a?Q._useDefaultPT(t,t.defaultPT(),o,r,i):void 0,p=Q._usePT(t,Q._getPT(n,t.$name),o,r,Z(Z({},i),{},{global:f||{}})),m=Q._getPTDatasets(t,r);return l||!l&&p?d?Q._mergeProps(t,d,f,p,m):Z(Z(Z({},f),p),m):Z(Z({},p),m)},_getPTDatasets:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,n=`data-pc-`;return Z(Z({},t===`root`&&F_({},`${n}name`,Nl(e.$name))),{},F_({},`${n}section`,Nl(t)))},_getPT:function(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,n=arguments.length>2?arguments[2]:void 0,r=function(e){var r=n?n(e):e,i=Nl(t);return r?.[i]??r};return e&&Object.hasOwn(e,`_usept`)?{_usept:e._usept,originalValue:r(e.originalValue),value:r(e.value)}:r(e)},_usePT:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=arguments.length>1?arguments[1]:void 0,n=arguments.length>2?arguments[2]:void 0,r=arguments.length>3?arguments[3]:void 0,i=arguments.length>4?arguments[4]:void 0,a=function(e){return n(e,r,i)};if(t&&Object.hasOwn(t,`_usept`)){var o=t._usept||e.$primevueConfig?.ptOptions||{},s=o.mergeSections,c=s===void 0||s,l=o.mergeProps,u=l!==void 0&&l,d=a(t.originalValue),f=a(t.value);return d===void 0&&f===void 0?void 0:Ml(f)?f:Ml(d)?d:c||!c&&f?u?Q._mergeProps(e,u,d,f):Z(Z({},d),f):f}return a(t)},_useDefaultPT:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=arguments.length>2?arguments[2]:void 0,r=arguments.length>3?arguments[3]:void 0,i=arguments.length>4?arguments[4]:void 0;return Q._usePT(e,t,n,r,i)},_loadStyles:function(){var e,t=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},n=arguments.length>1?arguments[1]:void 0,r=arguments.length>2?arguments[2]:void 0,i=Q._getConfig(n,r),a=t.$isolation,o={nonce:i==null||(e=i.csp)==null?void 0:e.nonce,isolation:a};Q._loadCoreStyles(t,o),Q._loadThemeStyles(t,o),Q._loadScopedThemeStyles(t,o),Q._removeThemeListeners(t),t.$loadStyles=function(){return Q._loadThemeStyles(t,o)},Q._themeChangeListener(t.$loadStyles,a)},_loadCoreStyles:function(){var e,t,n,r,i=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},a=arguments.length>1?arguments[1]:void 0;(e=i.$style)!=null&&e.name&&sf((a==null||(t=a.isolation)==null?void 0:t.base)||af,i.$style.name,function(){return[J.loadCSS(a),i.$style?.loadCSS(a)]}),(n=i.preflight)!=null&&n.call(i)&&sf((a==null||(r=a.isolation)==null?void 0:r.base)||af,`preflight`,function(){return J.loadPreflight(a)})},_loadThemeStyles:function(){var e,t=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},n=arguments.length>1?arguments[1]:void 0;if(!(t!=null&&t.isUnstyled())){var r=$g(n?.isolation);if((t==null||(e=t.theme)==null?void 0:e.call(t))!==`none`&&Q._loadThemeSheets(t,r,n),!r.isStyleNameLoaded(`layer-order`)){var i,a,o,s=Id((i=t.preflight)!=null&&i.call(t)?Fd:void 0,(a=t.$style)==null||(o=a.getLayerOrderThemeCSS)==null?void 0:o.call(a,r));J.load(s,Z({name:`layer-order`,first:!0,raw:!0},n)),r.setLoadedStyleName(`layer-order`)}}},_loadThemeSheets:function(e,t,n){var r;if(!t.isStyleNameLoaded(`common`)){var i,a,o=((i=e.$style)==null||(a=i.getCommonTheme)==null?void 0:a.call(i,void 0,t))||{},s=o.primitive,c=o.semantic,l=o.global,u=o.style;J.load(s?.css,Z({name:`primitive-variables`,raw:!0},n)),J.load(c?.css,Z({name:`semantic-variables`,raw:!0},n)),J.load(l?.css,Z({name:`global-variables`,raw:!0},n)),J.loadStyle(Z({name:`global-style`},n),u),t.setLoadedStyleName(`common`)}if(!t.isStyleNameLoaded(e.$style?.name)&&(r=e.$style)!=null&&r.name){var d,f,p,m,h=((d=e.$style)==null||(f=d.getDirectiveTheme)==null?void 0:f.call(d,void 0,t))||{},g=h.css,_=h.style;(p=e.$style)==null||p.load(g,Z({name:`${e.$style.name}-variables`,raw:!0},n)),(m=e.$style)==null||m.loadStyle(Z({name:`${e.$style.name}-style`},n),_),t.setLoadedStyleName(e.$style.name)}},_loadScopedThemeStyles:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},t=arguments.length>1?arguments[1]:void 0,n=e.preset();if(n&&e.$attrSelector){var r,i,a=(((r=e.$style)==null||(i=r.getPresetTheme)==null?void 0:i.call(r,n,`[data-pc-id~=\"${e.$attrSelector}\"]`,void 0,$g(t?.isolation)))||{}).css,o=`${e.$attrSelector}-${e.$style.name}`;e.scopedStyleEl=(e.$style?.load(a,Z({name:o,raw:!0},t))).el,e.scopedStyleName=o}},_themeChangeListener:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:function(){};e_(arguments.length>1?arguments[1]:void 0).on(`theme:change`,e)},_removeThemeListeners:function(){var e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{};e_(e.$isolation).off(`theme:change`,e.$loadStyles),e.$loadStyles=void 0},_hook:function(e,t,n,r,i,a){var o,s,c=`on${Ul(t)}`,l=Q._getConfig(r,i),u=n?.$instance,d=Q._usePT(u,Q._getPT(r==null||(o=r.value)==null?void 0:o.pt,e),Q._getOptionValue,`hooks.${c}`),f=Q._useDefaultPT(u,l==null||(s=l.pt)==null||(s=s.directives)==null?void 0:s[e],Q._getOptionValue,`hooks.${c}`),p={el:n,binding:r,vnode:i,prevVnode:a};d?.(u,p),f?.(u,p)},_mergeProps:function(){var e=arguments.length>1?arguments[1]:void 0,t=[...arguments].slice(2);return wl(e)?e.apply(void 0,t):W.apply(void 0,t)},_extend:function(e){var t=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},n=function(n,r,i,a,o){var s,c,l;r._$instances=r._$instances||{};var u=Q._getConfig(i,a),d=r._$instances[e]||{},f=xl(d)?Z(Z({},t),t?.methods):{};r._$instances[e]=Z(Z({},d),{},{$name:e,$host:r,$binding:i,$modifiers:i?.modifiers,$value:i?.value,$el:d.$el||r||void 0,$style:Z({classes:void 0,inlineStyles:void 0,load:function(){},loadCSS:function(){},loadStyle:function(){}},t?.style),$primevueConfig:u,$isolation:Q._getIsolation(i,a),$styleHost:Q._getIsolation(i,a)||Q._getPrimeVue(i,a)?.shadowRoot,$attrSelector:(s=r.$pd)==null||(s=s[e])==null?void 0:s.attrSelector,defaultPT:function(){return Q._getPT(u?.pt,void 0,function(t){var n;return t==null||(n=t.directives)==null?void 0:n[e]})},isUnstyled:function(){var t,n;return((t=r._$instances[e])==null||(t=t.$binding)==null||(t=t.value)==null?void 0:t.unstyled)===void 0?u?.unstyled:(n=r._$instances[e])==null||(n=n.$binding)==null||(n=n.value)==null?void 0:n.unstyled},theme:function(){var t;return(t=r._$instances[e])==null||(t=t.$primevueConfig)==null?void 0:t.theme},preflight:function(){var t,n;return!((t=r._$instances[e])!=null&&t.isUnstyled())&&((n=r._$instances[e])==null||(n=n.$primevueConfig)==null?void 0:n.preflight)===!0},preset:function(){var t;return(t=r._$instances[e])==null||(t=t.$binding)==null||(t=t.value)==null?void 0:t.dt},ptm:function(){var t,n=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,i=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};return Q._getPTValue(r._$instances[e],(t=r._$instances[e])==null||(t=t.$binding)==null||(t=t.value)==null?void 0:t.pt,n,Z({},i))},ptmo:function(){var t=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{},n=arguments.length>1&&arguments[1]!==void 0?arguments[1]:``,i=arguments.length>2&&arguments[2]!==void 0?arguments[2]:{};return Q._getPTValue(r._$instances[e],t,n,i,!1)},cx:function(){var t,n,i=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,a=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{};return(t=r._$instances[e])!=null&&t.isUnstyled()?void 0:r._$instances[e].pcn(Q._getOptionValue((n=r._$instances[e])==null||(n=n.$style)==null?void 0:n.classes,i,Z({},a)))},pcn:function(){var t=[...arguments];return Jg(t.length>1?t:t[0],Qg($g(r._$instances[e]?.$isolation)))},psel:function(t){return Yg(t,Qg($g(r._$instances[e]?.$isolation)))},sx:function(){var t,n=arguments.length>0&&arguments[0]!==void 0?arguments[0]:``,i=arguments.length>1&&arguments[1]!==void 0?arguments[1]:!0,a=arguments.length>2&&arguments[2]!==void 0?arguments[2]:{};return i?Q._getOptionValue((t=r._$instances[e])==null||(t=t.$style)==null?void 0:t.inlineStyles,n,Z({},a)):void 0}},f),r.$instance=r._$instances[e],(c=(l=r.$instance)[n])==null||c.call(l,r,i,a,o),r[`$${e}`]=r.$instance,Q._hook(e,n,r,i,a,o),r.$pd||={},r.$pd[e]=Z(Z({},r.$pd?.[e]),{},{name:e,instance:r._$instances[e]})},r=function(t){var n,r,i,a=t._$instances[e],o=a?.watch,s=function(e){var t,n=e.newValue,r=e.oldValue;return o==null||(t=o.config)==null?void 0:t.call(a,n,r)},c=function(e){var t,n=e.newValue,r=e.oldValue;return o==null||(t=o[`config.ripple`])==null?void 0:t.call(a,n,r)},l=a.$isolation?.events||Hf;a.$watchersCallback={config:s,\"config.ripple\":c},o==null||(n=o.config)==null||n.call(a,a?.$primevueConfig),l.on(`config:change`,s),o==null||(r=o[`config.ripple`])==null||r.call(a,a==null||(i=a.$primevueConfig)==null?void 0:i.ripple),l.on(`config:ripple:change`,c)},i=function(t){var n=t._$instances[e].$watchersCallback,r=t._$instances[e].$isolation?.events||Hf;n&&(r.off(`config:change`,n.config),r.off(`config:ripple:change`,n[`config.ripple`]),t._$instances[e].$watchersCallback=void 0)};return{created:function(t,r,i,a){t.$pd||={},t.$pd[e]={name:e,attrSelector:Qu(`pd`)},n(`created`,t,r,i,a)},beforeMount:function(t,i,a,o){Q._loadStyles(t.$pd[e]?.instance,i,a),n(`beforeMount`,t,i,a,o),r(t)},mounted:function(t,r,i,a){var o;R_.has(t)||(Q._loadStyles(t.$pd[e]?.instance,r,i),(o=t.$pd[e])==null||(o=o.instance)==null||(o=o.$styleHost)==null||o.attach(t.$pd[e],t),n(`mounted`,t,r,i,a))},beforeUpdate:function(e,t,r,i){n(`beforeUpdate`,e,t,r,i)},updated:function(t,r,i,a){R_.has(t)||(Q._loadStyles(t.$pd[e]?.instance,r,i),n(`updated`,t,r,i,a))},beforeUnmount:function(t,r,a,o){R_.add(t),i(t),Q._removeThemeListeners(t.$pd[e]?.instance),n(`beforeUnmount`,t,r,a,o)},unmounted:function(t,r,i,a){var o,s,c;(o=t.$pd[e])==null||(o=o.instance)==null||(o=o.scopedStyleEl)==null||(o=o.value)==null||o.remove();var l=(s=t.$pd[e])==null||(s=s.instance)==null?void 0:s.$styleHost;(c=t.$pd[e])!=null&&(c=c.instance)!=null&&c.scopedStyleName&&l?.drop(t.$pd[e].instance.scopedStyleName),l?.detach(t.$pd[e]),n(`unmounted`,t,r,i,a)}}},extend:function(){var e=O_(Q._getMeta.apply(Q,arguments),2),t=e[0],n=e[1];return Z({extend:function(){var e=O_(Q._getMeta.apply(Q,arguments),2),t=e[0],r=e[1];return Q.extend(t,Z(Z(Z({},n),n?.methods),r))}},Q._extend(t,n))}},z_=J.extend({name:`ripple-directive`,style:`\n"
    "    .p-ink {\n"
    "        display: block;\n"
    "        position: absolute;\n"
    "        background: dt('ripple.background');\n"
    "        border-radius: 100%;\n"
    "        transform: scale(0);\n"
    "        pointer-events: none;\n"
    "    }\n"
    "\n"
    "    .p-ink-active {\n"
    "        animation: ripple 0.4s linear;\n"
    "    }\n"
    "\n"
    "    @keyframes ripple {\n"
    "        100% {\n"
    "            opacity: 0;\n"
    "            transform: scale(2.5);\n"
    "        }\n"
    "    }\n"
    "`,classes:{root:`p-ink`}}),B_=Q.extend({style:z_});function V_(e){\"@babel/helpers - typeof\";return V_=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},V_(e)}function H_(e){return K_(e)||G_(e)||W_(e)||U_()}function U_(){throw TypeError(`Invalid attempt to spread non-iterable instance.\n"
    "In order to be iterable, non-array objects must have a [Symbol.iterator]() method.`)}function W_(e,t){if(e){if(typeof e==`string`)return q_(e,t);var n={}.toString.call(e).slice(8,-1);return n===`Object`&&e.constructor&&(n=e.constructor.name),n===`Map`||n===`Set`?Array.from(e):n===`Arguments`||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(n)?q_(e,t):void 0}}function G_(e){if(typeof Symbol<`u`&&e[Symbol.iterator]!=null||e[`@@iterator`]!=null)return Array.from(e)}function K_(e){if(Array.isArray(e))return q_(e)}function q_(e,t){(t==null||t>e.length)&&(t=e.length);for(var n=0,r=Array(t);n<t;n++)r[n]=e[n];return r}function J_(e,t,n){return(t=Y_(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function Y_(e){var t=X_(e,`string`);return V_(t)==`symbol`?t:t+``}function X_(e,t){if(V_(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(V_(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var Z_=B_.extend(`ripple`,{watch:{\"config.ripple\":function(e){e?(this.createRipple(this.$host),this.bindEvents(this.$host),this.$host.setAttribute(`data-pd-ripple`,!0),this.$host.style.overflow=`hidden`,this.$host.style.position=`relative`):(this.remove(this.$host),this.$host.removeAttribute(`data-pd-ripple`))}},unmounted:function(e){this.remove(e)},timeout:void 0,methods:{bindEvents:function(e){e.addEventListener(`mousedown`,this.onMouseDown.bind(this))},unbindEvents:function(e){e.removeEventListener(`mousedown`,this.onMouseDown.bind(this))},createRipple:function(e){var t=this.getInk(e);t||(t=Au(`span`,J_(J_({role:`presentation`,\"aria-hidden\":!0,\"data-p-ink\":!0,\"data-p-ink-active\":!1,class:!this.isUnstyled()&&this.cx(`root`),onAnimationEnd:this.onAnimationEnd.bind(this),\"data-pc-id\":this.$attrSelector},this.$attrSelector,``),`p-bind`,this.ptm(`root`))),e.appendChild(t),this.$el=t)},remove:function(e){var t=this.getInk(e);t&&(this.$host.style.overflow=``,this.$host.style.position=``,this.unbindEvents(e),t.removeEventListener(`animationend`,this.onAnimationEnd),t.remove())},onMouseDown:function(e){var t=this,n=e.currentTarget,r=this.getInk(n);if(r&&getComputedStyle(r,null).display!==`none`){if(!this.isUnstyled()&&ru(r,this.pcn(`p-ink-active`)),r.setAttribute(`data-p-ink-active`,`false`),!Bu(r)&&!Ku(r)){var i=Math.max(Cu(n),Uu(n));r.style.height=i+`px`,r.style.width=i+`px`}var a=Hu(n),o=e.pageX-a.left+document.body.scrollTop-Ku(r)/2,s=e.pageY-a.top+document.body.scrollLeft-Bu(r)/2;r.style.top=s+`px`,r.style.left=o+`px`,!this.isUnstyled()&&eu(r,this.pcn(`p-ink-active`)),r.setAttribute(`data-p-ink-active`,`true`),this.timeout=setTimeout(function(){r&&(!t.isUnstyled()&&ru(r,t.pcn(`p-ink-active`)),r.setAttribute(`data-p-ink-active`,`false`))},401)}},onAnimationEnd:function(e){this.timeout&&clearTimeout(this.timeout),!this.isUnstyled()&&ru(e.currentTarget,this.pcn(`p-ink-active`)),e.currentTarget.setAttribute(`data-p-ink-active`,`false`)},getInk:function(e){return e&&e.children?H_(e.children).find(function(e){return Lu(e,`data-pc-name`)===`ripple`}):void 0}}}),Q_=`\n"
    "    .p-button {\n"
    "        display: inline-flex;\n"
    "        cursor: pointer;\n"
    "        user-select: none;\n"
    "        align-items: center;\n"
    "        justify-content: center;\n"
    "        overflow: hidden;\n"
    "        position: relative;\n"
    "        color: dt('button.primary.color');\n"
    "        background: dt('button.primary.background');\n"
    "        border: 1px solid dt('button.primary.border.color');\n"
    "        padding: dt('button.padding.y') dt('button.padding.x');\n"
    "        font-size: dt('button.font.size');\n"
    "        font-weight: dt('button.label.font.weight');\n"
    "        transition:\n"
    "            background dt('button.transition.duration'),\n"
    "            color dt('button.transition.duration'),\n"
    "            border-color dt('button.transition.duration'),\n"
    "            outline-color dt('button.transition.duration'),\n"
    "            box-shadow dt('button.transition.duration');\n"
    "        border-radius: dt('button.border.radius');\n"
    "        outline-color: transparent;\n"
    "        gap: dt('button.gap');\n"
    "    }\n"
    "\n"
    "    .p-button:disabled {\n"
    "        cursor: default;\n"
    "    }\n"
    "\n"
    "    .p-button-icon-right {\n"
    "        order: 1;\n"
    "    }\n"
    "\n"
    "    .p-button-icon-right:dir(rtl) {\n"
    "        order: -1;\n"
    "    }\n"
    "\n"
    "    .p-button:not(.p-button-vertical) .p-button-icon:not(.p-button-icon-right):dir(rtl) {\n"
    "        order: 1;\n"
    "    }\n"
    "\n"
    "    .p-button-icon-bottom {\n"
    "        order: 2;\n"
    "    }\n"
    "\n"
    "    .p-button-icon-only {\n"
    "        width: dt('button.icon.only.width');\n"
    "        padding-inline-start: 0;\n"
    "        padding-inline-end: 0;\n"
    "        gap: 0;\n"
    "    }\n"
    "\n"
    "    .p-button-icon-only.p-button-rounded {\n"
    "        border-radius: 50%;\n"
    "        height: dt('button.icon.only.width');\n"
    "    }\n"
    "\n"
    "    .p-button-icon-only .p-button-label {\n"
    "        visibility: hidden;\n"
    "        width: 0;\n"
    "    }\n"
    "\n"
    "    .p-button-icon-only::after {\n"
    "        content: \"\\xA0\";\n"
    "        visibility: hidden;\n"
    "        width: 0;\n"
    "    }\n"
    "\n"
    "    .p-button-sm {\n"
    "        font-size: dt('button.sm.font.size');\n"
    "        padding: dt('button.sm.padding.y') dt('button.sm.padding.x');\n"
    "    }\n"
    "\n"
    "    .p-button-sm .p-button-icon {\n"
    "        font-size: dt('button.sm.font.size');\n"
    "    }\n"
    "\n"
    "    .p-button-sm.p-button-icon-only {\n"
    "        width: dt('button.sm.icon.only.width');\n"
    "    }\n"
    "\n"
    "    .p-button-sm.p-button-icon-only.p-button-rounded {\n"
    "        height: dt('button.sm.icon.only.width');\n"
    "    }\n"
    "\n"
    "    .p-button-lg {\n"
    "        font-size: dt('button.lg.font.size');\n"
    "        padding: dt('button.lg.padding.y') dt('button.lg.padding.x');\n"
    "    }\n"
    "\n"
    "    .p-button-lg .p-button-icon {\n"
    "        font-size: dt('button.lg.font.size');\n"
    "    }\n"
    "\n"
    "    .p-button-lg.p-button-icon-only {\n"
    "        width: dt('button.lg.icon.only.width');\n"
    "    }\n"
    "\n"
    "    .p-button-lg.p-button-icon-only.p-button-rounded {\n"
    "        height: dt('button.lg.icon.only.width');\n"
    "    }\n"
    "\n"
    "    .p-button-vertical {\n"
    "        flex-direction: column;\n"
    "    }\n"
    "\n"
    "    .p-button-label {\n"
    "        font-weight: dt('button.label.font.weight');\n"
    "    }\n"
    "\n"
    "    .p-button-fluid {\n"
    "        width: 100%;\n"
    "    }\n"
    "\n"
    "    .p-button-fluid.p-button-icon-only {\n"
    "        width: dt('button.icon.only.width');\n"
    "    }\n"
    "\n"
    "    .p-button:not(:disabled):hover {\n"
    "        background: dt('button.primary.hover.background');\n"
    "        border: 1px solid dt('button.primary.hover.border.color');\n"
    "        color: dt('button.primary.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button:not(:disabled):active {\n"
    "        background: dt('button.primary.active.background');\n"
    "        border: 1px solid dt('button.primary.active.border.color');\n"
    "        color: dt('button.primary.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button:focus-visible {\n"
    "        box-shadow: dt('button.primary.focus.ring.shadow');\n"
    "        outline: dt('button.focus.ring.width') dt('button.focus.ring.style') dt('button.primary.focus.ring.color');\n"
    "        outline-offset: dt('button.focus.ring.offset');\n"
    "    }\n"
    "\n"
    "    .p-button .p-badge {\n"
    "        min-width: dt('button.badge.size');\n"
    "        height: dt('button.badge.size');\n"
    "        line-height: dt('button.badge.size');\n"
    "    }\n"
    "\n"
    "    .p-button-raised {\n"
    "        box-shadow: dt('button.raised.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-rounded {\n"
    "        border-radius: dt('button.rounded.border.radius');\n"
    "    }\n"
    "\n"
    "    .p-button-secondary {\n"
    "        background: dt('button.secondary.background');\n"
    "        border: 1px solid dt('button.secondary.border.color');\n"
    "        color: dt('button.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-secondary:not(:disabled):hover {\n"
    "        background: dt('button.secondary.hover.background');\n"
    "        border: 1px solid dt('button.secondary.hover.border.color');\n"
    "        color: dt('button.secondary.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-secondary:not(:disabled):active {\n"
    "        background: dt('button.secondary.active.background');\n"
    "        border: 1px solid dt('button.secondary.active.border.color');\n"
    "        color: dt('button.secondary.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-secondary:focus-visible {\n"
    "        outline-color: dt('button.secondary.focus.ring.color');\n"
    "        box-shadow: dt('button.secondary.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-success {\n"
    "        background: dt('button.success.background');\n"
    "        border: 1px solid dt('button.success.border.color');\n"
    "        color: dt('button.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-success:not(:disabled):hover {\n"
    "        background: dt('button.success.hover.background');\n"
    "        border: 1px solid dt('button.success.hover.border.color');\n"
    "        color: dt('button.success.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-success:not(:disabled):active {\n"
    "        background: dt('button.success.active.background');\n"
    "        border: 1px solid dt('button.success.active.border.color');\n"
    "        color: dt('button.success.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-success:focus-visible {\n"
    "        outline-color: dt('button.success.focus.ring.color');\n"
    "        box-shadow: dt('button.success.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-info {\n"
    "        background: dt('button.info.background');\n"
    "        border: 1px solid dt('button.info.border.color');\n"
    "        color: dt('button.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-info:not(:disabled):hover {\n"
    "        background: dt('button.info.hover.background');\n"
    "        border: 1px solid dt('button.info.hover.border.color');\n"
    "        color: dt('button.info.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-info:not(:disabled):active {\n"
    "        background: dt('button.info.active.background');\n"
    "        border: 1px solid dt('button.info.active.border.color');\n"
    "        color: dt('button.info.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-info:focus-visible {\n"
    "        outline-color: dt('button.info.focus.ring.color');\n"
    "        box-shadow: dt('button.info.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-warn {\n"
    "        background: dt('button.warn.background');\n"
    "        border: 1px solid dt('button.warn.border.color');\n"
    "        color: dt('button.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-warn:not(:disabled):hover {\n"
    "        background: dt('button.warn.hover.background');\n"
    "        border: 1px solid dt('button.warn.hover.border.color');\n"
    "        color: dt('button.warn.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-warn:not(:disabled):active {\n"
    "        background: dt('button.warn.active.background');\n"
    "        border: 1px solid dt('button.warn.active.border.color');\n"
    "        color: dt('button.warn.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-warn:focus-visible {\n"
    "        outline-color: dt('button.warn.focus.ring.color');\n"
    "        box-shadow: dt('button.warn.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-help {\n"
    "        background: dt('button.help.background');\n"
    "        border: 1px solid dt('button.help.border.color');\n"
    "        color: dt('button.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-help:not(:disabled):hover {\n"
    "        background: dt('button.help.hover.background');\n"
    "        border: 1px solid dt('button.help.hover.border.color');\n"
    "        color: dt('button.help.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-help:not(:disabled):active {\n"
    "        background: dt('button.help.active.background');\n"
    "        border: 1px solid dt('button.help.active.border.color');\n"
    "        color: dt('button.help.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-help:focus-visible {\n"
    "        outline-color: dt('button.help.focus.ring.color');\n"
    "        box-shadow: dt('button.help.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-danger {\n"
    "        background: dt('button.danger.background');\n"
    "        border: 1px solid dt('button.danger.border.color');\n"
    "        color: dt('button.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-danger:not(:disabled):hover {\n"
    "        background: dt('button.danger.hover.background');\n"
    "        border: 1px solid dt('button.danger.hover.border.color');\n"
    "        color: dt('button.danger.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-danger:not(:disabled):active {\n"
    "        background: dt('button.danger.active.background');\n"
    "        border: 1px solid dt('button.danger.active.border.color');\n"
    "        color: dt('button.danger.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-danger:focus-visible {\n"
    "        outline-color: dt('button.danger.focus.ring.color');\n"
    "        box-shadow: dt('button.danger.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-contrast {\n"
    "        background: dt('button.contrast.background');\n"
    "        border: 1px solid dt('button.contrast.border.color');\n"
    "        color: dt('button.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-contrast:not(:disabled):hover {\n"
    "        background: dt('button.contrast.hover.background');\n"
    "        border: 1px solid dt('button.contrast.hover.border.color');\n"
    "        color: dt('button.contrast.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-contrast:not(:disabled):active {\n"
    "        background: dt('button.contrast.active.background');\n"
    "        border: 1px solid dt('button.contrast.active.border.color');\n"
    "        color: dt('button.contrast.active.color');\n"
    "    }\n"
    "\n"
    "    .p-button-contrast:focus-visible {\n"
    "        outline-color: dt('button.contrast.focus.ring.color');\n"
    "        box-shadow: dt('button.contrast.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined {\n"
    "        background: transparent;\n"
    "        border-color: dt('button.outlined.primary.border.color');\n"
    "        color: dt('button.outlined.primary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined:not(:disabled):hover {\n"
    "        background: dt('button.outlined.primary.hover.background');\n"
    "        border-color: dt('button.outlined.primary.border.color');\n"
    "        color: dt('button.outlined.primary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined:not(:disabled):active {\n"
    "        background: dt('button.outlined.primary.active.background');\n"
    "        border-color: dt('button.outlined.primary.border.color');\n"
    "        color: dt('button.outlined.primary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-secondary {\n"
    "        border-color: dt('button.outlined.secondary.border.color');\n"
    "        color: dt('button.outlined.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-secondary:not(:disabled):hover {\n"
    "        background: dt('button.outlined.secondary.hover.background');\n"
    "        border-color: dt('button.outlined.secondary.border.color');\n"
    "        color: dt('button.outlined.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-secondary:not(:disabled):active {\n"
    "        background: dt('button.outlined.secondary.active.background');\n"
    "        border-color: dt('button.outlined.secondary.border.color');\n"
    "        color: dt('button.outlined.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-success {\n"
    "        border-color: dt('button.outlined.success.border.color');\n"
    "        color: dt('button.outlined.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-success:not(:disabled):hover {\n"
    "        background: dt('button.outlined.success.hover.background');\n"
    "        border-color: dt('button.outlined.success.border.color');\n"
    "        color: dt('button.outlined.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-success:not(:disabled):active {\n"
    "        background: dt('button.outlined.success.active.background');\n"
    "        border-color: dt('button.outlined.success.border.color');\n"
    "        color: dt('button.outlined.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-info {\n"
    "        border-color: dt('button.outlined.info.border.color');\n"
    "        color: dt('button.outlined.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-info:not(:disabled):hover {\n"
    "        background: dt('button.outlined.info.hover.background');\n"
    "        border-color: dt('button.outlined.info.border.color');\n"
    "        color: dt('button.outlined.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-info:not(:disabled):active {\n"
    "        background: dt('button.outlined.info.active.background');\n"
    "        border-color: dt('button.outlined.info.border.color');\n"
    "        color: dt('button.outlined.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-warn {\n"
    "        border-color: dt('button.outlined.warn.border.color');\n"
    "        color: dt('button.outlined.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-warn:not(:disabled):hover {\n"
    "        background: dt('button.outlined.warn.hover.background');\n"
    "        border-color: dt('button.outlined.warn.border.color');\n"
    "        color: dt('button.outlined.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-warn:not(:disabled):active {\n"
    "        background: dt('button.outlined.warn.active.background');\n"
    "        border-color: dt('button.outlined.warn.border.color');\n"
    "        color: dt('button.outlined.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-help {\n"
    "        border-color: dt('button.outlined.help.border.color');\n"
    "        color: dt('button.outlined.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-help:not(:disabled):hover {\n"
    "        background: dt('button.outlined.help.hover.background');\n"
    "        border-color: dt('button.outlined.help.border.color');\n"
    "        color: dt('button.outlined.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-help:not(:disabled):active {\n"
    "        background: dt('button.outlined.help.active.background');\n"
    "        border-color: dt('button.outlined.help.border.color');\n"
    "        color: dt('button.outlined.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-danger {\n"
    "        border-color: dt('button.outlined.danger.border.color');\n"
    "        color: dt('button.outlined.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-danger:not(:disabled):hover {\n"
    "        background: dt('button.outlined.danger.hover.background');\n"
    "        border-color: dt('button.outlined.danger.border.color');\n"
    "        color: dt('button.outlined.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-danger:not(:disabled):active {\n"
    "        background: dt('button.outlined.danger.active.background');\n"
    "        border-color: dt('button.outlined.danger.border.color');\n"
    "        color: dt('button.outlined.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-contrast {\n"
    "        border-color: dt('button.outlined.contrast.border.color');\n"
    "        color: dt('button.outlined.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-contrast:not(:disabled):hover {\n"
    "        background: dt('button.outlined.contrast.hover.background');\n"
    "        border-color: dt('button.outlined.contrast.border.color');\n"
    "        color: dt('button.outlined.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-contrast:not(:disabled):active {\n"
    "        background: dt('button.outlined.contrast.active.background');\n"
    "        border-color: dt('button.outlined.contrast.border.color');\n"
    "        color: dt('button.outlined.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-plain {\n"
    "        border-color: dt('button.outlined.plain.border.color');\n"
    "        color: dt('button.outlined.plain.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-plain:not(:disabled):hover {\n"
    "        background: dt('button.outlined.plain.hover.background');\n"
    "        border-color: dt('button.outlined.plain.border.color');\n"
    "        color: dt('button.outlined.plain.color');\n"
    "    }\n"
    "\n"
    "    .p-button-outlined.p-button-plain:not(:disabled):active {\n"
    "        background: dt('button.outlined.plain.active.background');\n"
    "        border-color: dt('button.outlined.plain.border.color');\n"
    "        color: dt('button.outlined.plain.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.primary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text:not(:disabled):hover {\n"
    "        background: dt('button.text.primary.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.primary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text:not(:disabled):active {\n"
    "        background: dt('button.text.primary.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.primary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-secondary {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-secondary:not(:disabled):hover {\n"
    "        background: dt('button.text.secondary.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-secondary:not(:disabled):active {\n"
    "        background: dt('button.text.secondary.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.secondary.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-success {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-success:not(:disabled):hover {\n"
    "        background: dt('button.text.success.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-success:not(:disabled):active {\n"
    "        background: dt('button.text.success.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.success.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-info {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-info:not(:disabled):hover {\n"
    "        background: dt('button.text.info.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-info:not(:disabled):active {\n"
    "        background: dt('button.text.info.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.info.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-warn {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-warn:not(:disabled):hover {\n"
    "        background: dt('button.text.warn.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-warn:not(:disabled):active {\n"
    "        background: dt('button.text.warn.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.warn.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-help {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-help:not(:disabled):hover {\n"
    "        background: dt('button.text.help.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-help:not(:disabled):active {\n"
    "        background: dt('button.text.help.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.help.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-danger {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-danger:not(:disabled):hover {\n"
    "        background: dt('button.text.danger.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-danger:not(:disabled):active {\n"
    "        background: dt('button.text.danger.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.danger.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-contrast {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-contrast:not(:disabled):hover {\n"
    "        background: dt('button.text.contrast.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-contrast:not(:disabled):active {\n"
    "        background: dt('button.text.contrast.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.contrast.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-plain {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.plain.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-plain:not(:disabled):hover {\n"
    "        background: dt('button.text.plain.hover.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.plain.color');\n"
    "    }\n"
    "\n"
    "    .p-button-text.p-button-plain:not(:disabled):active {\n"
    "        background: dt('button.text.plain.active.background');\n"
    "        border-color: transparent;\n"
    "        color: dt('button.text.plain.color');\n"
    "    }\n"
    "\n"
    "    .p-button-link {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.link.color');\n"
    "    }\n"
    "\n"
    "    .p-button-link:not(:disabled):hover {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.link.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-button-link:not(:disabled):hover .p-button-label {\n"
    "        text-decoration: underline;\n"
    "    }\n"
    "\n"
    "    .p-button-link:not(:disabled):active {\n"
    "        background: transparent;\n"
    "        border-color: transparent;\n"
    "        color: dt('button.link.active.color');\n"
    "    }\n"
    "`;function $_(e){\"@babel/helpers - typeof\";return $_=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},$_(e)}function e1(e,t,n){return(t=t1(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function t1(e){var t=n1(e,`string`);return $_(t)==`symbol`?t:t+``}function n1(e,t){if($_(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if($_(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var r1=J.extend({name:`button`,style:Q_,classes:{root:function(e){var t=e.instance,n=e.props;return[`p-button p-component`,e1(e1(e1(e1(e1(e1(e1(e1({\"p-button-icon-only\":n.iconOnly||t.hasIcon&&!n.label&&!n.badge,\"p-button-vertical\":(n.iconPos===`top`||n.iconPos===`bottom`)&&n.label,\"p-button-loading\":n.loading,\"p-button-link\":n.link||n.variant===`link`},`p-button-${n.severity}`,n.severity),`p-button-raised`,n.raised),`p-button-rounded`,n.rounded),`p-button-text`,n.text||n.variant===`text`),`p-button-outlined`,n.outlined||n.variant===`outlined`),`p-button-sm`,n.size===`small`),`p-button-lg`,n.size===`large`),`p-button-fluid`,t.hasFluid)]},loadingIcon:`p-button-loading-icon`,icon:function(e){var t=e.props;return[`p-button-icon`,e1({},`p-button-icon-${t.iconPos}`,t.label)]},label:`p-button-label`}}),i1={name:`BaseButton`,extends:v_,props:{label:{type:String,default:null},icon:{type:String,default:null},iconPos:{type:String,default:`left`},iconClass:{type:[String,Object],default:null},badge:{type:String,default:null},badgeClass:{type:[String,Object],default:null},badgeSeverity:{type:String,default:`secondary`},loading:{type:Boolean,default:!1},loadingIcon:{type:String,default:void 0},iconOnly:{type:Boolean,default:!1},as:{type:[String,Object],default:`BUTTON`},asChild:{type:Boolean,default:!1},link:{type:Boolean,default:!1},severity:{type:String,default:null},raised:{type:Boolean,default:!1},rounded:{type:Boolean,default:!1},text:{type:Boolean,default:!1},outlined:{type:Boolean,default:!1},size:{type:String,default:null},variant:{type:String,default:null},fluid:{type:Boolean,default:null}},style:r1,provide:function(){return{$pcButton:this,$parentInstance:this}}};function a1(e){\"@babel/helpers - typeof\";return a1=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},a1(e)}function o1(e,t,n){return(t=s1(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function s1(e){var t=c1(e,`string`);return a1(t)==`symbol`?t:t+``}function c1(e,t){if(a1(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(a1(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var l1={name:`Button`,extends:i1,inheritAttrs:!1,inject:{$pcFluid:{default:null}},methods:{getPTOptions:function(e){return(e===`root`?this.ptmi:this.ptm)(e,{context:{disabled:this.disabled}})}},computed:{disabled:function(){return this.$attrs.disabled||this.$attrs.disabled===``||this.loading},defaultAriaLabel:function(){return this.label?this.label+(this.badge?` `+this.badge:``):this.$attrs.ariaLabel},hasIcon:function(){return this.icon||this.$slots.icon},attrs:function(){return W(this.asAttrs,this.a11yAttrs,this.getPTOptions(`root`))},asAttrs:function(){return this.as===`BUTTON`?{type:`button`,disabled:this.disabled}:void 0},a11yAttrs:function(){return{\"aria-label\":this.defaultAriaLabel,\"data-pc-name\":`button`,\"data-p-disabled\":this.disabled,\"data-p-severity\":this.severity}},hasFluid:function(){return xl(this.fluid)?!!this.$pcFluid:this.fluid},dataP:function(){return Kl(o1(o1(o1(o1(o1(o1(o1(o1(o1(o1({},this.size,this.size),`icon-only`,this.iconOnly||this.hasIcon&&!this.label&&!this.badge),`loading`,this.loading),`fluid`,this.hasFluid),`rounded`,this.rounded),`raised`,this.raised),`outlined`,this.outlined||this.variant===`outlined`),`text`,this.text||this.variant===`text`),`link`,this.link||this.variant===`link`),`vertical`,(this.iconPos===`top`||this.iconPos===`bottom`)&&this.label))},dataIconP:function(){return Kl(o1(o1({},this.iconPos,this.iconPos),this.size,this.size))},dataLabelP:function(){return Kl(o1(o1({},this.size,this.size),`icon-only`,this.iconOnly||this.hasIcon&&!this.label&&!this.badge))}},components:{Spinner:Kg,Badge:T_},directives:{ripple:Z_}},u1=[`data-p`],d1=[`data-p`];l1.render=function(e,t,n,r,i,a){var o=ri(`Spinner`),s=ri(`Badge`),c=oi(`ripple`);return e.asChild?F(e.$slots,`default`,{class:ve(e.cx(`root`)),a11yAttrs:a.a11yAttrs},void 0,void 0,1):Wn((L(),z(ai(e.as),W({key:0,class:e.cx(`root`),\"data-p\":a.dataP},a.attrs),{default:N(function(){return[F(e.$slots,`default`,{},function(){return[e.loading?F(e.$slots,`loadingicon`,W({class:[e.cx(`loadingIcon`),e.cx(`icon`)]},e.ptm(`loadingIcon`)),function(){return[e.loadingIcon?(L(),R(`span`,W({key:0,class:[e.cx(`loadingIcon`),e.cx(`icon`),e.loadingIcon]},e.ptm(`loadingIcon`)),null,16)):(L(),z(o,W({key:1,class:[e.cx(`loadingIcon`),e.cx(`icon`)],spin:``},e.ptm(`loadingIcon`)),null,16,[`class`]))]},void 0,0):F(e.$slots,`icon`,W({class:[e.cx(`icon`)]},e.ptm(`icon`)),function(){return[e.icon?(L(),R(`span`,W({key:0,class:[e.cx(`icon`),e.icon,e.iconClass],\"data-p\":a.dataIconP},e.ptm(`icon`)),null,16,u1)):U(``,!0)]},void 0,1),e.label?(L(),R(`span`,W({key:2,class:e.cx(`label`)},e.ptm(`label`),{\"data-p\":a.dataLabelP}),O(e.label),17,d1)):U(``,!0),e.badge?(L(),z(s,{key:3,value:e.badge,class:ve(e.badgeClass),severity:e.badgeSeverity,unstyled:e.unstyled,pt:e.ptm(`pcBadge`)},null,8,[`value`,`class`,`severity`,`unstyled`,`pt`])):U(``,!0)]})]}),_:3},16,[`class`,`data-p`])),[[c]])};var f1={name:`times`,meta:{tags:[`times`,`close`,`cancel`,`delete`,`remove`]},svg:{xmlns:`http://www.w3.org/2000/svg`,width:20,height:20,viewBox:`0 0 20 20`,fill:`none`},nodes:[[`path`,{d:`M14.4199 4.51962C14.7128 4.22696 15.1876 4.22685 15.4805 4.51962C15.7731 4.81246 15.7731 5.28732 15.4805 5.58016L11.0606 10L15.4805 14.4199C15.773 14.7129 15.7732 15.1877 15.4805 15.4805C15.1877 15.7732 14.7128 15.773 14.4199 15.4805L10 11.0606L5.58014 15.4805C5.2873 15.7731 4.81245 15.7731 4.5196 15.4805C4.22682 15.1876 4.22692 14.7128 4.5196 14.4199L8.93949 10L4.5196 5.58016C4.22676 5.28727 4.22673 4.8125 4.5196 4.51962C4.81248 4.22677 5.28726 4.22678 5.58014 4.51962L10 8.93951L14.4199 4.51962Z`,fill:`currentColor`,key:`ow8ecl`}]]},p1=P({name:`Times`,inheritAttrs:!1,__name:`times`,setup(e){let{Icon:t}=Gg(f1);return(e,n)=>(L(),z(M(t),ye(Wa(e.$attrs)),null,16))}}),m1={name:`window-maximize`,meta:{tags:[`window-maximize`,`enlarge`,`full-screen`,`expand`,`increase`]},svg:{xmlns:`http://www.w3.org/2000/svg`,width:20,height:20,viewBox:`0 0 20 20`,fill:`none`},nodes:[[`path`,{d:`M6 12.25C6.9665 12.25 7.75 13.0335 7.75 14V17C7.75 17.9665 6.9665 18.75 6 18.75H3C2.0335 18.75 1.25 17.9665 1.25 17V14C1.25 13.0335 2.0335 12.25 3 12.25H6ZM16 1.25C17.5142 1.25 18.75 2.48579 18.75 4V16C18.75 17.5142 17.5142 18.75 16 18.75H10C9.58579 18.75 9.25 18.4142 9.25 18C9.25 17.5858 9.58579 17.25 10 17.25H16C16.6858 17.25 17.25 16.6858 17.25 16V4C17.25 3.31421 16.6858 2.75 16 2.75H4C3.31421 2.75 2.75 3.31421 2.75 4V10C2.75 10.4142 2.41421 10.75 2 10.75C1.58579 10.75 1.25 10.4142 1.25 10V4C1.25 2.48579 2.48579 1.25 4 1.25H16ZM3 13.75C2.86193 13.75 2.75 13.8619 2.75 14V17C2.75 17.1381 2.86193 17.25 3 17.25H6C6.13807 17.25 6.25 17.1381 6.25 17V14C6.25 13.8619 6.13807 13.75 6 13.75H3ZM14 5.25C14.045 5.25 14.089 5.25413 14.1318 5.26172C14.1374 5.2627 14.1429 5.26354 14.1484 5.26465C14.1618 5.26733 14.1744 5.27298 14.1875 5.27637C14.2207 5.28495 14.2541 5.29344 14.2861 5.30664C14.3153 5.31868 14.342 5.33512 14.3691 5.35059C14.4263 5.3831 14.4816 5.421 14.5303 5.46973C14.5787 5.51812 14.616 5.5732 14.6484 5.62988C14.664 5.65703 14.6803 5.68375 14.6924 5.71289C14.7131 5.76289 14.7279 5.81459 14.7373 5.86719C14.745 5.91035 14.75 5.95462 14.75 6V10C14.75 10.4142 14.4142 10.75 14 10.75C13.5858 10.75 13.25 10.4142 13.25 10V7.81055L10.0303 11.0303C9.73738 11.3232 9.26262 11.3232 8.96973 11.0303C8.67683 10.7374 8.67683 10.2626 8.96973 9.96973L12.1895 6.75H10C9.58579 6.75 9.25 6.41421 9.25 6C9.25 5.58579 9.58579 5.25 10 5.25H14Z`,fill:`currentColor`,key:`zaqlif`}]]},h1=P({name:`WindowMaximize`,inheritAttrs:!1,__name:`window-maximize`,setup(e){let{Icon:t}=Gg(m1);return(e,n)=>(L(),z(M(t),ye(Wa(e.$attrs)),null,16))}}),g1={name:`window-minimize`,meta:{tags:[`window-minimize`,`shrink`,`small-screen`,`collapse`,`decrease-size`]},svg:{xmlns:`http://www.w3.org/2000/svg`,width:20,height:20,viewBox:`0 0 20 20`,fill:`none`},nodes:[[`path`,{d:`M6 12.25C6.9665 12.25 7.75 13.0335 7.75 14V17C7.75 17.9665 6.9665 18.75 6 18.75H3C2.0335 18.75 1.25 17.9665 1.25 17V14C1.25 13.0335 2.0335 12.25 3 12.25H6ZM16 1.25C17.5142 1.25 18.75 2.48579 18.75 4V16C18.75 17.5142 17.5142 18.75 16 18.75H10C9.58579 18.75 9.25 18.4142 9.25 18C9.25 17.5858 9.58579 17.25 10 17.25H16C16.6858 17.25 17.25 16.6858 17.25 16V4C17.25 3.31421 16.6858 2.75 16 2.75H4C3.31421 2.75 2.75 3.31421 2.75 4V10C2.75 10.4142 2.41421 10.75 2 10.75C1.58579 10.75 1.25 10.4142 1.25 10V4C1.25 2.48579 2.48579 1.25 4 1.25H16ZM3 13.75C2.86193 13.75 2.75 13.8619 2.75 14V17C2.75 17.1381 2.86193 17.25 3 17.25H6C6.13807 17.25 6.25 17.1381 6.25 17V14C6.25 13.8619 6.13807 13.75 6 13.75H3ZM13.4697 5.46973C13.7626 5.17683 14.2374 5.17683 14.5303 5.46973C14.8232 5.76262 14.8232 6.23738 14.5303 6.53027L11.3105 9.75H13.5C13.9142 9.75 14.25 10.0858 14.25 10.5C14.25 10.9142 13.9142 11.25 13.5 11.25H9.5C9.45462 11.25 9.41035 11.245 9.36719 11.2373C9.36165 11.2363 9.3561 11.2355 9.35059 11.2344C9.3372 11.2317 9.32464 11.2261 9.31152 11.2227C9.27828 11.214 9.24492 11.2057 9.21289 11.1924C9.18375 11.1803 9.15703 11.164 9.12988 11.1484C9.0732 11.116 9.01812 11.0787 8.96973 11.0303C8.921 10.9816 8.8831 10.9263 8.85059 10.8691C8.83512 10.842 8.81868 10.8153 8.80664 10.7861C8.78603 10.7361 8.77106 10.6844 8.76172 10.6318C8.75413 10.589 8.75 10.545 8.75 10.5V6.5C8.75 6.08579 9.08579 5.75 9.5 5.75C9.91421 5.75 10.25 6.08579 10.25 6.5V8.68945L13.4697 5.46973Z`,fill:`currentColor`,key:`2tiixc`}]]},_1=P({name:`WindowMinimize`,inheritAttrs:!1,__name:`window-minimize`,setup(e){let{Icon:t}=Gg(g1);return(e,n)=>(L(),z(M(t),ye(Wa(e.$attrs)),null,16))}}),v1=J.extend({name:`focustrap-directive`}),y1=Q.extend({style:v1});function b1(e){\"@babel/helpers - typeof\";return b1=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},b1(e)}function x1(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function S1(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?x1(Object(n),!0).forEach(function(t){C1(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):x1(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function C1(e,t,n){return(t=w1(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function w1(e){var t=T1(e,`string`);return b1(t)==`symbol`?t:t+``}function T1(e,t){if(b1(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(b1(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var E1=y1.extend(`focustrap`,{mounted:function(e,t){(t.value||{}).disabled||(this.createHiddenFocusableElements(e,t),this.bind(e,t),this.autoElementFocus(e,t)),e.setAttribute(`data-pd-focustrap`,!0),this.$el=e},updated:function(e,t){(t.value||{}).disabled&&this.unbind(e)},unmounted:function(e){this.unbind(e)},methods:{getComputedSelector:function(e){return`:not(${this.psel(`.p-hidden-focusable`)}):not([data-p-hidden-focusable=\"true\"])${e??``}`},bind:function(e,t){var n=this,r=t.value||{},i=r.onFocusIn,a=r.onFocusOut;e.$_pfocustrap_mutationobserver=new MutationObserver(function(t){t.forEach(function(t){if(t.type===`childList`&&!e.contains(Fu(e))){var r=function(t){var i=Ju(t)?Ju(t,n.getComputedSelector(e.$_pfocustrap_focusableselector))?t:zu(e,n.getComputedSelector(e.$_pfocustrap_focusableselector)):zu(t);return q(i)?i:t.nextSibling&&r(t.nextSibling)};Iu(r(t.nextSibling))}})}),e.$_pfocustrap_mutationobserver.disconnect(),e.$_pfocustrap_mutationobserver.observe(e,{childList:!0}),e.$_pfocustrap_focusinlistener=function(e){return i&&i(e)},e.$_pfocustrap_focusoutlistener=function(e){return a&&a(e)},e.addEventListener(`focusin`,e.$_pfocustrap_focusinlistener),e.addEventListener(`focusout`,e.$_pfocustrap_focusoutlistener)},unbind:function(e){e.$_pfocustrap_mutationobserver&&e.$_pfocustrap_mutationobserver.disconnect(),e.$_pfocustrap_focusinlistener&&e.removeEventListener(`focusin`,e.$_pfocustrap_focusinlistener)&&(e.$_pfocustrap_focusinlistener=null),e.$_pfocustrap_focusoutlistener&&e.removeEventListener(`focusout`,e.$_pfocustrap_focusoutlistener)&&(e.$_pfocustrap_focusoutlistener=null)},autoFocus:function(e){this.autoElementFocus(this.$el,{value:S1(S1({},e),{},{autoFocus:!0})})},autoElementFocus:function(e,t){var n=t.value||{},r=n.autoFocusSelector,i=r===void 0?``:r,a=n.firstFocusableSelector,o=a===void 0?``:a,s=n.autoFocus,c=s!==void 0&&s,l=zu(e,`[autofocus]${this.getComputedSelector(i)}`);c&&!l&&(l=zu(e,this.getComputedSelector(o))),Iu(l)},onFirstHiddenElementFocus:function(e){var t,n=e.currentTarget,r=e.relatedTarget;Iu(r===n.$_pfocustrap_lasthiddenfocusableelement||!((t=this.$el)!=null&&t.contains(r))?zu(n.parentElement,this.getComputedSelector(n.$_pfocustrap_focusableselector)):n.$_pfocustrap_lasthiddenfocusableelement)},onLastHiddenElementFocus:function(e){var t,n=e.currentTarget,r=e.relatedTarget;Iu(r===n.$_pfocustrap_firsthiddenfocusableelement||!((t=this.$el)!=null&&t.contains(r))?Vu(n.parentElement,this.getComputedSelector(n.$_pfocustrap_focusableselector)):n.$_pfocustrap_firsthiddenfocusableelement)},createHiddenFocusableElements:function(e,t){var n=this,r=t.value||{},i=r.tabIndex,a=i===void 0?0:i,o=r.firstFocusableSelector,s=o===void 0?``:o,c=r.lastFocusableSelector,l=c===void 0?``:c,u=function(e){return Au(`span`,{class:n.pcn(`p-hidden-accessible p-hidden-focusable`),tabIndex:a,role:`presentation`,\"aria-hidden\":!0,\"data-p-hidden-accessible\":!0,\"data-p-hidden-focusable\":!0,onFocus:e?.bind(n)})},d=u(this.onFirstHiddenElementFocus),f=u(this.onLastHiddenElementFocus);d.$_pfocustrap_lasthiddenfocusableelement=f,d.$_pfocustrap_focusableselector=s,d.setAttribute(`data-pc-section`,`firstfocusableelement`),f.$_pfocustrap_firsthiddenfocusableelement=d,f.$_pfocustrap_focusableselector=l,f.setAttribute(`data-pc-section`,`lastfocusableelement`),e.prepend(d),e.append(f)}}}),D1={name:`Portal`,props:{appendTo:{type:[String,Object],default:`body`},disabled:{type:Boolean,default:!1}},data:function(){return{mounted:!1}},watch:{appendTo:function(){var e;(e=this.tracker)==null||e.retarget(),this.attachRoot()},disabled:function(){this.attachRoot()}},created:function(){var e,t=this;this.tracker=(e=this.$primevue)==null||(e=e.isolation)==null?void 0:e.portal(function(){return t.target}),this.content=function(){return t.tracker.content(t.$slots)}},mounted:function(){this.mounted=qu(),this.attachRoot()},beforeUnmount:function(){var e;(e=this.$primevue)==null||(e=e.shadowRoot)==null||e.detach(this)},unmounted:function(){var e;(e=this.tracker)==null||e.dispose()},methods:{attachRoot:function(){var e;this.mounted&&!this.tracker&&((e=this.$primevue)==null||(e=e.shadowRoot)==null||e.attach(this,this.inline?null:this.target))}},computed:{inline:function(){return this.disabled||this.appendTo===`self`},target:function(){return typeof this.appendTo==`string`?document.querySelector(this.appendTo):this.appendTo}}};D1.render=function(e,t,n,r,i,a){return a.inline?F(e.$slots,`default`,{},void 0,void 0,0):i.mounted?(L(),z(pr,{key:1,to:n.appendTo},[e.tracker?(L(),z(ai(e.content),{key:0})):F(e.$slots,`default`,{},void 0,void 0,1)],8,[`to`])):U(``,!0)};var O1=function(e){return{variableName:Wd(`scrollbar.width`).name,className:Jg(`p-overflow-hidden`,Qg($g(e)))}},k1=new WeakMap;function A1(e){var t=O1(e);nu(t),e&&!k1.has(e)&&typeof document<`u`&&(e.set(`body-scroll-lock`,`body.${t.className}{overflow:hidden;padding-right:var(${t.variableName})}`),k1.set(e,e.retain(document)))}function j1(e){iu(O1(e)),e&&k1.has(e)&&(e.delete(`body-scroll-lock`),k1.get(e)(),k1.delete(e))}var M1=J.extend({name:`dialog`,style:`\n"
    "    .p-dialog {\n"
    "        max-height: 90%;\n"
    "        transform: scale(1);\n"
    "        border-radius: dt('dialog.border.radius');\n"
    "        box-shadow: dt('dialog.shadow');\n"
    "        background: dt('dialog.background');\n"
    "        border: 1px solid dt('dialog.border.color');\n"
    "        color: dt('dialog.color');\n"
    "        will-change: transform;\n"
    "    }\n"
    "\n"
    "    .p-dialog-content {\n"
    "        overflow-y: auto;\n"
    "        padding: dt('dialog.content.padding');\n"
    "        flex-grow: 1;\n"
    "    }\n"
    "\n"
    "    .p-dialog-header {\n"
    "        display: flex;\n"
    "        align-items: center;\n"
    "        justify-content: space-between;\n"
    "        flex-shrink: 0;\n"
    "        padding: dt('dialog.header.padding');\n"
    "    }\n"
    "\n"
    "    .p-dialog-title {\n"
    "        font-weight: dt('dialog.title.font.weight');\n"
    "        font-size: dt('dialog.title.font.size');\n"
    "    }\n"
    "\n"
    "    .p-dialog-footer {\n"
    "        flex-shrink: 0;\n"
    "        padding: dt('dialog.footer.padding');\n"
    "        display: flex;\n"
    "        justify-content: flex-end;\n"
    "        gap: dt('dialog.footer.gap');\n"
    "    }\n"
    "\n"
    "    .p-dialog-header-actions {\n"
    "        display: flex;\n"
    "        align-items: center;\n"
    "        gap: dt('dialog.header.gap');\n"
    "    }\n"
    "\n"
    "    .p-dialog-top .p-dialog,\n"
    "    .p-dialog-bottom .p-dialog,\n"
    "    .p-dialog-left .p-dialog,\n"
    "    .p-dialog-right .p-dialog,\n"
    "    .p-dialog-topleft .p-dialog,\n"
    "    .p-dialog-topright .p-dialog,\n"
    "    .p-dialog-bottomleft .p-dialog,\n"
    "    .p-dialog-bottomright .p-dialog {\n"
    "        margin: 1rem;\n"
    "    }\n"
    "\n"
    "    .p-dialog-maximized {\n"
    "        width: 100vw !important;\n"
    "        height: 100vh !important;\n"
    "        top: 0px !important;\n"
    "        left: 0px !important;\n"
    "        max-height: 100%;\n"
    "        height: 100%;\n"
    "        border-radius: 0;\n"
    "    }\n"
    "\n"
    "    .p-dialog .p-resizable-handle {\n"
    "        position: absolute;\n"
    "        font-size: 0.1px;\n"
    "        display: block;\n"
    "        cursor: se-resize;\n"
    "        width: 12px;\n"
    "        height: 12px;\n"
    "        right: 1px;\n"
    "        bottom: 1px;\n"
    "    }\n"
    "\n"
    "    .p-dialog-enter-active {\n"
    "        animation: p-animate-dialog-enter 300ms cubic-bezier(.19,1,.22,1);\n"
    "    }\n"
    "\n"
    "    .p-dialog-leave-active {\n"
    "        animation: p-animate-dialog-leave 300ms cubic-bezier(.19,1,.22,1);\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-dialog-enter {\n"
    "        from {\n"
    "            opacity: 0;\n"
    "            transform: scale(0.93);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-dialog-leave {\n"
    "        to {\n"
    "            opacity: 0;\n"
    "            transform: scale(0.93);\n"
    "        }\n"
    "    }\n"
    "`,classes:{mask:function(e){var t=e.props,n=[`left`,`right`,`top`,`topleft`,`topright`,`bottom`,`bottomleft`,`bottomright`].find(function(e){return e===t.position});return[`p-dialog-mask`,{\"p-overlay-mask p-overlay-mask-enter-active\":t.modal},n?`p-dialog-${n}`:``]},root:function(e){var t=e.props,n=e.instance;return[`p-dialog p-component`,{\"p-dialog-maximized\":t.maximizable&&n.maximized}]},header:`p-dialog-header`,title:`p-dialog-title`,headerActions:`p-dialog-header-actions`,pcMaximizeButton:`p-dialog-maximize-button`,pcCloseButton:`p-dialog-close-button`,content:`p-dialog-content`,footer:`p-dialog-footer`},inlineStyles:{mask:function(e){var t=e.position,n=e.modal;return{position:`fixed`,height:`100%`,width:`100%`,left:0,top:0,display:`flex`,justifyContent:t===`left`||t===`topleft`||t===`bottomleft`?`flex-start`:t===`right`||t===`topright`||t===`bottomright`?`flex-end`:`center`,alignItems:t===`top`||t===`topleft`||t===`topright`?`flex-start`:t===`bottom`||t===`bottomleft`||t===`bottomright`?`flex-end`:`center`,pointerEvents:n?`auto`:`none`}},root:{display:`flex`,flexDirection:`column`,pointerEvents:`auto`}}}),N1={name:`Dialog`,extends:{name:`BaseDialog`,extends:v_,props:{header:{type:null,default:null},footer:{type:null,default:null},visible:{type:Boolean,default:!1},modal:{type:Boolean,default:null},contentStyle:{type:null,default:null},contentClass:{type:String,default:null},contentProps:{type:null,default:null},maximizable:{type:Boolean,default:!1},dismissableMask:{type:Boolean,default:!1},closable:{type:Boolean,default:!0},closeOnEscape:{type:Boolean,default:!0},showHeader:{type:Boolean,default:!0},blockScroll:{type:Boolean,default:!1},baseZIndex:{type:Number,default:0},autoZIndex:{type:Boolean,default:!0},position:{type:String,default:`center`},breakpoints:{type:Object,default:null},draggable:{type:Boolean,default:!0},keepInViewport:{type:Boolean,default:!0},minX:{type:Number,default:0},minY:{type:Number,default:0},appendTo:{type:[String,Object],default:`body`},closeIcon:{type:String,default:void 0},maximizeIcon:{type:String,default:void 0},minimizeIcon:{type:String,default:void 0},closeButtonProps:{type:Object,default:function(){return{severity:`secondary`,text:!0,rounded:!0,iconOnly:!0}}},maximizeButtonProps:{type:Object,default:function(){return{severity:`secondary`,text:!0,rounded:!0,iconOnly:!0}}},_instance:null},style:M1,provide:function(){return{$pcDialog:this,$parentInstance:this}}},inheritAttrs:!1,emits:[`update:visible`,`show`,`hide`,`after-hide`,`maximize`,`unmaximize`,`dragstart`,`dragend`],provide:function(){var e=this;return{dialogRef:G(function(){return e._instance})}},data:function(){return{containerVisible:this.visible,maximized:!1,focusableMax:null,focusableClose:null,target:null}},documentKeydownListener:null,container:null,mask:null,content:null,headerContainer:null,footerContainer:null,maximizableButton:null,closeButton:null,styleElement:null,dragging:null,documentDragListener:null,documentDragEndListener:null,lastPageX:null,lastPageY:null,maskMouseDownTarget:null,updated:function(){this.visible&&(this.containerVisible=this.visible)},beforeUnmount:function(){this.unbindDocumentState(),this.unbindGlobalListeners(),this.destroyStyle(),this.mask&&this.autoZIndex&&ed.clear(this.mask),this.container=null,this.mask=null},mounted:function(){this.breakpoints&&this.createStyle()},methods:{close:function(){this.$emit(`update:visible`,!1)},onEnter:function(){this.$emit(`show`),this.target=Fu(),this.enableDocumentSettings(),this.bindGlobalListeners(),this.autoZIndex&&ed.set(`modal`,this.mask,this.baseZIndex||this.$primevue.config.zIndex.modal)},onAfterEnter:function(){this.focus()},onBeforeLeave:function(){this.modal&&!this.isUnstyled&&eu(this.mask,this.pcn(`p-overlay-mask-leave-active`)),this.dragging&&this.documentDragEndListener&&this.documentDragEndListener()},onLeave:function(){this.$emit(`hide`),Iu(this.target),this.target=null,this.focusableClose=null,this.focusableMax=null},onAfterLeave:function(){this.autoZIndex&&ed.clear(this.mask),this.containerVisible=!1,this.unbindDocumentState(),this.unbindGlobalListeners(),this.$emit(`after-hide`)},onMaskMouseDown:function(e){this.maskMouseDownTarget=e.target},onMaskMouseUp:function(){this.dismissableMask&&this.modal&&this.mask===this.maskMouseDownTarget&&this.close()},focus:function(){var e=function(e){return e&&e.querySelector(`[autofocus]`)},t=this.$slots.footer&&e(this.footerContainer);t||(t=this.$slots.header&&e(this.headerContainer),t||(t=this.$slots.default&&e(this.content),t||(this.maximizable?(this.focusableMax=!0,t=this.maximizableButton):(this.focusableClose=!0,t=this.closeButton)))),t&&Iu(t,{focusVisible:!0})},maximize:function(e){this.maximized?(this.maximized=!1,this.$emit(`unmaximize`,e)):(this.maximized=!0,this.$emit(`maximize`,e)),this.modal||(this.maximized?A1(this.$isolation):j1(this.$isolation))},enableDocumentSettings:function(){(this.modal||!this.modal&&this.blockScroll||this.maximizable&&this.maximized)&&A1(this.$isolation)},unbindDocumentState:function(){(this.modal||!this.modal&&this.blockScroll||this.maximizable&&this.maximized)&&j1(this.$isolation)},onKeyDown:function(e){e.code===`Escape`&&this.closeOnEscape&&!e.isComposing&&this.close()},bindDocumentKeyDownListener:function(){this.documentKeydownListener||(this.documentKeydownListener=this.onKeyDown.bind(this),window.document.addEventListener(`keydown`,this.documentKeydownListener))},unbindDocumentKeyDownListener:function(){this.documentKeydownListener&&=(window.document.removeEventListener(`keydown`,this.documentKeydownListener),null)},containerRef:function(e){this.container=e},maskRef:function(e){this.mask=e},contentRef:function(e){this.content=e},headerContainerRef:function(e){this.headerContainer=e},footerContainerRef:function(e){this.footerContainer=e},maximizableRef:function(e){this.maximizableButton=e?e.$el:void 0},closeButtonRef:function(e){this.closeButton=e?e.$el:void 0},createStyle:function(){if(!this.styleElement&&!this.isUnstyled){var e,t=``;for(var n in this.breakpoints)t+=`\n"
    "                        @media screen and (max-width: ${n}) {\n"
    "                            .p-dialog${this.$instanceSelector} {\n"
    "                                width: ${this.breakpoints[n]} !important;\n"
    "                            }\n"
    "                        }\n"
    "                    `;if(this.$isolation){this.styleElement=this.$isolation.setInstanceStyle(this,this.psel(t));return}this.styleElement=document.createElement(`style`),this.styleElement.type=`text/css`,Yu(this.styleElement,`nonce`,(e=this.$primevue)==null||(e=e.config)==null||(e=e.csp)==null?void 0:e.nonce),(Gu(this.appendTo===`self`?this.$el:this.appendTo)||document.head).appendChild(this.styleElement),this.styleElement.innerHTML=this.psel(t)}},destroyStyle:function(){this.styleElement&&=(this.styleElement.remove(),null)},initDrag:function(e){e.target.closest(`div`).getAttribute(`data-pc-section`)!==`headeractions`&&this.draggable&&(this.dragging=!0,this.lastPageX=e.pageX,this.lastPageY=e.pageY,this.container.style.margin=`0`,document.body.setAttribute(`data-p-unselectable-text`,`true`),!this.isUnstyled&&Su(document.body,{\"user-select\":`none`}),this.$emit(`dragstart`,e))},bindGlobalListeners:function(){this.draggable&&(this.bindDocumentDragListener(),this.bindDocumentDragEndListener()),this.closeOnEscape&&this.bindDocumentKeyDownListener()},unbindGlobalListeners:function(){this.unbindDocumentDragListener(),this.unbindDocumentDragEndListener(),this.unbindDocumentKeyDownListener()},bindDocumentDragListener:function(){var e=this;this.documentDragListener=function(t){if(e.dragging){var n=Cu(e.container),r=Uu(e.container),i=t.pageX-e.lastPageX,a=t.pageY-e.lastPageY,o=e.container.getBoundingClientRect(),s=o.left+i,c=o.top+a,l=au(),u=getComputedStyle(e.container),d=parseFloat(u.marginLeft),f=parseFloat(u.marginTop);e.container.style.position=`fixed`,e.keepInViewport?(s>=e.minX&&s+n<l.width&&(e.lastPageX=t.pageX,e.container.style.left=s-d+`px`),c>=e.minY&&c+r<l.height&&(e.lastPageY=t.pageY,e.container.style.top=c-f+`px`)):(e.lastPageX=t.pageX,e.container.style.left=s-d+`px`,e.lastPageY=t.pageY,e.container.style.top=c-f+`px`)}},window.document.addEventListener(`mousemove`,this.documentDragListener)},unbindDocumentDragListener:function(){this.documentDragListener&&=(window.document.removeEventListener(`mousemove`,this.documentDragListener),null)},bindDocumentDragEndListener:function(){var e=this;this.documentDragEndListener=function(t){e.dragging&&(e.dragging=!1,document.body.removeAttribute(`data-p-unselectable-text`),!e.isUnstyled&&(document.body.style[`user-select`]=``),e.$emit(`dragend`,t))},window.document.addEventListener(`mouseup`,this.documentDragEndListener)},unbindDocumentDragEndListener:function(){this.documentDragEndListener&&=(window.document.removeEventListener(`mouseup`,this.documentDragEndListener),null)}},computed:{maximizeIconComponent:function(){return this.maximized?this.minimizeIcon?`span`:`WindowMinimize`:this.maximizeIcon?`span`:`WindowMaximize`},ariaLabelledById:function(){return this.showHeader&&(this.header!=null||this.$attrs[`aria-labelledby`]!==null)?this.$id+`_header`:null},closeAriaLabel:function(){return this.$primevue.config.locale.aria?this.$primevue.config.locale.aria.close:void 0},dataP:function(){return Kl({maximized:this.maximized,modal:this.modal})}},directives:{ripple:Z_,focustrap:E1},components:{Button:l1,Portal:D1,WindowMinimize:_1,WindowMaximize:h1,Times:p1}};function P1(e){\"@babel/helpers - typeof\";return P1=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},P1(e)}function F1(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function I1(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?F1(Object(n),!0).forEach(function(t){L1(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):F1(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function L1(e,t,n){return(t=R1(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function R1(e){var t=z1(e,`string`);return P1(t)==`symbol`?t:t+``}function z1(e,t){if(P1(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(P1(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var B1=[`data-p`],V1=[`aria-labelledby`,`aria-modal`,`data-p`],H1=[`id`],U1=[`data-p`];N1.render=function(e,t,n,r,i,a){var o=ri(`Button`),s=ri(`Portal`),c=oi(`focustrap`);return L(),z(s,{appendTo:e.appendTo},{default:N(function(){return[i.containerVisible?(L(),R(`div`,W({key:0,ref:a.maskRef,class:e.cx(`mask`),style:e.sx(`mask`,!0,{position:e.position,modal:e.modal}),onMousedown:t[1]||=function(){return a.onMaskMouseDown&&a.onMaskMouseDown.apply(a,arguments)},onMouseup:t[2]||=function(){return a.onMaskMouseUp&&a.onMaskMouseUp.apply(a,arguments)},\"data-p\":a.dataP},e.ptm(`mask`)),[V(Po,W({name:e.pcn(`p-dialog`),onEnter:a.onEnter,onAfterEnter:a.onAfterEnter,onBeforeLeave:a.onBeforeLeave,onLeave:a.onLeave,onAfterLeave:a.onAfterLeave,appear:``},e.ptm(`transition`)),{default:N(function(){return[e.visible?Wn((L(),R(`div`,W({key:0,ref:a.containerRef,class:e.cx(`root`),style:e.sx(`root`),role:`dialog`,\"aria-labelledby\":a.ariaLabelledById,\"aria-modal\":e.modal,\"data-p\":a.dataP},e.ptmi(`root`)),[e.$slots.container?F(e.$slots,`container`,{closeCallback:a.close,maximizeCallback:function(e){return a.maximize(e)},initDragCallback:a.initDrag},void 0,void 0,0):(L(),R(I,{key:1},[e.showHeader?(L(),R(`div`,W({key:0,ref:a.headerContainerRef,class:e.cx(`header`),onMousedown:t[0]||=function(){return a.initDrag&&a.initDrag.apply(a,arguments)}},e.ptm(`header`)),[F(e.$slots,`header`,{class:ve(e.cx(`title`)),headerId:a.ariaLabelledById},function(){return[e.header?(L(),R(`span`,W({key:0,id:a.ariaLabelledById,class:e.cx(`title`)},e.ptm(`title`)),O(e.header),17,H1)):U(``,!0)]}),B(`div`,W({class:e.cx(`headerActions`)},e.ptm(`headerActions`)),[e.maximizable?F(e.$slots,`maximizebutton`,{maximized:i.maximized,maximizeCallback:function(e){return a.maximize(e)}},function(){return[V(o,W({ref:a.maximizableRef,autofocus:i.focusableMax,class:e.cx(`pcMaximizeButton`),onClick:a.maximize,tabindex:e.maximizable?`0`:`-1`,unstyled:e.unstyled},e.maximizeButtonProps,{pt:e.ptm(`pcMaximizeButton`),\"data-pc-group-section\":`headericon`}),{default:N(function(){return[F(e.$slots,`maximizeicon`,{maximized:i.maximized},function(){return[(L(),z(ai(a.maximizeIconComponent),W({class:i.maximized?e.minimizeIcon:e.maximizeIcon},e.ptm(`pcMaximizeButton`).icon),null,16,[`class`]))]})]}),_:3},16,[`autofocus`,`class`,`onClick`,`tabindex`,`unstyled`,`pt`])]},void 0,0):U(``,!0),e.closable?F(e.$slots,`closebutton`,{closeCallback:a.close},function(){return[V(o,W({ref:a.closeButtonRef,autofocus:i.focusableClose,class:e.cx(`pcCloseButton`),onClick:a.close,\"aria-label\":a.closeAriaLabel,unstyled:e.unstyled},e.closeButtonProps,{pt:e.ptm(`pcCloseButton`),\"data-pc-group-section\":`headericon`}),{default:N(function(){return[F(e.$slots,`closeicon`,{},function(){return[(L(),z(ai(e.closeIcon?`span`:`Times`),W({class:e.closeIcon},e.ptm(`pcCloseButton`).icon),null,16,[`class`]))]})]}),_:3},16,[`autofocus`,`class`,`onClick`,`aria-label`,`unstyled`,`pt`])]},void 0,1):U(``,!0)],16)],16)):U(``,!0),B(`div`,W({ref:a.contentRef,class:[e.cx(`content`),e.contentClass],style:e.contentStyle,\"data-p\":a.dataP},I1(I1({},e.contentProps),e.ptm(`content`))),[F(e.$slots,`default`)],16,U1),e.footer||e.$slots.footer?(L(),R(`div`,W({key:1,ref:a.footerContainerRef,class:e.cx(`footer`)},e.ptm(`footer`)),[F(e.$slots,`footer`,{},function(){return[H(O(e.footer),1)]})],16)):U(``,!0)],64))],16,V1)),[[c,{disabled:!e.modal}]]):U(``,!0)]}),_:3},16,[`name`,`onEnter`,`onAfterEnter`,`onBeforeLeave`,`onLeave`,`onAfterLeave`])],16,B1)):U(``,!0)]}),_:3},8,[`appendTo`])};var W1={transition:{onAfterAppear(e){let t=e.ownerDocument;t.activeElement===t.body&&e.querySelector(`[autofocus]`)?.focus()}}},G1=[`tabindex`,`autofocus`,`aria-busy`],K1=P({__name:`OuiConfirm`,props:{visible:{type:Boolean},title:{},confirmLabel:{},cancelLabel:{},danger:{type:Boolean},busy:{type:Boolean}},emits:[`update:visible`,`confirm`,`cancel`,`closed`],setup(e,{emit:t}){let n=e,r=t;function i(){!n.busy&&n.visible&&(r(`cancel`),r(`update:visible`,!1))}function a(e){e.isComposing||(e.preventDefault(),i())}let o=j();Qn(()=>n.busy,e=>{let t=o.value?.closest(`[role=\"dialog\"]`);n.visible&&t?.contains(document.activeElement)&&An(()=>{n.visible&&(document.activeElement===document.body||t.contains(document.activeElement))&&(e?o.value?.focus():(document.activeElement===o.value||document.activeElement===document.body)&&t.querySelector(`button[autofocus]`)?.focus())})});let s=null,c=null;Qn(()=>n.visible,e=>{e&&(s=document.activeElement instanceof HTMLElement&&document.activeElement!==document.body?document.activeElement:null,c=s?.closest(`[role=\"dialog\"]`)??null)});function l(){let e=s,t=c;s=null,c=null,document.activeElement===document.body&&e?.isConnected&&e.getClientRects().length&&e.focus(),e&&document.activeElement===e&&e.scrollIntoView({block:`nearest`,inline:`nearest`}),r(`closed`),document.activeElement===document.body&&t?.isConnected&&t.querySelector(`button:enabled, input:enabled, [tabindex=\"0\"]:not([aria-hidden])`)?.focus()}return(t,n)=>(L(),z(M(N1),{visible:e.visible,modal:``,pt:M(W1),header:e.title,closable:!e.busy,\"close-on-escape\":!1,onKeydown:Ks(Ws(a,[`stop`]),[`esc`]),\"data-dlg\":``,\"onUpdate:visible\":n[1]||=e=>e||i(),onAfterHide:l},{footer:N(()=>[V(M(l1),{label:e.cancelLabel,severity:`secondary`,autofocus:e.danger&&!e.busy,disabled:e.busy,\"data-dlg\":`cancel`,onClick:i},null,8,[`label`,`autofocus`,`disabled`]),V(M(l1),{label:e.confirmLabel,severity:e.danger?`danger`:void 0,autofocus:!e.danger&&!e.busy,loading:e.busy,\"data-dlg\":`confirm`,onClick:n[0]||=e=>r(`confirm`)},null,8,[`label`,`severity`,`autofocus`,`loading`])]),default:N(()=>[B(`div`,{ref_key:`body`,ref:o,class:`oui-confirm-body`,tabindex:e.busy?0:void 0,autofocus:e.busy||void 0,\"aria-busy\":e.busy||void 0},[F(t.$slots,`default`)],8,G1)]),_:3},8,[`visible`,`pt`,`header`,`closable`,`onKeydown`]))}}),q1={name:`BaseInput`,extends:{name:`BaseEditableHolder`,extends:v_,emits:[`update:modelValue`,`value-change`],props:{modelValue:{type:null,default:void 0},defaultValue:{type:null,default:void 0},name:{type:String,default:void 0},invalid:{type:Boolean,default:void 0},disabled:{type:Boolean,default:!1},formControl:{type:Object,default:void 0}},inject:{$parentInstance:{default:void 0},$pcForm:{default:void 0},$pcFormField:{default:void 0}},data:function(){return{d_value:this.defaultValue===void 0?this.modelValue:this.defaultValue,d_formDefaultApplied:!1}},watch:{modelValue:{deep:!0,handler:function(e){this.d_value=e}},defaultValue:function(e){this.d_value=e},$formName:{immediate:!0,handler:function(e){var t,n;this.formField=((t=this.$pcForm)==null||(n=t.register)==null?void 0:n.call(t,e,this.$formControl))||{}}},$formControl:{immediate:!0,handler:function(e){var t,n;this.formField=((t=this.$pcForm)==null||(n=t.register)==null?void 0:n.call(t,this.$formName,e))||{}}},$formDefaultValue:{immediate:!0,handler:function(e){!this.d_formDefaultApplied&&q(e)&&(this.d_formDefaultApplied=!0,this.d_value!==e&&(this.d_value=e))}},$formValue:{immediate:!1,handler:function(e){var t;(t=this.$pcForm)!=null&&t.getFieldState(this.$formName)&&e!==this.d_value&&(this.d_value=e)}}},formField:{},methods:{writeValue:function(e,t){var n,r;this.controlled&&(this.d_value=e,this.$emit(`update:modelValue`,e)),this.$emit(`value-change`,e),(n=(r=this.formField).onChange)==null||n.call(r,{originalEvent:t,value:e})},findNonEmpty:function(){return[...arguments].find(q)}},computed:{$filled:function(){return q(this.d_value)},$invalid:function(){var e,t,n=this.$formNovalidate?void 0:this.findNonEmpty((e=this.$pcFormField)==null||(e=e.$field)==null?void 0:e.invalid,(t=this.$pcForm)==null||(t=t.getFieldState(this.$formName))==null?void 0:t.invalid);return this.findNonEmpty(this.invalid,n)},$formName:function(){return this.$formNovalidate?void 0:this.name||this.$formControl?.name},$formControl:function(){return this.formControl||this.$pcFormField?.formControl},$formNovalidate:function(){return this.$formControl?.novalidate},$formDefaultValue:function(){var e,t;return this.findNonEmpty(this.d_value,this.$pcFormField?.initialValue,(e=this.$pcForm)==null||(e=e.initialValues)==null?void 0:e[this.$formName],(t=this.$pcForm)==null||(t=t.getFieldState(this.$formName))==null?void 0:t.value)},$formValue:function(){var e,t;return this.findNonEmpty((e=this.$pcFormField)==null||(e=e.$field)==null?void 0:e.value,(t=this.$pcForm)==null||(t=t.getFieldState(this.$formName))==null?void 0:t.value)},controlled:function(){var e=this,t=function(t){return Object.prototype.hasOwnProperty.call(e.$inProps,t)};return t(`modelValue`)||!t(`modelValue`)&&!t(`defaultValue`)}}},props:{size:{type:String,default:null},fluid:{type:Boolean,default:null},variant:{type:String,default:null}},inject:{$parentInstance:{default:void 0},$pcFluid:{default:void 0}},computed:{$variant:function(){return this.variant??this.$primevue.config.inputVariant},$fluid:function(){return this.fluid??!!this.$pcFluid}}},J1={name:`BaseInputText`,extends:q1,style:J.extend({name:`inputtext`,style:`\n"
    "    .p-inputtext {\n"
    "        font-weight: dt('inputtext.font.weight');\n"
    "        font-size: dt('inputtext.font.size');\n"
    "        color: dt('inputtext.color');\n"
    "        background: dt('inputtext.background');\n"
    "        padding-block: dt('inputtext.padding.y');\n"
    "        padding-inline: dt('inputtext.padding.x');\n"
    "        border: 1px solid dt('inputtext.border.color');\n"
    "        transition:\n"
    "            background dt('inputtext.transition.duration'),\n"
    "            color dt('inputtext.transition.duration'),\n"
    "            border-color dt('inputtext.transition.duration'),\n"
    "            outline-color dt('inputtext.transition.duration'),\n"
    "            box-shadow dt('inputtext.transition.duration');\n"
    "        appearance: none;\n"
    "        border-radius: dt('inputtext.border.radius');\n"
    "        outline-color: transparent;\n"
    "        box-shadow: dt('inputtext.shadow');\n"
    "    }\n"
    "\n"
    "    .p-inputtext:enabled:hover {\n"
    "        border-color: dt('inputtext.hover.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputtext:enabled:focus {\n"
    "        border-color: dt('inputtext.focus.border.color');\n"
    "        box-shadow: dt('inputtext.focus.ring.shadow');\n"
    "        outline: dt('inputtext.focus.ring.width') dt('inputtext.focus.ring.style') dt('inputtext.focus.ring.color');\n"
    "        outline-offset: dt('inputtext.focus.ring.offset');\n"
    "    }\n"
    "\n"
    "    .p-inputtext.p-invalid {\n"
    "        border-color: dt('inputtext.invalid.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputtext.p-variant-filled {\n"
    "        background: dt('inputtext.filled.background');\n"
    "    }\n"
    "\n"
    "    .p-inputtext.p-variant-filled:enabled:hover {\n"
    "        background: dt('inputtext.filled.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-inputtext.p-variant-filled:enabled:focus {\n"
    "        background: dt('inputtext.filled.focus.background');\n"
    "    }\n"
    "\n"
    "    .p-inputtext:disabled {\n"
    "        opacity: 1;\n"
    "        background: dt('inputtext.disabled.background');\n"
    "        color: dt('inputtext.disabled.color');\n"
    "    }\n"
    "\n"
    "    .p-inputtext::placeholder {\n"
    "        color: dt('inputtext.placeholder.color');\n"
    "    }\n"
    "\n"
    "    .p-inputtext.p-invalid::placeholder {\n"
    "        color: dt('inputtext.invalid.placeholder.color');\n"
    "    }\n"
    "\n"
    "    .p-inputtext-sm {\n"
    "        font-size: dt('inputtext.sm.font.size');\n"
    "        padding-block: dt('inputtext.sm.padding.y');\n"
    "        padding-inline: dt('inputtext.sm.padding.x');\n"
    "    }\n"
    "\n"
    "    .p-inputtext-lg {\n"
    "        font-size: dt('inputtext.lg.font.size');\n"
    "        padding-block: dt('inputtext.lg.padding.y');\n"
    "        padding-inline: dt('inputtext.lg.padding.x');\n"
    "    }\n"
    "\n"
    "    .p-inputtext-fluid {\n"
    "        width: 100%;\n"
    "    }\n"
    "`,classes:{root:function(e){var t=e.instance,n=e.props;return[`p-inputtext p-component`,{\"p-filled\":t.$filled,\"p-inputtext-sm p-inputfield-sm\":n.size===`small`,\"p-inputtext-lg p-inputfield-lg\":n.size===`large`,\"p-invalid\":t.$invalid,\"p-variant-filled\":t.$variant===`filled`,\"p-inputtext-fluid\":t.$fluid}]}}}),provide:function(){return{$pcInputText:this,$parentInstance:this}}};function Y1(e){\"@babel/helpers - typeof\";return Y1=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},Y1(e)}function X1(e,t,n){return(t=Z1(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function Z1(e){var t=Q1(e,`string`);return Y1(t)==`symbol`?t:t+``}function Q1(e,t){if(Y1(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(Y1(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var $1={name:`InputText`,extends:J1,inheritAttrs:!1,methods:{onInput:function(e){this.writeValue(e.target.value,e)}},computed:{attrs:function(){return W(this.ptmi(`root`,{context:{filled:this.$filled,disabled:this.disabled}}),this.formField)},dataP:function(){return Kl(X1({invalid:this.$invalid,fluid:this.$fluid,filled:this.$variant===`filled`},this.size,this.size))}}},e0=[`value`,`name`,`disabled`,`aria-invalid`,`data-p`];$1.render=function(e,t,n,r,i,a){return L(),R(`input`,W({type:`text`,class:e.cx(`root`),value:e.d_value,name:e.name,disabled:e.disabled,\"aria-invalid\":e.$invalid||void 0,\"data-p\":a.dataP,onInput:t[0]||=function(){return a.onInput&&a.onInput.apply(a,arguments)}},a.attrs),null,16,e0)};var t0=[`data-compact`,`data-stale`],n0=[`data-thumb`],r0={key:0,class:`oui-job-thumb`},i0={class:`oui-job-id`},a0={key:0,class:`oui-job-status`},o0=[`title`],s0={key:0},c0=[`title`],l0={class:`oui-job-progress`},u0={class:`oui-job-figure oui-num`},d0={key:2,\"aria-hidden\":`true`},f0=[`aria-label`,`aria-valuenow`,`aria-valuetext`,`data-indeterminate`],p0={key:1,class:`oui-job-stats`},m0={key:2,class:`oui-job-actions`},h0=P({__name:`OuiJob`,props:{name:{},progress:{},progressLabel:{},count:{},detail:{},progressText:{},detailTitle:{},compact:{type:Boolean},hero:{type:Boolean},stale:{type:Boolean}},setup(e){let t=e,n=G(()=>typeof t.progress==`number`&&Number.isFinite(t.progress)),r=G(()=>n.value?Math.max(0,Math.min(100,t.progress)):0),i=G(()=>t.name.match(/[^_\\-. ]*[_\\-. ]*/g)?.filter(Boolean)??[t.name]);return(t,a)=>(L(),R(`div`,{class:`oui-job`,\"data-compact\":e.compact||void 0,\"data-stale\":e.stale||void 0},[B(`div`,{class:`oui-job-block`,\"data-thumb\":t.$slots.thumb?!0:void 0},[t.$slots.thumb?(L(),R(`div`,r0,[F(t.$slots,`thumb`)])):U(``,!0),B(`div`,i0,[t.$slots.status?(L(),R(`div`,a0,[F(t.$slots,`status`)])):U(``,!0),B(`p`,{class:`oui-job-name`,title:e.name},[(L(!0),R(I,null,li(i.value,(e,t)=>(L(),R(I,{key:t},[t?(L(),R(`wbr`,s0)):U(``,!0),H(O(e),1)],64))),128))],8,o0),e.detail?(L(),R(`p`,{key:1,class:`oui-job-detail oui-num oui-truncate`,title:e.detailTitle??e.detail},O(e.detail),9,c0)):U(``,!0)]),B(`div`,l0,[B(`div`,u0,[e.count?(L(),R(I,{key:0},[H(O(e.count),1)],64)):n.value?(L(),R(I,{key:1},[H(O(Math.round(r.value)),1),a[0]||=B(`span`,null,`%`,-1)],64)):(L(),R(`span`,d0,`—`))]),B(`div`,{class:`oui-job-bar`,role:`progressbar`,\"aria-label\":e.progressLabel??e.name,\"aria-valuemin\":`0`,\"aria-valuemax\":`100`,\"aria-valuenow\":n.value?Math.round(r.value):void 0,\"aria-valuetext\":e.progressText,\"data-indeterminate\":!n.value||void 0},[B(`span`,{style:pe(n.value?{width:r.value+`%`}:void 0)},null,4)],8,f0)]),t.$slots.default?(L(),R(`div`,p0,[F(t.$slots,`default`)])):U(``,!0),t.$slots.actions?(L(),R(`div`,m0,[F(t.$slots,`actions`)])):U(``,!0)],8,n0)],8,t0))}}),g0=[`data-state`,`data-variant`],_0={key:1,class:`oui-status-dot`,\"aria-hidden\":`true`},v0={class:`oui-status-label`},y0=P({__name:`OuiStatus`,props:{state:{},label:{},variant:{}},setup(e){let t={warn:fg,error:ig,offline:ug,stale:ng,pending:ng};return(n,r)=>(L(),R(`span`,{class:`oui-status`,\"data-state\":e.state,\"data-variant\":e.variant??`badge`},[t[e.state]?(L(),z(Lh,{key:0,icon:t[e.state],size:13},null,8,[`icon`])):(L(),R(`span`,_0)),B(`span`,v0,[F(n.$slots,`default`,{},()=>[H(O(e.label),1)])])],8,g0))}}),b0=[`onKeydown`],x0=[`aria-label`,`aria-describedby`,`aria-expanded`],S0=[`id`],C0=8,w0=4,T0=P({__name:`OuiHint`,props:{label:{},text:{},id:{},end:{type:Boolean}},setup(e){let t=e,n=j(!1),r=jr(),i=G(()=>t.id??r),a=j(),o=j(),s=j();function c(){let e=a.value?.getBoundingClientRect(),n=o.value;if(!e||!n)return;let r=document.documentElement.clientWidth,i=document.documentElement.clientHeight,c=n.offsetWidth,l=n.offsetHeight,u=Math.max(C0,Math.min(t.end?e.right+C0-c:e.left-C0,r-C0-c)),d=e.bottom+w0+l<=i-C0||e.top-w0-l<C0;s.value={left:u-e.left+`px`,top:(d?e.height+w0:-(l+w0))+`px`}}async function l(){n.value||(n.value=!0,await An(),c())}function u(){n.value=!1}function d(){a.value?.querySelector(`:focus-visible`)||u()}return(t,r)=>(L(),R(`span`,{ref_key:`root`,ref:a,class:`oui-hint`,onMouseenter:l,onMouseleave:d,onFocusin:l,onFocusout:u,onKeydown:Ks(Ws(u,[`stop`]),[`esc`])},[B(`button`,{type:`button`,class:`oui-hint-btn`,\"aria-label\":e.label,\"aria-describedby\":i.value,\"aria-expanded\":n.value,onClick:l},[V(Lh,{icon:M(cg),size:14},null,8,[`icon`])],8,x0),Wn(B(`span`,{id:i.value,ref_key:`bubble`,ref:o,class:`oui-hint-bubble`,role:`tooltip`,style:pe(s.value)},[F(t.$slots,`default`,{},()=>[H(O(e.text),1)])],12,S0),[[Qo,n.value]])],40,b0))}}),E0=[`data-flush`,`data-fill`],D0={key:0,class:`oui-panel-head`},O0={key:1,class:`oui-panel-title`},k0={key:3,class:`oui-panel-meta oui-meta`},A0={key:4,class:`oui-panel-actions`},j0={class:`oui-panel-body`},M0={key:1,class:`oui-panel-foot`},N0=P({__name:`OuiPanel`,props:{title:{},icon:{},tone:{},meta:{},hint:{},hintLabel:{},hintId:{},flush:{type:Boolean},fill:{type:Boolean}},setup(e){return(t,n)=>(L(),R(`section`,{class:`oui-panel`,\"data-flush\":e.flush||void 0,\"data-fill\":e.fill||void 0},[e.title||t.$slots.title||t.$slots.actions?(L(),R(`header`,D0,[e.icon?(L(),z(Lh,{key:0,icon:e.icon,size:16,tone:e.tone??`neutral`,class:`oui-panel-icon`},null,8,[`icon`,`tone`])):U(``,!0),e.title||t.$slots.title?(L(),R(`h2`,O0,[F(t.$slots,`title`,{},()=>[H(O(e.title),1)])])):U(``,!0),e.hint||t.$slots.hint?(L(),z(T0,{key:2,id:e.hintId,label:e.hintLabel??e.title??``},{default:N(()=>[F(t.$slots,`hint`,{},()=>[H(O(e.hint),1)])]),_:3},8,[`id`,`label`])):U(``,!0),e.meta||t.$slots.meta?(L(),R(`span`,k0,[F(t.$slots,`meta`,{},()=>[H(O(e.meta),1)])])):U(``,!0),t.$slots.actions?(L(),R(`div`,A0,[F(t.$slots,`actions`)])):U(``,!0)])):U(``,!0),B(`div`,j0,[F(t.$slots,`default`)]),t.$slots.footer?(L(),R(`footer`,M0,[F(t.$slots,`footer`)])):U(``,!0)],8,E0))}}),P0=[`data-status`,`data-optional`],F0={class:`oui-req-id`},I0={class:`oui-req-name`},L0={key:0,class:`oui-meta`},R0={key:1,class:`oui-meta oui-req-detail`},z0={key:2,class:`oui-req-install`},B0={key:0},V0={key:2,class:`oui-req-url`},H0={class:`oui-req-side`},U0=[`disabled`],W0=Symbol(`oui-req-list`),G0=P({__name:`OuiRequirement`,props:{name:{},why:{},status:{},statusLabel:{},detail:{},installText:{},installUrl:{},installLabel:{},checkLabel:{},hideCheck:{type:Boolean},checking:{type:Boolean},disabled:{type:Boolean},optional:{type:Boolean}},emits:[`check`,`open`],setup(e,{emit:t}){let n=qn(W0,void 0),r=t,i={found:`ok`,missing:`warn`,checking:`busy`,unknown:`idle`},a=!!to()?.vnode.props?.onOpen;return(t,o)=>(L(),R(`div`,{class:`oui-req`,\"data-status\":e.status,\"data-optional\":e.optional||void 0},[B(`div`,F0,[B(`p`,I0,O(e.name),1),e.why?(L(),R(`p`,L0,O(e.why),1)):U(``,!0),e.detail?(L(),R(`p`,R0,O(e.detail),1)):U(``,!0),e.status===`missing`&&(e.installText||e.installUrl)?(L(),R(`p`,z0,[e.installText?(L(),R(`span`,B0,O(e.installText),1)):U(``,!0),e.installUrl&&a?(L(),R(`button`,{key:1,type:`button`,class:`oui-req-link`,onClick:o[0]||=t=>r(`open`,e.installUrl)},[V(Lh,{icon:M(lg),size:13},null,8,[`icon`]),H(O(e.installLabel??e.installUrl),1)])):e.installUrl?(L(),R(`span`,V0,O(e.installUrl),1)):U(``,!0)])):U(``,!0)]),B(`div`,H0,[V(y0,{state:e.optional&&e.status===`missing`?`idle`:i[e.status]},{default:N(()=>[H(O(e.statusLabel),1)]),_:1},8,[`state`]),e.checkLabel&&!e.hideCheck&&!M(n)?(L(),R(`button`,{key:0,type:`button`,class:`oui-req-check`,disabled:e.disabled||e.checking||e.status===`checking`,onClick:o[1]||=e=>r(`check`)},[V(Lh,{icon:M(dg),size:14},null,8,[`icon`]),B(`span`,null,O(e.checkLabel),1)],8,U0)):U(``,!0)])],8,P0))}}),K0={class:`oui-reqs`},q0={class:`oui-reqs-rows`},J0={class:`oui-reqs-foot`},Y0=[`disabled`],X0=P({__name:`OuiRequirementList`,props:{checkLabel:{},checking:{type:Boolean},disabled:{type:Boolean}},emits:[`check`],setup(e,{emit:t}){let n=t;return Kn(W0,!0),(t,r)=>(L(),R(`div`,K0,[B(`div`,q0,[F(t.$slots,`default`)]),B(`div`,J0,[B(`button`,{type:`button`,class:`oui-req-check`,disabled:e.disabled||e.checking,\"data-test\":`req-check`,onClick:r[0]||=e=>n(`check`)},[V(Lh,{icon:M(dg),size:14},null,8,[`icon`]),B(`span`,null,O(e.checkLabel),1)],8,Y0)])]))}}),Z0=[`aria-labelledby`,`data-failed`,`data-bare`],Q0=[`id`],$0={class:`oui-saved-head`},ev=[`id`,`title`],tv={key:0,class:`oui-meta oui-saved-meta`},nv={class:`oui-saved-actions`},rv={key:1,class:`oui-saved-status`,role:`status`},iv={key:1,class:`oui-meta`},av={key:2,class:`oui-saved-where`},ov={key:0,class:`oui-meta`},sv={key:3,class:`oui-saved-notes`},cv=P({__name:`OuiSavedCopy`,props:{title:{},labels:{},meta:{},file:{},path:{},failed:{type:Boolean},status:{},statusState:{},opening:{type:Boolean},disabled:{type:Boolean},asked:{type:Boolean},bare:{type:Boolean},openId:{}},emits:[`open`,`copied`],setup(e,{emit:t}){let n=e,r=t,i=jr(),a=j(),o=j(!1),s=j(!1),c;async function l(){if(!n.path)return;let e=await Zh(n.path);e||=(o.value=!0,await An(),await Zh(n.path,a.value)),s.value=e,clearTimeout(c),c=setTimeout(()=>{s.value=!1},2e3),r(`copied`,e)}return Yr(()=>clearTimeout(c)),(t,n)=>(L(),R(`section`,{class:`oui-saved`,\"aria-labelledby\":M(i),\"data-failed\":e.failed||void 0,\"data-bare\":e.bare||void 0},[e.labels.heading?(L(),R(`p`,{key:0,id:M(i),class:`oui-label`},O(e.labels.heading),9,Q0)):U(``,!0),B(`div`,$0,[B(`p`,{id:e.labels.heading?void 0:M(i),class:`oui-saved-title`,title:e.file??e.title},O(e.title),9,ev),e.meta?(L(),R(`span`,tv,O(e.meta),1)):U(``,!0)]),B(`div`,nv,[V(M(l1),{id:e.openId,label:e.labels.open,severity:e.asked?`secondary`:void 0,loading:e.opening,disabled:e.disabled,\"data-test\":`saved-open`,onClick:n[0]||=e=>r(`open`)},{icon:N(()=>[V(Lh,{icon:M(ag),size:14},null,8,[`icon`])]),_:1},8,[`id`,`label`,`severity`,`loading`,`disabled`]),e.path&&e.labels.copyPath?(L(),z(M(l1),{key:0,label:s.value&&e.labels.copied?e.labels.copied:e.labels.copyPath,severity:`secondary`,text:``,size:`small`,\"data-test\":`saved-copy`,onClick:l},{icon:N(()=>[V(Lh,{icon:s.value?M(eg):M(rg),size:14},null,8,[`icon`])]),_:1},8,[`label`])):U(``,!0),F(t.$slots,`actions`)]),e.status||t.$slots.status?(L(),R(`p`,rv,[F(t.$slots,`status`,{},()=>[e.statusState?(L(),z(y0,{key:0,variant:`plain`,state:e.statusState},{default:N(()=>[H(O(e.status),1)]),_:1},8,[`state`])):(L(),R(`span`,iv,O(e.status),1))])])):U(``,!0),e.path&&(e.failed||o.value)?(L(),R(`div`,av,[e.labels.path?(L(),R(`p`,ov,O(e.labels.path),1)):U(``,!0),B(`code`,{ref_key:`pathEl`,ref:a,class:`oui-saved-path oui-mono`,\"data-test\":`saved-path`},O(e.path),513)])):U(``,!0),t.$slots.default?(L(),R(`div`,sv,[F(t.$slots,`default`)])):U(``,!0)],8,Z0))}}),lv={name:`angle-down`,meta:{tags:[`angle-down`,`fall`,`down`,`decrease`,`lower`]},svg:{xmlns:`http://www.w3.org/2000/svg`,width:20,height:20,viewBox:`0 0 20 20`,fill:`none`},nodes:[[`path`,{d:`M12.9697 7.71973C13.2626 7.42684 13.7374 7.42684 14.0303 7.71973C14.3232 8.01262 14.3232 8.48738 14.0303 8.78028L10.5303 12.2803C10.2374 12.5732 9.76262 12.5732 9.46973 12.2803L5.96973 8.78028C5.67684 8.48738 5.67684 8.01262 5.96973 7.71973C6.26262 7.42684 6.73738 7.42684 7.03028 7.71973L10 10.6895L12.9697 7.71973Z`,fill:`currentColor`,key:`r6am4n`}]]},uv=P({name:`AngleDown`,inheritAttrs:!1,__name:`angle-down`,setup(e){let{Icon:t}=Gg(lv);return(e,n)=>(L(),z(M(t),ye(Wa(e.$attrs)),null,16))}}),dv={name:`angle-up`,meta:{tags:[`angle-up`,`rise`,`lift`,`up`,`increase`]},svg:{xmlns:`http://www.w3.org/2000/svg`,width:20,height:20,viewBox:`0 0 20 20`,fill:`none`},nodes:[[`path`,{d:`M9.52637 7.66796C9.82095 7.42765 10.2557 7.44512 10.5303 7.71972L14.0303 11.2197C14.3232 11.5126 14.3232 11.9874 14.0303 12.2803C13.7374 12.5732 13.2626 12.5732 12.9697 12.2803L10 9.31054L7.03028 12.2803C6.73738 12.5732 6.26262 12.5732 5.96973 12.2803C5.67684 11.9874 5.67684 11.5126 5.96973 11.2197L9.46973 7.71972L9.52637 7.66796Z`,fill:`currentColor`,key:`sz2v2o`}]]},fv=P({name:`AngleUp`,inheritAttrs:!1,__name:`angle-up`,setup(e){let{Icon:t}=Gg(dv);return(e,n)=>(L(),z(M(t),ye(Wa(e.$attrs)),null,16))}}),pv=J.extend({name:`inputnumber`,style:`\n"
    "    .p-inputnumber {\n"
    "        display: inline-flex;\n"
    "        position: relative;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-button {\n"
    "        display: flex;\n"
    "        align-items: center;\n"
    "        justify-content: center;\n"
    "        flex: 0 0 auto;\n"
    "        cursor: pointer;\n"
    "        background: dt('inputnumber.button.background');\n"
    "        color: dt('inputnumber.button.color');\n"
    "        width: dt('inputnumber.button.width');\n"
    "        transition:\n"
    "            background dt('inputnumber.transition.duration'),\n"
    "            color dt('inputnumber.transition.duration'),\n"
    "            border-color dt('inputnumber.transition.duration'),\n"
    "            outline-color dt('inputnumber.transition.duration');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-button:disabled {\n"
    "        cursor: auto;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-button:not(:disabled):hover {\n"
    "        background: dt('inputnumber.button.hover.background');\n"
    "        color: dt('inputnumber.button.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-button:not(:disabled):active {\n"
    "        background: dt('inputnumber.button.active.background');\n"
    "        color: dt('inputnumber.button.active.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked .p-inputnumber-button {\n"
    "        position: relative;\n"
    "        flex: 1 1 auto;\n"
    "        border: 0 none;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked .p-inputnumber-button-group {\n"
    "        display: flex;\n"
    "        flex-direction: column;\n"
    "        position: absolute;\n"
    "        inset-block-start: 1px;\n"
    "        inset-inline-end: 1px;\n"
    "        height: calc(100% - 2px);\n"
    "        z-index: 1;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked .p-inputnumber-increment-button {\n"
    "        padding: 0;\n"
    "        border-start-end-radius: calc(dt('inputnumber.button.border.radius') - 1px);\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked .p-inputnumber-decrement-button {\n"
    "        padding: 0;\n"
    "        border-end-end-radius: calc(dt('inputnumber.button.border.radius') - 1px);\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked .p-inputnumber-input {\n"
    "        padding-inline-end: calc(dt('inputnumber.button.width') + dt('form.field.padding.x'));\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-button {\n"
    "        border: 1px solid dt('inputnumber.button.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-button:hover {\n"
    "        border-color: dt('inputnumber.button.hover.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-button:active {\n"
    "        border-color: dt('inputnumber.button.active.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-increment-button {\n"
    "        order: 3;\n"
    "        border-start-end-radius: dt('inputnumber.button.border.radius');\n"
    "        border-end-end-radius: dt('inputnumber.button.border.radius');\n"
    "        border-inline-start: 0 none;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-input {\n"
    "        order: 2;\n"
    "        border-radius: 0;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-decrement-button {\n"
    "        order: 1;\n"
    "        border-start-start-radius: dt('inputnumber.button.border.radius');\n"
    "        border-end-start-radius: dt('inputnumber.button.border.radius');\n"
    "        border-inline-end: 0 none;\n"
    "    }\n"
    "\n"
    "    .p-floatlabel:has(.p-inputnumber-horizontal) label {\n"
    "        margin-inline-start: dt('inputnumber.button.width');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical {\n"
    "        flex-direction: column;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical .p-inputnumber-button {\n"
    "        border: 1px solid dt('inputnumber.button.border.color');\n"
    "        padding: dt('inputnumber.button.vertical.padding');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical .p-inputnumber-button:hover {\n"
    "        border-color: dt('inputnumber.button.hover.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical .p-inputnumber-button:active {\n"
    "        border-color: dt('inputnumber.button.active.border.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical .p-inputnumber-increment-button {\n"
    "        order: 1;\n"
    "        border-start-start-radius: dt('inputnumber.button.border.radius');\n"
    "        border-start-end-radius: dt('inputnumber.button.border.radius');\n"
    "        width: 100%;\n"
    "        border-block-end: 0 none;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical .p-inputnumber-input {\n"
    "        order: 2;\n"
    "        border-radius: 0;\n"
    "        text-align: center;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-vertical .p-inputnumber-decrement-button {\n"
    "        order: 3;\n"
    "        border-end-start-radius: dt('inputnumber.button.border.radius');\n"
    "        border-end-end-radius: dt('inputnumber.button.border.radius');\n"
    "        width: 100%;\n"
    "        border-block-start: 0 none;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-input {\n"
    "        flex: 1 1 auto;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-fluid {\n"
    "        width: 100%;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-fluid .p-inputnumber-input {\n"
    "        width: 1%;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-fluid.p-inputnumber-vertical .p-inputnumber-input {\n"
    "        width: 100%;\n"
    "    }\n"
    "\n"
    "    .p-inputnumber:has(.p-inputtext-sm) .p-inputnumber-button .p-icon {\n"
    "        font-size: dt('form.field.sm.font.size');\n"
    "        width: dt('form.field.sm.font.size');\n"
    "        height: dt('form.field.sm.font.size');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber:has(.p-inputtext-lg) .p-inputnumber-button .p-icon {\n"
    "        font-size: dt('form.field.lg.font.size');\n"
    "        width: dt('form.field.lg.font.size');\n"
    "        height: dt('form.field.lg.font.size');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-clear-icon {\n"
    "        position: absolute;\n"
    "        top: 50%;\n"
    "        margin-top: calc(-1 * dt('icon.size') / 2);\n"
    "        cursor: pointer;\n"
    "        inset-inline-end: dt('form.field.padding.x');\n"
    "        color: dt('form.field.icon.color');\n"
    "    }\n"
    "\n"
    "    .p-inputnumber:has(.p-inputnumber-clear-icon) .p-inputnumber-input {\n"
    "        padding-inline-end: calc((dt('form.field.padding.x') * 2) + dt('icon.size'));\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked .p-inputnumber-clear-icon {\n"
    "        inset-inline-end: calc(dt('inputnumber.button.width') + dt('form.field.padding.x'));\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-stacked:has(.p-inputnumber-clear-icon) .p-inputnumber-input {\n"
    "        padding-inline-end: calc(dt('inputnumber.button.width') + (dt('form.field.padding.x') * 2) + dt('icon.size'));\n"
    "    }\n"
    "\n"
    "    .p-inputnumber-horizontal .p-inputnumber-clear-icon {\n"
    "        inset-inline-end: calc(dt('inputnumber.button.width') + dt('form.field.padding.x'));\n"
    "    }\n"
    "`,classes:{root:function(e){var t=e.instance,n=e.props;return[`p-inputnumber p-component p-inputwrapper`,{\"p-invalid\":t.$invalid,\"p-inputwrapper-filled\":t.$filled||n.allowEmpty===!1,\"p-inputwrapper-focus\":t.focused,\"p-inputnumber-stacked\":n.showButtons&&n.buttonLayout===`stacked`,\"p-inputnumber-horizontal\":n.showButtons&&n.buttonLayout===`horizontal`,\"p-inputnumber-vertical\":n.showButtons&&n.buttonLayout===`vertical`,\"p-inputnumber-fluid\":t.$fluid}]},pcInputText:`p-inputnumber-input`,clearIcon:`p-inputnumber-clear-icon`,buttonGroup:`p-inputnumber-button-group`,incrementButton:function(e){var t=e.instance,n=e.props;return[`p-inputnumber-button p-inputnumber-increment-button`,{\"p-disabled\":n.showButtons&&n.max!==null&&t.maxBoundry()}]},decrementButton:function(e){var t=e.instance,n=e.props;return[`p-inputnumber-button p-inputnumber-decrement-button`,{\"p-disabled\":n.showButtons&&n.min!==null&&t.minBoundry()}]}}}),mv={name:`BaseInputNumber`,extends:q1,props:{format:{type:Boolean,default:!0},showButtons:{type:Boolean,default:!1},buttonLayout:{type:String,default:`stacked`},incrementButtonClass:{type:String,default:null},decrementButtonClass:{type:String,default:null},incrementIcon:{type:String,default:void 0},decrementIcon:{type:String,default:void 0},locale:{type:String,default:void 0},localeMatcher:{type:String,default:void 0},mode:{type:String,default:`decimal`},prefix:{type:String,default:null},suffix:{type:String,default:null},currency:{type:String,default:void 0},currencyDisplay:{type:String,default:void 0},useGrouping:{type:Boolean,default:!0},minFractionDigits:{type:Number,default:void 0},maxFractionDigits:{type:Number,default:void 0},roundingMode:{type:String,default:`halfExpand`,validator:function(e){return[`ceil`,`floor`,`expand`,`trunc`,`halfCeil`,`halfFloor`,`halfExpand`,`halfTrunc`,`halfEven`].includes(e)}},min:{type:Number,default:null},max:{type:Number,default:null},step:{type:Number,default:1},allowEmpty:{type:Boolean,default:!0},highlightOnFocus:{type:Boolean,default:!1},showClear:{type:Boolean,default:!1},readonly:{type:Boolean,default:!1},placeholder:{type:String,default:null},inputId:{type:String,default:null},inputClass:{type:[String,Object],default:null},inputStyle:{type:Object,default:null},ariaLabelledby:{type:String,default:null},ariaLabel:{type:String,default:null},required:{type:Boolean,default:!1}},style:pv,provide:function(){return{$pcInputNumber:this,$parentInstance:this}}};function hv(e){\"@babel/helpers - typeof\";return hv=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},hv(e)}function gv(e,t){var n=typeof Symbol<`u`&&e[Symbol.iterator]||e[`@@iterator`];if(!n){if(Array.isArray(e)||(n=wv(e))||t){n&&(e=n);var r=0,i=function(){};return{s:i,n:function(){return r>=e.length?{done:!0}:{done:!1,value:e[r++]}},e:function(e){throw e},f:i}}throw TypeError(`Invalid attempt to iterate non-iterable instance.\n"
    "In order to be iterable, non-array objects must have a [Symbol.iterator]() method.`)}var a,o=!0,s=!1;return{s:function(){n=n.call(e)},n:function(){var e=n.next();return o=e.done,e},e:function(e){s=!0,a=e},f:function(){try{o||n.return==null||n.return()}finally{if(s)throw a}}}}function _v(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function vv(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?_v(Object(n),!0).forEach(function(t){yv(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):_v(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function yv(e,t,n){return(t=bv(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function bv(e){var t=xv(e,`string`);return hv(t)==`symbol`?t:t+``}function xv(e,t){if(hv(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(hv(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}function Sv(e){return Ev(e)||Tv(e)||wv(e)||Cv()}function Cv(){throw TypeError(`Invalid attempt to spread non-iterable instance.\n"
    "In order to be iterable, non-array objects must have a [Symbol.iterator]() method.`)}function wv(e,t){if(e){if(typeof e==`string`)return Dv(e,t);var n={}.toString.call(e).slice(8,-1);return n===`Object`&&e.constructor&&(n=e.constructor.name),n===`Map`||n===`Set`?Array.from(e):n===`Arguments`||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(n)?Dv(e,t):void 0}}function Tv(e){if(typeof Symbol<`u`&&e[Symbol.iterator]!=null||e[`@@iterator`]!=null)return Array.from(e)}function Ev(e){if(Array.isArray(e))return Dv(e)}function Dv(e,t){(t==null||t>e.length)&&(t=e.length);for(var n=0,r=Array(t);n<t;n++)r[n]=e[n];return r}var Ov={name:`InputNumber`,extends:mv,inheritAttrs:!1,emits:[`input`,`focus`,`blur`],inject:{$pcFluid:{default:null}},numberFormat:null,_numeral:null,_decimal:null,_group:null,_minusSign:null,_currency:null,_suffix:null,_prefix:null,_index:null,groupChar:``,isSpecialChar:null,compositionValue:null,compositionStart:null,compositionEnd:null,prefixChar:null,suffixChar:null,timer:null,data:function(){return{focused:!1}},watch:{d_value:{immediate:!0,handler:function(e){var t;(t=this.$refs.clearIcon)!=null&&(t=t.$el)!=null&&t.style&&(this.$refs.clearIcon.$el.style.display=xl(e)?`none`:`block`)}},locale:function(e,t){this.updateConstructParser(e,t)},localeMatcher:function(e,t){this.updateConstructParser(e,t)},mode:function(e,t){this.updateConstructParser(e,t)},currency:function(e,t){this.updateConstructParser(e,t)},currencyDisplay:function(e,t){this.updateConstructParser(e,t)},useGrouping:function(e,t){this.updateConstructParser(e,t)},minFractionDigits:function(e,t){this.updateConstructParser(e,t)},maxFractionDigits:function(e,t){this.updateConstructParser(e,t)},suffix:function(e,t){this.updateConstructParser(e,t)},prefix:function(e,t){this.updateConstructParser(e,t)}},created:function(){this.constructParser()},mounted:function(){var e;(e=this.$refs.clearIcon)!=null&&(e=e.$el)!=null&&e.style&&(this.$refs.clearIcon.$el.style.display=this.$filled?`block`:`none`)},methods:{getOptions:function(){return{localeMatcher:this.localeMatcher,style:this.mode,currency:this.currency,currencyDisplay:this.currencyDisplay,useGrouping:this.useGrouping,minimumFractionDigits:this.minFractionDigits,maximumFractionDigits:this.maxFractionDigits,roundingMode:this.roundingMode}},constructParser:function(){this.numberFormat=new Intl.NumberFormat(this.locale,this.getOptions());var e=Sv(new Intl.NumberFormat(this.locale,{useGrouping:!1}).format(9876543210)).reverse(),t=new Map(e.map(function(e,t){return[e,t]}));this._numeral=RegExp(`[${e.join(``)}]`,`g`),this._group=this.getGroupingExpression(),this._minusSign=this.getMinusSignExpression(),this._currency=this.getCurrencyExpression(),this._decimal=this.getDecimalExpression(),this._suffix=this.getSuffixExpression(),this._prefix=this.getPrefixExpression(),this._index=function(e){return t.get(e)}},updateConstructParser:function(e,t){e!==t&&this.constructParser()},escapeRegExp:function(e){return e.replace(/[-[\\]{}()*+?.,\\\\^$|#\\s]/g,`\\\\$&`)},getDecimalExpression:function(){var e=new Intl.NumberFormat(this.locale,vv(vv({},this.getOptions()),{},{useGrouping:!1})),t=e.format(1.1);return t===e.format(1)?RegExp(`[]`,`g`):RegExp(`[${t.replace(this._currency,``).trim().replace(this._numeral,``)}]`,`g`)},getGroupingExpression:function(){var e=new Intl.NumberFormat(this.locale,{useGrouping:!0});return this.groupChar=e.format(1e6).trim().replace(this._numeral,``).charAt(0),RegExp(`[${this.groupChar}]`,`g`)},getMinusSignExpression:function(){var e=new Intl.NumberFormat(this.locale,{useGrouping:!1});return RegExp(`[${e.format(-1).trim().replace(this._numeral,``)}]`,`g`)},getCurrencyExpression:function(){if(this.currency){var e=new Intl.NumberFormat(this.locale,{style:`currency`,currency:this.currency,currencyDisplay:this.currencyDisplay,minimumFractionDigits:0,maximumFractionDigits:0,roundingMode:this.roundingMode});return RegExp(`[${e.format(1).replace(/\\s/g,``).replace(this._numeral,``).replace(this._group,``)}]`,`g`)}return RegExp(`[]`,`g`)},getPrefixExpression:function(){if(this.prefix)this.prefixChar=this.prefix;else{var e=new Intl.NumberFormat(this.locale,{style:this.mode,currency:this.currency,currencyDisplay:this.currencyDisplay});this.prefixChar=e.format(1).split(`1`)[0]}return RegExp(`${this.escapeRegExp(this.prefixChar||``)}`,`g`)},getSuffixExpression:function(){if(this.suffix)this.suffixChar=this.suffix;else{var e=new Intl.NumberFormat(this.locale,{style:this.mode,currency:this.currency,currencyDisplay:this.currencyDisplay,minimumFractionDigits:0,maximumFractionDigits:0,roundingMode:this.roundingMode});this.suffixChar=e.format(1).split(`1`)[1]}return RegExp(`${this.escapeRegExp(this.suffixChar||``)}`,`g`)},formatValue:function(e){if(e!=null){if(e===`-`)return e;if(this.format){var t=new Intl.NumberFormat(this.locale,this.getOptions()).format(e);if(this.prefix){if(e<0){var n=new Intl.NumberFormat(this.locale,{useGrouping:!1}).format(-1).trim().replace(this._numeral,``)||`-`;t=t.replace(this._minusSign,``),this.resetRegex(),t=n+this.prefix+t}else t=this.prefix+t}return this.suffix&&(t+=this.suffix),t}return e.toString()}return``},parseValue:function(e){var t=e.replace(this._suffix,``).replace(this._prefix,``).trim().replace(/\\s/g,``).replace(this._currency,``).replace(this._group,``).replace(this._minusSign,`-`).replace(this._decimal,`.`).replace(this._numeral,this._index);if(t){if(t===`-`)return t;var n=+t;return isNaN(n)?null:n}return null},repeat:function(e,t,n){var r=this;if(!this.readonly){var i=t||500;this.clearTimer(),this.timer=setTimeout(function(){r.repeat(e,40,n)},i),this.spin(e,n)}},addWithPrecision:function(e,t){var n=e.toString(),r=t.toString(),i=n.includes(`.`)?n.split(`.`)[1].length:0,a=r.includes(`.`)?r.split(`.`)[1].length:0,o=10**Math.max(i,a);return Math.round((e+t)*o)/o},spin:function(e,t){if(this.$refs.input){var n=this.step*t,r=this.parseValue(this.$refs.input.$el.value)||0,i=this.validateValue(this.addWithPrecision(r,n));this.updateInput(i,null,`spin`),this.updateModel(e,i),this.handleOnInput(e,r,i)}},onUpButtonMouseDown:function(e){this.disabled||(this.$refs.input.$el.focus(),this.repeat(e,null,1),e.preventDefault())},onUpButtonMouseUp:function(){this.disabled||this.clearTimer()},onUpButtonMouseLeave:function(){this.disabled||this.clearTimer()},onUpButtonKeyUp:function(){this.disabled||this.clearTimer()},onUpButtonKeyDown:function(e){(e.code===`Space`||e.code===`Enter`||e.code===`NumpadEnter`)&&this.repeat(e,null,1)},onDownButtonMouseDown:function(e){this.disabled||(this.$refs.input.$el.focus(),this.repeat(e,null,-1),e.preventDefault())},onDownButtonMouseUp:function(){this.disabled||this.clearTimer()},onDownButtonMouseLeave:function(){this.disabled||this.clearTimer()},onDownButtonKeyUp:function(){this.disabled||this.clearTimer()},onDownButtonKeyDown:function(e){(e.code===`Space`||e.code===`Enter`||e.code===`NumpadEnter`)&&this.repeat(e,null,-1)},onUserInput:function(){this.isSpecialChar&&(this.$refs.input.$el.value=this.lastValue),this.isSpecialChar=!1},onInputCompositionStart:function(e){this.compositionValue=e.target.value,this.compositionStart=e.target.selectionStart,this.compositionEnd=e.target.selectionEnd},onInputCompositionEnd:function(e){if(!(this.readonly||this.disabled)){var t=e.data||``;e.target.value=this.compositionValue??``,e.target.setSelectionRange(this.compositionStart,this.compositionEnd);var n=gv(t),r;try{for(n.s();!(r=n.n()).done;){var i=r.value;this.isNumeralChar(i)&&this.insert(e,i,{isDecimalSign:this.isDecimalSign(i),isMinusSign:this.isMinusSign(i)})}}catch(e){n.e(e)}finally{n.f()}}},onInputKeyDown:function(e){if(!this.readonly&&!e.isComposing){if(e.altKey||e.ctrlKey||e.metaKey)this.isSpecialChar=!0,this.lastValue=this.$refs.input.$el.value;else{this.lastValue=e.target.value;var t=e.target.selectionStart,n=e.target.selectionEnd,r=n-t,i=e.target.value,a=null;switch(e.code||e.key){case`ArrowUp`:this.spin(e,1),e.preventDefault();break;case`ArrowDown`:this.spin(e,-1),e.preventDefault();break;case`ArrowLeft`:if(r>1){var o=this.isNumeralChar(i.charAt(t))?t+1:t+2;this.$refs.input.$el.setSelectionRange(o,o)}else this.isNumeralChar(i.charAt(t-1))||e.preventDefault();break;case`ArrowRight`:if(r>1){var s=n-1;this.$refs.input.$el.setSelectionRange(s,s)}else this.isNumeralChar(i.charAt(t))||e.preventDefault();break;case`Tab`:case`Enter`:case`NumpadEnter`:a=this.validateValue(this.parseValue(i)),this.$refs.input.$el.value=this.formatValue(a),this.$refs.input.$el.setAttribute(`aria-valuenow`,a),this.updateModel(e,a);break;case`Backspace`:if(e.preventDefault(),t===n){t>=i.length&&this.suffixChar!==null&&(t=i.length-this.suffixChar.length,this.$refs.input.$el.setSelectionRange(t,t));var c=i.charAt(t-1),l=this.getDecimalCharIndexes(i),u=l.decimalCharIndex,d=l.decimalCharIndexWithoutPrefix;if(this.isNumeralChar(c)){var f=this.getDecimalLength(i);if(this._group.test(c))this._group.lastIndex=0,a=i.slice(0,t-2)+i.slice(t-1);else if(this._decimal.test(c))this._decimal.lastIndex=0,f?this.$refs.input.$el.setSelectionRange(t-1,t-1):a=i.slice(0,t-1)+i.slice(t);else if(u>0&&t>u){var p=this.isDecimalMode()&&(this.minFractionDigits||0)<f?``:`0`;a=i.slice(0,t-1)+p+i.slice(t)}else d===1?(a=i.slice(0,t-1)+`0`+i.slice(t),a=this.parseValue(a)>0?a:``):a=i.slice(0,t-1)+i.slice(t)}this.updateValue(e,a,null,`delete-single`)}else a=this.deleteRange(i,t,n),this.updateValue(e,a,null,`delete-range`);break;case`Delete`:if(e.preventDefault(),t===n){var m=i.charAt(t),h=this.getDecimalCharIndexes(i),g=h.decimalCharIndex,_=h.decimalCharIndexWithoutPrefix;if(this.isNumeralChar(m)){var v=this.getDecimalLength(i);if(this._group.test(m))this._group.lastIndex=0,a=i.slice(0,t)+i.slice(t+2);else if(this._decimal.test(m))this._decimal.lastIndex=0,v?this.$refs.input.$el.setSelectionRange(t+1,t+1):a=i.slice(0,t)+i.slice(t+1);else if(g>0&&t>g){var y=this.isDecimalMode()&&(this.minFractionDigits||0)<v?``:`0`;a=i.slice(0,t)+y+i.slice(t+1)}else _===1?(a=i.slice(0,t)+`0`+i.slice(t+1),a=this.parseValue(a)>0?a:``):a=i.slice(0,t)+i.slice(t+1)}this.updateValue(e,a,null,`delete-back-single`)}else a=this.deleteRange(i,t,n),this.updateValue(e,a,null,`delete-range`);break;case`Home`:e.preventDefault(),q(this.min)&&this.updateModel(e,this.min);break;case`End`:e.preventDefault(),q(this.max)&&this.updateModel(e,this.max)}}}},onInputKeyPress:function(e){if(!this.readonly){var t=e.key,n=this.isDecimalSign(t),r=this.isMinusSign(t);e.code!==`Enter`&&e.preventDefault(),(Number(t)>=0&&Number(t)<=9||r||n)&&this.insert(e,t,{isDecimalSign:n,isMinusSign:r})}},onPaste:function(e){if(!(this.readonly||this.disabled)){e.preventDefault();var t=(e.clipboardData||window.clipboardData).getData(`Text`);if(!(this.inputId===`integeronly`&&/[^\\d-]/.test(t))&&t){var n=this.parseValue(t);n!=null&&this.insert(e,n.toString())}}},onClearClick:function(e){this.updateModel(e,null),this.$refs.input.$el.focus()},allowMinusSign:function(){return this.min===null||this.min<0},isMinusSign:function(e){return this._minusSign.test(e)||e===`-`?(this._minusSign.lastIndex=0,!0):!1},isDecimalSign:function(e){var t;return(t=this.locale)!=null&&t.includes(`fr`)&&[`.`,`,`].includes(e)||this._decimal.test(e)?(this._decimal.lastIndex=0,!0):!1},isDecimalMode:function(){return this.mode===`decimal`},getDecimalCharIndexes:function(e){var t=e.search(this._decimal);this._decimal.lastIndex=0;var n=e.replace(this._prefix,``).trim().replace(/\\s/g,``).replace(this._currency,``).search(this._decimal);return this._decimal.lastIndex=0,{decimalCharIndex:t,decimalCharIndexWithoutPrefix:n}},getCharIndexes:function(e){var t=e.search(this._decimal);this._decimal.lastIndex=0;var n=e.search(this._minusSign);this._minusSign.lastIndex=0;var r=e.search(this._suffix);this._suffix.lastIndex=0;var i=e.search(this._currency);return this._currency.lastIndex=0,{decimalCharIndex:t,minusCharIndex:n,suffixCharIndex:r,currencyCharIndex:i}},insert:function(e,t){var n=arguments.length>2&&arguments[2]!==void 0?arguments[2]:{isDecimalSign:!1,isMinusSign:!1},r=t.search(this._minusSign);if(this._minusSign.lastIndex=0,this.allowMinusSign()||r===-1){var i=this.$refs.input.$el.selectionStart,a=this.$refs.input.$el.selectionEnd,o=this.$refs.input.$el.value.trim(),s=this.getCharIndexes(o),c=s.decimalCharIndex,l=s.minusCharIndex,u=s.suffixCharIndex,d=s.currencyCharIndex,f;if(n.isMinusSign){var p=l===-1,m=(this.prefixChar||``).length,h=m>0&&i===m;(i===0||i===d+1||h)&&(f=o,(p||a!==0)&&(f=this.insertText(o,t,0,a)),this.updateValue(e,f,t,`insert`))}else if(n.isDecimalSign)c>0&&i===c?this.updateValue(e,o,t,`insert`):(c>i&&c<a||c===-1&&this.maxFractionDigits)&&(f=this.insertText(o,t,i,a),this.updateValue(e,f,t,`insert`));else{var g=this.numberFormat.resolvedOptions().maximumFractionDigits,_=i===a?`insert`:`range-insert`;if(c>0&&i>c){if(i+t.length-(c+1)<=g){var v=d>=i?d-1:u>=i?u:o.length;f=o.slice(0,i)+t+o.slice(i+t.length,v)+o.slice(v),this.updateValue(e,f,t,_)}}else f=this.insertText(o,t,i,a),this.updateValue(e,f,t,_)}}},insertText:function(e,t,n,r){if((t===`.`?t:t.split(`.`)).length===2){var i=e.slice(n,r).search(this._decimal);return this._decimal.lastIndex=0,i>0?e.slice(0,n)+this.formatValue(t)+e.slice(r):this.formatValue(t)||e}return r-n===e.length?this.formatValue(t):n===0?t+e.slice(r):r===e.length?e.slice(0,n)+t:e.slice(0,n)+t+e.slice(r)},deleteRange:function(e,t,n){return n-t===e.length?``:t===0?e.slice(n):n===e.length?e.slice(0,t):e.slice(0,t)+e.slice(n)},initCursor:function(){var e=this.$refs.input.$el.selectionStart,t=this.$refs.input.$el.value,n=t.length,r=null,i=(this.prefixChar||``).length;t=t.replace(this._prefix,``),e-=i;var a=t.charAt(e);if(this.isNumeralChar(a))return e+i;for(var o=e-1;o>=0;){if(a=t.charAt(o),this.isNumeralChar(a)){r=o+i;break}o--}if(r!==null)this.$refs.input.$el.setSelectionRange(r+1,r+1);else{for(o=e;o<n;){if(a=t.charAt(o),this.isNumeralChar(a)){r=o+i;break}o++}r!==null&&this.$refs.input.$el.setSelectionRange(r,r)}return r||0},onInputClick:function(){var e=this.$refs.input.$el.value;!this.readonly&&e!==Wu()&&this.initCursor()},isNumeralChar:function(e){return e.length===1&&(this._numeral.test(e)||this._decimal.test(e)||this._group.test(e)||this._minusSign.test(e))?(this.resetRegex(),!0):!1},resetRegex:function(){this._numeral.lastIndex=0,this._decimal.lastIndex=0,this._group.lastIndex=0,this._minusSign.lastIndex=0},updateValue:function(e,t,n,r){var i=this.$refs.input.$el.value,a;t!=null&&(a=this.parseValue(t),a=!a&&!this.allowEmpty?0:a,this.updateInput(a,n,r,t),this.handleOnInput(e,i,a))},handleOnInput:function(e,t,n){if(this.isValueChanged(t,n)){var r,i;this.$emit(`input`,{originalEvent:e,value:n,formattedValue:t}),(r=(i=this.formField).onInput)==null||r.call(i,{originalEvent:e,value:n})}},isValueChanged:function(e,t){return t===null&&e!==null||t!=null&&t!==(typeof e==`string`?this.parseValue(e):e)},validateValue:function(e){return e===`-`||e==null?null:this.min!=null&&e<this.min?this.min:this.max!=null&&e>this.max?this.max:e},updateInput:function(e,t,n,r){var i;t||=``;var a=this.$refs.input.$el.value,o=this.formatValue(e),s=a.length;if(o!==r&&(o=this.concatValues(o,r)),s===0){this.$refs.input.$el.value=o,this.$refs.input.$el.setSelectionRange(0,0);var c=this.initCursor()+t.length;this.$refs.input.$el.setSelectionRange(c,c)}else{var l=this.$refs.input.$el.selectionStart,u=this.$refs.input.$el.selectionEnd;this.$refs.input.$el.value=o;var d=o.length;if(n===`range-insert`){var f=this.parseValue((a||``).slice(0,l)),p=(f===null?``:f.toString()).split(``).join(`(${this.groupChar})?`),m=new RegExp(p,`g`);m.test(o);var h=t.split(``).join(`(${this.groupChar})?`),g=new RegExp(h,`g`);g.test(o.slice(m.lastIndex)),u=m.lastIndex+g.lastIndex,this.$refs.input.$el.setSelectionRange(u,u)}else if(d===s)n===`insert`||n===`delete-back-single`?this.$refs.input.$el.setSelectionRange(u+1,u+1):n===`delete-single`?this.$refs.input.$el.setSelectionRange(u-1,u-1):(n===`delete-range`||n===`spin`)&&this.$refs.input.$el.setSelectionRange(u,u);else if(n===`delete-back-single`){var _=a.charAt(u-1),v=a.charAt(u),y=s-d,b=this._group.test(v);b&&y===1?u+=1:!b&&this.isNumeralChar(_)&&(u+=-1*y+1),this._group.lastIndex=0,this.$refs.input.$el.setSelectionRange(u,u)}else if(a===`-`&&n===`insert`){this.$refs.input.$el.setSelectionRange(0,0);var x=this.initCursor()+t.length+1;this.$refs.input.$el.setSelectionRange(x,x)}else u+=d-s,this.$refs.input.$el.setSelectionRange(u,u)}this.$refs.input.$el.setAttribute(`aria-valuenow`,e),(i=this.$refs.clearIcon)!=null&&(i=i.$el)!=null&&i.style&&(this.$refs.clearIcon.$el.style.display=xl(o)?`none`:`block`)},concatValues:function(e,t){if(e&&t){var n=t.search(this._decimal);return this._decimal.lastIndex=0,this.suffixChar?n===-1?e:e.replace(this.suffixChar,``).split(this._decimal)[0]+t.replace(this.suffixChar,``).slice(n)+this.suffixChar:n===-1?e:e.split(this._decimal)[0]+t.slice(n)}return e},getDecimalLength:function(e){if(e){var t=e.split(this._decimal);if(t.length===2)return t[1].replace(this._suffix,``).trim().replace(/\\s/g,``).replace(this._currency,``).length}return 0},updateModel:function(e,t){this.writeValue(t,e)},onInputFocus:function(e){this.focused=!0,!this.disabled&&!this.readonly&&this.$refs.input.$el.value!==Wu()&&this.highlightOnFocus&&e.target.select(),this.$emit(`focus`,e)},onInputBlur:function(e){var t,n;this.focused=!1;var r=e.target,i=this.validateValue(this.parseValue(r.value));this.$emit(`blur`,{originalEvent:e,value:r.value}),(t=(n=this.formField).onBlur)==null||t.call(n,e),r.value=this.formatValue(i),r.setAttribute(`aria-valuenow`,i),this.updateModel(e,i),!this.disabled&&!this.readonly&&this.highlightOnFocus&&Ou()},clearTimer:function(){this.timer&&clearTimeout(this.timer)},maxBoundry:function(){return this.d_value>=this.max},minBoundry:function(){return this.d_value<=this.min}},computed:{upButtonListeners:function(){var e=this;return{mousedown:function(t){return e.onUpButtonMouseDown(t)},mouseup:function(t){return e.onUpButtonMouseUp(t)},mouseleave:function(t){return e.onUpButtonMouseLeave(t)},keydown:function(t){return e.onUpButtonKeyDown(t)},keyup:function(t){return e.onUpButtonKeyUp(t)}}},downButtonListeners:function(){var e=this;return{mousedown:function(t){return e.onDownButtonMouseDown(t)},mouseup:function(t){return e.onDownButtonMouseUp(t)},mouseleave:function(t){return e.onDownButtonMouseLeave(t)},keydown:function(t){return e.onDownButtonKeyDown(t)},keyup:function(t){return e.onDownButtonKeyUp(t)}}},formattedValue:function(){var e=!this.d_value&&!this.allowEmpty?0:this.d_value;return this.formatValue(e)},getFormatter:function(){return this.numberFormat},dataP:function(){return Kl(yv(yv({invalid:this.$invalid,fluid:this.$fluid,filled:this.$variant===`filled`},this.size,this.size),this.buttonLayout,this.showButtons&&this.buttonLayout))}},components:{InputText:$1,AngleUp:fv,AngleDown:uv,Times:p1}},kv=[`data-p`],Av=[`data-p`],jv=[`disabled`,`data-p`],Mv=[`disabled`,`data-p`],Nv=[`disabled`,`data-p`],Pv=[`disabled`,`data-p`];Ov.render=function(e,t,n,r,i,a){var o=ri(`InputText`),s=ri(`Times`);return L(),R(`span`,W({class:e.cx(`root`)},e.ptmi(`root`),{\"data-p\":a.dataP}),[V(o,{ref:`input`,id:e.inputId,name:e.$formName,formControl:{novalidate:!0},role:`spinbutton`,class:ve([e.cx(`pcInputText`),e.inputClass]),style:pe(e.inputStyle),defaultValue:a.formattedValue,\"aria-valuemin\":e.min,\"aria-valuemax\":e.max,\"aria-valuenow\":e.d_value,inputmode:e.mode===`decimal`&&!e.minFractionDigits?`numeric`:`decimal`,disabled:e.disabled,readonly:e.readonly,placeholder:e.placeholder,\"aria-labelledby\":e.ariaLabelledby,\"aria-label\":e.ariaLabel,required:e.required,size:e.size,invalid:e.$invalid,variant:e.variant,onInput:a.onUserInput,onKeydown:a.onInputKeyDown,onKeypress:a.onInputKeyPress,onCompositionstart:a.onInputCompositionStart,onCompositionend:a.onInputCompositionEnd,onPaste:a.onPaste,onClick:a.onInputClick,onFocus:a.onInputFocus,onBlur:a.onInputBlur,pt:e.ptm(`pcInputText`),unstyled:e.unstyled,\"data-p\":a.dataP},null,8,`id.name.class.style.defaultValue.aria-valuemin.aria-valuemax.aria-valuenow.inputmode.disabled.readonly.placeholder.aria-labelledby.aria-label.required.size.invalid.variant.onInput.onKeydown.onKeypress.onCompositionstart.onCompositionend.onPaste.onClick.onFocus.onBlur.pt.unstyled.data-p`.split(`.`)),e.showClear&&e.buttonLayout!==`vertical`?F(e.$slots,`clearicon`,{class:ve(e.cx(`clearIcon`)),clearCallback:a.onClearClick},function(){return[V(s,W({ref:`clearIcon`,class:[e.cx(`clearIcon`)],onClick:a.onClearClick},e.ptm(`clearIcon`)),null,16,[`class`,`onClick`])]},void 0,0):U(``,!0),e.showButtons&&e.buttonLayout===`stacked`?(L(),R(`span`,W({key:1,class:e.cx(`buttonGroup`)},e.ptm(`buttonGroup`),{\"data-p\":a.dataP}),[F(e.$slots,`incrementbutton`,{listeners:a.upButtonListeners},function(){return[B(`button`,W({class:[e.cx(`incrementButton`),e.incrementButtonClass]},fi(a.upButtonListeners,!0),{disabled:e.disabled,tabindex:-1,\"aria-hidden\":`true`,type:`button`},e.ptm(`incrementButton`),{\"data-p\":a.dataP}),[F(e.$slots,`incrementicon`,{},function(){return[(L(),z(ai(e.incrementIcon?`span`:`AngleUp`),W({class:e.incrementIcon},e.ptm(`incrementIcon`),{\"data-pc-section\":`incrementicon`}),null,16,[`class`]))]})],16,jv)]}),F(e.$slots,`decrementbutton`,{listeners:a.downButtonListeners},function(){return[B(`button`,W({class:[e.cx(`decrementButton`),e.decrementButtonClass]},fi(a.downButtonListeners,!0),{disabled:e.disabled,tabindex:-1,\"aria-hidden\":`true`,type:`button`},e.ptm(`decrementButton`),{\"data-p\":a.dataP}),[F(e.$slots,`decrementicon`,{},function(){return[(L(),z(ai(e.decrementIcon?`span`:`AngleDown`),W({class:e.decrementIcon},e.ptm(`decrementIcon`),{\"data-pc-section\":`decrementicon`}),null,16,[`class`]))]})],16,Mv)]})],16,Av)):U(``,!0),F(e.$slots,`incrementbutton`,{listeners:a.upButtonListeners},function(){return[e.showButtons&&e.buttonLayout!==`stacked`?(L(),R(`button`,W({key:0,class:[e.cx(`incrementButton`),e.incrementButtonClass]},fi(a.upButtonListeners,!0),{disabled:e.disabled,tabindex:-1,\"aria-hidden\":`true`,type:`button`},e.ptm(`incrementButton`),{\"data-p\":a.dataP}),[F(e.$slots,`incrementicon`,{},function(){return[(L(),z(ai(e.incrementIcon?`span`:`AngleUp`),W({class:e.incrementIcon},e.ptm(`incrementIcon`),{\"data-pc-section\":`incrementicon`}),null,16,[`class`]))]})],16,Nv)):U(``,!0)]}),F(e.$slots,`decrementbutton`,{listeners:a.downButtonListeners},function(){return[e.showButtons&&e.buttonLayout!==`stacked`?(L(),R(`button`,W({key:0,class:[e.cx(`decrementButton`),e.decrementButtonClass]},fi(a.downButtonListeners,!0),{disabled:e.disabled,tabindex:-1,\"aria-hidden\":`true`,type:`button`},e.ptm(`decrementButton`),{\"data-p\":a.dataP}),[F(e.$slots,`decrementicon`,{},function(){return[(L(),z(ai(e.decrementIcon?`span`:`AngleDown`),W({class:e.decrementIcon},e.ptm(`decrementIcon`),{\"data-pc-section\":`decrementicon`}),null,16,[`class`]))]})],16,Pv)):U(``,!0)]})],16,kv)};var Fv={info:5e3,success:5e3,warn:8e3,error:0},Iv=Kt({list:[]}),Lv=new Map,Rv=new Map,zv=new Set,Bv=1,Vv=typeof document<`u`,Hv=()=>!Vv||document.visibilityState!==`hidden`&&(typeof document.hasFocus!=`function`||document.hasFocus()),Uv=Hv();function Wv(e){let t=Lv.get(e),n=Rv.get(e);t&&n&&(clearTimeout(t),Lv.delete(e),n.ms=Math.max(1e3,n.ms-(Date.now()-n.since)))}function Gv(e){let t=Rv.get(e);t&&!Lv.has(e)&&!zv.has(e)&&Uv&&(t.since=Date.now(),Lv.set(e,setTimeout(()=>qv(e),t.ms)))}function Kv(){let e=Hv();if(e!==Uv){Uv=e;for(let e of[...Rv.keys()])(Uv?Gv:Wv)(e)}}Vv&&typeof window<`u`&&(document.addEventListener(`visibilitychange`,Kv),window.addEventListener(`focus`,Kv),window.addEventListener(`blur`,Kv),window.addEventListener(`pointerdown`,Kv,!0),window.addEventListener(`keydown`,Kv,!0));function qv(e){clearTimeout(Lv.get(e)),Lv.delete(e),Rv.delete(e),zv.delete(e),Iv.list=Iv.list.filter(t=>t.id!==e)}function Jv(e){zv.add(e),Wv(e)}function Yv(e){zv.delete(e),Gv(e)}function Xv(e){let t=e.tone??`info`,n=t===`error`?0:e.timeout??(e.action?Math.max(8e3,Fv[t]):Fv[t]),r=e.key?Iv.list.find(t=>t.key===e.key):void 0;for(r&&qv(r.id);Iv.list.length>=4;)qv((Iv.list.find(e=>e.tone!==`error`&&!e.action)??Iv.list[0]).id);let i=Bv++;return Iv.list=[...Iv.list,{id:i,tone:t,title:e.title,body:e.body,action:e.action,key:e.key,timeout:n}],n>0&&(Rv.set(i,{ms:n,since:Date.now()}),Gv(i)),i}var Zv=Jt(Iv),Qv=[`data-position`,`aria-label`],$v=[`data-toast-id`,`data-tone`,`data-toast-tone`,`role`,`aria-live`,`onMouseenter`,`onMouseleave`,`onFocusin`,`onFocusout`],ey={class:`oui-toast-text`},ty={key:0,class:`oui-toast-body`},ny=[`onClick`],ry=[`aria-label`,`title`,`onClick`],iy=P({__name:`OuiToastHost`,props:{closeLabel:{},label:{},position:{}},setup(e){let t=e,n={info:`info`,success:`success`,warn:`warn`,error:`danger`},r={info:cg,success:eg,warn:fg,error:ig},i=new Map;function a(e,t){Jv(e);let n=t.relatedTarget;n instanceof HTMLElement&&!t.currentTarget.contains(n)&&i.set(e,n)}function o(e,t){let n=t.currentTarget;queueMicrotask(()=>{!n.matches(`:hover`)&&!n.contains(document.activeElement)&&Yv(e)})}function s(e,t){try{t()}finally{qv(e)}}return Qn(()=>Zv.list.map(e=>e.id),e=>{let t=document.activeElement instanceof HTMLElement?document.activeElement.closest(`[data-toast-id]`):null,n=Number(t?.dataset.toastId);if(t&&!e.includes(n)){let e=i.get(n),t=e?.isConnected?e:document.querySelector(`main, #app`);t&&!t.hasAttribute(`tabindex`)&&!t.matches(`a[href], button, input, select, textarea`)&&t.setAttribute(`tabindex`,`-1`),t?.focus({preventScroll:!0})}for(let t of i.keys())e.includes(t)||i.delete(t)},{flush:`sync`}),(e,i)=>(L(),R(`section`,{class:`oui-toasts`,\"data-position\":t.position??`bottom-right`,\"aria-label\":t.label??M(Th)().common.notifications},[V(Ms,{name:`oui-toast`},{default:N(()=>[(L(!0),R(I,null,li(M(Zv).list,e=>(L(),R(`div`,{key:e.id,class:ve([`oui-toast`,{\"oui-toast-compact\":e.action&&M(Zv).list.length>=3}]),\"data-toast-id\":e.id,\"data-tone\":n[e.tone],\"data-toast-tone\":e.tone,role:e.tone===`error`?`alert`:`status`,\"aria-live\":e.tone===`error`?`assertive`:`polite`,\"aria-atomic\":`true`,onMouseenter:t=>M(Jv)(e.id),onMouseleave:t=>o(e.id,t),onFocusin:t=>a(e.id,t),onFocusout:t=>o(e.id,t)},[V(Lh,{icon:r[e.tone],size:14,tile:``,tone:n[e.tone]},null,8,[`icon`,`tone`]),B(`p`,ey,[B(`strong`,null,O(e.title),1),e.body?(L(),R(`span`,ty,O(` `+e.body),1)):U(``,!0)]),e.action?(L(),R(`button`,{key:0,type:`button`,class:`oui-toast-action`,onClick:t=>s(e.id,e.action.run)},O(e.action.label),9,ny)):U(``,!0),B(`button`,{type:`button`,class:`oui-toast-close`,\"aria-label\":t.closeLabel??M(Th)().common.close,title:t.closeLabel??M(Th)().common.close,onClick:t=>M(qv)(e.id)},[V(Lh,{icon:M(pg),size:14},null,8,[`icon`])],8,ry)],42,$v))),128))]),_:1})],8,Qv))}}),ay=Symbol(`organizer`);function oy(){let e=qn(ay);if(!e)throw Error(`Organizer store is not provided`);return e}var sy=J.extend({name:`message`,style:`\n"
    "    .p-message {\n"
    "        display: grid;\n"
    "        grid-template-rows: 1fr;\n"
    "        border-radius: dt('message.border.radius');\n"
    "        outline-width: dt('message.border.width');\n"
    "        outline-style: solid;\n"
    "    }\n"
    "\n"
    "    .p-message-content-wrapper {\n"
    "        min-height: 0;\n"
    "    }\n"
    "\n"
    "    .p-message-content {\n"
    "        display: flex;\n"
    "        align-items: center;\n"
    "        padding: dt('message.content.padding');\n"
    "        gap: dt('message.content.gap');\n"
    "    }\n"
    "\n"
    "    .p-message-close-button {\n"
    "        display: flex;\n"
    "        align-items: center;\n"
    "        justify-content: center;\n"
    "        flex-shrink: 0;\n"
    "        margin-inline-start: auto;\n"
    "        overflow: hidden;\n"
    "        position: relative;\n"
    "        width: dt('message.close.button.width');\n"
    "        height: dt('message.close.button.height');\n"
    "        border-radius: dt('message.close.button.border.radius');\n"
    "        background: transparent;\n"
    "        transition:\n"
    "            background dt('message.transition.duration'),\n"
    "            color dt('message.transition.duration'),\n"
    "            outline-color dt('message.transition.duration'),\n"
    "            box-shadow dt('message.transition.duration'),\n"
    "            opacity 0.3s;\n"
    "        outline-color: transparent;\n"
    "        color: inherit;\n"
    "        padding: 0;\n"
    "        border: none;\n"
    "        cursor: pointer;\n"
    "        user-select: none;\n"
    "    }\n"
    "\n"
    "    .p-message-close-button svg,\n"
    "    .p-message-close-button i {\n"
    "        font-size: dt('message.close.icon.size');\n"
    "        width: dt('message.close.icon.size');\n"
    "        height: dt('message.close.icon.size');\n"
    "    }\n"
    "\n"
    "    .p-message-close-button:focus-visible {\n"
    "        outline-width: dt('message.close.button.focus.ring.width');\n"
    "        outline-style: dt('message.close.button.focus.ring.style');\n"
    "        outline-offset: dt('message.close.button.focus.ring.offset');\n"
    "    }\n"
    "\n"
    "    .p-message-info {\n"
    "        background: dt('message.info.background');\n"
    "        outline-color: dt('message.info.border.color');\n"
    "        color: dt('message.info.color');\n"
    "        box-shadow: dt('message.info.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-info .p-message-close-button:focus-visible {\n"
    "        outline-color: dt('message.info.close.button.focus.ring.color');\n"
    "        box-shadow: dt('message.info.close.button.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-info .p-message-close-button:hover {\n"
    "        background: dt('message.info.close.button.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-message-info.p-message-outlined {\n"
    "        color: dt('message.info.outlined.color');\n"
    "        outline-color: dt('message.info.outlined.border.color');\n"
    "    }\n"
    "\n"
    "    .p-message-info.p-message-simple {\n"
    "        color: dt('message.info.simple.color');\n"
    "    }\n"
    "\n"
    "    .p-message-success {\n"
    "        background: dt('message.success.background');\n"
    "        outline-color: dt('message.success.border.color');\n"
    "        color: dt('message.success.color');\n"
    "        box-shadow: dt('message.success.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-success .p-message-close-button:focus-visible {\n"
    "        outline-color: dt('message.success.close.button.focus.ring.color');\n"
    "        box-shadow: dt('message.success.close.button.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-success .p-message-close-button:hover {\n"
    "        background: dt('message.success.close.button.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-message-success.p-message-outlined {\n"
    "        color: dt('message.success.outlined.color');\n"
    "        outline-color: dt('message.success.outlined.border.color');\n"
    "    }\n"
    "\n"
    "    .p-message-success.p-message-simple {\n"
    "        color: dt('message.success.simple.color');\n"
    "    }\n"
    "\n"
    "    .p-message-warn {\n"
    "        background: dt('message.warn.background');\n"
    "        outline-color: dt('message.warn.border.color');\n"
    "        color: dt('message.warn.color');\n"
    "        box-shadow: dt('message.warn.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-warn .p-message-close-button:focus-visible {\n"
    "        outline-color: dt('message.warn.close.button.focus.ring.color');\n"
    "        box-shadow: dt('message.warn.close.button.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-warn .p-message-close-button:hover {\n"
    "        background: dt('message.warn.close.button.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-message-warn.p-message-outlined {\n"
    "        color: dt('message.warn.outlined.color');\n"
    "        outline-color: dt('message.warn.outlined.border.color');\n"
    "    }\n"
    "\n"
    "    .p-message-warn.p-message-simple {\n"
    "        color: dt('message.warn.simple.color');\n"
    "    }\n"
    "\n"
    "    .p-message-error {\n"
    "        background: dt('message.error.background');\n"
    "        outline-color: dt('message.error.border.color');\n"
    "        color: dt('message.error.color');\n"
    "        box-shadow: dt('message.error.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-error .p-message-close-button:focus-visible {\n"
    "        outline-color: dt('message.error.close.button.focus.ring.color');\n"
    "        box-shadow: dt('message.error.close.button.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-error .p-message-close-button:hover {\n"
    "        background: dt('message.error.close.button.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-message-error.p-message-outlined {\n"
    "        color: dt('message.error.outlined.color');\n"
    "        outline-color: dt('message.error.outlined.border.color');\n"
    "    }\n"
    "\n"
    "    .p-message-error.p-message-simple {\n"
    "        color: dt('message.error.simple.color');\n"
    "    }\n"
    "\n"
    "    .p-message-secondary {\n"
    "        background: dt('message.secondary.background');\n"
    "        outline-color: dt('message.secondary.border.color');\n"
    "        color: dt('message.secondary.color');\n"
    "        box-shadow: dt('message.secondary.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-secondary .p-message-close-button:focus-visible {\n"
    "        outline-color: dt('message.secondary.close.button.focus.ring.color');\n"
    "        box-shadow: dt('message.secondary.close.button.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-secondary .p-message-close-button:hover {\n"
    "        background: dt('message.secondary.close.button.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-message-secondary.p-message-outlined {\n"
    "        color: dt('message.secondary.outlined.color');\n"
    "        outline-color: dt('message.secondary.outlined.border.color');\n"
    "    }\n"
    "\n"
    "    .p-message-secondary.p-message-simple {\n"
    "        color: dt('message.secondary.simple.color');\n"
    "    }\n"
    "\n"
    "    .p-message-contrast {\n"
    "        background: dt('message.contrast.background');\n"
    "        outline-color: dt('message.contrast.border.color');\n"
    "        color: dt('message.contrast.color');\n"
    "        box-shadow: dt('message.contrast.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-contrast .p-message-close-button:focus-visible {\n"
    "        outline-color: dt('message.contrast.close.button.focus.ring.color');\n"
    "        box-shadow: dt('message.contrast.close.button.focus.ring.shadow');\n"
    "    }\n"
    "\n"
    "    .p-message-contrast .p-message-close-button:hover {\n"
    "        background: dt('message.contrast.close.button.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-message-contrast.p-message-outlined {\n"
    "        color: dt('message.contrast.outlined.color');\n"
    "        outline-color: dt('message.contrast.outlined.border.color');\n"
    "    }\n"
    "\n"
    "    .p-message-contrast.p-message-simple {\n"
    "        color: dt('message.contrast.simple.color');\n"
    "    }\n"
    "\n"
    "    .p-message-text {\n"
    "        font-size: dt('message.text.font.size');\n"
    "        font-weight: dt('message.text.font.weight');\n"
    "    }\n"
    "\n"
    "    .p-message-icon {\n"
    "        display: inline-flex;\n"
    "    }\n"
    "\n"
    "    .p-message-icon,\n"
    "    .p-message-icon svg,\n"
    "    .p-message-icon i {\n"
    "        flex-shrink: 0;\n"
    "        font-size: dt('message.icon.size');\n"
    "        width: dt('message.icon.size');\n"
    "        height: dt('message.icon.size');\n"
    "    }\n"
    "\n"
    "    .p-message-sm .p-message-content {\n"
    "        padding: dt('message.content.sm.padding');\n"
    "    }\n"
    "\n"
    "    .p-message-sm .p-message-text {\n"
    "        font-size: dt('message.text.sm.font.size');\n"
    "    }\n"
    "\n"
    "    .p-message-sm .p-message-icon,\n"
    "    .p-message-sm .p-message-icon svg,\n"
    "    .p-message-sm .p-message-icon i {\n"
    "        font-size: dt('message.icon.sm.size');\n"
    "        width: dt('message.icon.sm.size');\n"
    "        height: dt('message.icon.sm.size');\n"
    "    }\n"
    "\n"
    "    .p-message-sm .p-message-close-button svg,\n"
    "    .p-message-sm .p-message-close-button i {\n"
    "        width: dt('message.close.icon.sm.size');\n"
    "        height: dt('message.close.icon.sm.size');\n"
    "    }\n"
    "\n"
    "    .p-message-lg .p-message-content {\n"
    "        padding: dt('message.content.lg.padding');\n"
    "    }\n"
    "\n"
    "    .p-message-lg .p-message-text {\n"
    "        font-size: dt('message.text.lg.font.size');\n"
    "    }\n"
    "\n"
    "    .p-message-lg .p-message-icon,\n"
    "    .p-message-lg .p-message-icon svg,\n"
    "    .p-message-lg .p-message-icon i {\n"
    "        font-size: dt('message.icon.lg.size');\n"
    "        width: dt('message.icon.lg.size');\n"
    "        height: dt('message.icon.lg.size');\n"
    "    }\n"
    "\n"
    "    .p-message-lg .p-message-close-button svg,\n"
    "    .p-message-lg .p-message-close-button i {\n"
    "        font-size: dt('message.close.icon.lg.size');\n"
    "        width: dt('message.close.icon.lg.size');\n"
    "        height: dt('message.close.icon.lg.size');\n"
    "    }\n"
    "\n"
    "    .p-message-outlined {\n"
    "        background: transparent;\n"
    "        outline-width: dt('message.outlined.border.width');\n"
    "    }\n"
    "\n"
    "    .p-message-simple {\n"
    "        background: transparent;\n"
    "        outline-color: transparent;\n"
    "        box-shadow: none;\n"
    "    }\n"
    "\n"
    "    .p-message-simple .p-message-content {\n"
    "        padding: dt('message.simple.content.padding');\n"
    "    }\n"
    "\n"
    "    .p-message-outlined .p-message-close-button:hover,\n"
    "    .p-message-simple .p-message-close-button:hover {\n"
    "        background: transparent;\n"
    "    }\n"
    "\n"
    "    .p-message-enter-active {\n"
    "        animation: p-animate-message-enter 0.3s ease-out forwards;\n"
    "        overflow: hidden;\n"
    "    }\n"
    "\n"
    "    .p-message-leave-active {\n"
    "        animation: p-animate-message-leave 0.15s ease-in forwards;\n"
    "        overflow: hidden;\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-message-enter {\n"
    "        from {\n"
    "            opacity: 0;\n"
    "            grid-template-rows: 0fr;\n"
    "        }\n"
    "        to {\n"
    "            opacity: 1;\n"
    "            grid-template-rows: 1fr;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    @keyframes p-animate-message-leave {\n"
    "        from {\n"
    "            opacity: 1;\n"
    "            grid-template-rows: 1fr;\n"
    "        }\n"
    "        to {\n"
    "            opacity: 0;\n"
    "            margin: 0;\n"
    "            grid-template-rows: 0fr;\n"
    "        }\n"
    "    }\n"
    "`,classes:{root:function(e){var t=e.props;return[`p-message p-component p-message-`+t.severity,{\"p-message-outlined\":t.variant===`outlined`,\"p-message-simple\":t.variant===`simple`,\"p-message-sm\":t.size===`small`,\"p-message-lg\":t.size===`large`}]},contentWrapper:`p-message-content-wrapper`,content:`p-message-content`,icon:`p-message-icon`,text:`p-message-text`,closeButton:`p-message-close-button`,closeIcon:`p-message-close-icon`}}),cy={name:`BaseMessage`,extends:v_,props:{severity:{type:String,default:`info`},closable:{type:Boolean,default:!1},life:{type:Number,default:null},icon:{type:String,default:void 0},closeIcon:{type:String,default:void 0},closeButtonProps:{type:null,default:null},size:{type:String,default:null},variant:{type:String,default:null}},style:sy,provide:function(){return{$pcMessage:this,$parentInstance:this}}};function ly(e){\"@babel/helpers - typeof\";return ly=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},ly(e)}function uy(e,t,n){return(t=dy(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function dy(e){var t=fy(e,`string`);return ly(t)==`symbol`?t:t+``}function fy(e,t){if(ly(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(ly(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var py={name:`Message`,extends:cy,inheritAttrs:!1,emits:[`close`,`life-end`],timeout:null,data:function(){return{visible:!0}},mounted:function(){var e=this;this.life&&setTimeout(function(){e.visible=!1,e.$emit(`life-end`)},this.life)},methods:{close:function(e){this.visible=!1,this.$emit(`close`,e)}},computed:{closeAriaLabel:function(){return this.$primevue.config.locale.aria?this.$primevue.config.locale.aria.close:void 0},dataP:function(){return Kl(uy(uy({outlined:this.variant===`outlined`,simple:this.variant===`simple`},this.severity,this.severity),this.size,this.size))}},directives:{ripple:Z_},components:{Times:p1}};function my(e){\"@babel/helpers - typeof\";return my=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},my(e)}function hy(e,t){var n=Object.keys(e);if(Object.getOwnPropertySymbols){var r=Object.getOwnPropertySymbols(e);t&&(r=r.filter(function(t){return Object.getOwnPropertyDescriptor(e,t).enumerable})),n.push.apply(n,r)}return n}function gy(e){for(var t=1;t<arguments.length;t++){var n=arguments[t]==null?{}:arguments[t];t%2?hy(Object(n),!0).forEach(function(t){_y(e,t,n[t])}):Object.getOwnPropertyDescriptors?Object.defineProperties(e,Object.getOwnPropertyDescriptors(n)):hy(Object(n)).forEach(function(t){Object.defineProperty(e,t,Object.getOwnPropertyDescriptor(n,t))})}return e}function _y(e,t,n){return(t=vy(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function vy(e){var t=yy(e,`string`);return my(t)==`symbol`?t:t+``}function yy(e,t){if(my(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(my(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var by=[`data-p`],xy=[`data-p`],Sy=[`data-p`],Cy=[`aria-label`,`data-p`],wy=[`data-p`];py.render=function(e,t,n,r,i,a){var o=ri(`Times`),s=oi(`ripple`);return L(),z(Po,W({name:e.pcn(`p-message`),appear:``},e.ptm(`transition`)),{default:N(function(){return[i.visible?(L(),R(`div`,W({key:0,class:e.cx(`root`),role:`alert`,\"aria-live\":`assertive`,\"aria-atomic\":`true`,\"data-p\":a.dataP},e.ptmi(`root`)),[B(`div`,W({class:e.cx(`contentWrapper`)},e.ptm(`contentWrapper`)),[e.$slots.container?F(e.$slots,`container`,{closeCallback:a.close},void 0,void 0,0):(L(),R(`div`,W({key:1,class:e.cx(`content`),\"data-p\":a.dataP},e.ptm(`content`)),[F(e.$slots,`icon`,{class:ve(e.cx(`icon`))},function(){return[(L(),z(ai(e.icon?`span`:null),W({class:[e.cx(`icon`),e.icon],\"data-p\":a.dataP},e.ptm(`icon`)),null,16,[`class`,`data-p`]))]}),e.$slots.default?(L(),R(`div`,W({key:0,class:e.cx(`text`),\"data-p\":a.dataP},e.ptm(`text`)),[F(e.$slots,`default`)],16,Sy)):U(``,!0),e.closable?Wn((L(),R(`button`,W({key:1,class:e.cx(`closeButton`),\"aria-label\":a.closeAriaLabel,type:`button`,onClick:t[0]||=function(e){return a.close(e)},\"data-p\":a.dataP},gy(gy({},e.closeButtonProps),e.ptm(`closeButton`))),[F(e.$slots,`closeicon`,{},function(){return[e.closeIcon?(L(),R(`i`,W({key:0,class:[e.cx(`closeIcon`),e.closeIcon],\"data-p\":a.dataP},e.ptm(`closeIcon`)),null,16,wy)):(L(),z(o,W({key:1,class:[e.cx(`closeIcon`),e.closeIcon],\"data-p\":a.dataP},e.ptm(`closeIcon`)),null,16,[`class`,`data-p`]))]})],16,Cy)),[[s]]):U(``,!0)],16,xy))],16)],16,by)):U(``,!0)]}),_:3},16,[`name`])};var Ty=J.extend({name:`radiobutton`,style:`\n"
    "    .p-radiobutton {\n"
    "        position: relative;\n"
    "        display: inline-flex;\n"
    "        user-select: none;\n"
    "        vertical-align: bottom;\n"
    "        width: dt('radiobutton.width');\n"
    "        height: dt('radiobutton.height');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-input {\n"
    "        cursor: pointer;\n"
    "        appearance: none;\n"
    "        position: absolute;\n"
    "        top: 0;\n"
    "        inset-inline-start: 0;\n"
    "        width: 100%;\n"
    "        height: 100%;\n"
    "        padding: 0;\n"
    "        margin: 0;\n"
    "        opacity: 0;\n"
    "        z-index: 1;\n"
    "        outline: 0 none;\n"
    "        border: 1px solid transparent;\n"
    "        border-radius: 50%;\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-box {\n"
    "        display: flex;\n"
    "        justify-content: center;\n"
    "        align-items: center;\n"
    "        border-radius: 50%;\n"
    "        border: 1px solid dt('radiobutton.border.color');\n"
    "        background: dt('radiobutton.background');\n"
    "        width: dt('radiobutton.width');\n"
    "        height: dt('radiobutton.height');\n"
    "        transition:\n"
    "            background dt('radiobutton.transition.duration'),\n"
    "            color dt('radiobutton.transition.duration'),\n"
    "            border-color dt('radiobutton.transition.duration'),\n"
    "            box-shadow dt('radiobutton.transition.duration'),\n"
    "            outline-color dt('radiobutton.transition.duration');\n"
    "        outline-color: transparent;\n"
    "        box-shadow: dt('radiobutton.shadow');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-icon {\n"
    "        transition-duration: dt('radiobutton.transition.duration');\n"
    "        background: transparent;\n"
    "        font-size: dt('radiobutton.icon.size');\n"
    "        width: dt('radiobutton.icon.size');\n"
    "        height: dt('radiobutton.icon.size');\n"
    "        border-radius: 50%;\n"
    "        backface-visibility: hidden;\n"
    "        transform: translateZ(0) scale(0.1);\n"
    "    }\n"
    "\n"
    "    .p-radiobutton:not(.p-disabled):has(.p-radiobutton-input:hover) .p-radiobutton-box {\n"
    "        border-color: dt('radiobutton.hover.border.color');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-checked .p-radiobutton-box {\n"
    "        border-color: dt('radiobutton.checked.border.color');\n"
    "        background: dt('radiobutton.checked.background');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-checked .p-radiobutton-box .p-radiobutton-icon {\n"
    "        background: dt('radiobutton.icon.checked.color');\n"
    "        transform: translateZ(0) scale(1, 1);\n"
    "        visibility: visible;\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-checked:not(.p-disabled):has(.p-radiobutton-input:hover) .p-radiobutton-box {\n"
    "        border-color: dt('radiobutton.checked.hover.border.color');\n"
    "        background: dt('radiobutton.checked.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton:not(.p-disabled):has(.p-radiobutton-input:hover).p-radiobutton-checked .p-radiobutton-box .p-radiobutton-icon {\n"
    "        background: dt('radiobutton.icon.checked.hover.color');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton:not(.p-disabled):has(.p-radiobutton-input:focus-visible) .p-radiobutton-box {\n"
    "        border-color: dt('radiobutton.focus.border.color');\n"
    "        box-shadow: dt('radiobutton.focus.ring.shadow');\n"
    "        outline: dt('radiobutton.focus.ring.width') dt('radiobutton.focus.ring.style') dt('radiobutton.focus.ring.color');\n"
    "        outline-offset: dt('radiobutton.focus.ring.offset');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-checked:not(.p-disabled):has(.p-radiobutton-input:focus-visible) .p-radiobutton-box {\n"
    "        border-color: dt('radiobutton.checked.focus.border.color');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton.p-invalid > .p-radiobutton-box {\n"
    "        border-color: dt('radiobutton.invalid.border.color');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton.p-variant-filled .p-radiobutton-box {\n"
    "        background: dt('radiobutton.filled.background');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton.p-variant-filled.p-radiobutton-checked .p-radiobutton-box {\n"
    "        background: dt('radiobutton.checked.background');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton.p-variant-filled:not(.p-disabled):has(.p-radiobutton-input:hover).p-radiobutton-checked .p-radiobutton-box {\n"
    "        background: dt('radiobutton.checked.hover.background');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton.p-disabled {\n"
    "        opacity: 1;\n"
    "    }\n"
    "\n"
    "    .p-radiobutton.p-disabled .p-radiobutton-box {\n"
    "        background: dt('radiobutton.disabled.background');\n"
    "        border-color: dt('radiobutton.checked.disabled.border.color');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-checked.p-disabled .p-radiobutton-box .p-radiobutton-icon {\n"
    "        background: dt('radiobutton.icon.disabled.color');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-sm,\n"
    "    .p-radiobutton-sm .p-radiobutton-box {\n"
    "        width: dt('radiobutton.sm.width');\n"
    "        height: dt('radiobutton.sm.height');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-sm .p-radiobutton-icon {\n"
    "        font-size: dt('radiobutton.icon.sm.size');\n"
    "        width: dt('radiobutton.icon.sm.size');\n"
    "        height: dt('radiobutton.icon.sm.size');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-lg,\n"
    "    .p-radiobutton-lg .p-radiobutton-box {\n"
    "        width: dt('radiobutton.lg.width');\n"
    "        height: dt('radiobutton.lg.height');\n"
    "    }\n"
    "\n"
    "    .p-radiobutton-lg .p-radiobutton-icon {\n"
    "        font-size: dt('radiobutton.icon.lg.size');\n"
    "        width: dt('radiobutton.icon.lg.size');\n"
    "        height: dt('radiobutton.icon.lg.size');\n"
    "    }\n"
    "`,classes:{root:function(e){var t=e.instance,n=e.props;return[`p-radiobutton p-component`,{\"p-radiobutton-checked\":t.checked,\"p-disabled\":n.disabled,\"p-invalid\":t.$pcRadioButtonGroup?t.$pcRadioButtonGroup.$invalid:t.$invalid,\"p-variant-filled\":t.$variant===`filled`,\"p-radiobutton-sm p-inputfield-sm\":n.size===`small`,\"p-radiobutton-lg p-inputfield-lg\":n.size===`large`}]},box:`p-radiobutton-box`,input:`p-radiobutton-input`,icon:`p-radiobutton-icon`}}),Ey={name:`BaseRadioButton`,extends:q1,props:{value:null,binary:Boolean,readonly:{type:Boolean,default:!1},tabindex:{type:Number,default:null},inputId:{type:String,default:null},inputClass:{type:[String,Object],default:null},inputStyle:{type:Object,default:null},ariaLabelledby:{type:String,default:null},ariaLabel:{type:String,default:null}},style:Ty,provide:function(){return{$pcRadioButton:this,$parentInstance:this}}};function Dy(e){\"@babel/helpers - typeof\";return Dy=typeof Symbol==`function`&&typeof Symbol.iterator==`symbol`?function(e){return typeof e}:function(e){return e&&typeof Symbol==`function`&&e.constructor===Symbol&&e!==Symbol.prototype?`symbol`:typeof e},Dy(e)}function Oy(e,t,n){return(t=ky(t))in e?Object.defineProperty(e,t,{value:n,enumerable:!0,configurable:!0,writable:!0}):e[t]=n,e}function ky(e){var t=Ay(e,`string`);return Dy(t)==`symbol`?t:t+``}function Ay(e,t){if(Dy(e)!=`object`||!e)return e;var n;if(typeof Symbol<`u`&&(n=e[Symbol.toPrimitive])!==void 0){var r=n.call(e,t);if(Dy(r)!=`object`)return r;throw TypeError(`@@toPrimitive must return a primitive value.`)}return(t===`string`?String:Number)(e)}var jy={name:`RadioButton`,extends:Ey,inheritAttrs:!1,emits:[`change`,`focus`,`blur`],inject:{$pcRadioButtonGroup:{default:void 0}},methods:{getPTOptions:function(e){return(e===`root`?this.ptmi:this.ptm)(e,{context:{checked:this.checked,disabled:this.disabled}})},onChange:function(e){if(!this.disabled&&!this.readonly){var t=this.binary?!this.checked:this.value;this.$pcRadioButtonGroup?this.$pcRadioButtonGroup.writeValue(t,e):this.writeValue(t,e),this.$emit(`change`,e)}},onFocus:function(e){this.$emit(`focus`,e)},onBlur:function(e){var t,n;this.$emit(`blur`,e),(t=(n=this.formField).onBlur)==null||t.call(n,e)}},computed:{groupName:function(){return this.$pcRadioButtonGroup?this.$pcRadioButtonGroup.groupName:this.$formName},checked:function(){var e=this.$pcRadioButtonGroup?this.$pcRadioButtonGroup.d_value:this.d_value;return e!=null&&(this.binary?!!e:El(e,this.value))},dataP:function(){return Kl(Oy({invalid:this.$invalid,checked:this.checked,disabled:this.disabled,filled:this.$variant===`filled`},this.size,this.size))}}},My=[`data-p-checked`,`data-p-disabled`,`data-p`],Ny=[`id`,`value`,`name`,`checked`,`tabindex`,`disabled`,`readonly`,`aria-labelledby`,`aria-label`,`aria-invalid`],Py=[`data-p`],Fy=[`data-p`];jy.render=function(e,t,n,r,i,a){return L(),R(`div`,W({class:e.cx(`root`)},a.getPTOptions(`root`),{\"data-p-checked\":a.checked,\"data-p-disabled\":e.disabled,\"data-p\":a.dataP}),[B(`input`,W({id:e.inputId,type:`radio`,class:[e.cx(`input`),e.inputClass],style:e.inputStyle,value:e.value,name:a.groupName,checked:a.checked,tabindex:e.tabindex,disabled:e.disabled,readonly:e.readonly,\"aria-labelledby\":e.ariaLabelledby,\"aria-label\":e.ariaLabel,\"aria-invalid\":e.invalid||void 0,onFocus:t[0]||=function(){return a.onFocus&&a.onFocus.apply(a,arguments)},onBlur:t[1]||=function(){return a.onBlur&&a.onBlur.apply(a,arguments)},onChange:t[2]||=function(){return a.onChange&&a.onChange.apply(a,arguments)}},a.getPTOptions(`input`)),null,16,Ny),B(`div`,W({class:e.cx(`box`)},a.getPTOptions(`box`),{\"data-p\":a.dataP}),[B(`div`,W({class:e.cx(`icon`)},a.getPTOptions(`icon`),{\"data-p\":a.dataP}),null,16,Fy)],16,Py)],16,My)};var Iy=e=>e>0?Math.max(.1,Math.round(e/1e5)/10):0;function Ly(e,t){let n=n=>e(n)+` `+t(n,`Objekt`,`Objekte`);return{title:`Organizer`,sub:`Shape-Aware Arrange: ordnet und füllt die Platte nach dem Umriss jedes Teils.`,spacingLabel:`Abstand zwischen Teilen`,spacingHelp:`Abstand zwischen dem Umriss jedes Teils (von oben gesehen), dem Rand des Druckbetts und ausgenommenen Bereichen. Wird die Platte nach Objekt gedruckt, kann Orcas Extruder-Freiraum ihn vergrößern; das Ergebnis weist darauf hin.`,goHelp:`Ordnet die Objekte der Platte an und fügt nichts hinzu. Das Ergebnis ist eine neue Datei; Ihr Projekt bleibt unverändert.`,fillHelp:`Ordnet die Originale an und fügt abwechselnd bis zu 300 Kopien der passenden Teile hinzu. Teile ohne Platz werden separat aufgeführt.`,busyHint:`Ein Durchlauf läuft gerade. Warten Sie, bis er fertig ist, oder brechen Sie ihn ab, um diese Einstellungen zu ändern.`,adv:`Erweitert`,advMeta:`Drehung, Kopien`,help:`So funktioniert es`,result:`Ergebnis`,nothingYet:`Noch nichts angeordnet`,nothingYetText:`Anordnen platziert die Objekte der Platte nach ihrem tatsächlichen Umriss. Füllen fügt danach Kopien hinzu, bis nichts mehr passt. Das Ergebnis ist eine neue Datei; Ihr Projekt bleibt unverändert.`,again:`Neue Anordnung`,statusOffline:`Keine Antwort`,statusProblem:`Kein Projekt`,statusReading:`Wird gelesen…`,rotationLabel:`Drehung`,optAuto:`Beliebiger Winkel`,optRight:`Winkel beibehalten oder an Bettachsen ausrichten`,copiesLabel:`Maximale Anzahl Kopien beim Füllen`,copiesHelp:`Füllen endet nach dieser Anzahl von Kopien oder früher, wenn die Platte voll ist. Leer lassen, um die Platte zu füllen (höchstens 300).`,copiesEmpty:`Bis voll`,optKeep:`Nicht drehen`,rotationHelp:`Beliebiger Winkel prüft Ausrichtungen in 1°-Schritten. Die Ausrichtung an den Bettachsen behält den aktuellen Winkel bei oder nutzt 0°, 90°, 180° oder 270° zum Druckbett. Nicht drehen behält den Winkel bei.`,cancel:`Abbrechen`,cancelPending:`Wird abgebrochen…`,open:`In OrcaSlicer öffnen`,openAgain:`Erneut öffnen`,copy:`Pfad kopieren`,retry:`Erneut versuchen`,retrying:`Neuer Versuch…`,foot:`Rand (Brim), Stützen und Umrandung sind nicht eingerechnet. Prüfen Sie die Platte vor dem Drucken.`,barLabel:`Fortschritt`,loadingLabel:`Projekt wird geladen`,go:e=>`Platte `+e.plate+` anordnen`,fill:e=>`Platte `+e.plate+` füllen`,goNone:`Aktuelle Platte anordnen`,fillNone:`Aktuelle Platte füllen`,untitled:`unbenannt`,untitledProject:`Unbenanntes Projekt`,ref:e=>e.name+`, Platte `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · Platte `+e.plate+` ausgewählt`+(e.objects==null?``:` · `+n(e.objects)+` im Projekt`),ctxProblem:`Das Projekt konnte nicht gelesen werden. Öffnen Sie ein Projekt in OrcaSlicer und versuchen Sie es erneut.`,reading:`Projekt wird gelesen…`,emptyProject:`Im Projekt wurden keine Objekte gefunden. Legen Sie zuerst Teile auf eine Platte.`,starting:`Wird gestartet…`,spacingErr:`Geben Sie einen Abstand von 0 mm oder mehr ein.`,spacingPasteErr:`Fügen Sie eine Zahl in Millimetern mit bis zu drei Nachkommastellen ein. Als Einheit ist nur mm zulässig.`,stale:e=>`Der Durchlauf unten gehört zu `+e.ref+`, nicht zur aktuellen Auswahl.`,offline:`Organizer antwortet nicht.`,offlineHelp:`Prüfen Sie, ob es in OrcaSlicer unter Plugins aktiviert ist. Es wird automatisch erneut versucht.`,bridgeMissing:`Warten auf die Verbindung mit OrcaSlicer. Öffnen Sie Organizer in OrcaSlicer. Die Verbindung wird automatisch wiederhergestellt.`,launchMissing:`Das Plugin hat den Start nicht bestätigt. Prüfen Sie vor einem erneuten Start die gespeicherten Kopien.`,checkRun:`Status prüfen`,phase:{read:`Projekt wird gelesen…`,footprint:`Umrisse der Teile werden gemessen`,place:`Teile werden platziert`,patterns:`Wiederholmuster werden ausprobiert`,fill:`Kopien werden hinzugefügt`},plateLabel:e=>`Platte `+e.plate,countShort:t=>e(t.i+1)+` von `+e(t.n),count:n=>n.n==null?e(n.count??0)+` `+t(n.count??0,`Kopie`,`Kopien`)+` hinzugefügt`:e(n.i+1)+` von `+e(n.n)+(n.subject?` · `+n.subject:``),cancelling:e=>e.ref+`: wird abgebrochen…`,cancelled:e=>e.ref+`: abgebrochen. Es wurde keine angeordnete Kopie gespeichert oder geöffnet.`,cancelRemaining:e=>e.ref+`: abgebrochen. Eine temporäre Datei ist noch vorhanden unter`,retryCleanup:`Datei erneut löschen`,saving:e=>e.ref+`: angeordnete Kopie wird gespeichert…`,act:{arrange:`Anordnen`,fill:`Füllen`},failed:e=>e.ref+`: `+e.act+` ist fehlgeschlagen.`,startFailed:e=>`Start nicht möglich: `+e.why,next:`Nächster Schritt: `,detailsLabel:`Technische Details`,detailsCopy:`Kopieren`,detailsCopied:`Kopiert`,err:{bad_number:[`Der Abstand muss eine Zahl von 0 mm oder mehr sein.`,`Geben Sie einen Wert wie 2 ein und versuchen Sie es erneut.`],bad_step:[`Der Drehschritt muss eine Zahl von 0° oder mehr sein.`,`Verwenden Sie einen Schritt wie 15, oder 0, um die Ausrichtung jedes Teils beizubehalten, und versuchen Sie es erneut.`],bad_res:[`Die Rastergröße muss eine Zahl über 0 mm sein.`,`Verwenden Sie eine Rastergröße wie `+e(.5)+` und versuchen Sie es erneut.`],bad_copies:t=>[`Die Anzahl der Kopien muss eine ganze Zahl von 1 bis `+e(t.max)+` sein.`,`Geben Sie eine Anzahl wie 10 ein, oder lassen Sie das Feld leer, um die Platte zu füllen, und versuchen Sie es erneut.`],bad_rotation:[`Die Drehung kann den Winkel beibehalten, an den Bettachsen ausrichten oder jeden Winkel zulassen.`,`Wählen Sie eine der drei Optionen.`],selection_changed:[`Das ausgewählte Projekt oder die Platte hat sich geändert.`,`Prüfen Sie die aktuelle Auswahl und klicken Sie erneut.`],no_model:[`Die Projektdatei enthält kein 3D-Modell.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],bad_unit:e=>[`Das Projekt verwendet `+e.unit+` als Einheit; angeordnet werden kann nur in Millimetern.`,`Wandeln Sie das Modell in OrcaSlicer in Millimeter um, speichern Sie es und versuchen Sie es noch einmal.`],no_build:[`Die Projektdatei enthält keinen Build-Abschnitt.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],bad_settings:e=>[e.whole?`Die Projektdatei enthält eine Einstellung, die keine Zahl ist.`:`Das Projekt enthält eine ungültige Einstellung.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],build_layout:[`Der Aufbau der Projektdatei lässt sich nicht sicher bearbeiten.`,`Speichern Sie das Projekt erneut in OrcaSlicer (dabei wird die Datei neu geschrieben) und versuchen Sie es noch einmal.`],plate_missing:e=>[`Platte `+e.plate+` steht nicht in der Plattenliste des Projekts.`,`Wählen Sie eine vorhandene Platte und versuchen Sie es noch einmal.`],plate_gone:e=>[`Platte `+e.plate+` gibt es nicht: Das Projekt hat `+e.plates+` `+t(e.plates,`Platte`,`Platten`)+`.`,`Wählen Sie eine der vorhandenen Platten und versuchen Sie es noch einmal.`],plate_locked:e=>[`Platte `+e.plate+` ist in OrcaSlicer gesperrt.`,`Entsperren Sie die Platte in OrcaSlicer und versuchen Sie es noch einmal.`],plate_empty:e=>[`Platte `+e.plate+` enthält keine druckbaren Objekte.`,`Wählen Sie eine andere Platte oder legen Sie Teile auf diese.`],bed_small:t=>[`Das Druckbett ist kleiner als das Raster von `+e(t.res)+` mm, mit dem Teile platziert werden.`,`Prüfen Sie die Druckbettform des Druckers in OrcaSlicer.`],spacing_large:t=>[`Ein Abstand von `+e(t.spacing)+` mm lässt auf diesem Druckbett keinen Platz.`,`Geben Sie einen Abstand unter `+e(t.limit)+` mm ein und versuchen Sie es erneut.`],clearance_large:t=>[`Die Platte wird nach Objekt gedruckt, und der Radius des Extruder-Freiraums des Druckers von `+e(t.clearance)+` mm lässt auf diesem Druckbett keinen Platz.`,`Stellen Sie den Radius des Extruder-Freiraums in den Drucker-Einstellungen unter `+e(t.limit)+` mm ein oder drucken Sie „Nach Ebene“, und versuchen Sie es erneut.`],missing_requirements:e=>[`Anordnen und Füllen benötigen `+e.names+`, konnten aber nicht geladen werden.`,`Installieren Sie das Plugin aus Orca Cloud neu, starten Sie OrcaSlicer neu und versuchen Sie es erneut.`],unexpected:[`Etwas Unerwartetes ist schiefgegangen.`,`Versuchen Sie es erneut. Tritt der Fehler weiter auf, helfen die Details unten bei der Diagnose.`]},saveBusy:`Ein anderes Fenster verwendet den Ordner für Kopien. Wiederhole das Anordnen oder Füllen, sobald der Ordner frei ist.`,saveFailed:e=>e.ref+`: Die angeordnete Kopie konnte nicht gespeichert werden.\n"
    "Es wurde nichts geöffnet; frühere Kopien sind unverändert.`,res:{placed:n=>e(n.placed)+` `+t(n.placed,`Objekt`,`Objekte`)+` platziert.`,added:n=>`Platte mit `+e(n.added)+` zusätzlichen `+t(n.added,`Kopie`,`Kopien`)+` gefüllt`+(n.per?` (`+n.per+`).`:`.`),limit:n=>`Bei der Grenze von `+e(n.max)+` `+t(n.max,`Kopie`,`Kopien`)+` angehalten.`,tower:`Eine geschätzte Fläche für den Reinigungsturm wurde freigehalten, Rand (Brim) eingeschlossen. Seine tatsächliche Größe steht erst nach dem Slicen fest: Prüfen Sie sie in Orca.`,clearance:t=>`Die Druckreihenfolge ist „Nach Objekt“: Zwischen den Teilen wurden `+e(t.clearance)+` mm XY-Freiraum eingehalten. Höhe und Reihenfolge der Objekte prüft Orca weiterhin.`,keep:`Die Drehung war deaktiviert: Jedes Teil hat seine Ausrichtung behalten.`,right:`Die Teile behielten ihren Winkel bei oder wurden an den Bettachsen ausgerichtet.`,unplaced:e=>`Kein Platz (neben die Platte verschoben): `+e.names},resWhat:{arrange:e=>`Platte `+e.plate+` angeordnet`,fill:e=>`Platte `+e.plate+` gefüllt`},checkTitle:`Vor dem Drucken prüfen`,open_:{asked:`OrcaSlicer wurde gebeten, diese Kopie in einem neuen Fenster zu öffnen, sofern der Einzelinstanzmodus nicht aktiv ist.`,dirty:`Falls sich die Kopie nicht geöffnet hat, speichern oder verwerfen Sie Ihre Änderungen in OrcaSlicer und öffnen Sie sie dann von Hand.`,later:`Fertig geworden, während das Panel geschlossen war. Die Kopie ist noch nicht geöffnet.`,failed:`Automatisches Öffnen ist fehlgeschlagen. Öffnen Sie die Datei von Hand.`,none:`OrcaSlicer wurde zum Öffnen nicht gefunden. Öffnen Sie die Datei von Hand.`},copied:`Pfad kopiert.`,close:`Schließen`,savedTitle:`Gespeicherte Kopien`,savedRecovery:`Wiederherstellungsordner`,savedBusy:`Schließen Sie andere OrcaSlicer-Fenster, um verschiebbare Kopien zu ermitteln.`,savedUnavailable:`Gespeicherte Kopien konnten nicht geprüft werden. Prüfen Sie den Zugriff auf den Plugin-Ordner und versuchen Sie es erneut.`,savedChanged:`Die Liste der verschiebbaren Kopien hat sich geändert. Prüfen und bestätigen Sie sie erneut.`,savedMeta:n=>e(n.count)+` `+t(n.count,`Kopie`,`Kopien`)+`, `+e(Iy(n.bytes))+` MB`,savedText:n=>`Sie können Kopien, die älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` sind, in einen Wiederherstellungsordner verschieben. Das offene Projekt und die letzte erfolgreiche Kopie bleiben hier. Prüfen Sie vorher Ihre Änderungen.`,savedRemove:n=>`Kopien älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` verschieben (`+e(n.old)+`)`,savedNone:n=>`Keine Kopie älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` kann verschoben werden.`,savedConfirmTitle:`Alte Kopien verschieben?`,savedConfirmText:n=>e(n.old)+` `+t(n.old,`Kopie`,`Kopien`)+` älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` (`+e(Iy(n.bytes))+` MB) in einen Wiederherstellungsordner des Plugins verschieben? Um Speicherplatz freizugeben, löschen Sie die Dateien dort manuell.`,savedConfirm:`Verschieben`,savedKeep:`Behalten`,savedRemoved:n=>e(n.count)+` `+t(n.count,`Kopie`,`Kopien`)+` verschoben (`+e(Iy(n.bytes))+` MB).`,savedFailed:n=>`Verschieben fehlgeschlagen für `+e(n.failed)+` `+t(n.failed,`Kopie`,`Kopien`)+`. Schließen Sie geöffnete Kopien und versuchen Sie es erneut.`,savedNothing:`Es wurde nichts verschoben.`,notifications:`Benachrichtigungen`,copyFail:`Pfad nicht kopiert. Er ist markiert. Drücken Sie Strg+C (⌘C auf dem Mac).`,req:`Voraussetzungen`,reqBlocked:e=>`Anordnen und Füllen sind aus: `+e.names+` konnte nicht geladen werden. Siehe Voraussetzungen unten.`,reqMissing:`Nicht gefunden`,reqWhy:`Wird benötigt, um die Umrisse der Teile zu messen.`,reqFix:`OrcaSlicer installiert es mit dem Plugin. Installieren Sie das Plugin aus Orca Cloud neu, damit OrcaSlicer seine Pakete erneut installiert, und starten Sie OrcaSlicer neu.`,reqCheck:`Erneut prüfen`,reqChecking:`Wird geprüft…`}}function Ry(e,t){let n=n=>e(n)+` `+t(n,`objeto`,`objetos`);return{title:`Organizer`,sub:`Shape-Aware Arrange: organiza y llena la cama según el contorno de cada pieza.`,spacingLabel:`Separación entre piezas`,spacingHelp:`Distancia que se mantiene entre el contorno de cada pieza visto desde arriba, el borde de la cama y las áreas excluidas. Si la cama se imprime objeto por objeto, el margen del extrusor de Orca puede aumentarla; el resultado lo indica.`,goHelp:`Organiza los objetos de la cama y no añade nada. El resultado es un archivo nuevo; tu proyecto no se modifica.`,fillHelp:`Organiza los originales y después añade por turnos hasta 300 copias de las piezas que caben. Las piezas que no caben aparecen en una lista aparte.`,busyHint:`Hay una ejecución en curso. Espera a que termine, o cancélala, para cambiar estos ajustes.`,adv:`Avanzado`,advMeta:`rotación, copias`,help:`Cómo funciona`,result:`Resultado`,nothingYet:`Todavía no hay nada organizado`,nothingYetText:`Organizar acomoda los objetos de la cama según su contorno real. Llenar añade después copias hasta que no quepa nada más. El resultado es un archivo nuevo; tu proyecto no se modifica.`,again:`Nueva organización`,statusOffline:`Sin respuesta`,statusProblem:`Sin proyecto`,statusReading:`Leyendo…`,rotationLabel:`Rotación`,optAuto:`Cualquier ángulo`,optRight:`Mantener el ángulo o alinear con los ejes de la cama`,copiesLabel:`Máximo de copias al llenar`,copiesHelp:`Llenar se detiene al llegar a este número de copias, o antes si la cama se llena. Déjalo vacío para llenar la cama (hasta 300).`,copiesEmpty:`Hasta llenar`,optKeep:`No girar`,rotationHelp:`Cualquier ángulo prueba orientaciones en pasos de 1°. La alineación con los ejes mantiene el ángulo actual o usa 0°, 90°, 180° o 270° respecto a la cama. No girar mantiene el ángulo actual.`,cancel:`Cancelar`,cancelPending:`Cancelando…`,open:`Abrir en OrcaSlicer`,openAgain:`Abrir de nuevo`,copy:`Copiar ruta`,retry:`Reintentar`,retrying:`Reintentando…`,foot:`El borde de adherencia, los soportes y la falda no se incluyen. Revisa la cama antes de imprimir.`,barLabel:`Progreso`,loadingLabel:`Cargando el proyecto`,go:e=>`Organizar cama `+e.plate,fill:e=>`Llenar cama `+e.plate,goNone:`Organizar la cama actual`,fillNone:`Llenar la cama actual`,untitled:`sin título`,untitledProject:`Proyecto sin título`,ref:e=>e.name+`, cama `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · cama `+e.plate+` seleccionada`+(e.objects==null?``:` · `+n(e.objects)+` en el proyecto`),ctxProblem:`No se pudo leer el proyecto. Abre un proyecto en OrcaSlicer e inténtalo de nuevo.`,reading:`Leyendo el proyecto…`,emptyProject:`No se encontraron objetos en el proyecto. Primero añade piezas a una cama.`,starting:`Iniciando…`,spacingErr:`Escribe una separación de 0 mm o más.`,spacingPasteErr:`Pega un número en milímetros con hasta tres decimales. La única unidad opcional es mm.`,stale:e=>`La ejecución de abajo es de `+e.ref+`, no de la selección actual.`,offline:`Organizer no responde.`,offlineHelp:`Comprueba que esté activado en Plugins de OrcaSlicer. Se reintenta automáticamente.`,bridgeMissing:`Esperando la conexión con OrcaSlicer. Abre Organizer en OrcaSlicer. El panel se volverá a conectar automáticamente.`,launchMissing:`El plugin no confirmó el inicio. Revisa las copias guardadas antes de volver a empezar.`,checkRun:`Comprobar estado`,phase:{read:`Leyendo el proyecto…`,footprint:`Midiendo el contorno de las piezas`,place:`Colocando las piezas`,patterns:`Probando patrones repetidos`,fill:`Añadiendo copias`},plateLabel:e=>`Cama `+e.plate,countShort:t=>e(t.i+1)+` de `+e(t.n),count:n=>n.n==null?e(n.count??0)+` `+t(n.count??0,`copia añadida`,`copias añadidas`):e(n.i+1)+` de `+e(n.n)+(n.subject?` · `+n.subject:``),cancelling:e=>e.ref+`: cancelando…`,cancelled:e=>e.ref+`: cancelado. No se guardó ni se abrió ninguna copia organizada.`,cancelRemaining:e=>e.ref+`: cancelado. Queda un archivo temporal en`,retryCleanup:`Volver a intentar eliminar el archivo`,saving:e=>e.ref+`: guardando la copia organizada…`,act:{arrange:`organizar`,fill:`llenar`},failed:e=>e.ref+`: no se pudo `+e.act+`.`,startFailed:e=>`No se pudo iniciar: `+e.why,next:`Siguiente paso: `,detailsLabel:`Detalles técnicos`,detailsCopy:`Copiar`,detailsCopied:`Copiado`,err:{bad_number:[`La separación debe ser un número de 0 mm o más.`,`Escribe un valor como 2 e inténtalo de nuevo.`],bad_step:[`El paso de rotación debe ser un número de 0° o más.`,`Usa un paso como 15, o 0 para mantener la orientación de cada pieza, e inténtalo de nuevo.`],bad_res:[`El tamaño de la cuadrícula debe ser un número mayor que 0 mm.`,`Usa un tamaño de cuadrícula como `+e(.5)+` e inténtalo de nuevo.`],bad_copies:t=>[`El número de copias debe ser un número entero de 1 a `+e(t.max)+`.`,`Escribe un número de copias como 10, o déjalo vacío para llenar la cama, e inténtalo de nuevo.`],bad_rotation:[`La rotación permite mantener el ángulo, alinear con los ejes de la cama o usar cualquier ángulo.`,`Elige una de las tres opciones.`],selection_changed:[`Ha cambiado el proyecto o la cama seleccionada.`,`Comprueba la selección actual y vuelve a pulsar el botón.`],no_model:[`El archivo del proyecto no tiene ningún modelo 3D.`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],bad_unit:e=>[`El proyecto usa `+e.unit+` como unidad; solo se puede organizar en milímetros.`,`Convierte el modelo a milímetros en OrcaSlicer, guárdalo y vuelve a intentarlo.`],no_build:[`El archivo del proyecto no tiene la sección de construcción (build).`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],bad_settings:e=>[e.whole?`El archivo del proyecto tiene un ajuste que no es un número.`:`El proyecto contiene un ajuste no válido.`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],build_layout:[`La estructura del archivo del proyecto no se puede editar de forma segura.`,`Guarda el proyecto de nuevo en OrcaSlicer (esto reescribe el archivo) y vuelve a intentarlo.`],plate_missing:e=>[`La cama `+e.plate+` no está en la lista de camas del proyecto.`,`Selecciona una cama existente y vuelve a intentarlo.`],plate_gone:e=>[`La cama `+e.plate+` no existe: el proyecto tiene `+e.plates+` `+t(e.plates,`cama`,`camas`)+`.`,`Selecciona una de las camas existentes y vuelve a intentarlo.`],plate_locked:e=>[`La cama `+e.plate+` está bloqueada en OrcaSlicer.`,`Desbloquea la cama en OrcaSlicer y vuelve a intentarlo.`],plate_empty:e=>[`La cama `+e.plate+` no tiene objetos imprimibles.`,`Selecciona otra cama o añade piezas a esta.`],bed_small:t=>[`La cama de impresión es más pequeña que la cuadrícula de `+e(t.res)+` mm que se usa para colocar las piezas.`,`Revisa la forma de la cama de impresión en OrcaSlicer.`],spacing_large:t=>[`Una separación de `+e(t.spacing)+` mm no deja espacio en esta cama.`,`Escribe una separación menor que `+e(t.limit)+` mm e inténtalo de nuevo.`],clearance_large:t=>[`La cama se imprime por objeto, y el radio del margen del extrusor de la impresora, de `+e(t.clearance)+` mm, no deja espacio en esta cama.`,`Define el radio del margen del extrusor por debajo de `+e(t.limit)+` mm en los ajustes de la impresora, o imprime por capa, e inténtalo de nuevo.`],missing_requirements:e=>[`Organizar y Llenar necesitan `+e.names+`, que no se pudieron cargar.`,`Reinstala el plugin desde Orca Cloud, reinicia OrcaSlicer y vuelve a intentarlo.`],unexpected:[`Algo inesperado salió mal.`,`Inténtalo de nuevo. Si sigue ocurriendo, los detalles de abajo ayudan a diagnosticarlo.`]},saveBusy:`Otra ventana está usando la carpeta de copias. Cuando termine, vuelve a organizar o rellenar la placa.`,saveFailed:e=>e.ref+`: no se pudo guardar la copia organizada.\n"
    "No se abrió nada; las copias anteriores no cambiaron.`,res:{placed:n=>e(n.placed)+` `+t(n.placed,`objeto colocado`,`objetos colocados`)+`.`,added:n=>`Se llenó la cama con `+e(n.added)+` `+t(n.added,`copia más`,`copias más`)+(n.per?` (`+n.per+`).`:`.`),limit:n=>`Se detuvo en el límite de `+e(n.max)+` `+t(n.max,`copia`,`copias`)+`.`,tower:`Se dejó libre un área estimada para la torre de purga, borde de adherencia incluido. Su tamaño real solo se conoce después de laminar: revísalo en Orca.`,clearance:t=>`La secuencia de impresión es “Por objeto”: se mantuvo un margen XY de `+e(t.clearance)+` mm entre las piezas. Orca aún comprueba la altura y el orden de impresión.`,keep:`Rotación desactivada: cada pieza mantuvo su orientación.`,right:`Las piezas mantuvieron su ángulo o se alinearon con los ejes de la cama.`,unplaced:e=>`No cupieron (se movieron fuera de la cama): `+e.names},resWhat:{arrange:e=>`Cama `+e.plate+` organizada`,fill:e=>`Cama `+e.plate+` llena`},checkTitle:`Revisa antes de imprimir`,open_:{asked:`Se pidió a OrcaSlicer que abriera esta copia, en una ventana nueva salvo que el modo de instancia única esté activado.`,dirty:`Si la copia no se abrió, guarda o descarta tus cambios en OrcaSlicer y luego ábrela a mano.`,later:`Terminó con el panel cerrado. La copia aún no se ha abierto.`,failed:`No se pudo abrir automáticamente. Abre el archivo manualmente.`,none:`No se encontró OrcaSlicer para abrir la copia. Abre el archivo manualmente.`},copied:`Ruta copiada.`,close:`Cerrar`,savedTitle:`Copias guardadas`,savedRecovery:`Carpeta de recuperación`,savedBusy:`Cierra las demás ventanas de OrcaSlicer para ver qué copias se pueden mover.`,savedUnavailable:`No se pudieron comprobar las copias guardadas. Revisa el acceso a la carpeta del plugin y vuelve a intentarlo.`,savedChanged:`La lista de copias disponibles ha cambiado. Revísala y vuelve a confirmar.`,savedMeta:n=>e(n.count)+` `+t(n.count,`copia`,`copias`)+`, `+e(Iy(n.bytes))+` MB`,savedText:n=>`Puedes mover las copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` a una carpeta de recuperación. El proyecto abierto y la última copia creada correctamente se quedan aquí. Revisa los cambios antes de moverlas.`,savedRemove:n=>`Mover copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` (`+e(n.old)+`)`,savedNone:n=>`No hay copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` que se puedan mover.`,savedConfirmTitle:`¿Mover copias antiguas?`,savedConfirmText:n=>`¿Mover `+e(n.old)+` `+t(n.old,`copia`,`copias`)+` de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` (`+e(Iy(n.bytes))+` MB) a una carpeta de recuperación del plugin? Para liberar espacio, borra los archivos de esa carpeta manualmente.`,savedConfirm:`Mover`,savedKeep:`Conservarlas`,savedRemoved:n=>e(n.count)+` `+t(n.count,`copia movida`,`copias movidas`)+` (`+e(Iy(n.bytes))+` MB).`,savedFailed:n=>`No se pudo mover `+e(n.failed)+` `+t(n.failed,`copia`,`copias`)+`. Cierra las copias abiertas y vuelve a intentarlo.`,savedNothing:`No se movió nada.`,notifications:`Notificaciones`,copyFail:`La ruta no se copió. Está marcada. Pulsa Ctrl+C. En Mac, ⌘C.`,req:`Requisitos`,reqBlocked:e=>`Organizar y Llenar están desactivados: no se pudo cargar `+e.names+`. Consulta Requisitos más abajo.`,reqMissing:`No encontrado`,reqWhy:`Necesario para medir el contorno de las piezas.`,reqFix:`OrcaSlicer lo instala junto con el plugin. Reinstala el plugin desde Orca Cloud para que OrcaSlicer vuelva a instalar sus paquetes y reinicia OrcaSlicer.`,reqCheck:`Comprobar de nuevo`,reqChecking:`Comprobando…`}}var zy=new Intl.PluralRules(`pl-PL`),By=(e,t,n,r)=>{let i=zy.select(e);return i===`one`?t:i===`few`?n:r};function Vy(e,t){let n=By,r=t=>e(t)+` `+n(t,`obiekt`,`obiekty`,`obiektów`);return{title:`Organizer`,sub:`Shape-Aware Arrange: rozmieszcza i wypełnia płytę według konturu każdej części.`,spacingLabel:`Odstęp między częściami`,spacingHelp:`Odstęp zachowywany między konturem każdej części widzianym z góry, krawędzią stołu i obszarami wykluczonymi. Gdy płyta drukuje się obiekt po obiekcie, prześwit ekstrudera w Orca może go zwiększyć; wynik o tym informuje.`,goHelp:`Rozmieszcza obiekty z płyty i niczego nie dodaje. Wynik to nowy plik; twój projekt się nie zmieni.`,fillHelp:`Rozmieszcza oryginały, a następnie dodaje na zmianę do 300 kopii części, które się zmieściły. Pozostałe części są na osobnej liście.`,busyHint:`Trwa operacja. Poczekaj na jej zakończenie lub ją anuluj, aby zmienić te ustawienia.`,adv:`Zaawansowane`,advMeta:`obrót, kopie`,help:`Jak to działa`,result:`Wynik`,nothingYet:`Nic jeszcze nie rozmieszczono`,nothingYetText:`Rozmieść układa obiekty z płyty według ich rzeczywistego konturu. Wypełnij dodaje potem kopie, aż nic więcej się nie zmieści. Wynik to nowy plik; twój projekt się nie zmieni.`,again:`Nowe rozmieszczenie`,statusOffline:`Brak odpowiedzi`,statusProblem:`Brak projektu`,statusReading:`Wczytywanie…`,rotationLabel:`Obrót`,optAuto:`Dowolny kąt`,optRight:`Zachowaj kąt lub wyrównaj do osi stołu`,copiesLabel:`Maksymalna liczba kopii przy wypełnianiu`,copiesHelp:`Wypełnianie kończy się po tylu kopiach albo wcześniej, gdy płyta jest pełna. Zostaw puste, aby wypełnić płytę (do 300).`,copiesEmpty:`Do pełna`,optKeep:`Nie obracaj`,rotationHelp:`Dowolny kąt sprawdza ustawienia co 1°. Wyrównanie do osi zachowuje bieżący kąt lub ustawia 0°, 90°, 180° albo 270° względem stołu. Nie obracaj zachowuje bieżący kąt.`,cancel:`Anuluj`,cancelPending:`Anulowanie…`,open:`Otwórz w OrcaSlicer`,openAgain:`Otwórz ponownie`,copy:`Kopiuj ścieżkę`,retry:`Spróbuj ponownie`,retrying:`Ponawianie…`,foot:`Brim, podpory i skirt nie są uwzględniane. Przed drukiem sprawdź płytę.`,barLabel:`Postęp`,loadingLabel:`Wczytywanie projektu`,go:e=>`Rozmieść płytę `+e.plate,fill:e=>`Wypełnij płytę `+e.plate,goNone:`Rozmieść bieżącą płytę`,fillNone:`Wypełnij bieżącą płytę`,untitled:`bez nazwy`,untitledProject:`Projekt bez nazwy`,ref:e=>e.name+`, płyta `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · wybrana płyta `+e.plate+(e.objects==null?``:` · `+r(e.objects)+` w projekcie`),ctxProblem:`Nie można odczytać projektu. Otwórz projekt w OrcaSlicer i spróbuj ponownie.`,reading:`Wczytywanie projektu…`,emptyProject:`W projekcie nie znaleziono obiektów. Najpierw dodaj części na płytę.`,starting:`Uruchamianie…`,spacingErr:`Wpisz odstęp 0 mm lub większy.`,spacingPasteErr:`Wklej liczbę w milimetrach z maksymalnie trzema miejscami po przecinku. Opcjonalnie dodaj jednostkę mm.`,stale:e=>`Poniższa operacja dotyczy: `+e.ref+`, a nie bieżącego wyboru.`,offline:`Organizer nie odpowiada.`,offlineHelp:`Sprawdź, czy jest włączony w oknie Wtyczki w OrcaSlicer. Ponawianie odbywa się automatycznie.`,bridgeMissing:`Oczekiwanie na połączenie z OrcaSlicer. Otwórz Organizer w OrcaSlicer. Panel automatycznie wznowi połączenie.`,launchMissing:`Wtyczka nie potwierdziła rozpoczęcia. Przed ponownym uruchomieniem sprawdź zapisane kopie.`,checkRun:`Sprawdź stan`,phase:{read:`Wczytywanie projektu…`,footprint:`Mierzenie konturów części`,place:`Rozmieszczanie części`,patterns:`Sprawdzanie powtarzalnych wzorów`,fill:`Dodawanie kopii`},plateLabel:e=>`Płyta `+e.plate,countShort:t=>e(t.i+1)+` z `+e(t.n),count:t=>t.n==null?`Dodano `+e(t.count??0)+` `+n(t.count??0,`kopię`,`kopie`,`kopii`):e(t.i+1)+` z `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: anulowanie…`,cancelled:e=>e.ref+`: anulowano. Nie zapisano ani nie otwarto rozmieszczonej kopii.`,cancelRemaining:e=>e.ref+`: anulowano. Pozostał plik tymczasowy w`,retryCleanup:`Ponów usuwanie pliku`,saving:e=>e.ref+`: zapisywanie rozmieszczonej kopii…`,act:{arrange:`rozmieścić`,fill:`wypełnić`},failed:e=>e.ref+`: nie udało się `+e.act+`.`,startFailed:e=>`Nie można uruchomić: `+e.why,next:`Następny krok: `,detailsLabel:`Szczegóły techniczne`,detailsCopy:`Kopiuj`,detailsCopied:`Skopiowano`,err:{bad_number:[`Odstęp musi być liczbą równą 0 mm lub większą.`,`Wpisz wartość, np. 2, i spróbuj ponownie.`],bad_step:[`Krok obrotu musi być liczbą równą 0° lub większą.`,`Użyj kroku, np. 15, albo 0, aby zachować orientację każdej części, i spróbuj ponownie.`],bad_res:[`Rozmiar siatki musi być liczbą większą od 0 mm.`,`Użyj rozmiaru siatki, np. `+e(.5)+`, i spróbuj ponownie.`],bad_copies:t=>[`Liczba kopii musi być liczbą całkowitą od 1 do `+e(t.max)+`.`,`Wpisz liczbę kopii, np. 10, albo zostaw pole puste, aby wypełnić płytę, i spróbuj ponownie.`],bad_rotation:[`Obrót może zachować kąt, wyrównać do osi stołu lub dopuścić dowolny kąt.`,`Wybierz jedną z trzech opcji.`],selection_changed:[`Wybrany projekt lub płyta uległy zmianie.`,`Sprawdź bieżący wybór i kliknij ponownie.`],no_model:[`Plik projektu nie zawiera modelu 3D.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],bad_unit:e=>[`Projekt używa jednostki `+e.unit+`; rozmieszczać można tylko w milimetrach.`,`Przelicz model na milimetry w OrcaSlicer, zapisz go i spróbuj jeszcze raz.`],no_build:[`Plik projektu nie zawiera sekcji build.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],bad_settings:e=>[e.whole?`Plik projektu zawiera ustawienie, które nie jest liczbą.`:`Projekt zawiera nieprawidłowe ustawienie.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],build_layout:[`Układu pliku projektu nie da się bezpiecznie edytować.`,`Zapisz projekt ponownie w OrcaSlicer (plik zostanie zapisany od nowa) i spróbuj jeszcze raz.`],plate_missing:e=>[`Płyty `+e.plate+` nie ma na liście płyt projektu.`,`Wybierz istniejącą płytę i spróbuj jeszcze raz.`],plate_gone:e=>[`Płyta `+e.plate+` nie istnieje: projekt ma `+e.plates+` `+n(e.plates,`płytę`,`płyty`,`płyt`)+`.`,`Wybierz jedną z istniejących płyt i spróbuj jeszcze raz.`],plate_locked:e=>[`Płyta `+e.plate+` jest zablokowana w OrcaSlicer.`,`Odblokuj płytę w OrcaSlicer i spróbuj jeszcze raz.`],plate_empty:e=>[`Płyta `+e.plate+` nie ma obiektów do druku.`,`Wybierz inną płytę albo dodaj na nią części.`],bed_small:t=>[`Stół jest mniejszy niż siatka `+e(t.res)+` mm, na której rozmieszczane są części.`,`Sprawdź kształt stołu drukarki w OrcaSlicer.`],spacing_large:t=>[`Przy odstępie `+e(t.spacing)+` mm na tym stole nie zostaje miejsca.`,`Wpisz odstęp mniejszy niż `+e(t.limit)+` mm i spróbuj ponownie.`],clearance_large:t=>[`Płyta drukuje się „Według obiektu”, a promień prześwitu ekstrudera drukarki wynoszący `+e(t.clearance)+` mm nie zostawia miejsca na tym stole.`,`Ustaw w ustawieniach drukarki promień prześwitu ekstrudera mniejszy niż `+e(t.limit)+` mm albo drukuj „Według warstwy” i spróbuj ponownie.`],missing_requirements:e=>[`Rozmieść i Wypełnij wymagają pakietów `+e.names+`, których nie udało się wczytać.`,`Zainstaluj ponownie wtyczkę z Orca Cloud, uruchom ponownie OrcaSlicer i spróbuj jeszcze raz.`],unexpected:[`Wystąpił nieoczekiwany błąd.`,`Spróbuj ponownie. Jeśli to się powtarza, szczegóły poniżej pomogą ustalić przyczynę.`]},saveBusy:`Inne okno korzysta z folderu kopii. Gdy skończy, ponów rozmieszczanie lub wypełnianie płyty.`,saveFailed:e=>e.ref+`: nie udało się zapisać rozmieszczonej kopii.\n"
    "Niczego nie otwarto; wcześniejsze kopie się nie zmieniły.`,res:{placed:e=>`Rozmieszczono `+r(e.placed)+`.`,added:t=>`Wypełniono płytę: dodano `+e(t.added)+` `+n(t.added,`kopię`,`kopie`,`kopii`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Zatrzymano na limicie `+e(t.max)+` kopii.`,tower:`Zostawiono wolny szacowany obszar na wieżę czyszczącą, razem z brimem. Jej rzeczywisty rozmiar będzie znany dopiero po cięciu: sprawdź go w Orca.`,clearance:t=>`Kolejność drukowania to „Według obiektu”: zachowano `+e(t.clearance)+` mm prześwitu XY między częściami. Wysokość i kolejność obiektów nadal sprawdza Orca.`,keep:`Obrót był wyłączony: każda część zachowała swoją orientację.`,right:`Części zachowały kąt lub zostały wyrównane do osi stołu.`,unplaced:e=>`Nie zmieściły się (przeniesione nad płytę): `+e.names},resWhat:{arrange:e=>`Płyta `+e.plate+` rozmieszczona`,fill:e=>`Płyta `+e.plate+` wypełniona`},checkTitle:`Sprawdź przed drukiem`,open_:{asked:`Poproszono OrcaSlicer o otwarcie tej kopii w nowym oknie, chyba że włączony jest tryb jednej instancji.`,dirty:`Jeśli kopia się nie otworzyła, zapisz lub odrzuć zmiany w OrcaSlicer, a potem otwórz ją ręcznie.`,later:`Zakończono, gdy panel był zamknięty. Kopia nie jest jeszcze otwarta.`,failed:`Nie udało się otworzyć automatycznie. Otwórz plik ręcznie.`,none:`Nie znaleziono OrcaSlicer, aby otworzyć kopię. Otwórz plik ręcznie.`},copied:`Skopiowano ścieżkę.`,close:`Zamknij`,savedTitle:`Zapisane kopie`,savedRecovery:`Folder odzyskiwania`,savedBusy:`Zamknij inne okna OrcaSlicer, aby sprawdzić, które kopie można przenieść.`,savedUnavailable:`Nie udało się sprawdzić zapisanych kopii. Sprawdź dostęp do folderu wtyczki i spróbuj ponownie.`,savedChanged:`Lista dostępnych kopii uległa zmianie. Sprawdź ją i potwierdź ponownie.`,savedMeta:t=>e(t.count)+` `+n(t.count,`kopia`,`kopie`,`kopii`)+`, `+e(Iy(t.bytes))+` MB`,savedText:t=>`Kopie starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` można przenieść do folderu odzyskiwania. Otwarty projekt i ostatnia poprawnie utworzona kopia pozostaną tutaj. Najpierw sprawdź zmiany.`,savedRemove:t=>`Przenieś kopie starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` (`+e(t.old)+`)`,savedNone:t=>`Nie ma kopii starszych niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+`, które można przenieść.`,savedConfirmTitle:`Przenieść stare kopie?`,savedConfirmText:t=>`Przenieść `+e(t.old)+` `+n(t.old,`kopię`,`kopie`,`kopii`)+` starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` (`+e(Iy(t.bytes))+` MB) do folderu odzyskiwania wtyczki? Aby zwolnić miejsce na dysku, ręcznie usuń pliki z tego folderu.`,savedConfirm:`Przenieś`,savedKeep:`Zachowaj`,savedRemoved:t=>`Przeniesiono `+e(t.count)+` `+n(t.count,`kopię`,`kopie`,`kopii`)+` (`+e(Iy(t.bytes))+` MB).`,savedFailed:t=>`Nie udało się przenieść `+e(t.failed)+` `+n(t.failed,`kopii`,`kopii`,`kopii`)+`. Zamknij otwarte kopie i spróbuj ponownie.`,savedNothing:`Nic nie przeniesiono.`,notifications:`Powiadomienia`,copyFail:`Błąd kopiowania. Ścieżka zaznaczona. Użyj Ctrl+C. Na Macu ⌘C.`,req:`Wymagania`,reqBlocked:e=>`Rozmieść i Wypełnij są wyłączone: nie udało się wczytać `+e.names+`. Zobacz Wymagania poniżej.`,reqMissing:`Nie znaleziono`,reqWhy:`Potrzebne do pomiaru konturów części.`,reqFix:`OrcaSlicer instaluje je razem z wtyczką. Zainstaluj ponownie wtyczkę z Orca Cloud, aby OrcaSlicer znów zainstalował jej pakiety, a potem uruchom ponownie OrcaSlicer.`,reqCheck:`Sprawdź ponownie`,reqChecking:`Sprawdzanie…`}}var Hy=new Intl.PluralRules(`ru-RU`),Uy=(e,t,n,r)=>{let i=Hy.select(e);return i===`one`?t:i===`many`?r:n};function Wy(e,t){let n=Uy,r=t=>e(t)+` `+n(t,`модель`,`модели`,`моделей`),i=t=>e(t)+` `+n(t,`копия`,`копии`,`копий`),a=e=>n(e,`добавлена`,`добавлено`,`добавлено`)+` `+i(e);return{title:`Organizer`,sub:`Shape-Aware Arrange: расставляет модели и заполняет стол по контуру каждой детали.`,spacingLabel:`Отступ между деталями`,spacingHelp:`Зазор между контуром каждой детали (вид сверху), краем стола и запретными зонами. Если модели печатаются по очереди, безопасная зона экструдера в Orca может его увеличить; результат об этом сообщит.`,goHelp:`Расставляет модели на столе и ничего не добавляет. Результат сохраняется в новый файл; ваш проект не меняется.`,fillHelp:`Сначала расставляет оригиналы, затем по очереди добавляет до 300 копий поместившихся деталей. Не поместившиеся детали перечислены отдельно.`,busyHint:`Задача выполняется. Дождитесь её завершения или отмените её, чтобы изменить эти настройки.`,adv:`Дополнительно`,advMeta:`вращение, копии`,help:`Как это работает`,result:`Результат`,nothingYet:`Пока ничего не расставлено`,nothingYetText:`«Расставить» размещает модели на столе по их реальному контуру. «Заполнить» затем добавляет копии, пока они помещаются. Результат сохраняется в новый файл; ваш проект не меняется.`,again:`Новая расстановка`,statusOffline:`Нет ответа`,statusProblem:`Нет проекта`,statusReading:`Чтение…`,rotationLabel:`Вращение`,optAuto:`Любой угол`,optRight:`Сохранить угол или выровнять по осям стола`,copiesLabel:`Максимум копий при заполнении`,copiesHelp:`Заполнение остановится после этого числа копий или раньше, если стол заполнен. Оставьте поле пустым, чтобы заполнить стол (до 300).`,copiesEmpty:`Пока есть место`,optKeep:`Не вращать`,rotationHelp:`В режиме «Любой угол» проверяются положения с шагом 1°. Выравнивание по осям сохраняет исходный угол или задаёт 0°, 90°, 180° или 270° относительно стола. Режим «Не вращать» сохраняет исходный угол.`,cancel:`Отмена`,cancelPending:`Отмена…`,open:`Открыть в OrcaSlicer`,openAgain:`Открыть снова`,copy:`Копировать путь`,retry:`Повторить`,retrying:`Повтор…`,foot:`Кайма, поддержки и юбка не учитываются. Проверьте стол перед печатью.`,barLabel:`Ход выполнения`,loadingLabel:`Загрузка проекта`,go:e=>`Расставить на столе `+e.plate,fill:e=>`Заполнить стол `+e.plate,goNone:`Расставить на текущем столе`,fillNone:`Заполнить текущий стол`,untitled:`без названия`,untitledProject:`Проект без названия`,ref:e=>e.name+`, стол `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · выбран стол `+e.plate+(e.objects==null?``:` · `+r(e.objects)+` в проекте`),ctxProblem:`Не удалось прочитать проект. Откройте проект в OrcaSlicer и повторите попытку.`,reading:`Чтение проекта…`,emptyProject:`В проекте нет моделей. Сначала добавьте детали на стол.`,starting:`Запуск…`,spacingErr:`Введите отступ 0 мм или больше.`,spacingPasteErr:`Вставьте число в миллиметрах с точностью до трёх знаков после запятой. Допустимо добавить только единицу mm.`,stale:e=>`Задача ниже относится к «`+e.ref+`», а не к текущему выбору.`,offline:`Organizer не отвечает.`,offlineHelp:`Проверьте, что он включён в разделе «Плагины» в OrcaSlicer. Повторная попытка выполняется автоматически.`,bridgeMissing:`Ожидание соединения с OrcaSlicer. Откройте Organizer в OrcaSlicer. Панель подключится автоматически.`,launchMissing:`Плагин не подтвердил запуск. Перед повторным запуском проверьте сохранённые копии.`,checkRun:`Проверить состояние`,phase:{read:`Чтение проекта…`,footprint:`Измерение контуров деталей`,place:`Размещение деталей`,patterns:`Перебор повторяющихся шаблонов`,fill:`Добавление копий`},plateLabel:e=>`Стол `+e.plate,countShort:t=>e(t.i+1)+` из `+e(t.n),count:t=>{if(t.n!=null)return e(t.i+1)+` из `+e(t.n)+(t.subject?` · `+t.subject:``);let r=t.count??0;return n(r,`Добавлена`,`Добавлено`,`Добавлено`)+` `+i(r)},cancelling:e=>e.ref+`: отмена…`,cancelled:e=>e.ref+`: отменено. Копия с расставленными деталями не сохранена и не открыта.`,cancelRemaining:e=>e.ref+`: отменено. Остался временный файл по пути`,retryCleanup:`Повторить удаление файла`,saving:e=>e.ref+`: сохранение расставленной копии…`,act:{arrange:`расставить модели`,fill:`заполнить стол`},failed:e=>e.ref+`: не удалось `+e.act+`.`,startFailed:e=>`Не удалось запустить: `+e.why,next:`Что делать: `,detailsLabel:`Технические подробности`,detailsCopy:`Копировать`,detailsCopied:`Скопировано`,err:{bad_number:[`Отступ должен быть числом не меньше 0 мм.`,`Введите значение, например 2, и повторите попытку.`],bad_step:[`Шаг вращения должен быть числом не меньше 0°.`,`Укажите шаг, например 15, или 0, чтобы сохранить ориентацию каждой детали, и повторите попытку.`],bad_res:[`Размер сетки должен быть числом больше 0 мм.`,`Укажите размер сетки, например `+e(.5)+`, и повторите попытку.`],bad_copies:t=>[`Количество копий должно быть целым числом от 1 до `+e(t.max)+`.`,`Введите число копий, например 10, или оставьте поле пустым, чтобы заполнить стол, и повторите попытку.`],bad_rotation:[`Можно сохранить угол, выровнять детали по осям стола или разрешить любой угол вращения.`,`Выберите один из трёх вариантов.`],selection_changed:[`Выбранный проект или стол изменился.`,`Проверьте текущий выбор и нажмите ещё раз.`],no_model:[`В файле проекта нет 3D-модели.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],bad_unit:e=>[`В проекте используются единицы `+e.unit+`; расставлять можно только модели в миллиметрах.`,`Переведите модель в миллиметры в OrcaSlicer, сохраните её и повторите попытку.`],no_build:[`В файле проекта нет раздела build.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],bad_settings:e=>[e.whole?`В файле проекта есть настройка, значение которой не является числом.`:`В проекте есть недопустимое значение параметра.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],build_layout:[`Структуру файла проекта нельзя безопасно изменить.`,`Сохраните проект в OrcaSlicer заново (файл будет перезаписан) и повторите попытку.`],plate_missing:e=>[`Стола `+e.plate+` нет в списке столов проекта.`,`Выберите существующий стол и повторите попытку.`],plate_gone:e=>[`Стола `+e.plate+` нет: в проекте `+e.plates+` `+n(e.plates,`стол`,`стола`,`столов`)+`.`,`Выберите один из существующих столов и повторите попытку.`],plate_locked:e=>[`Стол `+e.plate+` заблокирован в OrcaSlicer.`,`Разблокируйте стол в OrcaSlicer и повторите попытку.`],plate_empty:e=>[`На столе `+e.plate+` нет моделей для печати.`,`Выберите другой стол или добавьте детали на этот.`],bed_small:t=>[`Стол меньше сетки `+e(t.res)+` мм, по которой размещаются детали.`,`Проверьте форму стола принтера в OrcaSlicer.`],spacing_large:t=>[`При отступе `+e(t.spacing)+` мм на этом столе не остаётся места.`,`Введите отступ меньше `+e(t.limit)+` мм и повторите попытку.`],clearance_large:t=>[`Модели печатаются по очереди, а безопасная зона экструдера радиусом `+e(t.clearance)+` мм не оставляет места на этом столе.`,`Укажите в настройках принтера радиус безопасной зоны экструдера меньше `+e(t.limit)+` мм или печатайте послойно и повторите попытку.`],missing_requirements:e=>[`Для «Расставить» и «Заполнить» нужны компоненты: `+e.names+`. Их не удалось загрузить.`,`Переустановите плагин из Orca Cloud, перезапустите OrcaSlicer и повторите попытку.`],unexpected:[`Произошла непредвиденная ошибка.`,`Повторите попытку. Если ошибка повторяется, подробности ниже помогут найти причину.`]},saveBusy:`Другое окно использует папку с копиями. Когда оно закончит, повторите размещение или заполнение стола.`,saveFailed:e=>e.ref+`: не удалось сохранить расставленную копию.\n"
    "Ничего не открыто; предыдущие копии не изменились.`,res:{placed:e=>n(e.placed,`Размещена`,`Размещено`,`Размещено`)+` `+r(e.placed)+`.`,added:e=>`Стол заполнен: `+a(e.added)+(e.per?` (`+e.per+`).`:`.`),limit:t=>`Достигнут предел в `+e(t.max)+` `+n(t.max,`копию`,`копии`,`копий`)+`.`,tower:`Под черновую башню с каймой оставлено место примерного размера. Её реальный размер станет известен только после нарезки: проверьте его в Orca.`,clearance:t=>`Печать моделей по очереди: между деталями оставлено `+e(t.clearance)+` мм безопасного зазора по XY. Высоту и порядок печати по-прежнему проверяет Orca.`,keep:`Вращение было выключено: все детали сохранили ориентацию.`,right:`Детали сохранили исходный угол или были выровнены по осям стола.`,unplaced:e=>`Не поместились (вынесены за пределы стола): `+e.names},resWhat:{arrange:e=>`Стол `+e.plate+`: модели расставлены`,fill:e=>`Стол `+e.plate+` заполнен`},checkTitle:`Проверьте перед печатью`,open_:{asked:`OrcaSlicer получил запрос на открытие этой копии в новом окне, если не включён режим одного экземпляра.`,dirty:`Если копия не открылась, сохраните или отмените изменения в OrcaSlicer, затем откройте её вручную.`,later:`Завершено, пока панель была закрыта. Копия ещё не открыта.`,failed:`Не удалось открыть автоматически. Откройте файл вручную.`,none:`Не удалось найти OrcaSlicer, чтобы открыть копию. Откройте файл вручную.`},copied:`Путь скопирован.`,close:`Закрыть`,savedTitle:`Сохранённые копии`,savedRecovery:`Папка восстановления`,savedBusy:`Закройте другие окна OrcaSlicer, чтобы проверить, какие копии можно переместить.`,savedUnavailable:`Не удалось проверить сохранённые копии. Проверьте доступ к папке плагина и повторите попытку.`,savedChanged:`Список доступных копий изменился. Проверьте его и подтвердите снова.`,savedMeta:t=>i(t.count)+`, `+e(Iy(t.bytes))+` МБ`,savedText:t=>`Копии старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` можно переместить в папку восстановления. Открытый проект и последняя успешно созданная копия останутся здесь. Сначала проверьте изменения.`,savedRemove:t=>`Переместить копии старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` (`+e(t.old)+`)`,savedNone:t=>`Нет доступных для перемещения копий старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+`.`,savedConfirmTitle:`Переместить старые копии?`,savedConfirmText:t=>`Переместить `+e(t.old)+` `+n(t.old,`копию`,`копии`,`копий`)+` старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` (`+e(Iy(t.bytes))+` МБ) в папку восстановления плагина? Чтобы освободить место на диске, удалите файлы из этой папки вручную.`,savedConfirm:`Переместить`,savedKeep:`Оставить`,savedRemoved:t=>`Перемещено `+e(t.count)+` `+n(t.count,`копия`,`копии`,`копий`)+` (`+e(Iy(t.bytes))+` МБ).`,savedFailed:t=>`Не удалось переместить `+e(t.failed)+` `+n(t.failed,`копию`,`копии`,`копий`)+`. Закройте открытые копии и повторите попытку.`,savedNothing:`Ничего не перемещено.`,notifications:`Уведомления`,copyFail:`Путь не скопирован, но выделен. Нажмите Ctrl+C (⌘C на Mac).`,req:`Требования`,reqBlocked:e=>`«Расставить» и «Заполнить» отключены: не удалось загрузить `+e.names+`. См. «Требования» ниже.`,reqMissing:`Не найдено`,reqWhy:`Нужно для измерения контуров деталей.`,reqFix:`OrcaSlicer устанавливает это вместе с плагином. Переустановите плагин из Orca Cloud, чтобы OrcaSlicer заново установил его пакеты, затем перезапустите OrcaSlicer.`,reqCheck:`Проверить снова`,reqChecking:`Проверка…`}}function Gy(e){return{title:`Organizer`,sub:`Shape-Aware Arrange：按每个零件的轮廓摆放并铺满盘。`,spacingLabel:`零件间距`,spacingHelp:`每个零件的俯视轮廓与其他零件、热床边缘及不可打印区域之间保留的间隙。如果该盘逐件打印，Orca 的挤出机避让空间可能会加大间距，结果中会说明。`,goHelp:`摆放盘上的对象，不添加任何内容。结果是一个新文件，不会更改您的项目。`,fillHelp:`先排列原件，再轮流为能放下的零件添加副本，最多添加 300 个。放不下的零件会单独列出。`,busyHint:`任务正在运行。请等待完成或取消后再更改这些设置。`,adv:`高级`,advMeta:`旋转、副本`,help:`工作原理`,result:`结果`,nothingYet:`尚未摆放`,nothingYetText:`“自动摆放”按真实轮廓摆放盘上的对象。“铺满”随后添加副本，直到放不下为止。结果是一个新文件，不会更改您的项目。`,again:`重新摆放`,statusOffline:`无响应`,statusProblem:`无项目`,statusReading:`读取中…`,rotationLabel:`旋转`,optAuto:`任意角度`,optRight:`保留原角度或与热床坐标轴对齐`,copiesLabel:`铺满时最多添加的副本数`,copiesHelp:`达到此副本数后停止铺满；盘已满时会提前停止。留空则铺满整个盘（最多 300 个）。`,copiesEmpty:`直到铺满`,optKeep:`不旋转`,rotationHelp:`任意角度会以 1° 为步长尝试不同方向。与坐标轴对齐时会保留原角度，或相对于热床使用 0°、90°、180° 或 270°。不旋转会保留原角度。`,cancel:`取消`,cancelPending:`正在取消…`,open:`在 OrcaSlicer 中打开`,openAgain:`再次打开`,copy:`复制路径`,retry:`重试`,retrying:`正在重试…`,foot:`间距不包含 Brim、支撑和裙边。打印前请检查该盘。`,barLabel:`进度`,loadingLabel:`正在加载项目`,go:e=>`自动摆放盘 `+e.plate,fill:e=>`铺满盘 `+e.plate,goNone:`自动摆放当前盘`,fillNone:`铺满当前盘`,untitled:`未命名`,untitledProject:`未命名项目`,ref:e=>e.name+`，盘 `+e.plate,sep:`：`,list:`、`,ctx:t=>t.name+` · 已选择盘 `+t.plate+(t.objects==null?``:` · 项目中有 `+e(t.objects)+` 个对象`),ctxProblem:`无法读取项目。请在 OrcaSlicer 中打开项目后重试。`,reading:`正在读取项目…`,emptyProject:`项目中没有对象。请先向盘中添加零件。`,starting:`正在启动…`,spacingErr:`请输入不小于 0 mm 的间距。`,spacingPasteErr:`请粘贴以毫米为单位的数值，最多保留三位小数。可省略单位，也可在末尾加上 mm。`,stale:e=>`下方的任务属于“`+e.ref+`”，不属于当前选择。`,offline:`Organizer 无响应。`,offlineHelp:`请确认它已在 OrcaSlicer 的“插件”中启用。正在自动重试。`,bridgeMissing:`正在等待连接 OrcaSlicer。请在 OrcaSlicer 中打开 Organizer。此面板会自动重新连接。`,launchMissing:`插件尚未确认是否已开始。再次开始前，请检查已保存的副本。`,checkRun:`检查状态`,phase:{read:`正在读取项目…`,footprint:`正在测量零件轮廓`,place:`正在摆放零件`,patterns:`正在尝试重复排列`,fill:`正在添加副本`},plateLabel:e=>`盘 `+e.plate,countShort:t=>e(t.i+1)+` / `+e(t.n),count:t=>t.n==null?`已添加 `+e(t.count??0)+` 个副本`:e(t.i+1)+` / `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`：正在取消…`,cancelled:e=>e.ref+`：已取消。未保存或打开排列后的副本。`,cancelRemaining:e=>e.ref+`：已取消。临时文件仍保留在`,retryCleanup:`重试删除文件`,saving:e=>e.ref+`：正在保存摆放后的副本…`,act:{arrange:`自动摆放`,fill:`铺满`},failed:e=>e.ref+`：无法`+e.act+`。`,startFailed:e=>`无法开始：`+e.why,next:`下一步：`,detailsLabel:`技术详情`,detailsCopy:`复制`,detailsCopied:`已复制`,err:{bad_number:[`间距必须是不小于 0 mm 的数字。`,`请输入 2 之类的数值后重试。`],bad_step:[`旋转步长必须是不小于 0° 的数字。`,`请使用 15 之类的步长（0 表示保持每个零件的朝向）后重试。`],bad_res:[`网格大小必须是大于 0 mm 的数字。`,`请使用 `+e(.5)+` 之类的网格大小后重试。`],bad_copies:t=>[`副本数必须是 1 到 `+e(t.max)+` 之间的整数。`,`请输入 10 之类的副本数，或留空以铺满整个盘，然后重试。`],bad_rotation:[`旋转模式可保留原角度、与热床坐标轴对齐或允许任意角度。`,`请从三个选项中选择一个。`],selection_changed:[`所选项目或盘已更改。`,`请检查当前选择，然后再次点击。`],no_model:[`项目文件中没有 3D 模型。`,`请在 OrcaSlicer 中重新保存项目后重试。`],bad_unit:e=>[`项目使用的单位是 `+e.unit+`；只能摆放以毫米为单位的项目。`,`请在 OrcaSlicer 中将模型转换为毫米，保存后重试。`],no_build:[`项目文件中没有构建（build）部分。`,`请在 OrcaSlicer 中重新保存项目后重试。`],bad_settings:e=>[e.whole?`项目文件中有一项设置不是数字。`:`项目中存在无效设置。`,`请在 OrcaSlicer 中重新保存项目后重试。`],build_layout:[`无法安全地编辑该项目文件的结构。`,`请在 OrcaSlicer 中重新保存项目（这会重写文件）后重试。`],plate_missing:e=>[`盘 `+e.plate+` 不在项目的盘列表中。`,`请选择一个已有的盘后重试。`],plate_gone:e=>[`盘 `+e.plate+` 不存在：项目共有 `+e.plates+` 个盘。`,`请选择一个已有的盘后重试。`],plate_locked:e=>[`盘 `+e.plate+` 已在 OrcaSlicer 中锁定。`,`请在 OrcaSlicer 中解锁该盘，然后重试。`],plate_empty:e=>[`盘 `+e.plate+` 上没有可打印的对象。`,`请选择其他盘，或向该盘添加零件。`],bed_small:t=>[`热床小于摆放零件所用的 `+e(t.res)+` mm 网格。`,`请在 OrcaSlicer 中检查打印机的热床形状。`],spacing_large:t=>[e(t.spacing)+` mm 的间距在此热床上放不下任何零件。`,`请输入小于 `+e(t.limit)+` mm 的间距后重试。`],clearance_large:t=>[`该盘逐件打印，而打印机的挤出机避让半径为 `+e(t.clearance)+` mm，在此热床上放不下任何零件。`,`请在打印机设置中将挤出机避让半径设为小于 `+e(t.limit)+` mm，或改为逐层打印，然后重试。`],missing_requirements:e=>[`自动摆放和铺满需要 `+e.names+`，但无法加载。`,`请从 Orca Cloud 重新安装插件，重启 OrcaSlicer 后重试。`],unexpected:[`发生了意外错误。`,`请重试。如果问题仍然出现，下方的详情有助于诊断。`]},saveBusy:`另一个窗口正在使用副本文件夹。请等它完成后重新排列或铺满打印盘。`,saveFailed:e=>e.ref+`：无法保存摆放后的副本。\n"
    "未打开任何文件；之前的副本保持不变。`,res:{placed:t=>`已摆放 `+e(t.placed)+` 个对象。`,added:t=>`已用 `+e(t.added)+` 个额外副本铺满该盘`+(t.per?`（`+t.per+`）。`:`。`),limit:t=>`已达到 `+e(t.max)+` 个副本的上限，停止添加。`,tower:`已为擦拭塔预留估算区域（含 Brim）。其实际大小要在切片后才能确定，请在 Orca 中检查。`,clearance:t=>`打印顺序为“逐件”：零件之间保留了 `+e(t.clearance)+` mm 的 XY 间隙。高度和打印顺序仍由 Orca 检查。`,keep:`旋转已关闭：每个零件都保持了原有朝向。`,right:`零件保留了原角度或已与热床坐标轴对齐。`,unplaced:e=>`放不下（已移到盘外）：`+e.names},resWhat:{arrange:e=>`盘 `+e.plate+` 已摆放`,fill:e=>`盘 `+e.plate+` 已铺满`},checkTitle:`打印前请检查`,open_:{asked:`已请求 OrcaSlicer 打开此副本；除非已开启单实例模式，否则会在新窗口中打开。`,dirty:`如果副本没有打开，请在 OrcaSlicer 中保存或放弃更改，然后手动打开它。`,later:`任务在面板关闭期间完成。该副本尚未打开。`,failed:`无法自动打开。请手动打开文件。`,none:`未找到用于打开的 OrcaSlicer。请手动打开文件。`},copied:`路径已复制。`,close:`关闭`,savedTitle:`已保存的副本`,savedRecovery:`恢复文件夹`,savedBusy:`请关闭其他 OrcaSlicer 窗口，以检查可以移动哪些副本。`,savedUnavailable:`无法检查已保存的副本。请检查插件文件夹的访问权限后重试。`,savedChanged:`可移动的副本列表已更改。请检查并再次确认。`,savedMeta:t=>e(t.count)+` 个副本，`+e(Iy(t.bytes))+` MB`,savedText:t=>`可以将超过 `+e(t.days)+` 天 的副本移至恢复文件夹。当前打开的项目和上次成功生成的副本会保留在这里。请先检查是否有修改。`,savedRemove:t=>`移动超过 `+e(t.days)+` 天 的副本（`+e(t.old)+` 个）`,savedNone:t=>`没有超过 `+e(t.days)+` 天 且可移动的副本。`,savedConfirmTitle:`移动旧副本？`,savedConfirmText:t=>`要将超过 `+e(t.days)+` 天 的 `+e(t.old)+` 个副本（`+e(Iy(t.bytes))+` MB）移至插件存储区的恢复文件夹吗？如需释放磁盘空间，请手动删除该文件夹中的文件。`,savedConfirm:`移动`,savedKeep:`保留`,savedRemoved:t=>`已移动 `+e(t.count)+` 个副本（`+e(Iy(t.bytes))+` MB）。`,savedFailed:t=>`无法移动 `+e(t.failed)+` 个副本。请关闭已打开的副本后重试。`,savedNothing:`未移动任何副本。`,notifications:`通知`,copyFail:`无法自动复制。路径已选中：请按 Ctrl+C（Mac 上按 ⌘C）。`,req:`依赖项`,reqBlocked:e=>`自动摆放和铺满已停用：无法加载 `+e.names+`。请查看下方的依赖项。`,reqMissing:`未找到`,reqWhy:`用于测量零件轮廓。`,reqFix:`OrcaSlicer 会随插件一起安装它。请从 Orca Cloud 重新安装插件，让 OrcaSlicer 重新安装所需的包，然后重启 OrcaSlicer。`,reqCheck:`重新检查`,reqChecking:`正在检查…`}}var $=(e,t,n)=>e===1?t:n;function Ky(e){return{title:`Organizer`,sub:`Shape-Aware Arrange: fits and fills the plate by each part's outline.`,spacingLabel:`Spacing between parts`,spacingHelp:`Gap kept between each part's top-down outline, the bed edge and excluded areas. When the plate prints one object at a time, Orca's extruder clearance can raise it; the result says so.`,goHelp:`Fits the plate's objects and adds nothing. The result is a new file; your project is not changed.`,fillHelp:`Arranges the originals, then takes turns adding copies of parts that fit, up to 300 copies. Parts that did not fit are listed separately.`,busyHint:`A run is in progress. Wait for it to finish, or cancel it, to change these.`,adv:`Advanced`,advMeta:`rotation, copies`,help:`How it works`,result:`Result`,nothingYet:`Nothing arranged yet`,nothingYetText:`Arrange fits the plate's objects by their real outline. Fill then adds copies until nothing more fits. The result is a new file; your project is not changed.`,again:`New arrangement`,statusOffline:`No answer`,statusProblem:`No project`,statusReading:`Reading…`,rotationLabel:`Rotation`,optAuto:`Any angle`,optRight:`Keep angle or align to bed axes`,copiesLabel:`Most copies to add when filling`,copiesHelp:`Fill stops after this many copies, or sooner when the plate is full. Leave it empty to fill the plate (up to 300).`,copiesEmpty:`Until full`,optKeep:`Do not rotate`,rotationHelp:`Any angle tries orientations in 1° steps. Axis alignment keeps the current angle or uses 0°, 90°, 180° or 270° relative to the bed. Do not rotate keeps the current angle.`,cancel:`Cancel`,cancelPending:`Cancelling…`,open:`Open in OrcaSlicer`,openAgain:`Open again`,copy:`Copy path`,retry:`Try again`,retrying:`Trying…`,foot:`Brims, supports and skirts are not counted. Check the plate before printing.`,barLabel:`Progress`,loadingLabel:`Loading the project`,go:e=>`Arrange plate `+e.plate,fill:e=>`Fill plate `+e.plate,goNone:`Arrange current plate`,fillNone:`Fill current plate`,untitled:`untitled`,untitledProject:`Untitled project`,ref:e=>e.name+`, plate `+e.plate,sep:`: `,list:`, `,ctx:t=>t.name+` · plate `+t.plate+` selected`+(t.objects==null?``:` · `+e(t.objects)+` `+$(t.objects,`object`,`objects`)+` in the project`),ctxProblem:`Could not read the project. Open a project in OrcaSlicer, then try again.`,reading:`Reading project…`,emptyProject:`No objects found in the project. Add parts to a plate first.`,starting:`Starting…`,spacingErr:`Enter a spacing of 0 mm or more.`,spacingPasteErr:`Paste a number in millimetres with up to three decimal places. The only optional unit is mm.`,stale:e=>`The run below is for `+e.ref+`, not the current selection.`,offline:`Organizer is not answering.`,offlineHelp:`Check that it is enabled under Plugins in OrcaSlicer. Retrying automatically.`,bridgeMissing:`Waiting for the OrcaSlicer connection. Open Organizer in OrcaSlicer. This panel will reconnect automatically.`,launchMissing:`The plugin did not confirm the start. Check saved copies before starting again.`,checkRun:`Check status`,phase:{read:`Reading the project…`,footprint:`Measuring part outlines`,place:`Placing parts`,patterns:`Trying repeating patterns`,fill:`Adding copies`},plateLabel:e=>`Plate `+e.plate,countShort:t=>e(t.i+1)+` of `+e(t.n),count:t=>t.n==null?e(t.count??0)+` `+$(t.count??0,`copy`,`copies`)+` added`:e(t.i+1)+` of `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: cancelling…`,cancelled:e=>e.ref+`: cancelled. No arranged copy was saved or opened.`,cancelRemaining:e=>e.ref+`: cancelled. A temporary file remains at`,retryCleanup:`Retry file removal`,saving:e=>e.ref+`: saving the arranged copy…`,act:{arrange:`arrange`,fill:`fill`},failed:e=>e.ref+`: could not `+e.act+`.`,startFailed:e=>`Could not start: `+e.why,next:`Next: `,detailsLabel:`Technical details`,detailsCopy:`Copy`,detailsCopied:`Copied`,err:{bad_number:[`Spacing must be a number, 0 mm or more.`,`Enter a value such as 2 and try again.`],bad_step:[`The rotation step must be a number, 0° or more.`,`Use a step such as 15, or 0 to keep each part's orientation, and try again.`],bad_res:[`The grid size must be a number above 0 mm.`,`Use a grid size such as 0.5 and try again.`],bad_copies:t=>[`The number of copies must be a whole number from 1 to `+e(t.max)+`.`,`Enter a number of copies such as 10, or leave it empty to fill the plate, and try again.`],bad_rotation:[`Choose a rotation mode that keeps the angle, aligns to the bed axes or allows any angle.`,`Choose one of the three options.`],selection_changed:[`The selected project or plate changed.`,`Check the current selection and click again.`],no_model:[`The project file has no 3D model.`,`Save the project again in OrcaSlicer and retry.`],bad_unit:e=>[`The project uses `+e.unit+` as its unit; only millimetres can be arranged.`,`Convert the model to millimetres in OrcaSlicer, save it and retry.`],no_build:[`The project file has no build section.`,`Save the project again in OrcaSlicer and retry.`],bad_settings:e=>[e.whole?`The project file has a setting that is not a number.`:`The project has an invalid setting.`,`Save the project again in OrcaSlicer and retry.`],build_layout:[`The project file's layout cannot be edited safely.`,`Save the project again in OrcaSlicer (this rewrites the file) and retry.`],plate_missing:e=>[`Plate `+e.plate+` is not in the project's plate list.`,`Select an existing plate and retry.`],plate_gone:e=>[`Plate `+e.plate+` does not exist: the project has `+e.plates+` `+$(e.plates,`plate`,`plates`)+`.`,`Select one of the existing plates and retry.`],plate_locked:e=>[`Plate `+e.plate+` is locked in OrcaSlicer.`,`Unlock the plate in OrcaSlicer, then try again.`],plate_empty:e=>[`Plate `+e.plate+` has no printable objects.`,`Select another plate, or add parts to this one.`],bed_small:t=>[`The bed is smaller than the `+e(t.res)+` mm grid used to place parts.`,`Check the printer's bed shape in OrcaSlicer.`],spacing_large:t=>[`A spacing of `+e(t.spacing)+` mm leaves no room on this bed.`,`Enter a spacing below `+e(t.limit)+` mm and try again.`],clearance_large:t=>[`The plate prints by object, and the printer's extruder clearance radius of `+e(t.clearance)+` mm leaves no room on this bed.`,`Set the extruder clearance radius below `+e(t.limit)+` mm in the printer settings, or print layer by layer, and try again.`],missing_requirements:e=>[`Arrange and Fill need `+e.names+`, which could not be loaded.`,`Reinstall the plugin from Orca Cloud, restart OrcaSlicer and try again.`],unexpected:[`Something unexpected went wrong.`,`Try again. If it keeps happening, the details below help to diagnose it.`]},saveBusy:`Another window is using the copies folder. Run Arrange or Fill again when it finishes.`,saveFailed:e=>e.ref+`: could not save the arranged copy.\n"
    "Nothing was opened; earlier copies are unchanged.`,res:{placed:t=>`Placed `+e(t.placed)+` `+$(t.placed,`object`,`objects`)+`.`,added:t=>`Filled the plate with `+e(t.added)+` extra `+$(t.added,`copy`,`copies`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Stopped at the `+e(t.max)+`-copy limit.`,tower:`Kept an estimated prime tower area free, brim included. Its real size is only known after slicing: check it in Orca.`,clearance:t=>`Print sequence is By object: kept `+e(t.clearance)+` mm XY clearance between parts. Orca still checks height and print order.`,keep:`Rotation was off: every part kept its orientation.`,right:`Parts kept their angle or aligned to the bed axes.`,unplaced:e=>`Did not fit (moved above the plate): `+e.names},resWhat:{arrange:e=>`Plate `+e.plate+` arranged`,fill:e=>`Plate `+e.plate+` filled`},checkTitle:`Check before printing`,open_:{asked:`OrcaSlicer was asked to open this copy, in a new window unless single-instance mode is on.`,dirty:`If the copy did not open, save or discard your changes in OrcaSlicer, then open it by hand.`,later:`Finished while the panel was closed. The copy is not open yet.`,failed:`Could not open it automatically. Open the file by hand.`,none:`Could not find OrcaSlicer to open it. Open the file by hand.`},copied:`Path copied.`,close:`Close`,savedTitle:`Saved copies`,savedRecovery:`Recovery folder`,savedBusy:`Close other OrcaSlicer windows to check which copies can be moved.`,savedUnavailable:`Could not check saved copies. Check access to the plugin folder and try again.`,savedChanged:`The list of eligible copies changed. Review it and confirm again.`,savedMeta:t=>e(t.count)+` `+$(t.count,`copy`,`copies`)+`, `+e(Iy(t.bytes))+` MB`,savedText:t=>`You can move copies older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` to a recovery folder. The open project and the last successful copy stay here. Check for edits first.`,savedRemove:t=>`Move copies older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` (`+e(t.old)+`)`,savedNone:t=>`No copies older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` are eligible to move.`,savedConfirmTitle:`Move old copies?`,savedConfirmText:t=>`Move `+e(t.old)+` `+$(t.old,`copy`,`copies`)+` older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` (`+e(Iy(t.bytes))+` MB) to a recovery folder in plugin storage? To free up disk space, delete the files there manually.`,savedConfirm:`Move`,savedKeep:`Keep them`,savedRemoved:t=>`Moved `+e(t.count)+` `+$(t.count,`copy`,`copies`)+` (`+e(Iy(t.bytes))+` MB).`,savedFailed:t=>`Could not move `+e(t.failed)+` `+$(t.failed,`copy`,`copies`)+`. Close any open copies and try again.`,savedNothing:`Nothing was moved.`,notifications:`Notifications`,copyFail:`Copy failed. Path selected. Press Ctrl+C (⌘C on Mac).`,req:`Requirements`,reqBlocked:e=>`Arrange and Fill are off: `+e.names+` could not be loaded. See Requirements below.`,reqMissing:`Not found`,reqWhy:`Needed to measure part outlines.`,reqFix:`OrcaSlicer installs it with the plugin. Reinstall the plugin from Orca Cloud so OrcaSlicer installs its packages again, then restart OrcaSlicer.`,reqCheck:`Check again`,reqChecking:`Checking…`}}function qy(e){return{title:`Organizer`,sub:`Shape-Aware Arrange: encaixa e preenche a placa pelo contorno de cada peça.`,spacingLabel:`Espaçamento entre peças`,spacingHelp:`Folga mantida entre o contorno de cada peça visto de cima, a borda da mesa e as áreas excluídas. Se a placa imprime um objeto por vez, a folga da extrusora do Orca pode aumentá-la; o resultado avisa.`,goHelp:`Encaixa os objetos da placa e não adiciona nada. O resultado é um arquivo novo; o seu projeto não é alterado.`,fillHelp:`Arruma os originais e adiciona em rodízio até 300 cópias das peças que couberam. As peças que não couberam aparecem em uma lista separada.`,busyHint:`Uma execução está em andamento. Aguarde o fim, ou cancele, para alterar estes campos.`,adv:`Avançado`,advMeta:`rotação, cópias`,help:`Como funciona`,result:`Resultado`,nothingYet:`Nada arrumado ainda`,nothingYetText:`Arrumar encaixa os objetos da placa pelo contorno real. Preencher depois adiciona cópias até não caber mais nada. O resultado é um arquivo novo; o seu projeto não é alterado.`,again:`Nova arrumação`,statusOffline:`Sem resposta`,statusProblem:`Sem projeto`,statusReading:`Lendo…`,rotationLabel:`Rotação`,optAuto:`Qualquer ângulo`,optRight:`Manter o ângulo ou alinhar aos eixos da mesa`,copiesLabel:`Máximo de cópias ao preencher`,copiesHelp:`O preenchimento para depois deste número de cópias, ou antes, se a placa encher. Deixe vazio para preencher a placa (até 300).`,copiesEmpty:`Até encher`,optKeep:`Não girar`,rotationHelp:`Qualquer ângulo testa orientações de 1° em 1°. O alinhamento aos eixos mantém o ângulo atual ou usa 0°, 90°, 180° ou 270° em relação à mesa. Não girar mantém o ângulo atual.`,cancel:`Cancelar`,cancelPending:`Cancelando…`,open:`Abrir no OrcaSlicer`,openAgain:`Abrir de novo`,copy:`Copiar caminho`,retry:`Tentar novamente`,retrying:`Tentando…`,foot:`Brim, suportes e skirt não entram na conta. Confira a placa antes de imprimir.`,barLabel:`Progresso`,loadingLabel:`Carregando o projeto`,go:e=>`Arrumar placa `+e.plate,fill:e=>`Preencher placa `+e.plate,goNone:`Arrumar placa atual`,fillNone:`Preencher placa atual`,untitled:`sem título`,untitledProject:`Projeto sem título`,ref:e=>e.name+`, placa `+e.plate,sep:`: `,list:`, `,ctx:t=>t.name+` · placa `+t.plate+` selecionada`+(t.objects==null?``:` · `+e(t.objects)+` `+$(t.objects,`objeto`,`objetos`)+` no projeto`),ctxProblem:`Não foi possível ler o projeto. Abra um projeto no OrcaSlicer e tente novamente.`,reading:`Lendo o projeto…`,emptyProject:`Nenhum objeto encontrado no projeto. Adicione peças a uma placa primeiro.`,starting:`Iniciando…`,spacingErr:`Informe um espaçamento de 0 mm ou mais.`,spacingPasteErr:`Cole um número em milímetros com até três casas decimais. A única unidade opcional é mm.`,stale:e=>`A execução abaixo é de `+e.ref+`, não da seleção atual.`,offline:`O Organizer não está respondendo.`,offlineHelp:`Confira se ele está ativado em Plugins no OrcaSlicer. Tentando de novo automaticamente.`,bridgeMissing:`Aguardando a conexão com o OrcaSlicer. Abra o Organizer no OrcaSlicer. O painel vai se reconectar automaticamente.`,launchMissing:`O plugin não confirmou o início. Confira as cópias salvas antes de iniciar de novo.`,checkRun:`Verificar andamento`,phase:{read:`Lendo o projeto…`,footprint:`Medindo o contorno das peças`,place:`Posicionando as peças`,patterns:`Testando padrões repetidos`,fill:`Adicionando cópias`},plateLabel:e=>`Placa `+e.plate,countShort:t=>e(t.i+1)+` de `+e(t.n),count:t=>t.n==null?e(t.count??0)+` `+$(t.count??0,`cópia adicionada`,`cópias adicionadas`):e(t.i+1)+` de `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: cancelando…`,cancelled:e=>e.ref+`: cancelado. Nenhuma cópia arrumada foi salva ou aberta.`,cancelRemaining:e=>e.ref+`: cancelado. Ainda há um arquivo temporário em`,retryCleanup:`Tentar remover o arquivo de novo`,saving:e=>e.ref+`: salvando a cópia arrumada…`,act:{arrange:`arrumar`,fill:`preencher`},failed:e=>e.ref+`: não foi possível `+e.act+`.`,startFailed:e=>`Não foi possível iniciar: `+e.why,next:`Próximo passo: `,detailsLabel:`Detalhes técnicos`,detailsCopy:`Copiar`,detailsCopied:`Copiado`,err:{bad_number:[`O espaçamento deve ser um número de 0 mm ou mais.`,`Digite um valor como 2 e tente novamente.`],bad_step:[`O passo de rotação deve ser um número de 0° ou mais.`,`Use um passo como 15, ou 0 para manter a orientação de cada peça, e tente novamente.`],bad_res:[`O tamanho da grade deve ser um número acima de 0 mm.`,`Use um tamanho de grade como 0,5 e tente novamente.`],bad_copies:t=>[`O número de cópias deve ser um número inteiro de 1 a `+e(t.max)+`.`,`Digite um número de cópias como 10, ou deixe vazio para preencher a placa, e tente novamente.`],bad_rotation:[`A rotação pode manter o ângulo, alinhar aos eixos da mesa ou permitir qualquer ângulo.`,`Escolha uma das três opções.`],selection_changed:[`O projeto ou a placa selecionada mudou.`,`Confira a seleção atual e clique de novo.`],no_model:[`O arquivo do projeto não tem modelo 3D.`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],bad_unit:e=>[`O projeto usa `+e.unit+` como unidade; só é possível arrumar em milímetros.`,`Converta o modelo para milímetros no OrcaSlicer, salve e tente novamente.`],no_build:[`O arquivo do projeto não tem a seção de montagem (build).`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],bad_settings:e=>[e.whole?`O arquivo do projeto tem uma configuração que não é um número.`:`O projeto tem uma configuração inválida.`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],build_layout:[`A estrutura do arquivo do projeto não pode ser editada com segurança.`,`Salve o projeto de novo no OrcaSlicer (isso reescreve o arquivo) e tente novamente.`],plate_missing:e=>[`A placa `+e.plate+` não está na lista de placas do projeto.`,`Selecione uma placa existente e tente novamente.`],plate_gone:e=>[`A placa `+e.plate+` não existe: o projeto tem `+e.plates+` `+$(e.plates,`placa`,`placas`)+`.`,`Selecione uma das placas existentes e tente novamente.`],plate_locked:e=>[`A placa `+e.plate+` está travada no OrcaSlicer.`,`Destrave a placa no OrcaSlicer e tente novamente.`],plate_empty:e=>[`A placa `+e.plate+` não tem objetos imprimíveis.`,`Selecione outra placa ou adicione peças a esta.`],bed_small:t=>[`A mesa é menor que a grade de `+e(t.res)+` mm usada para posicionar as peças.`,`Confira o formato da mesa da impressora no OrcaSlicer.`],spacing_large:t=>[`Um espaçamento de `+e(t.spacing)+` mm não deixa espaço nesta mesa.`,`Digite um espaçamento menor que `+e(t.limit)+` mm e tente novamente.`],clearance_large:t=>[`A placa imprime um objeto por vez, e o raio de folga da extrusora da impressora, de `+e(t.clearance)+` mm, não deixa espaço nesta mesa.`,`Defina o raio de folga da extrusora abaixo de `+e(t.limit)+` mm nas configurações da impressora, ou imprima camada por camada, e tente novamente.`],missing_requirements:e=>[`Arrumar e Preencher precisam de `+e.names+`, que não puderam ser carregados.`,`Reinstale o plugin pelo Orca Cloud, reinicie o OrcaSlicer e tente novamente.`],unexpected:[`Algo inesperado deu errado.`,`Tente novamente. Se continuar, o detalhe técnico abaixo ajuda a diagnosticar.`]},saveBusy:`Outra janela está usando a pasta de cópias. Quando ela terminar, use Arrumar ou Preencher de novo.`,saveFailed:e=>e.ref+`: não foi possível salvar a cópia arrumada.\n"
    "Nada foi aberto; as cópias anteriores continuam intactas.`,res:{placed:t=>e(t.placed)+` `+$(t.placed,`objeto posicionado`,`objetos posicionados`)+`.`,added:t=>`Placa preenchida com `+e(t.added)+` `+$(t.added,`cópia extra`,`cópias extras`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Parou no limite de `+e(t.max)+` `+$(t.max,`cópia`,`cópias`)+`.`,tower:`Área estimada da torre de limpeza (prime tower) mantida livre, brim incluído. O tamanho real só é conhecido depois do fatiamento: confira no Orca.`,clearance:t=>`A sequência de impressão é Por objeto: mantida folga XY de `+e(t.clearance)+` mm entre as peças. O Orca ainda confere altura e ordem de impressão.`,keep:`Rotação desligada: cada peça manteve a orientação.`,right:`As peças mantiveram o ângulo ou foram alinhadas aos eixos da mesa.`,unplaced:e=>`Não couberam (movidas para fora da placa): `+e.names},resWhat:{arrange:e=>`Placa `+e.plate+` arrumada`,fill:e=>`Placa `+e.plate+` preenchida`},checkTitle:`Confira antes de imprimir`,open_:{asked:`O OrcaSlicer recebeu o pedido para abrir esta cópia em uma nova janela, a menos que o modo de instância única esteja ativado.`,dirty:`Se a cópia não abriu, salve ou descarte as suas alterações no OrcaSlicer e depois abra-a manualmente.`,later:`Concluído com o painel fechado. A cópia ainda não foi aberta.`,failed:`Não foi possível abrir automaticamente. Abra o arquivo manualmente.`,none:`Não foi possível encontrar o OrcaSlicer para abrir a cópia. Abra o arquivo manualmente.`},copied:`Caminho copiado.`,close:`Fechar`,savedTitle:`Cópias salvas`,savedRecovery:`Pasta de recuperação`,savedBusy:`Feche as outras janelas do OrcaSlicer para verificar quais cópias podem ser movidas.`,savedUnavailable:`Não foi possível verificar as cópias salvas. Confira o acesso à pasta do plugin e tente de novo.`,savedChanged:`A lista de cópias disponíveis mudou. Confira a lista e confirme de novo.`,savedMeta:t=>e(t.count)+` `+$(t.count,`cópia`,`cópias`)+`, `+e(Iy(t.bytes))+` MB`,savedText:t=>`É possível mover cópias com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` para uma pasta de recuperação. O projeto aberto e a última cópia criada com sucesso ficam aqui. Confira se houve edições.`,savedRemove:t=>`Mover cópias com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` (`+e(t.old)+`)`,savedNone:t=>`Não há cópias com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` disponíveis para mover.`,savedConfirmTitle:`Mover cópias antigas?`,savedConfirmText:t=>`Mover `+e(t.old)+` `+$(t.old,`cópia`,`cópias`)+` com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` (`+e(Iy(t.bytes))+` MB) para uma pasta de recuperação no armazenamento do plugin? Para liberar espaço, exclua os arquivos dessa pasta manualmente.`,savedConfirm:`Mover`,savedKeep:`Manter`,savedRemoved:t=>e(t.count)+` `+$(t.count,`cópia movida`,`cópias movidas`)+` (`+e(Iy(t.bytes))+` MB).`,savedFailed:t=>`Não foi possível mover `+e(t.failed)+` `+$(t.failed,`cópia`,`cópias`)+`. Feche as cópias abertas e tente de novo.`,savedNothing:`Nada foi movido.`,notifications:`Notificações`,copyFail:`Falha ao copiar. Caminho selecionado. Use Ctrl+C. No Mac, ⌘C.`,req:`Requisitos`,reqBlocked:e=>`Arrumar e Preencher estão desativados: `+e.names+` não puderam ser carregados. Veja Requisitos abaixo.`,reqMissing:`Não encontrado`,reqWhy:`Necessário para medir o contorno das peças.`,reqFix:`O OrcaSlicer instala junto com o plugin. Reinstale o plugin pelo Orca Cloud para o OrcaSlicer instalar os pacotes de novo e reinicie o OrcaSlicer.`,reqCheck:`Verificar de novo`,reqChecking:`Verificando…`}}var Jy=new Map([[`pt`,`pt-BR`],[`es`,`es`],[`de`,`de`],[`zh`,`zh-CN`],[`pl`,`pl`],[`ru`,`ru`]]),Yy=e=>Jy.get((e||``).toLowerCase().split(/[-_]/)[0])??`en`,Xy={en:`en-US`,\"pt-BR\":`pt-BR`,es:`es`,de:`de`,\"zh-CN\":`zh-CN`,pl:`pl-PL`,ru:`ru-RU`};function Zy(e){if(e===`es`||e===`de`){let t=(typeof navigator<`u`?navigator.languages??[]:[]).find(t=>t.toLowerCase().startsWith(e+`-`));if(t&&Intl.NumberFormat.supportedLocalesOf(t).length)return t}return Xy[e]}var Qy=new Map;function $y(e){let t=Qy.get(e);t||(t=new Intl.NumberFormat(Zy(e),{maximumFractionDigits:2}),Qy.set(e,t));let n=t;return e=>n.format(e)}function e2(e){let t=new Intl.PluralRules(Xy[e]);return(e,n,r)=>t.select(e)===`one`?n:r}var t2={en:Ky,\"pt-BR\":qy,es:Ry,de:Ly,\"zh-CN\":Gy,pl:Vy,ru:Wy},n2=new Map;function r2(e){let t=n2.get(e);return t||(t=t2[e]($y(e),e2(e)),n2.set(e,t)),t}var i2=r2(`en`);function a2(){let e=globalThis.orca;return!e||typeof e.postMessage!=`function`||typeof e.onMessage!=`function`?null:e}var o2={key:0,class:`saved-section`},s2={key:0,id:`saved-unavailable`,class:`oui-meta`,role:`status`},c2={class:`saved-body`},l2={class:`oui-meta`},u2={key:0,class:`oui-meta`},d2={key:2,id:`saved-none`,class:`oui-meta`},f2={key:2,id:`saved-recovery`,class:`oui-meta`,role:`status`},p2=P({__name:`SavedCopies`,setup(e){let{s:t,state:n,removeCopies:r,offerChanged:i}=oy(),a=j(!1),o=j(``);function s(){o.value=n.saved?.token??``,a.value=!!o.value}function c(){a.value=!1,r(o.value)}return Qn(()=>n.saved?.token,e=>{a.value&&o.value!==e&&(a.value=!1,i())}),(e,r)=>M(n).savedUnavailable||M(n).saved?.count||M(n).recovery?(L(),R(`div`,o2,[M(n).savedUnavailable?(L(),R(`p`,s2,O(M(t).savedUnavailable),1)):M(n).saved&&M(n).saved.count>0?(L(),z(M(Ng),{key:1,id:`saved`,title:M(t).savedTitle,meta:M(t).savedMeta(M(n).saved)},{default:N(()=>[B(`div`,c2,[B(`p`,l2,O(M(t).savedText({days:M(n).saved.days})),1),M(n).saved.busy?(L(),R(`p`,u2,O(M(t).savedBusy),1)):M(n).saved.old>0&&M(n).saved.token?(L(),z(M(l1),{key:1,id:`saved-remove`,class:`saved-remove`,type:`button`,severity:`secondary`,size:`small`,label:M(t).savedRemove({old:M(n).saved.old,days:M(n).saved.days}),onClick:s},null,8,[`label`])):(L(),R(`p`,d2,O(M(t).savedNone({days:M(n).saved.days})),1))]),V(M(K1),{visible:a.value,\"onUpdate:visible\":r[0]||=e=>a.value=e,class:`saved-confirm`,title:M(t).savedConfirmTitle,\"confirm-label\":M(t).savedConfirm,\"cancel-label\":M(t).savedKeep,danger:``,onConfirm:c},{default:N(()=>[B(`p`,null,O(M(t).savedConfirmText({old:M(n).saved.old,bytes:M(n).saved.old_bytes,days:M(n).saved.days})),1)]),_:1},8,[`visible`,`title`,`confirm-label`,`cancel-label`])]),_:1},8,[`title`,`meta`])):U(``,!0),M(n).recovery?(L(),R(`p`,f2,[H(O(M(t).savedRecovery),1),r[1]||=B(`br`,null,null,-1),B(`code`,null,O(M(n).recovery),1)])):U(``,!0)])):U(``,!0)}}),m2=(e,t)=>{let n=e.__vccOpts||e;for(let[e,r]of t)n[e]=r;return n},h2=m2(p2,[[`__scopeId`,`data-v-92addd22`]]),g2={id:`spacing-label`,for:`spacing`},_2=[`id`],v2={class:`actions`},y2={class:`more-body`},b2={class:`rotation`,\"aria-describedby\":`rotation-help`},x2={id:`rotation-label`},S2={id:`rotation-help`},C2=[`for`],w2={class:`oui-field`},T2={class:`labelled`},E2={for:`copies`},D2={id:`copies-help`},O2={class:`more-body`},k2={id:`subtitle`,class:`oui-meta`},A2={class:`terms`},j2={id:`spacing-help`,class:`oui-meta`},M2={id:`go-help`,class:`oui-meta`},N2={id:`fill-help`,class:`oui-meta`},P2={key:1,class:`reqs`,\"aria-labelledby\":`req`},F2={id:`req`,class:`reqs-title`},I2=[`data-req`],L2={class:`oui-meta fix`},R2={key:2,id:`busy-hint`,class:`oui-sr`},z2={id:`foot`,class:`foot`},B2=m2(P({__name:`ArrangeForm`,setup(e){let{s:t,lang:n,state:r,goLabel:i,fillLabel:a,blockedBy:o,blockedText:s,ctxProblem:c,run:l,recheck:u,setSpacing:d,rejectPaste:f,setRotation:p,setCopies:m}=oy(),h=G(()=>Zy(n.value)),g=G(()=>new Intl.NumberFormat(h.value).formatToParts(1.5).find(e=>e.type===`decimal`)?.value??`.`);function _(e){e.key===`.`&&g.value!==`.`&&(e.preventDefault(),e.stopPropagation(),e.target?.dispatchEvent(new KeyboardEvent(`keypress`,{key:g.value,bubbles:!0,cancelable:!0})))}function v(e){if(/^(?:\\d+|\\d*[.,]\\d{1,3})$/.test(e))return Number(e.replace(`,`,`.`));let t=new Intl.NumberFormat(h.value).formatToParts(12345.6).find(e=>e.type===`group`)?.value;if(!t)return NaN;let[n,r,i]=e.split(g.value);if(i!==void 0||r!==void 0&&!/^\\d{1,3}$/.test(r))return NaN;let a=n.split(t.trim()?t:/[ \\u00a0\\u202f]/);return a.length<2||!/^\\d{1,3}$/.test(a[0])||a.slice(1).some(e=>!/^\\d{3}$/.test(e))?NaN:Number(a.join(``)+(r?`.`+r:``))}function y(e){e.preventDefault(),e.stopPropagation();let t=v((e.clipboardData?.getData(`text`)??``).trim().replace(/\\s*mm$/i,``));e.target instanceof HTMLInputElement&&(e.target.value=Number.isFinite(t)?t.toLocaleString(h.value)+` mm`:``),Number.isFinite(t)?d(t):f()}let b=G(()=>[{value:`auto`,label:t.value.optAuto},{value:`right`,label:t.value.optRight},{value:`keep`,label:t.value.optKeep}]),x=G(()=>({pcInputText:{root:{\"aria-describedby\":r.validation?`spacing-error spacing-help`:`spacing-help`}}})),S=G(()=>o.value===`req-hint`?s.value:o.value===`context-problem`?c.value:o.value===`offline`?t.value.offline:``),C=e=>[e,S.value?o.value+`-reason`:o.value].filter(Boolean).join(` `),w=G(()=>!!o.value),ee=G(()=>r.requirements.filter(e=>e.status===`missing`));return(e,n)=>(L(),R(`form`,{class:`form`,novalidate:``,onSubmit:n[3]||=Ws(()=>{},[`prevent`])},[B(`div`,{class:`oui-field`,onKeypressCapture:_,onPasteCapture:y},[B(`label`,g2,O(M(t).spacingLabel),1),V(M(Ov),{\"input-id\":`spacing`,\"model-value\":M(r).spacing,min:0,step:.5,\"min-fraction-digits\":0,\"max-fraction-digits\":3,locale:h.value,suffix:` mm`,\"show-buttons\":``,disabled:M(r).busy,invalid:M(r).spacingInvalid,pt:x.value,title:M(t).spacingHelp,fluid:``,\"onUpdate:modelValue\":M(d)},null,8,[`model-value`,`locale`,`disabled`,`invalid`,`pt`,`title`,`onUpdate:modelValue`]),M(r).validation?(L(),z(M(py),{key:0,id:`spacing-error`,severity:`error`,closable:!1},{default:N(()=>[H(O(M(r).pasteError?M(t).spacingPasteErr:M(t).spacingErr),1)]),_:1})):U(``,!0)],32),S.value?(L(),R(`span`,{key:0,id:M(o)+`-reason`,class:`oui-sr`},O(S.value),9,_2)):U(``,!0),B(`div`,v2,[V(M(l1),{id:`go`,label:M(i),disabled:w.value,\"aria-describedby\":C(`go-help`),title:M(t).goHelp,onClick:n[0]||=e=>M(l)(`arrange`)},{icon:N(()=>[V(M(Lh),{icon:M(Qh),size:14},null,8,[`icon`])]),_:1},8,[`label`,`disabled`,`aria-describedby`,`title`]),V(M(l1),{id:`fill`,label:M(a),severity:`secondary`,disabled:w.value,\"aria-describedby\":C(`fill-help`),title:M(t).fillHelp,onClick:n[1]||=e=>M(l)(`fill`)},{icon:N(()=>[V(M(Lh),{icon:M(sg),size:14},null,8,[`icon`])]),_:1},8,[`label`,`disabled`,`aria-describedby`,`title`])]),V(M(Ng),{id:`adv`,class:`more`,title:M(t).adv,meta:M(t).advMeta},{default:N(()=>[B(`div`,y2,[B(`fieldset`,b2,[B(`legend`,x2,O(M(t).rotationLabel),1),V(M(T0),{class:`hint`,label:M(t).rotationLabel},{default:N(()=>[B(`span`,S2,O(M(t).rotationHelp),1)]),_:1},8,[`label`]),(L(!0),R(I,null,li(b.value,e=>(L(),R(`div`,{key:e.value,class:`choice`},[V(M(jy),{\"model-value\":M(r).rotation,\"input-id\":`rotation-`+e.value,name:`rotation`,value:e.value,disabled:M(r).busy,\"onUpdate:modelValue\":M(p)},null,8,[`model-value`,`input-id`,`value`,`disabled`,`onUpdate:modelValue`]),B(`label`,{for:`rotation-`+e.value},O(e.label),9,C2)]))),128))]),B(`div`,w2,[B(`div`,T2,[B(`label`,E2,O(M(t).copiesLabel),1),V(M(T0),{label:M(t).copiesLabel},{default:N(()=>[B(`span`,D2,O(M(t).copiesHelp),1)]),_:1},8,[`label`])]),V(M(Ov),{\"input-id\":`copies`,\"model-value\":M(r).copies,min:1,max:M(300),\"max-fraction-digits\":0,\"use-grouping\":!1,disabled:M(r).busy,pt:{pcInputText:{root:{\"aria-describedby\":`copies-help`}}},placeholder:M(t).copiesEmpty,\"show-buttons\":``,fluid:``,\"onUpdate:modelValue\":M(m)},null,8,[`model-value`,`max`,`disabled`,`placeholder`,`onUpdate:modelValue`])])])]),_:1},8,[`title`,`meta`]),V(M(Ng),{id:`help`,class:`more`,title:M(t).help},{default:N(()=>[B(`div`,O2,[B(`p`,k2,O(M(t).sub),1),B(`dl`,A2,[B(`dt`,null,O(M(t).spacingLabel),1),B(`dd`,j2,O(M(t).spacingHelp),1),B(`dt`,null,O(M(i)),1),B(`dd`,M2,O(M(t).goHelp),1),B(`dt`,null,O(M(a)),1),B(`dd`,N2,O(M(t).fillHelp),1)])])]),_:1},8,[`title`]),V(h2,{class:`more`}),ee.value.length?(L(),R(`section`,P2,[B(`h2`,F2,O(M(t).req),1),V(M(X0),{\"check-label\":M(r).rechecking?M(t).reqChecking:M(t).reqCheck,checking:M(r).rechecking,onCheck:n[2]||=e=>M(u)()},{default:N(()=>[(L(!0),R(I,null,li(ee.value,e=>(L(),R(`div`,{key:e.id,class:`req`,\"data-req\":e.id},[V(M(G0),{name:e.name,why:M(t).reqWhy,status:`missing`,\"status-label\":M(t).reqMissing},null,8,[`name`,`why`,`status-label`]),e.detail?(L(),z(M(vg),{key:0,label:M(t).detailsLabel,text:e.detail,\"copy-label\":M(t).detailsCopy,\"copied-label\":M(t).detailsCopied},null,8,[`label`,`text`,`copy-label`,`copied-label`])):U(``,!0)],8,I2))),128)),B(`p`,L2,O(M(t).reqFix),1)]),_:1},8,[`check-label`,`checking`])])):U(``,!0),M(r).busy?(L(),R(`p`,R2,O(M(t).busyHint),1)):U(``,!0),B(`p`,z2,[V(M(Lh),{icon:M(fg),size:14,tone:`warn`},null,8,[`icon`]),B(`span`,null,O(M(t).foot),1)])],32))}}),[[`__scopeId`,`data-v-a85f437c`]]),V2=[`aria-label`],H2=m2(P({__name:`JobProgress`,setup(e){let{s:t,state:n,percent:r,jobView:i,countText:a,cancel:o}=oy();return(e,s)=>M(n).busy?(L(),R(`section`,{key:0,id:`job`,class:ve([`job`,{\"count-detail\":M(r)==null}]),\"aria-label\":M(t).barLabel},[V(M(h0),{compact:``,name:M(i).name,progress:M(r),\"progress-label\":M(t).barLabel,count:M(i).figure,detail:M(i).detail,\"progress-text\":M(a)||void 0},{status:N(()=>[V(M(y0),{state:`busy`,label:M(i).phase},null,8,[`label`])]),actions:N(()=>[V(M(l1),{id:`cancel`,label:M(n).cancelling?M(t).cancelPending:M(t).cancel,severity:`secondary`,\"aria-disabled\":M(n).cancelling,\"aria-busy\":M(n).cancelling,fluid:``,onClick:s[0]||=e=>M(o)()},{icon:N(()=>[V(M(Lh),{icon:M(pg),size:14},null,8,[`icon`])]),_:1},8,[`label`,`aria-disabled`,`aria-busy`])]),_:1},8,[`name`,`progress`,`progress-label`,`count`,`detail`,`progress-text`])],10,V2)):U(``,!0)}}),[[`__scopeId`,`data-v-d25af313`]]),U2=[`title`,`aria-busy`],W2=[`aria-label`],G2={class:`oui-sr`},K2={class:`context-where`,\"aria-hidden\":`true`},q2={class:`context-name oui-truncate`},J2=P({__name:`PanelHeader`,setup(e){let{s:t,state:n,ctxText:r,ctxProblem:i,plateText:a,projectName:o,loading:s,again:c}=oy();return(e,l)=>(L(),z(M(Xh),{name:M(t).title},ui({mark:N(()=>[l[1]||=B(`svg`,{viewBox:`0 0 24 24`,fill:`currentColor`},[B(`path`,{\"fill-rule\":`evenodd`,d:`M5.5 2.2h13a3.3 3.3 0 0 1 3.3 3.3v13a3.3 3.3 0 0 1-3.3 3.3h-13a3.3 3.3 0 0 1-3.3-3.3v-13a3.3 3.3 0 0 1 3.3-3.3zm0 1.5a1.8 1.8 0 0 0-1.8 1.8v13a1.8 1.8 0 0 0 1.8 1.8h13a1.8 1.8 0 0 0 1.8-1.8v-13a1.8 1.8 0 0 0-1.8-1.8z`}),B(`rect`,{x:`4.7`,y:`4.7`,width:`9.3`,height:`9.5`}),B(`rect`,{x:`14.8`,y:`4.7`,width:`4.5`,height:`9.5`}),B(`rect`,{x:`4.7`,y:`15`,width:`4.5`,height:`4.3`}),B(`rect`,{x:`10`,y:`15`,width:`9.3`,height:`4.3`})],-1)]),status:N(()=>[B(`span`,{id:`context`,class:`context oui-truncate`,title:M(s)?M(t).loadingLabel:M(r),\"aria-busy\":M(s)},[M(n).offline?(L(),z(M(y0),{key:0,state:`offline`,label:M(t).statusOffline},null,8,[`label`])):M(s)?(L(),R(I,{key:1},[V(M(y0),{state:`connecting`,label:M(t).statusReading},null,8,[`label`]),B(`span`,{id:`loading`,class:`oui-sr`,role:`progressbar`,\"aria-label\":M(t).loadingLabel},null,8,W2)],64)):M(i)?(L(),z(M(y0),{key:2,state:`warn`,label:M(t).statusProblem},null,8,[`label`])):M(a)?(L(),R(I,{key:3},[B(`span`,G2,O(M(r)),1),B(`span`,K2,[B(`strong`,q2,O(M(o)),1),H(` · `+O(M(a)),1)])],64)):(L(),R(I,{key:4},[H(O(M(r)),1)],64))],8,U2)]),_:2},[M(n).resultVisible&&!M(n).formOpen&&!M(n).busy?{name:`actions`,fn:N(()=>[V(M(l1),{id:`again`,class:`again`,\"aria-label\":M(t).again,title:M(t).again,severity:`secondary`,size:`small`,onClick:l[0]||=e=>M(c)()},{icon:N(()=>[V(M(Lh),{icon:M(Qh),size:14},null,8,[`icon`])]),_:1},8,[`aria-label`,`title`])]),key:`0`}:void 0]),1032,[`name`]))}}),Y2={id:`offline-text`},X2=m2(P({__name:`PanelNotices`,setup(e){let{s:t,state:n,staleText:r,ctxProblem:i,ctxDetail:a,blockedText:o,empty:s,retry:c,poll:l}=oy();return(e,u)=>(L(),R(I,null,[V(M(Eg),{show:M(n).offline,id:`offline`,tone:`error`,title:M(t).offline,dismissible:!M(n).bridgeMissing,\"dismiss-key\":`offline:${M(n).offlineAt}`,\"close-label\":M(t).close},{actions:N(()=>[V(M(l1),{id:`retry`,label:M(n).retrying?M(t).retrying:M(t).retry,severity:`secondary`,text:``,size:`small`,loading:M(n).retrying,onClick:u[0]||=e=>M(c)()},{icon:N(()=>[V(M(Lh),{icon:M(dg),size:14},null,8,[`icon`])]),_:1},8,[`label`,`loading`])]),default:N(()=>[B(`span`,Y2,O(M(n).bridgeMissing?M(t).bridgeMissing:M(t).offlineHelp),1)]),_:1},8,[`show`,`title`,`dismissible`,`dismiss-key`,`close-label`]),V(M(Eg),{show:M(n).launchMissing,id:`launch-missing`,tone:`warn`,title:M(t).launchMissing},{actions:N(()=>[V(M(l1),{id:`check-run`,label:M(t).checkRun,severity:`secondary`,text:``,size:`small`,onClick:u[1]||=e=>M(l)()},null,8,[`label`])]),_:1},8,[`show`,`title`]),V(M(Eg),{show:!!M(i),id:`context-problem`,class:`context-problem`,tone:`warn`,role:`alert`,title:M(i),dismissible:``,\"dismiss-key\":`ctx-problem:${M(a)}`,\"close-label\":M(t).close,details:M(a),\"details-label\":M(t).detailsLabel,\"copy-label\":M(t).detailsCopy,\"copied-label\":M(t).detailsCopied},null,8,[`show`,`title`,`dismiss-key`,`close-label`,`details`,`details-label`,`copy-label`,`copied-label`]),V(M(Eg),{show:M(s),id:`empty`,tone:`info`,title:M(t).emptyProject},null,8,[`show`,`title`]),V(M(Eg),{show:!!M(o),id:`req-hint`,tone:`warn`,title:M(o),dismissible:``,\"dismiss-key\":`req:${M(o)}`,\"close-label\":M(t).close},null,8,[`show`,`title`,`dismiss-key`,`close-label`]),V(M(Eg),{show:!!(M(n).stale||M(n).staleRef),id:`stale`,tone:`warn`,title:M(r),dismissible:``,\"dismiss-key\":`stale:${M(r)}`,\"close-label\":M(t).close},null,8,[`show`,`title`,`dismiss-key`,`close-label`])],64))}}),[[`__scopeId`,`data-v-e60fd720`]]),Z2={key:0,class:`outcome`,\"aria-hidden\":`true`},Q2={key:1,class:`checks`},$2={id:`checks-title`,class:`checks-title`},e4={\"aria-labelledby\":`checks-title`},t4=[`data-i`],n4=[`data-i`],r4=m2(P({__name:`ResultCard`,setup(e){let{s:t,state:n,statusView:r,result:i,open:a,pathCopied:o}=oy(),s=G(()=>r.value.lines.map((e,t)=>({...e,index:t}))),c=(...e)=>s.value.filter(t=>e.includes(t.kind)),l=G(()=>c(`check`)),u=G(()=>c(`note`)),d=G(()=>c(`open`)[0]),f={asked:`pending`,later:`idle`,dirty:`warn`,failed:`warn`,none:`warn`},p=G(()=>i.value.open===`failed`||i.value.open===`none`),m=G(()=>i.value.open===`asked`),h=()=>typeof navigator<`u`&&!!navigator.clipboard&&typeof navigator.clipboard.writeText==`function`,g=()=>({open:m.value?t.value.openAgain:t.value.open,copyPath:h()?t.value.copy:void 0,copied:t.value.copied}),_=G(()=>!r.value.error&&!!(n.stale||n.staleRef)),v=G(()=>_.value?c(`main`,`info`):[]),y=G(()=>_.value?c(`warn`):[]);return(e,r)=>M(n).resultVisible?(L(),z(M(cv),{id:`result`,key:M(n).path??``,class:`result`,title:M(i).name,file:M(i).file,meta:M(i).meta,path:M(n).path,failed:p.value||!h(),labels:g(),asked:m.value,bare:``,\"open-id\":`open`,onOpen:r[0]||=e=>M(a)(),onCopied:M(o)},ui({default:N(()=>[v.value.length||y.value.length?(L(),R(`div`,Z2,[(L(!0),R(I,null,li(v.value,e=>(L(),R(`p`,{key:e.key},O(e.text),1))),128)),(L(!0),R(I,null,li(y.value,e=>(L(),z(M(y0),{key:e.key,state:`warn`,variant:`plain`},{default:N(()=>[H(O(e.text),1)]),_:2},1024))),128))])):U(``,!0),l.value.length?(L(),R(`div`,Q2,[B(`p`,$2,[V(M(Lh),{icon:M(fg),size:14,tone:`warn`},null,8,[`icon`]),H(O(M(t).checkTitle),1)]),B(`ul`,e4,[(L(!0),R(I,null,li(l.value,e=>(L(),R(`li`,{key:e.key,\"data-i\":e.index},O(e.text),9,t4))),128))])])):U(``,!0),(L(!0),R(I,null,li(u.value,e=>(L(),R(`p`,{key:e.key,class:`note`,\"data-i\":e.index},O(e.text),9,n4))),128))]),_:2},[d.value?{name:`status`,fn:N(()=>[V(M(y0),{id:`open-status`,state:f[M(i).open??`later`],variant:`plain`,\"data-i\":d.value.index},{default:N(()=>[H(O(d.value.text),1)]),_:1},8,[`state`,`data-i`])]),key:`0`}:void 0]),1032,[`title`,`file`,`meta`,`path`,`failed`,`labels`,`asked`,`onCopied`])):U(``,!0)}}),[[`__scopeId`,`data-v-cd4bc38d`]]),i4=[`aria-busy`],a4=[`data-i`],o4=[`data-i`],s4=[`data-i`],c4=[`data-i`],l4=m2(P({__name:`StatusBlock`,setup(e){let{s:t,state:n,statusView:r,retryCleanup:i}=oy(),a=e=>({head:e[0],rest:e.slice(1)}),o=G(()=>r.value.lines.map((e,t)=>({...e,index:t}))),s=G(()=>r.value.error),c=G(()=>n.status?.kind===`job`&&n.status.msg?.remaining),l=G(()=>o.value.filter(e=>e.kind===`main`||e.kind===`cause`||e.kind===`next`||e.kind===`info`)),u=G(()=>o.value.filter(e=>e.kind===`warn`)),d=G(()=>o.value.filter(e=>e.kind!==`detail`)),f=G(()=>o.value.find(e=>e.kind===`detail`)),p=G(()=>n.resultVisible&&!s.value&&!!(n.stale||n.staleRef)),m=(e,t=``)=>`status:${e}:${n.job??``}:${t}`;return Qn(G(()=>s.value?[]:u.value.map(e=>m(`warn`,e.text))),(e,t)=>t.filter(t=>!e.includes(t)).forEach(e=>{try{sessionStorage.removeItem(`oui-banner:`+e)}catch{}})),(e,r)=>(L(),R(I,null,[B(`div`,{id:`status`,class:ve([`status`,{\"oui-sr\":M(n).busy||p.value}]),role:`status`,\"aria-live\":`polite`,\"aria-atomic\":`true`,\"aria-busy\":M(n).busy},[M(n).busy||p.value?(L(!0),R(I,{key:0},li([...l.value,...u.value],e=>(L(),R(`span`,{key:e.key,\"data-i\":e.index,class:`line`},O(e.text),9,a4))),128)):(L(),R(I,{key:1},[V(M(Eg),{show:!s.value&&l.value.length>0,role:`none`,tone:M(n).resultVisible?`success`:`neutral`,title:a(l.value).head?.text??``,\"data-i\":a(l.value).head?.index,dismissible:!c.value,\"dismiss-key\":m(`outcome`,a(l.value).head?.text),\"close-label\":M(t).close},ui({_:2},[a(l.value).rest.length?{name:`default`,fn:N(()=>[(L(!0),R(I,null,li(a(l.value).rest,e=>(L(),R(`span`,{key:e.key,class:ve([`line`,e.kind]),\"data-i\":e.index},O(e.text),11,o4))),128))]),key:`0`}:void 0,c.value?{name:`actions`,fn:N(()=>[V(M(l1),{id:`retry-cleanup`,label:M(t).retryCleanup,severity:`secondary`,text:``,size:`small`,onClick:r[0]||=e=>M(i)()},null,8,[`label`])]),key:`1`}:void 0]),1032,[`show`,`tone`,`title`,`data-i`,`dismissible`,`dismiss-key`,`close-label`]),(L(!0),R(I,null,li(u.value,e=>(L(),z(M(Eg),{key:e.key,show:!s.value,role:`none`,tone:`warn`,title:e.text,\"data-i\":e.index,dismissible:``,\"dismiss-key\":m(`warn`,e.text),\"close-label\":M(t).close},null,8,[`show`,`title`,`data-i`,`dismiss-key`,`close-label`]))),128))],64))],10,i4),V(M(Eg),{show:s.value,id:`status-error`,tone:`error`,title:a(d.value).head?.text??``,\"data-i\":a(d.value).head?.index,dismissible:``,\"dismiss-key\":`${m(`error`,a(d.value).head?.text)}:${M(n).errorSeq}`,\"close-label\":M(t).close,details:f.value?.text,\"details-label\":M(t).detailsLabel,\"copy-label\":M(t).detailsCopy,\"copied-label\":M(t).detailsCopied},ui({_:2},[a(d.value).rest.length?{name:`default`,fn:N(()=>[(L(!0),R(I,null,li(a(d.value).rest,e=>(L(),R(`span`,{key:e.key,class:ve([`line`,e.kind]),\"data-i\":e.index},O(e.text),11,s4))),128))]),key:`0`}:void 0,f.value?{name:`details`,fn:N(()=>[B(`span`,{\"data-i\":f.value.index},O(f.value.text),9,c4)]),key:`1`}:void 0]),1032,[`show`,`title`,`data-i`,`dismiss-key`,`close-label`,`details`,`details-label`,`copy-label`,`copied-label`])],64))}}),[[`__scopeId`,`data-v-facd8b32`]]),u4=`data:image/webp;base64,UklGRnoJAABXRUJQVlA4WAoAAAAQAAAAPwEAPwEAQUxQSOkAAAARgFpt2/LmCeu4fFsENmCVCbAzcIcgG1vHEHZl/G1lZX5XZm7YP8UnIiYAABzBSeuzRdbblYzBQP+4/dki7Is15Opj1j9bpH0adgIwpRZvH4ddwHSLubdRRJrUac37ii3uXqdt8rQWWuwt02eDPq/0OaNPlT5l+atEn136nNKnLP/Jf/Lfb3AN+tzQ5/vvCX1K9CnLf/Kf/Cf/yX/yn/wn/8l/8p/8J//Jf/Kf/Cf/yX/y3w+UyjN75ufI85JNXXPn0HhmqXObAkyJOI/DLgCmRJunYSd6zVSTMm/WkAsDI0WbLp/WSAAcBgBWUDggaggAADBCAJ0BKkABQAE+YTCWRyQjIqEjtepIgAwJZ27dXWA646poWyjZ6dAH5gPOA9HnoAf1XqY/6X6gHlve05kZ3oOz7jtTc7qtOJVbN/4KH+ybDxxEiKBLAIvn1E6DlyRNVFlGy9NQnApqosrbEzolQphWGhsUCR3caiEHcVjPGXw4KqKWe/9EAflkKh1UPs+FElX2QBL5K8WDYiO5kA7CxcQtkoIpVLy1WYLVjOJvRru0Nn8s9pAA7qngy6zhmF8RRxzzolURsHbCAcpWtt2JhKY9EAY7Grv/iGL6Ll6IBYn02OzJraLXqSFfD0O4qPgT6DLfrOAA8meS/Pe418Pu3RlsiRCtRymolhp8QZZWiIlIVHHVQIdyIpQGXkKZMpFRoNqtjytobfHnkC8mZ16OLtUDkhCUud7UWVYm5Yck5tk911kALbYGGS6lJnNBwK+XwRFjBpNnRXLQ8KyUfT4A8Buo45eTwFvJU8jE3UwvrW3fap4ALGSuQ6bsRucFwudMaJceArE4FXiAhm/ATNAtmwtG0ly6M9PkwESJunrwbjVBsxIm46oJNL9bIGvnES2N3zWCQOtPvgNbAF9aMtCozBoEYnDY5WHgn+IWNJQTHjur8QxL6fMXEi7NlrUHvbi/iAosxo9XcX69ioyj5E5i8qjuL9dz4zfOw4uGlFK4T/GdanzU1UWVtiZ21vXKDrTQ4O0FGFAJbMpSxAAA/vKf1OJVSQU/i4zt7NHuXaJVqvsxoLpX6JR5YKU8la3dT0K/ic57jBqEe0lq9sg9uyo2m8KMQLjbhnPT/WZCAbCiUKoEZf2BO8A1vCP3O4fiJJrpAisEmQvVepQbP9UyvPs8+6uZW+BZ09O0kZobmpU8HHNsnPvYam2HKrpu+slB/cdMEWcluEdN91Kg2Xj/4WQ0RqUwwrQYEFVdaNZ63VA7jH6/P+9J5G9mf2dzDDKGQ3uUiWTcESlG0Sq8MDFcf7Mfgvz2DDIAL3Km/UFncuIdM3OAHAV/G8+VVfIcc6dW+E9P0HheaPKJ77xVgg0IG8HIGlE1Viu9Z1+fQKetmnGS+tjSlRKrLzwe7UpvoE16lkTubzD4dOGv/+kyM4tyhPWEwTXMDmoBiPpxZZfp1if356WZ5BUDEUEmyMc4/t8MncCfl8Ch7Tv2o6k89MuNazeAVC/VIjubNp6KhiWzNOAysXwSgpdTl0cF2Q8rg0pFFRke4XaTFld4ZPU0d2bEoI/l1emZjBBHNVXpNdczSZUAWZzv1CvQp9k2OqmUHDAWL+PFQRblfGn74ewLOfc31gpxNLHpd5rMI/f4vUtuSf8na6EhXm3gtrFejtjTNtgKgm7BdkXZUbMv4+mXXm4AJx0aHXFpGZqDqIEjl5Ht6AzRvr4NbxIb1DHzR38T6GPDMlxKrp8wzlXVTjMeMfL5NjnD5Us+3CysQgXdCl3RSS6LU59GkcA/I5s2fN3J8tn59/MwEYOVWtZAnxKmmKA+uey90Z0v4TPWlIP+O530C5vnyXptv8k87ARs1QKcB66XD9fV3CNu+jG6xjRo1hNkEzw3TYW5Kvw/tmzQd2bCN69h8md9uVIUjgEs9ZFa9sMbXqy1s6LvUPUbhhZ9jw4gMvsQmPkqAAPcqTr79LRZWJnlWOHhOEIBpsCH1VtGLr8X9Qbp/WwvTlpNn54NLL5da7t1ZDk3HS0qdFMx8vAUw9NmebTA8+aIKQ2i3266AZAlmxWOskmzHU7MQjl0f9agQwV2ey0kXp/9TRf/YjOq/xSaPO1oldCewsmnfuTHlpQRFxZ/6c+Rvsk7MRWr/vKd76Elp4zwKfkF62o7yQF/SqR9tsyAOHA4uAsHEv0eG3aEJytchmEusfkq9Ln1vJuVwI4UN3k30rq00hZrWN9OtMGCFL31HmJpdP1u033sHeweYEwHcHCKOlPg6v+LRywPu6t8sI0TMsD49zWfXOT5n9v/m+ZLjTOTZ56glo8dVXejJvl5nf8PMf8Q3YV22azLoHV8Hzwtg8YXR6QYnIoDoMGkYjAYRo1qJm69+8R74c1X46Qd7b06cFeCDTj9pe72flhn/d+W7vEJjriUT3sGxomH1Lug4d58QY12NGGvgJ0M6lHkbdlpejtHIJmDIv71SubVbg63NXNkpja88sUMhIqNhEADkUbEOB9qOJC0bXdB1q18bPrn8I0yBdiO40xQuKps63F0RjwjplRz7h5QrYrvsYsvh3uJhlPu4J77AvqS8eOw9mmmws0HilUtWpEyxom/8WRDIBIk9VlksX4KtJbmn6ISOMyYOEe8NJKXFJrKDFdHjisx+SeOvpDgwsaUHAKdFXrRDg0mxiAg3/laJTGUeh3sWNzGYkiPaZH/eMtQZXEAy08Farny0JHugXVuYEPFan2tNzjw5kwJbqB03OixN+uVMz01Hb9iRxjTFfKg6tFO0AG6yWpHD8j0bpGzmsTj4TMGBZBQbXJFL+44duJmY6rBDAOScS2yZzbv8Gk66I1lkMZtlMJzJ6JSFyJQH2wRzJdNQAQcNzpKI/iG6ZSQfdR5Z7P7IKJQ4HMcHy56Mhtkyzw7LAHaIplw3NHQ55+YPSd438zglX4s56/wMIOJT27gIx6N52KUAxiXRPGSZQYUFeSF4qJaoHOqfDdiSlECAfyXjghxT2oUuSyo9JUHNiVcnZtLplRfJfVFrhOqGHc+1e7hVpqd5oOBSG/GWy0HUTw5z4DMiFjdRnVgh2nVs0M+OSLIylitJK317RkNvkqPYWC7Ya/Q63VNMZX97zds4gUUy8Eb+NpvZ3XzMxesbt4PcFpvkBph4yhauq++1p6ACnMlVqlwuO6JfQB/jAMK9bGajFIyA3nwL1nf3UH8HjoW/sl/PzkX/AAAAA==`,d4={class:`oui-page panel`},f4=[`data-view`,`data-result`],p4={class:`pane-side`},m4=P({__name:`App`,props:{organizer:{}},setup(e){let t=e;Kn(ay,t.organizer);let{s:n,lang:r,state:i,start:a,stop:o}=t.organizer,s=G(()=>i.busy?`running`:i.resultVisible&&!i.formOpen?`result`:`form`),c=G(()=>!i.busy&&!i.resultVisible),l=tp(),u={...l.config.locale};return Xn(()=>{document.documentElement.lang=r.value,document.title=n.value.title;let e=Oh(r.value).locale;l.config.locale={...u,...e,aria:{...u.aria,...e?.aria}}}),Qn(()=>i.focus,async e=>{e&&(await An(),document.getElementById(e.id)?.focus())}),Kr(a),Yr(o),(e,t)=>(L(),R(I,null,[V(J2),B(`main`,d4,[V(X2),B(`div`,{class:`grid`,\"data-view\":s.value,\"data-result\":M(i).resultVisible||void 0},[V(B2,{class:`pane-form`}),B(`div`,p4,[V(l4),V(M(N0),{class:ve([`side`,{idle:c.value}]),title:M(n).result,icon:M(og),tone:`neutral`},{default:N(()=>[V(H2),V(r4),c.value?(L(),z(M(Vg),{key:0,image:M(u4),title:M(n).nothingYet,text:M(n).nothingYetText},null,8,[`image`,`title`,`text`])):U(``,!0)]),_:1},8,[`class`,`title`,`icon`])])],8,f4)]),V(M(iy),{class:`arrange-notices`,position:`bottom-left`,\"close-label\":M(n).close,label:M(n).notifications},null,8,[`close-label`,`label`])],64))}});function h4(e){let t=e.trim(),n=/^rgba?\\(\\s*(\\d+)[ ,]+(\\d+)[ ,]+(\\d+)/i.exec(t);if(n)return[Number(n[1]),Number(n[2]),Number(n[3])];let r=/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(t);if(r){let e=r[1].length===3?[...r[1]].map(e=>e+e).join(``):r[1];return[0,2,4].map(t=>parseInt(e.slice(t,t+2),16))}return null}function g4([e,t,n]){let[r,i,a]=[e,t,n].map(e=>{let t=e/255;return t<=.03928?t/12.92:((t+.055)/1.055)**2.4});return .2126*r+.7152*i+.0722*a}function _4(e){let t=h4(e);if(t)return t;try{let t=document.createElement(`canvas`).getContext(`2d`);return t?(t.fillStyle=`#000`,t.fillStyle=e,h4(t.fillStyle)):null}catch{return null}}function v4(){try{for(let e of[document.documentElement,document.body]){let t=e?getComputedStyle(e).getPropertyValue(`--orca-bg`):``,n=t?_4(t):null;if(n)return g4(n)<.4?`dark`:`light`}return window.matchMedia&&window.matchMedia(`(prefers-color-scheme: dark)`).matches?`dark`:`light`}catch{return`light`}}function y4(e,t,n={}){let r=e=>t.split(`.`).reduce((e,t)=>e==null?e:e[t],e),i=r(r2(e))??r(i2);return typeof i==`function`?i(n):String(i)}function b4(e,t,n){return n.split(`\n"
    "`).map((n,r)=>({key:`${e}-${r}`,kind:t,text:n}))}function x4(e,t,n){let r=!!t&&t.code!==`unexpected`&&t.code in i2.err,[i,a]=S4(e,r?t.code:`unexpected`,t),o=r||!n?[]:[{key:`detail`,kind:`detail`,text:n}];return{why:i,lines:[...b4(`next`,`next`,r2(e).next+a),...o]}}function S4(e,t,n){let r=r2(e).err[t],i=typeof r==`function`?r(n??{code:t}):r;return[i[0],i[1]]}function C4(e,t,n){let r=r2(e),i=$y(e),a=n.plate==null?``:t(n),o={ref:a};switch(n.code){case`reading`:return{lines:b4(`info`,`info`,a+r.sep+r.reading),progress:null};case`progress`:{let e=n.phase&&i2.phase[n.phase]?r.phase[n.phase]:null;return e?{lines:b4(`info`,`info`,a+r.sep+e),progress:{i:n.i??0,n:n.n??null,count:n.count??null,subject:n.subject??``}}:null}case`cancelling`:return{lines:b4(`info`,`info`,r.cancelling(o)),progress:null};case`cancelled`:return{lines:b4(`info`,`info`,n.remaining?r.cancelRemaining(o)+` `+n.remaining:r.cancelled(o)),progress:null};case`saving`:return{lines:b4(`info`,`info`,r.saving(o)),progress:null};case`failed`:{let t=x4(e,n.cause,n.detail);return{lines:[...b4(`main`,`main`,r.failed({ref:a,act:r.act[n.action??`arrange`]})),...b4(`cause`,`cause`,t.why),...t.lines],progress:null}}case`save_failed`:{let[e,...t]=r.saveFailed({ref:a}).split(`\n"
    "`),i=n.detail?[{key:`detail`,kind:`detail`,text:n.detail}]:[],o=n.saveBusy?b4(`next`,`next`,r.saveBusy):[];return{lines:[...b4(`main`,`main`,e),...b4(`info`,`info`,t.join(`\n"
    "`)),...o,...i],progress:null}}case`start_failed`:{let t=x4(e,n.cause,n.detail);return{lines:[...b4(`main`,`main`,r.startFailed({why:t.why})),...t.lines],progress:null}}case`done`:{let e=[[`main`,r.res.placed({placed:n.placed??0})]];if(n.added){let t=Object.entries(n.by_object??{}).map(([e,t])=>e+` ×`+i(t)).join(r.list);e.push([`info`,r.res.added({added:n.added,per:t})]),n.limit&&e.push([`info`,r.res.limit({max:n.max??0})])}return n.tower&&e.push([`check`,r.res.tower]),n.clearance!=null&&e.push([`check`,r.res.clearance({clearance:n.clearance})]),n.keep&&e.push([`note`,r.res.keep]),n.right&&e.push([`note`,r.res.right]),n.unplaced&&n.unplaced.length&&e.push([`warn`,r.res.unplaced({names:n.unplaced.join(r.list)})]),n.open&&r.open_[n.open]&&e.push([`open`,r.open_[n.open]]),{lines:e.map(([e,t],n)=>({key:`res-${n}`,kind:e,text:t})),progress:null}}}return null}function w4(e,t){let n=r2(e);return n.ref({name:t.stem||n.untitled,plate:t.plate})}var T4=1e3,E4=3e3,D4=1e4,O4=e=>e.charAt(0).toLocaleUpperCase()+e.slice(1);function k4(e,t={}){let n=t.now??Date.now,r=t.navigatorLanguage??(typeof navigator<`u`?navigator.language:null),i=Kt({hostLang:null,ctx:null,context:``,stale:``,staleRef:null,status:null,offline:!e,bridgeMissing:!e,launchMissing:!1,selection:``,offlineAt:0,retrying:!1,busy:!1,cancelling:!1,path:null,resultVisible:!1,formOpen:!1,job:null,errorSeq:0,spacing:2,rotation:`auto`,copies:null,spacingInvalid:!1,pasteError:!1,validation:!1,focus:null,requirements:[],saved:null,savedUnavailable:!1,recovery:``,rechecking:!1}),a=null,o=null,s=null,c=new Set,l=-1,u=!1,d=n(),f=0,p=0,m=!1,h=!0,g,_=G(()=>Yy(i.hostLang||r)),v=G(()=>r2(_.value)),y=(e,t)=>y4(_.value,e,t),b=e=>w4(_.value,e),x=G(()=>!i.ctx&&!i.context||!!i.ctx?.plate&&!i.selection),S=G(()=>i.ctx&&i.ctx.problem?v.value.ctxProblem:``),C=G(()=>i.ctx?.problem??``),w=G(()=>{let e=i.ctx;return e&&e.plate?v.value.ctx({name:e.name||v.value.untitledProject,plate:e.plate,objects:e.objects}):S.value?S.value:i.context||v.value.reading}),ee=G(()=>i.ctx&&i.ctx.plate?v.value.go({plate:i.ctx.plate}):v.value.goNone),te=G(()=>i.ctx&&i.ctx.plate?v.value.fill({plate:i.ctx.plate}):v.value.fillNone),ne=G(()=>i.ctx&&i.ctx.plate?v.value.plateLabel({plate:i.ctx.plate}):``),re=G(()=>i.ctx&&i.ctx.plate?i.ctx.name||v.value.untitledProject:``),T=G(()=>i.requirements.filter(e=>e.status===`missing`).map(e=>e.name)),ie=G(()=>T.value.length?v.value.reqBlocked({names:T.value.join(v.value.list)}):``),ae=G(()=>i.staleRef?v.value.stale({ref:b(i.staleRef)}):i.stale),oe=G(()=>!!i.ctx&&!i.ctx.problem&&i.ctx.objects===0),se=G(()=>i.busy?`busy-hint`:T.value.length?`req-hint`:i.offline?`offline`:x.value?`context`:S.value?`context-problem`:oe.value?`empty`:``),E=G(()=>{let e=(e,t=`info`)=>b4(`info`,t,e),t=i.status;if(t?.kind===`starting`)return{lines:e(v.value.starting),error:!1,progress:null};if(t?.kind===`job`){let n=t.msg?C4(_.value,b,t.msg):null;return n?{lines:n.lines,error:t.error,progress:i.busy?n.progress:null}:{lines:e(t.hasPath?t.text.split(`\n"
    "`).filter(e=>!e.startsWith(`Saved as: `)).join(`\n"
    "`):t.text),error:t.error,progress:null}}return{lines:[],error:!1,progress:null}}),D=G(()=>E.value.progress),ce=G(()=>!!D.value&&(D.value.n!=null||D.value.count!=null)),le=G(()=>{let e=D.value;return e&&e.n!=null&&e.n>0?Math.round(e.i/e.n*100):null}),ue=G(()=>D.value&&ce.value?v.value.count(D.value):``),de=e=>!i.offline&&!x.value&&!S.value&&i.ctx?.plate===e,fe=G(()=>{let e=i.status,t=e?.kind===`job`?e.msg:null,n=t&&t.plate!=null?b(t)+v.value.sep:``,r=E.value.lines[0]?.text??``,a=t?.plate??i.ctx?.plate??null,o=D.value;return{phase:O4(n&&r.startsWith(n)?r.slice(n.length):r),name:t?.stem||i.ctx?.name||v.value.untitledProject,detail:[a!=null&&!de(a)?v.value.plateLabel({plate:a}):``,o?o.n==null?ue.value:o.subject:``].filter(Boolean).join(` · `),figure:o&&o.n!=null?v.value.countShort({i:o.i,n:o.n}):o&&o.count!=null?`+`+$y(_.value)(o.count):``}}),pe=G(()=>{let e=i.status,t=e?.kind===`job`&&e.msg?.code===`done`&&e.msg.plate!=null?e.msg:null,n=(i.path??``).split(/[\\\\/]/).pop()??``,r=/-arranged-(\\d{4})(\\d\\d)(\\d\\d)-(\\d\\d)(\\d\\d)\\d\\d-[^-]*$/.exec(n)?.slice(1).map(Number),a=r?new Intl.DateTimeFormat(Zy(_.value),{hour:`numeric`,minute:`2-digit`}).format(new Date(r[0],r[1]-1,r[2],r[3],r[4])):``;return{file:n,name:t?t.stem||v.value.untitledProject:n,meta:[t?v.value.resWhat[t.action===`fill`&&t.added?`fill`:`arrange`]({plate:t.plate}):``,a].filter(Boolean).join(` · `),open:t?.open??null}}),me=()=>{let e=typeof document<`u`?document.activeElement:null;return!e||e===document.body?`body`:e.id},he=e=>{i.focus={id:e,seq:++p}};function ge(e){let t=i.busy,n=me();i.busy=e,e||(i.cancelling=!1);let r=typeof document<`u`&&!!document.activeElement?.closest(`.pane-form`);e&&!t&&(n===`go`||n===`fill`||r)&&he(`cancel`),!e&&t&&(n===`cancel`||n===`body`)&&he(i.resultVisible?`open`:`go`)}function _e(e){m=!0,typeof e.spacing==`number`&&Number.isFinite(e.spacing)&&e.spacing>=0&&(i.spacing=e.spacing),(e.rotation===`auto`||e.rotation===`right`||e.rotation===`keep`)&&(i.rotation=e.rotation),Number.isInteger(e.copies)&&e.copies>=1&&e.copies<=300&&(i.copies=e.copies)}function ve(t){if(!h||t.seq!=null&&t.seq<=l)return;if(t.seq!=null&&(l=t.seq),d=n(),i.bridgeMissing=!1,(i.offline||i.retrying)&&(i.offline=!1,i.retrying=!1),t.lang&&(i.hostLang=t.lang),`context`in t&&(i.context=t.context||``),t.ctx&&(i.ctx=t.ctx,i.selection=t.selection??``),t.requirements){let e=T.value.length>0&&t.requirements.some(e=>e.status===`unknown`);e||(i.requirements=t.requirements),i.rechecking=e}t.prefs&&!m&&!i.busy&&_e(t.prefs),`copies`in t&&(i.saved=t.copies??null,i.savedUnavailable=t.copies===null),t.removed&&Ae(t.removed);let r=i.status?.kind===`starting`,f=!!t.request&&s?.request===t.request,p=!!t.job&&!!t.request&&(f||c.has(t.request));if((!t.sync||t.start||t.busy||f||(t.job??null)!==a||!s&&!u)&&!(t.start_error&&t.request&&(c.delete(t.request),s&&!f))){if((f||t.start||t.busy||t.start_error||t.msg?.code===`start_failed`)&&(s=null,i.launchMissing=!1),t.sync||t.start||p)u=!1,(t.job!==a||r)&&(i.cancelling=!1),a=t.job??null,i.job=a,t.request&&a&&c.delete(t.request)&&t.busy&&(i.cancelling=!0,e?.postMessage({action:`cancel`,job:a})),t.path||(i.resultVisible=!1,i.path=null);else if(`job`in t&&t.job!==a)return;`stale`in t&&(i.stale=t.stale||``,i.staleRef=t.stale_ref||null),t.start&&(i.validation=!1,i.stale=``,i.staleRef=null),`text`in t&&(i.status={kind:`job`,msg:t.msg||null,text:t.text??``,error:!!t.error,hasPath:!!t.path},t.msg?.code===`start_failed`&&(i.cancelling=!1,u=!t.sync&&!t.busy&&(r||!!t.start_error),u&&(i.resultVisible=!1,i.path=null,i.stale=``,i.staleRef=null)),t.error&&!(`job`in t)&&i.errorSeq++),t.path&&(o=t.job??null,i.path!==t.path&&(i.formOpen=!1),i.path=t.path,i.resultVisible=!0),`busy`in t&&ge(!!t.busy),t.relay&&!i.cancelling&&e?.postMessage({action:t.relay,job:t.job??null})}}function ye(t){if(se.value||!i.ctx?.plate||!i.selection||!e)return;m=!0;let r=i.spacing;if(i.pasteError||r==null||!Number.isFinite(r)||r<0){i.validation=!0,i.spacingInvalid=!0,he(`spacing`);return}i.validation=!1,i.status={kind:`starting`},i.launchMissing=!1;let a=crypto.getRandomValues(new Uint32Array(4)).join(`-`);s={request:a,at:n()},i.path=null,i.stale=``,i.staleRef=null,i.resultVisible=!1,i.formOpen=!1,i.cancelling=!1,ge(!0);let o=t===`fill`&&i.copies!=null?{copies:i.copies}:{};e.postMessage({action:t,request:a,selection:i.selection,plate:i.ctx.plate,spacing:r,rotation:i.rotation,...o})}function be(e){m=!0,i.pasteError&&e==null||(i.pasteError=!1,i.spacing=e,i.spacingInvalid=!1,i.validation=!1)}function xe(){m=!0,i.spacing=null,i.pasteError=i.spacingInvalid=i.validation=!0,he(`spacing`)}function Se(e){m=!0,i.rotation=e}function Ce(e){m=!0,i.copies=e}function we(){i.busy&&!i.cancelling&&(i.cancelling=!0,s?(c.add(s.request),Pe()):e?.postMessage({action:`cancel`,job:a}))}function Te(){e?.postMessage({action:`open`,job:o})}function Ee(){e?.postMessage({action:`retry_cleanup`,job:a})}function De(e){Xv(e?{tone:`success`,title:v.value.copied,key:`copy`}:{tone:`warn`,title:v.value.copyFail,key:`copy`})}function Oe(){i.formOpen=!0,he(`spacing`)}function ke(){Xv({tone:`warn`,title:v.value.savedChanged,key:`copies`})}function O(t){i.saved?.token===t?e?.postMessage({action:`remove_copies`,token:t}):ke()}function Ae(e){e.recovery&&(i.recovery=e.recovery),e.unavailable?Xv({tone:`warn`,title:v.value.savedUnavailable,key:`copies`}):e.changed?ke():e.failed?Xv({tone:`warn`,title:v.value.savedFailed({failed:e.failed}),key:`copies`}):e.count?Xv({tone:`success`,title:v.value.savedRemoved({count:e.count,bytes:e.bytes}),key:`copies`}):Xv({tone:`info`,title:v.value.savedNothing,key:`copies`})}function je(){i.rechecking=!0,e?.postMessage({action:`recheck`})}function Me(){e||(e=a2(),e?.onMessage(ve)),e?.postMessage({action:`hello`})}function Ne(){let t=!!e;if(i.retrying=!0,f=n(),s&&e)return Pe();Me(),e?t&&Pe():i.retrying=!1}function Pe(){document.hidden||(e?e.postMessage(s?{action:`poll`,request:s.request}:{action:`poll`}):Me())}function Fe(){h&&(t.onTick?.(),s&&!i.launchMissing&&n()-s.at>=D4&&(i.launchMissing=!0,i.status=null,ge(!1)),!document.hidden&&n()-d>D4&&n()-f>D4&&(i.offline||(i.offlineAt=n()),i.offline=!0,i.retrying=!1),Pe(),g=setTimeout(Fe,i.busy?T4:E4))}let k=()=>{document.hidden||(d=n(),Pe())};function Ie(){t.onTick?.(),document.addEventListener(`visibilitychange`,k),window.addEventListener(`focus`,Pe),Me(),g=setTimeout(Fe,1e3)}function Le(){h=!1,g!==void 0&&clearTimeout(g),document.removeEventListener(`visibilitychange`,k),window.removeEventListener(`focus`,Pe)}return e?.onMessage(ve),{state:i,lang:_,s:v,t:y,loading:x,ctxText:w,ctxProblem:S,ctxDetail:C,goLabel:ee,fillLabel:te,staleText:ae,missing:T,blockedText:ie,blockedBy:se,empty:oe,plateText:ne,projectName:re,statusView:E,progress:D,hasCount:ce,percent:le,countText:ue,jobView:fe,result:pe,run:ye,poll:Pe,rejectPaste:xe,retryCleanup:Ee,setSpacing:be,setRotation:Se,setCopies:Ce,cancel:we,open:Te,pathCopied:De,again:Oe,recheck:je,removeCopies:O,offerChanged:ke,retry:Ne,start:Ie,stop:Le,onMessage:ve}}document.body.classList.add(`orca-ui`);var A4=null;function j4(){let e=v4();e!==A4&&(A4=e,Nh(e))}j4();var M4=Xs(m4,{organizer:k4(a2(),{onTick:j4})});Ah(M4,`en`,`sky`),M4.mount(`#app`);</script>\n"
    "  <style rel=\"stylesheet\" crossorigin>:root{--oui-system-font:system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Noto Sans\", \"Liberation Sans\", \"DejaVu Sans\", sans-serif;--oui-font:\"Manrope\", var(--oui-system-font);--oui-mono:ui-monospace, \"SF Mono\", \"Cascadia Mono\", Menlo, Consolas, monospace;--oui-text-xs:11px;--oui-text-sm:12px;--oui-text-md:13px;--oui-text-lg:15px;--oui-text-xl:20px;--oui-text-2xl:28px;--oui-text-3xl:40px;--oui-s1:4px;--oui-s2:8px;--oui-s3:12px;--oui-s4:16px;--oui-s5:20px;--oui-s6:24px;--oui-s8:32px;--oui-radius-sm:3px;--oui-radius:4px;--oui-radius-lg:6px;--oui-radius-xl:8px;--oui-control:32px;--oui-control-sm:26px;--oui-shadow-panel:0 1px 2px #0000000d;--oui-shadow-overlay:0 10px 28px #00000029;--oui-mask:#1018285c;--oui-ramp-0:#fff;--oui-ramp-50:#f8f8f8;--oui-ramp-100:#f4f4f4;--oui-ramp-200:#eee;--oui-ramp-300:#dbdbdb;--oui-ramp-400:#acacac;--oui-ramp-500:#7c8282;--oui-ramp-600:#5c5f61;--oui-ramp-700:#363636;--oui-ramp-800:#2c2c2e;--oui-ramp-900:#262e30;--oui-ramp-950:#1a1a1c;--oui-button-edge:color-mix(in srgb, var(--oui-control-border) 45%, var(--oui-control));--oui-fast:.12s;--oui-base:.18s;--oui-ease:cubic-bezier(.2, 0, 0, 1)}.orca-dark{--oui-shadow-panel:0 0 0 transparent;--oui-shadow-overlay:0 10px 28px #00000073;--oui-mask:#0009;--oui-ramp-0:#fff;--oui-ramp-50:#efeff0;--oui-ramp-100:#e5e5e6;--oui-ramp-200:#b2b3b5;--oui-ramp-300:#909090;--oui-ramp-400:#818183;--oui-ramp-500:#65656a;--oui-ramp-600:#4a4a51;--oui-ramp-700:#3e3e45;--oui-ramp-800:#36363b;--oui-ramp-900:#2d2d31;--oui-ramp-950:#242428;--oui-button-edge:var(--oui-control)}:root:lang(ru),:root:lang(pl),:root:lang(cs){--oui-font:var(--oui-system-font)}@font-face{font-family:Manrope;src:url(data:font/woff2;base64,d09GMgABAAAAAFPkABIAAAAA1rAAAFN6AASBSAAAAAAAAAAAAAAAAAAAAAAAAAAAGkMb6FwckHA/SFZBUoMoBmA/U1RBVFgAhCYvTBEICoGhNIGCGjDyZAE2AiQDiBwLhBAABCAFhTgHIBvUwyVsm4XNbgcm/u1aejAykMehQcrEyEA9WXzxJf//NUGNMXzIHYCpOR+hwGSKSJSGUs+y76oqs5dOKLVNK8tddYQ+k79b3b1AMAwGgDvxbnuMuQ66jD2f+S5VuPA8xoWHtkkenXnSHrzQCtOv+SvdNi3s9PZVohAoViqF+11z2HSjrQhC4IZLKlNHaOyTXPKI5mz27nJ3BLEDDksDpSGYBwjmoQ1iRSyUpko9FaOk5Vvad6rQ+5ZSMczqhleMN4OaHc+H+/3jrz2Z3FNClEyqjkgSC1OhSZVdFWo0uhLo48vwsM3+oT3nQIzEwm6sorUpFQURAwUxElHAxkKM6oWruNra2G5/FVexuLvd/g2xrf4HtClBSlAERDF7ze3r3hcZ3t6Pzn3VddkbzQ95+m+SMrBOylhFWm/74un7fPpnX2FN5VZ1EB31NbXX6fce36v/ZNi7z8d8YNTRYQyCWYBGLEGCaQ519v2MJMvmOODwYvYdAleARe1Rch+oKIl7hPIAcIGTbOKAbQUAEXN7WKqGbtWwPAQ3gyA2Sz4QEf7n9UbB6fTXVHy/4Xwg1GkUHmHOCIyIEedY0yFMNMNFw25/507nTtdSvaxpSaYkak+8PuLkKAwLAKNRCAzJOoBr0IF9x3bdixcYswyaUWCJ3ud/5hbySCq/NKlAENcgK3Y9iB53Nqj/3tS0/Q8QNYAiqQhlKHBm6QhJRSM6xlahaJzKv38XfxPDAoTIBXBHLSHeDEAlALywuDuOAdwuwaOPUqYyFVLk6IPk6VZ5lTIdQ5tSbu1KlWPnoryudKhcVC6q1kUV4f//90ttb3ZwUnpFVMBCZX5UXeLc9P3Jn/ycpEQvqwqnQL8MUyBXVd1VlVXhEBVLkmgrZI2pcKL+f/cm75kTiwU8wq1xJ3yzmQs/rYBG9O+++9/WlmqhCuJR+hMKYDQKsTFW/wxo7t70yNCU+qffxDfLG9G47SVFh6vzCe10GMRghDFa4QrjZN3+h7Gf/ZG55rlyv2amCIiMjyD/PF/vLIDgfMgEoundwbwPgfBnBkzB9F178ectvbi1t/HcEBoyJ4WztbMBARDyFI648WZaBqtHlx/dB6snF+b2wOq54uMHwQoBAF5tpn328aMHgQaAQdREXvzuV5OGEW63IdWiAYRFSPWdy6gcKnTIh3Iwqang0u9aVfTjv40VIQWjmdE1zo7B8Yie7RIJHvOWftd6dHuZtu/0buyuqZxb85ddy1YCCUMvBn+l/DvBlA1bTly48+XHXwCZIMHkQoQKEy5CpCjR4sRLkCiJQrKpMmXLkStPvgKFihQrUarcQossttQGVaod0ee0iy65QaBvCYCLywG4tAjAlaHpxvI7l0DLAMAEgEMggISCvrf1Ov03CVoKQPAFOSGEEkY4ES5qXRBNDHGKZygBJJKkXCgP5FNAIUUUU6IyobQms3UrBqCeNIQyzmWhuL7FXEyJTiUVR64s4x0AZ9gH4BAIIKGMjrFfd/FfAMRt9CxPyAkhlDDCiSjA/ZWvBzHEBQVlKfxUeUQ+BRRSRDElWirUMthyX5Yqzu2djeGaV51W2umkuwufi+pA/SYct5IlNK9L2imCNQPmSEx97CC0oMDZhWvpPWNRwOLs5mW1x0WmLl11ZcoN3XTdyMWyH88tsoSyFNPRWnMpuZ0DLCa3ysViJNAQhAXgEAggoYyORTkQAxwCASQUtM+DeIBDIICEgt5kKWihtgAAAAAAexBDnLIZyoFyQR75KgCFFFFMiUqFKkdxQS+vUcFkrSD3KpPvWpFfIP8sCkhJRvMXFNhJzz/bAxwCASQUdGoPnAc4BAJIKGisz3CRAfAglriuZAAAAADAo7IMTk2uTKttZ9ScN3iksLmakiwlt8wt/9lGpflS7IwDIBo4PDblA3jx4PdjLuiGK57CEx2LsUL9CNPbb7Ut43p8P17i81SRFn2NRbFFe8kfLwxKoijBNc98SRPysES8R47slgXx/SDh7BOSP8wX2lg3TYQ8iLnV4EJIzKPa82WERb4knqsodVjzhCdsWkhhaxogN+5l/JL28La+CniLQZeVNWKlX8QG5S/q5VOugzWk5DSZLoG5Flv3CShuz2NryMiE2khxLIS7p+Hd/o9CeYVuZddNyY+YcwI9rkQeBXFdWBCNmy+/uKKD7oFFsedCgx2s0dIttLI7nfvdZL31jZCXVkNtm76GErVVxv6MReoiym9vD1/rBFUpp0ZOLCodu7XOR548rwtCv+XYU3rLTOSxMlvpiUaK9DlPLqst78g7h6LGfI+8KFkl1Vu9C/2jv+235sXaznhrNWjxLGBVy20o2Ddr2Ybz3pQPYSmi9wa9P1GvrN5Pk/fB8+Ray04DN/QzTB4hs3LyHLQ4bCGPHpy91jbBb7a5L0CooZpT7Vo5B+EJRyxCv6pLZe301zfL8Iwfqm0P5lurkW66D56rjtOafD9vv/9AKFz0O1gfgMSEo1xTGCElrXmqyVogQHQhSULMtPYlFZu3z2+/PdlLgdj7Mf6YI+PebhS8udUSNbWqK7BcJ04Zr/c027jADQCxXSh0SsYGusDH8byG5VLLY5f4vcCu7nkdw/5R3Q+ORG3y+Htkb8uy3TWp1Lffm6KfjaTF/wX+RfuOsZU48nDddIrv+1A2tHDe8oC8swhbTUi5ve2AX3Wanj3NSHkcs2R1RPNM9zrUgnlgu+B5vC1xSd6/Hw+L2vVeGdoOlypaSU0SOmZUr+2U95L2lDMgdhLWFep7hDzmf82TNNv1B1nOJMSxXoTLJojgeCmH3v44NXbYP9uOHfb7vmhgf5Yjknb8bSPq55QpBGR1ZPn/He5gOEQBYGiKZd2ij1bCXHT1pLU5iblLp2q1s5q6Z1+51H/z+pKhQf+DYY71IJvJbrc4HKgTIVFMwSkLTXtYFhJF3et1+3yqosPhsCUaDcZicDyuJRJCMomlcrZ8gS0W5VLZUamI1RbRjiB7og36YlB/rNFAErlYIVmSbLF0KrssnV6bKVqXRa/PMTyzhDxb5XROmce5M5jzys3On2l0gXrShfPQZRXCKxaYXLlY95olk69dKvmW1v2eJpt7m23va7G5v9X2gTabB9ttH+qwebjT9pEum0e7bV++lPLG9ZQP9fSPjIyPZeYng2mfDefAPchudjr9CALTNMyyFlHUZBlXwnDRpdyOnUs411wsK+N8ocvdkQIkMLsyQhwHiQdCrGBqrNOM1UlkVtoUfaWx6ZhVIFcJpLTDeAEaTcYNM5mUHltwdDFFz0TlZawsZ1nRk1zVqTfFXhyxY3BiTR3skjSyhMUSFktYLGGxxDHrqN8g+4XBCWdckN7LHYDe2wCADDBEgA60UW1n8RvKmfA3t7bCNrXqnXbTg+ghSXwTnUCbj7s+m5KSDOVQBvMo4yXE2IpT5cn2g7U22qTa5kIUlvTIcnSTFm06dJ15T6+Ug4c8MAFX13hUHxx4Zl3TCNE2NX+PXYfgXHI/xgHqp/dCNqw5aADCmamy3/GyTedRKiFtjntX87NC3UpxVR9M2beuiXV6fwCTtwGuupMyQaes8tQNoK+enNBfOxKgyGbkyN4fYW6RzxQbMjzgqrLvrGWN8YDlhzg5vnIpzKxSVqrXgNgMAgARyCgvWg3NVlTEnxRnhw+014A42LGEn6LaJMXf5M3PS18cccZ7G4ZbdIo8IGdy/o1YvhEN0OcZQ9PbwhorNTRKMYXVviazB+ke2UcVzdT3RzXlzyBTfQRxjpHPMQ9KSRpa7cu0lhbDK0wVLNqGZSFVZ4Lq0gChNyP6tLV1pytuGjJsxOgSMHQzEtk+QEKNAxwCAVhK1TKWSVi7IhoYmLDWJdS0hNqVUKMSalEgBAjAoaDRgTRddDEGDCt+f9HEfTGCw4j5ziLHkjzWnuC6hyKj4HlDqjwK4Xc0yqOgfBDzw4oeFClVfO9RVfsyxJGaeT58iCKiBFGkUdvrPPrw/nGQVc88loPQ59QFB6KfO5TZh8QLSjLJy5Y8f/DEAZipIhqQUBDgAAhsm4CQ+b/3cyZTH//dB0gxvhpxHTItvn4XThj5XTCezBxz3AkndejUpVuPXuecd8Ett/3jXy+89NkXiJm99jugUZNmLVq1aW/bdzrjqmueG/M/hVfelbBo5Xdch2TCX7hMMy1FEDLBElkGp5BlKYyCBmaa5TBZEMIKGDUMycA9uCjNIQH3XHPi0/XchXnuDkwfhDCIMKZKP4TAD3G/VVZr0of/wxgSgJ8KVXY45qxBf/gUozhEFkXoKUlz9qQp5/NL3hRbzqUoejXUD9VRV+uv+jREw3OkjsLROhrG2dE//mkgjuvYZrawG/p0P+kPUzxjJ3M2zFo4AJQZsJk4MRAAnbiltvZPti1sbT/traC1AVL1WrOgP6zHw2a1/i0VVtPej+NhmqGns2YF1kfQIxQOwNWmKr/GVXZl/jE3L135O9z0puR3udiM5Dc47/bOv+hEOdS0aRwAIrl21Fx3Z2BjBSukCKEJakeVnbLo7PxYWlq26o52yDehbXC73tuVwmp8zBvmrEdcddfcXomqR85xn/uwOoTpx8YLQpMOuZpl0RubWzywRRet0anNhQ9s00N7tKg5vYFX3eKazaw04XThzcKnTdHFhInCqkZ9lEuLpxI60TVX5jGVhHGrKS1Vv6wKKH8McViijlfJetsaIp1PCybF+QoS3jMDUxAjrLIi1l/oA65/5ZWiZgXkrlwIj7hBqT3fhmENst0MuJmnTeOWQTpkLna7sPZDS5Fdvn4HIvN9pBBpycSouxw+13qZx68w5ZDUGZw5+c3+kOHr/Gy5WTUVk6WbgeKYZhMvegm+1dpYFllvM0DN4rrF4Jow4pQy57OT5M6Eycy1RuZFA0UcEkqg/4PQDxtuXCDYxCquDKeLypuYjzrRZXW8jzsjmFlVzv/GaJL/MHj55zgHbB+hvvFhNMPyXp8kK6o4pJWNnb2Ts4urm7unl7ePn38AKjA4JDQsIjIqOgaNweLwhLiEpFQKlZZOz8xiMLNZ7PyCoppawqADQQAqbVVrjzp7/aRRLzIUsf4zmlyl8vnmVI5QtZmeevaQF4NBZbbIn1RaGzs19Wx9fXq6ZiaPFrPZkhuOLBS7eurFVt91u9XZo8ViaelP+t1h+3Gt97bs/tfrKzdkqDunU7mRNhPdXgKX184lhbX/esZuFrvFh9at1vqm7hwOO7diXat1lvh+kHzJvp+fL/Ttbf5dP54E+gGi2eZqiKcY0hML83ls9winE4/uFzj0KejnsYNv/6cNre0fOl4uc89HBPiP/nFrAiA4opsA1IY9Y1/xrmpoXwej5pXEHpt2K0PAWeLTzqGT/n8I4LWsSB3XcOKayXWJ+yhoMX1Z1gb20pPF4+/uTWM58IQDwHZCPnebznq0oVfTofti2dqf50UC8WoGniNTJgDsc38fjIdAa/CRVacwskf2yaocktPyHafKToOrQ/Zl/D8Q8xSES+oppjIve3l0oVqcwv+Lzz6Ba3ABSmA1PAOdAJ58f5IHAIg9gFCXU+WyGL0c2KvP6rfPDYeN+MtrNyuofMhD9Uuoc2RHkB3z1HMNt2+lQ0iPAVMMM+as2bAlMokdJy5cuXHn8d3zzwrU5qh2fzgbBEFXiyl+z/zu02TIlHW7V6kyM5RTm3Xski7A/2yJFh+1+s2A/YbcN+yBT94G4J2VrvrdKe9DwAe/qrU9GPzpjcYI4EerXLPbLnscIIDBUQgkmi4ThowYs2KBZUmf2BT2JnPk4DEJH568eJNxNlOoYHLhQoSJEC3p+//vnU4pRapY0xVe02LYkx3nmW2OuUhVeJVUiQn/+d+4X9wegaajWDJA7Wd87y36o8ZGykSMrhDKKCdmV4RW1Ix46UcnakPH0SvDWrugAuBHENT/WZR0FM4KvC0aKIz2/oKhxszp9Z5ae+XO9NEu6UTRFa30YAOJFBKQvqTutiJECqEQXihhQoL20rOEMkpTrez0pyv6PQGCFKoaRxCRbuV7BWS0U2pRViUyQq94lhDpqRy9oluEp7wKbekdBMKdOzkJULR9CAgLwna1Y6NEXwiMxLmvlsFbFoYF/CDObwnQBQEpJgd5tlUMi1ICMnUUbrrVzFjX5mCkbeZYyhICBXHcFFqIQr4MXf6ZL1eGguKmorI6ZMK06gEeiOO+0AoLqgeKVZZVCCYKYUFILkcoQjReGRKqP1cxTM4g2PCYp5iCLpw3csAhLUSySinBBD7+lgz7818QYFB5JbZwULew4oyzLEuoIoh4RkWslqzn8VLNbQ10Xiy4wi3SildcKF6VYd6XhJvHDRwwGg1DEBD5WA5pWQugiKIPChbIQDUnEd9TjHHJxpANK4LxSwBg3tAtad9HpxtMgkAkzbEITIUw3nXLw6HBIUhCEKjGDsRJ9a7iDaeTVhJNbfowoESrrNNVUHlDIc/vViJ28Khh4IiUENN1FDYLLSZx5C6JChS2oBLYwQaJ7rElBrysb86yXwQ63CDgCrKzn1NUcCdKNDlQouVem2OChJpMxyBNSuHzfoZB7PgnTlO3R58O48jIM4i9oCq9fDGoiiEdIvUZFc+7o1e/Ykchdi4+MJWBeoXYileNuzngSkyfoutDKGwX6vmpE8WyimmH7uetHjtQH2Qn8EMlT7skUNmgqopDGY557VHDYNn/ZA0DUZytdqwsXQuv9sdXpgCLc0KQWEe10qmy20LTKcE9Va7QFqbEdVFj1NCYzv/Uk3ZLHAe2sBAZQhAc5Ie+frLkGHegK7JsekLgrsbfgATs7C2xBFW2RPEnQ6wO1WJyBEeGDU3yAnAEF+XDSUN5dFYT/p3AffJQjaXzdEbVLwIpjfDEWNMXvtQrnPM2nCd2i/XWfdjRINbadEgHU59Br+hj7uhInz+NoZvMC0NOGpDJ64yxp4zl/Ap6mLuN3tVVJ9stjsWsNVQSo4kurID5HcMoajJx1QIlmkSwkhU7T5/SeJD5xYWD2/Gb7EEcJo5jtoCIh5qGoC47/VRNdhqqHns1UYud/rgS0j8t8F1l1R0goQD4FkOrD1payeIWxRo6dQUsLNJ6ZYB5InYKOFGjv4oxafHp0ua7VM196XRnyViIubDix+Z6iWfs8bPtgHQEnLVApyKpRSO54VrURKQ1Qbft3mtC1parqAlJUbbqyODMkEoweXI36saxKKE6b7eUH4yhnxJKmYLQwmoUN6c86EEo0UqlYjLrw07tuX0Yt+DbF+7gYCG25sgTtRoCubYmoyGkV6j69DaCjm2kqhOPpk1paYwjVgi2iy5hOkBlm2HhB6e6kjYwVOMcuOal7QIqP85Zgp0hyRkkNWOHDTE4Z4UBCZGHnj5gKQA04ELjQ9iBur0VQzNDHMSHxUdCx1IlGN1pbYjlXIE0jeVLsWXUa2ADyxrKBBIgnldyTeMg/xXY5UWvwC9d4mcmGBZkjAKne33QEvTSvD5CASe/YaCaEMumh6b0SXR52GNGQLGl/SseRBT1opXEiR5FBdoeFOXYdiP5ZPs1kZfdQSRQNpX7sxtL+jJsE7MjCvsUqq4OrWt5R/MZw3nnVrAEoR2ttlCrFeKskACmrC9k+cC9oBBdnH19osfSnikZOHJ2H42nDYB7/KvDYJN8fKMyfBAnDcdmwemsYoVANpIQkZ9KB9uuxl/VYeFd+4ygp+uZH5XZB7RjPRG2giUqKnSZx8wkzrwdQFFTsN3Q2klNavtQUqBGdJewltub87jc9RQKycLspQ7KQlknDd7kYeRYFRTwHGQazefVB2Zdkmx07MAigp3mLl0LMYLf/y776fL1qDANKthwAl43R5FhPShsahXroSIBp93O/J8ETfzLISq5fGRrE18KiC5DS+MxU7+hWRw3GUYNkIzNKgkNuPl9FMb8unlwSoLx/mpfnhOkd53MtDIlmj9XaHNcyRJWd5pbRB0LmsEEiJiQpIxQDIAXVu9EiaxmIgVhnn6zFKj2Qqaxg6qvmTZQlYCKUzf7zC4qtm2Vwl6uXvBkaMIUFhHNVuPmMV3RN0opStmpFIcZ8/X54lTMwFbPvLd8z3JJUueMduUpyIfT3L36tOOrOOCgeXPt2FHPj+3YBy0KBkQFyK5xCr6UsoMD+0UEQ4x0qVURiAzC2ymINyLz90s5boBsPO0s9ezoIwKRHF90r4rTMyd9/om7NWOHQBUYkL8VGL8nPvrEr4ilniyEgJEMIqjd5lk9y6W+aOD+tZW9W+JqRHB99C6O3IPYHRTW9+Z1BtfYyqVVUMGoOkhrrrYz5YS7AlhbtQdItVJ/SNa0zoN3+hsOXD6j29dtDA8zY2SEUTE4qOpDQ7RSky3+KKYx4DbmeHd0kQvTtGURa7bdieu+5DayhMer9Awrd5oFlQRD7F6gbxLTzm7jd8mBGEVxKl0aZtUt5nGrbq4gEgTUbcfACVauycM7NnB+phxx9dAJzhYQwRGptnNcGBin6VasPRXAPV7qcjdcPT7TvB7mrvA3T8PNYApGx3oMw6kn6K3wZgrVdSLSfi/TFDRrX31BOzZyuHNiGJCeCc5TUWc0tAiloKqYaEtKnUFwtA4bVHz9/doxoNBWQQpSOB1W09PHPQx/oyoekddikp9Rb0YweTCDg7CSCWGnLw1yJC3ObCSWM8jmQD6YyFLpso6GB65Mr9mOfc5gBdlNvR6XiIjgiMBzTRhQjancY/DIeDU/vSZAFKbWKeR61ZiHcBBZRsW5y3AUCEJVEFe6etFsIiiSaBmUeUnB8eWZinvdqselaJxmpTZ92FhCMDUnM5YgyDgSXNqsC+N9+M0nmLtRxCHeS10Gprwx4vf9bwajT3MXsi+A322qi9MKv9MJBk0YjaEi7NsCTApNQFBJx0bW+V+S0Mh374MMuWi3LL/E2bVTyZyj+sfqvrnHZuPq5dPiY7beSXUvX480N7bYR1TVTojpl/lgll+796HngEjZIdDa4JAzencciV78SoeL2OZLAMFEerTu6CMlTwmaJAK6iTl6XfKlQZLZkbISulIgYioXe1z15s/ipC2qSkuP6knqsrNp235B1E0FM3dON2/7uQ/pHlFyRKgxuiwJJ3F7dL8FLmPBYpp5LCct+SWUaAThxmUzgCKnhMSnaCKOXL0VLAGjKQNJqkgyZCs5JunPa3Q/Tp4Sd7tq5ZBRY89e7RUVvXxKoo+f23ThiycpnyqvOWdf90tt++eWfRw1d1JN9HW0v3Tmd0sKv8v1hod83kNy5nPltxfKP38e++6Y9cuZA81hbe8aVWzl2EVTe6HyqsMz/YXfPYxklZmHyUJC6YS6dLDpLIh4/WWjrzveHs0oK88aMxrFqPNGB2WVlTEWPSALdUcXZI0Lzcz6ryt0nJ3y+GTPD5PcvQn5Xdq8pJkZE5M+scWta3mnYv43Fek3G5HLFy8xmxcu+EqAToRT4v6jfH7Jx9a4bnjT5rIaVPenrS8yVdJQ3P9SHRXtt38b7FS5zWAssEqqd3IsYW2241921ObuXMisu9Y+RWoLjuMnxKHrBLj4c239UbzgcE4sq72O0w/uIe7bnu+Pf/y4P972/P1PQaB6X27jvPTzl5cXnw5y4ZBtsF2h9WJo8fLPXzkvym0C7gcBgKdWv/dZZz83s+1CuMTbuaBvcjzaUsMTwuKL8oMvkSQcsI/rF0JspvX+d43jfuqU4Rr7X9Hr8hR0TdoR9ulKerW6Q+Mxv3V1x/w+PFqjq0dXskUAd5egTKDeha79UITc3/+olFaq/t7lkKJnx2CvKuz7nGj1YV5rNr/S7OtZka3AfTAQScs3mJNqmd5UngUKr1OUbOGdW49bE7iBGPgzd+kKWWf5xUic9e6tN+aHfjsypIvocHRiATwd4MKBXO4s7PnQAhi+Vs5+qjKAE7yxUdC40uZhsEEuJ2sxaempi3paTVrBxE3e0gB+YuYBmG20M65kvh7QK+iRlWZoX7duowX0KqTwL4kjG7W+R40F+4aot+m6OY6U9FhqERoKyH7F3poUFWbM697XgRA6nDTiSVkjs3S9C13zZ8dOHHx38crtO2XCdOXXW5qQzDNIrzMtmG5ve6q5DinDXIlE6p2v1713ZKT3x9fO6CjwPsQ5EiwwThEWCFvaFFuXRKwhOcatimPxOIEbXUVv+x7YnB/wJQPxNufvty8+f+o7Owuu4wtA6yQBp4FHtMgm/GjTGIGDG/WJd8LVo9lkur1sVDHhKm+6Lwl7Fa0bf8UTLHzL3mHJTt/9ZtAHuap46mt22pf/c/XRXqPIL5ATnI6hGz7TsIxUxe3yuPG7tcci2HSE7iByXQ7/U4WGppNdqiMiXGoI+37mH3C5HvzaWqsFjzaGkVG2wyFjiWCqf69DQOzxZEYLfLw5pAolU7PO0tFwKhpkc939mwGRi6irZTBqayVMNr+wppd/HTd1fII8MEa3e/vW+b6Y7d+jOkT/b8yRXf06uQGy7e3YZN58eEZ1sp8tIcwTb4kpKAiDFwUkJDgXxVbVbT7OkIKusWzZWX3hoPGxtPyWOQwDFPeFphbFouNSy9zrDBPOlDlxE9CSHCZhtCP/vB9AwE0/bq2XfgTKpuBJ29l/mzo/zvXLgKQCO1XF7naPiu52r2Rjp7iS3oG5zg//NgOXQ/09vkdyxkYc3NDHbx1f9RT2uLjHoXb6TI/oh+5Lwj7aFI+wcjQF9Z+QVmRc8rfxzN9RNQkuGfWW0NWZ1XnXMAiuvR0YMnzP9epGjupajQKdP0Zff7HVil3lbTyI3x9s9dP6aOBnqqln1FLDiHBkyVQ7igqmNErlmI59Kbz7r0lVZu5e73jpb5Zu716otYOLiKqZ1PjuFFJ0TRUxTide+wvT83oxR0IUxusHJ4sGGKb5HfZWXU/Ht3tvFTqwgzX4geMiaIZP69vuLkHOIDpNqBm3Dakxq8Gor2kvGEZoPUp28cEHuLqksv2BznwhKPcWwA996ByF1Hmh0NUUMguozY3pajio1RTibX9J+/dfRJ4/Ww1+PtaBmdVARkBAVlBgQMIWdA1e91fX1VTpmt9cehM7r7K+dpsgR4AQ9Rqthk/wWE31oxRm8X9kqzZMhx92F/83u8yHfNs5OHZ3KBuuuNPppXi178Vyibww+orw8uIP87mzLBd2vZdtuli0HBm4UVeyzbaJE8A5ChRFay/1jVINjk1sIiatjpUj2P5yrYcSWVoYKbSo0JjyVyepVPnN1Mex8mbIpvltDoY0QcNOFGfhepel8JFyqk1wiyOvR3Tcpwkm0BSACoT8Zl+uwuRMHrgjG+jdk3Mhk1M8yEFfDQJYuF4+zDkhjyfnYa5WV6Gv9PFKeL0c9OW6WvRVeRFIQkw/7y4BqBGyWA6ed0zO/DHu1NrpbE2fycsrHy7AXgKrIZfWf1grHGLa0mWOqM63fcDoqdXzs9bZd81sJ1LV05mbb3yJ5NvKBdF/0MeDTE1yIXvy3oHbsjzQ8FOuws0+STNfXoS+WluHvtzL4ZX082KvVFVjrsp5V/KcYfzkhQ2iEUPgqbjqNzAOk9X78zPxIIQBOYmOwEIb62/cq2xW165aUP3UgxG5E3xP6v7dPF35xzPRUPPy9uGp0yf35iBLkJ3DU2eP3z165RMNb5ObRgDpiLE3bXWflzdrIa/aRiae9/C1lM71eSneXTmYWzv1/O6NU8+WSlby3JnNXiHtfw35w6r9q4Fz5Is8aLxZPhiOapL04u94zwI8abtXL4LHuCuVEnhs6NtmB7V4Y8xTRbx5krp9a40wKSGeNKDz8rSgVABkn9Mm3JrYzolitBN5ipBc2pUStggE5lqqInsXpSQ2vKJs+CJW+lSNb2eww5Fi0YfhlgUlE8q845j2nbQcvTn+8+t8cWYXipkd1GDcg06YBMqcxBnKB0KB8qxsVt1b2U/mB6gdkadgNgYdyFTmz1NKSS+6E84ql9ilxrz1unM/7QhCp2BIb3uAsl6TUCxRjX492zML2kB3opf7XPXq38Yo40MtVbXEG04/FuI0IIcCQG1rR34Q3xdTzUwxUODTV5foBdNXvloGz8gXgUx8BObyB5xe39zL5bYM1KW6sjNnFtMLciZSqfMV4NGvnDw/yRGoC0j2vsrbJ0o56RVRL0sRky+7KyHzS9X/veoYm3rVVQH8g6gEv3aOt++s/3Lh6sbb7cqRAtxFwZXtH4D0lVAnSIPlM5KYbnlSNF5RYHyvy3vd5Gi8Xttf2sWqnSjFUvD2LdYWHQZjcXG4IK+0u4uRNT0VTaf/aH4cyxF0L1mgCYJaKxC167Y/gS4BkhU7w34Mx/y57tAX7Mtl5brIGDzD7XX/+7mN+RHmLAYqLPihTKzUbeYfZ9hbZMNT+bF1rQ26TvYu0WoINQaSyfl308bdcgN96lKBoFrKInvcavFutuqxnSVGsXG0nNaTuKqqi4RS6ZE0udGx9LHCSkixQicN7xjY7C0w67VeTIzhJQ2+WANcEy+KhrBbStR0l64NdDTdlS8pNEWq8P0j2cSSNiGPUBdhhN1UT3T6b6mtx9HkSybEfHafJ638BDVnpYKVOp5k8Ve5HznDT5T01dtfwSgFvqHaGoGMua5URXzccz9SgWKJDB8x5MOdIvwFVwVAamRFZ+61JVv0r7V1u6gzvDE6AnWR+YGwjssftw+eiAcn9339hKkyP6N3x7IzyQlTVra5JJQdqxk/VSWade9hxX5y7T812nsV/fsbAFfqzPj3AJhiDEw7ptFMGDKmp+3JTwh7SYPt0QAzazGiuxE+EzKzUT/UOYvN2A3MBrB+esdHYR7R2zJiEHE9VI9xvc8q2gBo7uZYDT++g+gOS3g9drWUHxsvZo6yLklLuaWjSNrTAuw9Twuc1sMrOh3GeqF7px37e6CKNYWWER4URtgLkemg1b0UY7wjYxyjbR7RTbSjiuLT0PlupV/nW+DTqv80zvb3TY7Ahfc1Q6FB6CMcaP7fcnPzn0CWcWXHuKCue6SsqnOsts7cKrMI2JzEJFw2nohmJSbXPcD5X0MB7Q+Vu1jdjq95nGjVKPtw3Wkmo5RCskZ02+f7TwHJqtSH3Rxf7k2UQ4+/O+LBAPJZMp/RH+MeHgeKEZL96up9iZuken+/WnKDIZaSu1OSu0nB5A3eaeTDBuRg0ns92PTp2NTssUk5UOYAA0BlMzYR69OMJSd2SpNItM7UhE6Q1Ceqvr1X1ii6U1VxR0hxaKaURAWFqedbS8Exm/xtbH07IrPNHpk3w8mBZEBa49HddNnSVrttsk44usRVqfqJNLTz7V1DOfxlrvBBT2vZvdtlgLSYajdFfj5g74OfZ3pnRttH9UEewT1HlUyasNut4XgGtzEIQx+gkQdpGWkDg2QqS0ZyDJf4Ov4EkV6MjbQRhAZFrxMzJQeC2vsSseThYxEoRjQ9amh4Jv2zu/7Fs4bO6nv54XQuzTmmP5mSPZpJHksLQAdn3aisbESTG7Prt4/qJR3pQ2TKYHo6ZWiQUmHBdSg9jTw4e+C+hbXWcKdfp4WuFuhGNN3KL7ksaqy/I/Y2LLTj7/IqOCvn02pqLqTRbFbwCk/yHNBiL/HdRlHp5dv5Te3Ni30dXfO9ra2zvV0d831N9yvkVZWV8grVeytwo71VQJJ9rvlRQ/2z9ndd9S/ZDd8piMgo2lH0QDKZNUKnBP2DbqBKclhXc18iET18LBRL/0cCMAhAQ2gQURaignmIxr0Fx7tRGtWPSL4USAGSL8WXkpZcOz8TSWgSgJRWmUiAERZ9+7he7B/0k/1DPsp7lJ2x+iKrZjGbKwYMY3BWJ9vEIs6eyMon+CR6uiXC+Mn4hiZ0apIYhxcnokyTAmMfUAMiP+WDOSrMYY5Jep4pkR66kQCK2AmJDJsV/U9q75SMkKgHebr5LmbIdPWOSHwjKRUnFmMBZj07nm/Hr0uezD9XfE7LT5sFyip82PHULDw4dHS5b6D8jlpssXedDnVv+RONRgXjs7LZnhw/mR8giG9oVnZF9pcLzFYTjpV9epCKyQhfLTCkenoaEEe4fGRIcJ4l0syU7DGgSAjsm5odcYvLWg9ARf7h1IBJDOqu0EkOJoRHjyslhw81Xx2+CirWCJplGg9SMPTwVaoRzdPDkCitK7EKDsm31DZHkMEOnIDq25oZdo/PWkehIl46N6ATg3tydFJC8GEp6wopYcPNV0eugl+OOP/r7vKvm+MN8noDfFsTnh8YkhseHpKXh4oIzkEF50aEi5ecQODy1OAQR69/wNgL/0hWVmgW778n2wvfY4avc4jde2AX8Df6rdoHkkL7rfnx8npkBT1EvpXqSwkFHP5GT/EG3hgMIgQteDBJMtFvoGwZAHvPXfMIACiV1Alvq6PPo+s3M0obF3AUDuiCU9MLF7Adr/mJ/NZhN1wEaISZqdFDHsUScJmVn7zFH9wyQQPMHeMZPIdn+dMbYimFHjgLOKDZZkskOe1mRkllm06bm6QJoq3JZJdLeQ7XncT4Wz64j3EL39jIc+BJwc3tkZXrdMahEX/eF8fGebyYM05caTmS0YYw+Q3GJadLG9PIrD2neetAfxuoNZQ1/wKoH35pBrrbP+WyvIv6gWU+ApLgyh9rJAhBuRAH+bJ6bJbRHXL92K2HDkz+/IyHUqm0T0t7FKtOr0zgB8sjb5E3SZGWBZac9ch2IbIAyQGPc28yp2DBbUNhK3VK5hQl1eeDJxM0ak3FiqvfIh7sA6rKjy1jg/jfTP18+lejMC7bppt0WT+ZXlVGPl/l4J/ZT8nsNdl03YpE961G+wj6V1Z1R3y6+GmEgMoQVJigvjiOl+7VrTfcDuABJ7qPftGX8x4yAhlnv/tS1nn0lGC35diNQbuaR3svPnWXeyTHTgHhhYJz8Z1d8ec4BaZ3dnq9gAO9qxO4xqx3dXEe3pfB2N+HmVV5cJDD+/suL7fJbUtUKmcrP3cz77S5uZWbx3Ku1zl5NrCZ/7+eLKS/YlmAuvhK9krdJ+a17LWiZKLzVXbvrp6gw8C85eHE8OilgRpaPkdoE8KwoHwuK9m6w2gDLaOstjN6wh5jTSqzZRRHB3mdIQlcdFxxYY01PGHVc3BdVld97hkb+N8x3be/MpQAhpWeDcchz+zRVuzRDoRqodg8ChyCp0Nc+PZJLuxp/wKQYuVR+Eq0w6qD372jghaBX3fE+60AoqSsgMTEAMfCrMWljIL0roSCMWuuxNFOWCGk5dQ0cHY8paitXuk7KdggBH8JPiLToV179m/XAUS2tgreSloELa3g/xl6apLIerpZJ5GKpnvCXB9c1yWIFbz7PDU9NWV6rwOgOErwryDkUhKvEvQ70okDH+kE34s/3KliLsl/JvbVTKPWVuRC8D9e5P4ckmXRvEnMG/33ngGES4Q2b9H7OKl3MS3BnoRMCiYhgivT1Ehwse3dv/seiuvKDk53c/A1Tfm9RyfJqjkvLiGIlyNC0l0d3K0TVVkJVq15iSB4svFj+LXZLAX6Pj/sHRzuU2lVNeW1gGUwEt8HMrLg16iMaTp9ipnFmJ7OpDOm6JleZhqurVnioJygIFZwMHjowawH77FgSbvdaxq6zHEYUcCfKW//KU2ZLpjuPpFp2EwyvnMpJoZA3N8/2K8Ko2OuAQsfQTdAxGPFjJ0JpKU6okTHlANg8Dj67Cnfj/+4XgOyjXsT0MKvv+Bqji9y9L76Rpsze86o4uStJIhKi/rZsQsdtKZkPfw7y+jWECy1mYBro9GJbW1YUlirNy5flAeiMZG0OJ9YlG2BAlq5n/xyduAhtqbvO8bEevwriBCIC57NzzyliJKXHMNtXIpS3C648iwJWeR0WnoakZKeSSJnpoPpiIobkZFosmeHAhEkOcvVr8S60jF4gjiziHuS4WSTB/eOH3YqwvkS/pHaRymlZel7JEean0PlxgTZEtJS43a/nEPpGIH32h4TNRhdu0t01pj8CDMCnloOQ0n9qZpyrNsfA8sjsU5jV4zTvPTMaYpvRt3B3ZZBZFjCu0LYSFX8LpcbtztSXQR7F6n1EyB7pAay90SA9GKcCGlo1i2QG8Bj0lMr7PxDOI4RSSFBUeFSl3wTvulydHpuSlaxYN2bpuaWY9SYjQuID+twpOiXINajM0uYBXk9xzEuDjrhDPdQUkhgZMTZxgKT4t+cUekFVDavaSMiLWcTz2/XyJAbaeKSKDxbvyCWbRDaMyAxvMORpFdiuh6VyWewsiRzHiDr5j2oWXz9Ol9zaIivef26ZvHg8NEY9u+B3WHUziDvCM8wm34cSLaTa3qHd4dk+GTo/fgZTf6nyur87tXtSDgyIMPF0NiQ6xdkwvv+E90ZRSi9mni71oIUkYi+yUJgtmrv02ZmaA9ramn3a4xUbc1DJ99n3MfA3iOoCGauYyQSzHo2E7MmEa9jmdlrWGBg4D4esdYwDB5rnsmYz2FZaJ7BysGCF97/yMsMlN69HpaaArV3xMhSN0nEKd70T7WmZy2QXyNqwf5/66DjgUfpJdt9L2Uv1T3fSy+QHO6z5gCTDw/dE0A+cXDagIsN7lTItQugZFft+1ow7zg7D4Ttw+pCVjfRsU0v0du3Iq/NdZH72zce16a76M0bcNY3RV5v3rI2O26yBqHQQdbNm4YZM0aV2Fei1ALSagASdgCo4HD5OsCgk7BoWhOw1qZtchQ3skm5AhRBUey0locFNFWEafUygjqoa5FCpcfsRRsuveWqbshpL8ptPH/Rpn8zB1bbtOirc1Tsx4mOdlblrWvb9f+/JAbuGA+rt/ceuvVdOJfH1/HFja/jV/+G+scg4nzH1lV1/4JbyEpuTX0Gsp7EOmFLxmOkRtOrpiZyf3NTC29/q79N61MZOLPq/3sVEUTaaQdnrI7qSfshqqwTyRKYvkXipjR9MyHY9iqANv81ogKg/X/b691joKuti2rXp9oYcAzkykQ1l/JKCd5BO0y8LSAcehuA+BIghr/H8Ndrz178l79qZw8oLqEAAKAGEIdspuTrwmdvniHn5M7zlAyLmcvrEED/oiAudfk8kjL3kc6MhoDgWELrkB8FiaNuH7OefP1UJRlg/56cH6GOQO77dWm2PeU7KI/Ltl+vC0sEbS59njMygoOBUwKvDNYA8pd5gOATpAxSF3Mf4VI9driseDa1DAeIex3lQNjb1dU0lR38QMVib2h83t2QBRSCAyV7a9hvm70sIDchBh34Sn3fulvtgE9M6eoAdceHoVtnnA1ODhvrYyXMNTXj3wR0C2jar+J5x1xE40hvoEVfE83AOHubYf206+kk3Fpa8+fg5Ya37IkJl5al0sfR3gfCwp+kPL7SsQmEDVl0rSWyPWDdTpecSvKfUwgAggB2RigAAOwsAAAmpCLkWqjWWY+ig9wyI9J05Wqe5F34KFMOpSx65VZ5NdeOaqxLNVI/17tB414jazSMpvG0hURIxzS+y3qib/TL6TlDZu4UzJl5Y36RY+xpDiFXrWdZb6imVA9YH3IV29M1y3bSerR21/4L32ZfUZdXN+q4xD8lUJ0nOu+rL65fdw4IvhEcEwLE5gZuGzkbubIB01DVMIY8EM42qejNjWWNI+j1ZrPv+edjTzZ1YUexJy0ifgH+SLMYP4k/NBmqCIVCkVBPaAQ0FVoErYe2QHugw9CL0K9hwKUPc4alwwphUthJ2FXYT1qGWi5aNC2Z1qTWY7guPAQeDcfDk+BUeBY8F86Fl8PX4Lvwx9oq2sbattoe2ijtSG2CdpZ2gXapdp12m/aANk64d7ucFR+dpPs6L+m8tvO2zu9Vfl15u+ujrhPdzqjEnN11Zdft0XeiH0e/jv4c/Tt6IHoieiJ6ofuNDxy9PTM9RJVnE2y7e2n3uu6h7vO6L8WG13TfckMj1Y96AXcJd37PD2r/qD1AzFd6P+7d2Xuid64PqesHUJAv8Rt6z+q9ovf63l/UH6o/WX+h74O+PX2j/ZYG1mA8F/e91L97oCn8tfnFwIGBkwPGoLVFtFhRE9NiTdw8cO7AcOsvVwgR7EAAALE3/D35OqRuG5XjcbBQj3P6KfB5Nvu5CA4CF6N4S0fxMijOxCfSpyZGCEeIXK3Ku4zew1MBpTLlxIh0f07jPsSuXlTjVknfk7Nz5YA52Ob64KtaDVq2mLu6SieSYW3bMzMvSVGm+GScRCEkRcyHZb1hKIwqFoEcdUuOJiJmrRiXWhS6HNSyRL1OfGGd04CPs8yPcGyH8cKLH8Cir71j52WiwYAWjcRm8rOqoAR1PaDIyzWB+bzaaC6VuISdvLEw0BgoJM4u29UljnKDpIECDhDMEj3UjbHhY47OttGt9Xbn56Jwxzk6Imdk35GL9n5xnh1YnkfHESekQhLOlKvFQEQsKg6N2T/fjYQAG0o1/YvvyQXnCayoK/zfHwlmpzNuqzMOoteCQ64ryIYBnQq7TvjU4qjEUCMPmOBB1fu11RD4UPJdS6WZXeGkM9KaMG0xXAzxIEnE+tIABivK7vdN1/MUBGAvXSv7LhHDUq+ACxi1Mm5bNdKJCbjz6bgViupjEibIr8zVgcVS+MRXOMJ1Hbcjsaw9m1Y4Qq+VVlgS88paml00N+qX2C3diO0O7VrSbRkn+z13CKAeAzEkE4J5WoVr+SORFTE4DPY8OyWZkAUsYdOxRIIoHJO9opprwiWnil4lePGUwAvwBk56GHGytzcpgMafH5Z34haOiJhrWnGpkxbR1jUt3c6VKxwRdxTXCQYxn3PaeN8KgFXtNjcCwKMoE+Qz8YsbWzRdQkRzOAtfPUCyN0PZjl7BGed2ZWHAotDUCvQobr253Vgh9lQOEJaQlsF9sVm6dd3vdrYv9a5JwrJZ4KRPxJXslsjCIuL5MYGQXZHOZKU14Yh6Wz8iFQtF/Xmm4FAkOjqdT8C2I+IXywszEsmEigDsZetUZWnUau1mvCSL8p7MZix4s/DNVvIcxAg++oPsSwLxggSk+zYzawGKeKzoPcFTRfuBHyK/aVp6djkRq6i0os1InGaeXNlSFgSCRgXsg3XkGIVtyOOnFuJE0VHeDeonMXbYtHtU2sjvk+p750KGNsBCPq/dWqK5mm6BCuR1b0faMCRJCG1y7SI3lsYKFFaM2T/dzJBPAbQDxlDwzg4GCRwyTCQJkuNOZGF9MsNLbb457HtltxUf3RAgSD2+QAivr/gfOm9RaB87lV30ePez0OOhFES86rPdW7sJA4NfvdppEdUnelUlcDqRCSiPz+8XPfwgR4y26eWqEe3o8SkgGoKeV44uCPCXhm4/w0h6QN6ryIwp4Ka7r3tZcOjZcbFEqR+iBU3m4gCQqYn+lSQF1TvCLF7QyskD+/Xihef08yx2SWuGoYHVk+mg3g34myOnw6UU9BzWkkx285E9RCPh0TmAzZ+cwUXzjPipxd5HE7crxaeGWCDTozM1/qpMGk9SAlsyZi9/wciXujYeAqdh0EodXc8X2rGIcmPYZj6kb+WOBbQAMxOLVSN3Y8pWiPLS8Hy5vx3ErWYQBJE60YhoEJZViVhCUaraIqIehlJILFpdbQnRGE7zjC85xJwlryXLbTPLBraSGIIY6jBLTIGF+ukZcLOYkRQALcZmMojCCcu+SkblRrlbZ31dqd2Bby5Zg4EeWuPfCOinb6dw+/17XTVC+XiNbr3hMD63vQhHuIJ9wYqAW86LJXwe3fdrZLGo+vloTHS61fR4ulDru/N5vDXandynCDPk1RLVHtzFHfWDleiqoxUpdiv0hgyOuyacmEaL7W1tYqEiAiNHOE/gG+NiiRQnadqvJmJhzS/gfCER0mWYfep04iNAX0jDfwAj1ItyFmAUwpV7SCIohKWIxKlCx90VD9CIWnGnoIEpvbJOQ+TIGEywoR0ZUO1SBFkBgUdICD7AFiYNlNB9rdnPp65saXfhlWTzDhrovTYds7gCfbLnsFxKNu6gFnjctaf1vBixaQcAiNuyPgLbpsNvjwOGAj1fxCgKZgoPpUx8GvT3CU+Iy8mRh6/clYYM+O5o7L1Grl0/+t2hzLvctcAQA4NgBdB5VybBAsdmwmUzuOwpGD+HTqNtbadfQb1odsbsIhTEQ1VDTdLwsi3J1CRaJemsDAobPMegOoSB/WFkDMnS4OCqB8KmGrg9d8wTMK7tUq9qom3FAeofwoETyXbg7VOHVRXrM32iUuxpNJ4NHU8Jtg31JmyBCFEnxGVaM4nQzfvxz6boPmARxvSY2Zgw2ATlPt/GQXtdNb9v1BodtrTOZHBkbFesbU1w8wUky8bRTSwIxlmTmWhQwvbrjP1S5pyhLjdZScZdwwZ2XJccmF3W2OUfkUrJOmpYC0u0R40ZhUliXTUEcEd2seyYJJVTst1SqvKiKcldIwatrZmqwSnx+gDm+OLKo6oEasg4/PPbn+Ypuix6BNmvnCQpz8WJPp+HY/uZGNM2k8UaMgx3Z88apqBJ3dzRGDWdDn785z+MZH0hQ0xsxzj+UyVN+nXw+WWrBtPWLqwPigaYm7PVrgKZZd+hAyzObtYX0v8Mm13iA6EI7stJIqubwptaMIp2WPx8MtfquEkyHBbsXaCwOgqC986Sx486AloLwto2vZnRRgj6M0awdb5s0WnO0cgTYWYOpujeKWDxIK9QxGcE9XasBuvB4D7R1jJ7/KqHJMAJSTcfTDN12aAfS/B84z9uLXFcOVOsLc/4JJCeTaPWuQeOmNa90qt7YFnzcEZENYv51ATtLi8rUH3WYTEirRq0VeFipcy7eCNKLk9nHA9j+1h3pSsC4kQsnMNsXZH7jdJFCcLSENDv7cfdKcFbw/mMszuSh9cVgbSB69jy5GK1NJYofjvbdtuTluVlTIaHdqU46z5JVpTj5zTqNOTkKpHa2owubXkPRuOVDMiQYvKaoeKNhkYk3N523Aahnl2FKkJzXcvg61d/zGE9nxIUTA1aBsFIpdHt6QLZTW8w73sR5kl8XR6KteQ25a+TBxgx4IX3MxBDnaa5zher9DGve1CqLCcQgiFu8TZ2zMBnZmcgCNx2bRw/BTDgiakionzOmqBEI/LLO/v15epZ8OIWDJPqTExZRP2cQoeIhcGOkSpunAiHBQcWEPKC8L1DXH7UhH2KYhqw/DzL0vyRjWSFOOIQuwbKkWu3OE4b6ey8kfYVICDxsttP6bhRPg0PLUjp4VCZh4eJUPLZVCrbFkg/z3duIEUx55zcEKXA2G7tQnY7BJ7tlLIM2EOzQeEl9jJnWThhMZtMEF7mgWQizBHm9zSKZB3mN1FmdqSl8s1snJS+Z0TZp57TGHyFrkY+DYxIHZr60mfsJev6vLUNTjK5U07lBuKlFBsg06DvFLoMCKG4e+fab39MImLbl9lpH8uKpQ+dhgh/GAooybXTmUl/EsamAki/yqDvje14gPixZId61qMgZoGlQlW+fP6tFR2O9jsgmKXCG/akovvi/q7veYATs9IxoymdR72ww0daifdkAW62YcATd10xCl9bVr92pwaS/GgXB9Z5Pdm2rLVsYUk6zfKqZe3l84X//+/gZ/MqFfliqqfOJ0leM/b2I9YMsMStNzYlyp1SQg6s8zr9XRHS+zja2q8Y5HZgaZqmM/ognPq8MIS4CNBlP8Tg/DPjQVnyB7XQODUqMl5ZVSWvuEikaazQaaFxTIA2VJlM4BHFo3VBDBc0HBaFcWM438yuzHD9oEBdBq93i2ZFhDV92nBIcCHyCK2tubgzc15kFVrbQkowKZsYhQIWTIL9Rumicwc83FnSQCcNLJ4cB/NvJN4ePRMppeSRRAiHfO+mGXt7npi6EwCrPnmCwUbd3E5P4oyKPsKSRe4nSbF5lCbe2N/tmyAPF5nNk0P+xzcDj1+STxApIVEVvF6eZfroKC2bCZcTumC7tOGNDhhFv5WpECt0CJ6XUgnWnD504rYk9jhEPh1SGJ58Ai/47fiwju/5EDeoskJdJLuU12mG0QuHj+8l6W4Cnmqbq3MkEGkNfve7KZmespyZDWxhnRpwDU+ca9xpFbbF/OmUsYVTZDiP94n/FmqFLcSRCHxDU5k8UKhi0IXlRGUhMWaQPA5dNmcgevIrpNyQTncMc4vLtkTZoWmep2mnjm2sk6/YrDQauWScPMIcoa4r9iOuDHZtidsm+h85n8x8NZRo84x9DMTwXXOpHSNmEGK0DBph02UQEyH0+9ajfnouqpHQQ1LZYTCIsr/kv/Qkawp9RcSB28zSh5kPawBpS3iqD9oJ4m747z2YWqLD3RKgLebwmRbBWrZjBtWL1TZDhOOyJ0xWMem3etOKG2I3el0JmNY9EHJtIbqfrD09aoImyU+1MJTyTKCkv99JSpjR48ej40IsBdfWKwX0nyerZBzZSE51nJhDkrB4ktx365dfNCp5q3bfkTlsYOlkeRS1lP00OC1ZdgTObDgksNtGDfw4OTsEgK+cZN6S8a0JFApc0Ofzu3k5i9C1/UdeRuuRNdAvFyBopYfsKF3wg12gr1Ds/UpfNPDazeVbrw9eBD7UBYtfeADm3rqj2aPxvZ/657+ZBKFihBAELTp2hdZZCwtacxfDaXKPqAIW9KsuR8wK4evozAx8hyPAShRxRym8wUpa1uM0cnMW2AN/fGitRFLae944EJwPdgMuJE6foR+g1gKOBdADtCI9QeucK5fW/f6M9OtI09rQANvjxw0Enu3wzoH0dLnvkIeIhgY4mwW5CHlbHh40jvq5HlaiOksQZ4blqNu4kAzncj7THwyH4226L1dhJYGz02mDMA8iYYTzcZRkZ2goQfADNuqeyE8hDK3jXP/IFhyOjqbMEtokYpM+irM8hxhn7CvlSbBYpW9mecnz2LcsZuNk0QLgmSF5pWDrws3vY+RJWTlYbv3TD8fbAensdEvg/HkdFMyWph/XCGpNVuFv3N7P+GHjaCJZTuoDPA/BpATrIjssn+dSJN6aMFtYWJelvbauZGune/UUWujhlQCmW/iddG2VUyh5wRBih0reCZYVPxXUX2LAuoNYC32uWxHzQis618nsgr19cJWgoUnwT6ROz4uRuj+Ygq8/2zBwvUHcIjxPdMC0fk5zzxtI5sgaoqxXggx+yfdskKMQunVaMO3hW2K4beLJZBWHHe9Ir8up/4ray6jBCnajwaMIW7Y1AVrHcUP1tlppD72L0cZZ2W6QZ3O7meWCt5gIKlSFmVOTcoOGrkamkK9kdBdU6tb//l+M8o/amEl/2sUs5v8RczDH8b8WrPbH4PCGg3dqIfkIoPfOd7ircf5j9NmaywlMCIRNwyfa9nfn1NNB2hTafK1axAwaKUPaEn08SS6IAJKo06jn1eiARhk/B22m79ndWJawbXb9dMIzw4sCh/JGD1iKF4YY2I1BXgvLua8Z6634Ygdc03DLqpflUJg71C5xtDlPW+iY5ASAUTQIe40vUnF/79Xcfq0Us9TF7ek5YaOZKSJbx/rhbdUkLaAiGGK3XqjupQvMOrcNa54JIWc6OoKCkY0Ai8m8Q2WOGDCSKRynJkeK9fCaQ8dUNLwdluFPQojcPDvkl6EPeS+fi9kKgBYS0mXGitZIOBGnpkqbonaLzmkuJCO3HdaOdWbMQovno9zaxbhzF9slmxMXxJcCnbc3nJXUX9g4juTFzO20ZcO69Idw/x/f9cNwnEONkkJhMWcTH3tW/vC24gVwx8brbLh+zAWp4Feavuwa4gYniP9vORgueTXToH/zm61QPepaSYt6mLng5n8im8h1csKKoYWVaJRCyRYhaj7zkbaFK5M7SmqCFGcXgPnE8Onw547W662/br3TetJ61PqTNT+Dc3Lx6RbHZbatD3PffKULP/RKxcSdnTOQsVSeM82hftkajp8zInLxFPKoCL04n9s4Tpp99jNtf24tuKFJ14tSJ9NFpzkg+O9vpeFGtbaK5vOy86Gt/6UGmNrLi1DiAEa/Afl2FpQXLxqpGCEuAKXVaGyurmVQZHjKUg5+p7plAp7iZgcSxYS04TP2pYpJ1rN/KhzuJ2PXwuGn9SzEXCJcdR6bU3DXQVGQ8U8daJOlZ7WCIz7KMBj4kkuW9Kr+cFhnzQMfvq79Ac5rVivKH2l2ThMFYUbdBeu2HIDxs/njQ9TTgPa6sZWZ0X0UcIZxhmvyCNgoZuT2bSIIXSnEkLgCmuLH45RJgP1ixNztQqjp3Np2GWQiW5zDtAd5D2QB56xKkFYhcBfCwY6hUGXpcOWiP33Yn5DZPSlNaCmDcygfzcP9cMzYjaxXxSBkePQe70AuNNQLoRk5jObYWzka+HX3XLjIOGyFG5+DV+CCOmfvkMXx8BOd1a5ywHsqy4U1iXQuDypKOinzWqlW6QJLptnsckVi2TdHzBOg6Iz5vJ6Nt8OJJEE4FGvT42CtbGt9sVijRFk1ycnhZ0KmXMqFZYUZ+oo5XFv3Zeus3MGHI3hiP5dhWff3eUa0rrsdVsu9ggfxmgHOpJnCrXTNvhOOJhKfOCOTusIuSqcquCmO1Rv9gibfadyT9XOcaT9ZQQjtMsWQwfpiwheX/Q4Gj//tyZ8VI9x2yyJSXg7WDljOHbWnAHkC7U+C45+I4tmjMK0Am1Eil2djwbGztWz1LfxE9hQOQKdP6r0xwrNOxwGf568uk8uLozUmoEzGzfKn+gGuIy2EdzzllzcuqP9GYOVTM+C2TTR30Hure9yg2zjXWPrKpPe8zFbAkoXetZ6PY7NzsQ6iUIzFEAjkP8uJuisz1zoPP53fXnl803fBxupxsPx/SoshHck1LIeoS3lUmOWQV8aji0u9kn4nQltdoEjFQ2ReAyIRuw/GKiB41TMMsuyVv2EYwHQZPb9yvLdcLNdauOV+lTfDdAyGexgEwRjtXGB5n5liLShyTfLa3ElhNdVCXQMWUkJC+KTHXE1vgKI11GuXzHMqYaKeDAoHEIrRE0y9Z8CZtqpu85WsQyMb1QuP8+ZVNgqRItzE53qONZNesMhF6XxXVz49aQuq8+frsViltkqkAuEr/Ufu0FuBNgeCSV2EE2ouSl43Eq3mj2HY0oBiLr3wbSNIh8WXJv+Rs3gPXaVAkf3FqhG/7dx2EZwUDX5l2bm2yt4d5GDTvn1ScOwigmbdqzIKv4WfsbXHT2N7409uin6XDtMxFAnoi+kLOAm0Mkq9kw6nw7i///PPE6bGVLIlw0dLefkByNVdEWiupr9tza13d1vSXWxLJtTiDX/Zo8jSb9xXKpQAe4xJEx1wQ8pDAT6AxQ6h0GDNrwbWZBsB53Df0tYmzQUjhvNMK40HCovatm2ttC330n17jSjPoCgByTQDh5XksSRIkniNo76H7KjiSyoDrfTRD8fF0qL5z7ERaWB8VuOKudwJDvHeU06c+jEurJlTlfBp4Rubh8iMh/un6SnZ6uKGxgYz04IUKTdrBTCKdtjMJ55YNlWQiNxem81teexdoFU+BXVyje2bNv1YoMIJFufW5lUNHx1hd7IXVZuVR2d6vTng359TGzHLM2Eik2TEzuY+e1jWG8BEX4+yZ6rXAI0+zAQiJ5N3Q81XA/5HhkHt4X+fDVYdb8f4K3NDXzcuqt5e3TVSh/4LRww/UpcG37y+fND5PC19AzrYgfOy+sPVI2uUQy3nmWxw1vqNhNhZzukWSrFUrtJ976t0Kdy1Lk9hwRuv9FpcEbCU+YVbmEWtE4o425Fin4IpVomBSY0ZwlT69iAEBR1rq95wxBFRi0cVkbb3Dkfue3vZzzoNoyjJsXpfp8cnl9YXC0XDJUt0rzfSQSdD/PUBehHrcw0QUsJE6u/xyQmJIgo8l61W1Xi7A74QxS8esIoE9YK24/zruW31rnMHkoVk/Mt7DEFGKBR8UytwbsVEo9wMYpv29yRVrnFq/NGGmHSMau8LNwOBN5cQdKPU8DzJWPG2lTybui5a8yo6yp5TLsu5dqPZj8EX4vh6pZydh2cO72SDqvM63RkH+6CEe+pEMwRC5P5nSQ5AG53N5H5EgHTStglgE3ljMS6y5d6/uOn9ogNkhu+bL69mT2PN2Kt2gV4VF3ZFRn7gNr7wrecFjipMpT61QADp2QtduPEauO+BpPA2CX78/VF2MHgR0LsoEtbc+EuhB1f+Me+frmO9C5bOHbKEZSsDrnZqfAF2ykAms/8LsCdwh+qstG6Neou5fL2rMZ0bGHIoVSyXc6nklafP5qFA4+Udoy+unLDFklmuNWZU7uL4YzHsix1Rt/j48GyH8fzwMR9lkbrVL4UVwJaLfEUf/f2XG08oGxpI6gswgCRQNAcr5hv2LwHPzefbix0Dbx7uWvAvRntxsGDKQ9RB4UOWS8I4L35569JVfvlcwgsZHSU1hM8qzPiTVSPALe4ciZ8ACHvy3Nc6VxZzTuwXMM6NSU6arOP//5lOAYas54flfUIwNrBTpLGjc7GTPQgEd5cmTlrfOFlorCQfvyRzHoIAkjy/659X8w2MAXffYbm0YsM8dnh/OAb/um/cnFcz1bT5Minnkoi8OhIhMsIsawr1Osu+qu3wAs87L5/XrGLHpNdIpTjiChXboYgriMsD6axcnw3Mym5YIjnyRgBNxPlcGhzwGEw1La4r9QaF3XbcbOEE6gW5OhhBGByOd5I6VxPw0hwujzBFi0ezUrzpEhM+SQC6Yg9s0xTmFu9FwzDiKvBACqQmJGQWMAcL4s2TJNETKjeatcqnMFmQZKjaJxKLC6P+xjdulws/QW+haDx4mD5m11ir1TnbzsrKRie62qIU27ZUGpsDKtEj2HAKkVfVeNTV462SZeM5LTb40qlRby5Mf3X/xp5fs4bSnGI57rKCY7sqZDQSSZ+CeCBWhPsPriV8VRLf1HuIfOjVunroE86QYVT66d3cusekxZitMXrC2d1P3IkTGOxly+2PJ2lUMIhpTWaLM0hQUwLQD8Rwl8vl9jw7Gt83f9NDzjpU4FiI9F6BcQzLrCW3cEQcj26oXB81X97B1jgHMBKIl1xTZjPsQum+ysMfIfZWYxVxSNRfi/BuggsodLnPFyo0Fhm5Isn60axylrQ8RVPamGfifUshEGK5bCYWzycCPqYV8YcZUz8aCsWzg0w6ERH4ctTx1Y7sFvRkxWAlyccLWkj3rzt025QXXgAgSDBEKRDPiWE7d62ZbMCTlHdjk0C7UkIBYKMlJT6eSIyNsdsZl5CWkZ6Zw+G4eYVExGaW1USA9dC4eBAa12RRkyODPVw5PH5uLjMxifjLt0t24cINJCk7mwllmn4QupCIIilGPLgJlhARCL3eSKpgEafne6kOhu3kEnEfTWKT3SQ4GGGsdUycccEYVpshRya5TjYTrx0LYIFaKSBRREmNJCOiR5VkOQCuR9A0r5fzJHtrgZNcwQ/1A+1YVhwkiHEKi7yWzxtnc3aAzvPZbKcitiGVv9qoFYOdLmk0dJ+LqzO3HfkdAGqg17QfEhjt089U9riDljdD4COVh77lhwLkvMCekPUMtTy1xfKe6lV8jgKKK9b4fqoVxD7LrLYRPH4MiWXQIEgzqq5EIBxsmlJutr/fKan+40IB5U1KZT2xe1go2QEFkQKcxBCOEIb52/H62Ndf7t5bRQsClMqdyFjpS4hYqLwjAQJAvHMrs7bzxAzDwL9onLoLAB5++e8bAPj9ZIXNl9rswR3c5xwAEgYAAIHf1K4L7wzggkGEFf4TCG2Cq672S9IxsLntrK+rmdvJlTB/cX0wvVgNAuP/2KyMoZz+DOAQXCN0WMJz7AXEh1HuZ9zuWzVRvLSD5CBplO9zRu8urNUHeA//Rt4T1YuYuaoq3WR3Em7T2HUfprPB5WX1I1WnUsY2GsITtnSaAJgE6VPpNusaeZzno87YMk//jICleOb1svmMo+602xvGl7aXUpW6xPbBBiFioUXdVdNWH8tVW4YdphtowBl/kU4+1qLIXpPYQZk8yrqRbwkIdgd6zpg3MLWUsraILBeZD7Fd1zpt6Ytqhh5oRo2qToj1cK2ITPmWlX96yRYan13bD+yUQDKCfoTv4Tv4GrQwonK4H1VJM8yphgYohxdVlvZqTQXNNgzrPGU+OVSmyKsUj6oUO+lxXC0yvnlbULnkGs00TsNQk29eSAxVEBnhUp45kqIvHFkjJgZ8DS7HzR2XSsXTUKD9AjuDk0w7EMvU9zhsll7abWvaA8fS9q1UDiOaLBONExlnuxd2M6S/Yz6jc1JJ1lGdqQjy3iVqatVoqbAW297JlRi3KTMfGR+JPo9ONqY0jdNOnoQplIFl4my6oNkPJ/HRFpKfOjJSOx6nhdJ+7/u2kr+LIe8xNaOKM/mojQiPpIjEMj4bHwPJEuH715OPxlDvq2ZlfJ9POAigDVT05SAhXsORMnJ5EmudsnEjaEYcNDZjDFxvxgUZHUnwmgWsYrIDySGuT4AA9KJESNKSETYWJQ+ohhXNNNhkY7MOGGVfsxDEaWnWBTr9g/WAzQNRfxUBLL99auVmWkzMmycvgcTSu1CWS1ZsHhM+iWnKKczSSkW5CEssltx8Cy0STaqGi1LRSQbxWNPl1CwczZVwV1q0uQlcK/OX3BxlZryVebGzLuJhbs7RnSwkY2igLBx0KqwrqcOW5ZaYo/hry5c7P578BEsTL1mCYK2n7gaZZCaa2tIIsZpzBciiqCapZlJJ7iRV1GXUuezKtJLmYa4S+T7GOVT8qncaVuVK1In/lUJP1Rs=)format(\"woff2\");font-weight:400 700;font-style:normal;font-display:swap}html{font-family:var(--oui-font);background:var(--oui-background);min-height:100%;font-size:13px}body.orca-ui{color:var(--oui-text);background:var(--oui-background);min-height:100vh;flex-direction:column;min-height:100dvh;margin:0;display:flex}body.orca-ui>#app{flex-direction:column;flex:1 0 auto;min-width:0;display:flex}body.orca-ui>#app>:where(:only-child,.oui-page,main){flex:1 0 auto}:where(body.orca-ui>#app>*){width:100%}.orca-ui{font-family:inherit;font-size:var(--oui-text-md);accent-color:var(--oui-primary-mark);caret-color:var(--oui-text);text-underline-offset:.2em;-webkit-font-smoothing:antialiased;text-rendering:optimizelegibility;line-height:1.4}.orca-ui *,.orca-ui :before,.orca-ui :after{box-sizing:border-box}.orca-ui [hidden]{display:none!important}.orca-ui :where(button,input,select,textarea){font:inherit}.orca-ui :where(h1,h2,h3,h4,p,dl,dd,ul,ol,figure){margin:0}.orca-ui :where(h1){font-size:var(--oui-text-lg);letter-spacing:-.005em;font-weight:650;line-height:1.3}.orca-ui :where(h2,h3){font-size:var(--oui-text-md);font-weight:650;line-height:1.4}.orca-ui a{color:var(--oui-primary-text)}.orca-ui ::selection{color:var(--oui-on-primary);background:var(--oui-primary)}.orca-ui :where(table,output,.oui-num,.oui-number,.p-inputnumber-input){font-variant-numeric:tabular-nums}.orca-ui :where(button,a,input,select,textarea,summary,[tabindex]):focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.orca-ui :where(h1,h2,h3,h4,h5,h6)[tabindex=\"-1\"]:focus-visible{outline:none}.orca-ui :where(input,select,textarea){scroll-margin-block:80px}.oui-label{font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);font-weight:600;line-height:1.3}.oui-meta{font-size:var(--oui-text-sm);color:var(--oui-muted);line-height:1.4}.oui-muted{color:var(--oui-muted)}.oui-strong{font-weight:600}.oui-mono{font-family:var(--oui-mono);font-size:.94em}.oui-truncate{text-overflow:ellipsis;white-space:nowrap;min-width:0;overflow:hidden}.oui-error-detail{white-space:pre-wrap;overflow-wrap:anywhere;font-family:var(--oui-mono);font-size:var(--oui-text-sm)}.oui-sr{clip-path:inset(50%);white-space:nowrap;width:1px;height:1px;position:absolute;overflow:hidden}.oui-page{gap:var(--oui-s3);padding:var(--oui-s3) var(--oui-s4) var(--oui-s6);align-content:start;display:grid;container:oui-page/inline-size}.oui-stack{gap:var(--oui-s3);align-content:start;min-width:0;display:grid}.oui-row{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-spacer{flex:1 1 0}.oui-divider{background:var(--oui-border);border:0;height:1px;margin:0}.oui-well{background:var(--oui-inset);border-radius:var(--oui-radius)}.oui-cards{--oui-cards-gap:var(--oui-s2);gap:var(--oui-cards-gap);grid-template-columns:repeat(auto-fit, minmax(clamp(25% - var(--oui-cards-gap), (var(--oui-cards-4,900px) - 100%) * 999, clamp(50% - var(--oui-cards-gap), (var(--oui-cards-2,440px) - 100%) * 999, 100%)), 1fr));display:grid}.oui-field{gap:var(--oui-s1);min-width:0;display:grid}.oui-field>label{font-size:var(--oui-text-sm);color:var(--oui-muted);font-weight:600}.oui-table-wrap{max-width:100%;position:relative;overflow:auto}.oui-table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}.oui-table th{padding:6px var(--oui-s3);text-align:start;font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;white-space:nowrap;color:var(--oui-muted);background:var(--oui-raised);border-bottom:1px solid var(--oui-border);font-weight:600}.oui-table td{height:40px;padding:6px var(--oui-s3);border-bottom:1px solid var(--oui-border)}.oui-table tbody tr:last-child td{border-bottom:0}.oui-table :is(th,td).oui-num{text-align:end}.oui-table[data-dense]{font-size:var(--oui-text-sm)}.oui-table[data-dense] :is(th,td){height:30px;padding-block-start:4px;padding-block-end:4px}:where([data-tone]){--oui-tone:var(--oui-muted);--oui-tone-soft:var(--oui-raised);--oui-tone-on:var(--oui-surface)}[data-tone=primary]{--oui-tone:var(--oui-primary-text);--oui-tone-soft:var(--oui-primary-soft);--oui-tone-on:var(--oui-surface)}[data-tone=accent]{--oui-tone:var(--oui-accent);--oui-tone-soft:var(--oui-accent-soft);--oui-tone-on:var(--oui-on-accent)}[data-tone=teal]{--oui-tone:var(--oui-teal);--oui-tone-soft:var(--oui-teal-soft);--oui-tone-on:var(--oui-on-teal)}[data-tone=sky]{--oui-tone:var(--oui-sky);--oui-tone-soft:var(--oui-sky-soft);--oui-tone-on:var(--oui-on-sky)}[data-tone=cobalt]{--oui-tone:var(--oui-cobalt);--oui-tone-soft:var(--oui-cobalt-soft);--oui-tone-on:var(--oui-on-cobalt)}[data-tone=violet]{--oui-tone:var(--oui-violet);--oui-tone-soft:var(--oui-violet-soft);--oui-tone-on:var(--oui-on-violet)}[data-tone=magenta]{--oui-tone:var(--oui-magenta);--oui-tone-soft:var(--oui-magenta-soft);--oui-tone-on:var(--oui-on-magenta)}[data-tone=lime]{--oui-tone:var(--oui-lime);--oui-tone-soft:var(--oui-lime-soft);--oui-tone-on:var(--oui-on-lime)}[data-tone=orange]{--oui-tone:var(--oui-orange);--oui-tone-soft:var(--oui-orange-soft);--oui-tone-on:var(--oui-on-orange)}[data-tone=success]{--oui-tone:var(--oui-success);--oui-tone-soft:var(--oui-success-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=warn]{--oui-tone:var(--oui-warning);--oui-tone-soft:var(--oui-warning-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=danger]{--oui-tone:var(--oui-danger);--oui-tone-soft:var(--oui-danger-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=info]{--oui-tone:var(--oui-info);--oui-tone-soft:var(--oui-info-bg);--oui-tone-on:var(--oui-on-state)}.oui-hero{gap:var(--oui-s3);min-width:0;padding:var(--oui-s4);border-radius:var(--oui-radius-lg);background:var(--oui-raised);display:grid}.oui-hero[data-tone]{background:var(--oui-tone-soft);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 40%, transparent)}.oui-dash{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}.oui-dash>:where(.oui-dash-top){grid-column:1/-1;min-width:0}.oui-dash-main,.oui-dash-side{gap:var(--oui-s3);align-content:start;min-width:0;display:grid}@container oui-page (width>=1000px){.oui-dash{grid-template-columns:minmax(0,2fr) minmax(320px,1fr)}}.oui-dash-pair{gap:var(--oui-s3);grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));align-items:start;min-width:0;display:grid}.oui-split{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}@container oui-page (width>=900px){.oui-split[data-rail]{grid-template-columns:260px minmax(0,1fr)}.oui-split[data-detail]{grid-template-columns:minmax(0,1fr) 320px}}@container oui-page (width>=1300px){.oui-split[data-rail][data-detail]{grid-template-columns:260px minmax(0,1fr) 320px}}.oui-skeleton{border-radius:var(--oui-radius-sm);background:var(--oui-border);height:12px;animation:1.6s ease-in-out infinite oui-pulse;display:block}@keyframes oui-pulse{50%{opacity:.45}}@keyframes oui-turn{to{transform:rotate(1turn)}}.oui-chip{align-items:center;gap:var(--oui-s1);border-radius:var(--oui-radius-sm);height:20px;font-size:var(--oui-text-xs);letter-spacing:.02em;white-space:nowrap;color:var(--oui-muted);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);padding:0 6px;font-weight:600;display:inline-flex}.oui-chip[data-tone]{color:var(--oui-tone);background:var(--oui-tone-soft);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 30%, transparent)}.oui-chip[data-solid]{color:var(--oui-tone-on);background:var(--oui-tone);box-shadow:none}.oui-slot-badge{border-radius:var(--oui-radius);min-width:26px;height:22px;font-size:var(--oui-text-sm);color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-control-border);place-items:center;padding:0 6px;font-weight:700;display:inline-grid}.oui-slot-badge[data-tool]{box-shadow:none;color:var(--oui-on-tool)}.oui-slot-badge[data-tool=\"1\"]{background:var(--oui-tool1)}.oui-slot-badge[data-tool=\"2\"]{background:var(--oui-tool2)}.oui-slot-badge[data-tool=\"3\"]{background:var(--oui-tool3)}.oui-slot-badge[data-tool=\"4\"]{background:var(--oui-tool4)}.orca-ui .p-button{white-space:nowrap;font-weight:400;line-height:18px}.orca-ui .p-button-label{font-weight:var(--p-button-label-font-weight,600)}.orca-ui .p-button:disabled,.orca-ui .p-disabled{cursor:not-allowed}.orca-ui :where(.p-inputtext,.p-select-label){line-height:18px}.orca-ui .p-datatable-column-title{letter-spacing:.05em;text-transform:uppercase}.orca-ui .p-datatable-thead>tr>th{z-index:1;white-space:nowrap;position:sticky;top:0}.orca-ui .p-progressbar-value{border-radius:4px}.orca-ui .p-togglebutton.p-togglebutton-checked:is(:disabled,.p-disabled){color:var(--oui-on-primary)}.orca-ui .p-button-secondary:not(.p-button-text,.p-button-outlined){border-color:var(--oui-control-hover)}.orca-ui .p-datatable-tbody>tr:last-child>td{border-bottom-width:0}.orca-ui .p-datatable-tbody>tr>td{vertical-align:middle}.orca-ui :where(th,td).oui-num,.orca-ui :where(th,td).oui-end{text-align:end}.orca-ui th.oui-num .p-datatable-column-header-content,.orca-ui th.oui-end .p-datatable-column-header-content{justify-content:flex-end}.orca-ui .p-dialog{border:1px solid var(--oui-border)}.orca-ui .p-tablist-tab-list{height:100%}.orca-ui .p-tab{white-space:nowrap;align-items:center;display:inline-flex}@media (prefers-reduced-motion:reduce){.orca-ui *,.orca-ui :before,.orca-ui :after{scroll-behavior:auto!important;transition:none!important;animation-duration:.01ms!important;animation-iteration-count:1!important}}@media (forced-colors:active){.orca-ui :where(button,a,input,select,textarea,summary,[tabindex]):focus-visible{outline:2px solid highlight}}.oui-icon{flex:none;display:block}.oui-icon[data-tone]{color:var(--oui-tone)}.oui-tile{border-radius:var(--oui-radius);color:var(--oui-tone);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);flex:none;place-items:center;display:inline-grid}.oui-appbar{z-index:10;background:var(--oui-surface);box-shadow:0 1px 0 var(--oui-border);position:sticky;top:0;container:oui-appbar/inline-size}.oui-appbar-row{align-items:stretch;gap:0 var(--oui-s4);min-height:44px;padding:0 var(--oui-s4);display:flex}.oui-appbar-id{align-items:center;gap:var(--oui-s2);flex:none;display:flex}.oui-appbar-mark{border-radius:var(--oui-radius-lg);width:26px;height:26px;color:var(--oui-on-solid);background:var(--oui-accent-solid);place-items:center;display:grid}.oui-appbar-mark :is(svg,img){width:17px;height:17px;display:block}.oui-appbar-name{letter-spacing:-.005em;white-space:nowrap;font-size:14px;font-weight:700}.oui-appbar-tabs{flex:none;align-items:stretch;display:flex}.oui-appbar-tab{cursor:pointer;color:var(--oui-muted);white-space:nowrap;transition:color var(--oui-fast);background:0 0;border:0;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex;position:relative}.oui-appbar-tab:hover{color:var(--oui-text)}.orca-ui .oui-appbar-tab:focus-visible{outline-offset:-3px;border-radius:var(--oui-radius)}.oui-appbar-tab[aria-selected=true]{color:var(--oui-text)}.oui-appbar-tab[aria-selected=true]:after{content:\"\";background:var(--oui-accent);border-radius:2px 2px 0 0;height:2px;position:absolute;top:auto;bottom:0;left:8px;right:8px}.oui-appbar-count{min-width:18px;font-size:var(--oui-text-xs);text-align:center;color:var(--oui-muted);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);border-radius:9px;padding:0 5px;line-height:18px}.oui-appbar-attention{background:var(--oui-warning);border-radius:50%;flex:none;width:7px;height:7px}.oui-appbar-status{justify-content:flex-end;align-items:center;gap:var(--oui-s2);min-width:0;font-size:var(--oui-text-sm);color:var(--oui-muted);white-space:nowrap;flex:0 auto;display:flex;overflow:hidden}.oui-appbar-status>.oui-status{flex:none}.oui-appbar-status>:not(.oui-status){text-overflow:ellipsis;min-width:0;overflow:hidden}.oui-appbar-actions{align-items:center;gap:var(--oui-s2);flex:none;display:flex}:where(.oui-appbar-row[data-stacked]){flex-wrap:wrap}:where(.oui-appbar-row[data-stacked])>:is(.oui-appbar-id,.oui-appbar-status,.oui-appbar-actions){min-height:40px}:where(.oui-appbar-row[data-stacked])>.oui-appbar-status{flex:999 1 0}:where(.oui-appbar-row[data-stacked]>.oui-appbar-status)>.oui-status{flex:0 auto}:where(.oui-appbar-row[data-crowded])>.oui-appbar-actions{padding-bottom:var(--oui-s2);flex-wrap:wrap;flex:1 0 100%;order:4;justify-content:flex-end}:where(.oui-appbar-row[data-crowded])>.oui-appbar-status>.oui-status{flex:none}:where(.oui-appbar-row[data-stacked])>.oui-appbar-tabs{min-width:0;box-shadow:inset 0 1px 0 var(--oui-border);flex-wrap:wrap;flex:1 0 100%;order:5;margin-inline-start:-10px;margin-inline-end:-10px}:where(.oui-appbar-row[data-stacked]) .oui-appbar-tab{min-height:36px}.oui-details{text-align:start;min-width:0}.oui-details-summary{border-radius:var(--oui-radius);min-height:24px;font-size:var(--oui-text-sm);color:var(--oui-muted);cursor:pointer;-webkit-user-select:none;user-select:none;align-items:center;gap:4px;padding:0 6px 0 2px;font-weight:600;list-style:none;display:inline-flex}.oui-details-summary::-webkit-details-marker{display:none}.oui-details-summary:hover{color:var(--oui-text)}.oui-details-summary>.oui-icon{transition:transform var(--oui-fast) var(--oui-ease)}.oui-details[open]>.oui-details-summary>.oui-icon{transform:rotate(90deg)}.oui-details-body{justify-items:start;gap:var(--oui-s2);margin-top:var(--oui-s1);display:grid}.oui-details-text{width:100%;max-height:180px;padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-inset);-webkit-user-select:text;user-select:text;overflow:auto}.oui-details-copy{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);font:inherit;font-size:var(--oui-text-sm);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-details-copy:hover{background:var(--oui-raised)}.oui-banner{border-radius:var(--oui-radius-lg);background:var(--oui-tone-soft);min-width:0;max-width:100%;min-height:36px;box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 40%, transparent);flex-wrap:wrap;align-content:center;align-items:flex-start;gap:4px 10px;padding:4px 8px 4px 12px;display:flex}.oui-banner[data-tone=info]{background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border)}.oui-banner-icon{margin-top:4px}.oui-banner-text{flex:150px;min-width:0;padding-block-start:3px;padding-block-end:3px}.oui-banner-text>strong{margin-inline-end:4px;font-weight:700}.oui-banner-actions{flex-wrap:wrap;gap:6px;margin-block-start:-1px;margin-block-end:-1px;margin-inline-start:auto;display:flex}.oui-banner-details{flex:1 0 100%}.oui-banner[data-dismissible]{position:relative}.oui-banner[data-dismissible=actions]{padding-inline-end:40px}.oui-banner[data-dismissible=text]>.oui-banner-text:before{content:\"\";float:right;width:30px;height:18px}.oui-banner-close{border-radius:var(--oui-radius);width:28px;height:28px;color:var(--oui-muted);cursor:pointer;background:0 0;border:0;place-items:center;display:inline-grid;position:absolute;top:4px;right:6px}@media (max-width:640px){.oui-banner-text{flex-basis:calc(100% - 26px)}.oui-banner-actions{margin-inline-start:26px}}.oui-banner[data-compact]{min-height:32px;padding-block-start:2px;padding-block-end:2px}.oui-banner[data-compact]:not([data-open]) .oui-banner-text{white-space:nowrap;align-items:baseline;min-width:0;padding-block-start:4px;padding-block-end:4px;display:flex}.oui-banner[data-compact]:not([data-open]) .oui-banner-text>strong{text-overflow:ellipsis;flex:0 auto;min-width:0;overflow:hidden}.oui-banner[data-compact]:not([data-open]) .oui-banner-body{text-overflow:ellipsis;flex:1 1 0;min-width:0;overflow:hidden}.oui-banner[data-compact]:not([data-open]) .oui-banner-body :is(p,ol,ul,li){margin:0;padding:0;display:inline}.oui-banner[data-compact]:not([data-open]) .oui-banner-body li+li:before{content:\" · \"}.oui-banner[data-compact][data-open] .oui-banner-body :is(p,ol,ul){margin:var(--oui-s1) 0 0}.oui-banner[data-compact][data-open] .oui-banner-body :is(ol,ul){padding-inline-start:1.25em}.oui-banner[data-compact] .oui-banner-actions{flex-wrap:nowrap}.oui-banner-more{border-radius:var(--oui-radius);min-height:24px;font:inherit;font-size:var(--oui-text-sm);color:var(--oui-text);cursor:pointer;text-underline-offset:2px;background:0 0;border:0;padding:2px 6px;text-decoration:underline}.oui-banner-close:hover{color:var(--oui-text)}.oui-banner-more:hover,.oui-banner-close:hover{background:color-mix(in srgb, var(--oui-tone) 14%, transparent)}.oui-disclosure{min-width:0}.oui-disclosure-summary{cursor:pointer;border-radius:var(--oui-radius);-webkit-user-select:none;user-select:none;list-style:none;display:block}.oui-disclosure-summary::-webkit-details-marker{display:none}.oui-disclosure-head{align-items:center;gap:var(--oui-s2);min-height:32px;padding:0 var(--oui-s2) 0 var(--oui-s1);display:flex}.oui-disclosure-summary:hover{background:var(--oui-raised)}.oui-disclosure-chevron{color:var(--oui-muted);transition:transform var(--oui-fast) var(--oui-ease);flex:none}.oui-disclosure[open]>.oui-disclosure-summary .oui-disclosure-chevron{transform:rotate(90deg)}.oui-disclosure-title{overflow-wrap:anywhere;flex:auto;min-width:0;font-weight:600}.oui-disclosure-meta{flex:none;margin-inline-start:auto}.oui-disclosure-body{padding:var(--oui-s2) 0 var(--oui-s1) calc(var(--oui-s1) + 14px + var(--oui-s2))}.oui-disclosure[data-boxed]{border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border)}.oui-disclosure[data-boxed]>.oui-disclosure-summary{border-radius:var(--oui-radius-lg)}.oui-disclosure[data-boxed]>.oui-disclosure-summary>.oui-disclosure-head{min-height:40px;padding-inline:var(--oui-s3)}.oui-disclosure[data-boxed][open]>.oui-disclosure-summary{box-shadow:inset 0 -1px 0 var(--oui-border)}.oui-disclosure[data-boxed][open]>.oui-disclosure-summary:not(:lang(ae,ar,arc,bcc,bqi,ckb,dv,fa,glk,he,ku,mzn,nqo,pnb,ps,sd,ug,ur,yi)),.oui-disclosure[data-boxed][open]>.oui-disclosure-summary:lang(ae,ar,arc,bcc,bqi,ckb,dv,fa,glk,he,ku,mzn,nqo,pnb,ps,sd,ug,ur,yi){border-bottom-right-radius:0;border-bottom-left-radius:0}.oui-disclosure[data-boxed]>.oui-disclosure-body{padding:var(--oui-s3)}@media (prefers-reduced-motion:reduce){.oui-disclosure-chevron{transition:none}}.oui-empty{align-content:center;justify-items:center;gap:var(--oui-s3);padding:var(--oui-s6) var(--oui-s4);text-align:center;min-height:100%;display:grid}.oui-empty-text{gap:2px;max-width:44ch;display:grid}.oui-empty-mark{border-radius:var(--oui-radius);width:34px;height:34px;color:var(--oui-muted);background:var(--oui-raised);place-items:center;display:grid}.oui-empty-image{object-fit:contain;width:144px;height:144px;display:block}.oui-empty[data-compact] .oui-empty-image{width:56px;height:56px}.oui-empty .oui-strong{font-weight:700}.oui-empty-spin{border:2px solid;border-right-color:#0000;border-radius:50%;width:16px;height:16px;animation:.9s linear infinite oui-turn}.oui-empty[data-compact]{text-align:start;padding:var(--oui-s3) var(--oui-s4);justify-content:center;place-items:center start;gap:var(--oui-s3);grid-template-columns:auto minmax(0,auto) auto}.oui-empty>.oui-empty-details{text-align:center;width:100%;max-width:60ch}.oui-empty[data-compact]>.oui-empty-details{text-align:start;grid-column:1/-1}.oui-empty[data-compact] .oui-empty-mark{width:30px;height:30px}.p-dialog[data-dlg]{width:420px;max-width:calc(100vw - 32px);overflow-y:auto}.oui-confirm-body{gap:var(--oui-s2);overflow-wrap:anywhere;color:var(--oui-text);display:grid}.orca-ui .p-dialog[data-dlg] .p-dialog-title{overflow-wrap:anywhere;min-width:0}.orca-ui .p-dialog[data-dlg] .p-dialog-footer{flex-wrap:wrap}.orca-ui .p-dialog-footer .p-button[data-dlg]{white-space:normal;overflow-wrap:anywhere}@media (max-width:240px),(max-height:320px){.p-dialog[data-dlg]{max-width:calc(100vw - 12px)}.orca-ui .p-dialog[data-dlg] :is(.p-dialog-header,.p-dialog-content,.p-dialog-footer){padding:var(--oui-s2)}.orca-ui .p-dialog[data-dlg] .p-dialog-footer .p-button{padding-inline:var(--oui-s1);flex-grow:1}}@media (max-height:320px),(max-width:128px){.orca-ui .p-dialog[data-dlg] .p-dialog-content{flex:none;overflow:visible}}.oui-job{min-width:0;container:oui-job/inline-size}.oui-job-block{align-items:center;gap:var(--oui-s3) var(--oui-s5);grid-template-columns:minmax(0,1fr);min-width:0;display:grid}.oui-job-block[data-thumb]{grid-template-columns:auto minmax(0,1fr)}.oui-job-block[data-thumb]>:not(.oui-job-thumb,.oui-job-id){grid-column:1/-1}.oui-job-thumb{border-radius:var(--oui-radius);background:var(--oui-inset);width:72px;height:72px;box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-job-thumb>:is(img,svg){object-fit:contain;max-width:100%;max-height:100%;display:block}.oui-job-id{gap:2px;min-width:0;display:grid}.oui-job-status{margin-bottom:2px}.oui-job-name{font-size:var(--oui-text-lg);overflow-wrap:anywhere;-webkit-line-clamp:2;line-clamp:2;-webkit-box-orient:vertical;font-weight:700;line-height:1.3;display:-webkit-box;overflow:hidden}.oui-job-detail{font-size:var(--oui-text-sm);color:var(--oui-muted)}.oui-job-progress{align-items:center;gap:var(--oui-s3);min-width:0;display:flex}.oui-job-figure{min-width:2.4ch;font-size:var(--oui-text-2xl);letter-spacing:-.02em;flex:none;font-weight:700;line-height:1}.oui-job-figure>span{letter-spacing:0;color:var(--oui-muted);margin-inline-start:.08em;font-size:.5em;font-weight:600}.oui-job-bar{background:var(--oui-border);border-radius:4px;flex:1 1 0;min-width:60px;height:8px;overflow:hidden}.oui-job-bar>span{border-radius:inherit;background:var(--oui-primary-mark);height:100%;transition:width .4s linear;display:block}.oui-job-bar[data-indeterminate]>span{width:32%;animation:oui-slide 1.4s var(--oui-ease) infinite}.oui-job-stats{align-items:center;gap:var(--oui-s2) var(--oui-s5);flex-wrap:wrap;display:flex}.oui-job-actions{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}@container oui-job (width>=640px){.oui-job:not([data-compact])>.oui-job-block{grid-template-columns:minmax(0,1fr) fit-content(48%);grid-template-areas:\"id actions\"\"stats actions\"\"progress progress\"}.oui-job:not([data-compact])>.oui-job-block[data-thumb]{grid-template-columns:auto minmax(0,1fr) fit-content(48%);grid-template-areas:\"thumb id actions\"\"thumb stats actions\"\"progress progress progress\"}.oui-job:not([data-compact])>.oui-job-block>.oui-job-thumb{grid-area:thumb;align-self:start}.oui-job:not([data-compact])>.oui-job-block>.oui-job-id{grid-area:id}.oui-job:not([data-compact])>.oui-job-block>.oui-job-stats{grid-area:stats}.oui-job:not([data-compact])>.oui-job-block>.oui-job-progress{grid-area:progress}.oui-job:not([data-compact])>.oui-job-block>.oui-job-actions{grid-area:actions;justify-content:flex-end;align-self:start}}@container oui-job (width>=1100px){.oui-job:not([data-compact])>.oui-job-block{grid-template-columns:minmax(180px,1fr) minmax(220px,1.1fr) auto auto;grid-template-areas:none}.oui-job:not([data-compact])>.oui-job-block[data-thumb]{grid-template-columns:auto minmax(180px,1fr) minmax(220px,1.1fr) auto auto;grid-template-areas:none}.oui-job:not([data-compact])>.oui-job-block>:is(.oui-job-thumb,.oui-job-id,.oui-job-progress,.oui-job-stats,.oui-job-actions){grid-area:auto;align-self:auto}}.oui-job[data-compact] .oui-job-block{gap:var(--oui-s2)}.oui-job[data-compact] .oui-job-name{font-size:var(--oui-text-md);-webkit-line-clamp:1;line-clamp:1}.oui-job[data-compact] .oui-job-figure{font-size:var(--oui-text-xl)}.oui-job[data-compact] .oui-job-thumb{width:44px;height:44px}.oui-job[data-stale] .oui-job-bar>span{background:var(--oui-control-border)}.oui-job[data-stale] .oui-job-figure{color:var(--oui-muted)}@keyframes oui-slide{0%{transform:translate(-100%)}to{transform:translate(320%)}}.oui-status{--oui-status:var(--oui-muted);--oui-status-bg:var(--oui-raised);width:fit-content;min-width:0;max-width:100%;height:22px;font-size:var(--oui-text-sm);white-space:nowrap;color:var(--oui-status);background:var(--oui-status-bg);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-status) 32%, transparent);border-radius:11px;align-items:center;gap:5px;padding:0 9px 0 7px;font-weight:650;line-height:1;display:inline-flex}.oui-status[data-variant=plain]{height:auto;box-shadow:none;background:0 0;border-radius:0;padding:0;line-height:1.3}.oui-status[data-state=ok]{--oui-status:var(--oui-success);--oui-status-bg:var(--oui-success-bg)}.oui-status:is([data-state=busy],[data-state=pending]){--oui-status:var(--oui-info);--oui-status-bg:var(--oui-info-bg)}.oui-status:is([data-state=warn],[data-state=stale]){--oui-status:var(--oui-warning);--oui-status-bg:var(--oui-warning-bg)}.oui-status[data-state=error]{--oui-status:var(--oui-danger);--oui-status-bg:var(--oui-danger-bg)}.oui-status-label{text-overflow:ellipsis;overflow:hidden}.oui-status-dot{background:currentColor;border-radius:50%;flex:none;width:8px;height:8px}.oui-status[data-state=idle] .oui-status-dot{background:0 0;box-shadow:inset 0 0 0 1.5px}.oui-status[data-state=connecting] .oui-status-dot{background:0 0;border:1.5px solid;border-right-color:#0000;width:10px;height:10px;animation:.9s linear infinite oui-turn}.oui-status[data-state=busy] .oui-status-dot{position:relative}.oui-status[data-state=busy] .oui-status-dot:after{content:\"\";opacity:0;pointer-events:none;animation:oui-halo 2s var(--oui-ease) infinite;background:currentColor;border-radius:50%;position:absolute;top:0;bottom:0;left:0;right:0}@keyframes oui-halo{0%{opacity:.5;transform:scale(1)}70%,to{opacity:0;transform:scale(2.25)}}@media (prefers-reduced-motion:reduce){.oui-status[data-state=busy] .oui-status-dot:after{animation:none}}.oui-hint{flex:none;display:inline-flex;position:relative}.oui-hint-btn{width:22px;height:22px;color:var(--oui-muted);cursor:help;background:0 0;border:0;border-radius:50%;place-items:center;padding:0;display:inline-grid}.oui-hint-btn:hover,.oui-hint-btn[aria-expanded=true]{color:var(--oui-text);background:var(--oui-control)}.oui-hint-bubble{z-index:20;width:max-content;max-width:min(300px,100vw - 16px);padding:var(--oui-s2) 10px;border-radius:var(--oui-radius-lg);font-size:var(--oui-text-sm);text-align:start;white-space:normal;color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-control-border), var(--oui-shadow-overlay);font-weight:400;line-height:1.45;position:absolute;top:calc(100% + 4px);left:-8px}.oui-panel{background:var(--oui-surface);border-radius:var(--oui-radius-lg);min-width:0;box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);flex-direction:column;display:flex}.oui-panel[data-fill]{height:100%;min-height:0}.oui-panel-head{align-items:center;gap:var(--oui-s1) var(--oui-s2);min-height:40px;padding:4px var(--oui-s2) 4px var(--oui-s3);border-bottom:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-panel-title{overflow-wrap:anywhere;flex:none;max-width:100%;font-weight:700}.oui-panel-icon+.oui-panel-title{max-width:calc(100% - 16px - var(--oui-s2))}.oui-panel-meta{text-overflow:ellipsis;white-space:nowrap;flex:1 1 0;min-width:0;overflow:hidden}.oui-panel-meta:has(>.oui-status){flex:0 auto}.oui-panel-actions{justify-content:flex-end;align-items:center;gap:var(--oui-s1);flex-wrap:wrap;min-width:0;max-width:100%;margin-inline-start:auto;display:flex}.oui-panel-head>:last-child:not(.oui-panel-actions){margin-inline-end:var(--oui-s1)}.oui-panel-body{min-width:0;padding:var(--oui-s3);flex:auto}.oui-panel[data-flush]>.oui-panel-body{padding:0}.oui-panel[data-fill]>.oui-panel-body{min-height:0;overflow:auto}.oui-panel-foot{align-items:center;gap:var(--oui-s2);padding:var(--oui-s2) var(--oui-s3);border-top:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-req{align-items:flex-start;gap:var(--oui-s2) var(--oui-s4);padding:var(--oui-s3) var(--oui-s4);flex-wrap:wrap;display:flex;container:oui-req/inline-size}.oui-req-id{flex:240px;gap:2px;min-width:0;display:grid}.oui-req-name{font-weight:650}.oui-req-detail{overflow-wrap:anywhere}.oui-req-install{align-items:center;gap:2px var(--oui-s2);flex-wrap:wrap;margin-top:2px;display:flex}.oui-req-link{font:inherit;color:var(--oui-primary-text);text-align:start;overflow-wrap:anywhere;cursor:pointer;background:0 0;border:0;align-items:center;gap:4px;padding:0;font-weight:600;display:inline-flex}.oui-req-link:hover{text-decoration:underline}.oui-req-url{font-family:var(--oui-mono);overflow-wrap:anywhere;-webkit-user-select:all;user-select:all}.oui-req-side{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;flex:none;margin-inline-start:auto;display:flex}.oui-req-check{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-req-check:hover:not(:disabled){background:var(--oui-raised)}.oui-req-check:disabled{opacity:.55;cursor:not-allowed}.oui-reqs-rows>*+*{border-top:1px solid var(--oui-border)}.oui-reqs-foot{padding:var(--oui-s2) var(--oui-s4) var(--oui-s3);border-top:1px solid var(--oui-border);justify-content:flex-end;display:flex}.oui-saved{gap:var(--oui-s2);min-width:0;padding:var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);display:grid;container:oui-saved/inline-size}.oui-saved-head{align-items:baseline;gap:0 var(--oui-s3);flex-wrap:wrap;min-width:0;display:flex}.oui-saved-title{overflow-wrap:anywhere;flex:auto;min-width:0;font-weight:650}.oui-saved-meta{flex:none}.oui-saved-actions{align-items:center;gap:var(--oui-s1) var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-saved-actions>.p-button{white-space:normal;max-width:100%}.oui-saved-actions .p-button-label{overflow-wrap:break-word;flex:0 auto;min-width:0}.oui-saved[data-bare]{box-shadow:none;background:0 0;border-radius:0;padding:0}.oui-saved-status>.oui-status{white-space:normal;align-items:flex-start;width:auto;font-weight:600}.oui-saved-status>.oui-status>:first-child{margin-top:2px}.oui-saved-status>.oui-status>.oui-status-dot{margin-top:5px}.oui-saved-status>.oui-status>.oui-status-label{overflow:visible}.oui-saved-where{gap:2px;min-width:0;display:grid}.oui-saved-path{padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius);overflow-wrap:anywhere;color:var(--oui-text);background:var(--oui-inset);-webkit-user-select:text;user-select:text;display:block}.oui-saved-notes{gap:var(--oui-s1);padding-top:var(--oui-s2);border-top:1px solid var(--oui-border);font-size:var(--oui-text-sm);color:var(--oui-muted);overflow-wrap:anywhere;display:grid}@container oui-saved (width<=240px){.oui-saved-actions>.p-button:first-child{flex:100%}}.oui-toasts{right:16px;bottom:var(--oui-toast-bottom,16px);z-index:1100;gap:var(--oui-s2);width:min(380px,100% - 32px);max-height:calc(100% - var(--oui-toast-bottom,16px) - 16px);pointer-events:none;flex-direction:column;display:flex;position:fixed}.oui-toasts[data-position=bottom-left]{left:16px;right:auto}.oui-toasts[data-position=top-right]{bottom:auto;top:var(--oui-toast-top,56px);max-height:calc(100% - var(--oui-toast-top,56px) - 16px)}.oui-toast{pointer-events:auto;min-height:44px;max-height:max-content;scroll-padding-block:var(--oui-s1);align-items:start;gap:var(--oui-s2);border-radius:var(--oui-radius-lg);color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 50%, transparent), inset 3px 0 0 var(--oui-tone), var(--oui-shadow-overlay);flex-basis:100vh;grid-template-columns:auto minmax(0,1fr);grid-auto-flow:column;padding:8px 6px 8px 10px;display:grid;overflow-y:auto}.oui-toast>.oui-icon{margin-top:1px}.oui-toast-text{overflow-wrap:anywhere;max-height:100%;padding-top:2px;overflow-y:auto}.oui-toast-text:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-toast-text>strong{font-weight:700}.oui-toast-action,.oui-toast-close{border-radius:var(--oui-radius);cursor:pointer;background:0 0;border:0;place-items:center;min-height:28px;display:inline-grid}.oui-toast-action{overflow-wrap:anywhere;max-width:144px;color:var(--oui-primary-text);padding:0 8px;font-weight:650}@media (max-width:420px){.oui-toast-action{grid-area:2/1/auto/4;justify-self:end;max-width:100%}}.oui-toast-close{width:28px;color:var(--oui-muted)}.oui-toast-action:hover,.oui-toast-close:hover{color:var(--oui-text);background:var(--oui-raised)}@media (max-width:420px) and (max-height:440px){.oui-toasts{gap:var(--oui-s1)}.oui-toast-compact{gap:2px var(--oui-s1);grid-template-rows:minmax(20px,1fr) auto;padding-block-start:3px;padding-block-end:4px}.oui-toast-compact>.oui-tile{max-width:20px;max-height:20px}.oui-toast-compact .oui-toast-action{min-height:24px;padding-inline:var(--oui-s1);font-size:var(--oui-text-sm);grid-column:1/3}.oui-toast-compact .oui-toast-close{grid-area:1/3/3;align-self:center}.oui-toast-compact :is(.oui-toast-text,.oui-toast-action):focus-visible{outline-offset:0}}@media (max-width:220px){.oui-toast{gap:2px var(--oui-s1);grid-template-rows:auto minmax(20px,1fr);grid-template-columns:minmax(0,1fr) auto;padding:4px 4px 4px 6px}.oui-toast .oui-toast-close{grid-area:1/2}.oui-toast-text{grid-area:2/1/3/-1}.oui-toast .oui-toast-action{font-size:var(--oui-text-sm);grid-area:3/1/4/-1;justify-self:stretch;padding:1px 0;line-height:1.2}.oui-toast :focus-visible{outline-offset:0}.oui-toasts:has(>.oui-toast+.oui-toast){pointer-events:auto;overflow-y:auto}.oui-toast:not(:only-child){min-height:60px}.oui-toast:not(:only-child):has(>.oui-toast-action){row-gap:1px;min-height:114px;padding-block-start:2px;padding-block-end:2px}}.oui-toast-enter-active,.oui-toast-leave-active{transition:opacity var(--oui-base) var(--oui-ease), transform var(--oui-base) var(--oui-ease)}.oui-toast-enter-from,.oui-toast-leave-to{opacity:0;transform:translate(12px)}.oui-toasts[data-position=bottom-left] :is(.oui-toast-enter-from,.oui-toast-leave-to){transform:translate(-12px)}.oui-toast-leave-active{width:100%;position:absolute}.oui-toast-move{transition:transform var(--oui-base) var(--oui-ease)}@media (prefers-reduced-motion:reduce){.oui-toast-enter-active,.oui-toast-leave-active,.oui-toast-move{transition:none}.oui-toasts[data-position] :is(.oui-toast-enter-from,.oui-toast-leave-to){transform:none}}.saved-section[data-v-92addd22]{gap:var(--oui-s2);min-width:0;display:grid}.saved-body[data-v-92addd22]{gap:var(--oui-s2);justify-items:start;min-width:0;display:grid}.saved-body p[data-v-92addd22],#saved-recovery[data-v-92addd22]{overflow-wrap:anywhere}#saved-recovery code[data-v-92addd22]{-webkit-user-select:text;user-select:text}.saved-remove[data-v-92addd22]{white-space:normal;text-align:start;overflow-wrap:anywhere;max-width:100%}@media (min-width:140px) and (max-width:240px) and (min-height:210px) and (max-height:320px){.p-dialog.saved-confirm[data-dlg]{max-width:100%;max-height:100%}.orca-ui .p-dialog.saved-confirm[data-dlg] .p-dialog-header{padding:2px var(--oui-s1)}.orca-ui .p-dialog.saved-confirm[data-dlg] .p-dialog-title{line-height:1.2}.orca-ui .p-dialog.saved-confirm[data-dlg] .p-dialog-content{flex:auto;min-height:2.8em;padding-block-start:0;padding-block-end:0;overflow-y:auto}.orca-ui .p-dialog.saved-confirm[data-dlg] .p-dialog-footer{padding:var(--oui-s1) var(--oui-s4);row-gap:var(--oui-s1)}}.form[data-v-a85f437c]{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-content:start;min-width:0;display:grid}.form p[data-v-a85f437c],.form label[data-v-a85f437c],.form legend[data-v-a85f437c],.form dt[data-v-a85f437c],.form dd[data-v-a85f437c]{overflow-wrap:anywhere}.actions[data-v-a85f437c]{gap:var(--oui-s2);grid-template-columns:minmax(0,1fr);display:grid}.actions>.p-button[data-v-a85f437c]{min-height:calc(var(--oui-control) + var(--oui-s2));white-space:normal;font-size:14px}.actions[data-v-a85f437c] .p-button-label{overflow-wrap:break-word;-webkit-hyphens:auto;hyphens:auto;flex:0 auto;min-width:0}.more[data-v-a85f437c] .oui-disclosure-head{flex-wrap:wrap;row-gap:0}.more[data-v-a85f437c] .oui-disclosure-meta{overflow-wrap:anywhere;flex:0 auto;margin-inline-start:0}.more[data-v-a85f437c] .oui-disclosure-title{-webkit-hyphens:auto;hyphens:auto;flex:0 auto}#help[data-v-a85f437c]:not([open])::details-content{display:none}#adv[data-v-a85f437c] .oui-hint-bubble{overflow-wrap:anywhere;max-width:min(300px,100cqi)}@container oui-page (width<=180px){.more[data-v-a85f437c] .oui-disclosure-head{grid-template-columns:auto minmax(0,1fr);display:grid}.more[data-v-a85f437c] .oui-disclosure-meta{grid-column:1/-1}.more[data-v-a85f437c] .oui-disclosure-body{padding-inline-start:0}.actions>.p-button[data-v-a85f437c]{padding-inline:var(--oui-s1)}.actions[data-v-a85f437c] .oui-icon{display:none}}.more+.more[data-v-a85f437c]{margin-top:calc(-1 * var(--oui-s2))}.more-body[data-v-a85f437c]{gap:var(--oui-s3);display:grid}.rotation[data-v-a85f437c]{border:0;min-width:0;margin:0;padding:0}.rotation legend[data-v-a85f437c]{float:left;font-size:var(--oui-text-sm);color:var(--oui-muted);margin-inline-end:var(--oui-s1);padding:0;font-weight:600;line-height:22px}.rotation>.choice[data-v-a85f437c]{clear:both;padding-top:var(--oui-s2)}.labelled[data-v-a85f437c]{align-items:center;gap:var(--oui-s1);min-width:0;display:flex}.choice[data-v-a85f437c]{align-items:flex-start;gap:var(--oui-s2);display:flex}.terms[data-v-a85f437c]{gap:calc(var(--oui-s1) / 2);display:grid}.reqs[data-v-a85f437c]{padding-top:var(--oui-s3);border-top:1px solid var(--oui-border);grid-template-columns:minmax(0,1fr);display:grid}.reqs-title[data-v-a85f437c]{font-weight:650}.reqs[data-v-a85f437c] :is(.oui-req,.oui-reqs-foot){padding-inline-start:0;padding-inline-end:0}.req[data-v-a85f437c]{gap:calc(var(--oui-s1) / 2);min-width:0;padding-bottom:var(--oui-s2);display:grid}.req[data-v-a85f437c] .oui-req{padding-bottom:0}.req[data-v-a85f437c] .oui-req-side{max-width:100%}.fix[data-v-a85f437c]{padding-block:var(--oui-s2)}.foot[data-v-a85f437c]{align-items:flex-start;gap:var(--oui-s1);font-size:var(--oui-text-sm);display:flex}.foot>.oui-icon[data-v-a85f437c]{margin-top:calc(var(--oui-s1) / 2);flex:none}.terms dt[data-v-a85f437c]{font-weight:600}.terms dd+dt[data-v-a85f437c]{margin-top:var(--oui-s2)}.count-detail[data-v-d25af313] .oui-job-detail,.job[data-v-d25af313] .p-button{white-space:normal;overflow-wrap:anywhere}.job[data-v-d25af313] .oui-job-status{max-width:100%}.job[data-v-d25af313] .oui-job-progress{flex-wrap:wrap}@media (max-width:240px){.job[data-v-d25af313] .p-button>.oui-icon{display:none}}.job[data-v-d25af313]{min-width:0;overflow:hidden}.context{display:block}.context>.oui-status{vertical-align:middle}.context-where{justify-content:flex-end;column-gap:var(--oui-s1);flex-wrap:wrap;display:flex}.context-name{color:var(--oui-text);font-weight:650}@container oui-appbar (width<=520px){.context-where{display:none}}#again .p-button-label{display:none}#again{padding-inline-start:0;padding-inline-end:0}@container oui-appbar (width>=645px){.oui-appbar-actions:has(>#again){display:none}}@container oui-appbar (width<=644px){.oui-appbar-row:has(#again){gap:0 var(--oui-s2)}.oui-appbar-row:has(#again)>.oui-spacer{display:none}.oui-appbar-row:has(#again)>.oui-appbar-status{flex:1 1 0;justify-content:flex-end}}@container oui-appbar (width<=240px){.oui-appbar-row{padding-inline:var(--oui-s2);grid-template-columns:minmax(0,1fr) auto;column-gap:0;display:grid}:is(.oui-appbar-id,.oui-appbar-row:has(#again)){column-gap:var(--oui-s1)}:is(.oui-appbar-row:has(#again) .oui-appbar-mark,.oui-appbar-row>.oui-spacer){display:none}.oui-appbar-name{white-space:normal;overflow-wrap:anywhere}.oui-appbar-actions{grid-area:1/2;padding-bottom:0}.oui-appbar-status{grid-area:2/1/auto/-1;justify-content:center;min-height:0}}@container oui-page (width<=180px){#retry[data-v-e60fd720] .oui-icon{display:none}}.result[data-v-cd4bc38d] .oui-saved-actions>.p-button:first-child{flex:100%}.result[data-v-cd4bc38d] .oui-saved-meta{overflow-wrap:anywhere;flex:0 auto;min-width:0}.result[data-v-cd4bc38d] .oui-saved-notes{color:inherit;font-size:inherit;border-top:0;padding-top:0}.outcome[data-v-cd4bc38d]{gap:calc(var(--oui-s1) / 2);display:grid}.result[data-v-cd4bc38d] .oui-status[data-variant=plain]{align-items:flex-start;gap:var(--oui-s1);white-space:normal;min-width:0;font-weight:400;display:flex}.result[data-v-cd4bc38d] .oui-status[data-variant=plain]>:first-child{flex:none;margin-top:3px}.result[data-v-cd4bc38d] .oui-status-label{overflow-wrap:anywhere;overflow:visible}.checks[data-v-cd4bc38d]{gap:var(--oui-s1);padding-top:var(--oui-s2);border-top:1px solid var(--oui-border);display:grid}.checks-title[data-v-cd4bc38d]{align-items:center;gap:var(--oui-s1);font-weight:650;display:flex}.checks ul[data-v-cd4bc38d]{gap:var(--oui-s1);color:var(--oui-muted);font-size:var(--oui-text-sm);margin:0;padding-inline-start:var(--oui-s5);list-style:outside;display:grid}.note[data-v-cd4bc38d]{color:var(--oui-muted);font-size:var(--oui-text-sm)}.status[data-v-facd8b32]{gap:var(--oui-s2);min-width:0;display:grid}.status[data-v-facd8b32]:empty{display:none}.line[data-v-facd8b32]{overflow-wrap:anywhere;display:block}[data-v-facd8b32] .oui-banner-text{overflow-wrap:anywhere}@container oui-page (width<=620px){.status[data-v-facd8b32]{gap:var(--oui-s1)}}@font-face{font-family:OuiCJKPunct;src:local(PingFang SC),local(PingFangSC-Regular),local(Hiragino Sans GB),local(HiraginoSansGB-W3),local(Microsoft YaHei),local(Noto Sans CJK SC),local(NotoSansCJKsc-Regular),local(Noto Sans SC);unicode-range:U+2018-201F,U+2026,U+3000-303F,U+FF00-FFEF}:root:lang(zh){--oui-font:\"OuiCJKPunct\", \"Manrope\", system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif}.panel{padding:var(--oui-s3)}.panel .oui-details-text{max-height:none;overflow:visible}.context>.oui-status,.panel .oui-status[data-variant=badge]{white-space:normal;overflow-wrap:anywhere;height:auto;min-height:22px;line-height:1.3}.panel .oui-banner-text,.panel .oui-banner-actions{overflow-wrap:anywhere}.panel .oui-banner-actions .p-button{white-space:normal;max-width:100%}@container oui-page (width<=180px){.panel .oui-banner{padding-inline:var(--oui-s2)}.panel .oui-banner-text{flex-basis:100%}.panel .oui-banner-text:before{display:none}.panel .oui-banner-actions{margin-inline-start:0}.panel .oui-banner-actions .p-button{padding-inline:var(--oui-s1)}.panel .oui-details-summary{overflow-wrap:anywhere}.panel .oui-details-copy,.panel .oui-req-check{height:auto;min-height:var(--oui-control-sm);overflow-wrap:anywhere;max-width:100%}}.panel>*{width:100%;min-width:0;max-width:936px}@container oui-page (width>=1200px){.panel>*{margin-inline-start:auto;margin-inline-end:auto}}.grid{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}.pane-side{gap:var(--oui-s2);grid-template-columns:minmax(0,1fr);align-content:start;min-width:0;display:grid}.pane-side:not(:has(>:not(.oui-sr,:empty))){display:none}@container oui-page (width<=620px){.grid:not([data-result])>.pane-side,.grid[data-view=result]>.pane-side{order:-1}.grid[data-view=running]>.pane-form,.grid[data-view=result]>.pane-form,.grid .idle{display:none}.pane-side:not(:has(>:not(.oui-sr,:empty,.idle))){display:none}.pane-side{gap:var(--oui-s1)}.side>.oui-panel-head{display:none}.side>.oui-panel-body{padding:var(--oui-s2)}}@container oui-page (width>=621px){.grid{gap:var(--oui-s4);grid-template-columns:minmax(280px,360px) minmax(0,560px)}.pane-form{padding:var(--oui-s4);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel)}.grid .result .row{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}.grid .result .row>.p-button{white-space:nowrap}}@media (max-width:220px){.arrange-notices .oui-toast{flex-wrap:wrap;justify-content:space-between;gap:2px;padding:4px 4px 4px 6px}.arrange-notices .oui-toast-text{flex-basis:100%;order:1}}\n"
    "/*$vite$:1*/</style>\n"
    "</head>\n"
    "<body class=\"orca-ui\"><div id=\"app\"></div></body>\n"
    "</html>\n"
)
# <<< PANEL_HTML

# >>> MESH_PY (generated by ui/scripts/embed.mjs from @orca-plugins/ui-foundation/python/mesh.py; do not edit by hand)
MESH_FOUNDATION = "5.28.0"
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
            if _identity(self.stage.lstat()) != self._staged:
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
                if _identity(self.stage.lstat()) != self._staged:
                    raise OSError("Temporary file changed")
                with marker.open("x", encoding="utf-8") as stream:
                    created = True
                    stream.write(self.dst.name)
                previous = list(folder.iterdir())
                _publish(self.stage, self.dst)
                try:
                    linked = _identity(self.dst.lstat())
                    if linked[:5] != self._staged[:5] or _digest(self.dst, linked) != self._checksum:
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


def _unlink_alias(path, other):
    if os.path.samestat(path.lstat(), other.lstat()):
        path.unlink()


def _digest(path, identity, *, moving=False):
    def open_copy(p, flags):
        return os.open(p, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    if _identity(path.lstat()) == identity:
        with open(path, "rb", opener=open_copy) as stream:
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
        """The panel settings of the last run (spacing, rotation, copies), from storage/settings.json. The
        file is the user's to edit or break: invalid values are dropped, an unreadable file is logged.
        None, and nothing cached, while they are not known: storage not known yet, or the file not readable
        just now. The page applies the first settings it gets, so it must not get {} for "not known"."""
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
        """The valid settings in folder/settings.json: {} when there is none or it is not JSON, None when it
        could not be read just now (another window replacing it, say), so nobody overwrites it then."""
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
        return out

    def _remember(self, action: str, data: dict, p: Params):
        """Keep the settings of a run that starts. Arrange leaves the copy limit as it was; a failed
        write is logged and the run goes on. The file is read again first: another OrcaSlicer window may have
        saved its own run since this one read it."""
        def merged(base: dict) -> dict:
            prefs = {**base, "spacing": p.spacing, "rotation": data.get("rotation", "auto")}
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
                                copies=data.get("copies", MAX_COPIES), **preset))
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
    """The language OrcaSlicer's UI runs in (e.g. "pt_BR"), or None when the host does not tell. Released
    OrcaSlicer (2.5.0 and later) gives it as `orca.host.app_info()["language"]`, answered on the UI thread only
    (every caller is on it); a pre-2.5 nightly had `orca.host.app_language()`, still read as a fallback. The page
    maps the code to a supported language and falls back to the browser's."""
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
    """Adapter between the session and the Organizer tab.

    The host does not document `post_message` as thread-safe, so only the UI thread posts
    through it. Posts made on the worker are dropped; the page asks for the state with `poll`.
    `post_message` before the page is built is dropped too, which `hello` covers."""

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
    """Read the plugin's storage folder while inside a plugin callback and keep it.

    OrcaSlicer 2.5 only answers plugin.storage() inside its own plugin callbacks (load, execute, tab hooks);
    from a panel message it raises "plugin.storage() must be called from a plugin callback".
    """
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
    """Put Organizer on the plugin mesh (a tab, nothing more to offer), from the tab's on_load or the Script: plugin
    callbacks that come after register_capabilities declared the permissions (the beat is a thread). Idempotent. The mesh is a convenience for companions: any failure is logged and the plugin goes on."""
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
    "iVBORw0KGgoAAAANSUhEUgAAACgAAAAoCAYAAACM/rhtAAAJLUlEQVR42pWYa6wdVRXHf2vvPXPOvbfcPm7pAxraUiwBbIAPoKAh"
    "CoEAEmiIrRAwMTxEDSKoUTA+YiIKVkgoEkGD0RhSvDWSaNOohADGxBpQA0ho5FFKSqG1LbeX+zhzZvZefpg558yZOfcCk8w5M7P3"
    "7L1mPf7rv5YAsGncsn2zP/W2n5709qz/+mySXawhHI+oBRFQ8kNAtXvXGdL8B4T8Xopx7fsD1d770p2kztpgrd3XjKOd6xc27911"
    "142vdGSSzsWy6++5dkLNfWnQJZqloKG3iHZ+OouWLrVy37koTe1/X/uGusNiEBcRGw4vcfqVtx766iNsGrcCsPS6LVe9Q7TNp21E"
    "vc9nIz2VlL+40ET1kFy7ff8f7FA0BBVrXdxkzPqrDvz8tt/K+pu3rt0zOft8qjIiwSsipquBAXJ0BSirUkpCzydYeU75I8rrKUHF"
    "SMOaqZNXjZ5u0w0X/LhFdI74dkCM7TfhB9SC9Px0gI3r7lH9mPxeRH3wrtFMZlpDLs38RvVeRYzpLSY9vylrrOZ3pXn9O9d9lrnl"
    "zQXT3oAYo1lbE+RylwWORQMYqSyYXxsRTEf2jj+aecxbXAcVgioighGDDBA4hECo+nOhRTQQglnhvGrdbQqtiDH4dopvtStfPcAH"
    "q0NDMSaOciFmEghVKyg0Y2wcEUJJeyXf9EFxhSiI9m8sAqGVsO74pVz44TVYkZ7CahFUcnaBzAf+9Nxr7N1/mKFjhrni/NNZPNzM"
    "NdoxpipPvLiXV988jGnGNWAQOkq69i4NlZgwIoQkZcPq5Tz+rat5/eAEaQhYYyq+pf3up5CFQDOOWLFwhPO++yvuv+FS1q9Ywv7D"
    "k0SRLcyvOGM4cfliLvrhNp5//QCmGXWVTPEBzghORJCK+EYEP9vm6o+dxjOvvcVlt/8SRodz8Nb5orhQ8WzC01s+zy2XfZQ1S0fZ"
    "cPvDJEenwdlcy8bA5DSP3fk5PnPuqTz30huYobjuj0hu4rpr9cw5Md3CDMfEo0OkPlSitg5FzgipKpOzCQ1reGc6QYxgR0eQwgDO"
    "GtpZxjtTrcJyUgfewg/dwKxQmC4UixkRBMF04aAU1RWwFRGMNYhIYUpBBHwIdGM5BEJQrCmlRRmMR24+1I+cIYRAdniSTIEQKuqW"
    "yj+kYmBqhswHYmeLgGDge93nWjorgrqqStHixUbEky/uZfyWjWz95mZSBJH8tNKBTSnWk17kh8BQ5Dh3/SruePRJzl53HB3+o+Wg"
    "6lxKyWVqXEQwuWNLn+29Kma4yc5n/8unfrKdtLtiQIMn9Z7ZNGM2aTOTtJlJEmaShKlWwkyScmhqlovufIS/vbyPBc2Y4AvzV9Sj"
    "qsUzGQyxqrgegStjoKDeMzLS5OPrV7FsdKSLYQP5QgmmgoI1wlknruSZNw6iBTbWfEwGAUIPs7QAbFf3p3yDdHKWmz59Hl+84Ex+"
    "MP4UptnoM9FcfEBRbFC+v/kT/OzxZzk628YZQxr8IGZRyWIywAd1DvYSlDXHLuSP/3qZB8f/CmOj4MPAwOjbwAi8O8NFZ6xjxcIR"
    "shB6XEDmSJeqJd7Zj6uujytrSVoR0syzYLiBWzhCNJpv1pc2Omo0PVZjjSGzhjiypFmYg89Iv42rOFgKb0dNuF7IixEWLxgiyzw+"
    "TVFfYS2dd0oCpsZACCxoxlhr6q5QutGaRbUEilqYuMrpBAIgQzHju3az/ZaN/P3eL6ACplRvNCOHkdyZk9R3oSQoxM7irOEv/3md"
    "809bjYZOoBQbS41e1RVciOO0StVVCRqQZsyuF/Zwzvd+zYUb1lYYurLn0CTtJAUjrD12Ec5ZNIQuAP9+126Wj40yFLseCajVNn36"
    "rNEtENwgVzcihHbKutXLePTmKzDG5KmqwMjIWQ5OTLH5nt9x73UXc/aJK0nSDGsEH5TYWTZ95BTu3rGLti8FiekPf52LefT7oPbq"
    "iAK0jTH46RbXf/J0JmZaXHnnNtzoCF5DXlO12vzhjqt44MZLOWP1ci780TZaWcAUuVXaGX/+zjVcfuZJTEwnOZecqxqcg3SUgFp6"
    "Wu1LjtCwllcPTPDu1GzOjn3AWEOYnOGVgxMsHW6w99BR3j40CY24oFICkzPs+d9RGpHNKVTVz7SUUsswU61nRHJaIjK4wspCYDh2"
    "iDU4YzDW5OzEGRrO4kNOCCRyWCsYZ4isQSJLw1lCqBfp5WJM0Ur6kxoem/4I78/LPmiNC3XWz0LoI9TlooyCVnXpl0j3Sb5FQTyQ"
    "XpuknEVKBML0c8D+8jEAqfeoKqGg6qqgIYeWyApZ5lHvCZqPBwUNgSTz2IIHtjOPdscVHxT1nlaaFf4pg9k5lNhM5yzBTtsHTli6"
    "EBs5DD3yGkWW1WOjTCYZKxaNMDLcwEjOpq1AHEecsOQYjsy2WbZwhNVjx2BRGtYQW0NkhEYz5pTjxphup/V6uySyGyR5UEWGG/zm"
    "6efZfNbJvHj/l/BBc/gJOZF9t5Vy04M72HrDJbxw943MtNpYmxPcOHJMTCfcv+MfLB4Z4qlvX8PE1CzOuYJdK5E1TCcpv3ji38hI"
    "s1KP9ABd7Gfv1jCgGSMihHbG0FDMySuX9CGXKux+6wjJdII0HKcdv5TImi4tDQov7T9M2sq186HjxnJe2CklFQLK7v1HaLdSTByh"
    "le6FFvVNIaAM7EmICCEESNL+2kMEIoexBg2KttO6D8Wu25EISZrnwKqrldYYBIdWBGcKlYvUc7ZqblYZagyoqTRnxAKmGQ/AWO2S"
    "TtuI5kgY2iO0Aw4j4CKR/amwsqAIUm0S6aCEVALfTpegr9lEfy8xzNu+G9jeUxWDM+w3DWfGxUWCapjnhfd+Nm9Fz/zNz0qGQUMQ"
    "G0nD2e3mlFWLtjQ0PawmsqC+v9H4Pjd8X8LKez/L061XcSYK7SNrFo1uyVvA199z6TueHT6oSMgyROz76dj2NY3eq7ta6xxQKda0"
    "6NpZGzeaLDP+yn0P3fqYYdO4PfTw13aOmWxjw5r9RE2nYkWRwacUJ6b0zJTOzpziuvsulbUq4+KEqGljaw8stf7qNx+69bFuE73T"
    "6T/7G/etem2SL8+0/SVBdZWGYGrN8xoz0XqnVMtdUxk8p+TLxhgVY/Y1ndu5NvYP/HPrrW+waZNl+3b/f1B8wIlrFXlgAAAAAElF"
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
    params = replace(params, fill=a.fill, copies=a.copies)
    print(json.dumps(arrange_3mf(a.src, a.dst, params, bed=bed,
                                 progress=lambda i, n, m: print(f"[{i}/{n}] {m}", file=sys.stderr)), indent=2))
    if a.preview:
        _preview(a.dst, a.preview, params, bed)
