# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3", "pillow>=11,<14"]
#
# [tool.orcaslicer.plugin]
# name = "Shape-Aware Arrange"
# type = "script"
# description = "Arranges a plate using each object's real footprint, not its bounding box or convex hull. Irregular and concave parts interlock to fit more on the plate, or fill the whole plate with copies. Just set the spacing."
# author = "Heitor Ramon"
# version = "0.22.2"
# ///
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Heitor Ramon
# Source: https://github.com/bloodf/orca_organizer (bloodf)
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
import itertools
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
VERSION = "0.22.2"  # the metadata block's version; tests keep the two equal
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


# ---- 3MF reading

def _mat_from_3mf(s: str | None, oid=None) -> np.ndarray:
    m = np.eye(4)
    if s is not None:
        try:
            a = [float(v) for v in s.split()]
        except ValueError:
            a = []
        if len(a) != 12 or not all(map(math.isfinite, a)):
            raise ValueError(f"object {oid}: transform needs 12 finite numbers")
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


# os.link errors where the filesystem has no hard links; Windows maps "Incorrect function" to EINVAL
NO_LINKS = {errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS} | \
    ({errno.EINVAL} if os.name == "nt" else set())


def _publish(tmp, out) -> bool:
    """Create `out` without overwriting: a same-filesystem link (True), else a copy where links are missing."""
    try:
        try:
            _shared_retry(os.link, tmp, out)
            return True
        except OSError as e:
            if e.errno not in NO_LINKS:
                raise
        with open(tmp, "rb") as src:
            dst = open(out, "xb")
            try:
                with dst:
                    shutil.copyfileobj(src, dst)
                    dst.flush()
                    os.fsync(dst.fileno())
            except BaseException:
                _unlink_quietly(out)  # created by this call
                raise
        return False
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


def _checked(rows, tick):
    for i, row in enumerate(rows):
        if tick and i % 512 == 0:
            tick()
        yield row


def _mesh_arrays(mesh: ET.Element, tick):
    verts = np.array([[float(v.get("x")), float(v.get("y")), float(v.get("z"))]
                      for v in _checked(mesh.iter(CORE + "vertex"), tick)], dtype=float).reshape(-1, 3)
    tris = np.array([[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))]
                     for t in _checked(mesh.iter(CORE + "triangle"), tick)], dtype=np.int64).reshape(-1, 3)
    if not np.isfinite(verts).all():
        raise ValueError("non-finite vertex")
    if tris.size and (tris.min() < 0 or tris.max() >= len(verts)):
        raise ValueError("triangle index out of bounds")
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
                # past the end: the first value (Orca's get_at)
                v = v[plate - 1] if len(v) >= plate else (v[0] if v else None)
            return _setting(v, key)

        x, y = per_plate("wipe_tower_x"), per_plate("wipe_tower_y")
        width = _number(cfg.get("prime_tower_width") or 35, "prime_tower_width", strict=True)
        brim = cfg.get("prime_tower_brim_width")
        brim = _setting(3 if brim in (None, "") else brim, "prime_tower_brim_width")
        if brim < 0:  # auto: Orca's get_auto_brim_by_height, at most 8 mm
            brim = 8.0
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
        # Nozzles that do not all reach the whole bed (Bambu Lab H2D): Orca arranges on the area every extruder
        # reaches, or the whole bed if they share none. The rest is excluded, so the plate keeps its size and place.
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

    def _item_spans(self, tick=None):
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
        for tag, node in _checked(zip(tags, nodes), tick):
            keys = ("objectid", "transform", "printable")
            attrs = "".join(m[0] for m in ATTR_RE.finditer(tag[0]) if m[1] in keys)
            if ET.fromstring("<x" + attrs + "/>").attrib != {k: node.get(k) for k in keys if k in node.attrib}:
                break
            spans.append((b.start() + tag.start(), b.start() + tag.end(), node))
        if len(spans) != len(tags) or len(spans) != len(nodes):
            raise PlanError("3MF <build> section uses an XML layout this plugin cannot edit safely", "build_layout")
        self._spans = spans
        return spans

    def items(self, tick=None) -> list[Item]:
        out = []
        for i, (_, _, node) in enumerate(self._item_spans(tick)):
            if tick:
                tick()
            oid = node.get("objectid")
            item = Item(i, oid, _mat_from_3mf(node.get("transform"), oid),
                        name=self.settings["names"].get(oid, f"object {oid}"),
                        printable=_flag(node.get("printable", "1"), "printable"))
            self._collect(self.main_name, oid, item.transform, item.parts, oid, tick, item=item)
            out.append(item)
        return out

    def _collect(self, file, oid, mat, parts, top_oid, tick, part_id=None, item=None):
        obj = self._object(file, oid)
        mesh = obj.find(CORE + "mesh")
        if mesh is not None:
            subtype = self.settings["subtypes"].get(top_oid, {}).get(part_id or oid, "normal_part")
            if subtype == "normal_part":
                if item is not None:
                    slots = self.settings["filaments"].get(top_oid, {})
                    item.filaments.add(_whole(slots.get(part_id or oid, slots.get(None, "1")) or 1, "extruder"))
                    item.painted |= mesh.find(f".//{CORE}triangle[@paint_color]") is not None
                try:
                    v, t = _mesh_arrays(mesh, tick)
                except (ValueError, TypeError, OverflowError) as e:
                    raise ValueError(f"object {oid}: {e}") from e
                if len(t):
                    with np.errstate(over="ignore", invalid="ignore"):
                        vw = (np.c_[v, np.ones(len(v))] @ mat.T)[:, :3]
                    if not np.isfinite(vw).all():
                        raise ValueError(f"object {oid}: non-finite transformed vertex")
                    parts.append((vw, t))
            return
        comps = obj.find(CORE + "components")
        for c in [] if comps is None else comps.findall(CORE + "component"):
            sub_file = (c.get(PROD + "path") or "").lstrip("/") or file
            sub_mat = mat @ _mat_from_3mf(c.get("transform"), c.get("objectid"))
            self._collect(sub_file, c.get("objectid"), sub_mat, parts, top_oid, tick, c.get("objectid"), item)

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


# ---- rasterising

def _silhouette(parts) -> np.ndarray:
    """XY triangles whose union is the top-down footprint, (K, 3, 2). Vertical faces add nothing."""
    tris = np.concatenate([v[t][:, :, :2] for v, t in parts])
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    return tris[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-12]


def _hull_parts(parts, tick=None) -> list:
    """`parts` replaced by their XY convex hull as one flat part (monotone chain). Orca checks
    print-by-object clearance between convex hulls, so nesting into a concave notch is refused there."""
    pts = np.unique(np.round(np.concatenate([v[:, :2] for v, _ in parts]), 6), axis=0).tolist()  # sorted by x, y

    def chain(seq):
        h = []
        for x, y in _checked(seq, tick):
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


def _base_raster(tris: np.ndarray, fine: float, k: int = 1, slop: np.ndarray | None = None, tick=None):
    """Square L-mode image of `tris` (relative to the part center), the center at the image middle on a corner
    of the k x k pooled cells, sized so any rotation stays inside. Every pixel centered within sqrt(2) of the
    part is set, so a NEAREST rotation still covers the rotated part (sqrt(2)/2 each way). PIL can leave centers
    up to ~0.45 px (along y) inside a polygon unset (measured), so each triangle is filled and each edge swept
    by SLOP: the sqrt(2) disc widened by 0.5 along y, 0.05 to spare."""
    slop = _slop() if slop is None else slop
    reach = float(np.abs(slop).max())
    half = int(math.ceil(np.linalg.norm(tris.reshape(-1, 2), axis=1).max() / fine + reach)) + 4
    half += -half % k
    if tick:
        tick()
    img = Image.new("L", (2 * half, 2 * half), 0)
    draw = ImageDraw.Draw(img)
    px = tris / fine + half  # PIL pixel i spans [i, i+1): the part center is the image middle
    for tri in _checked(px, tick):
        draw.polygon(list(map(tuple, tri.tolist())), fill=255)
    edges = np.concatenate([px[:, [0, 1]], px[:, [1, 2]], px[:, [2, 0]]])
    edges = np.where((edges[:, 0, 0] > edges[:, 1, 0])[:, None, None], edges[:, ::-1], edges)
    edges = np.unique(np.round(edges, 6).reshape(-1, 4), axis=0).reshape(-1, 2, 2)  # shared edges once
    for i in range(0, len(edges), 512):
        if tick:
            tick()
        batch = edges[i:i + 512]
        for poly in _sweeps(batch[:, 0], batch[:, 1], slop).tolist():
            draw.polygon(list(map(tuple, poly)), fill=255)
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


def _shapes(item: Item, p: Params, tick=None, diagonal=math.inf):
    """Candidate footprints of an item, one per rotation.

    The margin is derived, not stacked: the fine raster (res/4) already covers the part after
    a NEAREST rotation (_base_raster), pooling with "any" keeps it a superset, and the kernel adds
    exactly the cell offsets that could bring two parts closer than `spacing` (_gap_offsets).
    """
    center = _center(item)
    tris = _silhouette(item.parts)
    if np.ptp(tris.reshape(-1, 2), axis=0).max() > diagonal:
        return center, []
    tris -= center
    k = 4  # supersampling: rotate a fine image, then pool k x k blocks into one grid cell
    base, half = _base_raster(tris, p.res / k, k, tick=tick)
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


def _fine(s: Shape, k: int, tick=None):
    """The part of `s` drawn straight at its angle on pixels k times finer than a cell, every pixel it
    touches set (_slop(drawn=True)): (mask, cy, cx), the part's center in mask pixels from its corner."""
    tris, res, _ = s.fine
    a = math.radians(s.angle)
    img, half = _base_raster(tris @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]),
                             res / k, slop=_slop(drawn=True), tick=tick)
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


def _bed_grid(poly, excludes, res, obstacles=(), margin=0.0, tick=None):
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
        for tri in _checked(tris, tick):
            draw.polygon(to_px(tri), fill=0, outline=0)
    blocked = ~np.array(img, dtype=bool)
    if margin > 0:  # grow the outside inward; exclusions and obstacles keep their size
        r = math.ceil(margin / res)
        edge = Image.new("1", (nx + 2 * r, ny + 2 * r), 0)
        ImageDraw.Draw(edge).polygon([(x + r, y + r) for x, y in to_px(poly)], fill=1)
        blocked |= _dilate(~np.array(edge, dtype=bool), r)[2 * r:2 * r + ny, 2 * r:2 * r + nx]
    return origin, _dilate(blocked, 1)[1:-1, 1:-1]  # +1 cell margin against raster slop


# ---- nesting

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


def nest(items: list[Item], blocked: np.ndarray, p: Params, progress=None, diagonal=None):
    """Place items largest-first.

    Returns ({item.index: (shape, x, y, center)}, [unplaced items], [copies]); copies
    (fill mode only) are (source item, shape, x, y, center).
    """
    if not items:
        return {}, [], []
    progress = _checkpoints(progress)
    if diagonal is None:
        diagonal = math.hypot(*blocked.shape) * p.res
    prepared, cache, impossible = [], {}, []
    for n, it in enumerate(_checked(items, _tick(progress))):
        key = _footprint_key(it)
        if key not in cache:  # identical copies share footprints
            if progress:
                progress(n, len(items), Phase(f"Footprint {it.name}", "footprint", it.name))
            center, cache[key] = _shapes(it, p, _tick(progress), diagonal)
        else:
            center = _center(it)
        if not cache[key]:
            impossible.append(it)
        else:
            prepared.append((it, center, cache[key]))

    def leftovers(failed):
        if not impossible:
            return failed
        # Keep oversized parts out of pattern selection. Estimate their area without a raster.
        def area(it):
            shapes = cache[_footprint_key(it)]
            if shapes:
                return int(shapes[0].raw.sum()) * p.res ** 2
            lo, hi = _xy_box(it)
            return np.prod(hi - lo)

        missing = {it.index for it in failed + impossible}
        return sorted((it for it in _checked(items, _tick(progress)) if it.index in missing), key=area, reverse=True)

    if not prepared:
        return {}, leftovers([]), []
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
        # Lattice area is a proxy (a grid as full can leave room in its band): compare complete layouts.
        alt = _orthogonal_layout(prepared, blocked, p, progress)
        if alt and (len(alt[0]), len(alt[2])) > (len(placed), len(copies)):
            placed, failed, copies, bbox = alt
    if p.center and placed:
        if copies:  # a fill that stopped at the copy limit is a corner cluster: centre it like any layout
            spots = [(s, x, y) for s, x, y, _ in placed.values()] + [(s, x, y) for _, s, x, y, _ in copies]
            bbox = (min(x for _, x, _ in spots), min(y for _, _, y in spots),
                    max(x + s.kernel.shape[1] for s, x, _ in spots), max(y + s.kernel.shape[0] for s, _, y in spots))
        _center_layout(placed, blocked, bbox, copies)
    return placed, leftovers(failed), copies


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


# ---- lattice

LATTICE_STEP = 15.0  # degrees between the rotations tried for a repeating pattern
LATTICE_DIRS = 36    # first-neighbour directions tried per rotation, over a half turn
LATTICE_TOP = 6      # densest patterns per rotation that get counted on the bed
PAIR_TOP = 2         # twin offsets per rule (smallest pair box, most shared halo) tried per rotation
FINE_TOP = 2         # rotations whose pattern is measured again on fine pixels; every direction is counted there
LATTICE_FINE = 8     # fine pixels per cell side for that, at most
LATTICE_FINE_PX = 480        # ... and at most this many fine pixels across the part with its spacing
LATTICE_FINE_CELLS = 1 << 24  # ... and on the bed (fine pixels in all)


def _largest_group(prepared, p):
    groups: dict = {}
    for entry in prepared:
        groups.setdefault(_footprint_key(entry[0]), []).append(entry)
    group = max(groups.values(), default=[], key=lambda g: len(g) * int(g[0][2][0].raw.sum()))
    if len(group) < 2 and not p.fill:
        return None
    return group


def _lattice_layout(prepared, blocked, p: Params, progress=None):
    """Tile the largest group of identical parts (same _footprint_key) in a repeating pattern, the rest greedily
    in the gaps. Returns (placed, failed, copies, bbox) like the greedy pass, or None."""
    group = _largest_group(prepared, p)
    if not group:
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
        trials = [_pattern_layout(group, group, blocked, p, spots, progress) for spots in found]
        i = max(range(len(found)), key=lambda i: (len(trials[i][0]), len(trials[i][2])))  # ties: the first
        if len(group) == len(prepared):
            return trials[i]
        found = [found[i]]
    return _pattern_layout(prepared, group, blocked, p, found[0], progress)


def _orthogonal_layout(prepared, blocked, p: Params, progress=None):
    """At most two axis grids as finalists, gaps then filled normally: the densest lattice can drift and spoil
    a row. Pitches and spots use the conservative collision masks; spacing is never relaxed."""
    group = _largest_group(prepared, p)
    if not group:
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
        # Nonempty masks forbid their own center; keep positive pitches even for a degenerate mask.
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
        spots = [(s, x, y) for y, x in _lattice_spots(valid, v1, v2, _tick(progress))]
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

    # Copies of one pattern are spaced by the pattern itself (_bases/_clear), not checked against each other.
    def fits(s, x, y):  # spots are valid by construction; this guard keeps out every other part and obstacle
        kh, kw = s.kernel.shape
        ok = not ((occ[y:y + kh, x:x + kw] > 0) & ~mine[y:y + kh, x:x + kw])[s.kernel].any()
        if ok:  # the caller stamps it now
            h, w = s.raw.shape
            mine[y + s.pad:y + s.pad + h, x + s.pad:x + s.pad + w] |= s.raw
        return ok

    used, placed, copies, bbox = 0, {}, [], None
    for s, x, y in spots[:len(group)]:
        if fits(s, x, y):
            it, c, _ = group[used]
            used += 1
            placed[it.index] = (s, x, y, c)
            bbox = _stamp(occ, s, x, y, bbox)
    members = set(map(id, group))
    others = group[used:] + [e for e in prepared if id(e) not in members]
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
                found = _lattice_spots(valid, v1, v2, tick)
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
                found = _lattice_spots(valid, v1, v2, tick)
                key = (min(2 * len(found), need), -area / 2)
                if key > best:
                    best, spots = key, [t for y, x in found for t in ((s, x + ax, y + ay), (twin, x + bx, y + by))]
    # The best rotations again on fine pixels (_fine_lattice); to win it must fit more (a looser one leaves room).
    fine, fine_spots = (best[0] + 1, -math.inf), []
    for n in list(dict.fromkeys(n for _, n in sorted(ranked, reverse=True)))[:FINE_TOP]:
        if best[0] >= need or (fine_spots and fine[0] >= need):  # enough copies already
            break
        if shapes[n].fine is not None:
            key, found = _fine_lattice(shapes[n], occ_f, occ.shape, need, tick)
            if key > fine:
                fine, fine_spots = key, found
    # The coarse (pair) pattern can still take more by search: T-parts, 90° on 220 mm: 54 fine, 59 pair.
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
    f, cy, cx = _fine(s, k, tick)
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
        found = _lattice_spots(valid, v1, v2, tick)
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


def _lattice_spots(valid: np.ndarray, v1, v2, tick=None) -> list[tuple[int, int]]:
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
        for j in _checked(range(lo[1], hi[1] + 1), tick):
            oy, ox = i * v1[0] + j * v2[0], i * v1[1] + j * v2[1]
            cut = _clip(valid.shape, count.shape, oy, ox)
            if cut:
                count[cut[1]] += valid[cut[0]]
                offsets.append((oy, ox))
    py, px = divmod(int(np.argmax(count)), pw)
    found = [(oy + py, ox + px) for oy, ox in _checked(offsets, tick)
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


# ---- public API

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
    progress = _checkpoints(progress)
    tick = _tick(progress)
    if progress:
        progress(0, 1, Phase("Reading project", "read", counted=False))
    poly, excludes = pkg.bed()
    poly = poly or check_bed(bed or DEFAULT_BED)
    items = everything = pkg.items(tick)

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
    movable = [it for it in _checked(items, tick) if it.printable and it.parts and len(_silhouette(it.parts))]
    if not movable:
        raise PlanError(f"plate {p.plate} has no printable objects", "plate_empty", plate=p.plate)

    clearance = pkg.clearance(p.plate)
    if clearance > 0:  # by object: Orca measures the clearance between convex hulls, not outlines
        movable = [replace(it, parts=_hull_parts(it.parts, tick)) for it in movable]
    from_clearance = clearance > p.spacing
    if from_clearance:
        p = replace(p, spacing=clearance)
    xs, ys = zip(*poly)
    # The spacing holds at the bed edge too: at half the bed's short side nothing fits (and the halo raster is huge).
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

    # Ownership selects what moves; every stationary footprint on the bed blocks it, clipped neighbours included.
    obstacles, taken = [], []
    for it in _checked(everything, tick):
        if it.index in moving or not it.parts:
            continue
        lo, hi = _xy_box(it)
        taken.append((lo, hi))
        if (lo <= origin + [max(xs), max(ys)]).all() and (hi >= origin + [min(xs), min(ys)]).all():
            obstacles.append(_silhouette(_hull_parts(it.parts, tick) if clearance else it.parts) - origin)
    tower = pkg.prime_tower(p.plate, items)
    if tower is not None:
        obstacles.append(tower)

    def run(q: Params):
        if min(max(xs) - min(xs), max(ys) - min(ys)) < 2 * q.res:
            raise PlanError(f"bed is smaller than the {q.res:g} mm grid", "bed_small", res=q.res)
        grid_origin, blocked = _bed_grid(poly, excludes, q.res, obstacles, q.margin, tick)
        placed, failed, copies = nest(movable, blocked, q, progress, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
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
    # leftovers park in a row above the plate grid, clear of parts parked earlier or from other plates in the column
    gap, top = max(p.spacing, 5), max(ys) + 10
    for it in failed:
        if tick:
            tick()
        lo, hi = _xy_box(it)
        size, x = hi - lo, origin[0] + min(xs)
        # Slide right past overlapping intervals until the first gap wide enough.
        intervals = sorted((a[0], b[0]) for a, b in _checked(taken, tick)
                           if a[1] < top + size[1] + gap and top < b[1] + gap)
        for left, right in _checked(intervals, tick):
            if left >= x + size[0] + gap:
                break
            x = max(x, right + gap)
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


# ---- Orca plugin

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
# Licences for the Foundation and Organizer
# ---- Orca-UI-Foundation.txt (@orca-plugins/ui-foundation/LICENSE)
# MIT License
#
# Copyright (c) 2026 bloodf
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
#
# Third-party components keep their own licences, in licenses/: Vue, Reka UI, Tailwind CSS, tailwind-merge, clsx, Floating UI, VueUse, TanStack Virtual, aria-hidden and ohash (MIT), Lucide icons (ISC) and the Manrope font (SIL Open Font License 1.1).
# ---- GPL-3.0-or-later.txt (Organizer/LICENSE)
#                     GNU GENERAL PUBLIC LICENSE
#                        Version 3, 29 June 2007
#
#  Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
#  Everyone is permitted to copy and distribute verbatim copies
#  of this license document, but changing it is not allowed.
#
#                             Preamble
#
#   The GNU General Public License is a free, copyleft license for
# software and other kinds of works.
#
#   The licenses for most software and other practical works are designed
# to take away your freedom to share and change the works.  By contrast,
# the GNU General Public License is intended to guarantee your freedom to
# share and change all versions of a program--to make sure it remains free
# software for all its users.  We, the Free Software Foundation, use the
# GNU General Public License for most of our software; it applies also to
# any other work released this way by its authors.  You can apply it to
# your programs, too.
#
#   When we speak of free software, we are referring to freedom, not
# price.  Our General Public Licenses are designed to make sure that you
# have the freedom to distribute copies of free software (and charge for
# them if you wish), that you receive source code or can get it if you
# want it, that you can change the software or use pieces of it in new
# free programs, and that you know you can do these things.
#
#   To protect your rights, we need to prevent others from denying you
# these rights or asking you to surrender the rights.  Therefore, you have
# certain responsibilities if you distribute copies of the software, or if
# you modify it: responsibilities to respect the freedom of others.
#
#   For example, if you distribute copies of such a program, whether
# gratis or for a fee, you must pass on to the recipients the same
# freedoms that you received.  You must make sure that they, too, receive
# or can get the source code.  And you must show them these terms so they
# know their rights.
#
#   Developers that use the GNU GPL protect your rights with two steps:
# (1) assert copyright on the software, and (2) offer you this License
# giving you legal permission to copy, distribute and/or modify it.
#
#   For the developers' and authors' protection, the GPL clearly explains
# that there is no warranty for this free software.  For both users' and
# authors' sake, the GPL requires that modified versions be marked as
# changed, so that their problems will not be attributed erroneously to
# authors of previous versions.
#
#   Some devices are designed to deny users access to install or run
# modified versions of the software inside them, although the manufacturer
# can do so.  This is fundamentally incompatible with the aim of
# protecting users' freedom to change the software.  The systematic
# pattern of such abuse occurs in the area of products for individuals to
# use, which is precisely where it is most unacceptable.  Therefore, we
# have designed this version of the GPL to prohibit the practice for those
# products.  If such problems arise substantially in other domains, we
# stand ready to extend this provision to those domains in future versions
# of the GPL, as needed to protect the freedom of users.
#
#   Finally, every program is threatened constantly by software patents.
# States should not allow patents to restrict development and use of
# software on general-purpose computers, but in those that do, we wish to
# avoid the special danger that patents applied to a free program could
# make it effectively proprietary.  To prevent this, the GPL assures that
# patents cannot be used to render the program non-free.
#
#   The precise terms and conditions for copying, distribution and
# modification follow.
#
#                        TERMS AND CONDITIONS
#
#   0. Definitions.
#
#   "This License" refers to version 3 of the GNU General Public License.
#
#   "Copyright" also means copyright-like laws that apply to other kinds of
# works, such as semiconductor masks.
#
#   "The Program" refers to any copyrightable work licensed under this
# License.  Each licensee is addressed as "you".  "Licensees" and
# "recipients" may be individuals or organizations.
#
#   To "modify" a work means to copy from or adapt all or part of the work
# in a fashion requiring copyright permission, other than the making of an
# exact copy.  The resulting work is called a "modified version" of the
# earlier work or a work "based on" the earlier work.
#
#   A "covered work" means either the unmodified Program or a work based
# on the Program.
#
#   To "propagate" a work means to do anything with it that, without
# permission, would make you directly or secondarily liable for
# infringement under applicable copyright law, except executing it on a
# computer or modifying a private copy.  Propagation includes copying,
# distribution (with or without modification), making available to the
# public, and in some countries other activities as well.
#
#   To "convey" a work means any kind of propagation that enables other
# parties to make or receive copies.  Mere interaction with a user through
# a computer network, with no transfer of a copy, is not conveying.
#
#   An interactive user interface displays "Appropriate Legal Notices"
# to the extent that it includes a convenient and prominently visible
# feature that (1) displays an appropriate copyright notice, and (2)
# tells the user that there is no warranty for the work (except to the
# extent that warranties are provided), that licensees may convey the
# work under this License, and how to view a copy of this License.  If
# the interface presents a list of user commands or options, such as a
# menu, a prominent item in the list meets this criterion.
#
#   1. Source Code.
#
#   The "source code" for a work means the preferred form of the work
# for making modifications to it.  "Object code" means any non-source
# form of a work.
#
#   A "Standard Interface" means an interface that either is an official
# standard defined by a recognized standards body, or, in the case of
# interfaces specified for a particular programming language, one that
# is widely used among developers working in that language.
#
#   The "System Libraries" of an executable work include anything, other
# than the work as a whole, that (a) is included in the normal form of
# packaging a Major Component, but which is not part of that Major
# Component, and (b) serves only to enable use of the work with that
# Major Component, or to implement a Standard Interface for which an
# implementation is available to the public in source code form.  A
# "Major Component", in this context, means a major essential component
# (kernel, window system, and so on) of the specific operating system
# (if any) on which the executable work runs, or a compiler used to
# produce the work, or an object code interpreter used to run it.
#
#   The "Corresponding Source" for a work in object code form means all
# the source code needed to generate, install, and (for an executable
# work) run the object code and to modify the work, including scripts to
# control those activities.  However, it does not include the work's
# System Libraries, or general-purpose tools or generally available free
# programs which are used unmodified in performing those activities but
# which are not part of the work.  For example, Corresponding Source
# includes interface definition files associated with source files for
# the work, and the source code for shared libraries and dynamically
# linked subprograms that the work is specifically designed to require,
# such as by intimate data communication or control flow between those
# subprograms and other parts of the work.
#
#   The Corresponding Source need not include anything that users
# can regenerate automatically from other parts of the Corresponding
# Source.
#
#   The Corresponding Source for a work in source code form is that
# same work.
#
#   2. Basic Permissions.
#
#   All rights granted under this License are granted for the term of
# copyright on the Program, and are irrevocable provided the stated
# conditions are met.  This License explicitly affirms your unlimited
# permission to run the unmodified Program.  The output from running a
# covered work is covered by this License only if the output, given its
# content, constitutes a covered work.  This License acknowledges your
# rights of fair use or other equivalent, as provided by copyright law.
#
#   You may make, run and propagate covered works that you do not
# convey, without conditions so long as your license otherwise remains
# in force.  You may convey covered works to others for the sole purpose
# of having them make modifications exclusively for you, or provide you
# with facilities for running those works, provided that you comply with
# the terms of this License in conveying all material for which you do
# not control copyright.  Those thus making or running the covered works
# for you must do so exclusively on your behalf, under your direction
# and control, on terms that prohibit them from making any copies of
# your copyrighted material outside their relationship with you.
#
#   Conveying under any other circumstances is permitted solely under
# the conditions stated below.  Sublicensing is not allowed; section 10
# makes it unnecessary.
#
#   3. Protecting Users' Legal Rights From Anti-Circumvention Law.
#
#   No covered work shall be deemed part of an effective technological
# measure under any applicable law fulfilling obligations under article
# 11 of the WIPO copyright treaty adopted on 20 December 1996, or
# similar laws prohibiting or restricting circumvention of such
# measures.
#
#   When you convey a covered work, you waive any legal power to forbid
# circumvention of technological measures to the extent such circumvention
# is effected by exercising rights under this License with respect to
# the covered work, and you disclaim any intention to limit operation or
# modification of the work as a means of enforcing, against the work's
# users, your or third parties' legal rights to forbid circumvention of
# technological measures.
#
#   4. Conveying Verbatim Copies.
#
#   You may convey verbatim copies of the Program's source code as you
# receive it, in any medium, provided that you conspicuously and
# appropriately publish on each copy an appropriate copyright notice;
# keep intact all notices stating that this License and any
# non-permissive terms added in accord with section 7 apply to the code;
# keep intact all notices of the absence of any warranty; and give all
# recipients a copy of this License along with the Program.
#
#   You may charge any price or no price for each copy that you convey,
# and you may offer support or warranty protection for a fee.
#
#   5. Conveying Modified Source Versions.
#
#   You may convey a work based on the Program, or the modifications to
# produce it from the Program, in the form of source code under the
# terms of section 4, provided that you also meet all of these conditions:
#
#     a) The work must carry prominent notices stating that you modified
#     it, and giving a relevant date.
#
#     b) The work must carry prominent notices stating that it is
#     released under this License and any conditions added under section
#     7.  This requirement modifies the requirement in section 4 to
#     "keep intact all notices".
#
#     c) You must license the entire work, as a whole, under this
#     License to anyone who comes into possession of a copy.  This
#     License will therefore apply, along with any applicable section 7
#     additional terms, to the whole of the work, and all its parts,
#     regardless of how they are packaged.  This License gives no
#     permission to license the work in any other way, but it does not
#     invalidate such permission if you have separately received it.
#
#     d) If the work has interactive user interfaces, each must display
#     Appropriate Legal Notices; however, if the Program has interactive
#     interfaces that do not display Appropriate Legal Notices, your
#     work need not make them do so.
#
#   A compilation of a covered work with other separate and independent
# works, which are not by their nature extensions of the covered work,
# and which are not combined with it such as to form a larger program,
# in or on a volume of a storage or distribution medium, is called an
# "aggregate" if the compilation and its resulting copyright are not
# used to limit the access or legal rights of the compilation's users
# beyond what the individual works permit.  Inclusion of a covered work
# in an aggregate does not cause this License to apply to the other
# parts of the aggregate.
#
#   6. Conveying Non-Source Forms.
#
#   You may convey a covered work in object code form under the terms
# of sections 4 and 5, provided that you also convey the
# machine-readable Corresponding Source under the terms of this License,
# in one of these ways:
#
#     a) Convey the object code in, or embodied in, a physical product
#     (including a physical distribution medium), accompanied by the
#     Corresponding Source fixed on a durable physical medium
#     customarily used for software interchange.
#
#     b) Convey the object code in, or embodied in, a physical product
#     (including a physical distribution medium), accompanied by a
#     written offer, valid for at least three years and valid for as
#     long as you offer spare parts or customer support for that product
#     model, to give anyone who possesses the object code either (1) a
#     copy of the Corresponding Source for all the software in the
#     product that is covered by this License, on a durable physical
#     medium customarily used for software interchange, for a price no
#     more than your reasonable cost of physically performing this
#     conveying of source, or (2) access to copy the
#     Corresponding Source from a network server at no charge.
#
#     c) Convey individual copies of the object code with a copy of the
#     written offer to provide the Corresponding Source.  This
#     alternative is allowed only occasionally and noncommercially, and
#     only if you received the object code with such an offer, in accord
#     with subsection 6b.
#
#     d) Convey the object code by offering access from a designated
#     place (gratis or for a charge), and offer equivalent access to the
#     Corresponding Source in the same way through the same place at no
#     further charge.  You need not require recipients to copy the
#     Corresponding Source along with the object code.  If the place to
#     copy the object code is a network server, the Corresponding Source
#     may be on a different server (operated by you or a third party)
#     that supports equivalent copying facilities, provided you maintain
#     clear directions next to the object code saying where to find the
#     Corresponding Source.  Regardless of what server hosts the
#     Corresponding Source, you remain obligated to ensure that it is
#     available for as long as needed to satisfy these requirements.
#
#     e) Convey the object code using peer-to-peer transmission, provided
#     you inform other peers where the object code and Corresponding
#     Source of the work are being offered to the general public at no
#     charge under subsection 6d.
#
#   A separable portion of the object code, whose source code is excluded
# from the Corresponding Source as a System Library, need not be
# included in conveying the object code work.
#
#   A "User Product" is either (1) a "consumer product", which means any
# tangible personal property which is normally used for personal, family,
# or household purposes, or (2) anything designed or sold for incorporation
# into a dwelling.  In determining whether a product is a consumer product,
# doubtful cases shall be resolved in favor of coverage.  For a particular
# product received by a particular user, "normally used" refers to a
# typical or common use of that class of product, regardless of the status
# of the particular user or of the way in which the particular user
# actually uses, or expects or is expected to use, the product.  A product
# is a consumer product regardless of whether the product has substantial
# commercial, industrial or non-consumer uses, unless such uses represent
# the only significant mode of use of the product.
#
#   "Installation Information" for a User Product means any methods,
# procedures, authorization keys, or other information required to install
# and execute modified versions of a covered work in that User Product from
# a modified version of its Corresponding Source.  The information must
# suffice to ensure that the continued functioning of the modified object
# code is in no case prevented or interfered with solely because
# modification has been made.
#
#   If you convey an object code work under this section in, or with, or
# specifically for use in, a User Product, and the conveying occurs as
# part of a transaction in which the right of possession and use of the
# User Product is transferred to the recipient in perpetuity or for a
# fixed term (regardless of how the transaction is characterized), the
# Corresponding Source conveyed under this section must be accompanied
# by the Installation Information.  But this requirement does not apply
# if neither you nor any third party retains the ability to install
# modified object code on the User Product (for example, the work has
# been installed in ROM).
#
#   The requirement to provide Installation Information does not include a
# requirement to continue to provide support service, warranty, or updates
# for a work that has been modified or installed by the recipient, or for
# the User Product in which it has been modified or installed.  Access to a
# network may be denied when the modification itself materially and
# adversely affects the operation of the network or violates the rules and
# protocols for communication across the network.
#
#   Corresponding Source conveyed, and Installation Information provided,
# in accord with this section must be in a format that is publicly
# documented (and with an implementation available to the public in
# source code form), and must require no special password or key for
# unpacking, reading or copying.
#
#   7. Additional Terms.
#
#   "Additional permissions" are terms that supplement the terms of this
# License by making exceptions from one or more of its conditions.
# Additional permissions that are applicable to the entire Program shall
# be treated as though they were included in this License, to the extent
# that they are valid under applicable law.  If additional permissions
# apply only to part of the Program, that part may be used separately
# under those permissions, but the entire Program remains governed by
# this License without regard to the additional permissions.
#
#   When you convey a copy of a covered work, you may at your option
# remove any additional permissions from that copy, or from any part of
# it.  (Additional permissions may be written to require their own
# removal in certain cases when you modify the work.)  You may place
# additional permissions on material, added by you to a covered work,
# for which you have or can give appropriate copyright permission.
#
#   Notwithstanding any other provision of this License, for material you
# add to a covered work, you may (if authorized by the copyright holders of
# that material) supplement the terms of this License with terms:
#
#     a) Disclaiming warranty or limiting liability differently from the
#     terms of sections 15 and 16 of this License; or
#
#     b) Requiring preservation of specified reasonable legal notices or
#     author attributions in that material or in the Appropriate Legal
#     Notices displayed by works containing it; or
#
#     c) Prohibiting misrepresentation of the origin of that material, or
#     requiring that modified versions of such material be marked in
#     reasonable ways as different from the original version; or
#
#     d) Limiting the use for publicity purposes of names of licensors or
#     authors of the material; or
#
#     e) Declining to grant rights under trademark law for use of some
#     trade names, trademarks, or service marks; or
#
#     f) Requiring indemnification of licensors and authors of that
#     material by anyone who conveys the material (or modified versions of
#     it) with contractual assumptions of liability to the recipient, for
#     any liability that these contractual assumptions directly impose on
#     those licensors and authors.
#
#   All other non-permissive additional terms are considered "further
# restrictions" within the meaning of section 10.  If the Program as you
# received it, or any part of it, contains a notice stating that it is
# governed by this License along with a term that is a further
# restriction, you may remove that term.  If a license document contains
# a further restriction but permits relicensing or conveying under this
# License, you may add to a covered work material governed by the terms
# of that license document, provided that the further restriction does
# not survive such relicensing or conveying.
#
#   If you add terms to a covered work in accord with this section, you
# must place, in the relevant source files, a statement of the
# additional terms that apply to those files, or a notice indicating
# where to find the applicable terms.
#
#   Additional terms, permissive or non-permissive, may be stated in the
# form of a separately written license, or stated as exceptions;
# the above requirements apply either way.
#
#   8. Termination.
#
#   You may not propagate or modify a covered work except as expressly
# provided under this License.  Any attempt otherwise to propagate or
# modify it is void, and will automatically terminate your rights under
# this License (including any patent licenses granted under the third
# paragraph of section 11).
#
#   However, if you cease all violation of this License, then your
# license from a particular copyright holder is reinstated (a)
# provisionally, unless and until the copyright holder explicitly and
# finally terminates your license, and (b) permanently, if the copyright
# holder fails to notify you of the violation by some reasonable means
# prior to 60 days after the cessation.
#
#   Moreover, your license from a particular copyright holder is
# reinstated permanently if the copyright holder notifies you of the
# violation by some reasonable means, this is the first time you have
# received notice of violation of this License (for any work) from that
# copyright holder, and you cure the violation prior to 30 days after
# your receipt of the notice.
#
#   Termination of your rights under this section does not terminate the
# licenses of parties who have received copies or rights from you under
# this License.  If your rights have been terminated and not permanently
# reinstated, you do not qualify to receive new licenses for the same
# material under section 10.
#
#   9. Acceptance Not Required for Having Copies.
#
#   You are not required to accept this License in order to receive or
# run a copy of the Program.  Ancillary propagation of a covered work
# occurring solely as a consequence of using peer-to-peer transmission
# to receive a copy likewise does not require acceptance.  However,
# nothing other than this License grants you permission to propagate or
# modify any covered work.  These actions infringe copyright if you do
# not accept this License.  Therefore, by modifying or propagating a
# covered work, you indicate your acceptance of this License to do so.
#
#   10. Automatic Licensing of Downstream Recipients.
#
#   Each time you convey a covered work, the recipient automatically
# receives a license from the original licensors, to run, modify and
# propagate that work, subject to this License.  You are not responsible
# for enforcing compliance by third parties with this License.
#
#   An "entity transaction" is a transaction transferring control of an
# organization, or substantially all assets of one, or subdividing an
# organization, or merging organizations.  If propagation of a covered
# work results from an entity transaction, each party to that
# transaction who receives a copy of the work also receives whatever
# licenses to the work the party's predecessor in interest had or could
# give under the previous paragraph, plus a right to possession of the
# Corresponding Source of the work from the predecessor in interest, if
# the predecessor has it or can get it with reasonable efforts.
#
#   You may not impose any further restrictions on the exercise of the
# rights granted or affirmed under this License.  For example, you may
# not impose a license fee, royalty, or other charge for exercise of
# rights granted under this License, and you may not initiate litigation
# (including a cross-claim or counterclaim in a lawsuit) alleging that
# any patent claim is infringed by making, using, selling, offering for
# sale, or importing the Program or any portion of it.
#
#   11. Patents.
#
#   A "contributor" is a copyright holder who authorizes use under this
# License of the Program or a work on which the Program is based.  The
# work thus licensed is called the contributor's "contributor version".
#
#   A contributor's "essential patent claims" are all patent claims
# owned or controlled by the contributor, whether already acquired or
# hereafter acquired, that would be infringed by some manner, permitted
# by this License, of making, using, or selling its contributor version,
# but do not include claims that would be infringed only as a
# consequence of further modification of the contributor version.  For
# purposes of this definition, "control" includes the right to grant
# patent sublicenses in a manner consistent with the requirements of
# this License.
#
#   Each contributor grants you a non-exclusive, worldwide, royalty-free
# patent license under the contributor's essential patent claims, to
# make, use, sell, offer for sale, import and otherwise run, modify and
# propagate the contents of its contributor version.
#
#   In the following three paragraphs, a "patent license" is any express
# agreement or commitment, however denominated, not to enforce a patent
# (such as an express permission to practice a patent or covenant not to
# sue for patent infringement).  To "grant" such a patent license to a
# party means to make such an agreement or commitment not to enforce a
# patent against the party.
#
#   If you convey a covered work, knowingly relying on a patent license,
# and the Corresponding Source of the work is not available for anyone
# to copy, free of charge and under the terms of this License, through a
# publicly available network server or other readily accessible means,
# then you must either (1) cause the Corresponding Source to be so
# available, or (2) arrange to deprive yourself of the benefit of the
# patent license for this particular work, or (3) arrange, in a manner
# consistent with the requirements of this License, to extend the patent
# license to downstream recipients.  "Knowingly relying" means you have
# actual knowledge that, but for the patent license, your conveying the
# covered work in a country, or your recipient's use of the covered work
# in a country, would infringe one or more identifiable patents in that
# country that you have reason to believe are valid.
#
#   If, pursuant to or in connection with a single transaction or
# arrangement, you convey, or propagate by procuring conveyance of, a
# covered work, and grant a patent license to some of the parties
# receiving the covered work authorizing them to use, propagate, modify
# or convey a specific copy of the covered work, then the patent license
# you grant is automatically extended to all recipients of the covered
# work and works based on it.
#
#   A patent license is "discriminatory" if it does not include within
# the scope of its coverage, prohibits the exercise of, or is
# conditioned on the non-exercise of one or more of the rights that are
# specifically granted under this License.  You may not convey a covered
# work if you are a party to an arrangement with a third party that is
# in the business of distributing software, under which you make payment
# to the third party based on the extent of your activity of conveying
# the work, and under which the third party grants, to any of the
# parties who would receive the covered work from you, a discriminatory
# patent license (a) in connection with copies of the covered work
# conveyed by you (or copies made from those copies), or (b) primarily
# for and in connection with specific products or compilations that
# contain the covered work, unless you entered into that arrangement,
# or that patent license was granted, prior to 28 March 2007.
#
#   Nothing in this License shall be construed as excluding or limiting
# any implied license or other defenses to infringement that may
# otherwise be available to you under applicable patent law.
#
#   12. No Surrender of Others' Freedom.
#
#   If conditions are imposed on you (whether by court order, agreement or
# otherwise) that contradict the conditions of this License, they do not
# excuse you from the conditions of this License.  If you cannot convey a
# covered work so as to satisfy simultaneously your obligations under this
# License and any other pertinent obligations, then as a consequence you may
# not convey it at all.  For example, if you agree to terms that obligate you
# to collect a royalty for further conveying from those to whom you convey
# the Program, the only way you could satisfy both those terms and this
# License would be to refrain entirely from conveying the Program.
#
#   13. Use with the GNU Affero General Public License.
#
#   Notwithstanding any other provision of this License, you have
# permission to link or combine any covered work with a work licensed
# under version 3 of the GNU Affero General Public License into a single
# combined work, and to convey the resulting work.  The terms of this
# License will continue to apply to the part which is the covered work,
# but the special requirements of the GNU Affero General Public License,
# section 13, concerning interaction through a network will apply to the
# combination as such.
#
#   14. Revised Versions of this License.
#
#   The Free Software Foundation may publish revised and/or new versions of
# the GNU General Public License from time to time.  Such new versions will
# be similar in spirit to the present version, but may differ in detail to
# address new problems or concerns.
#
#   Each version is given a distinguishing version number.  If the
# Program specifies that a certain numbered version of the GNU General
# Public License "or any later version" applies to it, you have the
# option of following the terms and conditions either of that numbered
# version or of any later version published by the Free Software
# Foundation.  If the Program does not specify a version number of the
# GNU General Public License, you may choose any version ever published
# by the Free Software Foundation.
#
#   If the Program specifies that a proxy can decide which future
# versions of the GNU General Public License can be used, that proxy's
# public statement of acceptance of a version permanently authorizes you
# to choose that version for the Program.
#
#   Later license versions may give you additional or different
# permissions.  However, no additional obligations are imposed on any
# author or copyright holder as a result of your choosing to follow a
# later version.
#
#   15. Disclaimer of Warranty.
#
#   THERE IS NO WARRANTY FOR THE PROGRAM, TO THE EXTENT PERMITTED BY
# APPLICABLE LAW.  EXCEPT WHEN OTHERWISE STATED IN WRITING THE COPYRIGHT
# HOLDERS AND/OR OTHER PARTIES PROVIDE THE PROGRAM "AS IS" WITHOUT WARRANTY
# OF ANY KIND, EITHER EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO,
# THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE.  THE ENTIRE RISK AS TO THE QUALITY AND PERFORMANCE OF THE PROGRAM
# IS WITH YOU.  SHOULD THE PROGRAM PROVE DEFECTIVE, YOU ASSUME THE COST OF
# ALL NECESSARY SERVICING, REPAIR OR CORRECTION.
#
#   16. Limitation of Liability.
#
#   IN NO EVENT UNLESS REQUIRED BY APPLICABLE LAW OR AGREED TO IN WRITING
# WILL ANY COPYRIGHT HOLDER, OR ANY OTHER PARTY WHO MODIFIES AND/OR CONVEYS
# THE PROGRAM AS PERMITTED ABOVE, BE LIABLE TO YOU FOR DAMAGES, INCLUDING ANY
# GENERAL, SPECIAL, INCIDENTAL OR CONSEQUENTIAL DAMAGES ARISING OUT OF THE
# USE OR INABILITY TO USE THE PROGRAM (INCLUDING BUT NOT LIMITED TO LOSS OF
# DATA OR DATA BEING RENDERED INACCURATE OR LOSSES SUSTAINED BY YOU OR THIRD
# PARTIES OR A FAILURE OF THE PROGRAM TO OPERATE WITH ANY OTHER PROGRAMS),
# EVEN IF SUCH HOLDER OR OTHER PARTY HAS BEEN ADVISED OF THE POSSIBILITY OF
# SUCH DAMAGES.
#
#   17. Interpretation of Sections 15 and 16.
#
#   If the disclaimer of warranty and limitation of liability provided
# above cannot be given local legal effect according to their terms,
# reviewing courts shall apply local law that most closely approximates
# an absolute waiver of all civil liability in connection with the
# Program, unless a warranty or assumption of liability accompanies a
# copy of the Program in return for a fee.
#
#                      END OF TERMS AND CONDITIONS
#
#             How to Apply These Terms to Your New Programs
#
#   If you develop a new program, and you want it to be of the greatest
# possible use to the public, the best way to achieve this is to make it
# free software which everyone can redistribute and change under these terms.
#
#   To do so, attach the following notices to the program.  It is safest
# to attach them to the start of each source file to most effectively
# state the exclusion of warranty; and each file should have at least
# the "copyright" line and a pointer to where the full notice is found.
#
#     <one line to give the program's name and a brief idea of what it does.>
#     Copyright (C) <year>  <name of author>
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# Also add information on how to contact you by electronic and paper mail.
#
#   If the program does terminal interaction, make it output a short
# notice like this when it starts in an interactive mode:
#
#     <program>  Copyright (C) <year>  <name of author>
#     This program comes with ABSOLUTELY NO WARRANTY; for details type `show w'.
#     This is free software, and you are welcome to redistribute it
#     under certain conditions; type `show c' for details.
#
# The hypothetical commands `show w' and `show c' should show the appropriate
# parts of the General Public License.  Of course, your program's commands
# might be different; for a GUI interface, you would use an "about box".
#
#   You should also get your employer (if you work as a programmer) or school,
# if any, to sign a "copyright disclaimer" for the program, if necessary.
# For more information on this, and how to apply and follow the GNU GPL, see
# <https://www.gnu.org/licenses/>.
#
#   The GNU General Public License does not permit incorporating your program
# into proprietary programs.  If your program is a subroutine library, you
# may consider it more useful to permit linking proprietary applications with
# the library.  If this is what you want to do, use the GNU Lesser General
# Public License instead of this License.  But first, please read
# <https://www.gnu.org/licenses/why-not-lgpl.html>.
#
#
# Project attribution for Organizer (GPL-3.0-or-later)
# Copyright (C) 2026 Heitor Ramon Ribeiro (bloodf) for his contributions
# https://github.com/bloodf/orca_organizer
#
# Keep the notices required by the license when distributing code, including
# AI-assisted adaptations. Mark changed versions and the dates of changes.
# For independent work inspired by this project, please credit bloodf and
# link to the source above. This request adds no license condition.
ICON_START = 313940
ICON_END = 317620
PANEL_HTML_SHA256 = "acdd9eb26817979a3384de3f71382b25c9d45d05f61927d0fed2390ce9a6bf4c"
PANEL_HTML = (
    "<!doctype html>\n"
    "<html lang=\"en\">\n"
    "<head>\n"
    "<meta charset=\"utf-8\">\n"
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
    "<title>Organizer</title>\n"
    "  <script type=\"module\" crossorigin>var e=(e,t,n)=>()=>{if(n)throw n[0];try{return e&&(t=e(e=0)),t}catch(e){throw n=[e],e}};function wp(e){let t=Object.create(null);for(let n of e.split(`,`))t[n]=1;return e=>e in t}function w_(e){if(x(e)){let t={};for(let n=0;n<e.length;n++){let r=e[n],i=T(r)?dy(r):w_(r);if(i)for(let e in i)t[e]=i[e]}return t}if(T(e)||E(e))return e}function dy(e){let t={};return e.replace(Se,e=>e.startsWith(`/*`)?``:e).split(be).forEach(e=>{if(e){let n=e.split(xe);n.length>1&&(t[n[0].trim()]=n[1].trim())}}),t}function i(e){let t=``;if(T(e))t=e;else if(x(e))for(let n=0;n<e.length;n++){let r=i(e[n]);r&&(t+=r+` `)}else if(E(e))for(let n in e)e[n]&&(t+=n+` `);return t.trim()}function a(e){return!!e||e===``}function o(e,t,n){if(e.length!==t.length)return!1;let r=!0;for(let i=0;r&&i<e.length;i++)r=l(e[i],t[i],n);return r}function s(e,t,n){let r=S(e),i=S(t);if(r||i||(r=ee(e),i=ee(t),r||i))return r&&i?function(e,t,n){if(e.size!==t.size)return!1;let r=Array.from(t),i=new Uint8Array(r.length);for(let t of e){let e=-1;for(let a=0;a<r.length;a++)if(!i[a]&&l(t,r[a],n)){e=a;break}if(e<0)return!1;i[e]=1}return!0}(e,t,n):!1;if(Object.keys(e).length!==Object.keys(t).length)return!1;for(let r in e){let i=b(e,r),a=b(t,r);if(i&&!a||!i&&a||!l(e[r],t[r],n))return!1}return u(e)===u(t)}function c(e,t,n,r){n||=[new Map,new Map];let[i,a]=n;if(i.has(e)||a.has(t))return i.get(e)===t&&a.get(t)===e;i.set(e,t),a.set(t,e);let o=r(e,t,n);return i.delete(e),a.delete(t),o}function l(e,t,n){if(e===t)return!0;let r=C(e),i=C(t);return r||i?r&&i?e.getTime()===t.getTime():!1:(r=te(e),i=te(t),r||i?e===t:(r=x(e),i=x(t),r||i?r&&i?c(e,t,n,o):!1:(r=E(e),i=E(t),r||i?!r||!i?!1:c(e,t,n,s):String(e)===String(t))))}function u(e){return Object.getPrototypeOf(e)===null&&e[Symbol.toPrimitive]==null&&typeof e.toString!=`function`&&typeof e.valueOf!=`function`?ie(e):String(e)}var d,f,p,m,h,g,_,v,y,b,x,S,ee,C,w,T,te,E,ne,re,ie,ae,oe,se,ce,D,le,ue,de,fe,O,k,pe,A,me,he,ge,_e,ve,ye,be,xe,Se,Ce,we,Te,j,Ee,et,tt=e((()=>{d={},f=[],p=()=>{},m=()=>!1,h=e=>e.charCodeAt(0)===111&&e.charCodeAt(1)===110&&(e.charCodeAt(2)>122||e.charCodeAt(2)<97),g=e=>e.startsWith(`onUpdate:`),_=Object.assign,v=(e,t)=>{let n=e.indexOf(t);n>-1&&e.splice(n,1)},y=Object.prototype.hasOwnProperty,b=(e,t)=>y.call(e,t),x=Array.isArray,S=e=>ie(e)===`[object Map]`,ee=e=>ie(e)===`[object Set]`,C=e=>ie(e)===`[object Date]`,w=e=>typeof e==`function`,T=e=>typeof e==`string`,te=e=>typeof e==`symbol`,E=e=>typeof e==`object`&&!!e,ne=e=>(E(e)||w(e))&&w(e.then)&&w(e.catch),re=Object.prototype.toString,ie=e=>re.call(e),ae=e=>ie(e).slice(8,-1),oe=e=>ie(e)===`[object Object]`,se=e=>T(e)&&e!==`NaN`&&e[0]!==`-`&&``+parseInt(e,10)===e,ce=wp(`,key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted`),D=1e4,le=e=>{let t=Object.create(null),n=0;return(r=>{let i=t[r];return i===void 0?(++n>D&&(t=Object.create(null),n=1),t[r]=e(r)):i})},ue=/-\\w/g,de=le(e=>e.replace(ue,e=>e.slice(1).toUpperCase())),fe=/\\B([A-Z])/g,O=le(e=>e.replace(fe,`-$1`).toLowerCase()),k=le(e=>e.charAt(0).toUpperCase()+e.slice(1)),pe=le(e=>e?`on${k(e)}`:``),A=(e,t)=>!Object.is(e,t),me=(e,...t)=>{for(let n=0;n<e.length;n++)e[n](...t)},he=(e,t,n,r=!1)=>{Object.defineProperty(e,t,{configurable:!0,enumerable:!1,writable:r,value:n})},ge=e=>{let t=parseFloat(e);return isNaN(t)?e:t},_e=e=>{let t=T(e)?Number(e):NaN;return isNaN(t)?e:t},ye=()=>ve||=typeof globalThis<`u`?globalThis:typeof self<`u`?self:typeof window<`u`?window:typeof global<`u`?global:{},be=/;(?![^(]*\\))/g,xe=/:([^]+)/,Se=/\"(?:[^\"\\\\]|\\\\[^])*\"|'(?:[^'\\\\]|\\\\[^])*'|\\\\[^]|\\/\\*[^]*?\\*\\//g,Ce=`itemscope,allowfullscreen,disablepictureinpicture,disableremoteplayback,formnovalidate,ismap,nomodule,novalidate,playsinline,readonly`,we=wp(Ce),Ce+``,Te=e=>!!(e&&e.__v_isRef===!0),j=e=>T(e)?e:e==null?``:x(e)||E(e)&&(e.toString===re||!w(e.toString))?Te(e)?j(e.value):JSON.stringify(e,Ee,2):String(e),Ee=(e,t)=>Te(t)?Ee(e,t.value):S(t)?{[`Map(${t.size})`]:[...t.entries()].reduce((e,[t,n],r)=>(e[et(t,r)+` =>`]=n,e),{})}:ee(t)?{[`Set(${t.size})`]:[...t.values()].map(e=>et(e))}:te(t)?et(t):E(t)&&!x(t)&&!oe(t)?String(t):t,et=(e,t=``)=>te(e)?`Symbol(${e.description??t})`:e}));function nt(e){return new Tn(e)}function rt(){return wn}function it(e,t=!1){wn&&(wn.active?wn.cleanups.push(e):e())}function at(e,t=!1){e.flags|=8,t?(e.next=rr,rr=e):(e.next=nr,nr=e)}function ot(){tr++}function st(){if(--tr>0)return;if(rr){let e=rr;for(rr=void 0;e;){let t=e.next;e.next=void 0,e.flags&=-9,e=t}}let e;for(;nr;){let t=nr;for(nr=void 0;t;){let n=t.next;if(t.next=void 0,t.flags&=-9,t.flags&1)try{t.trigger()}catch(t){e||=t}t=n}}if(e)throw e}function ct(e){for(let t=e.deps;t;t=t.nextDep)t.version=-1,t.prevActiveLink=t.dep.activeLink,t.dep.activeLink=t}function lt(e){let t,n=e.depsTail,r=n;for(;r;){let e=r.prevDep;r.version===-1?(r===n&&(n=e),ft(r),pt(r)):t=r,r.dep.activeLink=r.prevActiveLink,r.prevActiveLink=void 0,r=e}e.deps=t,e.depsTail=n}function ut(e){for(let t=e.deps;t;t=t.nextDep)if(t.dep.version!==t.version||t.dep.computed&&(dt(t.dep.computed)||t.dep.version!==t.version))return!0;return!!e._dirty}function dt(e){if(e.flags&4&&!(e.flags&16)||(e.flags&=-17,e.globalVersion===or)||(e.globalVersion=or,!e.isSSR&&e.flags&128&&(!e.deps&&!e._dirty||!ut(e))))return;e.flags|=2;let t=e.dep,n=F,r=ir;F=e,ir=!0;try{ct(e);let n=e.fn(e._value);(t.version===0||A(n,e._value))&&(e.flags|=128,e._value=n,t.version++)}catch(e){throw t.version++,e}finally{F=n,ir=r,lt(e),e.flags&=-3}}function ft(e,t=!1){let{dep:n,prevSub:r,nextSub:i}=e;if(r&&(r.nextSub=i,e.prevSub=void 0),i&&(i.prevSub=r,e.nextSub=void 0),n.subs===e&&(n.subs=r,!r&&n.computed)){n.computed.flags&=-5;for(let e=n.computed.deps;e;e=e.nextDep)ft(e,!0)}!t&&!--n.sc&&n.map&&n.map.delete(n.key)}function pt(e){let{prevDep:t,nextDep:n}=e;t&&(t.nextDep=n,e.prevDep=void 0),n&&(n.prevDep=t,e.nextDep=void 0)}function mt(){ar.push(ir),ir=!1}function ht(){let e=ar.pop();ir=e===void 0||e}function gt(e){let{cleanup:t}=e;if(e.cleanup=void 0,t){let e=F;F=void 0;try{t()}finally{F=e}}}function _t(e){if(e.dep.sc++,e.sub.flags&4){let t=e.dep.computed;if(t&&!e.dep.subs){t.flags|=20;for(let e=t.deps;e;e=e.nextDep)_t(e)}let n=e.dep.subs;n!==e&&(e.prevSub=n,n&&(n.nextSub=e)),e.dep.subs=e}}function vt(e,t,n){if(ir&&F){let t=lr.get(e);t||lr.set(e,t=new Map);let r=t.get(n);r||(t.set(n,r=new cr),r.map=t,r.key=n),r.track()}}function yt(e,t,n,r,i,a){let o=lr.get(e);if(!o){or++;return}let s=e=>{e&&e.trigger()};if(ot(),t===`clear`)o.forEach(s);else{let i=x(e),a=i&&se(n);if(i&&n===`length`){let e=Number(r);o.forEach((t,n)=>{(n===`length`||n===fr||!te(n)&&n>=e)&&s(t)})}else switch((n!==void 0||o.has(void 0))&&s(o.get(n)),a&&s(o.get(fr)),t){case`add`:i?a&&s(o.get(`length`)):(s(o.get(ur)),S(e)&&s(o.get(dr)));break;case`delete`:i||(s(o.get(ur)),S(e)&&s(o.get(dr)));break;case`set`:S(e)&&s(o.get(ur))}}st()}function bt(e){let t=M(e);return t===e||(vt(t,`iterate`,fr),dn(e))?t:un(e)?ln(e)?t.map(e=>si(oi(e))):t.map(si):t.map(oi)}function xt(e){return vt(e=M(e),`iterate`,fr),e}function St(e){return un(e)?ln(e)?pr:si:oi}function Ct(e,t,n){let r=xt(e),i=r[t],a=i.call(r);if(r!==e&&!dn(e)){if(a[Symbol.toStringTag]===`Array Iterator`){let e=Object.create(Object.getPrototypeOf(a));return e.next=()=>wt(a.next(),n),i!==hr[t]&&Object.defineProperties(e,{return:{get(){let e=a.return;return typeof e==`function`?e.bind(a):e}},throw:{get(){let e=a.throw;return typeof e==`function`?e.bind(a):e}}}),e}a._next=a.next,a.next=()=>wt(a._next(),n)}return a}function wt(e,t){return e.done||(e.value=t(e.value)),e}function Tt(e,t,n,r,i,a){let o=xt(e),s=o!==e&&!dn(e),c=o[t];if(c!==hr[t]){let t=c.apply(e,a);return s?oi(t):t}let l=n;if(o!==e){if(s){let t=St(e);l=function(r,i){return n.call(this,t(r),i,e)}}else n.length>2&&(l=function(t,r){return n.call(this,t,r,e)})}let u=c.call(o,l,r);return s&&i?i(u):u}function Et(e,t,n,r){let i=xt(e),a=i!==e&&!dn(e),o=n,s=!1;if(i!==e){if(a){let t=St(e);s=r.length===0,o=function(r,i,a){return s&&(s=!1,r=t(r)),n.call(this,r,t(i),a,e)}}else n.length>3&&(o=function(t,r,i){return n.call(this,t,r,i,e)})}let c=i[t](o,...r);return s?St(e)(c):c}function en(e,t,n){let r=M(e);vt(r,`iterate`,fr);let i=r[t](...n);return(i===-1||i===!1)&&fn(n[0])?(n[0]=M(n[0]),r[t](...n)):i}function tn(e,t,n=[]){mt(),ot();let r=M(e)[t].apply(e,n);return st(),ht(),r}function nn(e){te(e)||(e=String(e));let t=M(this);return vt(t,`has`,e),t.hasOwnProperty(e)}function rn(e){return function(...t){return e===`delete`?!1:e===`clear`?void 0:this}}function an(e,t){let n=function(e,t){let n={get(n){let r=this.__v_raw,i=M(r),a=M(n);e||(A(n,a)&&vt(i,`get`,n),vt(i,`get`,a));let{has:o}=Tr(i),s=t?wr:e?si:oi;if(o.call(i,n))return s(r.get(n));if(o.call(i,a))return s(r.get(a));r!==i&&r.get(n)},get size(){let t=this.__v_raw;return!e&&vt(M(t),`iterate`,ur),t.size},has(t){let n=this.__v_raw,r=M(n),i=M(t);return e||(A(t,i)&&vt(r,`has`,t),vt(r,`has`,i)),t===i?n.has(t):n.has(t)||n.has(i)},forEach(n,r){let i=this,a=i.__v_raw,o=M(a),s=t?wr:e?si:oi;return!e&&vt(o,`iterate`,ur),a.forEach((e,t)=>n.call(r,s(e),s(t),i))}};return _(n,e?{add:rn(`add`),set:rn(`set`),delete:rn(`delete`),clear:rn(`clear`)}:{add(e){let n=M(this),r=Tr(n),i=M(e),a=!t&&!dn(e)&&!un(e)?i:e;return r.has.call(n,a)||A(e,a)&&r.has.call(n,e)||A(i,a)&&r.has.call(n,i)||(n.add(a),yt(n,`add`,a,a)),this},set(e,n){t||dn(n)||un(n)||(n=M(n));let r=M(this),{has:i,get:a}=Tr(r),o=i.call(r,e);o||=(e=M(e),i.call(r,e));let s=a.call(r,e);return r.set(e,n),o?A(n,s)&&yt(r,`set`,e,n,s):yt(r,`add`,e,n),this},delete(e){let t=M(this),{has:n,get:r}=Tr(t),i=n.call(t,e);i||=(e=M(e),n.call(t,e));let a=r?r.call(t,e):void 0,o=t.delete(e);return i&&yt(t,`delete`,e,void 0,a),o},clear(){let e=M(this),t=e.size!==0,n=e.clear();return t&&yt(e,`clear`,void 0,void 0,void 0),n}}),[`keys`,`values`,`entries`,Symbol.iterator].forEach(r=>{n[r]=function(e,t,n){return function(...r){let i=this.__v_raw,a=M(i),o=S(a),s=e===`entries`||e===Symbol.iterator&&o,c=e===`keys`&&o,l=i[e](...r),u=n?wr:t?si:oi;return!t&&vt(a,`iterate`,c?dr:ur),_(Object.create(l),{next(){let{value:e,done:t}=l.next();return t?{value:e,done:t}:{value:s?[u(e[0]),u(e[1])]:u(e),done:t}}})}}(r,e,t)}),n}(e,t);return(r,i,a)=>i===`__v_isReactive`?!e:i===`__v_isReadonly`?e:i===`__v_isShallow`?t:i===`__v_raw`?r:Reflect.get(b(n,i)&&i in r?n:r,i,a)}function on(e){return un(e)?e:cn(e,!1,xr,Er,ni)}function sn(e){return cn(e,!0,Sr,ti,ii)}function cn(e,t,n,r,i){if(!E(e)||e.__v_raw&&!(t&&e.__v_isReactive)||e.__v_skip||!Object.isExtensible(e))return e;let a=i.get(e);if(a)return a;let o=function(e){switch(e){case`Object`:case`Array`:return 1;case`Map`:case`Set`:case`WeakMap`:case`WeakSet`:return 2;default:return 0}}(ae(e));if(o===0)return e;let s=new Proxy(e,o===2?r:n);return i.set(e,s),s}function ln(e){return un(e)?ln(e.__v_raw):!!(e&&e.__v_isReactive)}function un(e){return!!(e&&e.__v_isReadonly)}function dn(e){return!!(e&&e.__v_isShallow)}function fn(e){return e?!!e.__v_raw:!1}function M(e){let t=e&&e.__v_raw;return t?M(t):e}function pn(e){return e?e.__v_isRef===!0:!1}function N(e){return hn(e,!1)}function mn(e){return hn(e,!0)}function hn(e,t){return pn(e)?e:new ci(e,t)}function P(e){return pn(e)?e.value:e}function gn(e){return w(e)?e():P(e)}function _n(e){return ln(e)?e:new Proxy(e,li)}function vn(e){let t=x(e)?Array(e.length):{};for(let n in e)t[n]=yn(e,n);return t}function yn(e,t,n){return new di(e,t,n)}function bn(e,t,n=!1){let r,i;return w(e)?r=e:(r=e.get,i=e.set),new fi(r,i,n)}function xn(e,t=!1,n=hi){if(n){let t=mi.get(n);t||mi.set(n,t=[]),t.push(e)}}function Sn(e,t,n=d){let{immediate:r,deep:i,once:a,scheduler:o,augmentJob:s,call:c,onStop:l}=n,u=e=>i?e:dn(e)||i===!1||i===0?Cn(e,1):Cn(e),f,m,h,g,_=!1,y=!1;if(pn(e)?(m=()=>e.value,_=dn(e)):ln(e)?(m=()=>u(e),_=!0):x(e)?(y=!0,_=e.some(e=>ln(e)||dn(e)),m=()=>e.map(e=>{if(pn(e))return e.value;if(ln(e))return u(e);if(w(e))return c?c(e,2):e()})):m=w(e)?t?c?()=>c(e,2):e:()=>{if(h){mt();try{h()}finally{ht()}}let t=hi;hi=f;try{return c?c(e,3,[g]):e(g)}finally{hi=t}}:p,t&&i){let e=m,t=i===!0?1/0:i;m=()=>Cn(e(),y?t+1:t)}let b=rt(),S=()=>{f.stop(),b&&b.active&&v(b.effects,f)},ee=!1;if(a&&t){let e=t;t=(...t)=>{ee=!0;try{return e(...t)}finally{S()}}}let C=y?Array(e.length).fill(pi):pi,T=e=>{if(!ee&&f.flags&1&&(f.dirty||e)){if(t){let n=f.run();if(e||i||_||(y?n.some((e,t)=>A(e,C[t])):A(n,C))){let e=hi;mt();try{h&&h(),hi=f;let e=[n,C===pi?void 0:y&&C[0]===pi?[]:C,g];C=n,c?c(t,3,e):t(...e)}finally{hi=e,ht()}}}else f.run()}};return s&&s(T),f=new er(m),f.scheduler=o?()=>o(T,!1):T,g=e=>xn(e,!1,f),h=f.onStop=()=>{let e=mi.get(f);if(e){if(c)c(e,4);else for(let t of e)t();mi.delete(f)}},l&&(f.onStop=()=>{h(),l()}),t?r?T(!0):C=f.run():o?o(T.bind(null,!0),!0):f.run(),S.pause=f.pause.bind(f),S.resume=f.resume.bind(f),S.stop=S,S}function Cn(e,t=1/0,n){if(t<=0||!E(e)||e.__v_skip||((n||=new Map).get(e)||0)>=t)return e;if(n.set(e,t),t--,pn(e))Cn(e.value,t,n);else if(x(e)){if(ln(e)&&!un(e)&&!dn(e)){let r=M(e);vt(r,`iterate`,fr);for(let e=0;e<r.length;e++){let i=r[e];Cn(pn(i)?i:oi(i),t,n)}}else for(let r=0;r<e.length;r++)Cn(e[r],t,n)}else if(ee(e)||S(e))e.forEach(e=>{Cn(e,t,n)});else if(oe(e)){for(let r in e)Cn(e[r],t,n);let r=M(e);for(let i of Object.getOwnPropertySymbols(r))Object.prototype.propertyIsEnumerable.call(r,i)&&Cn(e[i],t,n)}return e}var wn,Tn,F,En,er,tr,nr,rr,ir,ar,or,sr,cr,lr,ur,dr,fr,pr,mr,hr,gr,_r,vr,yr,br,xr,Sr,Cr,wr,Tr,Er,ei,ti,ni,ri,ii,ai,oi,si,ci,li,ui,di,fi,pi,mi,hi,gi=e((()=>{tt(),Tn=class{constructor(e=!1){this.detached=e,this._active=!0,this._on=0,this.effects=[],this.cleanups=[],this._isPaused=!1,this._warnOnRun=!0,this.__v_skip=!0,!e&&wn&&(wn.active?(this.parent=wn,this.index=(wn.scopes||(wn.scopes=[])).push(this)-1):(this._active=!1,this._warnOnRun=!1))}get active(){return this._active}pause(){if(this._active){this._isPaused=!0;let e,t;if(this.scopes){let n=this.scopes.slice();for(e=0,t=n.length;e<t;e++)n[e].pause()}for(e=0,t=this.effects.length;e<t;e++)this.effects[e].pause()}}resume(){if(this._active&&this._isPaused){this._isPaused=!1;let e,t;if(this.scopes){let n=this.scopes.slice();for(e=0,t=n.length;e<t;e++)n[e].resume()}let n=this.effects.slice();for(e=0,t=n.length;e<t;e++)n[e].resume()}}run(e){if(this._active){let t=wn;try{return wn=this,e()}finally{wn=t}}}on(){++this._on===1&&(this.prevScope=wn,wn=this)}off(){if(this._on>0&&--this._on===0){if(wn===this)wn=this.prevScope;else{let e=wn;for(;e;){if(e.prevScope===this){e.prevScope=this.prevScope;break}e=e.prevScope}}this.prevScope=void 0}}stop(e){if(this._active){this._active=!1;let t,n;for(t=0,n=this.effects.length;t<n;t++)this.effects[t].stop();for(this.effects.length=0,t=0,n=this.cleanups.length;t<n;t++)this.cleanups[t]();if(this.cleanups.length=0,this.scopes){let e=this.scopes.slice();for(t=0,n=e.length;t<n;t++)e[t].stop(!0);this.scopes.length=0}if(!this.detached&&this.parent&&!e){let e=this.parent.scopes.pop();e&&e!==this&&(this.parent.scopes[this.index]=e,e.index=this.index)}this.parent=void 0}}},En=new WeakSet,er=class{constructor(e){this.fn=e,this.deps=void 0,this.depsTail=void 0,this.flags=5,this.next=void 0,this.cleanup=void 0,this.scheduler=void 0,wn&&(wn.active?wn.effects.push(this):this.flags&=-2)}pause(){this.flags|=64}resume(){this.flags&64&&(this.flags&=-65,En.has(this)&&(En.delete(this),this.trigger()))}notify(){this.flags&2&&!(this.flags&32)||this.flags&8||at(this)}run(){if(!(this.flags&1))return this.fn();this.flags|=2,gt(this),ct(this);let e=F,t=ir;F=this,ir=!0;try{return this.fn()}finally{lt(this),F=e,ir=t,this.flags&=-3}}stop(){if(this.flags&1){for(let e=this.deps;e;e=e.nextDep)ft(e);this.deps=this.depsTail=void 0,gt(this),this.onStop&&this.onStop(),this.flags&=-2}}trigger(){this.flags&64?En.add(this):this.scheduler?this.scheduler():this.runIfDirty()}runIfDirty(){ut(this)&&this.run()}get dirty(){return ut(this)}},tr=0,ir=!0,ar=[],or=0,sr=class{constructor(e,t){this.sub=e,this.dep=t,this.version=t.version,this.nextDep=this.prevDep=this.nextSub=this.prevSub=this.prevActiveLink=void 0}},cr=class{constructor(e){this.computed=e,this.version=0,this.activeLink=void 0,this.subs=void 0,this.map=void 0,this.key=void 0,this.sc=0,this.__v_skip=!0}track(e){if(!F||!ir||F===this.computed)return;let t=this.activeLink;if(t===void 0||t.sub!==F)t=this.activeLink=new sr(F,this),F.deps?(t.prevDep=F.depsTail,F.depsTail.nextDep=t,F.depsTail=t):F.deps=F.depsTail=t,_t(t);else if(t.version===-1&&(t.version=this.version,t.nextDep)){let e=t.nextDep;e.prevDep=t.prevDep,t.prevDep&&(t.prevDep.nextDep=e),t.prevDep=F.depsTail,t.nextDep=void 0,F.depsTail.nextDep=t,F.depsTail=t,F.deps===t&&(F.deps=e)}return t}trigger(e){this.version++,or++,this.notify(e)}notify(e){ot();try{for(let e=this.subs;e;e=e.prevSub)e.sub.notify()&&e.sub.dep.notify()}finally{st()}}},lr=new WeakMap,ur=Symbol(``),dr=Symbol(``),fr=Symbol(``),pr=e=>si(oi(e)),mr={__proto__:null,[Symbol.iterator](){return Ct(this,Symbol.iterator,St(this))},concat(...e){return bt(this).concat(...e.map(e=>x(e)?bt(e):e))},entries(){let e=St(this);return Ct(this,`entries`,t=>(t[1]=e(t[1]),t))},every(e,t){return Tt(this,`every`,e,t,void 0,arguments)},filter(e,t){return Tt(this,`filter`,e,t,e=>e.map(St(this)),arguments)},find(e,t){return Tt(this,`find`,e,t,e=>St(this)(e),arguments)},findIndex(e,t){return Tt(this,`findIndex`,e,t,void 0,arguments)},findLast(e,t){return Tt(this,`findLast`,e,t,e=>St(this)(e),arguments)},findLastIndex(e,t){return Tt(this,`findLastIndex`,e,t,void 0,arguments)},forEach(e,t){return Tt(this,`forEach`,e,t,void 0,arguments)},includes(...e){return en(this,`includes`,e)},indexOf(...e){return en(this,`indexOf`,e)},join(e){return bt(this).join(e)},lastIndexOf(...e){return en(this,`lastIndexOf`,e)},map(e,t){return Tt(this,`map`,e,t,void 0,arguments)},pop(){return tn(this,`pop`)},push(...e){return tn(this,`push`,e)},reduce(e,...t){return Et(this,`reduce`,e,t)},reduceRight(e,...t){return Et(this,`reduceRight`,e,t)},shift(){return tn(this,`shift`)},some(e,t){return Tt(this,`some`,e,t,void 0,arguments)},splice(...e){return tn(this,`splice`,e)},toReversed(){return bt(this).toReversed()},toSorted(e){return bt(this).toSorted(e)},toSpliced(...e){return bt(this).toSpliced(...e)},unshift(...e){return tn(this,`unshift`,e)},values(){return Ct(this,`values`,St(this))}},hr=Array.prototype,gr=wp(`__proto__,__v_isRef,__isVue`),_r=new Set(Object.getOwnPropertyNames(Symbol).filter(e=>e!==`arguments`&&e!==`caller`).map(e=>Symbol[e]).filter(te)),vr=class{constructor(e=!1,t=!1){this._isReadonly=e,this._isShallow=t}get(e,t,n){if(t===`__v_skip`)return e.__v_skip;let r=this._isReadonly,i=this._isShallow;if(t===`__v_isReactive`)return!r;if(t===`__v_isReadonly`)return r;if(t===`__v_isShallow`)return i;if(t===`__v_raw`)return n===(r?i?ai:ii:i?ri:ni).get(e)||Object.getPrototypeOf(e)===Object.getPrototypeOf(n)?e:void 0;let a=x(e);if(!r){let e;if(a&&(e=mr[t]))return e;if(t===`hasOwnProperty`)return nn}let o=Reflect.get(e,t,pn(e)?e:n);if((te(t)?_r.has(t):gr(t))||(r||vt(e,`get`,t),i))return o;if(pn(o)){let e=a&&se(t)?o:o.value;return r&&E(e)?sn(e):e}return E(o)?r?sn(o):on(o):o}},yr=class extends vr{constructor(e=!1){super(!1,e)}set(e,t,n,r){let i=e[t],a=x(e)&&se(t);if(!this._isShallow){let e=un(i);if(!dn(n)&&!un(n)&&(i=M(i),n=M(n)),!a&&pn(i)&&!pn(n))return e||(i.value=n),!0}let o=a?Number(t)<e.length:b(e,t),s=Reflect.set(e,t,n,pn(e)?e:r);return e===M(r)&&s&&(o?A(n,i)&&yt(e,`set`,t,n,i):yt(e,`add`,t,n)),s}deleteProperty(e,t){let n=b(e,t),r=e[t],i=Reflect.deleteProperty(e,t);return i&&n&&yt(e,`delete`,t,void 0,r),i}has(e,t){let n=Reflect.has(e,t);return te(t)&&_r.has(t)||vt(e,`has`,t),n}ownKeys(e){return vt(e,`iterate`,x(e)?`length`:ur),Reflect.ownKeys(e)}},br=class extends vr{constructor(e=!1){super(!0,e)}set(e,t){return!0}deleteProperty(e,t){return!0}},xr=new yr,Sr=new br,Cr=new yr(!0),wr=e=>e,Tr=e=>Reflect.getPrototypeOf(e),Er={get:an(!1,!1)},ei={get:an(!1,!0)},ti={get:an(!0,!1)},ni=new WeakMap,ri=new WeakMap,ii=new WeakMap,ai=new WeakMap,oi=e=>E(e)?on(e):e,si=e=>E(e)?sn(e):e,ci=class{constructor(e,t){this.dep=new cr,this.__v_isRef=!0,this.__v_isShallow=!1,this._rawValue=t?e:M(e),this._value=t?e:oi(e),this.__v_isShallow=t}get value(){return this.dep.track(),this._value}set value(e){let t=this._rawValue,n=this.__v_isShallow||dn(e)||un(e);e=n?e:M(e),A(e,t)&&(this._rawValue=e,this._value=n?e:oi(e),this.dep.trigger())}},li={get:(e,t,n)=>t===`__v_raw`?e:P(Reflect.get(e,t,n)),set:(e,t,n,r)=>{let i=e[t];return pn(i)&&!pn(n)?(i.value=n,!0):Reflect.set(e,t,n,r)}},ui=class{constructor(e){this.__v_isRef=!0,this._value=void 0;let t=this.dep=new cr,{get:n,set:r}=e(t.track.bind(t),t.trigger.bind(t));this._get=n,this._set=r}get value(){return this._value=this._get()}set value(e){this._set(e)}},di=class{constructor(e,t,n){this._object=e,this._defaultValue=n,this.__v_isRef=!0,this._value=void 0,this._key=te(t)?t:String(t),this._raw=M(e);let r=!0,i=e;if(!x(e)||te(this._key)||!se(this._key))do r=!fn(i)||dn(i);while(r&&(i=i.__v_raw));this._shallow=r}get value(){let e=this._object[this._key];return this._shallow&&(e=P(e)),this._value=e===void 0?this._defaultValue:e}set value(e){if(this._shallow&&pn(this._raw[this._key])){let t=this._object[this._key];if(pn(t)){t.value=e;return}}this._object[this._key]=e}get dep(){return function(e,t){let n=lr.get(e);return n&&n.get(t)}(this._raw,this._key)}},fi=class{constructor(e,t,n){this.fn=e,this.setter=t,this._value=void 0,this.dep=new cr(this),this.__v_isRef=!0,this.deps=void 0,this.depsTail=void 0,this.flags=16,this.globalVersion=or-1,this.next=void 0,this.effect=this,this.__v_isReadonly=!t,this.isSSR=n}notify(){if(this.flags|=16,!(this.flags&8)&&F!==this)return at(this,!0),!0}get value(){let e=this.dep.track();return dt(this),e&&(e.version=this.dep.version),this._value}set value(e){this.setter&&this.setter(e)}},pi={},mi=new WeakMap,hi=void 0}));function _i(e,t,n,r){try{return r?e(...r):e()}catch(e){yi(e,t,n)}}function vi(e,t,n,r){if(w(e)){let i=_i(e,t,n,r);return i&&ne(i)&&i.catch(e=>{yi(e,t,n,void 0,!0)}),i}if(x(e)){let i=[];for(let a=0;a<e.length;a++)i.push(vi(e[a],t,n,r));return i}}function yi(e,t,n,r=!0,i=!1){let a=t?t.vnode:null,{errorHandler:o,throwUnhandledErrorInProduction:s}=t&&t.appContext.config||d;if(t){let r=t.parent,a=t.proxy,s=`https://vuejs.org/error-reference/#runtime-${n}`;for(;r;){let t=r.ec;if(t&&!r.isUnmounted&&(!i||r.scope.active)){for(let n=0;n<t.length;n++)if(t[n](e,a,s)===!1)return}r=r.parent}if(o){mt(),_i(o,null,10,[e,a,s]),ht();return}}bi(e,n,a,r,s)}function bi(e,t,n,r=!0,i=!1){if(i)throw e;console.error(e)}function xi(e){let t=nc||tc;return e?t.then(this?e.bind(this):e):t}function Si(e){if(!(e.flags&1)){let t=ic(e),n=Cs[Cs.length-1];!n||!(e.flags&2)&&t>=ic(n)?Cs.push(e):Cs.splice(function(e){let t=ws+1,n=Cs.length;for(;t<n;){let r=t+n>>>1,i=Cs[r],a=ic(i);a<e||a===e&&i.flags&2?t=r+1:n=r}return t}(t),0,e),e.flags|=1,Ci()}}function Ci(){nc||=tc.then(Ei)}function wi(e,t,n,r=ws+1){for(;r<Cs.length;r++){let n=Cs[r];if(n&&n.flags&2){if(e&&n.id!==e.uid||t!==void 0&&!(n.id>=t))continue;Cs.splice(r,1),r=e?r-1:ws,n.flags&4&&(n.flags&=-2),n(),n.flags&4||(n.flags&=-2)}}}function Ti(e,t,n=0){if(Ts.length){let e=Ts,r=0;if(t){e=[];for(let i=0;i<Ts.length;i++){let a=Ts[i];(a.i===void 0?t.has(a):!a.i||a.i.uid<n)?Ts[r++]=a:e.push(a)}}let i=[...new Set(e)].sort((e,t)=>ic(e)-ic(t));if(Ts.length=r,Es){for(let e=0;e<i.length;e++)Es.push(i[e]);return}for(Es=i,ec=0;ec<Es.length;ec++){let e=Es[ec];e.flags&4&&(e.flags&=-2),e.flags&8||e(),e.flags&=-2}Es=null,ec=0}}function Ei(e){try{for(ws=0;ws<Cs.length;ws++){let e=Cs[ws];e&&!(e.flags&8)&&(e.flags&4&&(e.flags&=-2),_i(e,e.i,e.i?15:14),e.flags&4||(e.flags&=-2))}}finally{for(;ws<Cs.length;ws++){let e=Cs[ws];e&&(e.flags&=-2)}ws=-1,Cs.length=0,Ti(e),nc=null,(Cs.length||Ts.length)&&Ei(e)}}function ea(e){let t=ac;return ac=e,oc=e&&e.type.__scopeId||null,t}function I(e,t=ac,n){if(!t||e._n)return e;let r=(...n)=>{r._d&&rs(-1);let i=ea(t),a=ou.length,o;try{o=e(...n)}finally{for(let e=ou.length;e>a;e--)ns();ea(i),r._d&&rs(1)}return o};return r._n=!0,r._c=!0,r._d=!0,r}function ta(e,t){if(ac===null)return e;let n=bs(ac),r=e.dirs||=[];for(let e=0;e<t.length;e++){let i=t[e],a=i[0],o=i[1],s=i[2],c=i[3]===void 0?d:i[3];a&&(w(a)&&(a={mounted:a,updated:a}),a.deep&&Cn(o),r.push({dir:a,instance:n,value:o,oldValue:void 0,arg:s,modifiers:c}))}return e}function na(e,t,n,r){let i=e;if(r===`beforeMount`)e._mount=e;else if(r===`beforeUpdate`){let n=t&&t._mount;n&&(n._latest=e,e._mount=n)}else if(r===`mounted`){let t=e._latest;e._mount=e._latest=void 0,t&&(i=t,t._mount=void 0)}let a=i.dirs,o=t&&t.dirs;for(let s=0;s<a.length;s++){let c=a[s];o?c.oldValue=o[s].value:r===`mounted`&&c.oldValue!==void 0&&(c=_({},c,{oldValue:void 0}));let l=c.dir[r];l&&(mt(),vi(l,n,8,[e.el,c,i,t]),ht())}}function ra(e,t){if(pu){let n=pu.provides,r=pu.parent&&pu.parent.provides;r===n&&(n=pu.provides=Object.create(r)),n[e]=t}}function ia(e,t,n=!1){let r=mu();if(r||fl){let i=fl?fl._context.provides:r?r.parent==null||r.ce?r.vnode.appContext&&r.vnode.appContext.provides:r.parent.provides:void 0;if(i&&e in i)return i[e];if(arguments.length>1)return n&&w(t)?t.call(r&&r.proxy):t}}function aa(e,t){return oa(e,null,t)}function L(e,t,n){return oa(e,t,n)}function oa(e,t,n=d){let{immediate:r,deep:i,flush:a,once:o}=n,s=_({},n),c=t&&r||!t&&a!==`post`,l;if(yu){if(a===`sync`){let e=cc();l=e.__watcherHandles||=[]}else if(!c){let e=()=>{};return e.stop=p,e.resume=p,e.pause=p,e}}let u=pu,f;if(u&&rt()!==u.scope){if(u.scope.active){let e=u.scope.run(()=>new Tn);e.run(()=>it(()=>Promise.resolve().then(()=>{u=null,f&&(f.i=null)}))),s.onStop=()=>e.stop()}else u=null}s.call=(e,t,n)=>vi(e,u,t,n);let m=!1;a===`post`?s.scheduler=e=>{e.i=u,eu(e,u&&u.suspense)}:a!==`sync`&&(m=!0,s.scheduler=(e,t)=>{t?e():Si(e)}),s.augmentJob=e=>{f=e,t&&(e.flags|=4),m&&(e.flags|=2,u&&(e.id=u.uid,e.i=u))};let h=Sn(e,t,s);return yu&&(l?l.push(h):c&&h()),h}function sa(e,t,n,{o:{insert:r},m:i},a=2){a===0&&(e.targetStart&&r(e.targetStart,t,n),r(e.targetAnchor,t,n),n=e.targetAnchor);let{el:o,anchor:s,shapeFlag:c,children:l,props:u}=e,d=a===2;if(d&&r(o,t,n),!lc.has(e)&&(!d||fc(u))&&c&16)for(let e=0;e<l.length;e++)i(l[e],t,n,2);d&&r(s,t,n)}function ca(e,t,n,r,i,a,{o:{nextSibling:o,parentNode:s,querySelector:c,insert:l,createText:u}},d){function f(e,n){let r=n;for(;r;){if(r&&r.nodeType===8){if(r.data===`teleport start anchor`)t.targetStart=r;else if(r.data===`teleport anchor`){t.targetAnchor=r,e._lpa=t.targetAnchor&&o(t.targetAnchor);break}}r=o(r)}}function p(e,t){t.anchor=d(o(e),t,s(e),n,r,i,a)}let m=t.target=gc(t.props,c),h=fc(t.props);if(m){let c=m._lpa||m.firstChild;if(t.shapeFlag&16){if(h)f(m,c),p(e,t),t.targetAnchor||ua(m,t,u,l,s(e)===m?e:null);else{t.anchor=o(e),f(m,c);let s=!!t.targetAnchor;s||ua(m,t,u,l),d(s?c&&o(c):null,t,m,n,r,i,a,t.targetAnchor)}}la(t,h)}else h&&t.shapeFlag&16&&(p(e,t),t.targetStart=e,t.targetAnchor=o(e));return t.anchor&&o(t.anchor)}function la(e,t){let n=e.ctx;n&&n.ut&&(t?n.ut(e.el,e.anchor):n.ut(e.targetStart,e.targetAnchor))}function ua(e,t,n,r,i=null){let a=t.targetStart=n(``),o=t.targetAnchor=n(``);return a[uc]=o,e&&(r(a,e,i),r(o,e,i)),o}function da(e,t,n,r){let{appear:i,mode:a,persisted:o=!1,onBeforeEnter:s,onEnter:c,onAfterEnter:l,onEnterCancelled:u,onBeforeLeave:d,onLeave:f,onAfterLeave:p,onLeaveCancelled:m,onBeforeAppear:h,onAppear:g,onAfterAppear:_,onAppearCancelled:v}=t,y=String(e.key),b=function(e,t){let{leavingVNodes:n}=e,r=n.get(t.type);return r||(r=Object.create(null),n.set(t.type,r)),r}(n,e),S=(e,t)=>{e&&vi(e,r,9,t)},ee=(e,t)=>{let n=t[1];S(e,t),x(e)?e.every(e=>e.length<=1)&&n():e.length<=1&&n()},C={mode:a,persisted:o,beforeEnter(t){let r=s;if(!n.isMounted){if(i)r=h||s;else return}t[vc]&&t[vc](!0);let a=b[y];if(a&&os(e,a)){let e=a.el[vc];if(!e){let t=ha(a);e=t&&t.el[vc]}e&&e()}S(r,[t])},enter(e){if(e[vc]){C.delayedLeave&&C.delayedLeave();return}let t=c,r=l,a=u;if(!n.isMounted){if(i)t=g||c,r=_||l,a=v||u;else return}let o=!1;e[yc]=t=>{o||(o=!0,S(t?a:r,[e]),C.delayedLeave&&C.delayedLeave(),e[yc]=void 0)};let s=e[yc].bind(null,!1);t?ee(t,[e,s]):s()},leave(t,r){let i=String(e.key);if(t[yc]&&t[yc](!0),n.isUnmounting)return r();S(d,[t]);let a=!1;t[vc]=n=>{a||(a=!0,r(),S(n?m:p,[t]),t[vc]=void 0,b[i]===e&&delete b[i])};let o=t[vc].bind(null,!1);b[i]=e,f?ee(f,[t,o]):o()},clone(e){let i=da(e,t,n,r);return i.afterLeave=()=>{C.afterLeave&&C.afterLeave()},i.delayLeave=(e,t,n)=>{C.delayLeave?C.delayLeave(e,t,n):n()},i.delayedLeave=()=>{C.delayedLeave&&C.delayedLeave()},i}};return C}function fa(e){if(!wc(e))return dc(e.type)&&e.children?function(e){let t=e[0];if(e.length>1){for(let n of e)if(n.type!==iu){t=n;break}}return t}(e.children):e;if(e.component)return e.component.subTree;let{shapeFlag:t,children:n}=e;if(n){if(t&16)return n[0];if(t&32&&w(n.default))return n.default()}}function pa(e,t){if(e.shapeFlag&6&&e.component){e.transition=t;let n=e.component.subTree;pa(dc(n.type)&&fa(n)||n,t)}else if(e.shapeFlag&128){let n=e.suspense;if(n){let e=n.isHydrating?n.pendingBranch:n.activeBranch;e&&pa(e,t.clone(e))}else e.ssContent.transition=t.clone(e.ssContent),e.ssFallback.transition=t.clone(e.ssFallback)}else if(e.transition=t,e.type===K&&x(e.children)){let n=po(e.children,!1);n&&pa(n,t)}}function ma(e,t=!1,n){let r=[],i=0;for(let a=0;a<e.length;a++){let o=e[a],s=n==null?o.key:String(n)+String(o.key==null?a:o.key);o.type===K?(o.patchFlag&128&&i++,r=r.concat(ma(o.children,t,s))):(t||o.type!==iu)&&r.push(s==null?o:ls(o,{key:s}))}if(i>1)for(let e=0;e<r.length;e++)r[e].patchFlag=-2;return r}function ha(e){if(e.component)return ha(e.component.subTree);if(e.type===K){let t=x(e.children)&&po(e.children,!1);return t?ha(t):void 0}if(e.type!==iu)return e}function R(e,t){return w(e)?_({name:e.name},t,{setup:e}):e}function ga(){let e=mu();return e?(e.appContext.config.idPrefix||`v`)+`-`+e.ids[0]+e.ids[1]++:``}function _a(e,t){let n;return!!((n=Object.getOwnPropertyDescriptor(e,t))&&!n.configurable)}function va(e,t,n,r,i=!1){if(x(e)){e.forEach((e,a)=>va(e,t&&(x(t)?t[a]:t),n,r,i));return}if(Cc(r)&&!i){r.shapeFlag&512&&r.type.__asyncResolved&&r.component.subTree.component&&va(e,t,n,r.component.subTree);return}let a=r.shapeFlag&4?bs(r.component):r.el,o=i?null:a,{i:s,r:c}=e,l=t&&t.r,u=s.refs===d?s.refs={}:s.refs,f=s.setupState,p=M(f),h=f===d?m:e=>!_a(u,e)&&b(p,e),g=(e,t)=>!(t&&_a(u,t));if(l!=null&&l!==c&&(ya(t),T(l)?(u[l]=null,h(l)&&(f[l]=null)):pn(l)&&(g(l,t.k)&&(l.value=null),t.k&&(u[t.k]=null))),w(c))_i(c,s,12,[o,u]);else{let t=T(c),r=pn(c);if(t||r){let s=()=>{if(e.f){let n=t?h(c)?f[c]:u[c]:g(c)||!e.k?c.value:u[e.k];if(i)x(n)&&v(n,a);else if(x(n))n.includes(a)||n.push(a);else if(t)u[c]=[a],h(c)&&(f[c]=u[c]);else{let t=[a];g(c,e.k)&&(c.value=t),e.k&&(u[e.k]=t)}}else t?(u[c]=o,h(c)&&(f[c]=o)):r&&(g(c,e.k)&&(c.value=o),e.k&&(u[e.k]=o))};if(o){let t=()=>{s(),Sc.delete(e)};t.id=-1,Sc.set(e,t),eu(t,n)}else ya(e),s()}}}function ya(e){let t=Sc.get(e);t&&(t.flags|=8,Sc.delete(e))}function ba(e,t,n=pu){let r=e.__wdc||=()=>{let t=n;for(;t;){if(t.isDeactivated)return;t=t.parent}return e()};if(Sa(t,r,n),n){let e=n.parent;for(;e&&e.parent;)wc(e.parent.vnode)&&xa(r,t,n,e),e=e.parent}}function xa(e,t,n,r){let i=Sa(t,e,r,!0),a=Sa(`um`,()=>v(r[t],i),n);a.flags=16}function Sa(e,t,n=pu,r=!1){if(n){let i=n[e]||(n[e]=[]),a=t.__weh||=(...r)=>{mt();let i=_u(n),a=vi(t,n,e,r);return i(),ht(),a};return r?i.unshift(a):i.push(a),a}}function Ca(e){return T(e)?wa(al,e,!1)||e:e||ol}function wa(e,t,n=!0,r=!1){let i=ac||pu;if(i){let n=i.type;if(e===al){let e=xs(n,!1);if(e&&(e===t||e===de(t)||e===k(de(t))))return n}let a=Ta(i[e]||n[e],t)||Ta(i.appContext[e],t);return!a&&r?n:a}}function Ta(e,t){return e&&(e[t]||e[de(t)]||e[k(de(t))])}function Ea(e,t,n,r){let i,a=n&&n[r],o=x(e);if(o||T(e)){let n=o&&ln(e),r=!1,s=!1;n&&(r=!dn(e),s=un(e),e=xt(e)),i=Array(e.length);for(let n=0,o=e.length;n<o;n++)i[n]=t(r?s?si(oi(e[n])):oi(e[n]):e[n],n,void 0,a&&a[n])}else if(typeof e==`number`){if(!Number.isInteger(e)||e<0)i=[];else{i=Array(e);for(let n=0;n<e;n++)i[n]=t(n+1,n,void 0,a&&a[n])}}else if(E(e)){if(e[Symbol.iterator])i=Array.from(e,(e,n)=>t(e,n,void 0,a&&a[n]));else{let n=Object.keys(e);i=Array(n.length);for(let r=0,o=n.length;r<o;r++){let o=n[r];i[r]=t(e[o],o,r,a&&a[r])}}}else i=[];return n&&(n[r]=i),i}function eo(e,t){for(let n=0;n<t.length;n++){let r=t[n];if(x(r))for(let t=0;t<r.length;t++)e[r[t].name]=r[t].fn;else r&&(e[r.name]=r.key?(...e)=>{let t=r.fn(...e);return t&&(t.key=r.key),t}:r.fn)}return e}function z(e,t,n,r,i,a){if(n??={},ac.ce||ac.parent&&Cc(ac.parent)&&ac.parent.ce){let e=a!=null&&n.key==null?_({},n,{key:a}):n,i=Object.keys(e).length>0;return t!==\"default\"&&(e.name=t),B(),H(K,null,[q(`slot`,e,r&&r())],i?-2:64)}let o=e[t];o&&o._c&&(o._d=!1);let s=ou.length,c;B();try{let i=o&&to(o(n)),s=n.key||a||i&&i.key;c=H(K,{key:(s&&!te(s)?s:`_${t}`)+(!i&&r?`_fb`:``)},i||(r?r():[]),i&&e._===1?64:-2)}catch(e){for(let e=ou.length;e>s;e--)ns();throw e}finally{o&&o._c&&(o._d=!0)}return!i&&c.scopeId&&(c.slotScopeIds=[c.scopeId+`-s`]),c}function to(e){return e.some(e=>!as(e)||!(e.type===iu||e.type===K&&!to(e.children)))?e:null}function no(){return io(`useSlots`).slots}function ro(){return io(`useAttrs`).attrs}function io(e){let t=mu();return t.setupContext||=ys(t)}function ao(e){return x(e)?e.reduce((e,t)=>(e[t]=null,e),{}):e}function oo(){return{app:null,config:{isNativeTag:m,performance:!1,globalProperties:{},optionMergeStrategies:{},errorHandler:void 0,warnHandler:void 0,compilerOptions:{}},mixins:[],components:{},directives:{},provides:Object.create(null),optionsCache:new WeakMap,propsCache:new WeakMap,emitsCache:new WeakMap}}function so(e,t,n=d){let r=mu(),i=de(t),a=O(t),o=pl(e,i),s=function(e){return new ui(e)}((o,s)=>{let c,l=d,u;return function(e,t){return oa(e,null,{flush:`sync`})}(()=>{let t=e[i];A(c,t)&&(c=t,s())}),{get(){return o(),n.get?n.get(c):c},set(e){let o=n.set?n.set(e):e;if(!A(o,c)&&!(l!==d&&A(e,l)))return;let f=r.vnode.props,p=!!(f&&(t in f||i in f||a in f)&&(`onUpdate:${t}`in f||`onUpdate:${i}`in f||`onUpdate:${a}`in f));p||(c=e,s()),r.emit(`update:${t}`,o),A(e,l)&&(A(e,o)&&!A(o,u)||p&&l!==d&&!A(o,c))&&s(),l=e,u=o}}});return s[Symbol.iterator]=()=>{let e=0;return{next(){return e<2?{value:e++?o||d:s,done:!1}:{done:!0}}}},s}function co(e,t,...n){if(e.isUnmounted)return;let r=e.vnode.props||d,i=n,a=t.startsWith(`update:`),o=a&&pl(r,t.slice(7));o&&(o.trim&&(i=n.map(e=>T(e)?e.trim():e)),o.number&&(i=i.map(ge)));let s,c=r[s=pe(t)]||r[s=pe(de(t))];!c&&a&&(c=r[s=pe(O(t))]),c&&vi(c,e,6,i);let l=r[s+`Once`];if(l){if(!e.emitted)e.emitted={};else if(e.emitted[s])return;e.emitted[s]=!0,vi(l,e,6,i)}}function lo(e,t,n=!1){let r=t.emitsCache,i=r.get(e);if(i!==void 0)return i;let a=e.emits,o={};return a?(x(a)?a.forEach(e=>o[e]=null):_(o,a),E(e)&&r.set(e,o),o):(E(e)&&r.set(e,null),null)}function uo(e,t){return!e||!h(t)?!1:(t=t.slice(2),t=t===`Once`?t:t.replace(/Once$/,``),b(e,t[0].toLowerCase()+t.slice(1))||b(e,O(t))||b(e,t))}function fo(e){let{type:t,vnode:n,proxy:r,withProxy:i,propsOptions:[a],slots:o,attrs:s,emit:c,render:l,renderCache:u,props:d,data:f,setupState:p,ctx:m,inheritAttrs:h}=e,_=ea(e),v,y;try{if(n.shapeFlag&4){let e=i||r;v=us(l.call(e,e,u,d,p,f,m)),y=s}else{let e=t;v=us(e.length>1?e(d,{attrs:s,slots:o,emit:c}):e(d,null)),y=t.props?s:ml(s)}}catch(t){ou.length=0,yi(t,e,1),v=q(iu)}let b=v;if(y&&h!==!1){let e=Object.keys(y),{shapeFlag:t}=b;e.length&&t&7&&(a&&e.some(g)&&(y=hl(y,a)),b=ls(b,y,!1,!0))}return n.dirs&&(b=ls(b,null,!1,!0),b.dirs=b.dirs?b.dirs.concat(n.dirs):n.dirs),n.transition&&pa(dc(b.type)&&fa(b)||b,n.transition),v=b,ea(_),v}function po(e,t=!0){let n;for(let t=0;t<e.length;t++){let r=e[t];if(as(r)){if(r.type!==iu||r.children===`v-if`){if(n)return;n=r}}else return}return n}function mo(e,t,n){let r=Object.keys(t);if(r.length!==Object.keys(e).length)return!0;for(let i=0;i<r.length;i++){let a=r[i];if(!b(e,a)||ho(t,e,a)&&!uo(n,a))return!0}return!1}function ho(e,t,n){let r=e[n],i=t[n];return n===`style`&&E(r)&&E(i)?!l(r,i):r!==i}function go({vnode:e,parent:t,suspense:n},r){for(;t;){let n=t.subTree;if(n.suspense&&n.suspense.activeBranch===e&&(n.suspense.vnode.el=n.el=r,e=n),n===e)(e=t.vnode).el=r,t=t.parent;else break}n&&n.activeBranch===e&&(n.vnode.el=r)}function _o(e,t,n,r=!1){let i={},a=_l();e.propsDefaults=Object.create(null),vo(e,t,i,a);for(let t in e.propsOptions[0])t in i||(i[t]=void 0);e.props=n?r?i:function(e){return cn(e,!1,Cr,ei,ri)}(i):e.type.props?i:a,e.attrs=a}function vo(e,t,n,r){let[i,a]=e.propsOptions,o=!1,s;if(t)for(let c in t){if(ce(c))continue;let l=t[c],u;i&&b(i,u=de(c))?!a||!a.includes(u)?n[u]=l:(s||={})[u]=l:uo(e.emitsOptions,c)||c in r&&l===r[c]||(r[c]=l,o=!0)}if(a){let t=M(n),r=s||d;for(let o=0;o<a.length;o++){let s=a[o];n[s]=yo(i,t,s,r[s],e,!b(r,s))}}return o}function yo(e,t,n,r,i,a){let o=e[n];if(o!=null){let e=b(o,`default`);if(e&&r===void 0){let e=o.default;if(o.type!==Function&&!o.skipFactory&&w(e)){let{propsDefaults:a}=i;if(n in a)r=a[n];else{let o=_u(i);r=a[n]=e.call(null,t),o()}}else r=e;i.ce&&i.ce._setProp(n,r)}o[0]&&(a&&!e?r=!1:o[1]&&(r===``||r===O(n))&&(r=!0))}return r}function bo(e,t,n=!1){let r=t.propsCache,i=r.get(e);if(i)return i;let a=e.props,o={},s=[];if(!a)return E(e)&&r.set(e,f),f;if(x(a))for(let e=0;e<a.length;e++){let t=de(a[e]);xo(t)&&(o[t]=d)}else if(a)for(let e in a){let t=de(e);if(xo(t)){let n=a[e],r=o[t]=x(n)||w(n)?{type:n}:_({},n),i=r.type,c=!1,l=!0;if(x(i))for(let e=0;e<i.length;++e){let t=i[e],n=w(t)&&t.name;if(n===`Boolean`){c=!0;break}n===`String`&&(l=!1)}else c=w(i)&&i.name===`Boolean`;r[0]=c,r[1]=l,(c||b(r,`default`))&&s.push(t)}}let c=[o,s];return E(e)&&r.set(e,c),c}function xo(e){return e[0]!==`$`&&!ce(e)}function So({type:e,props:t},n){return n===`svg`&&e===`foreignObject`||n===`mathml`&&e===`annotation-xml`&&t&&t.encoding&&t.encoding.includes(`html`)?void 0:n}function Co({effect:e,job:t},n){n?(e.flags|=32,t.flags|=4):(e.flags&=-33,t.flags&=-5)}function wo(e,t,n=!1){let r=e.children,i=t.children;if(x(r)&&x(i))for(let e=0;e<r.length;e++){let t=r[e],a=i[e];a.shapeFlag&1&&!a.dynamicChildren&&((a.patchFlag<=0||a.patchFlag===32)&&(a=i[e]=ds(i[e]),a.el=t.el),!n&&a.patchFlag!==-2&&wo(t,a)),a.type===ru&&(a.patchFlag===-1&&(a=i[e]=ds(a)),a.el=t.el),a.type===au&&(a=i[e]=ds(a),a.el=t.el,a.anchor=t.anchor),a.type===iu&&!a.el&&(a.el=t.el)}}function To(e){let t=e.subTree.component;if(t)return t.asyncDep&&!t.asyncResolved?t:To(t)}function Eo(e){if(e)for(let t=0;t<e.length;t++)e[t].flags|=8}function es(e){if(e.placeholder)return e.placeholder;let t=e.component;if(t)return es(t.subTree);let n=e.suspense;return n&&n.activeBranch?es(n.activeBranch):null}function ts(e,t){t&&t.pendingBranch?x(e)?t.effects.push(...e):t.effects.push(e):function(e){if(!x(e))Es&&e.id===-1?Es.splice(ec+1,0,e):e.flags&1||(Ts.push(e),e.flags|=1);else for(let t=0;t<e.length;t++)Ts.push(e[t]);Ci()}(e)}function B(e=!1){ou.push(su=e?null:[])}function ns(){ou.pop(),su=ou[ou.length-1]||null}function rs(e,t=!1){cu+=e,e<0&&su&&t&&(su.hasOnce=!0)}function is(e){return e.dynamicChildren=cu>0?su||f:null,ns(),cu>0&&su&&su.push(e),e}function V(e,t,n,r,i,a){return is(U(e,t,n,r,i,a,!0))}function H(e,t,n,r,i){return is(q(e,t,n,r,i,!0))}function as(e){return e?e.__v_isVNode===!0:!1}function os(e,t){return e.type===t.type&&e.key===t.key}function U(e,t=null,n=null,r=0,i=null,a=e===K?0:1,o=!1,s=!1){let c={__v_isVNode:!0,__v_skip:!0,type:e,props:t,key:t&&lu(t),ref:t&&uu(t),scopeId:oc,slotScopeIds:null,children:n,component:null,suspense:null,ssContent:null,ssFallback:null,dirs:null,transition:null,el:null,anchor:null,target:null,targetStart:null,targetAnchor:null,staticCount:0,shapeFlag:a,patchFlag:r,dynamicProps:i,dynamicChildren:null,appContext:null,ctx:ac};return s?(fs(c,n),a&128&&e.normalize(c)):n&&(c.shapeFlag|=T(n)?8:16),cu>0&&!o&&su&&(c.patchFlag>0||a&6)&&c.patchFlag!==32&&su.push(c),c}function ss(e,t=null,n=null,r=0,a=null,o=!1){var s;if(e&&e!==ol||(e=iu),as(e)){let r=ls(e,t,!0);if(n&&fs(r,n),cu>0&&!o&&su){let t=r.shapeFlag&6?su.indexOf(e):-1;t>-1?su[t]=r:su.push(r)}return r.patchFlag=-2,r}if(s=e,w(s)&&`__vccOpts`in s&&(e=e.__vccOpts),t){t=cs(t);let{class:e,style:n}=t;e&&!T(e)&&(t.class=i(e)),E(n)&&(fn(n)&&!x(n)&&(n=_({},n)),t.style=w_(n))}let c=T(e)?1:tu(e)?128:dc(e)?64:E(e)?4:w(e)?2:0;return U(e,t,n,r,a,c,o,!0)}function cs(e){return e?fn(e)?_({},e):vl(e)?_({},e[Su]||e):e:null}function ls(e,t,n=!1,r=!1){let{props:i,ref:a,patchFlag:o,children:s,transition:c}=e,l=t?ps(i||{},t):i,u={__v_isVNode:!0,__v_skip:!0,type:e.type,props:l,key:l&&lu(l),ref:t&&t.ref?n&&a?x(a)?a.concat(uu(t)):[a,uu(t)]:uu(t):a,scopeId:e.scopeId,slotScopeIds:e.slotScopeIds,children:s,target:e.target,targetStart:e.targetStart,targetAnchor:e.targetAnchor,staticCount:e.staticCount,shapeFlag:e.shapeFlag,patchFlag:t&&e.type!==K?o===-1?16:o|16:o,dynamicProps:e.dynamicProps,dynamicChildren:e.dynamicChildren,appContext:e.appContext,dirs:e.dirs,transition:c,component:e.component,suspense:e.suspense,ssContent:e.ssContent&&ls(e.ssContent),ssFallback:e.ssFallback&&ls(e.ssFallback),placeholder:e.placeholder,el:e.el,anchor:e.anchor,ctx:e.ctx,ce:e.ce,cacheIndex:e.cacheIndex};return c&&r&&pa(u,c.clone(u)),u}function W(e=` `,t=0){return q(ru,null,e,t)}function G(e=``,t=!1){return t?(B(),H(iu,null,e)):q(iu,null,e)}function us(e){return e==null||typeof e==`boolean`?q(iu):x(e)?q(K,null,e.slice()):as(e)?ds(e):q(ru,null,String(e))}function ds(e){return e.el===null&&e.patchFlag!==-1||e.memo?e:ls(e)}function fs(e,t){let n=0,{shapeFlag:r}=e;if(t==null)t=null;else if(x(t))n=16;else if(typeof t==`object`){if(r&65){let n=t.default;n&&(n._c&&(n._d=!1),fs(e,n()),n._c&&(n._d=!0));return}{n=32;let r=t._;!r&&!vl(t)?t._ctx=ac:r===3&&ac&&(ac.slots._===1?t._=1:(t._=2,e.patchFlag|=1024))}}else if(w(t)){if(r&65){fs(e,{default:t});return}t={default:t,_ctx:ac},n=32}else t=String(t),r&64?(n=16,t=[W(t)]):n=8;e.children=t,e.shapeFlag|=n}function ps(...e){let t={};for(let n=0;n<e.length;n++){let r=e[n];for(let e in r)if(e===`class`)t.class!==r.class&&(t.class=i([t.class,r.class]));else if(e===`style`)t.style=w_([t.style,r.style]);else if(h(e)){let n=t[e],i=r[e];i&&n!==i&&!(x(n)&&n.includes(i))?t[e]=n?[].concat(n,i):i:i==null&&n==null&&!g(e)&&(t[e]=i)}else e!==``&&(t[e]=r[e])}return t}function ms(e,t,n,r=null){vi(e,t,7,[n,r])}function hs(e){return e.vnode.shapeFlag&4}function gs(e,t=!1,n=!1){t&&gu(t);let{props:r,children:i}=e.vnode,a=hs(e);_o(e,r,a,t),Tl(e,i,n||t);let o=a?function(e,t){let n=e.type;e.accessCache=Object.create(null),e.proxy=new Proxy(e.ctx,ul);let{setup:r}=n;if(r){mt();let n=e.setupContext=r.length>1?ys(e):null,i=_u(e),a=_i(r,e,0,[e.props,n]),o=ne(a);if(ht(),i(),(o||e.sp)&&!Cc(e)&&function(e){e.ids=[e.ids[0]+e.ids[2]+++`-`,0,0]}(e),o){if(a.then(vu,vu),t)return a.then(n=>{gu(!0);try{_s(e,n,t)}finally{gu(!1)}}).catch(t=>{yi(t,e,0,void 0,!0),e.ssrRender=(e,t)=>t(`\\x3C!---->`)});e.asyncDep=a}else _s(e,a,t)}else vs(e,t)}(e,t):void 0;return t&&gu(!1),o}function _s(e,t,n){w(t)?e.type.__ssrInlineRender?e.ssrRender=t:e.render=t:E(t)&&(e.setupState=_n(t)),vs(e,n)}function vs(e,t,n){let r=e.type;if(!e.render){if(!t&&bu&&!r.render){let t=r.template||!1;if(t){let{isCustomElement:n,compilerOptions:i}=e.appContext.config,{delimiters:a,compilerOptions:o}=r;r.render=bu(t,_(_({isCustomElement:n,delimiters:a},i),o))}}e.render=r.render||p,xu&&xu(e)}}function ys(e){return{attrs:new Proxy(e.attrs,Cu),slots:e.slots,emit:e.emit,expose:t=>{e.exposed=t||{}}}}function bs(e){var t;return e.exposed?e.exposeProxy||=new Proxy(_n((t=e.exposed,!b(t,`__v_skip`)&&Object.isExtensible(t)&&he(t,`__v_skip`,!0),t)),{get(t,n){if(n in t)return t[n];if(n in cl)return cl[n](e)},has(e,t){return t in e||t in cl}}):e.proxy}function xs(e,t=!0){return w(e)?e.displayName||e.name:e.name||t&&e.__name}function Ss(e,t,n){try{rs(-1);let r=arguments.length;return r===2?E(t)&&!x(t)?as(t)?q(e,null,[t]):q(e,t):q(e,null,t):(r>3?n=Array.prototype.slice.call(arguments,2):r===3&&as(n)&&(n=[n]),q(e,t,n))}finally{rs(1)}}var Cs,ws,Ts,Es,ec,tc,nc,rc,ic,ac,oc,sc,cc,lc,uc,dc,fc,pc,mc,hc,gc,_c,vc,yc,bc,xc,Sc,Cc,wc,Tc,Ec,el,tl,nl,rl,il,al,ol,sl,cl,ll,ul,dl,fl,pl,ml,hl,gl,_l,vl,yl,bl,xl,Sl,Cl,wl,Tl,El,eu,tu,nu,K,ru,iu,au,ou,su,cu,lu,uu,q,du,fu,pu,mu,hu,gu,_u,vu,yu,bu,xu,Su,Cu,J,wu,Tu=e((()=>{gi(),tt(),Cs=[],ws=-1,Ts=[],Es=null,ec=0,tc=Promise.resolve(),nc=null,rc=!1,ic=e=>e.id==null?e.flags&2?-1:1/0:e.id,oc=ac=null,sc=Symbol.for(`v-scx`),cc=()=>ia(sc),lc=new WeakMap,uc=Symbol(`_vte`),dc=e=>e.__isTeleport,fc=e=>e&&(e.disabled||e.disabled===``),pc=e=>e&&(e.defer||e.defer===``),mc=e=>typeof SVGElement<`u`&&e instanceof SVGElement,hc=e=>typeof MathMLElement==`function`&&e instanceof MathMLElement,gc=(e,t)=>{let n=e&&e.to;return T(n)?t?t(n):null:n},_c={name:`Teleport`,__isTeleport:!0,process(e,t,n,r,i,a,o,s,c,l){let{mc:u,pc:d,pbc:f,o:{insert:p,querySelector:m,createText:h,createComment:g,parentNode:_}}=l,v=fc(t.props),{dynamicChildren:y}=t,b=(e,t,n)=>{e.shapeFlag&16&&u(e.children,t,n,i,a,o,s,c)},x=(e=t)=>{let n=fc(e.props),r=e.target=gc(e.props,m),a=ua(r,e,h,p);r&&(o!==`svg`&&mc(r)?o=`svg`:o!==`mathml`&&hc(r)&&(o=`mathml`),i&&i.isCE&&(i.ce._teleportTargets||(i.ce._teleportTargets=new Set)).add(r),n||(b(e,r,a),la(e,!1)))},S=e=>{let t=()=>{if(lc.get(e)===t){if(lc.delete(e),fc(e.props)){let t=_(e.el)||n;b(e,t,e.anchor),la(e,!0)}x(e)}};lc.set(e,t),eu(t,a)};if(e==null){let e=t.el=h(``),i=t.anchor=h(``);if(p(e,n,r),p(i,n,r),pc(t.props)||a&&a.pendingBranch){S(t);return}v&&(b(t,n,i),la(t,!0)),x()}else{t.el=e.el;let r=t.anchor=e.anchor,u=lc.get(e);if(u){u.flags|=8,lc.delete(e),S(t);return}t.targetStart=e.targetStart;let p=t.target=e.target,h=t.targetAnchor=e.targetAnchor,g=fc(e.props),_=g?n:p,b=g?r:h;if(o===`svg`||mc(p)?o=`svg`:(o===`mathml`||hc(p))&&(o=`mathml`),y?(f(e.dynamicChildren,y,_,i,a,o,s),wo(e,t,!0)):c||d(e,t,_,b,i,a,o,s,!1),v)g?t.props&&e.props&&t.props.to!==e.props.to&&(t.props.to=e.props.to):sa(t,n,r,l,1);else if((t.props&&t.props.to)!==(e.props&&e.props.to)){let e=gc(t.props,m);e&&(t.target=e,sa(t,e,null,l,0))}else g&&sa(t,p,h,l,1);la(t,v)}},remove(e,t,n,{um:r,o:{remove:i}},a){let{shapeFlag:o,children:s,anchor:c,targetStart:l,targetAnchor:u,target:d,props:f}=e,p=fc(f),m=a||!p,h=lc.get(e);if(h&&(h.flags|=8,lc.delete(e)),d&&(i(l),i(u)),a&&i(c),!h&&(p||d)&&o&16)for(let e=0;e<s.length;e++){let i=s[e];r(i,t,n,m,!!i.dynamicChildren)}},move:sa,hydrate:ca},vc=Symbol(`_leaveCb`),yc=Symbol(`_enterCb`),bc=[Function,Array],xc={mode:String,appear:Boolean,persisted:Boolean,onBeforeEnter:bc,onEnter:bc,onAfterEnter:bc,onEnterCancelled:bc,onBeforeLeave:bc,onLeave:bc,onAfterLeave:bc,onLeaveCancelled:bc,onBeforeAppear:bc,onAppear:bc,onAfterAppear:bc,onAppearCancelled:bc},Sc=new WeakMap,ye().requestIdleCallback,ye().cancelIdleCallback,Cc=e=>!!e.type.__asyncLoader,wc=e=>e.type.__isKeepAlive,Tc=e=>(t,n=pu)=>{yu&&e!==`sp`||Sa(e,(...e)=>t(...e),n)},Ec=Tc(`bm`),el=Tc(`m`),tl=Tc(`bu`),nl=Tc(`u`),rl=Tc(`bum`),il=Tc(`um`),Tc(`sp`),Tc(`rtg`),Tc(`rtc`),al=`components`,ol=Symbol.for(`v-ndc`),sl=e=>e?hs(e)?bs(e):sl(e.parent):null,cl=_(Object.create(null),{$:e=>e,$el:e=>e.vnode.el,$data:e=>e.data,$props:e=>e.props,$attrs:e=>e.attrs,$slots:e=>e.slots,$refs:e=>e.refs,$parent:e=>sl(e.parent),$root:e=>sl(e.root),$host:e=>e.ce,$emit:e=>e.emit,$options:e=>e.type,$forceUpdate:e=>e.f||=()=>{Si(e.update)},$nextTick:e=>e.n||=xi.bind(e.proxy),$watch:e=>p}),ll=(e,t)=>e!==d&&!e.__isScriptSetup&&b(e,t),ul={get({_:e},t){if(t===`__v_skip`)return!0;let{ctx:n,setupState:r,data:i,props:a,accessCache:o,type:s,appContext:c}=e;if(t[0]!==`$`){let e=o[t];if(e!==void 0)switch(e){case 1:return r[t];case 2:return i[t];case 4:return n[t];case 3:return a[t]}else if(ll(r,t))return o[t]=1,r[t];else if(b(a,t))return o[t]=3,a[t];else if(n!==d&&b(n,t))return o[t]=4,n[t];else o[t]=0}let l=cl[t],u,f;if(l)return t===`$attrs`&&vt(e.attrs,`get`,``),l(e);if((u=s.__cssModules)&&(u=u[t]))return u;if(n!==d&&b(n,t))return o[t]=4,n[t];if(f=c.config.globalProperties,b(f,t))return f[t]},set({_:e},t,n){let{data:r,setupState:i,ctx:a}=e;return ll(i,t)?(i[t]=n,!0):b(e.props,t)||t[0]===`$`&&t.slice(1)in e?!1:(a[t]=n,!0)},has({_:{data:e,setupState:t,accessCache:n,ctx:r,appContext:i,props:a,type:o}},s){let c;return!!(n[s]||ll(t,s)||b(a,s)||b(r,s)||b(cl,s)||b(i.config.globalProperties,s)||(c=o.__cssModules)&&c[s])},defineProperty(e,t,n){return n.get==null?b(n,`value`)&&this.set(e,t,n.value,null):e._.accessCache[t]=0,Reflect.defineProperty(e,t,n)}},dl=0,fl=null,pl=(e,t)=>t===`modelValue`||t===`model-value`?e.modelModifiers:e[`${t}Modifiers`]||e[`${de(t)}Modifiers`]||e[`${O(t)}Modifiers`],ml=e=>{let t;for(let n in e)(n===`class`||n===`style`||h(n))&&((t||={})[n]=e[n]);return t},hl=(e,t)=>{let n={};for(let r in e)g(r)&&r.slice(9)in t||(n[r]=e[r]);return n},gl={},_l=()=>Object.create(gl),vl=e=>Object.getPrototypeOf(e)===gl,yl=e=>e===`_`||e===`_ctx`||e===`$stable`,bl=e=>x(e)?e.map(us):[us(e)],xl=(e,t,n)=>{if(t._n)return t;let r=I((...e)=>bl(t(...e)),n);return r._c=!1,r},Sl=(e,t,n)=>{let r=e._ctx;for(let n in e){if(yl(n))continue;let i=e[n];if(w(i))t[n]=xl(n,i,r);else if(i!=null){let e=bl(i);t[n]=()=>e}}},Cl=(e,t)=>{let n=bl(t);e.slots.default=()=>n},wl=(e,t,n)=>{for(let r in t)(n||!yl(r))&&(e[r]=t[r])},Tl=(e,t,n)=>{let r=e.slots=_l();if(e.vnode.shapeFlag&32){let e=t._;e?(wl(r,t,n),n&&he(r,`_`,e,!0)):Sl(t,r)}else t&&Cl(e,t)},El=(e,t,n)=>{let{vnode:r,slots:i}=e,a=!0,o=d;if(r.shapeFlag&32){let e=t._;e?n&&e===1?a=!1:wl(i,t,n):(a=!t.$stable,Sl(t,i)),o=t}else t&&(Cl(e,t),o={default:1});if(a)for(let e in i)!yl(e)&&o[e]==null&&delete i[e]},eu=ts,tu=e=>e.__isSuspense,nu=Symbol(`_deferredEnter`),K=Symbol.for(`v-fgt`),ru=Symbol.for(`v-txt`),iu=Symbol.for(`v-cmt`),au=Symbol.for(`v-stc`),ou=[],su=null,cu=1,lu=({key:e})=>e??null,uu=({ref:e,ref_key:t,ref_for:n})=>(typeof e==`number`&&(e=``+e),e==null?null:T(e)||pn(e)||w(e)?{i:ac,r:e,k:t,f:!!n}:e),q=ss,du=oo(),fu=0,pu=null,mu=()=>pu||ac;{let e=ye(),t=(t,n)=>{let r;return(r=e[t])||(r=e[t]=[]),r.push(n),e=>{r.length>1?r.forEach(t=>t(e)):r[0](e)}};hu=t(`__VUE_INSTANCE_SETTERS__`,e=>pu=e),gu=t(`__VUE_SSR_SETTERS__`,e=>yu=e)}_u=e=>{let t=pu;return hu(e),e.scope.on(),()=>{e.scope.off(),hu(t)}},vu=()=>{pu&&pu.scope.off(),hu(null)},yu=!1,Su=Symbol(),Cu={get(e,t){return vt(e,`get`,``),t===Su?e:e[t]}},J=(e,t)=>bn(e,t,yu),wu=`3.5.48`}));function Eu(e){return _e(e)}function ed(e,t){t.split(/\\s+/).forEach(t=>t&&e.classList.add(t)),(e[af]||(e[af]=new Set)).add(t)}function td(e,t){t.split(/\\s+/).forEach(t=>t&&e.classList.remove(t));let n=e[af];n&&(n.delete(t),n.size||(e[af]=void 0))}function nd(e){requestAnimationFrame(()=>{requestAnimationFrame(e)})}function rd(e,t,n,r){let i=e._endId=++uf,a=()=>{i===e._endId&&r()};if(n!=null)return setTimeout(a,n);let{type:o,timeout:s,propCount:c}=id(e,t);if(!o)return r();let l=o+`end`,u=0,d=()=>{e.removeEventListener(l,f),a()},f=t=>{t.target===e&&++u>=c&&d()};setTimeout(()=>{u<c&&d()},s+1),e.addEventListener(l,f)}function id(e,t){let n=window.getComputedStyle(e),r=e=>(n[e]||``).split(`, `),i=r(`${nf}Delay`),a=r(`${nf}Duration`),o=ad(i,a),s=r(`${rf}Delay`),c=r(`${rf}Duration`),l=ad(s,c),u=null,d=0,f=0;t===nf?o>0&&(u=nf,d=o,f=a.length):t===rf?l>0&&(u=rf,d=l,f=c.length):(d=Math.max(o,l),u=d>0?o>l?nf:rf:null,f=u?u===nf?a.length:c.length:0);let p=u===nf&&/\\b(?:transform|all)(?:,|$)/.test(r(`${nf}Property`).toString());return{type:u,timeout:d,propCount:f,hasTransform:p}}function ad(e,t){for(;e.length<t.length;)e=e.concat(e);return Math.max(...t.map((t,n)=>od(t)+od(e[n])))}function od(e){return e===`auto`?0:Number(e.slice(0,-1).replace(`,`,`.`))*1e3}function sd(e){return(e?e.ownerDocument:document).body.offsetHeight}function cd(e,t){e.style.display=t?e[df]:`none`,e[ff]=!t}function ld(e,{props:t}){let n=e.style.display,r=t&&t.style;return n===`none`&&r&&(ud(mf||=document.createElement(`div`),null,r),n=mf.style.display,mf.style.cssText=``),n===`none`?``:n}function ud(e,t,n){let r=e.style,i=T(n),a=!1;if(n&&!i){if(t){if(T(t))for(let e of t.split(`;`)){let t=e.slice(0,e.indexOf(`:`)).trim();n[t]??dd(r,t,``)}else for(let e in t)n[e]??dd(r,e,``)}for(let i in n){i===`display`&&(a=!0);let o=n[i];o==null?dd(r,i,``):fd(e,i,!T(t)&&t?t[i]:void 0,o)||dd(r,i,o)}}else if(i){if(t!==n){let e=r[hf];e&&(n+=`;`+e),r.cssText=n,a=gf.test(n)}}else t&&e.removeAttribute(`style`);df in e&&(i&&t===n||(e[df]=a?r.display:``),e[ff]&&(r.display=`none`))}function dd(e,t,n){if(x(n))n.forEach(n=>dd(e,t,n));else if(n??=``,t.startsWith(`--`))_f.test(n)?e.setProperty(t,n.replace(_f,``),`important`):e.setProperty(t,n);else{let r=function(e,t){let n=yf[t];if(n)return n;let r=de(t);if(r!==`filter`&&r in e)return yf[t]=r;r=k(r);for(let n=0;n<vf.length;n++){let i=vf[n]+r;if(i in e)return yf[t]=i}return t}(e,t);_f.test(n)?e.setProperty(O(r),n.replace(_f,``),`important`):e[r]=n}}function fd(e,t,n,r){return e.tagName===`TEXTAREA`&&(t===`width`||t===`height`)&&T(r)&&n===r}function pd(e,t,n,r,i,o=we(t)){r&&t.startsWith(`xlink:`)?n==null?e.removeAttributeNS(bf,t.slice(6,t.length)):e.setAttributeNS(bf,t,n):n==null||o&&!a(n)?e.removeAttribute(t):e.setAttribute(t,o?``:te(n)?String(n):n)}function md(e,t,n,r,i){if(t===`innerHTML`||t===`textContent`){n!=null&&(e[t]=t===`innerHTML`?Cd(n):n);return}let o=e.tagName;if(t===`value`&&o!==`PROGRESS`&&!o.includes(`-`)){let r=o===`OPTION`?e.getAttribute(`value`)||``:e.value,i=n==null?e.type===`checkbox`?`on`:``:String(n);r===i&&`_value`in e||(e.value=i),n??e.removeAttribute(t),e._value=n;return}let s=!1;if(n===``||n==null){let r=typeof e[t];r===`boolean`?n=a(n):n==null&&r===`string`?(n=``,s=!0):r===`number`&&(n=0,s=!0)}try{e[t]=n}catch{}s&&e.removeAttribute(i||t)}function hd(e,t,n,r,i=null){let a=e[xf]||(e[xf]={}),o=a[t];if(r&&o)o.value=r;else{let[n,s]=function(e){let t,n;for(;(n=e.match(Sf))&&!Cf.test(e);)t||={},e=e.slice(0,e.length-n[1].length),t[n[1].toLowerCase()]=!0;return[e[2]===`:`?e.slice(3):O(e.slice(2)),t]}(t);r?function(e,t,n,r){e.addEventListener(t,n,r)}(e,n,a[t]=function(e,t){let n=e=>{if(!e._vts)e._vts=Date.now();else if(e._vts<=n.attached)return;let r=n.value;if(x(r)){let n=e.stopImmediatePropagation;e.stopImmediatePropagation=()=>{n.call(e),e._stopped=!0};let i=r.slice(),a=[e];for(let n=0;n<i.length&&!e._stopped;n++){let e=i[n];e&&vi(e,t,5,a)}}else vi(r,t,5,[e])};return n.value=e,n.attached=Ef(),n}(r,i),s):o&&(function(e,t,n,r){e.removeEventListener(t,n,r)}(e,n,o,s),a[t]=void 0)}}function gd(e){let t=e.el;t[ip]&&t[ip](),t[ap]&&t[ap]()}function _d(e){return e.moveClass||`${e.name||`v`}-move`}function vd(e){let t=np.get(e),n=rp.get(e),r=t.left-n.left,i=t.top-n.top;if(r||i){let t=e.el,n=t.style,a=t.getBoundingClientRect(),o=1,s=1;return t.offsetWidth&&(o=a.width/t.offsetWidth),t.offsetHeight&&(s=a.height/t.offsetHeight),Number.isFinite(o)&&o!==0||(o=1),Number.isFinite(s)&&s!==0||(s=1),Math.abs(o-1)<.01&&(o=1),Math.abs(s-1)<.01&&(s=1),n.transform=n.webkitTransform=`translate(${r/o}px,${i/s}px)`,n.transitionDuration=`0s`,e}}function yd(e,t){let n=e.getBoundingClientRect();return{left:n.left-(t?t.left:0),top:n.top-(t?t.top:0)}}function bd(e,t){let n=e.nodeType===1?e:e.parentNode;for(;t&&t.parentNode!==n;)t=t.parentNode;if(t&&t.nodeType===1)return t}var xd,Sd,Cd,wd,Td,Ed,ef,tf,nf,rf,af,of,sf,cf,lf,uf,df,ff,pf,mf,hf,gf,_f,vf,yf,bf,xf,Sf,Cf,wf,Tf,Ef,ep,tp,np,rp,ip,ap,op,sp,cp,lp,up,dp,fp,pp,mp,hp,gp,_p=e((()=>{if(Tu(),Tu(),tt(),xd=void 0,Sd=typeof window<`u`&&window.trustedTypes)try{xd=Sd.createPolicy(`vue`,{createHTML:e=>e})}catch{}Cd=xd?e=>xd.createHTML(e):e=>e,wd=`http://www.w3.org/2000/svg`,Td=`http://www.w3.org/1998/Math/MathML`,Ed=typeof document<`u`?document:null,ef=Ed&&Ed.createElement(`template`),tf={insert:(e,t,n)=>{t.insertBefore(e,n||null)},remove:e=>{let t=e.parentNode;t&&t.removeChild(e)},createElement:(e,t,n,r)=>{let i=t===`svg`?Ed.createElementNS(wd,e):t===`mathml`?Ed.createElementNS(Td,e):n?Ed.createElement(e,{is:n}):Ed.createElement(e);return e===`select`&&r&&r.multiple!=null&&i.setAttribute(`multiple`,r.multiple),i},createText:e=>Ed.createTextNode(e),createComment:e=>Ed.createComment(e),setText:(e,t)=>{e.nodeValue=t},setElementText:(e,t)=>{e.textContent=t},parentNode:e=>e.parentNode,nextSibling:e=>e.nextSibling,querySelector:e=>Ed.querySelector(e),setScopeId(e,t){e.setAttribute(t,``)},insertStaticContent(e,t,n,r,i,a){let o=n?n.previousSibling:t.lastChild;if(i&&(i===a||i.nextSibling))for(;t.insertBefore(i.cloneNode(!0),n),i!==a&&(i=i.nextSibling););else{ef.innerHTML=Cd(r===`svg`?`<svg>${e}</svg>`:r===`mathml`?`<math>${e}</math>`:e);let i=ef.content;if(r===`svg`||r===`mathml`){let e=i.firstChild;for(;e.firstChild;)i.appendChild(e.firstChild);i.removeChild(e)}t.insertBefore(i,n)}return[o?o.nextSibling:t.firstChild,n?n.previousSibling:t.lastChild]}},nf=`transition`,rf=`animation`,af=Symbol(`_vtc`),of={name:String,type:String,css:{type:Boolean,default:!0},duration:[String,Number,Object],enterFromClass:String,enterActiveClass:String,enterToClass:String,appearFromClass:String,appearActiveClass:String,appearToClass:String,leaveFromClass:String,leaveActiveClass:String,leaveToClass:String},sf=_({},xc,of),cf=(e,t=[])=>{x(e)?e.forEach(e=>e(...t)):e&&e(...t)},lf=e=>e?x(e)?e.some(e=>e.length>1):e.length>1:!1,uf=0,df=Symbol(`_vod`),ff=Symbol(`_vsh`),pf={name:`show`,beforeMount(e,{value:t},n){e[df]=ld(e,n);let{transition:r}=n;r&&t?r.beforeEnter(e):cd(e,t)},mounted(e,{value:t},{transition:n}){n&&t&&n.enter(e)},updated(e,{value:t,oldValue:n},{transition:r}){!t!=!n&&(r?t?(r.beforeEnter(e),cd(e,!0),r.enter(e)):r.leave(e,()=>{cd(e,!1)}):cd(e,t))},beforeUnmount(e,{value:t}){cd(e,t)}},hf=Symbol(``),gf=/(?:^|;)\\s*display\\s*:/,_f=/\\s*!important$/,vf=[`Webkit`,`Moz`,`ms`],yf={},bf=`http://www.w3.org/1999/xlink`,xf=Symbol(`_vei`),Sf=/(Once|Passive|Capture)$/,Cf=/^on:?(?:Once|Passive|Capture)$/,wf=0,Tf=Promise.resolve(),Ef=()=>wf||=(Tf.then(()=>wf=0),Date.now()),ep=e=>e.charCodeAt(0)===111&&e.charCodeAt(1)===110&&e.charCodeAt(2)>96&&e.charCodeAt(2)<123,tp=(e,t,n,r,i,a)=>{let o=i===`svg`;t===`class`?function(e,t,n){let r=e[af];r&&(t=(t?[t,...r]:[...r]).join(` `)),t==null?e.removeAttribute(`class`):n?e.setAttribute(`class`,t):e.className=t}(e,r,o):t===`style`?ud(e,n,r):h(t)?g(t)||hd(e,t,n,r,a):(t[0]===`.`?(t=t.slice(1),1):t[0]===`^`?(t=t.slice(1),0):function(e,t,n,r){if(r)return!!(t===`innerHTML`||t===`textContent`||t in e&&ep(t)&&w(n));if(t===`spellcheck`||t===`draggable`||t===`translate`||t===`autocorrect`||t===`sandbox`&&e.tagName===`IFRAME`||t===`form`||t===`list`&&e.tagName===`INPUT`||t===`type`&&e.tagName===`TEXTAREA`)return!1;if(t===`width`||t===`height`){let t=e.tagName;if(t===`IMG`||t===`VIDEO`||t===`CANVAS`||t===`SOURCE`)return!1}return ep(t)&&T(n)?!1:t in e}(e,t,r,o))?(md(e,t,r),e.tagName.includes(`-`)||t!==`value`&&t!==`checked`&&t!==`selected`||pd(e,t,r,o,a,t!==`value`)):e._isVueCE&&(function(e,t){let n=e._def.props;if(!n)return!1;let r=de(t);return Array.isArray(n)?n.some(e=>de(e)===r):Object.keys(n).some(e=>de(e)===r)}(e,t)||e._def.__asyncLoader&&(/[A-Z]/.test(t)||!T(r)))?md(e,de(t),r,a,t):(t===`true-value`?e._trueValue=r:t===`false-value`&&(e._falseValue=r),pd(e,t,r,o))},np=new WeakMap,rp=new WeakMap,ip=Symbol(`_moveCb`),ap=Symbol(`_enterCb`),op=new WeakMap,sp=e=>(delete e.props.mode,e),cp=sp({name:`TransitionGroup`,props:_({},sf,{tag:String,moveClass:String}),setup(e,{slots:t}){let n=mu(),r=function(){let e={isMounted:!1,isLeaving:!1,isUnmounting:!1,leavingVNodes:new Map};return el(()=>{e.isMounted=!0}),rl(()=>{e.isUnmounting=!0}),e}(),i,a,o,s,c=()=>(s===void 0&&(s=i.length>0&&function(e,t,n){let r=e.cloneNode(),i=e[af];i&&i.forEach(e=>{e.split(/\\s+/).forEach(e=>e&&r.classList.remove(e))}),n.split(/\\s+/).forEach(e=>e&&r.classList.add(e)),r.style.display=`none`;let a=t.nodeType===1?t:t.parentNode;a.appendChild(r);let{hasTransform:o}=id(r);return a.removeChild(r),o}(i[0].el,n.vnode.el,_d(e))),s);return nl(()=>{if(op.delete(n),!c()){i=[],o=void 0;return}let t=_d(e);i.forEach(gd);let r=o&&function(e,t){let n=e.find(e=>e.willMove()&&e.item.contains(t));return n&&yd(n.item,n)}(o,n.vnode.el);o=void 0,i.forEach(e=>function(e,t){rp.set(e,yd(e.el,t))}(e,r));let a=i.filter(vd);sd(n.vnode.el),a.forEach(e=>{let n=e.el,r=n.style;ed(n,t),r.transform=r.webkitTransform=r.transitionDuration=``;let i=n[ip]=e=>{e&&e.target!==n||(!e||e.propertyName.endsWith(`transform`))&&(n.removeEventListener(`transitionend`,i),n[ip]=null,td(n,t))};n.addEventListener(`transitionend`,i)}),i=[]}),()=>{let l=M(e),u=function(e){let t={};for(let n in e)n in of||(t[n]=e[n]);if(e.css===!1)return t;let{name:n=`v`,type:r,duration:i,enterFromClass:a=`${n}-enter-from`,enterActiveClass:o=`${n}-enter-active`,enterToClass:s=`${n}-enter-to`,appearFromClass:c=a,appearActiveClass:l=o,appearToClass:u=s,leaveFromClass:d=`${n}-leave-from`,leaveActiveClass:f=`${n}-leave-active`,leaveToClass:p=`${n}-leave-to`}=e,m=function(e){if(e==null)return null;if(E(e))return[Eu(e.enter),Eu(e.leave)];{let t=Eu(e);return[t,t]}}(i),h=m&&m[0],g=m&&m[1],{onBeforeEnter:v,onEnter:y,onEnterCancelled:b,onLeave:x,onLeaveCancelled:S,onBeforeAppear:ee=v,onAppear:C=y,onAppearCancelled:w=b}=t,T=(e,t,n,r)=>{e._enterResolve=void 0,e._enterCancelled=r,td(e,t?u:s),td(e,t?l:o),n&&n()},te=(e,t)=>{e._leaveResolve=void 0,e._isLeaving=!1,td(e,d),td(e,p),td(e,f),t&&t()},ne=e=>(t,n)=>{let i=e?C:y,o=()=>{t._enterResolve===o&&T(t,e,n)};t._enterResolve=o,cf(i,[t,o]),nd(()=>{td(t,e?c:a),t._enterResolve===o&&(ed(t,e?u:s),lf(i)||rd(t,r,h,o))})};return _(t,{onBeforeEnter(e){cf(v,[e]),ed(e,a),ed(e,o)},onBeforeAppear(e){cf(ee,[e]),ed(e,c),ed(e,l)},onEnter:ne(!1),onAppear:ne(!0),onLeave(e,t){e._isLeaving=!0;let n=()=>{e._leaveResolve===n&&te(e,t)};e._leaveResolve=n,ed(e,d),e._enterCancelled?(ed(e,f),sd(e)):(sd(e),ed(e,f)),nd(()=>{e._leaveResolve===n&&(td(e,d),ed(e,p),lf(x)||rd(e,r,g,n))}),cf(x,[e,n])},onEnterCancelled(e){T(e,!1,void 0,!0),cf(b,[e])},onAppearCancelled(e){T(e,!0,void 0,!0),cf(w,[e])},onLeaveCancelled(e){te(e),cf(S,[e])}})}(l),d=l.tag||K;if(i=[],s=void 0,a)for(let e=0;e<a.length;e++){let t=a[e];t.el&&t.el instanceof Element&&!t.el[ff]&&(i.push(t),pa(t,da(t,u,r,n)),np.set(t,yd(t.el)))}a=t.default?ma(t.default()):[];for(let e=0;e<a.length;e++){let t=a[e];t.key!=null&&pa(t,da(t,u,r,n))}return i.length&&(o=function(e){let t;for(let n=e.parent;n;n=n.parent){let r=op.get(n);if(r){let i=bd(n.vnode.el,e.vnode.el);i&&(t||=[]).push(_(yd(i),{item:i,willMove:r}))}}return t}(n),op.set(n,c)),q(d,null,a)}}}),lp=[`ctrl`,`shift`,`alt`,`meta`],up={stop:e=>e.stopPropagation(),prevent:e=>e.preventDefault(),self:e=>e.target!==e.currentTarget,ctrl:e=>!e.ctrlKey,shift:e=>!e.shiftKey,alt:e=>!e.altKey,meta:e=>!e.metaKey,left:e=>`button`in e&&e.button!==0,middle:e=>`button`in e&&e.button!==1,right:e=>`button`in e&&e.button!==2,exact:(e,t)=>lp.some(n=>e[`${n}Key`]&&!t.includes(n))},dp=(e,t)=>{if(!e)return e;let n=e._withMods||={},r=t.join(`.`);return n[r]||(n[r]=((n,...r)=>{for(let e=0;e<t.length;e++){let r=up[t[e]];if(r&&r(n,t))return}return e(n,...r)}))},fp={esc:`escape`,space:` `,up:`arrow-up`,left:`arrow-left`,right:`arrow-right`,down:`arrow-down`,delete:`backspace`},pp=(e,t)=>{let n=e._withKeys||={},r=t.join(`.`),i=n[r];if(i)return i;let a=t.some(e=>e===`left`||e===`right`);return n[r]=(n=>{if(!(`key`in n))return a?e(n):void 0;let r=O(n.key);if(t.some(e=>e===r||fp[e]===r))return e(n)})},mp=_({patchProp:tp},tf),gp=((...e)=>{let t=(hp||=function(e){return function(e,t){let n=ye();n.__VUE__=!0;let{insert:r,remove:i,patchProp:a,createElement:o,createText:s,createComment:c,setText:l,setElementText:u,parentNode:m,nextSibling:h,setScopeId:g=p,insertStaticContent:v}=e,y=(e,t,n,r=null,i=null,a=null,o=void 0,s=null,c=!!t.dynamicChildren)=>{if(e===t)return;e&&!os(e,t)&&(r=we(e),ve(e,i,a,!0),e=null),t.patchFlag===-2&&(c=!1,t.dynamicChildren=null),t.dynamicChildren&&e&&e.dynamicChildren&&e.dynamicChildren.hasOnce&&(t.dynamicChildren===f&&(t.dynamicChildren=[]),t.dynamicChildren.hasOnce=!0);let{type:l,ref:u,shapeFlag:d}=t;switch(l){case ru:x(e,t,n,r);break;case iu:S(e,t,n,r);break;case au:e??ee(t,n,r,o);break;case K:D(e,t,n,r,i,a,o,s,c);break;default:d&1?te(e,t,n,r,i,a,o,s,c):d&6?le(e,t,n,r,i,a,o,s,c):(d&64||d&128)&&l.process(e,t,n,r,i,a,o,s,c,j)}u!=null&&i?va(u,e&&e.ref,a,t||e,!t):u==null&&e&&e.ref!=null&&va(e.ref,null,a,e,!0)},x=(e,t,n,i)=>{if(e==null)r(t.el=s(t.children),n,i);else{let n=t.el=e.el;t.children!==e.children&&l(n,t.children)}},S=(e,t,n,i)=>{e==null?r(t.el=c(t.children||``),n,i):t.el=e.el},ee=(e,t,n,r)=>{[e.el,e.anchor]=v(e.children,t,n,r,e.el,e.anchor)},C=({el:e,anchor:t},n,i)=>{let a;for(;e&&e!==t;)a=h(e),r(e,n,i),e=a;r(t,n,i)},T=({el:e,anchor:t})=>{let n;for(;e&&e!==t;)n=h(e),i(e),e=n;i(t)},te=(e,t,n,r,i,a,o,s,c)=>{if(t.type===`svg`?o=`svg`:t.type===`math`&&(o=`mathml`),e==null)ne(t,n,r,i,a,o,s,c);else{let n=e.el&&e.el._isVueCE?e.el:null;try{n&&n._beginPatch(),ae(e,t,i,a,o,s,c)}finally{n&&n._endPatch()}}},ne=(e,t,n,i,s,c,l,d)=>{let f,p,{props:m,shapeFlag:h,transition:g,dirs:_}=e;if(f=e.el=o(e.type,c,m&&m.is,m),h&8?u(f,e.children):h&16&&ie(e.children,f,null,i,s,So(e,c),l,d),_&&na(e,null,i,`created`),re(f,e,e.scopeId,l,i),m){for(let e in m)e!==`value`&&!ce(e)&&a(f,e,null,m[e],c,i);`value`in m&&a(f,`value`,null,m.value,c),(p=m.onVnodeBeforeMount)&&ms(p,i,e)}_&&na(e,null,i,`beforeMount`);let v=function(e,t){return(!e||e&&!e.pendingBranch)&&t&&!t.persisted}(s,g);v?g.beforeEnter(f):g&&!g.persisted&&(f[nu]=!0),r(f,t,n),((p=m&&m.onVnodeMounted)||v||_)&&eu(()=>{p&&ms(p,i,e),v&&g.enter(f),_&&na(e,null,i,`mounted`)},s)},re=(e,t,n,r,i)=>{if(n&&g(e,n),r)for(let t=0;t<r.length;t++)g(e,r[t]);if(i){let n=i.subTree;if(t===n||tu(n.type)&&(n.ssContent===t||n.ssFallback===t)){let t=i.vnode;re(e,t,t.scopeId,t.slotScopeIds,i.parent)}}},ie=(e,t,n,r,i,a,o,s,c=0)=>{for(let l=c;l<e.length;l++){let c=e[l]=s?ds(e[l]):us(e[l]);y(null,c,t,n,r,i,a,o,s)}},ae=(e,t,n,r,i,o,s)=>{let c=t.el=e.el,{patchFlag:l,dynamicChildren:f,dirs:p}=t;l|=e.patchFlag&16;let m=e.props||d,h=t.props||d,g;if(n&&Co(n,!1),(g=h.onVnodeBeforeUpdate)&&ms(g,n,t,e),p&&na(t,e,n,`beforeUpdate`),n&&Co(n,!0),f&&(!e.dynamicChildren||e.dynamicChildren.length!==f.length)&&(l=0,s=!1,f=null),(m.innerHTML&&h.innerHTML==null||m.textContent&&h.textContent==null)&&u(c,``),f?oe(e.dynamicChildren,f,c,n,r,So(t,i),o):s||A(e,t,c,null,n,r,So(t,i),o,!1),l>0){if(l&16)se(c,m,h,n,i);else if(l&2&&m.class!==h.class&&a(c,`class`,null,h.class,i),l&4&&a(c,`style`,m.style,h.style,i),l&8){let e=t.dynamicProps;for(let t=0;t<e.length;t++){let r=e[t],o=m[r],s=h[r];(s!==o||r===`value`)&&a(c,r,o,s,i,n)}}l&1&&e.children!==t.children&&u(c,t.children)}else!s&&f==null&&se(c,m,h,n,i);((g=h.onVnodeUpdated)||p)&&eu(()=>{g&&ms(g,n,t,e),p&&na(t,e,n,`updated`)},r)},oe=(e,t,n,r,i,a,o)=>{for(let s=0;s<t.length;s++){let c=e[s],l=t[s],u=c.el||es(c),d=u&&(c.type===K||!os(c,l)||c.shapeFlag&198)?m(u):n;y(c,l,d,null,r,i,a,o,!0)}},se=(e,t,n,r,i)=>{if(t!==n){if(t!==d)for(let o in t)!ce(o)&&!(o in n)&&a(e,o,t[o],null,i,r);for(let o in n){if(ce(o))continue;let s=n[o],c=t[o];s!==c&&o!==`value`&&a(e,o,c,s,i,r)}`value`in n&&a(e,`value`,t.value,n.value,i)}},D=(e,t,n,i,a,o,c,l,u)=>{let d=t.el=e?e.el:s(``),f=t.anchor=e?e.anchor:s(``),{patchFlag:p,dynamicChildren:m,slotScopeIds:h}=t;h&&(l=l?l.concat(h):h),e==null?(r(d,n,i),r(f,n,i),ie(t.children||[],n,f,a,o,c,l,u)):p>0&&p&64&&m&&e.dynamicChildren&&e.dynamicChildren.length===m.length?(oe(e.dynamicChildren,m,n,a,o,c,l),(t.key!=null||a&&t===a.subTree)&&wo(e,t,!0)):A(e,t,n,f,a,o,c,l,u)},le=(e,t,n,r,i,a,o,s,c)=>{t.slotScopeIds=s,e==null?t.shapeFlag&512?i.ctx.activate(t,n,r,o,c):ue(t,n,r,i,a,o,c):fe(e,t,c)},ue=(e,t,n,r,i,a,o)=>{let s=e.component=function(e,t,n){let r=e.type,i=(t?t.appContext:e.appContext)||du,a={uid:fu++,vnode:e,type:r,parent:t,appContext:i,root:null,next:null,subTree:null,effect:null,update:null,job:null,scope:new Tn(!0),render:null,proxy:null,exposed:null,exposeProxy:null,withProxy:null,provides:t?t.provides:Object.create(i.provides),ids:t?t.ids:[``,0,0],accessCache:null,renderCache:[],components:null,directives:null,propsOptions:bo(r,i),emitsOptions:lo(r,i),emit:null,emitted:null,propsDefaults:d,inheritAttrs:r.inheritAttrs,ctx:d,data:d,props:d,attrs:d,slots:d,refs:d,setupState:d,setupContext:null,suspense:n,suspenseId:n?n.pendingId:0,asyncDep:null,asyncResolved:!1,isMounted:!1,isUnmounted:!1,isDeactivated:!1,bc:null,c:null,bm:null,m:null,bu:null,u:null,um:null,bum:null,da:null,a:null,rtg:null,rtc:null,ec:null,sp:null};return a.ctx={_:a},a.root=t?t.root:a,a.emit=co.bind(null,a),e.ce&&e.ce(a),a}(e,r,i);if(wc(e)&&(s.ctx.renderer=j),gs(s,!1,o),s.asyncDep){if(i&&i.registerDep(s,k,o,a),!e.el){let r=s.subTree=q(iu);S(null,r,t,n),e.placeholder=r.el}}else k(s,e,t,n,i,a,o)},fe=(e,t,n)=>{let r=t.component=e.component;if(function(e,t,n){let{props:r,children:i,component:a}=e,{props:o,children:s,patchFlag:c}=t,l=a.emitsOptions;if(t.dirs||t.transition)return!0;if(n&&c>=0){if(c&1024)return!0;if(c&16)return r?mo(r,o,l):!!o;if(c&8){let e=t.dynamicProps;for(let t=0;t<e.length;t++){let n=e[t];if(ho(o,r,n)&&!uo(l,n))return!0}}}else return(i||s)&&(!s||!s.$stable)?!0:r===o?!1:r?!o||mo(r,o,l):!!o;return!1}(e,t,n)){if(r.asyncDep&&!r.asyncResolved){t.el=e.el,t.placeholder=e.placeholder,pe(r,t,n);return}r.next=t,r.update()}else t.el=e.el,t.placeholder=e.placeholder,r.vnode=t},k=(e,t,n,r,i,a,o)=>{let s=()=>{if(e.isMounted){let{next:t,bu:n,u:r,parent:s,vnode:c}=e;{let n=To(e);if(n){t&&(t.el=c.el,pe(e,t,o)),n.asyncDep.then(()=>{let t=()=>{e.job.flags&8||(i&&i.pendingBranch?eu(t,i):l())};t.flags=48,eu(t,i)});return}}let u=t,d;Co(e,!1),t?(t.el=c.el,pe(e,t,o)):t=c,n&&me(n),(d=t.props&&t.props.onVnodeBeforeUpdate)&&ms(d,s,t,c),Co(e,!0);let f=fo(e),p=e.subTree;e.subTree=f,y(p,f,m(p.el||es(p)),we(p),e,i,a),t.el=f.el,u===null&&go(e,f.el),r&&eu(r,i),(d=t.props&&t.props.onVnodeUpdated)&&eu(()=>ms(d,s,t,c),i)}else{let o,{el:s,props:c}=t,{bm:l,m:u,parent:d,root:f,type:p}=e,m=Cc(t);if(Co(e,!1),l&&me(l),!m&&(o=c&&c.onVnodeBeforeMount)&&ms(o,d,t),Co(e,!0),s&&et){let t=()=>{e.subTree=fo(e),et(s,e.subTree,e,i,null)};m&&p.__asyncHydrate?p.__asyncHydrate(s,e,t):t()}else{f.ce&&f.ce._hasShadowRoot()&&f.ce._injectChildStyle(p,e.parent?e.parent.type:void 0);let o=e.subTree=fo(e);y(null,o,n,r,e,i,a),t.el=o.el}if(u&&eu(u,i),!m&&(o=c&&c.onVnodeMounted)){let e=t;eu(()=>ms(o,d,e),i)}(t.shapeFlag&256||d&&Cc(d.vnode)&&d.vnode.shapeFlag&256)&&e.a&&eu(e.a,i),e.isMounted=!0,t=n=r=null}};e.scope.on();let c=e.effect=new er(s);e.scope.off();let l=e.update=c.run.bind(c),u=e.job=c.runIfDirty.bind(c);u.i=e,u.id=e.uid,c.scheduler=()=>Si(u),Co(e,!0),l()},pe=(e,t,n)=>{t.component=e;let r=e.vnode.props;e.vnode=t,e.next=null,function(e,t,n,r){let{props:i,attrs:a,vnode:{patchFlag:o}}=e,s=M(i),[c]=e.propsOptions,l=!1;if((r||o>0)&&!(o&16)){if(o&8){let n=e.vnode.dynamicProps;for(let r=0;r<n.length;r++){let o=n[r];if(uo(e.emitsOptions,o))continue;let u=t[o];if(c){if(b(a,o))u!==a[o]&&(a[o]=u,l=!0);else{let t=de(o);i[t]=yo(c,s,t,u,e,!1)}}else u!==a[o]&&(a[o]=u,l=!0)}}}else{vo(e,t,i,a)&&(l=!0);let r;for(let a in s)t&&(b(t,a)||(r=O(a))!==a&&b(t,r))||(c?n&&(n[a]!==void 0||n[r]!==void 0)&&(i[a]=yo(c,s,a,void 0,e,!0)):delete i[a]);if(a!==s)for(let e in a)t&&b(t,e)||(delete a[e],l=!0)}l&&yt(e.attrs,`set`,``)}(e,t.props,r,n),El(e,t.children,n),mt(),wi(e),ht()},A=(e,t,n,r,i,a,o,s,c=!1)=>{let l=e&&e.children,d=e?e.shapeFlag:0,f=t.children,{patchFlag:p,shapeFlag:m}=t;if(p>0){if(p&128){ge(l,f,n,r,i,a,o,s,c);return}if(p&256){he(l,f,n,r,i,a,o,s,c);return}}m&8?(d&16&&Ce(l,i,a),f!==l&&u(n,f)):d&16?m&16?ge(l,f,n,r,i,a,o,s,c):Ce(l,i,a,!0):(d&8&&u(n,``),m&16&&ie(f,n,r,i,a,o,s,c))},he=(e,t,n,r,i,a,o,s,c)=>{e||=f,t||=f;let l=e.length,u=t.length,d=Math.min(l,u),p=0;for(;p<d;p++){let r=t[p]=c?ds(t[p]):us(t[p]);y(e[p],r,n,null,i,a,o,s,c)}l>u?Ce(e,i,a,!0,!1,d):ie(t,n,r,i,a,o,s,c,d)},ge=(e,t,n,r,i,a,o,s,c)=>{let l=0,u=t.length,d=e.length-1,p=u-1;for(;l<=d&&l<=p;){let r=e[l],u=t[l]=c?ds(t[l]):us(t[l]);if(os(r,u))y(r,u,n,null,i,a,o,s,c);else break;l++}for(;l<=d&&l<=p;){let r=e[d],l=t[p]=c?ds(t[p]):us(t[p]);if(os(r,l))y(r,l,n,null,i,a,o,s,c);else break;d--,p--}if(l>d){if(l<=p){let e=p+1,d=e<u?t[e].el:r;for(;l<=p;)y(null,t[l]=c?ds(t[l]):us(t[l]),n,d,i,a,o,s,c),l++}}else if(l>p)for(;l<=d;)ve(e[l],i,a,!0),l++;else{let m=l,h=l,g=new Map;for(l=h;l<=p;l++){let e=t[l]=c?ds(t[l]):us(t[l]);e.key!=null&&g.set(e.key,l)}let _,v=0,b=p-h+1,x=!1,S=0,ee=Array(b);for(l=0;l<b;l++)ee[l]=0;for(l=m;l<=d;l++){let r=e[l],u;if(v>=b)ve(r,i,a,!0);else{if(r.key!=null)u=g.get(r.key);else for(_=h;_<=p;_++)if(ee[_-h]===0&&os(r,t[_])){u=_;break}u===void 0?ve(r,i,a,!0):(ee[u-h]=l+1,u>=S?S=u:x=!0,y(r,t[u],n,null,i,a,o,s,c),v++)}}let C=x?function(e){let t=e.slice(),n=[0],r,i,a,o,s,c=e.length;for(r=0;r<c;r++){let c=e[r];if(c!==0){if(i=n[n.length-1],e[i]<c){t[r]=i,n.push(r);continue}for(a=0,o=n.length-1;a<o;)s=a+o>>1,e[n[s]]<c?a=s+1:o=s;c<e[n[a]]&&(a>0&&(t[r]=n[a-1]),n[a]=r)}}for(a=n.length,o=n[a-1];a-->0;)n[a]=o,o=t[o];return n}(ee):f;for(_=C.length-1,l=b-1;l>=0;l--){let e=h+l,d=t[e],f=t[e+1],p=e+1<u?f.el||es(f):r;ee[l]===0?y(null,d,n,p,i,a,o,s,c):x&&(_<0||l!==C[_]?_e(d,n,p,2):_--)}}},_e=(e,t,n,a,o=null)=>{let{el:s,type:c,transition:l,children:u,shapeFlag:d}=e;if(d&6)_e(e.component.subTree,t,n,a);else if(d&128)e.suspense.move(t,n,a);else if(d&64)c.move(e,t,n,j);else if(c===K){r(s,t,n);for(let e=0;e<u.length;e++)_e(u[e],t,n,a);r(e.anchor,t,n)}else if(c===au)C(e,t,n);else if(a!==2&&d&1&&l){if(a===0)l.persisted&&!s[vc]?r(s,t,n):(l.beforeEnter(s),r(s,t,n),eu(()=>l.enter(s),o));else{let{leave:a,delayLeave:o,afterLeave:c}=l,u=()=>{e.ctx.isUnmounted?i(s):r(s,t,n)},d=()=>{let e=s._isLeaving||!!s[vc];s._isLeaving&&s[vc](!0),l.persisted&&!e?u():a(s,()=>{u(),c&&c()})};o?o(s,u,d):d()}}else r(s,t,n)},ve=(e,t,n,r=!1,i=!1)=>{let{type:a,props:o,ref:s,children:c,dynamicChildren:l,shapeFlag:u,patchFlag:d,dirs:f,cacheIndex:p,memo:m}=e;if((d===-2||l&&l.hasOnce)&&(i=!1),s!=null&&(mt(),va(s,null,n,e,!0),ht()),p==null||e.ctx&&e.ctx!==t||(t.renderCache[p]=void 0),u&256&&t.ctx.deactivate(e))return;let h=u&1&&f,g=!Cc(e),_;if(g&&(_=o&&o.onVnodeBeforeUnmount)&&ms(_,t,e),u&6)Se(e.component,n,r);else{if(u&128){e.suspense.unmount(n,r);return}h&&na(e,null,t,`beforeUnmount`),u&64?e.type.remove(e,t,n,j,r):l&&!l.hasOnce&&(a!==K||d>0&&d&64)?Ce(l,t,n,!1,!0):(a===K&&d&384||!i&&u&16)&&Ce(c,t,n),r&&be(e)}let v=m!=null&&p==null;(g&&(_=o&&o.onVnodeUnmounted)||h||v)&&eu(()=>{_&&ms(_,t,e),h&&na(e,null,t,`unmounted`),v&&(e.el=null)},n)},be=e=>{let{type:t,el:n,anchor:r,transition:a}=e,o=t===K;if(o&&!a){xe(n,r);return}if(t===au){T(e),a&&!a.persisted&&a.afterLeave&&a.afterLeave();return}let s=o?ha(e):e,c=()=>{o?m(n)&&xe(n,r):i(n),a&&!a.persisted&&a.afterLeave&&a.afterLeave()};if(s&&s.shapeFlag&1&&a&&!a.persisted){let{leave:e,delayLeave:t}=a,n=s.el,r=()=>e(n,c);t?t(n,c,r):r()}else c()},xe=(e,t)=>{let n;for(;e!==t;)n=h(e),i(e),e=n;i(t)},Se=(e,t,n)=>{let{bum:r,scope:i,job:a,subTree:o,um:s,m:c,a:l}=e;Eo(c),Eo(l),r&&me(r),i.stop(),a?(a.flags|=8,ve(o,e,t,n)):o&&(o.transition=e.vnode.transition,ve(o,e,t,n)),s&&eu(s,t);let u=()=>{e.isUnmounted=!0};u.flags=16,eu(u,t)},Ce=(e,t,n,r=!1,i=!1,a=0)=>{for(let o=a;o<e.length;o++)ve(e[o],t,n,r,i)},we=e=>{if(e.shapeFlag&6)return we(e.component.subTree);if(e.shapeFlag&128)return e.suspense.next();let t=h(e.anchor||e.el),n=t&&t[uc];return n?h(n):t},Te=(e,t,n)=>{(function(e,t){if(rc){e();return}let n=t===void 0?void 0:new Set(Ts);e(),rc=!0;try{wi(void 0,t),Ti(void 0,n,t)}finally{rc=!1}})(()=>{e==null?t._vnode&&ve(t._vnode,null,null,!0):y(t._vnode||null,e,t,null,null,null,n),t._vnode=e},e&&t._vnode?void 0:e&&e.component?e.component.uid:fu)},j={p:y,um:ve,m:_e,r:be,mt:ue,mc:ie,pc:A,pbc:oe,n:we,o:e},Ee,et;return{render:Te,hydrate:Ee,createApp:function(e,t){return function(t,n=null){w(t)||(t=_({},t)),n!=null&&!E(n)&&(n=null);let r=oo(),i=new WeakSet,a=[],o=!1,s=r.app={_uid:dl++,_component:t,_props:n,_container:null,_context:r,_instance:null,version:wu,get config(){return r.config},set config(e){},use(e,...t){return i.has(e)||(e&&w(e.install)?(i.add(e),e.install(s,...t)):w(e)&&(i.add(e),e(s,...t))),s},mixin(e){return s},component(e,t){return t?(r.components[e]=t,s):r.components[e]},directive(e,t){return t?(r.directives[e]=t,s):r.directives[e]},mount(i,a,c){if(!o){let a=s._ceVNode||q(t,n);return a.appContext=r,c===!0?c=`svg`:c===!1&&(c=void 0),e(a,i,c),o=!0,s._container=i,i.__vue_app__=s,bs(a.component)}},onUnmount(e){a.push(e)},unmount(){o&&(vi(a,s._instance,16),e(null,s._container),delete s._container.__vue_app__)},provide(e,t){return r.provides[e]=t,s},runWithContext(e){let t=fl;fl=s;try{return e()}finally{fl=t}}};return s}}(Te,Ee)}}(e)}(mp)).createApp(...e),{mount:n}=t;return t.mount=e=>{let r=T(e)?document.querySelector(e):e;if(!r)return;let i=t._component;w(i)||i.render||i.template||(i.template=r.innerHTML),r.nodeType===1&&(r.textContent=``);let a=n(r,!1,function(e){if(e instanceof SVGElement)return`svg`;if(typeof MathMLElement==`function`&&e instanceof MathMLElement)return`mathml`}(r));return r instanceof Element&&(r.removeAttribute(`v-cloak`),r.setAttribute(`data-v-app`,``)),a},t})})),Y=e((()=>{_p()})),vp={light:{text:`#262e30`,muted:`#5c5f61`,background:`#f0f0f0`,surface:`#ffffff`,raised:`#f4f4f4`,inset:`#eeeeee`,control:`#dfdfdf`,controlHover:`#d4d4d4`,border:`#dbdbdb`,controlBorder:`#7c8282`,primary:`#008172`,primaryHover:`#00675b`,onPrimary:`#ffffff`,primarySoft:`#bfe1de`,primaryText:`#00675b`,primaryMark:`#009688`,onState:`#ffffff`,danger:`#b42318`,dangerBg:`#fde4e1`,dangerSolid:`#c4281c`,dangerSolidHover:`#9c1f15`,onDangerSolid:`#ffffff`,warning:`#7a4f00`,warningBg:`#fdefc4`,success:`#0b6b3a`,successBg:`#d9f2e3`,info:`#1b5bb0`,infoBg:`#dbe9fb`,tool1:`#ff997d`,tool2:`#f4cf78`,tool3:`#a99bff`,tool4:`#78cfd5`,onTool:`#14181f`,onSolid:`#ffffff`,teal:`#00675b`,tealSoft:`#dbeae8`,onTeal:`#ffffff`,tealSolid:`#00675b`,sky:`#00628c`,skySoft:`#dbe9ef`,onSky:`#ffffff`,skySolid:`#00628c`,cobalt:`#2b55c5`,cobaltSoft:`#e1e7f7`,onCobalt:`#ffffff`,cobaltSolid:`#2b55c5`,violet:`#6240c8`,violetSoft:`#e9e4f7`,onViolet:`#ffffff`,violetSolid:`#6240c8`,magenta:`#a3247a`,magentaSoft:`#f2e0ec`,onMagenta:`#ffffff`,magentaSolid:`#a3247a`,lime:`#446600`,limeSoft:`#e5eadb`,onLime:`#ffffff`,limeSolid:`#446600`,orange:`#964700`,orangeSoft:`#f0e5db`,onOrange:`#ffffff`,orangeSolid:`#964700`},dark:{text:`#efeff0`,muted:`#b2b3b5`,background:`#242428`,surface:`#2d2d31`,raised:`#36363b`,inset:`#27272a`,control:`#3e3e45`,controlHover:`#4d4d54`,border:`#4a4a51`,controlBorder:`#818183`,primary:`#00675b`,primaryHover:`#008172`,onPrimary:`#ffffff`,primarySoft:`#223c3c`,primaryText:`#5eead4`,primaryMark:`#009688`,onState:`#10141a`,danger:`#ffaaa4`,dangerBg:`#4a2320`,dangerSolid:`#de3428`,dangerSolidHover:`#b42318`,onDangerSolid:`#ffffff`,warning:`#f3cc70`,warningBg:`#40321a`,success:`#7fdbab`,successBg:`#17392a`,info:`#9cc4ff`,infoBg:`#1c3050`,tool1:`#ff997d`,tool2:`#f4cf78`,tool3:`#a99bff`,tool4:`#78cfd5`,onTool:`#14181f`,onSolid:`#ffffff`,teal:`#79d8c7`,tealSoft:`#103d3c`,onTeal:`#1a2a2a`,tealSolid:`#00675b`,sky:`#72cdf4`,skySoft:`#103b51`,onSky:`#192931`,skySolid:`#00628c`,cobalt:`#9db8ff`,cobaltSoft:`#223569`,onCobalt:`#1f2632`,cobaltSolid:`#2b55c5`,violet:`#c0acff`,violetSoft:`#392c6a`,onViolet:`#242432`,violetSolid:`#6240c8`,magenta:`#f5a0d4`,magentaSoft:`#542149`,onMagenta:`#2c222c`,magentaSolid:`#a3247a`,lime:`#b9dc6c`,limeSoft:`#2c3c16`,onLime:`#232b1e`,limeSolid:`#446600`,orange:`#ffb27d`,orangeSoft:`#4f2f16`,onOrange:`#2d2520`,orangeSolid:`#964700`}};Y();var yp={en:`en`,pt:`pt-BR`,es:`es`,de:`de`,zh:`zh-CN`,pl:`pl`,cs:`cs`,ru:`ru`,it:`it`,fr:`fr`};function bp(e){return e?yp[e.trim().toLowerCase().split(/[-_]/)[0]]:void 0}var xp=N(`en`);function Sp(e){xp.value=bp(e)??`en`}var Cp=!1,t=`192.0.2.10`,Tp={en:{common:{details:`Details`,close:`Close`,back:`Back`,notifications:`Notifications`,more:`More`,less:`Less`,unknown:`Unknown`},printers:{printer:`Printer`,inUse:`In use`,use:`Use`,rename:`Rename`,remove:`Remove`,removeTitle:`Remove {name}?`,cancel:`Cancel`,none:`No saved printers`,name:`Name`,namePlaceholder:`Printer`,address:`Printer address`,addressPlaceholder:t,add:`Add printer`,edit:`Edit`,save:`Save`,nameEmpty:`Type a name.`,addressEmpty:`Type the printer’s address.`,nameTaken:`Another printer has this name.`,addressTaken:`Another printer has this address.`},files:{newFolder:`New folder`,rename:`Rename`,refresh:`Refresh`,name:`Name`,move:`Move`,listView:`List`,gridView:`Grid`,removeFolderText:`Everything in it is deleted too. This can’t be undone.`,removeFolderTitle:e=>`Delete ${e}?`,folderError:{empty:`Type a name.`,invalid:`A name can't contain / or be . or ..`,spaces:`A name can't start or end with a space.`,long:`A name has at most 255 characters.`,taken:`This folder already has one with that name.`}},dashboard:{toolbar:`Dashboard layout`,layout:`Layout`,edit:`Edit layout`,save:`Save layout`,cancel:`Cancel`,add:`Add widget`,addTitle:`Widgets`,added:`On the dashboard`,close:`Close`,newLayout:`New layout`,rename:`Rename layout`,remove:`Delete layout`,reset:`Reset to default`,create:`Create`,apply:`Rename`,keep:`Keep it`,removeAsk:e=>`Delete the layout “${e}”? This cannot be undone.`,nameEmpty:`Type a name.`,nameTaken:`Another layout has this name.`,settings:e=>`${e} settings`,removeWidget:e=>`Remove ${e}`,widget:e=>`${e}: drag to move, arrow keys move, Shift and arrow keys resize, Delete removes`,place:(e,t,n,r,i)=>`${e}: column ${t}, row ${n}, ${r} by ${i}`,removed:e=>`${e} removed`,hint:`Drag a widget to move it and its edges or corners to resize it. Keyboard: arrow keys move, Shift and arrow keys resize, Delete removes.`,narrow:`Widen the window to edit the layout.`,empty:`No widgets on this layout. Edit the layout to add some.`,maximize:`Maximise`,restore:`Restore`,layoutMenu:`Layout actions`}},\"pt-BR\":{common:{details:`Detalhes`,close:`Fechar`,back:`Voltar`,notifications:`Notificações`,more:`Mais`,less:`Menos`,unknown:`Desconhecido`},printers:{printer:`Impressora`,inUse:`Em uso`,use:`Usar`,rename:`Renomear`,remove:`Remover`,removeTitle:`Remover {name}?`,cancel:`Cancelar`,none:`Nenhuma impressora salva`,name:`Nome`,namePlaceholder:`Impressora`,address:`Endereço da impressora`,addressPlaceholder:t,add:`Adicionar impressora`,edit:`Editar`,save:`Salvar`,nameEmpty:`Digite um nome.`,addressEmpty:`Digite o endereço da impressora.`,nameTaken:`Outra impressora já tem este nome.`,addressTaken:`Outra impressora já tem este endereço.`},files:{newFolder:`Nova pasta`,rename:`Renomear`,refresh:`Atualizar`,name:`Nome`,move:`Mover`,listView:`Lista`,gridView:`Grade`,removeFolderText:`Tudo o que está dentro também é excluído. Isso não pode ser desfeito.`,removeFolderTitle:e=>`Excluir ${e}?`,folderError:{empty:`Digite um nome.`,invalid:`Um nome não pode conter / nem ser . ou ..`,spaces:`Um nome não pode começar nem terminar com espaço.`,long:`Um nome tem no máximo 255 caracteres.`,taken:`Esta pasta já tem um item com esse nome.`}},dashboard:{toolbar:`Layout do painel`,layout:`Layout`,edit:`Editar layout`,save:`Salvar layout`,cancel:`Cancelar`,add:`Adicionar widget`,addTitle:`Widgets`,added:`No painel`,close:`Fechar`,newLayout:`Novo layout`,rename:`Renomear layout`,remove:`Excluir layout`,reset:`Restaurar o padrão`,create:`Criar`,apply:`Renomear`,keep:`Manter`,removeAsk:e=>`Excluir o layout “${e}”? Isso não pode ser desfeito.`,nameEmpty:`Digite um nome.`,nameTaken:`Já existe um layout com este nome.`,settings:e=>`Configurações de ${e}`,removeWidget:e=>`Remover ${e}`,widget:e=>`${e}: arraste para mover; as setas movem, Shift e setas redimensionam, Delete remove`,place:(e,t,n,r,i)=>`${e}: coluna ${t}, linha ${n}, ${r} por ${i}`,removed:e=>`${e} removido`,hint:`Arraste um widget para movê-lo e as bordas ou os cantos para redimensioná-lo. Teclado: as setas movem, Shift e setas redimensionam, Delete remove.`,narrow:`Aumente a janela para editar o layout.`,empty:`Nenhum widget neste layout. Edite o layout para adicionar.`,maximize:`Maximizar`,restore:`Restaurar`,layoutMenu:`Ações do layout`}},es:{common:{details:`Detalles`,close:`Cerrar`,back:`Atrás`,notifications:`Notificaciones`,more:`Más`,less:`Menos`,unknown:`Desconocido`},printers:{printer:`Impresora`,inUse:`En uso`,use:`Usar`,rename:`Cambiar nombre`,remove:`Quitar`,removeTitle:`¿Quitar {name}?`,cancel:`Cancelar`,none:`No hay impresoras guardadas`,name:`Nombre`,namePlaceholder:`Impresora`,address:`Dirección de la impresora`,addressPlaceholder:t,add:`Añadir impresora`,edit:`Editar`,save:`Guardar`,nameEmpty:`Escribe un nombre.`,addressEmpty:`Escribe la dirección de la impresora.`,nameTaken:`Otra impresora ya tiene este nombre.`,addressTaken:`Otra impresora ya tiene esta dirección.`},files:{newFolder:`Nueva carpeta`,rename:`Cambiar nombre`,refresh:`Actualizar`,name:`Nombre`,move:`Mover`,listView:`Lista`,gridView:`Cuadrícula`,removeFolderText:`También se elimina todo lo que contiene. No se puede deshacer.`,removeFolderTitle:e=>`¿Eliminar ${e}?`,folderError:{empty:`Escribe un nombre.`,invalid:`Un nombre no puede contener / ni ser . o ..`,spaces:`Un nombre no puede empezar ni terminar con un espacio.`,long:`Un nombre tiene como máximo 255 caracteres.`,taken:`Esta carpeta ya tiene un elemento con ese nombre.`}},dashboard:{toolbar:`Diseño del panel`,layout:`Diseño`,edit:`Editar diseño`,save:`Guardar diseño`,cancel:`Cancelar`,add:`Añadir widget`,addTitle:`Widgets`,added:`En el panel`,close:`Cerrar`,newLayout:`Nuevo diseño`,rename:`Cambiar nombre del diseño`,remove:`Eliminar diseño`,reset:`Restablecer el predeterminado`,create:`Crear`,apply:`Cambiar nombre`,keep:`Conservarlo`,removeAsk:e=>`¿Eliminar el diseño «${e}»? No se puede deshacer.`,nameEmpty:`Escribe un nombre.`,nameTaken:`Ya hay otro diseño con este nombre.`,settings:e=>`Ajustes de ${e}`,removeWidget:e=>`Quitar ${e}`,widget:e=>`${e}: arrastra para mover; las flechas mueven, Mayús y flechas cambian el tamaño, Supr lo quita`,place:(e,t,n,r,i)=>`${e}: columna ${t}, fila ${n}, ${r} por ${i}`,removed:e=>`${e} quitado`,hint:`Arrastra un widget para moverlo y sus bordes o esquinas para cambiar su tamaño. Teclado: las flechas mueven, Mayús y flechas cambian el tamaño, Supr lo quita.`,narrow:`Amplía la ventana para editar el diseño.`,empty:`Este diseño no tiene widgets. Edita el diseño para añadir alguno.`,maximize:`Maximizar`,restore:`Restaurar`,layoutMenu:`Acciones del diseño`}},de:{common:{details:`Details`,close:`Schließen`,back:`Zurück`,notifications:`Benachrichtigungen`,more:`Mehr`,less:`Weniger`,unknown:`Unbekannt`},printers:{printer:`Drucker`,inUse:`In Verwendung`,use:`Verwenden`,rename:`Umbenennen`,remove:`Entfernen`,removeTitle:`{name} entfernen?`,cancel:`Abbrechen`,none:`Keine gespeicherten Drucker`,name:`Name`,namePlaceholder:`Drucker`,address:`Druckeradresse`,addressPlaceholder:t,add:`Drucker hinzufügen`,edit:`Bearbeiten`,save:`Speichern`,nameEmpty:`Gib einen Namen ein.`,addressEmpty:`Gib die Adresse des Druckers ein.`,nameTaken:`Ein anderer Drucker hat diesen Namen.`,addressTaken:`Ein anderer Drucker hat diese Adresse.`},files:{newFolder:`Neuer Ordner`,rename:`Umbenennen`,refresh:`Aktualisieren`,name:`Name`,move:`Verschieben`,listView:`Liste`,gridView:`Raster`,removeFolderText:`Alles darin wird ebenfalls gelöscht. Das kann nicht rückgängig gemacht werden.`,removeFolderTitle:e=>`${e} löschen?`,folderError:{empty:`Gib einen Namen ein.`,invalid:`Ein Name darf kein / enthalten und nicht . oder .. sein.`,spaces:`Ein Name darf nicht mit einem Leerzeichen beginnen oder enden.`,long:`Ein Name hat höchstens 255 Zeichen.`,taken:`In diesem Ordner gibt es schon etwas mit diesem Namen.`}},dashboard:{toolbar:`Dashboard-Layout`,layout:`Layout`,edit:`Layout bearbeiten`,save:`Layout speichern`,cancel:`Abbrechen`,add:`Widget hinzufügen`,addTitle:`Widgets`,added:`Auf dem Dashboard`,close:`Schließen`,newLayout:`Neues Layout`,rename:`Layout umbenennen`,remove:`Layout löschen`,reset:`Auf Standard zurücksetzen`,create:`Erstellen`,apply:`Umbenennen`,keep:`Behalten`,removeAsk:e=>`Layout „${e}“ löschen? Das kann nicht rückgängig gemacht werden.`,nameEmpty:`Gib einen Namen ein.`,nameTaken:`Ein anderes Layout hat diesen Namen.`,settings:e=>`Einstellungen: ${e}`,removeWidget:e=>`${e} entfernen`,widget:e=>`${e}: ziehen zum Verschieben, Pfeiltasten verschieben, Umschalt und Pfeiltasten ändern die Größe, Entf entfernt`,place:(e,t,n,r,i)=>`${e}: Spalte ${t}, Zeile ${n}, ${r} × ${i}`,removed:e=>`${e} entfernt`,hint:`Ziehe ein Widget, um es zu verschieben, und seine Kanten oder Ecken, um die Größe zu ändern. Tastatur: Pfeiltasten verschieben, Umschalt und Pfeiltasten ändern die Größe, Entf entfernt.`,narrow:`Vergrößere das Fenster, um das Layout zu bearbeiten.`,empty:`Keine Widgets in diesem Layout. Bearbeite das Layout, um welche hinzuzufügen.`,maximize:`Maximieren`,restore:`Wiederherstellen`,layoutMenu:`Layout-Aktionen`}},\"zh-CN\":{common:{details:`详情`,close:`关闭`,back:`返回`,notifications:`通知`,more:`展开`,less:`收起`,unknown:`未知`},printers:{printer:`打印机`,inUse:`使用中`,use:`使用`,rename:`重命名`,remove:`移除`,removeTitle:`移除 {name}？`,cancel:`取消`,none:`没有已保存的打印机`,name:`名称`,namePlaceholder:`打印机`,address:`打印机地址`,addressPlaceholder:t,add:`添加打印机`,edit:`编辑`,save:`保存`,nameEmpty:`请输入名称。`,addressEmpty:`请输入打印机地址。`,nameTaken:`已有打印机使用此名称。`,addressTaken:`已有打印机使用此地址。`},files:{newFolder:`新建文件夹`,rename:`重命名`,refresh:`刷新`,name:`名称`,move:`移动`,listView:`列表`,gridView:`网格`,removeFolderText:`其中的所有内容也会被删除。此操作无法撤销。`,removeFolderTitle:e=>`删除 ${e}？`,folderError:{empty:`请输入名称。`,invalid:`名称不能包含 /，也不能是 . 或 ..`,spaces:`名称不能以空格开头或结尾。`,long:`名称最多 255 个字符。`,taken:`此文件夹中已有同名项目。`}},dashboard:{toolbar:`仪表板布局`,layout:`布局`,edit:`编辑布局`,save:`保存布局`,cancel:`取消`,add:`添加小组件`,addTitle:`小组件`,added:`已在仪表板上`,close:`关闭`,newLayout:`新建布局`,rename:`重命名布局`,remove:`删除布局`,reset:`恢复默认`,create:`创建`,apply:`重命名`,keep:`保留`,removeAsk:e=>`删除布局“${e}”？此操作无法撤销。`,nameEmpty:`请输入名称。`,nameTaken:`已有其他布局使用此名称。`,settings:e=>`${e} 设置`,removeWidget:e=>`移除 ${e}`,widget:e=>`${e}：拖动以移动，方向键移动，Shift 加方向键调整大小，Delete 移除`,place:(e,t,n,r,i)=>`${e}：第 ${t} 列，第 ${n} 行，${r} × ${i}`,removed:e=>`已移除 ${e}`,hint:`拖动小组件可移动它，拖动其边缘或角落可调整大小。键盘：方向键移动，Shift 加方向键调整大小，Delete 移除。`,narrow:`请加宽窗口以编辑布局。`,empty:`此布局中没有小组件。编辑布局以添加。`,maximize:`最大化`,restore:`还原`,layoutMenu:`布局操作`}},pl:{common:{details:`Szczegóły`,close:`Zamknij`,back:`Wstecz`,notifications:`Powiadomienia`,more:`Więcej`,less:`Mniej`,unknown:`Nieznane`},printers:{printer:`Drukarka`,inUse:`W użyciu`,use:`Użyj`,rename:`Zmień nazwę`,remove:`Usuń`,removeTitle:`Usunąć {name}?`,cancel:`Anuluj`,none:`Brak zapisanych drukarek`,name:`Nazwa`,namePlaceholder:`Drukarka`,address:`Adres drukarki`,addressPlaceholder:t,add:`Dodaj drukarkę`,edit:`Edytuj`,save:`Zapisz`,nameEmpty:`Wpisz nazwę.`,addressEmpty:`Wpisz adres drukarki.`,nameTaken:`Inna drukarka ma już tę nazwę.`,addressTaken:`Inna drukarka ma już ten adres.`},files:{newFolder:`Nowy folder`,rename:`Zmień nazwę`,refresh:`Odśwież`,name:`Nazwa`,move:`Przenieś`,listView:`Lista`,gridView:`Siatka`,removeFolderText:`Cała zawartość też zostanie usunięta. Tego nie można cofnąć.`,removeFolderTitle:e=>`Usunąć ${e}?`,folderError:{empty:`Wpisz nazwę.`,invalid:`Nazwa nie może zawierać / ani być . lub ..`,spaces:`Nazwa nie może zaczynać się ani kończyć spacją.`,long:`Nazwa może mieć najwyżej 255 znaków.`,taken:`W tym folderze jest już element o tej nazwie.`}},dashboard:{toolbar:`Układ pulpitu`,layout:`Układ`,edit:`Edytuj układ`,save:`Zapisz układ`,cancel:`Anuluj`,add:`Dodaj widżet`,addTitle:`Widżety`,added:`Na pulpicie`,close:`Zamknij`,newLayout:`Nowy układ`,rename:`Zmień nazwę układu`,remove:`Usuń układ`,reset:`Przywróć domyślny`,create:`Utwórz`,apply:`Zmień nazwę`,keep:`Zachowaj`,removeAsk:e=>`Usunąć układ „${e}”? Tego nie można cofnąć.`,nameEmpty:`Wpisz nazwę.`,nameTaken:`Inny układ ma już tę nazwę.`,settings:e=>`Ustawienia: ${e}`,removeWidget:e=>`Usuń: ${e}`,widget:e=>`${e}: przeciągnij, aby przenieść; strzałki przenoszą, Shift i strzałki zmieniają rozmiar, Delete usuwa`,place:(e,t,n,r,i)=>`${e}: kolumna ${t}, wiersz ${n}, ${r} na ${i}`,removed:e=>`Usunięto: ${e}`,hint:`Przeciągnij widżet, aby go przenieść, a jego krawędzie lub narożniki, aby zmienić rozmiar. Klawiatura: strzałki przenoszą, Shift i strzałki zmieniają rozmiar, Delete usuwa.`,narrow:`Poszerz okno, aby edytować układ.`,empty:`Ten układ nie ma widżetów. Edytuj układ, aby je dodać.`,maximize:`Maksymalizuj`,restore:`Przywróć`,layoutMenu:`Działania układu`}},cs:{common:{details:`Podrobnosti`,close:`Zavřít`,back:`Zpět`,notifications:`Oznámení`,more:`Více`,less:`Méně`,unknown:`Neznámé`},printers:{printer:`Tiskárna`,inUse:`Používá se`,use:`Použít`,rename:`Přejmenovat`,remove:`Odebrat`,removeTitle:`Odebrat {name}?`,cancel:`Zrušit`,none:`Žádné uložené tiskárny`,name:`Název`,namePlaceholder:`Tiskárna`,address:`Adresa tiskárny`,addressPlaceholder:t,add:`Přidat tiskárnu`,edit:`Upravit`,save:`Uložit`,nameEmpty:`Zadejte název.`,addressEmpty:`Zadejte adresu tiskárny.`,nameTaken:`Jiná tiskárna už má tento název.`,addressTaken:`Jiná tiskárna už má tuto adresu.`},files:{newFolder:`Nová složka`,rename:`Přejmenovat`,refresh:`Obnovit`,name:`Název`,move:`Přesunout`,listView:`Seznam`,gridView:`Mřížka`,removeFolderText:`Smaže se i vše, co obsahuje. Tuto akci nelze vrátit.`,removeFolderTitle:e=>`Smazat ${e}?`,folderError:{empty:`Zadejte název.`,invalid:`Název nesmí obsahovat / ani být . nebo ..`,spaces:`Název nesmí začínat ani končit mezerou.`,long:`Název může mít nejvýše 255 znaků.`,taken:`V této složce už je položka s tímto názvem.`}},dashboard:{toolbar:`Rozvržení nástěnky`,layout:`Rozvržení`,edit:`Upravit rozvržení`,save:`Uložit rozvržení`,cancel:`Zrušit`,add:`Přidat widget`,addTitle:`Widgety`,added:`Na nástěnce`,close:`Zavřít`,newLayout:`Nové rozvržení`,rename:`Přejmenovat rozvržení`,remove:`Smazat rozvržení`,reset:`Obnovit výchozí`,create:`Vytvořit`,apply:`Přejmenovat`,keep:`Ponechat`,removeAsk:e=>`Smazat rozvržení „${e}“? Tuto akci nelze vrátit.`,nameEmpty:`Zadejte název.`,nameTaken:`Jiné rozvržení už má tento název.`,settings:e=>`Nastavení: ${e}`,removeWidget:e=>`Odebrat: ${e}`,widget:e=>`${e}: přetažením přesunete, šipky přesouvají, Shift a šipky mění velikost, Delete odebere`,place:(e,t,n,r,i)=>`${e}: sloupec ${t}, řádek ${n}, ${r} × ${i}`,removed:e=>`Odebráno: ${e}`,hint:`Přetažením widget přesunete, tažením jeho okrajů nebo rohů změníte velikost. Klávesnice: šipky přesouvají, Shift a šipky mění velikost, Delete odebere.`,narrow:`Pro úpravu rozvržení okno rozšiřte.`,empty:`Toto rozvržení nemá žádné widgety. Upravte rozvržení a nějaké přidejte.`,maximize:`Maximalizovat`,restore:`Obnovit`,layoutMenu:`Akce rozvržení`}},ru:{common:{details:`Подробности`,close:`Закрыть`,back:`Назад`,notifications:`Уведомления`,more:`Ещё`,less:`Скрыть`,unknown:`Неизвестно`},printers:{printer:`Принтер`,inUse:`Используется`,use:`Использовать`,rename:`Переименовать`,remove:`Удалить`,removeTitle:`Удалить {name}?`,cancel:`Отмена`,none:`Нет сохранённых принтеров`,name:`Название`,namePlaceholder:`Принтер`,address:`Адрес принтера`,addressPlaceholder:t,add:`Добавить принтер`,edit:`Изменить`,save:`Сохранить`,nameEmpty:`Введите название.`,addressEmpty:`Введите адрес принтера.`,nameTaken:`У другого принтера уже есть такое название.`,addressTaken:`У другого принтера уже есть такой адрес.`},files:{newFolder:`Новая папка`,rename:`Переименовать`,refresh:`Обновить`,name:`Имя`,move:`Переместить`,listView:`Список`,gridView:`Сетка`,removeFolderText:`Всё её содержимое тоже будет удалено. Это действие нельзя отменить.`,removeFolderTitle:e=>`Удалить ${e}?`,folderError:{empty:`Введите имя.`,invalid:`Имя не может содержать «/» и не может быть «.» или «..»`,spaces:`Имя не может начинаться или заканчиваться пробелом.`,long:`Имя может содержать не более 255 символов.`,taken:`В этой папке уже есть элемент с таким именем.`}},dashboard:{toolbar:`Макет панели`,layout:`Макет`,edit:`Изменить макет`,save:`Сохранить макет`,cancel:`Отмена`,add:`Добавить виджет`,addTitle:`Виджеты`,added:`На панели`,close:`Закрыть`,newLayout:`Новый макет`,rename:`Переименовать макет`,remove:`Удалить макет`,reset:`Сбросить по умолчанию`,create:`Создать`,apply:`Переименовать`,keep:`Оставить`,removeAsk:e=>`Удалить макет «${e}»? Это действие нельзя отменить.`,nameEmpty:`Введите название.`,nameTaken:`Макет с таким названием уже есть.`,settings:e=>`Настройки: ${e}`,removeWidget:e=>`Удалить: ${e}`,widget:e=>`${e}: перетащите, чтобы переместить; стрелки перемещают, Shift и стрелки меняют размер, Delete удаляет`,place:(e,t,n,r,i)=>`${e}: столбец ${t}, строка ${n}, ${r} × ${i}`,removed:e=>`Удалено: ${e}`,hint:`Перетащите виджет, чтобы переместить его, а его края или углы — чтобы изменить размер. Клавиатура: стрелки перемещают, Shift и стрелки меняют размер, Delete удаляет.`,narrow:`Расширьте окно, чтобы изменить макет.`,empty:`В этом макете нет виджетов. Измените макет, чтобы добавить их.`,maximize:`Развернуть`,restore:`Восстановить`,layoutMenu:`Действия с макетом`}},it:{common:{details:`Dettagli`,close:`Chiudi`,back:`Indietro`,notifications:`Notifiche`,more:`Altro`,less:`Meno`,unknown:`Sconosciuto`},printers:{printer:`Stampante`,inUse:`In uso`,use:`Usa`,rename:`Rinomina`,remove:`Rimuovi`,removeTitle:`Rimuovere {name}?`,cancel:`Annulla`,none:`Nessuna stampante salvata`,name:`Nome`,namePlaceholder:`Stampante`,address:`Indirizzo della stampante`,addressPlaceholder:t,add:`Aggiungi stampante`,edit:`Modifica`,save:`Salva`,nameEmpty:`Inserisci un nome.`,addressEmpty:`Inserisci l’indirizzo della stampante.`,nameTaken:`Un’altra stampante ha già questo nome.`,addressTaken:`Un’altra stampante ha già questo indirizzo.`},files:{newFolder:`Nuova cartella`,rename:`Rinomina`,refresh:`Aggiorna`,name:`Nome`,move:`Sposta`,listView:`Elenco`,gridView:`Griglia`,removeFolderText:`Verrà eliminato anche tutto il suo contenuto. L’operazione non può essere annullata.`,removeFolderTitle:e=>`Eliminare ${e}?`,folderError:{empty:`Inserisci un nome.`,invalid:`Un nome non può contenere / né essere . o ..`,spaces:`Un nome non può iniziare o finire con uno spazio.`,long:`Un nome può avere al massimo 255 caratteri.`,taken:`In questa cartella c’è già un elemento con questo nome.`}},dashboard:{toolbar:`Layout della dashboard`,layout:`Layout`,edit:`Modifica layout`,save:`Salva layout`,cancel:`Annulla`,add:`Aggiungi widget`,addTitle:`Widget`,added:`Nella dashboard`,close:`Chiudi`,newLayout:`Nuovo layout`,rename:`Rinomina layout`,remove:`Elimina layout`,reset:`Ripristina predefinito`,create:`Crea`,apply:`Rinomina`,keep:`Mantieni`,removeAsk:e=>`Eliminare il layout «${e}»? L’operazione non può essere annullata.`,nameEmpty:`Inserisci un nome.`,nameTaken:`Esiste già un layout con questo nome.`,settings:e=>`Impostazioni di ${e}`,removeWidget:e=>`Rimuovi ${e}`,widget:e=>`${e}: trascina per spostare; le frecce spostano, Maiusc e frecce ridimensionano, Canc rimuove`,place:(e,t,n,r,i)=>`${e}: colonna ${t}, riga ${n}, ${r} per ${i}`,removed:e=>`${e} rimosso`,hint:`Trascina un widget per spostarlo e trascinane i bordi o gli angoli per ridimensionarlo. Tastiera: le frecce spostano, Maiusc e frecce ridimensionano, Canc rimuove.`,narrow:`Allarga la finestra per modificare il layout.`,empty:`Nessun widget in questo layout. Modifica il layout per aggiungerne.`,maximize:`Ingrandisci`,restore:`Ripristina`,layoutMenu:`Azioni del layout`}},fr:{common:{details:`Détails`,close:`Fermer`,back:`Retour`,notifications:`Notifications`,more:`Plus`,less:`Moins`,unknown:`Inconnu`},printers:{printer:`Imprimante`,inUse:`Utilisée`,use:`Utiliser`,rename:`Renommer`,remove:`Retirer`,removeTitle:`Retirer {name}\\xA0?`,cancel:`Annuler`,none:`Aucune imprimante enregistrée`,name:`Nom`,namePlaceholder:`Imprimante`,address:`Adresse de l’imprimante`,addressPlaceholder:t,add:`Ajouter une imprimante`,edit:`Modifier`,save:`Enregistrer`,nameEmpty:`Saisissez un nom.`,addressEmpty:`Saisissez l’adresse de l’imprimante.`,nameTaken:`Une autre imprimante porte déjà ce nom.`,addressTaken:`Une autre imprimante a déjà cette adresse.`},files:{newFolder:`Nouveau dossier`,rename:`Renommer`,refresh:`Actualiser`,name:`Nom`,move:`Déplacer`,listView:`Liste`,gridView:`Grille`,removeFolderText:`Tout son contenu est aussi supprimé. Cette action est irréversible.`,removeFolderTitle:e=>`Supprimer ${e}\\xA0?`,folderError:{empty:`Saisissez un nom.`,invalid:`Un nom ne peut pas contenir / ni être . ou ..`,spaces:`Un nom ne peut pas commencer ni finir par un espace.`,long:`Un nom compte au plus 255 caractères.`,taken:`Ce dossier contient déjà un élément portant ce nom.`}},dashboard:{toolbar:`Disposition du tableau de bord`,layout:`Disposition`,edit:`Modifier la disposition`,save:`Enregistrer la disposition`,cancel:`Annuler`,add:`Ajouter un widget`,addTitle:`Widgets`,added:`Sur le tableau de bord`,close:`Fermer`,newLayout:`Nouvelle disposition`,rename:`Renommer la disposition`,remove:`Supprimer la disposition`,reset:`Rétablir par défaut`,create:`Créer`,apply:`Renommer`,keep:`La conserver`,removeAsk:e=>`Supprimer la disposition «\\xA0${e}\\xA0»\\xA0? Cette action est irréversible.`,nameEmpty:`Saisissez un nom.`,nameTaken:`Une autre disposition porte déjà ce nom.`,settings:e=>`Paramètres de ${e}`,removeWidget:e=>`Retirer ${e}`,widget:e=>`${e}\\xA0: faites glisser pour déplacer\\xA0; les flèches déplacent, Maj et flèches redimensionnent, Suppr retire`,place:(e,t,n,r,i)=>`${e}\\xA0: colonne ${t}, ligne ${n}, ${r} × ${i}`,removed:e=>`Widget retiré\\xA0: ${e}`,hint:`Faites glisser un widget pour le déplacer, et ses bords ou ses coins pour le redimensionner. Clavier\\xA0: les flèches déplacent, Maj et flèches redimensionnent, Suppr retire.`,narrow:`Agrandissez la fenêtre pour modifier la disposition.`,empty:`Aucun widget dans cette disposition. Modifiez la disposition pour en ajouter.`,maximize:`Agrandir`,restore:`Restaurer`,layoutMenu:`Actions de la disposition`}}},Ep=()=>Tp[xp.value],em={en:{loading:`Loading…`,colourArea:`Colour area`,saturation:`Saturation`,brightness:`Brightness`,hue:`Hue`,accept:`Yes`,reject:`No`,choose:`Choose`,upload:`Upload`,cancel:`Cancel`,emptyMessage:`No available options`,emptyFilterMessage:`No results found`,emptySearchMessage:`No results found`,searchMessage:`{0} results are available`,selectionMessage:`{0} items selected`,emptySelectionMessage:`No selected item`,aria:{close:`Close`,previous:`Previous`,next:`Next`,firstPageLabel:`First Page`,lastPageLabel:`Last Page`,nextPageLabel:`Next Page`,prevPageLabel:`Previous Page`,selectRow:`Row Selected`,unselectRow:`Row Unselected`,showPassword:`Show password`,hidePassword:`Hide password`,clear:`Clear`,selectAll:`Select all`,unselectAll:`Unselect all`}},\"pt-BR\":{loading:`Carregando…`,colourArea:`Área de cor`,saturation:`Saturação`,brightness:`Brilho`,hue:`Matiz`,accept:`Confirmar`,reject:`Voltar`,choose:`Selecionar`,upload:`Enviar`,cancel:`Cancelar`,emptyMessage:`Nenhum item encontrado`,emptyFilterMessage:`Nenhum resultado para estes filtros`,emptySearchMessage:`Nenhum resultado encontrado`,searchMessage:`{0} resultados encontrados`,selectionMessage:`{0} itens selecionados`,emptySelectionMessage:`Nenhum item selecionado`,aria:{close:`Fechar`,previous:`Anterior`,next:`Próximo`,firstPageLabel:`Primeira página`,lastPageLabel:`Última página`,nextPageLabel:`Próxima página`,prevPageLabel:`Página anterior`,selectRow:`Selecionar linha`,unselectRow:`Desmarcar linha`,showPassword:`Mostrar senha`,hidePassword:`Ocultar senha`,clear:`Limpar`,selectAll:`Selecionar tudo`,unselectAll:`Desmarcar tudo`}},es:{loading:`Cargando…`,colourArea:`Área de color`,saturation:`Saturación`,brightness:`Brillo`,hue:`Matiz`,accept:`Confirmar`,reject:`Volver`,choose:`Seleccionar`,upload:`Subir`,cancel:`Cancelar`,emptyMessage:`No hay elementos`,emptyFilterMessage:`Ningún resultado con estos filtros`,emptySearchMessage:`No se encontraron resultados`,searchMessage:`{0} resultados encontrados`,selectionMessage:`{0} elementos seleccionados`,emptySelectionMessage:`Ningún elemento seleccionado`,aria:{close:`Cerrar`,previous:`Anterior`,next:`Siguiente`,firstPageLabel:`Primera página`,lastPageLabel:`Última página`,nextPageLabel:`Página siguiente`,prevPageLabel:`Página anterior`,selectRow:`Seleccionar fila`,unselectRow:`Deseleccionar fila`,showPassword:`Mostrar contraseña`,hidePassword:`Ocultar contraseña`,clear:`Borrar`,selectAll:`Seleccionar todo`,unselectAll:`Deseleccionar todo`}},de:{loading:`Wird geladen…`,colourArea:`Farbfeld`,saturation:`Sättigung`,brightness:`Helligkeit`,hue:`Farbton`,accept:`Bestätigen`,reject:`Zurück`,choose:`Auswählen`,upload:`Hochladen`,cancel:`Abbrechen`,emptyMessage:`Keine Einträge`,emptyFilterMessage:`Keine Ergebnisse für diese Filter`,emptySearchMessage:`Keine Ergebnisse gefunden`,searchMessage:`{0} Ergebnisse gefunden`,selectionMessage:`{0} Einträge ausgewählt`,emptySelectionMessage:`Kein Eintrag ausgewählt`,aria:{close:`Schließen`,previous:`Zurück`,next:`Weiter`,firstPageLabel:`Erste Seite`,lastPageLabel:`Letzte Seite`,nextPageLabel:`Nächste Seite`,prevPageLabel:`Vorherige Seite`,selectRow:`Zeile auswählen`,unselectRow:`Zeilenauswahl aufheben`,showPassword:`Passwort anzeigen`,hidePassword:`Passwort verbergen`,clear:`Leeren`,selectAll:`Alle auswählen`,unselectAll:`Alle abwählen`}},\"zh-CN\":{loading:`加载中…`,colourArea:`颜色区域`,saturation:`饱和度`,brightness:`亮度`,hue:`色相`,accept:`确定`,reject:`返回`,choose:`选择`,upload:`上传`,cancel:`取消`,emptyMessage:`没有项目`,emptyFilterMessage:`没有符合这些筛选条件的结果`,emptySearchMessage:`未找到结果`,searchMessage:`找到 {0} 个结果`,selectionMessage:`已选择 {0} 项`,emptySelectionMessage:`未选择任何项目`,aria:{close:`关闭`,previous:`上一个`,next:`下一个`,firstPageLabel:`第一页`,lastPageLabel:`最后一页`,nextPageLabel:`下一页`,prevPageLabel:`上一页`,selectRow:`选择行`,unselectRow:`取消选择行`,showPassword:`显示密码`,hidePassword:`隐藏密码`,clear:`清除`,selectAll:`全选`,unselectAll:`取消全选`}},pl:{loading:`Ładowanie…`,colourArea:`Obszar koloru`,saturation:`Nasycenie`,brightness:`Jasność`,hue:`Barwa`,accept:`Potwierdź`,reject:`Wróć`,choose:`Wybierz`,upload:`Wyślij`,cancel:`Anuluj`,emptyMessage:`Brak elementów`,emptyFilterMessage:`Brak wyników dla tych filtrów`,emptySearchMessage:`Nie znaleziono wyników`,searchMessage:`Znalezione wyniki: {0}`,selectionMessage:`Zaznaczone elementy: {0}`,emptySelectionMessage:`Nie zaznaczono żadnego elementu`,aria:{close:`Zamknij`,previous:`Poprzedni`,next:`Następny`,firstPageLabel:`Pierwsza strona`,lastPageLabel:`Ostatnia strona`,nextPageLabel:`Następna strona`,prevPageLabel:`Poprzednia strona`,selectRow:`Zaznacz wiersz`,unselectRow:`Odznacz wiersz`,showPassword:`Pokaż hasło`,hidePassword:`Ukryj hasło`,clear:`Wyczyść`,selectAll:`Zaznacz wszystko`,unselectAll:`Odznacz wszystko`}},cs:{loading:`Načítání…`,colourArea:`Barevná plocha`,saturation:`Sytost`,brightness:`Jas`,hue:`Odstín`,accept:`Potvrdit`,reject:`Zpět`,choose:`Vybrat`,upload:`Nahrát`,cancel:`Zrušit`,emptyMessage:`Žádné položky`,emptyFilterMessage:`Těmto filtrům nic neodpovídá`,emptySearchMessage:`Nic nenalezeno`,searchMessage:`Nalezené výsledky: {0}`,selectionMessage:`Vybrané položky: {0}`,emptySelectionMessage:`Není vybrána žádná položka`,aria:{close:`Zavřít`,previous:`Předchozí`,next:`Další`,firstPageLabel:`První stránka`,lastPageLabel:`Poslední stránka`,nextPageLabel:`Další stránka`,prevPageLabel:`Předchozí stránka`,selectRow:`Vybrat řádek`,unselectRow:`Zrušit výběr řádku`,showPassword:`Zobrazit heslo`,hidePassword:`Skrýt heslo`,clear:`Vymazat`,selectAll:`Vybrat vše`,unselectAll:`Zrušit výběr všech`}},ru:{loading:`Загрузка…`,colourArea:`Область цвета`,saturation:`Насыщенность`,brightness:`Яркость`,hue:`Оттенок`,accept:`Подтвердить`,reject:`Назад`,choose:`Выбрать`,upload:`Загрузить`,cancel:`Отмена`,emptyMessage:`Нет элементов`,emptyFilterMessage:`Ничего не найдено по этим фильтрам`,emptySearchMessage:`Ничего не найдено`,searchMessage:`Найдено результатов: {0}`,selectionMessage:`Выбрано элементов: {0}`,emptySelectionMessage:`Ничего не выбрано`,aria:{close:`Закрыть`,previous:`Предыдущий`,next:`Следующий`,firstPageLabel:`Первая страница`,lastPageLabel:`Последняя страница`,nextPageLabel:`Следующая страница`,prevPageLabel:`Предыдущая страница`,selectRow:`Выбрать строку`,unselectRow:`Снять выбор строки`,showPassword:`Показать пароль`,hidePassword:`Скрыть пароль`,clear:`Очистить`,selectAll:`Выбрать все`,unselectAll:`Снять выбор со всех`}},it:{loading:`Caricamento…`,colourArea:`Area colore`,saturation:`Saturazione`,brightness:`Luminosità`,hue:`Tonalità`,accept:`Conferma`,reject:`Indietro`,choose:`Seleziona`,upload:`Carica`,cancel:`Annulla`,emptyMessage:`Nessun elemento`,emptyFilterMessage:`Nessun risultato con questi filtri`,emptySearchMessage:`Nessun risultato trovato`,searchMessage:`{0} risultati trovati`,selectionMessage:`{0} elementi selezionati`,emptySelectionMessage:`Nessun elemento selezionato`,aria:{close:`Chiudi`,previous:`Precedente`,next:`Successivo`,firstPageLabel:`Prima pagina`,lastPageLabel:`Ultima pagina`,nextPageLabel:`Pagina successiva`,prevPageLabel:`Pagina precedente`,selectRow:`Seleziona riga`,unselectRow:`Deseleziona riga`,showPassword:`Mostra password`,hidePassword:`Nascondi password`,clear:`Cancella`,selectAll:`Seleziona tutto`,unselectAll:`Deseleziona tutto`}},fr:{loading:`Chargement…`,colourArea:`Zone de couleur`,saturation:`Saturation`,brightness:`Luminosité`,hue:`Teinte`,accept:`Confirmer`,reject:`Retour`,choose:`Sélectionner`,upload:`Envoyer`,cancel:`Annuler`,emptyMessage:`Aucun élément`,emptyFilterMessage:`Aucun résultat avec ces filtres`,emptySearchMessage:`Aucun résultat trouvé`,searchMessage:`{0} résultats trouvés`,selectionMessage:`{0} éléments sélectionnés`,emptySelectionMessage:`Aucun élément sélectionné`,aria:{close:`Fermer`,previous:`Précédent`,next:`Suivant`,firstPageLabel:`Première page`,lastPageLabel:`Dernière page`,nextPageLabel:`Page suivante`,prevPageLabel:`Page précédente`,selectRow:`Sélectionner la ligne`,unselectRow:`Désélectionner la ligne`,showPassword:`Afficher le mot de passe`,hidePassword:`Masquer le mot de passe`,clear:`Effacer`,selectAll:`Tout sélectionner`,unselectAll:`Tout désélectionner`}}};function tm(e){return em[e===void 0?xp.value:bp(e)??`en`]}var nm=/^\\s*@layer\\s+orca-host\\b/,rm=new WeakSet;function im(e){let t=e.getElementById(`orca-plugin-defaults`),n=t?.textContent;if(t&&n?.trim()&&!nm.test(n)){if(!e.getElementById(`oui-host-layer-order`)){let t=e.createElement(`style`);t.id=`oui-host-layer-order`,t.textContent=`@layer orca-host;`,(e.head??e.documentElement).prepend(t)}t.textContent=`@layer orca-host { ${n} }`}}var am=`teal`;function om(e,t=document.documentElement){t.classList.toggle(`orca-dark`,e===`dark`),t.dataset.orcaUiTheme=e,t.dataset.orcaUiAccent=am,t.style.colorScheme=e;let n=vp[e],r={...n,accent:n[am],accentSoft:n[am+`Soft`],accentSolid:n[am+`Solid`],onAccent:n[`on`+am[0].toUpperCase()+am.slice(1)]};for(let[e,n]of Object.entries(r))t.style.setProperty(`--oui-${e.replace(/[A-Z]/g,e=>`-`+e.toLowerCase())}`,n)}Y();var sm=[`data-tone`],cm=[`width`,`height`],lm=[`data-tone`,`width`,`height`],um=R({__name:`OuiIcon`,props:{icon:{},size:{},tone:{},tile:{type:Boolean},soft:{type:Boolean}},setup(e){return(t,n)=>e.tile?(B(),V(`span`,{key:0,class:`oui-tile`,\"data-tone\":e.tone??`neutral`,style:w_({width:(e.size??16)+12+`px`,height:(e.size??16)+12+`px`}),\"aria-hidden\":`true`},[(B(),V(`svg`,{class:`oui-icon`,width:e.size??16,height:e.size??16,viewBox:`0 0 24 24`,fill:`none`,stroke:`currentColor`,\"stroke-width\":`2`,\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,focusable:`false`},[(B(!0),V(K,null,Ea(e.icon,([e,t],n)=>(B(),H(Ca(e),ps({key:n},{ref_for:!0},t),null,16))),128))],8,cm))],12,sm)):(B(),V(`svg`,{key:1,class:`oui-icon`,\"data-tone\":e.tone,width:e.size??16,height:e.size??16,viewBox:`0 0 24 24`,fill:`none`,stroke:`currentColor`,\"stroke-width\":`2`,\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,\"aria-hidden\":`true`,focusable:`false`},[(B(!0),V(K,null,Ea(e.icon,([e,t],n)=>(B(),H(Ca(e),ps({key:n},{ref_for:!0},t),null,16))),128))],8,lm))}});Y();var dm={class:`oui-appbar`},fm=[`data-stacked`,`data-crowded`],pm={class:`oui-appbar-id`},mm={key:0,class:`oui-appbar-mark`,\"aria-hidden\":`true`},hm={class:`oui-appbar-name`},gm=[`aria-label`],_m=[`data-tab`,`id`,`aria-selected`,`tabindex`,`onClick`],vm={key:1,class:`oui-appbar-count oui-num`},ym=[`title`],bm={class:`oui-sr`},xm={key:1,class:`oui-appbar-status`},Sm={key:2,class:`oui-appbar-actions`},Cm=R({__name:`OuiAppBar`,props:{name:{},tabs:{},modelValue:{},tabsLabel:{}},emits:[`update:modelValue`],setup(e,{emit:t}){let n=e,r=t,i=N(),a=N(!1),o=N(!1),s;function c(e){let t=e.querySelector(`.oui-appbar-actions`);if(!t||!t.children.length)return 0;let n=parseFloat(getComputedStyle(t).columnGap)||0;return[...t.children].reduce((e,t)=>e+t.getBoundingClientRect().width,0)+n*(t.children.length-1)}function l(){let e=i.value;if(!e)return;let t=e=>e?.getBoundingClientRect().width??0,n=e=>[...e].reduce((e,n)=>e+t(n),0),r=getComputedStyle(e),s=parseFloat(r.columnGap)||0,l=e.querySelector(`.oui-appbar-status`),u=l?[...l.querySelectorAll(`:scope > .oui-status`)]:[],d=l?Math.min(160,n(u))+(l.childElementCount>u.length||!u.length?48:0):0,f=[t(e.querySelector(`.oui-appbar-id`)),n(e.querySelectorAll(`.oui-appbar-tab`)),d,c(e)].filter(Boolean),p=f.reduce((e,t)=>e+t,0)+s*Math.max(0,f.length-1)+(parseFloat(r.paddingLeft)||0)+(parseFloat(r.paddingRight)||0);a.value=p>e.clientWidth+.5;let m=u.reduce((e,n)=>{let r=n.querySelector(`.oui-status-label`);return e+t(n)+(r?Math.max(0,r.scrollWidth-r.clientWidth):0)},0),h=[t(e.querySelector(`.oui-appbar-id`)),m,c(e)].filter(Boolean);o.value=a.value&&h.reduce((e,t)=>e+t,0)+s*(Math.max(0,h.length-1)+ +!!e.querySelector(`:scope > .oui-spacer`))+(parseFloat(r.paddingLeft)||0)+(parseFloat(r.paddingRight)||0)>e.clientWidth+.5}function u(){if(l(),s&&i.value){s.disconnect(),s.observe(i.value);for(let e of i.value.querySelectorAll(`.oui-appbar-id, .oui-appbar-tab, .oui-appbar-status > *, .oui-appbar-actions`))s.observe(e)}}let d=0;function f(){d||=requestAnimationFrame(()=>{d=0,l()})}el(()=>{typeof ResizeObserver<`u`&&(s=new ResizeObserver(f)),u()}),nl(u),rl(()=>{s?.disconnect(),cancelAnimationFrame(d)});let p=J(()=>n.tabs?.some(e=>e.value===n.modelValue)?n.modelValue:n.tabs?.[0]?.value);function m(e){let t=n.tabs??[],i=t.findIndex(e=>e.value===p.value),a={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:t.length-1}[e.key];if(a==null||!t.length)return;e.preventDefault();let o=t[(a+t.length)%t.length];r(`update:modelValue`,o.value);let s=e.currentTarget;requestAnimationFrame(()=>s.querySelector(`[data-tab=\"${CSS.escape(o.value)}\"]`)?.focus())}return(t,n)=>(B(),V(`header`,dm,[U(`div`,{ref_key:`row`,ref:i,class:`oui-appbar-row`,\"data-stacked\":a.value||void 0,\"data-crowded\":o.value||void 0},[U(`div`,pm,[t.$slots.mark?(B(),V(`span`,mm,[z(t.$slots,`mark`)])):G(``,!0),U(`h1`,hm,j(e.name),1)]),e.tabs?.length?(B(),V(`nav`,{key:0,class:`oui-appbar-tabs`,role:`tablist`,\"aria-label\":e.tabsLabel??e.name,onKeydown:m},[(B(!0),V(K,null,Ea(e.tabs,t=>(B(),V(`button`,ps({key:t.value},{ref_for:!0},t.attrs,{type:`button`,role:`tab`,class:`oui-appbar-tab`,\"data-tab\":t.value,id:`oui-tab-`+t.value,\"aria-selected\":t.value===e.modelValue,tabindex:t.value===p.value?0:-1,onClick:e=>r(`update:modelValue`,t.value)}),[t.icon?(B(),H(um,{key:0,icon:t.icon,size:15},null,8,[`icon`])):G(``,!0),U(`span`,null,j(t.label),1),t.count==null?G(``,!0):(B(),V(`span`,vm,[n[0]||=U(`span`,{class:`oui-sr`},j(` `),-1),W(j(t.count),1)])),t.attention?(B(),V(`span`,{key:2,class:`oui-appbar-attention`,title:t.attention},[U(`span`,bm,`, `+j(t.attention),1)],8,ym)):G(``,!0)],16,_m))),128))],40,gm)):G(``,!0),n[1]||=U(`span`,{class:`oui-spacer`},null,-1),t.$slots.status?(B(),V(`div`,xm,[z(t.$slots,`status`)])):G(``,!0),t.$slots.actions?(B(),V(`div`,Sm,[z(t.$slots,`actions`)])):G(``,!0)],8,fm)]))}});async function wm(e,t){try{return await navigator.clipboard.writeText(e),!0}catch{}let n=document.activeElement instanceof HTMLElement?document.activeElement:null;try{let t=document.createElement(`textarea`);t.value=e,t.setAttribute(`readonly`,``),t.style.cssText=`position:fixed;top:0;left:0;opacity:0;pointer-events:none`,document.body.appendChild(t),t.select();let r=document.execCommand(`copy`);if(t.remove(),n?.focus({preventScroll:!0}),r)return!0}catch{n?.focus({preventScroll:!0})}let r=t&&getSelection();if(t&&r){let e=document.createRange();e.selectNodeContents(t),r.removeAllRanges(),r.addRange(e)}return!1}var Tm=[[`rect`,{x:3,y:3,width:18,height:18,rx:2}],[`path`,{d:`M3 12h9v9M12 3v9h9`}]],Em=[[`path`,{d:`M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z`}],[`path`,{d:`m3.3 7 8.7 5 8.7-5`}],[`path`,{d:`M12 22V12`}]],eh=[[`path`,{d:`M20 6 9 17l-5-5`}]],th=[[`path`,{d:`m9 18 6-6-6-6`}]],nh=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`M12 6v6l4 2`}]],rh=[[`rect`,{width:`14`,height:`14`,x:`8`,y:`8`,rx:`2`,ry:`2`}],[`path`,{d:`M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2`}]],ih=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`m15 9-6 6`}],[`path`,{d:`m9 9 6 6`}]],ah=[[`path`,{d:`M15 3h6v6`}],[`path`,{d:`M10 14 21 3`}],[`path`,{d:`M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6`}]],oh=[[`path`,{d:`M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z`}],[`path`,{d:`M14 2v5a1 1 0 0 0 1 1h5`}],[`path`,{d:`M10 9H8`}],[`path`,{d:`M16 13H8`}],[`path`,{d:`M16 17H8`}]],sh=[[`rect`,{width:`18`,height:`18`,x:`3`,y:`3`,rx:`2`}],[`path`,{d:`M3 9h18`}],[`path`,{d:`M3 15h18`}],[`path`,{d:`M9 3v18`}],[`path`,{d:`M15 3v18`}]],ch=[[`circle`,{cx:`12`,cy:`12`,r:`10`}],[`path`,{d:`M12 16v-4`}],[`path`,{d:`M12 8h.01`}]],lh=[[`path`,{d:`m11 6 1.5-1.5a5 5 0 0 1 8.415 3.51A5 5 0 0 1 19.5 11.5L18 13`}],[`path`,{d:`m13 18-1.5 1.5a5 5 0 0 1-8.415-3.51A5 5 0 0 1 4.5 12.5L6 11`}],[`path`,{d:`m9 15 6-6`}]],uh=[[`path`,{d:`M12 20h.01`}],[`path`,{d:`M8.5 16.429a5 5 0 0 1 7 0`}],[`path`,{d:`M5 12.859a10 10 0 0 1 5.17-2.69`}],[`path`,{d:`M19 12.859a10 10 0 0 0-2.007-1.523`}],[`path`,{d:`M2 8.82a15 15 0 0 1 4.177-2.643`}],[`path`,{d:`M22 8.82a15 15 0 0 0-11.288-3.764`}],[`path`,{d:`m2 2 20 20`}]],dh=[[`path`,{d:`M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8`}],[`path`,{d:`M21 3v5h-5`}],[`path`,{d:`M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16`}],[`path`,{d:`M8 16H3v5`}]],fh=[[`path`,{d:`m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3`}],[`path`,{d:`M12 9v4`}],[`path`,{d:`M12 17h.01`}]],ph=[[`path`,{d:`M18 6 6 18`}],[`path`,{d:`m6 6 12 12`}]];Y();var mh=[`open`],hh={class:`oui-details-summary`},gh={class:`oui-details-body`},_h={\"aria-live\":`polite`},vh=R({__name:`OuiDetails`,props:{label:{},text:{},copyLabel:{},copiedLabel:{},open:{type:Boolean}},emits:[`copied`],setup(e,{emit:t}){let n=e,r=t,i=N(),a=N(!1),o;async function s(){let e=await wm(n.text??i.value?.textContent??``,i.value);a.value=e,clearTimeout(o),o=setTimeout(()=>{a.value=!1},2e3),r(`copied`,e)}return rl(()=>clearTimeout(o)),(t,n)=>(B(),V(`details`,{class:`oui-details`,open:e.open||void 0},[U(`summary`,hh,[q(um,{icon:P(th),size:13},null,8,[`icon`]),U(`span`,null,j(e.label),1)]),U(`div`,gh,[U(`div`,{ref_key:`body`,ref:i,class:`oui-error-detail oui-details-text`},[z(t.$slots,`default`,{},()=>[W(j(e.text),1)])],512),e.copyLabel?(B(),V(`button`,{key:0,type:`button`,class:`oui-details-copy`,onClick:s},[q(um,{icon:a.value?P(eh):P(rh),size:13},null,8,[`icon`]),U(`span`,_h,j(a.value&&e.copiedLabel?e.copiedLabel:e.copyLabel),1)])):G(``,!0)])],8,mh))}});function yh(e,t){let n=N(!1),r;return L(e,e=>{clearTimeout(r);let i=t()??0;e&&i>0?r=setTimeout(()=>{n.value=!0},i):n.value=e},{immediate:!0}),rl(()=>clearTimeout(r)),n}Y(),Y();var bh=[`id`,`data-compact`,`data-open`,`data-dismissible`,`data-tone`,`role`],xh={class:`oui-banner-text`},Sh=[`id`],Ch={key:0,class:`oui-banner-actions`},wh=[`aria-expanded`,`aria-controls`],Th=[`aria-label`,`title`],Eh=R({__name:`OuiBanner`,props:{tone:{},title:{},icon:{},id:{},dismissible:{type:Boolean},dismissKey:{},closeLabel:{},show:{type:Boolean,default:!0},delay:{},details:{},detailsLabel:{},copyLabel:{},copiedLabel:{},compact:{type:Boolean},expanded:{type:Boolean},moreLabel:{},lessLabel:{}},emits:[`dismiss`],setup(e,{emit:t}){let n=e,r=t,i={info:`info`,warn:`warn`,error:`danger`,success:`success`,neutral:`neutral`},a={info:ch,warn:fh,error:ih,success:eh,neutral:ch},o=e=>`oui-banner:`+e;function s(e){if(!e)return!1;try{return sessionStorage.getItem(o(e))===`1`}catch{return!1}}function c(e){if(e)try{sessionStorage.removeItem(o(e))}catch{}}n.show||c(n.dismissKey);let l=N(n.show&&s(n.dismissKey)),u=yh(()=>n.show,()=>n.delay);L(()=>n.dismissKey,(e,t)=>{t&&t!==e&&c(t),l.value=s(e)}),L(()=>n.show,e=>{e||(c(n.dismissKey),l.value=!1)});let d=N(!!n.expanded);L(()=>n.expanded,e=>{d.value=!!e});let f=N(!1),p=ga(),m=N(),h,g;function _(){let e=m.value?.querySelector(`.oui-banner-text`);f.value=!!e&&[e,...e.children].some(e=>e.scrollWidth>e.clientWidth+1)}let v=0,y=()=>{cancelAnimationFrame(v),v=requestAnimationFrame(_)};function b(){h?.disconnect(),g?.disconnect(),h=g=void 0,cancelAnimationFrame(v)}L(()=>[n.compact,m.value],async([e,t])=>{b(),e&&t&&(await xi(),m.value===t&&n.compact&&(b(),typeof ResizeObserver<`u`&&(h=new ResizeObserver(y),h.observe(t)),typeof MutationObserver<`u`&&(g=new MutationObserver(_),g.observe(t,{subtree:!0,characterData:!0,childList:!0})),_()))},{flush:`post`}),rl(b);function x(){if(l.value=!0,n.dismissKey)try{sessionStorage.setItem(o(n.dismissKey),`1`)}catch{}r(`dismiss`)}return(t,r)=>e.show&&P(u)&&!l.value?(B(),V(`div`,{key:0,ref_key:`root`,ref:m,id:e.id,class:`oui-banner`,\"data-compact\":e.compact||void 0,\"data-open\":e.compact&&d.value||void 0,\"data-dismissible\":e.dismissible?t.$slots.actions||e.compact?`actions`:`text`:void 0,\"data-tone\":i[n.tone??`info`],role:n.tone===`error`?`alert`:`status`},[q(um,{class:`oui-banner-icon`,icon:e.icon??a[n.tone??`info`],size:16,tone:i[n.tone??`info`]},null,8,[`icon`,`tone`]),U(`p`,xh,[U(`strong`,null,j(e.title),1),r[1]||=W(` `,-1),t.$slots.default?(B(),V(`span`,{key:0,id:P(p),class:`oui-banner-body`},[z(t.$slots,`default`)],8,Sh)):G(``,!0)]),t.$slots.actions||e.compact&&t.$slots.default&&(f.value||d.value)?(B(),V(`div`,Ch,[z(t.$slots,`actions`),e.compact&&t.$slots.default&&(f.value||d.value)?(B(),V(`button`,{key:0,type:`button`,class:`oui-banner-more`,\"aria-expanded\":d.value,\"aria-controls\":P(p),\"data-test\":`banner-more`,onClick:r[0]||=e=>d.value=!d.value},j(d.value?e.lessLabel??P(Ep)().common.less:e.moreLabel??P(Ep)().common.more),9,wh)):G(``,!0)])):G(``,!0),e.details||t.$slots.details?(B(),H(vh,{key:1,class:`oui-banner-details`,label:e.detailsLabel??P(Ep)().common.details,text:e.details,\"copy-label\":e.copyLabel,\"copied-label\":e.copiedLabel},{default:I(()=>[t.$slots.details?z(t.$slots,`details`,{},void 0,void 0,0):G(``,!0)]),_:3},8,[`label`,`text`,`copy-label`,`copied-label`])):G(``,!0),e.dismissible?(B(),V(`button`,{key:2,type:`button`,class:`oui-banner-close`,\"aria-label\":e.closeLabel??P(Ep)().common.close,title:e.closeLabel??P(Ep)().common.close,onClick:x},[q(um,{icon:P(ph),size:14},null,8,[`icon`])],8,Th)):G(``,!0)],8,bh)):G(``,!0)}});Y();var eg=[`data-boxed`,`open`],tg={class:`oui-disclosure-summary`},ng={class:`oui-disclosure-head`},rg={class:`oui-disclosure-title`},ig={key:1,class:`oui-disclosure-meta oui-meta`},ag={class:`oui-disclosure-body`},og=R({__name:`OuiDisclosure`,props:function(e,t){return!e||!t?e||t:x(e)&&x(t)?e.concat(t):_({},ao(e),ao(t))}({title:{},meta:{},icon:{},boxed:{type:Boolean}},{open:{type:Boolean,default:!1},openModifiers:{}}),emits:[`update:open`],setup(e){let t=so(e,`open`);return(n,r)=>(B(),V(`details`,{class:`oui-disclosure`,\"data-boxed\":e.boxed||void 0,open:t.value||void 0,onToggle:r[0]||=e=>t.value=e.target.open},[U(`summary`,tg,[U(`span`,ng,[q(um,{class:`oui-disclosure-chevron`,icon:P(th),size:14},null,8,[`icon`]),e.icon?(B(),H(um,{key:0,icon:e.icon,size:15},null,8,[`icon`])):G(``,!0),U(`span`,rg,[z(n.$slots,`title`,{},()=>[W(j(e.title),1)])]),e.meta||n.$slots.meta?(B(),V(`span`,ig,[z(n.$slots,`meta`,{},()=>[W(j(e.meta),1)])])):G(``,!0)])]),U(`div`,ag,[z(n.$slots,`default`)])],40,eg))}});Y();var sg=[`data-state`,`data-compact`,`role`,`aria-busy`],cg=[`src`],lg={key:1,class:`oui-empty-mark`},ug={class:`oui-empty-text`},dg={class:`oui-strong`},fg={key:0,class:`oui-meta`},pg={key:3,class:`oui-row`},mg=R({__name:`OuiEmpty`,props:{title:{},text:{},icon:{},tone:{},image:{},state:{},compact:{type:Boolean},delay:{},details:{},detailsLabel:{},copyLabel:{},copiedLabel:{}},setup(e){let t=e,n=yh(()=>!0,()=>t.delay),r={empty:Em,error:ih,offline:uh};return(t,i)=>P(n)?(B(),V(`div`,{key:0,class:`oui-empty`,\"data-state\":e.state??`empty`,\"data-compact\":e.compact||void 0,role:e.state===`error`?`alert`:void 0,\"aria-busy\":e.state===`loading`||void 0},[e.image&&e.state!==`loading`?(B(),V(`img`,{key:0,class:`oui-empty-image`,src:e.image,alt:``,width:`144`,height:`144`,draggable:`false`},null,8,cg)):e.state===`loading`?(B(),V(`span`,lg,[...i[0]||=[U(`span`,{class:`oui-empty-spin`},null,-1)]])):(B(),H(um,{key:2,tile:``,tone:e.state===`error`?`danger`:e.state===`offline`?`neutral`:e.tone??`neutral`,icon:e.icon??r[e.state??`empty`],size:e.compact?18:22},null,8,[`tone`,`icon`,`size`])),U(`div`,ug,[U(`p`,dg,j(e.title),1),e.text||t.$slots.default?(B(),V(`p`,fg,[z(t.$slots,`default`,{},()=>[W(j(e.text),1)])])):G(``,!0)]),t.$slots.actions?(B(),V(`div`,pg,[z(t.$slots,`actions`)])):G(``,!0),e.details||t.$slots.details?(B(),H(vh,{key:4,class:`oui-empty-details`,label:e.detailsLabel??P(Ep)().common.details,text:e.details,\"copy-label\":e.copyLabel,\"copied-label\":e.copiedLabel},{default:I(()=>[t.$slots.details?z(t.$slots,`details`,{},void 0,void 0,0):G(``,!0)]),_:3},8,[`label`,`text`,`copy-label`,`copied-label`])):G(``,!0)],8,sg)):G(``,!0)}});Y();var hg={chevronDown:`M3.5 5.25 7 8.75 10.5 5.25`,chevronUp:`M3.5 8.75 7 5.25 10.5 8.75`,angleDown:`M4.5 5.85 7 8.15 9.5 5.85`,angleUp:`M4.5 8.15 7 5.85 9.5 8.15`,check:`M1.45 7.2 5.2 10.9 12.55 3.1`,minus:`M2.1 7h9.8`,times:`M3.5 3.5l7 7M10.5 3.5l-7 7`,timesCircle:`M7 1.2a5.8 5.8 0 1 1 0 11.6A5.8 5.8 0 1 1 7 1.2M4.9 4.9l4.2 4.2M9.1 4.9 4.9 9.1`,spinner:`M7 1.2A5.8 5.8 0 1 1 1.2 7`,search:`M6.3 1.4a4.9 4.9 0 1 1 0 9.8 4.9 4.9 0 1 1 0-9.8M9.8 9.8l2.8 2.8`,eye:`M1.4 7s2-4.2 5.6-4.2 5.6 4.2 5.6 4.2-2 4.2-5.6 4.2S1.4 7 1.4 7M7 5a2 2 0 1 1 0 4 2 2 0 1 1 0-4`,eyeOff:`M1.4 7s2-4.2 5.6-4.2 5.6 4.2 5.6 4.2-2 4.2-5.6 4.2S1.4 7 1.4 7M7 5a2 2 0 1 1 0 4 2 2 0 1 1 0-4M2.4 11.6 11.6 2.4`,sort:`M2.4 4.8 4.6 2.6 6.8 4.8M4.6 2.6v8.8M7.2 9.2l2.2 2.2 2.2-2.2M9.4 11.4V2.6`,sortUp:`M2.4 4.8 4.6 2.6 6.8 4.8M4.6 2.6v8.8M8.2 6h1.6M8.2 8.7h2.6M8.2 11.4h3.7`,sortDown:`M2.4 9.2 4.6 11.4 6.8 9.2M4.6 11.4V2.6M8.2 2.6h3.7M8.2 5.3h2.6M8.2 8h1.6`},gg={chevronDown:1.2,chevronUp:1.2,angleDown:1.15,angleUp:1.15,check:1.2},_g=(e,t)=>t<13&&gg[e]||1.05;Y();var vg=[`data-glyph`,`width`,`height`,`stroke-width`],yg=[`d`],bg=R({__name:`Glyph`,props:{name:{},size:{default:14}},setup(e){return(t,n)=>(B(),V(`svg`,{class:`oui-glyph`,\"data-glyph\":e.name,width:e.size,height:e.size,viewBox:`0 0 14 14`,fill:`none`,stroke:`currentColor`,\"stroke-width\":P(_g)(e.name,e.size),\"stroke-linecap\":`round`,\"stroke-linejoin\":`round`,\"aria-hidden\":`true`,focusable:`false`},[U(`path`,{d:P(hg)[e.name]},null,8,yg)],8,vg))}});function xg(e){var t,n,r=``;if(typeof e==`string`||typeof e==`number`)r+=e;else if(typeof e==`object`){if(Array.isArray(e)){var i=e.length;for(t=0;t<i;t++)e[t]&&(n=xg(e[t]))&&(r&&(r+=` `),r+=n)}else for(n in e)e[n]&&(r&&(r+=` `),r+=n)}return r}var Sg=(e,t)=>{let n=Array(e.length+t.length);for(let t=0;t<e.length;t++)n[t]=e[t];for(let r=0;r<t.length;r++)n[e.length+r]=t[r];return n},Cg=(e=new Map,t=null,n)=>({nextPart:e,validators:t,classGroupId:n}),wg=`-`,Tg=[],Eg=`arbitrary..`,e_=e=>{let t=r_(e),{conflictingClassGroups:n,conflictingClassGroupModifiers:r}=e;return{getClassGroupId:e=>{if(e.startsWith(`[`)&&e.endsWith(`]`))return n_(e);let n=e.split(wg);return t_(n,+(n[0]===``&&n.length>1),t)},getConflictingClassGroupIds:(e,t)=>{if(t){let t=r[e],i=n[e];return t?i?Sg(i,t):t:i||Tg}return n[e]||Tg}}},t_=(e,t,n)=>{if(e.length-t===0)return n.classGroupId;let r=e[t],i=n.nextPart.get(r);if(i){let n=t_(e,t+1,i);if(n)return n}let a=n.validators;if(a===null)return;let o=t===0?e.join(wg):e.slice(t).join(wg),s=a.length;for(let e=0;e<s;e++){let t=a[e];if(t.validator(o))return t.classGroupId}},n_=e=>e.slice(1,-1).indexOf(`:`)===-1?void 0:(()=>{let t=e.slice(1,-1),n=t.indexOf(`:`),r=t.slice(0,n);return r?Eg+r:void 0})(),r_=e=>{let{theme:t,classGroups:n}=e;return i_(n,t)},i_=(e,t)=>{let n=Cg();for(let r in e)a_(e[r],n,r,t);return n},a_=(e,t,n,r)=>{let i=e.length;for(let a=0;a<i;a++)o_(e[a],t,n,r)},o_=(e,t,n,r)=>{typeof e==`string`?s_(e,t,n):typeof e==`function`?c_(e,t,n,r):l_(e,t,n,r)},s_=(e,t,n)=>{let r=e===``?t:u_(t,e);r.classGroupId=n},c_=(e,t,n,r)=>{d_(e)?a_(e(r),t,n,r):(t.validators===null&&(t.validators=[]),t.validators.push({classGroupId:n,validator:e}))},l_=(e,t,n,r)=>{let i=Object.entries(e),a=i.length;for(let e=0;e<a;e++){let[a,o]=i[e];a_(o,u_(t,a),n,r)}},u_=(e,t)=>{let n=e,r=t.split(wg),i=r.length;for(let e=0;e<i;e++){let t=r[e],i=n.nextPart.get(t);i||(i=Cg(),n.nextPart.set(t,i)),n=i}return n},d_=e=>`isThemeGetter`in e&&e.isThemeGetter===!0,f_=e=>{if(e<1)return{get:()=>void 0,set:()=>{}};let t=0,n=Object.create(null),r=Object.create(null),i=(i,a)=>{n[i]=a,++t>e&&(t=0,r=n,n=Object.create(null))};return{get(e){let t=n[e];if(t!==void 0)return t;if((t=r[e])!==void 0)return i(e,t),t},set(e,t){e in n?n[e]=t:i(e,t)}}},p_=`!`,m_=`:`,h_=[],g_=(e,t,n,r,i)=>({modifiers:e,hasImportantModifier:t,baseClassName:n,maybePostfixModifierPosition:r,isExternal:i}),__=e=>{let{prefix:t,experimentalParseClassName:n}=e,r=e=>{let t=[],n=0,r=0,i=0,a,o=e.length;for(let s=0;s<o;s++){let c=e[s];if(n===0&&r===0){if(c===m_){t.push(e.slice(i,s)),i=s+1;continue}if(c===`/`){a=s;continue}}if(c===`[`)n++;else if(c===`]`)n--;else if(c===`(`)r++;else if(c===`)`)r--;else if(c===`\\\\`)s++;else if(c===`\"`||c===`'`)for(;++s<o;){let t=e[s];if(t===`\\\\`)s++;else if(t===c)break}}let s=t.length===0?e:e.slice(i),c=s,l=!1;s.endsWith(p_)?(c=s.slice(0,-1),l=!0):s.startsWith(p_)&&(c=s.slice(1),l=!0);let u=l&&s.startsWith(p_)?1:0,d=a&&a>i?a-i-u:void 0;return g_(t,l,c,d)};if(t){let e=t+m_,n=r;r=t=>t.startsWith(e)?n(t.slice(e.length)):g_(h_,!1,t,void 0,!0)}if(n){let e=r;r=t=>n({className:t,parseClassName:e})}return r},v_=e=>{let t=new Map;return e.orderSensitiveModifiers.forEach((e,n)=>{t.set(e,1e6+n)}),e=>{let n=[],r=[];for(let i=0;i<e.length;i++){let a=e[i],o=a[0]===`[`,s=t.has(a);o||s?(r.length>0&&(r.sort(),n.push(...r),r=[]),n.push(a)):r.push(a)}return r.length>0&&(r.sort(),n.push(...r)),n}},y_=e=>{let t=Object.create(null),n=e.postfixLookupClassGroups;if(n)for(let e=0;e<n.length;e++)t[n[e]]=!0;return t},b_=/\\s+/,x_=(e,t)=>{let{parseClassName:n,getClassGroupId:r,getConflictingClassGroupIds:i,sortModifiers:a,postfixLookupClassGroupIds:o}=t,s=[],c=e.trim().split(b_),l=``;for(let e=c.length-1;e>=0;--e){let t=c[e],{isExternal:u,modifiers:d,hasImportantModifier:f,baseClassName:p,maybePostfixModifierPosition:m}=n(t);if(u){l=t+(l.length>0?` `+l:l);continue}let h=!!m,g;if(h){g=r(p.substring(0,m));let e=g&&o[g]?r(p):void 0;e&&e!==g&&(g=e,h=!1)}else g=r(p);if(!g){if(!h||!(g=r(p))){l=t+(l.length>0?` `+l:l);continue}h=!1}let _=d.length===0?``:d.length===1?d[0]:a(d).join(`:`),v=f?_+p_:_,y=v+g;if(s.indexOf(y)>-1)continue;s.push(y);let b=i(g,h);for(let e=0;e<b.length;++e){let t=b[e];s.push(v+t)}l=t+(l.length>0?` `+l:l)}return l},S_=(...e)=>{let t=0,n,r,i=``;for(;t<e.length;)(n=e[t++])&&(r=C_(n))&&(i&&(i+=` `),i+=r);return i},C_=e=>{if(typeof e==`string`)return e;let t,n=``;for(let r=0;r<e.length;r++)e[r]&&(t=C_(e[r]))&&(n&&(n+=` `),n+=t);return n},n=(e,...t)=>{let n,r,i,a,o=o=>(n=(e=>({cache:f_(e.cacheSize),parseClassName:__(e),sortModifiers:v_(e),postfixLookupClassGroupIds:y_(e),...e_(e)}))(t.reduce((e,t)=>t(e),e())),r=n.cache.get,i=n.cache.set,a=s,s(o)),s=e=>{let t=r(e);if(t)return t;let a=x_(e,n);return i(e,a),a};return a=o,(...e)=>a(S_(...e))},T_=[],E_=e=>{let t=t=>t[e]||T_;return t.isThemeGetter=!0,t.themeKey=e,t},e1=/^\\[(?:(\\w[\\w-]*):)?(.+)\\]$/i,t1=/^\\((?:(\\w[\\w-]*):)?(.+)\\)$/i,n1=/^\\d+(?:\\.\\d+)?\\/\\d+(?:\\.\\d+)?$/,r1=/^(\\d+(\\.\\d+)?)?(xs|sm|md|lg|xl)$/,i1=/\\d+(%|px|r?em|[sdl]?v([hwib]|min|max)|pt|pc|in|cm|mm|Q|cap|ch|ex|r?lh|cq(w|h|i|b|min|max))|\\b(calc|min|max|clamp)\\(.+\\)|^--spacing\\(.+\\)|^0$/,a1=/^[+-]?(?:\\d*\\.)?\\d+(?:[eE][+-]?\\d+)?(?:r?ic|r(?:cap|ch|ex))$/,o1=/^(rgba?|hsla?|hwb|(ok)?(lab|lch)|color-mix|color|light-dark|contrast-color|device-cmyk|--alpha)\\(.+\\)$/i,s1=/^(?:_*[+-]?(?:\\d|\\.\\d)|[\\w-]+\\(|_*(?:inherit|initial|revert(?:-layer)?|unset)_*$)/i,c1=/^(inset_)?-?((\\d+)?\\.?(\\d+)[a-z]+|0)_-?((\\d+)?\\.?(\\d+)[a-z]+|0)/,l1=/^(url|image|image-set|cross-fade|element|(repeating-)?(linear|radial|conic)-gradient)\\(.+\\)$/,u1=e=>n1.test(e),X=e=>!!e&&!Number.isNaN(Number(e)),d1=e=>!!e&&Number.isInteger(Number(e)),f1=e=>e.endsWith(`%`)&&X(e.slice(0,-1)),p1=e=>r1.test(e),m1=()=>!0,h1=e=>(i1.test(e)||a1.test(e))&&!o1.test(e),g1=e=>s1.test(e)&&!o1.test(e),_1=()=>!1,v1=e=>c1.test(e),y1=e=>l1.test(e),b1=e=>!Z(e)&&!Q(e),x1=e=>e.startsWith(`@container`)&&(e[10]===`/`&&e[11]!==void 0||e[11]===`s`&&e[16]!==void 0&&e.startsWith(`-size/`,10)||e[11]===`n`&&e[18]!==void 0&&e.startsWith(`-normal/`,10)),S1=e=>f0(e,g0,_1),Z=e=>e1.test(e),C1=e=>f0(e,_0,h1),w1=e=>f0(e,v0,g1),T1=e=>f0(e,y0,X),E1=e=>f0(e,x0,m1),e0=e=>f0(e,b0,_1),t0=e=>f0(e,m0,_1),n0=e=>f0(e,h0,y1),r0=e=>f0(e,S0,v1),Q=e=>t1.test(e),i0=e=>p0(e,_0),a0=e=>p0(e,v0,!0),o0=e=>p0(e,b0),s0=e=>p0(e,m0),c0=e=>p0(e,g0),l0=e=>p0(e,h0),u0=e=>p0(e,S0,!0),d0=e=>p0(e,x0,!0),f0=(e,t,n)=>{let r=e1.exec(e);return r?r[1]?t(r[1]):n(r[2]):!1},p0=(e,t,n=!1)=>{let r=t1.exec(e);return r?r[1]?t(r[1]):n:!1},m0=e=>e===`position`||e===`percentage`,h0=e=>e===`image`||e===`url`,g0=e=>e===`length`||e===`size`||e===`bg-size`,_0=e=>e===`length`,v0=e=>e!==`color`,y0=e=>e===`number`,b0=e=>e===`family-name`,x0=e=>e===`number`||e===`weight`,S0=e=>e===`shadow`,C0=n(()=>{let e=E_(`color`),t=E_(`font`),n=E_(`text`),r=E_(`font-weight`),i=E_(`tracking`),a=E_(`leading`),o=E_(`breakpoint`),s=E_(`container`),c=E_(`spacing`),l=E_(`radius`),u=E_(`shadow`),d=E_(`inset-shadow`),f=E_(`text-shadow`),p=E_(`drop-shadow`),m=E_(`blur`),h=E_(`perspective`),g=E_(`aspect`),_=E_(`ease`),v=E_(`animate`),y=()=>[`auto`,`avoid`,`all`,`avoid-page`,`page`,`left`,`right`,`column`],b=()=>[`center`,`top`,`bottom`,`left`,`right`,`top-left`,`left-top`,`top-right`,`right-top`,`bottom-right`,`right-bottom`,`bottom-left`,`left-bottom`],x=()=>[...b(),Q,Z],S=()=>[`auto`,`hidden`,`clip`,`visible`,`scroll`],ee=()=>[`auto`,`contain`,`none`],C=()=>[Q,Z,c],w=()=>[u1,`full`,`auto`,...C()],T=()=>[d1,`none`,`subgrid`,Q,Z],te=()=>[`auto`,{span:[`full`,d1,Q,Z]},d1,Q,Z],E=()=>[d1,`auto`,Q,Z],ne=()=>[`auto`,`min`,`max`,`fr`,X,Q,Z],re=()=>[`start`,`end`,`center`,`between`,`around`,`evenly`,`stretch`,`baseline`,`center-safe`,`end-safe`],ie=()=>[`start`,`end`,`center`,`stretch`,`center-safe`,`end-safe`],ae=()=>[`auto`,...C()],oe=()=>[u1,`auto`,`full`,`dvw`,`dvh`,`lvw`,`lvh`,`svw`,`svh`,`min`,`max`,`fit`,...C()],se=()=>[s,u1,`screen`,`full`,`dvw`,`lvw`,`svw`,`min`,`max`,`fit`,...C()],ce=()=>[u1,`screen`,`full`,`lh`,`dvh`,`lvh`,`svh`,`min`,`max`,`fit`,...C()],D=()=>[e,Q,Z],le=()=>[...b(),s0,t0,{position:[Q,Z]}],ue=()=>[`no-repeat`,{repeat:[``,`x`,`y`,`space`,`round`]}],de=()=>[`auto`,`cover`,`contain`,c0,S1,{size:[Q,Z]}],fe=()=>[f1,i0,C1],O=()=>[``,`none`,`full`,l,Q,Z],k=()=>[``,X,i0,C1],pe=()=>[`solid`,`dashed`,`dotted`,`double`],A=()=>[`normal`,`multiply`,`screen`,`overlay`,`darken`,`lighten`,`color-dodge`,`color-burn`,`hard-light`,`soft-light`,`difference`,`exclusion`,`hue`,`saturation`,`color`,`luminosity`],me=()=>[X,f1,a0,w1],he=()=>[``,`none`,m,Q,Z],ge=()=>[`none`,X,Q,Z],_e=()=>[`none`,X,Q,Z],ve=()=>[X,Q,Z],ye=()=>[u1,`full`,...C()];return{cacheSize:500,theme:{animate:[`spin`,`ping`,`pulse`,`bounce`],aspect:[`video`],blur:[p1],breakpoint:[p1],color:[m1],container:[p1],\"drop-shadow\":[p1],ease:[`in`,`out`,`in-out`],font:[b1],\"font-weight\":[`thin`,`extralight`,`light`,`normal`,`medium`,`semibold`,`bold`,`extrabold`,`black`],\"inset-shadow\":[p1],leading:[`none`,`tight`,`snug`,`normal`,`relaxed`,`loose`],perspective:[`dramatic`,`near`,`normal`,`midrange`,`distant`,`none`],radius:[p1],shadow:[p1],spacing:[`px`,X],text:[p1],\"text-shadow\":[p1],tracking:[`tighter`,`tight`,`normal`,`wide`,`wider`,`widest`]},classGroups:{aspect:[{aspect:[`auto`,`square`,u1,Z,Q,g]}],container:[`container`],\"container-type\":[{\"@container\":[``,`normal`,`size`,Q,Z]}],\"container-named\":[x1],columns:[{columns:[X,`auto`,Z,Q,s]}],\"break-after\":[{\"break-after\":y()}],\"break-before\":[{\"break-before\":y()}],\"break-inside\":[{\"break-inside\":[`auto`,`avoid`,`avoid-page`,`avoid-column`]}],\"box-decoration\":[{\"box-decoration\":[`slice`,`clone`]}],box:[{box:[`border`,`content`]}],display:[`block`,`inline-block`,`inline`,`flex`,`inline-flex`,`table`,`inline-table`,`table-caption`,`table-cell`,`table-column`,`table-column-group`,`table-footer-group`,`table-header-group`,`table-row-group`,`table-row`,`flow-root`,`grid`,`inline-grid`,`contents`,`list-item`,`hidden`],sr:[`sr-only`],\"not-sr\":[`not-sr-only`],float:[{float:[`right`,`left`,`none`,`start`,`end`]}],clear:[{clear:[`left`,`right`,`both`,`none`,`start`,`end`]}],isolation:[`isolate`,`isolation-auto`],contain:[{contain:[`none`,`content`,`strict`,Q,Z]}],\"contain-size\":[{contain:[`size`,`inline-size`]}],\"contain-layout\":[`contain-layout`],\"contain-paint\":[`contain-paint`],\"contain-style\":[`contain-style`],\"object-fit\":[{object:[`contain`,`cover`,`fill`,`none`,`scale-down`]}],\"object-position\":[{object:x()}],overflow:[{overflow:S()}],\"overflow-x\":[{\"overflow-x\":S()}],\"overflow-y\":[{\"overflow-y\":S()}],overscroll:[{overscroll:ee()}],\"overscroll-x\":[{\"overscroll-x\":ee()}],\"overscroll-y\":[{\"overscroll-y\":ee()}],position:[`static`,`fixed`,`absolute`,`relative`,`sticky`],inset:[{inset:w()}],\"inset-x\":[{\"inset-x\":w()}],\"inset-y\":[{\"inset-y\":w()}],start:[{\"inset-s\":w(),start:w()}],end:[{\"inset-e\":w(),end:w()}],\"inset-bs\":[{\"inset-bs\":w()}],\"inset-be\":[{\"inset-be\":w()}],top:[{top:w()}],right:[{right:w()}],bottom:[{bottom:w()}],left:[{left:w()}],visibility:[`visible`,`invisible`,`collapse`],z:[{z:[d1,`auto`,Q,Z]}],basis:[{basis:[u1,`full`,`auto`,s,...C()]}],\"flex-direction\":[{flex:[`row`,`row-reverse`,`col`,`col-reverse`]}],\"flex-wrap\":[{flex:[`nowrap`,`wrap`,`wrap-reverse`]}],flex:[{flex:[X,u1,`auto`,`initial`,`none`,Q,Z]}],grow:[{grow:[``,X,Q,Z]}],shrink:[{shrink:[``,X,Q,Z]}],order:[{order:[d1,`first`,`last`,`none`,Q,Z]}],\"grid-cols\":[{\"grid-cols\":T()}],\"col-start-end\":[{col:te()}],\"col-start\":[{\"col-start\":E()}],\"col-end\":[{\"col-end\":E()}],\"grid-rows\":[{\"grid-rows\":T()}],\"row-start-end\":[{row:te()}],\"row-start\":[{\"row-start\":E()}],\"row-end\":[{\"row-end\":E()}],\"grid-flow\":[{\"grid-flow\":[`row`,`col`,`dense`,`row-dense`,`col-dense`]}],\"auto-cols\":[{\"auto-cols\":ne()}],\"auto-rows\":[{\"auto-rows\":ne()}],gap:[{gap:C()}],\"gap-x\":[{\"gap-x\":C()}],\"gap-y\":[{\"gap-y\":C()}],\"justify-content\":[{justify:[...re(),`normal`]}],\"justify-items\":[{\"justify-items\":[...ie(),`normal`]}],\"justify-self\":[{\"justify-self\":[`auto`,...ie()]}],\"align-content\":[{content:[`normal`,...re()]}],\"align-items\":[{items:[...ie(),{baseline:[``,`last`]}]}],\"align-self\":[{self:[`auto`,...ie(),{baseline:[``,`last`]}]}],\"place-content\":[{\"place-content\":re()}],\"place-items\":[{\"place-items\":[...ie(),`baseline`]}],\"place-self\":[{\"place-self\":[`auto`,...ie()]}],p:[{p:C()}],px:[{px:C()}],py:[{py:C()}],ps:[{ps:C()}],pe:[{pe:C()}],pbs:[{pbs:C()}],pbe:[{pbe:C()}],pt:[{pt:C()}],pr:[{pr:C()}],pb:[{pb:C()}],pl:[{pl:C()}],m:[{m:ae()}],mx:[{mx:ae()}],my:[{my:ae()}],ms:[{ms:ae()}],me:[{me:ae()}],mbs:[{mbs:ae()}],mbe:[{mbe:ae()}],mt:[{mt:ae()}],mr:[{mr:ae()}],mb:[{mb:ae()}],ml:[{ml:ae()}],\"space-x\":[{\"space-x\":C()}],\"space-x-reverse\":[`space-x-reverse`],\"space-y\":[{\"space-y\":C()}],\"space-y-reverse\":[`space-y-reverse`],size:[{size:oe()}],\"inline-size\":[{inline:[`auto`,...se()]}],\"min-inline-size\":[{\"min-inline\":[`auto`,...se()]}],\"max-inline-size\":[{\"max-inline\":[`none`,...se()]}],\"block-size\":[{block:[`auto`,...ce()]}],\"min-block-size\":[{\"min-block\":[`auto`,...ce()]}],\"max-block-size\":[{\"max-block\":[`none`,...ce()]}],w:[{w:[s,`screen`,...oe()]}],\"min-w\":[{\"min-w\":[s,`screen`,`none`,...oe()]}],\"max-w\":[{\"max-w\":[s,`screen`,`none`,`prose`,{screen:[o]},...oe()]}],h:[{h:[`screen`,`lh`,...oe()]}],\"min-h\":[{\"min-h\":[`screen`,`lh`,`none`,...oe()]}],\"max-h\":[{\"max-h\":[`screen`,`lh`,`none`,...oe()]}],\"font-size\":[{text:[`base`,n,i0,C1]}],\"font-smoothing\":[`antialiased`,`subpixel-antialiased`],\"font-style\":[`italic`,`not-italic`],\"font-weight\":[{font:[r,d0,E1]}],\"font-stretch\":[{\"font-stretch\":[`ultra-condensed`,`extra-condensed`,`condensed`,`semi-condensed`,`normal`,`semi-expanded`,`expanded`,`extra-expanded`,`ultra-expanded`,f1,Q,Z]}],\"font-family\":[{font:[o0,e0,t]}],\"font-features\":[{\"font-features\":[Q,Z]}],\"fvn-normal\":[`normal-nums`],\"fvn-ordinal\":[`ordinal`],\"fvn-slashed-zero\":[`slashed-zero`],\"fvn-figure\":[`lining-nums`,`oldstyle-nums`],\"fvn-spacing\":[`proportional-nums`,`tabular-nums`],\"fvn-fraction\":[`diagonal-fractions`,`stacked-fractions`],tracking:[{tracking:[i,Q,Z]}],\"line-clamp\":[{\"line-clamp\":[X,`none`,Q,Z]}],leading:[{leading:[`none`,a,...C()]}],\"list-image\":[{\"list-image\":[`none`,Q,Z]}],\"list-style-position\":[{list:[`inside`,`outside`]}],\"list-style-type\":[{list:[`disc`,`decimal`,`none`,Q,Z]}],\"text-alignment\":[{text:[`left`,`center`,`right`,`justify`,`start`,`end`]}],\"placeholder-color\":[{placeholder:D()}],\"text-color\":[{text:D()}],\"text-decoration\":[`underline`,`overline`,`line-through`,`no-underline`],\"text-decoration-style\":[{decoration:[...pe(),`wavy`]}],\"text-decoration-thickness\":[{decoration:[X,`from-font`,`auto`,i0,s0,C1]}],\"text-decoration-color\":[{decoration:D()}],\"underline-offset\":[{\"underline-offset\":[X,`auto`,Q,Z]}],\"text-transform\":[`uppercase`,`lowercase`,`capitalize`,`normal-case`],\"text-overflow\":[`text-ellipsis`,`text-clip`],truncate:[`truncate`],\"text-wrap\":[{text:[`wrap`,`nowrap`,`balance`,`pretty`]}],indent:[{indent:C()}],\"tab-size\":[{tab:[d1,Q,Z]}],\"vertical-align\":[{align:[`baseline`,`top`,`middle`,`bottom`,`text-top`,`text-bottom`,`sub`,`super`,Q,Z]}],whitespace:[{whitespace:[`normal`,`nowrap`,`pre`,`pre-line`,`pre-wrap`,`break-spaces`]}],break:[{break:[`normal`,`words`,`all`,`keep`]}],wrap:[{wrap:[`break-word`,`anywhere`,`normal`]}],hyphens:[{hyphens:[`none`,`manual`,`auto`]}],content:[{content:[`none`,Q,Z]}],\"bg-attachment\":[{bg:[`fixed`,`local`,`scroll`]}],\"bg-clip\":[{\"bg-clip\":[`border`,`padding`,`content`,`text`]}],\"bg-origin\":[{\"bg-origin\":[`border`,`padding`,`content`]}],\"bg-position\":[{bg:le()}],\"bg-repeat\":[{bg:ue()}],\"bg-size\":[{bg:de()}],\"bg-image\":[{bg:[`none`,{linear:[{to:[`t`,`tr`,`r`,`br`,`b`,`bl`,`l`,`tl`]},d1,Q,Z],radial:[``,Q,Z],conic:[``,d1,Q,Z]},l0,n0]}],\"bg-color\":[{bg:D()}],\"gradient-from-pos\":[{from:fe()}],\"gradient-via-pos\":[{via:fe()}],\"gradient-to-pos\":[{to:fe()}],\"gradient-from\":[{from:D()}],\"gradient-via\":[{via:D()}],\"gradient-to\":[{to:D()}],rounded:[{rounded:O()}],\"rounded-s\":[{\"rounded-s\":O()}],\"rounded-e\":[{\"rounded-e\":O()}],\"rounded-t\":[{\"rounded-t\":O()}],\"rounded-r\":[{\"rounded-r\":O()}],\"rounded-b\":[{\"rounded-b\":O()}],\"rounded-l\":[{\"rounded-l\":O()}],\"rounded-ss\":[{\"rounded-ss\":O()}],\"rounded-se\":[{\"rounded-se\":O()}],\"rounded-ee\":[{\"rounded-ee\":O()}],\"rounded-es\":[{\"rounded-es\":O()}],\"rounded-tl\":[{\"rounded-tl\":O()}],\"rounded-tr\":[{\"rounded-tr\":O()}],\"rounded-br\":[{\"rounded-br\":O()}],\"rounded-bl\":[{\"rounded-bl\":O()}],\"border-w\":[{border:k()}],\"border-w-x\":[{\"border-x\":k()}],\"border-w-y\":[{\"border-y\":k()}],\"border-w-s\":[{\"border-s\":k()}],\"border-w-e\":[{\"border-e\":k()}],\"border-w-bs\":[{\"border-bs\":k()}],\"border-w-be\":[{\"border-be\":k()}],\"border-w-t\":[{\"border-t\":k()}],\"border-w-r\":[{\"border-r\":k()}],\"border-w-b\":[{\"border-b\":k()}],\"border-w-l\":[{\"border-l\":k()}],\"divide-x\":[{\"divide-x\":k()}],\"divide-x-reverse\":[`divide-x-reverse`],\"divide-y\":[{\"divide-y\":k()}],\"divide-y-reverse\":[`divide-y-reverse`],\"border-style\":[{border:[...pe(),`hidden`,`none`]}],\"divide-style\":[{divide:[...pe(),`hidden`,`none`]}],\"border-color\":[{border:D()}],\"border-color-x\":[{\"border-x\":D()}],\"border-color-y\":[{\"border-y\":D()}],\"border-color-s\":[{\"border-s\":D()}],\"border-color-e\":[{\"border-e\":D()}],\"border-color-bs\":[{\"border-bs\":D()}],\"border-color-be\":[{\"border-be\":D()}],\"border-color-t\":[{\"border-t\":D()}],\"border-color-r\":[{\"border-r\":D()}],\"border-color-b\":[{\"border-b\":D()}],\"border-color-l\":[{\"border-l\":D()}],\"divide-color\":[{divide:D()}],\"outline-style\":[{outline:[...pe(),`none`,`hidden`]}],\"outline-offset\":[{\"outline-offset\":[X,Q,Z]}],\"outline-w\":[{outline:[``,X,i0,C1]}],\"outline-color\":[{outline:D()}],shadow:[{shadow:[``,`inner`,`none`,u,u0,r0]}],\"shadow-color\":[{shadow:D()}],\"inset-shadow\":[{\"inset-shadow\":[`none`,d,u0,r0]}],\"inset-shadow-color\":[{\"inset-shadow\":D()}],\"ring-w\":[{ring:k()}],\"ring-w-inset\":[`ring-inset`],\"ring-color\":[{ring:D()}],\"ring-offset-w\":[{\"ring-offset\":[X,C1]}],\"ring-offset-color\":[{\"ring-offset\":D()}],\"inset-ring-w\":[{\"inset-ring\":k()}],\"inset-ring-color\":[{\"inset-ring\":D()}],\"text-shadow\":[{\"text-shadow\":[`none`,f,u0,r0]}],\"text-shadow-color\":[{\"text-shadow\":D()}],opacity:[{opacity:[X,Q,Z]}],\"mix-blend\":[{\"mix-blend\":[...A(),`plus-darker`,`plus-lighter`]}],\"bg-blend\":[{\"bg-blend\":A()}],\"mask-clip\":[{\"mask-clip\":[`border`,`padding`,`content`,`fill`,`stroke`,`view`]},`mask-no-clip`],\"mask-composite\":[{mask:[`add`,`subtract`,`intersect`,`exclude`]}],\"mask-image-linear-pos\":[{\"mask-linear\":[X,Q,Z]}],\"mask-image-linear-from-pos\":[{\"mask-linear-from\":me()}],\"mask-image-linear-to-pos\":[{\"mask-linear-to\":me()}],\"mask-image-linear-from-color\":[{\"mask-linear-from\":D()}],\"mask-image-linear-to-color\":[{\"mask-linear-to\":D()}],\"mask-image-t-from-pos\":[{\"mask-t-from\":me()}],\"mask-image-t-to-pos\":[{\"mask-t-to\":me()}],\"mask-image-t-from-color\":[{\"mask-t-from\":D()}],\"mask-image-t-to-color\":[{\"mask-t-to\":D()}],\"mask-image-r-from-pos\":[{\"mask-r-from\":me()}],\"mask-image-r-to-pos\":[{\"mask-r-to\":me()}],\"mask-image-r-from-color\":[{\"mask-r-from\":D()}],\"mask-image-r-to-color\":[{\"mask-r-to\":D()}],\"mask-image-b-from-pos\":[{\"mask-b-from\":me()}],\"mask-image-b-to-pos\":[{\"mask-b-to\":me()}],\"mask-image-b-from-color\":[{\"mask-b-from\":D()}],\"mask-image-b-to-color\":[{\"mask-b-to\":D()}],\"mask-image-l-from-pos\":[{\"mask-l-from\":me()}],\"mask-image-l-to-pos\":[{\"mask-l-to\":me()}],\"mask-image-l-from-color\":[{\"mask-l-from\":D()}],\"mask-image-l-to-color\":[{\"mask-l-to\":D()}],\"mask-image-x-from-pos\":[{\"mask-x-from\":me()}],\"mask-image-x-to-pos\":[{\"mask-x-to\":me()}],\"mask-image-x-from-color\":[{\"mask-x-from\":D()}],\"mask-image-x-to-color\":[{\"mask-x-to\":D()}],\"mask-image-y-from-pos\":[{\"mask-y-from\":me()}],\"mask-image-y-to-pos\":[{\"mask-y-to\":me()}],\"mask-image-y-from-color\":[{\"mask-y-from\":D()}],\"mask-image-y-to-color\":[{\"mask-y-to\":D()}],\"mask-image-radial\":[{\"mask-radial\":[Q,Z]}],\"mask-image-radial-from-pos\":[{\"mask-radial-from\":me()}],\"mask-image-radial-to-pos\":[{\"mask-radial-to\":me()}],\"mask-image-radial-from-color\":[{\"mask-radial-from\":D()}],\"mask-image-radial-to-color\":[{\"mask-radial-to\":D()}],\"mask-image-radial-shape\":[{mask:[`circle`,`ellipse`]}],\"mask-image-radial-size\":[{\"mask-radial\":[{closest:[`side`,`corner`],farthest:[`side`,`corner`]}]}],\"mask-image-radial-pos\":[{\"mask-radial-at\":x()}],\"mask-image-conic-pos\":[{\"mask-conic\":[X,Q,Z]}],\"mask-image-conic-from-pos\":[{\"mask-conic-from\":me()}],\"mask-image-conic-to-pos\":[{\"mask-conic-to\":me()}],\"mask-image-conic-from-color\":[{\"mask-conic-from\":D()}],\"mask-image-conic-to-color\":[{\"mask-conic-to\":D()}],\"mask-mode\":[{mask:[`alpha`,`luminance`,`match`]}],\"mask-origin\":[{\"mask-origin\":[`border`,`padding`,`content`,`fill`,`stroke`,`view`]}],\"mask-position\":[{mask:le()}],\"mask-repeat\":[{mask:ue()}],\"mask-size\":[{mask:de()}],\"mask-type\":[{\"mask-type\":[`alpha`,`luminance`]}],\"mask-image\":[{mask:[`none`,Q,Z]}],filter:[{filter:[``,`none`,Q,Z]}],blur:[{blur:he()}],brightness:[{brightness:[X,Q,Z]}],contrast:[{contrast:[X,Q,Z]}],\"drop-shadow\":[{\"drop-shadow\":[``,`none`,p,u0,r0]}],\"drop-shadow-color\":[{\"drop-shadow\":D()}],grayscale:[{grayscale:[``,X,Q,Z]}],\"hue-rotate\":[{\"hue-rotate\":[X,Q,Z]}],invert:[{invert:[``,X,Q,Z]}],saturate:[{saturate:[X,Q,Z]}],sepia:[{sepia:[``,X,Q,Z]}],\"backdrop-filter\":[{\"backdrop-filter\":[``,`none`,Q,Z]}],\"backdrop-blur\":[{\"backdrop-blur\":he()}],\"backdrop-brightness\":[{\"backdrop-brightness\":[X,Q,Z]}],\"backdrop-contrast\":[{\"backdrop-contrast\":[X,Q,Z]}],\"backdrop-grayscale\":[{\"backdrop-grayscale\":[``,X,Q,Z]}],\"backdrop-hue-rotate\":[{\"backdrop-hue-rotate\":[X,Q,Z]}],\"backdrop-invert\":[{\"backdrop-invert\":[``,X,Q,Z]}],\"backdrop-opacity\":[{\"backdrop-opacity\":[X,Q,Z]}],\"backdrop-saturate\":[{\"backdrop-saturate\":[X,Q,Z]}],\"backdrop-sepia\":[{\"backdrop-sepia\":[``,X,Q,Z]}],\"border-collapse\":[{border:[`collapse`,`separate`]}],\"border-spacing\":[{\"border-spacing\":C()}],\"border-spacing-x\":[{\"border-spacing-x\":C()}],\"border-spacing-y\":[{\"border-spacing-y\":C()}],\"table-layout\":[{table:[`auto`,`fixed`]}],caption:[{caption:[`top`,`bottom`]}],transition:[{transition:[``,`all`,`colors`,`opacity`,`shadow`,`transform`,`none`,Q,Z]}],\"transition-behavior\":[{transition:[`normal`,`discrete`]}],duration:[{duration:[X,`initial`,Q,Z]}],ease:[{ease:[`linear`,`initial`,_,Q,Z]}],delay:[{delay:[X,Q,Z]}],animate:[{animate:[`none`,v,Q,Z]}],backface:[{backface:[`hidden`,`visible`]}],perspective:[{perspective:[h,Q,Z]}],\"perspective-origin\":[{\"perspective-origin\":x()}],rotate:[{rotate:ge()}],\"rotate-x\":[{\"rotate-x\":ge()}],\"rotate-y\":[{\"rotate-y\":ge()}],\"rotate-z\":[{\"rotate-z\":ge()}],scale:[{scale:_e()}],\"scale-x\":[{\"scale-x\":_e()}],\"scale-y\":[{\"scale-y\":_e()}],\"scale-z\":[{\"scale-z\":_e()}],\"scale-3d\":[`scale-3d`],skew:[{skew:ve()}],\"skew-x\":[{\"skew-x\":ve()}],\"skew-y\":[{\"skew-y\":ve()}],transform:[{transform:[Q,Z,``,`none`,`gpu`,`cpu`]}],\"transform-origin\":[{origin:x()}],\"transform-style\":[{transform:[`3d`,`flat`]}],\"transform-box\":[{transform:[`content`,`border`,`fill`,`stroke`,`view`]}],translate:[{translate:ye()}],\"translate-x\":[{\"translate-x\":ye()}],\"translate-y\":[{\"translate-y\":ye()}],\"translate-z\":[{\"translate-z\":ye()}],\"translate-none\":[`translate-none`],\"translate-3d\":[`translate-3d`],zoom:[{zoom:[d1,Q,Z]}],accent:[{accent:D()}],appearance:[{appearance:[`none`,`auto`]}],\"caret-color\":[{caret:D()}],\"color-scheme\":[{scheme:[`normal`,`dark`,`light`,`light-dark`,`only-dark`,`only-light`]}],cursor:[{cursor:[`auto`,`default`,`pointer`,`wait`,`text`,`move`,`help`,`not-allowed`,`none`,`context-menu`,`progress`,`cell`,`crosshair`,`vertical-text`,`alias`,`copy`,`no-drop`,`grab`,`grabbing`,`all-scroll`,`col-resize`,`row-resize`,`n-resize`,`e-resize`,`s-resize`,`w-resize`,`ne-resize`,`nw-resize`,`se-resize`,`sw-resize`,`ew-resize`,`ns-resize`,`nesw-resize`,`nwse-resize`,`zoom-in`,`zoom-out`,Q,Z]}],\"field-sizing\":[{\"field-sizing\":[`fixed`,`content`]}],\"pointer-events\":[{\"pointer-events\":[`auto`,`none`]}],resize:[{resize:[`none`,``,`y`,`x`]}],\"scroll-behavior\":[{scroll:[`auto`,`smooth`]}],\"scrollbar-thumb-color\":[{\"scrollbar-thumb\":D()}],\"scrollbar-track-color\":[{\"scrollbar-track\":D()}],\"scrollbar-gutter\":[{\"scrollbar-gutter\":[`auto`,`stable`,`both`]}],\"scrollbar-w\":[{scrollbar:[`auto`,`thin`,`none`]}],\"scroll-m\":[{\"scroll-m\":C()}],\"scroll-mx\":[{\"scroll-mx\":C()}],\"scroll-my\":[{\"scroll-my\":C()}],\"scroll-ms\":[{\"scroll-ms\":C()}],\"scroll-me\":[{\"scroll-me\":C()}],\"scroll-mbs\":[{\"scroll-mbs\":C()}],\"scroll-mbe\":[{\"scroll-mbe\":C()}],\"scroll-mt\":[{\"scroll-mt\":C()}],\"scroll-mr\":[{\"scroll-mr\":C()}],\"scroll-mb\":[{\"scroll-mb\":C()}],\"scroll-ml\":[{\"scroll-ml\":C()}],\"scroll-p\":[{\"scroll-p\":C()}],\"scroll-px\":[{\"scroll-px\":C()}],\"scroll-py\":[{\"scroll-py\":C()}],\"scroll-ps\":[{\"scroll-ps\":C()}],\"scroll-pe\":[{\"scroll-pe\":C()}],\"scroll-pbs\":[{\"scroll-pbs\":C()}],\"scroll-pbe\":[{\"scroll-pbe\":C()}],\"scroll-pt\":[{\"scroll-pt\":C()}],\"scroll-pr\":[{\"scroll-pr\":C()}],\"scroll-pb\":[{\"scroll-pb\":C()}],\"scroll-pl\":[{\"scroll-pl\":C()}],\"snap-align\":[{snap:[`start`,`end`,`center`,`align-none`]}],\"snap-stop\":[{snap:[`normal`,`always`]}],\"snap-type\":[{snap:[`none`,`x`,`y`,`both`]}],\"snap-strictness\":[{snap:[`mandatory`,`proximity`]}],touch:[{touch:[`auto`,`none`,`manipulation`]}],\"touch-x\":[{\"touch-pan\":[`x`,`left`,`right`]}],\"touch-y\":[{\"touch-pan\":[`y`,`up`,`down`]}],\"touch-pz\":[`touch-pinch-zoom`],select:[{select:[`none`,`text`,`all`,`auto`]}],\"will-change\":[{\"will-change\":[`auto`,`scroll`,`contents`,`transform`,Q,Z]}],fill:[{fill:[`none`,...D()]}],\"stroke-w\":[{stroke:[X,i0,C1,T1]}],stroke:[{stroke:[`none`,...D()]}],\"forced-color-adjust\":[{\"forced-color-adjust\":[`auto`,`none`]}]},conflictingClassGroups:{\"container-named\":[`container-type`],overflow:[`overflow-x`,`overflow-y`],overscroll:[`overscroll-x`,`overscroll-y`],inset:[`inset-x`,`inset-y`,`inset-bs`,`inset-be`,`start`,`end`,`top`,`right`,`bottom`,`left`],\"inset-x\":[`start`,`end`,`right`,`left`],\"inset-y\":[`inset-bs`,`inset-be`,`top`,`bottom`],flex:[`basis`,`grow`,`shrink`],gap:[`gap-x`,`gap-y`],\"place-content\":[`align-content`,`justify-content`],\"place-items\":[`align-items`,`justify-items`],\"place-self\":[`align-self`,`justify-self`],p:[`px`,`py`,`ps`,`pe`,`pbs`,`pbe`,`pt`,`pr`,`pb`,`pl`],px:[`ps`,`pe`,`pr`,`pl`],py:[`pbs`,`pbe`,`pt`,`pb`],m:[`mx`,`my`,`ms`,`me`,`mbs`,`mbe`,`mt`,`mr`,`mb`,`ml`],mx:[`ms`,`me`,`mr`,`ml`],my:[`mbs`,`mbe`,`mt`,`mb`],size:[`w`,`h`],\"font-size\":[`leading`],\"fvn-normal\":[`fvn-ordinal`,`fvn-slashed-zero`,`fvn-figure`,`fvn-spacing`,`fvn-fraction`],\"fvn-ordinal\":[`fvn-normal`],\"fvn-slashed-zero\":[`fvn-normal`],\"fvn-figure\":[`fvn-normal`],\"fvn-spacing\":[`fvn-normal`],\"fvn-fraction\":[`fvn-normal`],\"line-clamp\":[`display`,`overflow`],truncate:[`text-overflow`,`overflow`,`overflow-x`,`overflow-y`,`whitespace`],sr:`not-sr.position.size.w.h.p.px.py.ps.pe.pbs.pbe.pt.pr.pb.pl.m.mx.my.ms.me.mbs.mbe.mt.mr.mb.ml.overflow.overflow-x.overflow-y.whitespace`.split(`.`),\"not-sr\":[`sr`],rounded:[`rounded-s`,`rounded-e`,`rounded-t`,`rounded-r`,`rounded-b`,`rounded-l`,`rounded-ss`,`rounded-se`,`rounded-ee`,`rounded-es`,`rounded-tl`,`rounded-tr`,`rounded-br`,`rounded-bl`],\"rounded-s\":[`rounded-ss`,`rounded-es`],\"rounded-e\":[`rounded-se`,`rounded-ee`],\"rounded-t\":[`rounded-tl`,`rounded-tr`],\"rounded-r\":[`rounded-tr`,`rounded-br`],\"rounded-b\":[`rounded-br`,`rounded-bl`],\"rounded-l\":[`rounded-tl`,`rounded-bl`],\"border-spacing\":[`border-spacing-x`,`border-spacing-y`],\"border-w\":[`border-w-x`,`border-w-y`,`border-w-s`,`border-w-e`,`border-w-bs`,`border-w-be`,`border-w-t`,`border-w-r`,`border-w-b`,`border-w-l`],\"border-w-x\":[`border-w-s`,`border-w-e`,`border-w-r`,`border-w-l`],\"border-w-y\":[`border-w-bs`,`border-w-be`,`border-w-t`,`border-w-b`],\"border-color\":[`border-color-x`,`border-color-y`,`border-color-s`,`border-color-e`,`border-color-bs`,`border-color-be`,`border-color-t`,`border-color-r`,`border-color-b`,`border-color-l`],\"border-color-x\":[`border-color-s`,`border-color-e`,`border-color-r`,`border-color-l`],\"border-color-y\":[`border-color-bs`,`border-color-be`,`border-color-t`,`border-color-b`],\"mask-image-x-from-pos\":[`mask-image-r-from-pos`,`mask-image-l-from-pos`],\"mask-image-x-to-pos\":[`mask-image-r-to-pos`,`mask-image-l-to-pos`],\"mask-image-x-from-color\":[`mask-image-r-from-color`,`mask-image-l-from-color`],\"mask-image-x-to-color\":[`mask-image-r-to-color`,`mask-image-l-to-color`],\"mask-image-y-from-pos\":[`mask-image-t-from-pos`,`mask-image-b-from-pos`],\"mask-image-y-to-pos\":[`mask-image-t-to-pos`,`mask-image-b-to-pos`],\"mask-image-y-from-color\":[`mask-image-t-from-color`,`mask-image-b-from-color`],\"mask-image-y-to-color\":[`mask-image-t-to-color`,`mask-image-b-to-color`],translate:[`translate-x`,`translate-y`,`translate-none`],\"translate-none\":[`translate`,`translate-x`,`translate-y`,`translate-z`,`translate-3d`],\"translate-x\":[`translate-none`],\"translate-y\":[`translate-none`],\"translate-z\":[`translate-none`],\"translate-3d\":[`translate-none`],\"scroll-m\":[`scroll-mx`,`scroll-my`,`scroll-ms`,`scroll-me`,`scroll-mbs`,`scroll-mbe`,`scroll-mt`,`scroll-mr`,`scroll-mb`,`scroll-ml`],\"scroll-mx\":[`scroll-ms`,`scroll-me`,`scroll-mr`,`scroll-ml`],\"scroll-my\":[`scroll-mbs`,`scroll-mbe`,`scroll-mt`,`scroll-mb`],\"scroll-p\":[`scroll-px`,`scroll-py`,`scroll-ps`,`scroll-pe`,`scroll-pbs`,`scroll-pbe`,`scroll-pt`,`scroll-pr`,`scroll-pb`,`scroll-pl`],\"scroll-px\":[`scroll-ps`,`scroll-pe`,`scroll-pr`,`scroll-pl`],\"scroll-py\":[`scroll-pbs`,`scroll-pbe`,`scroll-pt`,`scroll-pb`],contain:[`contain-size`,`contain-layout`,`contain-paint`,`contain-style`],\"contain-size\":[`contain`],\"contain-layout\":[`contain`],\"contain-paint\":[`contain`],\"contain-style\":[`contain`],touch:[`touch-x`,`touch-y`,`touch-pz`],\"touch-x\":[`touch`],\"touch-y\":[`touch`],\"touch-pz\":[`touch`]},conflictingClassGroupModifiers:{\"font-size\":[`leading`]},postfixLookupClassGroups:[`container-type`],orderSensitiveModifiers:[`*`,`**`,`after`,`backdrop`,`before`,`details-content`,`file`,`first-letter`,`first-line`,`marker`,`placeholder`,`selection`]}}),w0=(...e)=>C0(function(){for(var e,t,n=0,r=``,i=arguments.length;n<i;n++)(e=arguments[n])&&(t=xg(e))&&(r&&(r+=` `),r+=t);return r}(e));function T0(e,t){if(Object.is(e,t))return!0;if(e===null||t===null||typeof e!=`object`||typeof t!=`object`)return!1;if(e instanceof Date||t instanceof Date)return e instanceof Date&&t instanceof Date&&e.getTime()===t.getTime();let n=Object.keys(e);return n.length===Object.keys(t).length&&n.every(n=>n in t&&T0(e[n],t[n]))}Y();var E0={key:2,class:`oui-btn-label`},ev=R({inheritAttrs:!1,__name:`Button`,props:{label:{},severity:{},size:{},variant:{},text:{type:Boolean},outlined:{type:Boolean},link:{type:Boolean},rounded:{type:Boolean},loading:{type:Boolean},disabled:{type:Boolean,default:void 0},fluid:{type:Boolean},type:{default:`button`},as:{default:`button`}},setup(e){let t=e,n=ro(),r=no(),i=J(()=>t.disabled===void 0?t.loading:t.disabled),a=J(()=>!t.label&&!!r.icon&&!r.default),o=J(()=>w0(`oui-btn`,t.severity&&t.severity!==`primary`&&`oui-btn-${t.severity}`,t.variant&&`oui-btn-${t.variant}`,{\"oui-btn-text\":t.text,\"oui-btn-outlined\":t.outlined,\"oui-btn-link\":t.link,\"oui-btn-rounded\":t.rounded,\"oui-btn-sm\":t.size===`small`,\"oui-btn-icon-only\":a.value,\"oui-btn-loading\":t.loading,\"oui-btn-fluid\":t.fluid},n.class));return(t,r)=>(B(),H(Ca(e.as),ps(P(n),{class:o.value,type:e.as===`button`?e.type:void 0,disabled:i.value||void 0,\"aria-label\":P(n)[`aria-label`]??(e.label||void 0)}),{default:I(()=>[z(t.$slots,`default`,{},()=>[e.loading?(B(),H(bg,{key:0,name:`spinner`,class:`oui-btn-icon`})):z(t.$slots,`icon`,{class:`oui-btn-icon`},void 0,void 0,1),e.label?(B(),V(`span`,E0,j(e.label),1)):G(``,!0)])]),_:3},16,[`class`,`type`,`disabled`,`aria-label`]))}});function tv(e,t){return function(e,t,n){return function(e,t){return[n=>{let r=ia(t,n);if(r||r===null)return r;throw Error(`Injection \\`${t.toString()}\\` not found. Component must be used within ${Array.isArray(e)?`one of the following components: ${e.join(`, `)}`:`\\`${e}\\``}`)},e=>(ra(t,e),e)]}(t,Symbol.for(`reka-ui@${e}:${n??(typeof t==`string`?`${t}Context`:t.join(`/`))}`))}(nv,e,t)}var nv,rv=e((()=>{Y(),nv=`2.13.1`}));function iv(e){return typeof e==`string`&&!e.includes(`-`)}function av(e,t){let n=t.disabled;return n!=null&&n!==!1&&t[`aria-disabled`]===void 0&&t.ariaDisabled===void 0&&iv(e)&&e!==`template`&&!ov.includes(e)?`true`:void 0}var ov,sv=e((()=>{ov=[`button`,`input`,`select`,`textarea`,`fieldset`,`option`,`optgroup`]}));function cv(){let e=document.activeElement;if(e==null)return null;for(;e!=null&&e.shadowRoot!=null&&e.shadowRoot.activeElement!=null;)e=e.shadowRoot.activeElement;return e}function lv(e,t,n){let r=n.originalEvent.target,i=new CustomEvent(e,{bubbles:!1,cancelable:!0,detail:n});t&&r.addEventListener(e,t,{once:!0}),r.dispatchEvent(i)}function uv(e){return Array.isArray(e)?e:[e]}var dv,fv,pv,mv,hv,gv=e((()=>{Y(),dv=typeof window<`u`&&typeof document<`u`,typeof WorkerGlobalScope<`u`&&globalThis instanceof WorkerGlobalScope,fv=e=>e!==void 0,pv=Object.prototype.toString,mv=e=>pv.call(e)===`[object Object]`,hv=function(){var e,t;return dv&&!!((e=window)!=null&&(e=e.navigator)!=null&&e.userAgent)&&(/iP(?:ad|hone|od)/.test(window.navigator.userAgent)||((t=window)==null||(t=t.navigator)==null?void 0:t.maxTouchPoints)>2&&/iPad|Macintosh/.test(window?.navigator.userAgent))}()}));function _v(e){let t=gn(e);return t?.$el??t}function vv(...e){let t=J(()=>{let t=uv(gn(e[0])).filter(e=>e!=null);return t.every(e=>typeof e!=`string`)?t:void 0});return function(e,t,n){return L(e,t,{...n,immediate:!0})}(()=>[t.value?.map(e=>_v(e))??[xv].filter(e=>e!=null),uv(gn(t.value?e[1]:e[0])),uv(P(t.value?e[2]:e[1])),gn(t.value?e[3]:e[2])],([e,t,n,r],i,a)=>{if(!e?.length||!t?.length||!n?.length)return;let o=mv(r)?{...r}:r,s=e.flatMap(e=>t.flatMap(t=>n.map(n=>((e,t,n,r)=>(e.addEventListener(t,n,r),()=>e.removeEventListener(t,n,r)))(e,t,n,o))));a(()=>{s.forEach(e=>e())})},{flush:`post`})}function yv(...e){let t,n,r={};e.length===3?(t=e[0],n=e[1],r=e[2]):e.length===2?typeof e[1]==`object`?(t=!0,n=e[0],r=e[1]):(t=e[0],n=e[1]):(t=!0,n=e[0]);let{target:i=xv,eventName:a=`keydown`,passive:o=!1,dedupe:s=!1}=r,c=function(e){return typeof e==`function`?e:typeof e==`string`?t=>t.key===e:Array.isArray(e)?t=>e.includes(t.key):()=>!0}(t);return vv(i,a,e=>{e.repeat&&gn(s)||c(e)&&n(e)},o)}function bv(e,t,n,r={}){var i,a;let{clone:o=!1,passive:s=!1,eventName:c,deep:l=!1,defaultValue:u,shouldEmit:d}=r,f=mu(),p=n||f?.emit||(f==null||(i=f.$emit)==null?void 0:i.bind(f))||(f==null||(a=f.proxy)==null||(a=a.$emit)==null?void 0:a.bind(f?.proxy)),m=c;t||=`modelValue`,m||=`update:${t.toString()}`;let h=e=>o?typeof o==`function`?o(e):function(e){return JSON.parse(JSON.stringify(e))}(e):e,g=()=>fv(e[t])?h(e[t]):u,_=e=>{d?d(e)&&p(m,e):p(m,e)};if(s){let n=N(g()),r=!1;return L(()=>e[t],e=>{r||(r=!0,n.value=h(e),xi(()=>r=!1))}),L(n,n=>{!r&&(n!==e[t]||l)&&_(n)},{deep:l}),n}return J({get(){return g()},set(e){_(e)}})}var xv,Sv=e((()=>{gv(),Y(),gv(),xv=dv?window:void 0,dv&&window.document,dv&&window.navigator,dv&&window.location}));function Cv(e){return e?e.flatMap(e=>e.type===K?Cv(e.children):[e]):[]}var wv=e((()=>{Y()})),Tv,Ev,ey=e((()=>{rv(),Y(),[Tv,Ev]=tv(`ConfigProvider`)}));function ty(e,t){let n=ry.get(e);n||(n={owners:new Set,original:e.body.style.pointerEvents},ry.set(e,n)),n.owners.add(t),e.body.style.pointerEvents=`none`}function ny(e,t){let n=ry.get(e);n?.owners.delete(t)&&n.owners.size===0&&(ry.delete(e),e.body.style.pointerEvents=n.original)}var ry,iy=e((()=>{ry=new WeakMap}));function ay(e){let t=Math.random().toString(36).substring(2,7),n=ly();n.value.set(t,e??!1);let r=J({get:()=>n.value.get(t)??!1,set:e=>n.value.set(t,e)});return function(e,t){mu()&&rl(e,t)}(()=>{n.value.delete(t)}),r}function oy(e){let{contain:t,containerType:n,contentVisibility:r}=getComputedStyle(e);return!!t&&t!==`none`||uy.test(n??``)||!!r&&r!==`visible`}function sy(e){let t=window.getComputedStyle(e);if(t.overflowX===`scroll`||t.overflowY===`scroll`||t.overflowX===`auto`&&e.clientWidth<e.scrollWidth||t.overflowY===`auto`&&e.clientHeight<e.scrollHeight)return!0;{let t=e.parentNode;return!(t instanceof Element)||t.tagName===`BODY`?!1:sy(t)}}var cy,ly,uy,r=e((()=>{ey(),iy(),Y(),Sv(),gv(),cy=Symbol(`useBodyScrollLock`),ly=function(e){if(!dv)return e;let t=0,n,r,i=()=>{--t,r&&t<=0&&(r.stop(),n=void 0,r=void 0)};return((...a)=>(t+=1,r||(r=nt(!0),n=r.run(()=>e(...a))),function(e,t){return rt()?(it(e,t),!0):!1}(i),n))}(()=>{let e=N(new Map),t=N(),n,r,i=0,a=J(()=>{for(let t of e.value.values())if(t)return!0;return!1}),o=Tv({scrollBody:N(!0)}),s=null,c=()=>{if(n&&=(document.body.style.paddingRight=n.paddingRight,document.body.style.marginRight=n.marginRight,void 0),ny(document,cy),document.documentElement.style.removeProperty(`--scrollbar-width`),document.body.style.overflow=t.value??``,r!==void 0){let{style:e}=document.documentElement;e.removeProperty(`overflow`);for(let{property:t,value:n,priority:i}of r)e.setProperty(t,n,i);r=void 0}hv&&s?.(),t.value=void 0},l=e=>{if(document.body.style.overflow=`hidden`,e&&r===void 0){let{style:e}=document.documentElement;r=function(e){let t=t=>({property:t,value:e.getPropertyValue(t),priority:e.getPropertyPriority(t)}),n=[t(`overflow-x`),t(`overflow-y`)].filter(({value:e})=>e);return n.length?n:[t(`overflow`)].filter(({value:e})=>e)}(e),e.overflow=`hidden`}};return L(a,(e,r)=>{if(!dv)return;if(i++,!e){r&&c();return}let u=i;t.value===void 0&&(t.value=document.body.style.overflow);let d=window.innerWidth-document.documentElement.clientWidth,f=oy(document.documentElement)||oy(document.body);if(d>0){let{style:e}=document.body;n??={paddingRight:e.paddingRight,marginRight:e.marginRight};let t=o.scrollBody?.value;if(t){let n=typeof t==`object`?t:{},{padding:r=n.margin!==!0,margin:i=!1}=n,a=getComputedStyle(document.body),o=(e,t)=>e===!0?`${(Number.parseFloat(t)||0)+d}px`:typeof e==`number`?`${e}px`:String(e),s=r===!1?void 0:o(r,a.paddingRight),c=i===!1?void 0:o(i,a.marginRight);s!==void 0&&(e.paddingRight=s),c!==void 0&&(e.marginRight=c)}document.documentElement.style.setProperty(`--scrollbar-width`,`${d}px`),l(f)}if(hv){let e,t=vv(document,[`touchstart`,`touchend`,`touchcancel`],t=>{let n=t.touches[0];e=t.type===`touchstart`&&t.touches.length===1?{identifier:n.identifier,x:n.clientX,y:n.clientY}:void 0},{passive:!0}),n=vv(document,`touchmove`,t=>{let n=t.touches[0];e&&t.touches.length===1&&n.identifier===e.identifier&&Math.hypot(n.clientX-e.x,n.clientY-e.y)<=.01||(e=void 0,function(e){let t=e||window.event,n=t.target;return n instanceof Element&&sy(n)?!1:t.touches.length>1||(t.preventDefault&&t.cancelable&&t.preventDefault(),!1)}(t))},{passive:!1});s=()=>{t(),n()}}xi(()=>{a.value&&u===i&&(ty(document,cy),l(f))})},{immediate:!0,flush:`sync`}),e}),uy=/\\bsize\\b/}));function fy(e){let t=mu(),n=t?.type.emits,r={};return n?.length||console.warn(`No emitted event found. Please check component: ${t?.type.__name}`),n?.forEach(t=>{r[pe(de(t))]=(...n)=>e(t,...n)}),r}var py=e((()=>{Y()}));function my(e=`data-reka-focus-guard`){let t=document.createElement(`span`);return t.setAttribute(e,``),t.tabIndex=0,t.style.outline=`none`,t.style.opacity=`0`,t.style.position=`fixed`,t.style.pointerEvents=`none`,t}var hy=e((()=>{Y()})),gy=e((()=>{sv(),wv(),Y()}));function _y(e){return!!e&&typeof e==`object`&&(!!e.template||_y(e.extends)||Array.isArray(e.mixins)&&e.mixins.some(_y))}var vy,yy,by,xy,Sy,Cy=e((()=>{sv(),gy(),Y(),vy=[`area`,`img`,`input`],yy=/^[a-z][\\w.-]*$/i,by=/^(?:script|iframe|frame|frameset|object|embed|applet|base|link|meta|noscript)$/i,xy=/[_.]/,Sy=R({name:`Primitive`,inheritAttrs:!1,props:{asChild:{type:Boolean,default:!1},as:{type:[String,Object],default:`div`}},setup(e){let{attrs:t,slots:n}=mu(),r=M(e);return()=>{let e=r.as;if(r.asChild||e===`template`)return function(e,t){if(!t.default)return null;let n=Cv(t.default()),r=n.findIndex(e=>e.type!==iu);if(r===-1)return n;let i=n[r],a=i.props?ps(e,i.props):e;a!==e&&delete a.ref;let o=ls({...i,props:{}},a);o.props.disabled===!1&&iv(o.type)&&(o.props.disabled=void 0);let s=av(o.type,o.props);return s&&(o.props[`aria-disabled`]=s),n.length===1?o:(n[r]=o,n)}(t,n);if(typeof e==`string`&&vy.includes(e))return Ss(e,t);let i=(typeof e==`string`?!yy.test(e)||by.test(e)||!e.includes(`-`)&&xy.test(e):e&&typeof e==`object`&&typeof e.render!=`function`&&typeof e.ssrRender!=`function`&&typeof e.setup!=`function`&&((e.__v_isVNode||e.__isTeleport||e.__isSuspense||e.__isKeepAlive||Object.hasOwn(e,`__v_raw`))&&!Object.values(e).some(e=>typeof e==`function`)||_y(e)))?`div`:e,a=av(i,t);return Ss(i,a?{...t,\"aria-disabled\":a}:t,{default:n.default})}}})})),wy=e((()=>{Sv()}));function Ty(){let e=mu(),t=N(),n=J(()=>o());function r(){a(t.value?.$),n.value!==o()&&function(e){e.dep&&e.dep.trigger()}(t)}nl(r);let i;function a(e){for(;e;e=e.subTree?.component)e.type===Sy&&!e.props.asChild&&e.props.as!==`template`||(i??=new WeakSet).has(e)||(i.add(e),nl(r,e))}function o(){return function(e){if(e&&`$el`in e&&[`#text`,`#comment`].includes(e.$el?.nodeName)){let t=e.$.subTree;for(;t.component;)t=t.component.subTree;let n=e.$el.nextElementSibling;return t.anchor&&n&&n.compareDocumentPosition(t.anchor)&4?n:void 0}return _v(e)}(t.value)}if(!dv)return{forwardRef:e=>{t.value=e},currentRef:t,currentElement:n};let s=Object.assign({},e.exposed),c={};for(let t in e.props)Object.defineProperty(c,t,{enumerable:!0,configurable:!0,get:()=>e.props[t]});if(Object.keys(s).length>0)for(let e in s)Object.defineProperty(c,e,{enumerable:!0,configurable:!0,get:()=>s[e]});Object.defineProperty(c,\"$el\",{enumerable:!0,configurable:!0,get:()=>{let n=t.value;return n?n instanceof Element?n:n.$el:e.vnode.el}}),e.exposed=c;let l,u,d=[];return{forwardRef:function(r){if(r&&r===l&&r.$.exposed===u&&r.$.vnode.el&&function(e){let t=0;for(let n in e)if(d[t++]!==n)return!1;return t===d.length}(u)){t.value=r;return}let i=!r||`$el`in r&&!(r.$?r.$.vnode.el:r.$el);if(t.value=i?null:r,l=void 0,u=void 0,d=[],i)e.exposed=c,n.value;else if(a(r.$),!(r instanceof Element)&&!Object.hasOwn(r,`$el`)){let n=r.$.exposed,i=c;for(let e in n){d.push(e),i===c&&(i=Object.defineProperties({},Object.getOwnPropertyDescriptors(c)));let n=Object.getOwnPropertyDescriptor(c,e);Object.defineProperty(i,e,{enumerable:!0,configurable:!0,get:()=>{let r=t.value,i=r instanceof Element?void 0:r?.$?.exposed;return i&&e in i?i[e]:n?.get?.()}})}e.exposed=i,l=r,u=n}},currentRef:t,currentElement:n}}var Ey=e((()=>{Cy(),wy(),Y(),gv()}));function e2(e,t,n,r,i){n2.root?.(e,t,n,r,i)}var t2,n2,r2=e((()=>{t2=Symbol.for(`reka-ui:agent`),n2=globalThis[t2]||={}})),i2,a2,o2,s2,c2,l2,u2,d2,f2,p2=e((()=>{i2=function(e){return typeof document>`u`?null:(Array.isArray(e)?e[0]:e).ownerDocument.body},a2=new WeakMap,o2=new WeakMap,s2={},c2=0,l2=function(e){return e&&(e.host||l2(e.parentNode))},u2=function(e,t){return t.map(function(t){if(e.contains(t))return t;var n=l2(t);return n&&e.contains(n)?n:(console.error(`aria-hidden`,t,`in not contained inside`,e,`. Doing nothing`),null)}).filter(function(e){return!!e})},d2=function(e,t,n,r){var i=u2(t,Array.isArray(e)?e:[e]);s2[n]||(s2[n]=new WeakMap);var a=s2[n],o=[],s=new Set,c=new Set(i),l=function(e){e&&!s.has(e)&&(s.add(e),l(e.parentNode))};i.forEach(l);var u=function(e){e&&!c.has(e)&&Array.prototype.forEach.call(e.children,function(e){if(s.has(e))u(e);else try{var t=e.getAttribute(r),i=t!==null&&t!==`false`,c=(a2.get(e)||0)+1,l=(a.get(e)||0)+1;a2.set(e,c),a.set(e,l),o.push(e),c===1&&i&&o2.set(e,!0),l===1&&e.setAttribute(n,`true`),i||e.setAttribute(r,`true`)}catch(t){console.error(`aria-hidden: cannot operate on `,e,t)}})};return u(t),s.clear(),c2++,function(){o.forEach(function(e){var t=a2.get(e)-1,i=a.get(e)-1;a2.set(e,t),a.set(e,i),t||(o2.has(e)||e.removeAttribute(r),o2.delete(e)),i||e.removeAttribute(n)}),--c2||(a2=new WeakMap,a2=new WeakMap,o2=new WeakMap,s2={})}},f2=function(e,t,n){n===void 0&&(n=`data-aria-hidden`);var r=Array.from(Array.isArray(e)?e:[e]),i=t||i2(e);return i?(r.push.apply(r,Array.from(i.querySelectorAll(`[aria-live], script`))),d2(r,i,n,`aria-hidden`)):function(){return null}}})),m2=e((()=>{r2(),Y(),Sv(),p2()}));function h2(e,t=`reka`){if(e)return e;let n=Tv({useId:void 0}),r=n.useId?n.useId():ga();return t?`${t}-${r}`:r}var g2=e((()=>{ey(),Y()}));function _2(e){let t=e.claims.values().next().value;e.id.value!==t&&(e.id.value=t)}function v2(e){let t=e.attrs.id;return typeof t==`string`&&t?t:void 0}function y2(e){return e.provides}function b2(e,t){if(e){if(e.component)t(e.component),b2(e.component.subTree,t);else if(e.suspense)b2(e.suspense.activeBranch,t),b2(e.suspense.pendingBranch,t);else if(Array.isArray(e.children))for(let n of e.children)b2(n,t)}}function x2(e){let t=e.subTree?.el?.id;return t&&t!==e.subTree.props?.id?t:void 0}function S2(e,t,n,r,i,a){let o=!w2.get(t)?.[n],s=function(e,t,n){let r=w2.get(e);r||w2.set(e,r={});let i=r[t];if(i)return i;if(i=r[t]={claims:new Map,types:new Set,id:mn()},n){let n=Object.getOwnPropertyDescriptor(e,t),r=n?.value,a=n?.get?()=>n.get.call(e):()=>r,{types:o,id:s}=i;Object.defineProperty(e,t,{configurable:!0,enumerable:!0,get(){let e=mu(),t=a();return e&&o.has(e.type)?t:s.value||t},set:n?.set?t=>{n.set.call(e,t)}:e=>{r=e}})}return i}(t,n,r);s.types.add(e.type);let c=()=>{let t=i&&x2(e)||v2(e);t?s.claims.set(e,t):s.claims.delete(e),_2(s)};c(),o&&r&&function(e,t){let n=function(e,t){for(let n=e.parent;n;n=n.parent){let e=y2(n);if(!(n.parent&&e===y2(n.parent))&&Object.getOwnPropertySymbols(e).some(n=>e[n]===t))return n}}(e,t);n&&n.update&&(n.proxy?.$forceUpdate(),b2(n.subTree,t=>{t!==e&&!t.isUnmounted&&t.update&&t.proxy?.$forceUpdate()}))}(e,t);let l,u;if(i){let t=()=>{c();let t=e.subTree?.el;t!==u&&typeof MutationObserver<`u`&&(u=t??void 0,(l??=new MutationObserver(c)).disconnect(),t instanceof Element&&l.observe(t,{attributes:!0,attributeFilter:[`id`]}))};a?el(t,e):t(),nl(t,e)}else tl(c,e);rl(()=>{l?.disconnect(),s.claims.delete(e),_2(s)},e)}function C2(e,t,n=!0){let r=mu();if(!r)return;let i=!!r.props.asChild;v2(r)?S2(r,e,t,n,i,!0):i&&el(()=>{x2(r)&&S2(r,e,t,n,!0,!1)})}var w2,T2=e((()=>{Y(),w2=new WeakMap})),E2=e((()=>{Y()})),e4,t4=e((()=>{Y(),e4=new WeakMap}));function n4(e){return e&&getComputedStyle(e).animationName||`none`}E2(),Y(),Sv(),gv(),wv(),Y(),Sv();var r4=R({name:`Presence`,props:{present:{type:Boolean,required:!0},forceMount:{type:Boolean}},slots:{},setup(e,{slots:t,expose:n}){let{present:r,forceMount:i}=vn(e),a=N(),{isPresent:o}=function(e,t){let n=N(),r=N(`none`),i=N(e),a=e.value?`mounted`:`unmounted`,o,s=t.value?.ownerDocument.defaultView??xv,{state:c,dispatch:l}=function(e,t){let n=N(e);return{state:n,dispatch:e=>{n.value=function(e){return t[n.value][e]??n.value}(e)}}}(a,{mounted:{UNMOUNT:`unmounted`,ANIMATION_OUT:`unmountSuspended`},unmountSuspended:{MOUNT:`mounted`,ANIMATION_END:`unmounted`},unmounted:{MOUNT:`mounted`}}),u=e=>{if(dv){let n=new CustomEvent(e,{bubbles:!1,cancelable:!1});t.value?.dispatchEvent(n)}},d=!1,f=()=>{u(`enter`),n4(t.value)===`none`&&u(`after-enter`)};L(e,async(e,i)=>{let a=i!==e;if(await xi(),a){d=!1;let a=r.value,o=n4(t.value);e?(l(`MOUNT`),t.value?f():d=!0):o===`none`||o===`undefined`||n.value?.display===`none`?(l(`UNMOUNT`),u(`leave`),u(`after-leave`)):i&&a!==o?(l(`ANIMATION_OUT`),u(`leave`)):(l(`UNMOUNT`),u(`after-leave`))}},{immediate:!0});let p=e=>{if(e.target!==t.value)return;let n=n4(t.value),r=n.includes(CSS.escape(e.animationName)),a=c.value===`mounted`?`enter`:`leave`;if(r&&(u(`after-${a}`),l(`ANIMATION_END`),!i.value)){let e=t.value.style.animationFillMode;t.value.style.animationFillMode=`forwards`,o=s?.setTimeout(()=>{t.value?.style.animationFillMode===`forwards`&&(t.value.style.animationFillMode=e)})}n===`none`&&l(`ANIMATION_END`)},m=e=>{e.target===t.value&&(r.value=n4(t.value))},h=L(t,(e,t,r)=>{e?(n.value=getComputedStyle(e),e.addEventListener(`animationstart`,m),e.addEventListener(`animationcancel`,p),e.addEventListener(`animationend`,p),r(()=>{n.value=void 0,o!==void 0&&s?.clearTimeout(o),e.removeEventListener(`animationstart`,m),e.removeEventListener(`animationcancel`,p),e.removeEventListener(`animationend`,p)}),d&&(d=!1,f())):l(`ANIMATION_END`)},{immediate:!0}),g=L(c,e=>{r.value=e===`mounted`?n4(t.value):`none`});return il(()=>{h(),g(),o!==void 0&&s?.clearTimeout(o)}),{isPresent:J(()=>[`mounted`,`unmountSuspended`].includes(c.value))}}(r,a);n({present:o});let s=t.default({present:o.value});s=Cv(s||[]);let c=mu();if(s&&s?.length>1){let e=c?.parent?.type.name?`<${c.parent.type.name} />`:`component`;throw Error([`Detected an invalid children for \\`${e}\\` for  \\`Presence\\` component.`,``,\"Note: Presence works similarly to `v-if` directly, but it waits for animation/transition to finished before unmounting. So it expect only one direct child of valid VNode type.\",`You can apply a few solutions:`,[\"Provide a single child element so that `presence` directive attach correctly.\",`Ensure the first child is an actual element instead of a raw text node or comment node.`].map(e=>`  - ${e}`).join(`\n"
    "`)].join(`\n"
    "`))}return()=>i.value||r.value||o.value?Ss(t.default({present:o.value})[0],{ref:e=>{let t=_v(e);return t?t?.hasAttribute===void 0||(t?.hasAttribute(`data-reka-popper-content-wrapper`)?a.value=t.firstElementChild:a.value=t):a.value=void 0,t}}):null}});rv(),r2(),t4(),Y(),Sv();var[i4,a4]=tv(`DialogRoot`),o4=R({inheritAttrs:!1,__name:`DialogRoot`,props:{open:{type:Boolean,required:!1,default:void 0},defaultOpen:{type:Boolean,required:!1,default:!1},modal:{type:Boolean,required:!1,default:!0},unmountOnHide:{type:Boolean,required:!1,default:!0}},emits:[`update:open`],setup(e,{emit:t}){let n=bv(e,`open`,t,{defaultValue:e.defaultOpen,passive:e.open===void 0}),r=N(),i=N(),a=N(!1),{modal:o,unmountOnHide:s}=vn(e),c=i4(null),l=N(0),u;if(c){let e=Symbol(`nestedDialog`);L([n,l],([t,n])=>c.onNestedOpenChange(e,n+ +!!t),{immediate:!0}),rl(()=>c.onNestedOpenChange(e,0))}return e2(`dialog`,a4(function(e,t){for(let n of t){let t=N(e[n]);Object.defineProperty(e,n,{enumerable:!0,get:()=>t.value,set:e=>{t.value=e}})}return e}({open:n,modal:o,unmountOnHide:s,openModal:()=>{n.value=!0},onOpenChange:e=>{n.value=e},onOpenToggle:()=>{n.value=!n.value},contentId:``,titleId:``,descriptionId:``,triggerElement:r,contentElement:i,overlayPresent:a,nestedOpenDialogCount:l,onNestedOpenChange:(e,t)=>{u??=new Map,t>0?u.set(e,t):u.delete(e);let n=0;for(let e of u.values())n+=e;l.value=n}},[`contentId`])),e),(e,t)=>z(e.$slots,`default`,{open:P(n),close:()=>n.value=!1})}});Y();var s4=`kept`,c4=e=>e.arg===s4,l4=e=>({...e,transition:null}),u4=e=>e.transition?.persisted?e:l4(e),d4={name:`show`,beforeMount(e,t,n,r){c4(t)&&pf.beforeMount(e,t,u4(n),r)},mounted(e,t,n,r){c4(t)&&pf.mounted(e,t,u4(n),r)},updated(e,t,n,r){let i=r.dirs?.some(e=>e.dir===d4&&c4(e))??!1;c4(t)?i?pf.updated(e,t,n,r):pf.beforeMount(e,t,l4(n),null):i&&pf.updated(e,{...t,value:!0},n,r)},beforeUnmount(e,t,n,r){c4(t)&&pf.beforeUnmount(e,t,n,r)},getSSRProps(e){return c4(e)&&!e.value?{style:{display:`none`}}:{}}};function f4(e){let t=e?.ownerDocument;if(!t)return!1;let n=T4.get(e);for(let e=n?.parent;e;e=e.parent)if(e.focusLeftAtUnmount!==void 0)return e.focusLeftAtUnmount;let r=t.activeElement;for(;r?.shadowRoot?.activeElement;)r=r.shadowRoot.activeElement;if(!r||r===t.body||r===t.documentElement)return!1;for(let t=r;t;t=t.parentElement??t.getRootNode().host??null){if(t===e)return!1;for(let e=T4.get(t);e;e=e.parent)if(e===n)return!1}return!0}function p4(e,t){let n=t;for(;n;){if(e.contains(n))return!0;n=n.getRootNode().host??null}return!1}function m4(e,{select:t=!1}={}){let n=cv();for(let r of e)if(x4(r,{select:t}),cv()!==n)return!0}function h4(e,t=g4(e)){return[y4(t,e),y4([...t].reverse(),e)]}function g4(e){let t=[],n=document.createTreeWalker(e,NodeFilter.SHOW_ELEMENT,{acceptNode:e=>{if(e.hasAttribute(`inert`))return NodeFilter.FILTER_REJECT;let t=e.tagName===`INPUT`&&e.type===`hidden`;return e.disabled||e.matches(`:disabled`)||e.hidden||t?NodeFilter.FILTER_SKIP:e.tabIndex>=0?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_SKIP}});for(;n.nextNode();)t.push(n.currentNode);return function(e,t){let n=e.filter(e=>_4(e)&&e.checked&&e.name!==``&&!b4(e,{upTo:t}));if(!n.length)return e;let r=cv();return e.filter(e=>!_4(e)||e===r||n.includes(e)||!n.some(t=>v4(t,e)))}(t,e).sort((e,t)=>e.tabIndex===t.tabIndex?0:e.tabIndex===0?1:t.tabIndex===0?-1:e.tabIndex-t.tabIndex)}function _4(e){return e?.tagName===`INPUT`&&e.type===`radio`}function v4(e,t){return _4(e)&&_4(t)&&e.name!==``&&e.name===t.name&&e.form===t.form&&e.getRootNode()===t.getRootNode()}function y4(e,t){for(let n of e)if(!b4(n,{upTo:t}))return n}function b4(e,{upTo:t}){if(getComputedStyle(e).visibility===`hidden`)return!0;for(;e;){if(t!==void 0&&e===t)return!1;if(getComputedStyle(e).display===`none`)return!0;e=e.parentElement}return!1}function x4(e,{select:t=!1}={}){if(e&&e.focus){let n=cv();e.focus({preventScroll:!0}),e!==n&&function(e){return e instanceof HTMLInputElement&&`select`in e}(e)&&t&&e.select()}}var S4,C4,w4,T4,E4=e((()=>{S4=`focusScope.autoFocusOnMount`,C4=`focusScope.autoFocusOnUnmount`,w4={bubbles:!1,cancelable:!0},T4=new WeakMap})),e3,t3=e((()=>{Y(),e3=on({layersRoot:new Set,layersWithOutsidePointerEventsDisabled:new Set,branches:new Set})}));function n3(e,t){if(!function(e){if(typeof e!=`object`||!e)return!1;let t=e.ownerDocument?.defaultView;return typeof Element<`u`&&e instanceof Element||!!t&&e instanceof t.Element}(t))return!1;if(e.contains(t))return!0;let n=t.closest(`[data-dismissable-layer]`),r=e.dataset.dismissableLayer===``?e:e.querySelector(`[data-dismissable-layer]`);if(r?.hasAttribute(`data-editable-root`)&&n?.hasAttribute(`data-editable-root`)&&![...e3.layersRoot].some(n=>n.contains(t)&&!n.contains(e)))return!1;let i=Array.from(e.ownerDocument.querySelectorAll(`[data-dismissable-layer]`));return!!(n&&(r===n||i.indexOf(r)<i.indexOf(n)))}function r3(e,t,n=!0,r=()=>!0){let i=N(!1),a=N(()=>{}),o=new WeakMap,s=!1,c=[],l=()=>{};function u(){s=!1,l();let e=c;c=[],e.forEach(e=>e())}return aa(d=>{if(!dv||!gn(n))return;let f=t?.value?.ownerDocument??globalThis.document,p=()=>u(),m=e=>{s&&u(),o.set(e,r())},h=async n=>{let c=n.target;if(t?.value&&c){if(!(o.get(n)??r()))f.removeEventListener(`click`,a.value),i.value=!1;else if(n3(t.value,c))f.removeEventListener(`click`,a.value),i.value=!1;else{if(n.target&&!i.value){let t={originalEvent:n};function r(){lv(a3,e,t)}if(n.pointerType===`touch`){f.removeEventListener(`click`,a.value),a.value=()=>{r(),u()},f.addEventListener(`click`,a.value,{once:!0}),s=!0,l();let e,t=()=>{window.clearTimeout(e),e=window.setTimeout(u)};f.addEventListener(`click`,t,!0),l=()=>{window.clearTimeout(e),f.removeEventListener(`click`,t,!0),l=()=>{}}}else r()}else f.removeEventListener(`click`,a.value);i.value=!1}}},g=window.setTimeout(()=>{f.addEventListener(`pointerdown`,m,!0),f.addEventListener(`pointerdown`,h),f.addEventListener(`pointercancel`,p,!0)},0);d(()=>{window.clearTimeout(g),f.removeEventListener(`pointerdown`,m,!0),f.removeEventListener(`pointerdown`,h),f.removeEventListener(`pointercancel`,p,!0),f.removeEventListener(`click`,a.value),s=!1,c=[],l()})}),{onPointerDownCapture:()=>{gn(n)&&(i.value=!0)},runAfterTouchPress:function(e){s?c.push(e):e()}}}function i3(e,t,n=!0){let r=N(!1);return aa(i=>{if(!dv||!gn(n))return;let a=t?.value?.ownerDocument??globalThis.document,o=async n=>{if(!t?.value)return;await xi(),await xi();let i=n.target;t.value&&i&&!n3(t.value,i)&&n.target&&!r.value&&lv(o3,e,{originalEvent:n})};a.addEventListener(`focusin`,o),i(()=>a.removeEventListener(`focusin`,o))}),{onFocusCapture:()=>{gn(n)&&(r.value=!0)},onBlurCapture:()=>{gn(n)&&(r.value=!1)}}}var a3,o3,s3=e((()=>{t3(),Y(),gv(),a3=`dismissableLayer.pointerDownOutside`,o3=`dismissableLayer.focusOutside`})),c3,l3=e((()=>{iy(),Cy(),Ey(),t3(),s3(),Y(),Sv(),c3=R({__name:`DismissableLayer`,props:{disableOutsidePointerEvents:{type:Boolean,required:!1,default:!1},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!1,default:!0},exiting:{type:Boolean,required:!1,default:!1}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`dismiss`],setup(e,{emit:t}){let n=e,r=t,i=J(()=>n.present&&!n.exiting),{forwardRef:a,currentElement:o}=Ty(),s=J(()=>o.value?.ownerDocument??globalThis.document),c=J(()=>[...e3.layersRoot].filter(e=>e.ownerDocument===s.value)),l=J(()=>[...e3.layersWithOutsidePointerEventsDisabled].filter(e=>e.ownerDocument===s.value)),u=J(()=>{let e=-1;return c.value.forEach((t,n)=>{l.value.includes(t)&&(e=n)}),!!o.value&&c.value.indexOf(o.value)>=e}),d=r3(async e=>{let t=[...e3.branches].some(t=>t?.contains(e.target));i.value&&!t&&(r(`pointerDownOutside`,e),r(`interactOutside`,e),await xi(),e.defaultPrevented||r(`dismiss`))},o,()=>i.value,()=>u.value),f=i3(e=>d.runAfterTouchPress(()=>{let t=[...e3.branches].some(t=>t?.contains(e.target));i.value&&!t&&(r(`focusOutside`,e),r(`interactOutside`,e),e.defaultPrevented||r(`dismiss`))}),o);return vv(o,`focus`,f.onFocusCapture,{capture:!0}),vv(o,`blur`,f.onBlurCapture,{capture:!0}),yv(`Escape`,e=>{i.value&&o.value&&c.value.at(-1)===o.value&&(r(`escapeKeyDown`,e),e.defaultPrevented||(e.preventDefault(),r(`dismiss`)))},{target:()=>s.value?.defaultView??globalThis.window}),L([o,()=>n.disableOutsidePointerEvents,()=>n.present],([e,t,n],r,i)=>{if(e&&n&&t){let t=e.ownerDocument;ty(t,e),e3.layersWithOutsidePointerEventsDisabled.add(e),i(()=>{e3.layersWithOutsidePointerEventsDisabled.delete(e),ny(t,e)})}},{immediate:!0}),L([o,i],([e,t],n,r)=>{e&&t&&(e3.layersRoot.add(e),r(()=>{e3.layersRoot.delete(e)}))},{immediate:!0}),aa(e=>{e(()=>{o.value&&(e3.layersRoot.delete(o.value),e3.layersWithOutsidePointerEventsDisabled.delete(o.value))})}),(t,n)=>(B(),H(P(Sy),{ref:P(a),\"as-child\":e.asChild,as:e.as,\"data-dismissable-layer\":``,style:w_({pointerEvents:l.value.length?u.value?`auto`:`none`:void 0}),onPointerdownCapture:P(d).onPointerDownCapture},{default:I(()=>[z(t.$slots,`default`)]),_:3},8,[`as-child`,`as`,`style`,`onPointerdownCapture`]))}})}));function u3(e,t){let n=[...e],r=n.indexOf(t);return r!==-1&&n.splice(r,1),n}var d3,f3=e((()=>{Y(),Sv(),d3=function(e){let t=!1,n,r=nt(!0);return((...i)=>(t||=(n=r.run(()=>e(...i)),!0),n))}(()=>N([]))})),p3,m3,h3=e((()=>{hy(),Cy(),Ey(),E4(),f3(),Y(),gv(),p3=Symbol(`FocusScopeNode`),m3=R({__name:`FocusScope`,props:{loop:{type:Boolean,required:!1,default:!1},trapped:{type:Boolean,required:!1,default:!1},present:{type:Boolean,required:!1,default:!0},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1}},emits:[`mountAutoFocus`,`unmountAutoFocus`],setup(e,{emit:t}){let n=e,r=t,{currentRef:i,currentElement:a}=Ty(),o=N(null),s=function(){let e=d3();return{add(t){let n=e.value[0];t!==n&&n?.pause(),e.value=u3(e.value,t),e.value.unshift(t),t.resume()},remove(t){e.value=u3(e.value,t),e.value[0]?.resume()}}}(),c={parent:ia(p3,void 0)};ra(p3,c),L(a,e=>{e&&T4.set(e,c)},{immediate:!0});let l,u=on({paused:!1,pause(){this.paused=!0,l?.()},resume(){this.paused=!1,l?.(),d()}});function d(){let e=a.value,t=o.value;if(!n.trapped||u.paused||!e||t===null)return;let r=cv();r&&p4(e,r)?o.value=r:e.contains(t)||x4(e)}function f(e,t){let n=new CustomEvent(S4,w4),i=e=>r(`mountAutoFocus`,e);e.addEventListener(S4,i),e.dispatchEvent(n),e.removeEventListener(S4,i),n.defaultPrevented||(m4(g4(e),{select:!0}),cv()===t&&x4(e))}aa(e=>{if(!dv)return;let t=a.value;if(!n.trapped)return;let r=t?.ownerDocument??document,i=t?t.getRootNode():r,s=[],c;function f(){s.forEach(e=>e.remove()),s=[]}function p(){let e=cv();!u.paused&&t&&!s.length&&e?.tagName===`IFRAME`&&p4(t,e)&&(o.value??=e,s=[my(`data-reka-focus-scope-guard`),my(`data-reka-focus-scope-guard`)],t.before(s[0]),t.after(s[1]))}function m(){clearTimeout(c),c=setTimeout(p,0)}function h(e){let r=e.target,i=s.indexOf(r);if(f(),!u.paused&&t){if(i!==-1&&n.loop){let[e,n]=h4(t);o.value=(i===0?n:e)??o.value,x4(o.value,{select:!0})}else t.contains(r)?o.value=r:x4(o.value,{select:!0})}}function g(e){if(u.paused||!t)return;let n=e.relatedTarget;n!==null&&(t.contains(n)||x4(o.value,{select:!0}))}function _(e){if(u.paused||!t)return;let n=e.composedPath()[0];p4(t,n)||x4(o.value,{select:!0})}l=()=>u.paused?f():p(),i.addEventListener(`focusin`,h),i.addEventListener(`focusout`,g),i!==r&&r.addEventListener(`focusin`,_),r.defaultView?.addEventListener(`blur`,m),cv()?.tagName===`IFRAME`&&m();let v=new MutationObserver(function(e){e.some(e=>e.removedNodes.length>0)&&d()});t&&v.observe(t,{childList:!0,subtree:!0}),e(()=>{i.removeEventListener(`focusin`,h),i.removeEventListener(`focusout`,g),i!==r&&r.removeEventListener(`focusin`,_),r.defaultView?.removeEventListener(`blur`,m),clearTimeout(c),l=void 0,f(),v.disconnect()})}),aa(async e=>{let t=a.value,i=!1;if(e(()=>{i=!0}),await xi(),!t||i)return;n.present!==!1&&s.add(u);let o=cv();!t.contains(o)&&n.present!==!1&&f(t,o),e(()=>{let e=new CustomEvent(C4,w4),n=e=>{r(`unmountAutoFocus`,e)};t.addEventListener(C4,n),c.focusLeftAtUnmount=f4(t),t.dispatchEvent(e),t.setAttribute(`data-focus-scope-unmounting`,``),setTimeout(()=>{!e.defaultPrevented&&!f4(t)&&x4(o??document.body,{select:!0}),t.removeEventListener(C4,n),s.remove(u),t.removeAttribute(`data-focus-scope-unmounting`),c.focusLeftAtUnmount=void 0},0)})}),L(()=>n.present,async(e,t)=>{if(!dv)return;if(e===!1&&t===!0){s.remove(u);return}if(e!==!0||t!==!1)return;s.add(u),await xi();let n=a.value;if(!n)return;let r=cv();n.contains(r)||f(n,r)});function p(e){if(!n.loop&&!n.trapped||u.paused||e.defaultPrevented)return;let t=e.key===`Tab`&&!e.altKey&&!e.ctrlKey&&!e.metaKey,r=cv();if(t&&r){let t=e.currentTarget,i=g4(t),[a,o]=h4(t,i);a&&o?y4(function(e,t){let n=e.indexOf(t);n===-1&&(n=e.findIndex(e=>v4(e,t)));let r=_4(t)?[t]:[];return e.filter((e,t)=>!_4(e)||e.name===``?t>n:b4(e,{})||!e.checked&&r.some(t=>v4(t,e))?!1:(r.push(e),t>n))}(e.shiftKey?[...i].reverse():i,r),t)||(e.preventDefault(),n.loop&&x4(e.shiftKey?o:a,{select:!0})):r===t&&e.preventDefault()}}return(t,n)=>(B(),H(P(Sy),{ref_key:`currentRef`,ref:i,tabindex:`-1`,\"as-child\":e.asChild,as:e.as,onKeydown:p},{default:I(()=>[z(t.$slots,`default`)]),_:3},8,[`as-child`,`as`]))}})})),g3=[`Enter`,` `],_3=[`ArrowDown`,`PageUp`,`Home`],v3=[`ArrowUp`,`PageDown`,`End`];function y3(e){return e?`open`:`closed`}[..._3,...v3],[...g3],[...g3],E4(),Y();var b3=new WeakMap,x3=new WeakSet;function S3(e){return b3.get(e)??void 0}function C3(e){return[S3(e),e.triggerElement.value].find(e=>e?.isConnected)}Ey(),g2(),t4(),l3(),h3(),Y(),gv();var w3=R({__name:`DialogContentImpl`,props:{forceMount:{type:Boolean,required:!1},trapFocus:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!1}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=t,i=i4(),{forwardRef:a,currentElement:o}=Ty();return function(e,t){(function(e,t,n){let r=ro(),i=r.id;typeof i==`string`&&i?e.triggerId=i:e.triggerId,tl(()=>{r.id!==i&&typeof(i=r.id)==`string`&&i&&(e.triggerId=i)});let a=()=>{let n=t.value?.id;n&&n!==e.triggerId&&(e.triggerId=n)};el(a),nl(a)})({get triggerId(){return e.contentId},set triggerId(t){e.contentId=t}},t),function(e,t){L(t,t=>{t?.id&&t.id!==e.contentId&&(e.contentId=t.id)},{flush:`post`})}(e,t)}(i,o),function(e,t){var n=e4.get(e);let r=(n||(n=N(0),e4.set(e,n)),n),i=mu(),a=!1,o=e=>{e!==a&&(a=e,r.value+=e?1:-1)},s=!1,c=()=>{let e=t.value;return!!e&&(s?e.isConnected:!!e.parentNode)},l,u,d=()=>{if((l??=new MutationObserver(()=>{c()?!s&&t.value.parentNode!==u&&d():(o(!1),s?l.disconnect():i.proxy?.$forceUpdate())})).disconnect(),s){a&&l.observe(t.value.getRootNode(),{childList:!0,subtree:!0});return}u=t.value?.parentNode;let e=i.vnode.el;for(let t of u?[u]:[e,e?.parentNode])t&&l.observe(t,{childList:!0})},f=()=>{o(c()),d()};Ec(()=>{for(let e=i.parent;e&&!s;e=e.parent)s=!!e.isDeactivated;o(!s)}),el(f),L(t,f,{flush:`post`}),function(e,t){ba(e,`a`,t)}(()=>{s=!1,f()}),function(e,t){ba(e,`da`,t)}(()=>{s=!0,f()}),rl(()=>{l?.disconnect(),o(!1)})}(i,o),i.titleId||=h2(void 0,`reka-dialog-title`),i.descriptionId||=h2(void 0,`reka-dialog-description`),el(()=>{i.contentElement=o}),L(i.open,e=>{e&&dv&&function(e,t){if(x3.delete(e))return;let n=cv();n&&t&&p4(t,n)||b3.set(e,n&&n!==n.ownerDocument.body?n:null)}(i,o.value)},{immediate:!0,flush:`sync`}),il(()=>{i.contentElement===o&&(i.contentElement=mn())}),(t,o)=>(B(),H(P(m3),{\"as-child\":``,loop:``,trapped:n.trapFocus,present:n.present,onMountAutoFocus:o[5]||=e=>r(`openAutoFocus`,e),onUnmountAutoFocus:o[6]||=e=>r(`closeAutoFocus`,e)},{default:I(()=>[q(P(c3),ps({id:P(i).contentId,ref:P(a),as:e.as,\"as-child\":e.asChild,present:P(i).open.value&&n.present,\"disable-outside-pointer-events\":e.disableOutsidePointerEvents,role:`dialog`,\"aria-describedby\":P(i).descriptionId,\"aria-labelledby\":P(i).titleId,\"data-state\":P(y3)(P(i).open.value),\"data-nested-dialog-open\":P(i).nestedOpenDialogCount.value>0?``:void 0,style:{\"--nested-dialogs\":P(i).nestedOpenDialogCount.value}},t.$attrs,{onDismiss:o[0]||=e=>P(i).onOpenChange(!1),onEscapeKeyDown:o[1]||=e=>r(`escapeKeyDown`,e),onFocusOutside:o[2]||=e=>r(`focusOutside`,e),onInteractOutside:o[3]||=e=>r(`interactOutside`,e),onPointerDownOutside:o[4]||=e=>r(`pointerDownOutside`,e)}),{default:I(()=>[z(t.$slots,`default`)]),_:3},16,[`id`,`as`,`as-child`,`present`,`disable-outside-pointer-events`,`aria-describedby`,`aria-labelledby`,`data-state`,`data-nested-dialog-open`,`style`])]),_:3},8,[`trapped`,`present`]))}});r(),py(),Ey(),m2(),E4(),Y();var T3=R({__name:`DialogContentModal`,props:{forceMount:{type:Boolean,required:!1},trapFocus:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1,default:!0},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!0}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=i4(),i=ay(!1);L([()=>n.present,r.overlayPresent,r.open],([e,t,n])=>{e?t?i.value=!0:n&&(i.value=!1):i.value=!1},{immediate:!0,flush:`post`});let a=fy(t),{forwardRef:o,currentElement:s}=Ty();(function(e){let t;function n(){t?.(),t=void 0}L(()=>_v(e),async(e,r,i)=>{if(n(),!e)return;let a=!1;if(i(()=>{a=!0}),await xi(),await xi(),a)return;let o=!1;try{o=!!e?.closest(`[popover]:not(:popover-open)`)}catch{}o||(n2.hiding?.(),t=f2(e))},{flush:`sync`}),rl(n)})(J(()=>r.open.value&&n.present?s.value:void 0));let c=J(()=>{let{present:e,...t}=n;return t});return L(()=>n.present,(e,t)=>{!e&&t&&!f4(r.contentElement.value??null)&&x4(C3(r))}),(t,i)=>(B(),H(w3,ps({...c.value,...P(a)},{ref:P(o),present:e.present,\"trap-focus\":P(r).open.value,\"disable-outside-pointer-events\":n.disableOutsidePointerEvents,onCloseAutoFocus:i[0]||=e=>{e.defaultPrevented||(e.preventDefault(),P(f4)(e.target)||P(x4)(P(C3)(P(r))))},onPointerDownOutside:i[1]||=e=>{let t=e.detail.originalEvent,n=t.button===0&&t.ctrlKey===!0;(t.button===2||n)&&e.preventDefault()},onFocusOutside:i[2]||=e=>{e.preventDefault()}}),{default:I(()=>[z(t.$slots,`default`)]),_:3},16,[`present`,`trap-focus`,`disable-outside-pointer-events`]))}});py(),Ey(),E4(),Y();var E3=R({__name:`DialogContentNonModal`,props:{forceMount:{type:Boolean,required:!1},trapFocus:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1},present:{type:Boolean,required:!0}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=fy(t);Ty();let i=i4(),a=N(!1),o=N(!1),s=J(()=>{let{present:e,...t}=n;return t});return L(()=>n.present,(e,t)=>{!e&&t&&(!a.value&&!f4(i.contentElement.value??null)&&x4(C3(i)),a.value=!1,o.value=!1)}),(t,n)=>(B(),H(w3,ps({...s.value,...P(r)},{present:e.present,\"trap-focus\":!1,\"disable-outside-pointer-events\":!1,onCloseAutoFocus:n[0]||=e=>{e.defaultPrevented||(!a.value&&!P(f4)(e.target)&&P(x4)(P(C3)(P(i))),e.preventDefault()),a.value=!1,o.value=!1},onInteractOutside:n[1]||=e=>{e.defaultPrevented||(a.value=!0,e.detail.originalEvent.type===`pointerdown`&&(o.value=!0));let t=e.target;[P(i).triggerElement.value,P(S3)(P(i))].some(e=>e?.contains(t))&&e.preventDefault(),e.detail.originalEvent.type===`focusin`&&o.value&&e.preventDefault()}}),{default:I(()=>[z(t.$slots,`default`)]),_:3},16,[`present`]))}});py(),Ey(),Y();var e6=R({__name:`DialogContent`,props:{forceMount:{type:Boolean,required:!1},disableOutsidePointerEvents:{type:Boolean,required:!1,default:void 0},asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1}},emits:[`escapeKeyDown`,`pointerDownOutside`,`focusOutside`,`interactOutside`,`openAutoFocus`,`closeAutoFocus`],setup(e,{emit:t}){let n=e,r=i4(),i=fy(t),{forwardRef:a}=Ty(),o=J(()=>n.forceMount||!r.unmountOnHide.value),s=J(()=>!n.forceMount&&!r.unmountOnHide.value),c=J(()=>s.value?`kept`:null),l=J(()=>r.modal.value?T3:E3);return(e,t)=>(B(),H(P(r4),{present:P(r).open.value,\"force-mount\":o.value},{default:I(({present:t})=>[ta((B(),H(Ca(l.value),ps({ref:P(a),present:!o.value||t},{...n,...P(i),...e.$attrs}),{default:I(()=>[z(e.$slots,`default`)]),_:3},16,[`present`])),[[P(d4),!s.value||t,c.value]])]),_:3},8,[`present`,`force-mount`]))}});ey(),r2(),Y(),Sv();var t6=R({__name:`Teleport`,props:{to:{type:null,required:!1},disabled:{type:Boolean,required:!1},defer:{type:Boolean,required:!1},forceMount:{type:Boolean,required:!1}},setup(e){let t=e,n=Tv({}),r=J(()=>t.to??n.teleportTo?.value??`body`),i=function(){let e=mn(!1),t=mu();return t&&el(()=>{e.value=!0},t),e}();return e2(`portal`,t,t),(t,n)=>P(i)||e.forceMount?(B(),H(_c,{key:0,to:r.value,disabled:e.disabled,defer:e.defer},[z(t.$slots,`default`)],8,[`to`,`disabled`,`defer`])):G(`v-if`,!0)}});Y();var n6=R({__name:`DialogPortal`,props:{to:{type:null,required:!1},disabled:{type:Boolean,required:!1},defer:{type:Boolean,required:!1},forceMount:{type:Boolean,required:!1}},setup(e){let t=e;return(e,n)=>(B(),H(P(t6),function(e){if(!e)return null;let{class:t,style:n}=e;return t&&!T(t)&&(e.class=i(t)),n&&(e.style=w_(n)),e}(cs(t)),{default:I(()=>[z(e.$slots,`default`)]),_:3},16))}});Cy(),Ey(),T2(),Y();var r6=R({__name:`DialogTitle`,props:{asChild:{type:Boolean,required:!1},as:{type:[String,Object,Function],required:!1,default:`h2`}},setup(e){let t=e,n=i4();return C2(n,`titleId`),Ty(),(e,r)=>(B(),H(P(Sy),ps(t,{id:P(n).titleId}),{default:I(()=>[z(e.$slots,`default`)]),_:3},16,[`id`]))}});Y(),r();var i6={class:`oui-dialog-header`},a6={class:`oui-dialog-header-actions`},o6={key:0,class:`oui-dialog-footer`},s6=R({inheritAttrs:!1,__name:`Dialog`,props:{visible:{type:Boolean},header:{},modal:{type:Boolean,default:!0},closable:{type:Boolean,default:!0},closeOnEscape:{type:Boolean,default:!0},dismissableMask:{type:Boolean},draggable:{type:Boolean},closeButtonProps:{},maskClass:{},contentClass:{},contentStyle:{},pt:{}},emits:[`update:visible`,`show`,`hide`,`after-hide`],setup(e,{emit:t}){let n=e,r=t,a=ro(),o=no(),s=J(()=>{let{iconOnly:e=!n.closeButtonProps,...t}=n.closeButtonProps??{};return{severity:`secondary`,text:!0,rounded:!0,...t,class:w0(`oui-dialog-close-button`,!!e&&`oui-btn-icon-only`,t.class)}}),c=ay(!1);L(()=>!!n.visible&&n.modal,e=>{c.value=e},{immediate:!0});let l=N(),u=N(null),d=()=>{r(`update:visible`,!1),r(`hide`)};function f(e){e.preventDefault();let t=u.value?.$el??null;t&&(t.contains(document.activeElement)||([`.oui-dialog-footer`,`.oui-dialog-content`,`.oui-dialog-header`].map(e=>t.querySelector(`${e} [autofocus]:not(:disabled)`)).find(Boolean)??t.querySelector(`.oui-dialog-close-button`)??t).focus({preventScroll:!0}),r(`show`),function(e){let t=()=>{e.isConnected&&n.pt?.transition?.onAfterAppear?.(e)},r=e.getAnimations?.()??[];r.length?Promise.all(r.map(e=>e.finished)).then(t,()=>{}):t()}(t))}let p=!1;L(u,async e=>{e?p=!0:p&&(p=!1,await xi(),r(`after-hide`))});function m(e){!n.closeOnEscape||!n.closable?e.preventDefault():r(`hide`)}function h(e){let t=e.detail.originalEvent;!n.dismissableMask||!n.closable||t.button!==0||t.ctrlKey||t.target!==l.value?e.preventDefault():r(`hide`)}let g=J(()=>w0(`oui-dialog`,a.class)),_=J(()=>{let{class:e,...t}=a;return t});return(t,n)=>(B(),H(P(o4),{open:!!e.visible,modal:!1,\"onUpdate:open\":n[2]||=e=>{e||r(`update:visible`,!1)}},{default:I(()=>[q(P(n6),null,{default:I(()=>[e.visible?(B(),V(`div`,{key:0,ref_key:`mask`,ref:l,class:i(P(w0)(`oui-dialog-mask`,!e.modal&&`oui-dialog-mask-clear`,e.maskClass)),\"data-oui-overlay\":`dialog`,onPointerdown:n[1]||=dp(()=>{},[`left`,`self`,`prevent`])},[q(P(e6),ps({ref_key:`content`,ref:u,tabindex:`-1`},_.value,{class:g.value,\"aria-describedby\":void 0,\"aria-modal\":e.modal?`true`:void 0,onOpenAutoFocus:f,onEscapeKeyDown:m,onPointerDownOutside:h,onFocusOutside:n[0]||=dp(()=>{},[`prevent`])}),{default:I(()=>[U(`div`,i6,[P(o).header&&e.header?(B(),V(K,{key:0},[z(t.$slots,`header`),q(P(r6),{as:`span`,class:`oui-sr`},{default:I(()=>[W(j(e.header),1)]),_:1})],64)):(B(),H(P(r6),{key:1,as:`div`,class:i(P(o).header?`oui-dialog-slot-title`:`oui-dialog-title`)},{default:I(()=>[z(t.$slots,`header`,{},()=>[W(j(e.header),1)])]),_:3},8,[`class`])),U(`div`,a6,[e.closable?(B(),H(ev,ps({key:0,\"aria-label\":P(tm)().aria.close},s.value,{onClick:d}),{default:I(()=>[z(t.$slots,`closeicon`,{},()=>[q(bg,{name:`times`})])]),_:3},16,[`aria-label`])):G(``,!0)])]),U(`div`,{class:i(P(w0)(`oui-dialog-content`,e.contentClass)),style:w_(e.contentStyle)},[z(t.$slots,`default`)],6),P(o).footer?(B(),V(`div`,o6,[z(t.$slots,`footer`)])):G(``,!0)]),_:3},16,[`class`,`aria-modal`])],34)):G(``,!0)]),_:3})]),_:3},8,[`open`]))}}),c6={transition:{onAfterAppear(e){let t=e.ownerDocument;t.activeElement===t.body&&e.querySelector(`[autofocus]`)?.focus()}}};Y();var l6=[`tabindex`,`autofocus`,`aria-busy`],u6=R({__name:`OuiConfirm`,props:{visible:{type:Boolean},title:{},confirmLabel:{},cancelLabel:{},danger:{type:Boolean},busy:{type:Boolean}},emits:[`update:visible`,`confirm`,`cancel`,`closed`],setup(e,{emit:t}){let n=e,r=t;function i(){!n.busy&&n.visible&&(r(`cancel`),r(`update:visible`,!1))}function a(e){e.isComposing||(e.preventDefault(),i())}let o=N();L(()=>n.busy,e=>{let t=o.value?.closest(`[role=\"dialog\"]`);n.visible&&t?.contains(document.activeElement)&&xi(()=>{n.visible&&(document.activeElement===document.body||t.contains(document.activeElement))&&(e?o.value?.focus():(document.activeElement===o.value||document.activeElement===document.body)&&t.querySelector(`button[autofocus]`)?.focus())})});let s=null,c=null;L(()=>n.visible,e=>{e&&(s=document.activeElement instanceof HTMLElement&&document.activeElement!==document.body?document.activeElement:null,c=s?.closest(`[role=\"dialog\"]`)??null)});function l(){let e=s,t=c;s=null,c=null,document.activeElement===document.body&&e?.isConnected&&e.getClientRects().length&&e.focus(),e&&document.activeElement===e&&e.scrollIntoView({block:`nearest`,inline:`nearest`}),r(`closed`),document.activeElement===document.body&&t?.isConnected&&t.querySelector(`button:enabled, input:enabled, [tabindex=\"0\"]:not([aria-hidden])`)?.focus()}return(t,n)=>(B(),H(s6,{visible:e.visible,modal:``,pt:P(c6),header:e.title,closable:!e.busy,\"close-on-escape\":!1,onKeydown:pp(dp(a,[`stop`]),[`esc`]),\"data-dlg\":``,\"onUpdate:visible\":n[1]||=e=>e||i(),onAfterHide:l},{footer:I(()=>[q(ev,{label:e.cancelLabel,severity:`secondary`,autofocus:e.danger&&!e.busy,disabled:e.busy,\"data-dlg\":`cancel`,onClick:i},null,8,[`label`,`autofocus`,`disabled`]),q(ev,{label:e.confirmLabel,severity:e.danger?`danger`:void 0,autofocus:!e.danger&&!e.busy,loading:e.busy,\"data-dlg\":`confirm`,onClick:n[0]||=e=>r(`confirm`)},null,8,[`label`,`severity`,`autofocus`,`loading`])]),default:I(()=>[U(`div`,{ref_key:`body`,ref:o,class:`oui-confirm-body`,tabindex:e.busy?0:void 0,autofocus:e.busy||void 0,\"aria-busy\":e.busy||void 0},[z(t.$slots,`default`)],8,l6)]),_:3},8,[`visible`,`pt`,`header`,`closable`,`onKeydown`]))}});Y(),Y(),Y(),Tp.en.dashboard,Y(),Y();var d6=[`data-compact`,`data-stale`],f6=[`data-thumb`],p6={key:0,class:`oui-job-thumb`},m6={class:`oui-job-id`},h6={key:0,class:`oui-job-status`},g6=[`title`],_6={key:0},v6=[`title`],y6={class:`oui-job-progress`},b6={class:`oui-job-figure oui-num`},x6={key:2,\"aria-hidden\":`true`},S6=[`aria-label`,`aria-valuenow`,`aria-valuetext`,`data-indeterminate`],C6={key:1,class:`oui-job-stats`},w6={key:2,class:`oui-job-actions`},T6=R({__name:`OuiJob`,props:{name:{},progress:{},progressLabel:{},count:{},detail:{},progressText:{},detailTitle:{},compact:{type:Boolean},hero:{type:Boolean},stale:{type:Boolean}},setup(e){let t=e,n=J(()=>typeof t.progress==`number`&&Number.isFinite(t.progress)),r=J(()=>n.value?Math.max(0,Math.min(100,t.progress)):0),i=J(()=>t.name.match(/[^_\\-. ]*[_\\-. ]*/g)?.filter(Boolean)??[t.name]);return(t,a)=>(B(),V(`div`,{class:`oui-job`,\"data-compact\":e.compact||void 0,\"data-stale\":e.stale||void 0},[U(`div`,{class:`oui-job-block`,\"data-thumb\":t.$slots.thumb?!0:void 0},[t.$slots.thumb?(B(),V(`div`,p6,[z(t.$slots,`thumb`)])):G(``,!0),U(`div`,m6,[t.$slots.status?(B(),V(`div`,h6,[z(t.$slots,`status`)])):G(``,!0),U(`p`,{class:`oui-job-name`,title:e.name},[(B(!0),V(K,null,Ea(i.value,(e,t)=>(B(),V(K,{key:t},[t?(B(),V(`wbr`,_6)):G(``,!0),W(j(e),1)],64))),128))],8,g6),e.detail?(B(),V(`p`,{key:1,class:`oui-job-detail oui-num oui-truncate`,title:e.detailTitle??e.detail},j(e.detail),9,v6)):G(``,!0)]),U(`div`,y6,[U(`div`,b6,[e.count?(B(),V(K,{key:0},[W(j(e.count),1)],64)):n.value?(B(),V(K,{key:1},[W(j(Math.round(r.value)),1),a[0]||=U(`span`,null,`%`,-1)],64)):(B(),V(`span`,x6,`—`))]),U(`div`,{class:`oui-job-bar`,role:`progressbar`,\"aria-label\":e.progressLabel??e.name,\"aria-valuemin\":`0`,\"aria-valuemax\":`100`,\"aria-valuenow\":n.value?Math.round(r.value):void 0,\"aria-valuetext\":e.progressText,\"data-indeterminate\":!n.value||void 0},[U(`span`,{style:w_(n.value?{width:r.value+`%`}:void 0)},null,4)],8,S6)]),t.$slots.default?(B(),V(`div`,C6,[z(t.$slots,`default`)])):G(``,!0),t.$slots.actions?(B(),V(`div`,w6,[z(t.$slots,`actions`)])):G(``,!0)],8,f6)],8,d6))}});Y(),Y();var E6=[`data-state`,`data-variant`],eb={key:1,class:`oui-status-dot`,\"aria-hidden\":`true`},tb={class:`oui-status-label`},nb=R({__name:`OuiStatus`,props:{state:{},label:{},variant:{}},setup(e){let t={warn:fh,error:ih,offline:uh,stale:nh,pending:nh};return(n,r)=>(B(),V(`span`,{class:`oui-status`,\"data-state\":e.state,\"data-variant\":e.variant??`badge`},[t[e.state]?(B(),H(um,{key:0,icon:t[e.state],size:13},null,8,[`icon`])):(B(),V(`span`,eb)),U(`span`,tb,[z(n.$slots,`default`,{},()=>[W(j(e.label),1)])])],8,E6))}});Y(),Y(),Y(),Y(),Y(),Y();var rb=[`onKeydown`],ib=[`aria-label`,`aria-describedby`,`aria-expanded`],ab=[`id`],ob=8,sb=4,cb=R({__name:`OuiHint`,props:{label:{},text:{},id:{},end:{type:Boolean}},setup(e){let t=e,n=N(!1),r=ga(),i=J(()=>t.id??r),a=N(),o=N(),s=N();async function c(){n.value||(n.value=!0,await xi(),function(){let e=a.value?.getBoundingClientRect(),n=o.value;if(!e||!n)return;let r=document.documentElement.clientWidth,i=document.documentElement.clientHeight,c=n.offsetWidth,l=n.offsetHeight,u=Math.max(ob,Math.min(t.end?e.right+ob-c:e.left-ob,r-ob-c)),d=e.bottom+sb+l<=i-ob||e.top-sb-l<ob;s.value={left:u-e.left+`px`,top:(d?e.height+sb:-(l+sb))+`px`}}())}function l(){n.value=!1}function u(){a.value?.querySelector(`:focus-visible`)||l()}return(t,r)=>(B(),V(`span`,{ref_key:`root`,ref:a,class:`oui-hint`,onMouseenter:c,onMouseleave:u,onFocusin:c,onFocusout:l,onKeydown:pp(dp(l,[`stop`]),[`esc`])},[U(`button`,{type:`button`,class:`oui-hint-btn`,\"aria-label\":e.label,\"aria-describedby\":i.value,\"aria-expanded\":n.value,onClick:c},[q(um,{icon:P(ch),size:14},null,8,[`icon`])],8,ib),ta(U(`span`,{id:i.value,ref_key:`bubble`,ref:o,class:`oui-hint-bubble`,role:`tooltip`,style:w_(s.value)},[z(t.$slots,`default`,{},()=>[W(j(e.text),1)])],12,ab),[[pf,n.value]])],40,rb))}});Y();var lb=[`data-flush`,`data-fill`],ub={key:0,class:`oui-panel-head`},db={key:1,class:`oui-panel-title`},fb={key:3,class:`oui-panel-meta oui-meta`},pb={key:4,class:`oui-panel-actions`},mb={class:`oui-panel-body`},hb={key:1,class:`oui-panel-foot`},gb=R({__name:`OuiPanel`,props:{title:{},icon:{},tone:{},meta:{},hint:{},hintLabel:{},hintId:{},flush:{type:Boolean},fill:{type:Boolean}},setup(e){return(t,n)=>(B(),V(`section`,{class:`oui-panel`,\"data-flush\":e.flush||void 0,\"data-fill\":e.fill||void 0},[e.title||t.$slots.title||t.$slots.actions?(B(),V(`header`,ub,[e.icon?(B(),H(um,{key:0,icon:e.icon,size:16,tone:e.tone??`neutral`,class:`oui-panel-icon`},null,8,[`icon`,`tone`])):G(``,!0),e.title||t.$slots.title?(B(),V(`h2`,db,[z(t.$slots,`title`,{},()=>[W(j(e.title),1)])])):G(``,!0),e.hint||t.$slots.hint?(B(),H(cb,{key:2,id:e.hintId,label:e.hintLabel??e.title??``},{default:I(()=>[z(t.$slots,`hint`,{},()=>[W(j(e.hint),1)])]),_:3},8,[`id`,`label`])):G(``,!0),e.meta||t.$slots.meta?(B(),V(`span`,fb,[z(t.$slots,`meta`,{},()=>[W(j(e.meta),1)])])):G(``,!0),t.$slots.actions?(B(),V(`div`,pb,[z(t.$slots,`actions`)])):G(``,!0)])):G(``,!0),U(`div`,mb,[z(t.$slots,`default`)]),t.$slots.footer?(B(),V(`footer`,hb,[z(t.$slots,`footer`)])):G(``,!0)],8,lb))}});Y(),Y(),Y(),Y(),Y(),Y(),Y(),Y(),Y();var _b=[`data-status`,`data-optional`],vb={class:`oui-req-id`},yb={class:`oui-req-name`},bb={key:0,class:`oui-meta`},xb={key:1,class:`oui-meta oui-req-detail`},Sb={key:2,class:`oui-req-install`},Cb={key:0},wb={key:2,class:`oui-req-url`},Tb={class:`oui-req-side`},Eb=[`disabled`],e8=Symbol(`oui-req-list`),t8=R({__name:`OuiRequirement`,props:{name:{},why:{},status:{},statusLabel:{},detail:{},installText:{},installUrl:{},installLabel:{},checkLabel:{},hideCheck:{type:Boolean},checking:{type:Boolean},disabled:{type:Boolean},optional:{type:Boolean}},emits:[`check`,`open`],setup(e,{emit:t}){let n=ia(e8,void 0),r=t,i={found:`ok`,missing:`warn`,checking:`busy`,unknown:`idle`},a=!!mu()?.vnode.props?.onOpen;return(t,o)=>(B(),V(`div`,{class:`oui-req`,\"data-status\":e.status,\"data-optional\":e.optional||void 0},[U(`div`,vb,[U(`p`,yb,j(e.name),1),e.why?(B(),V(`p`,bb,j(e.why),1)):G(``,!0),e.detail?(B(),V(`p`,xb,j(e.detail),1)):G(``,!0),e.status===`missing`&&(e.installText||e.installUrl)?(B(),V(`p`,Sb,[e.installText?(B(),V(`span`,Cb,j(e.installText),1)):G(``,!0),e.installUrl&&a?(B(),V(`button`,{key:1,type:`button`,class:`oui-req-link`,onClick:o[0]||=t=>r(`open`,e.installUrl)},[q(um,{icon:P(lh),size:13},null,8,[`icon`]),W(j(e.installLabel??e.installUrl),1)])):e.installUrl?(B(),V(`span`,wb,j(e.installUrl),1)):G(``,!0)])):G(``,!0)]),U(`div`,Tb,[q(nb,{state:e.optional&&e.status===`missing`?`idle`:i[e.status]},{default:I(()=>[W(j(e.statusLabel),1)]),_:1},8,[`state`]),e.checkLabel&&!e.hideCheck&&!P(n)?(B(),V(`button`,{key:0,type:`button`,class:`oui-req-check`,disabled:e.disabled||e.checking||e.status===`checking`,onClick:o[1]||=e=>r(`check`)},[q(um,{icon:P(dh),size:14},null,8,[`icon`]),U(`span`,null,j(e.checkLabel),1)],8,Eb)):G(``,!0)])],8,_b))}});Y();var n8={class:`oui-reqs`},r8={class:`oui-reqs-rows`},i8={class:`oui-reqs-foot`},a8=[`disabled`],o8=R({__name:`OuiRequirementList`,props:{checkLabel:{},checking:{type:Boolean},disabled:{type:Boolean}},emits:[`check`],setup(e,{emit:t}){let n=t;return ra(e8,!0),(t,r)=>(B(),V(`div`,n8,[U(`div`,r8,[z(t.$slots,`default`)]),U(`div`,i8,[U(`button`,{type:`button`,class:`oui-req-check`,disabled:e.disabled||e.checking,\"data-test\":`req-check`,onClick:r[0]||=e=>n(`check`)},[q(um,{icon:P(dh),size:14},null,8,[`icon`]),U(`span`,null,j(e.checkLabel),1)],8,a8)])]))}});Y(),Y(),Y();var s8=[`aria-labelledby`,`data-failed`,`data-bare`],c8=[`id`],l8={class:`oui-saved-head`},u8=[`id`,`title`],d8={key:0,class:`oui-meta oui-saved-meta`},f8={class:`oui-saved-actions`},p8={key:1,class:`oui-saved-status`,role:`status`},m8={key:1,class:`oui-meta`},h8={key:2,class:`oui-saved-where`},g8={key:0,class:`oui-meta`},_8={key:3,class:`oui-saved-notes`},v8=R({__name:`OuiSavedCopy`,props:{title:{},labels:{},meta:{},file:{},path:{},failed:{type:Boolean},status:{},statusState:{},opening:{type:Boolean},disabled:{type:Boolean},asked:{type:Boolean},bare:{type:Boolean},openId:{}},emits:[`open`,`copied`],setup(e,{emit:t}){let n=e,r=t,i=ga(),a=N(),o=N(!1),s=N(!1),c;async function l(){if(!n.path)return;let e=await wm(n.path);e||=(o.value=!0,await xi(),await wm(n.path,a.value)),s.value=e,clearTimeout(c),c=setTimeout(()=>{s.value=!1},2e3),r(`copied`,e)}return rl(()=>clearTimeout(c)),(t,n)=>(B(),V(`section`,{class:`oui-saved`,\"aria-labelledby\":P(i),\"data-failed\":e.failed||void 0,\"data-bare\":e.bare||void 0},[e.labels.heading?(B(),V(`p`,{key:0,id:P(i),class:`oui-label`},j(e.labels.heading),9,c8)):G(``,!0),U(`div`,l8,[U(`p`,{id:e.labels.heading?void 0:P(i),class:`oui-saved-title`,title:e.file??e.title},j(e.title),9,u8),e.meta?(B(),V(`span`,d8,j(e.meta),1)):G(``,!0)]),U(`div`,f8,[q(ev,{id:e.openId,label:e.labels.open,severity:e.asked?`secondary`:void 0,loading:e.opening,disabled:e.disabled,\"data-test\":`saved-open`,onClick:n[0]||=e=>r(`open`)},{icon:I(()=>[q(um,{icon:P(ah),size:14},null,8,[`icon`])]),_:1},8,[`id`,`label`,`severity`,`loading`,`disabled`]),e.path&&e.labels.copyPath?(B(),H(ev,{key:0,label:s.value&&e.labels.copied?e.labels.copied:e.labels.copyPath,severity:`secondary`,text:``,size:`small`,\"data-test\":`saved-copy`,onClick:l},{icon:I(()=>[q(um,{icon:s.value?P(eh):P(rh),size:14},null,8,[`icon`])]),_:1},8,[`label`])):G(``,!0),z(t.$slots,`actions`)]),e.status||t.$slots.status?(B(),V(`p`,p8,[z(t.$slots,`status`,{},()=>[e.statusState?(B(),H(nb,{key:0,variant:`plain`,state:e.statusState},{default:I(()=>[W(j(e.status),1)]),_:1},8,[`state`])):(B(),V(`span`,m8,j(e.status),1))])])):G(``,!0),e.path&&(e.failed||o.value)?(B(),V(`div`,h8,[e.labels.path?(B(),V(`p`,g8,j(e.labels.path),1)):G(``,!0),U(`code`,{ref_key:`pathEl`,ref:a,class:`oui-saved-path oui-mono`,\"data-test\":`saved-path`},j(e.path),513)])):G(``,!0),t.$slots.default?(B(),V(`div`,_8,[z(t.$slots,`default`)])):G(``,!0)],8,s8))}}),y8=e=>e.replace(/[.*+?^${}()|[\\]\\\\]/g,`\\\\$&`);Y();var b8=[`id`,`inputmode`,`placeholder`,`disabled`,`readonly`,`aria-valuenow`,`aria-valuemin`,`aria-valuemax`,`aria-invalid`,`data-invalid`],x8={key:0,class:`oui-inputnumber-buttons`},S8=[`disabled`,`onMousedown`],C8=R({inheritAttrs:!1,__name:`InputNumber`,props:{modelValue:{default:null},min:{},max:{},step:{default:1},minFractionDigits:{},maxFractionDigits:{},useGrouping:{type:Boolean,default:!0},locale:{},mode:{default:`decimal`},currency:{},prefix:{},suffix:{},allowEmpty:{type:Boolean,default:!0},showButtons:{type:Boolean},size:{},invalid:{type:Boolean},disabled:{type:Boolean},readonly:{type:Boolean},fluid:{type:Boolean},placeholder:{},inputId:{},inputClass:{},inputStyle:{},inputProps:{},ariaLabel:{},ariaLabelledby:{},pt:{}},emits:[`update:modelValue`,`input`,`blur`,`focus`],setup(e,{expose:t,emit:n}){let r=e,a=n,o=ro(),s=N(null),c=J(()=>function(e){let t={style:e.mode===`currency`?`currency`:`decimal`,currency:e.mode===`currency`?e.currency:void 0,useGrouping:e.useGrouping??!0},n={...t,minimumFractionDigits:e.minFractionDigits,maximumFractionDigits:e.maxFractionDigits??(e.minFractionDigits!==void 0&&e.minFractionDigits>3?e.minFractionDigits:void 0)},r=new Intl.NumberFormat(e.locale,n),i=r.resolvedOptions().maximumFractionDigits??3,a=new Intl.NumberFormat(e.locale,{...t,minimumFractionDigits:0,maximumFractionDigits:0}),o=new Intl.NumberFormat(e.locale,{useGrouping:!0,minimumFractionDigits:1}).formatToParts(-11111.1),s=o.find(e=>e.type===`decimal`)?.value??`.`,c=o.find(e=>e.type===`group`)?.value??`,`,l=o.find(e=>e.type===`minusSign`)?.value??`-`,u=e.prefix??``,d=e.suffix??``,f=e.mode===`currency`?r.formatToParts(1).filter(e=>e.type===`currency`||e.type===`literal`).map(e=>e.value):[];function p(e,t=!1){let n=e;if(!t){if(u&&n.startsWith(u)?n=n.slice(u.length):u&&(n=n.replace(RegExp(`^`+y8(u.trim())),``)),d){for(let e=d.length;e>0;e--)if(n.endsWith(d.slice(0,e))){n=n.slice(0,-e);break}n&&d.includes(n)&&!/\\d/.test(n)&&(n=``)}for(let e of f)e.trim()&&(n=n.split(e).join(``))}let r=``;for(let e of n)/\\d/.test(e)?r+=e:e===s?r+=`.`:(e===`-`||e===l)&&(r+=`-`);return r}function m(t){let n=t.startsWith(`-`)&&(e.min===void 0||e.min<0),[r,...a]=t.replace(/-/g,``).split(`.`),o=i>0&&a.length>0;return(n?`-`:``)+r+(o?`.`+a.join(``).slice(0,i):``)}function h(e){return e==null||!Number.isFinite(e)?``:u+r.format(e)+d}return{decimalSign:s,decimals:i>0,negative:e.min===void 0||e.min<0,canonical:p,tidy:m,typed:function(e,t){let n=e.startsWith(`-`),[i=``,o]=e.replace(`-`,``).split(`.`);if(i===``&&o===void 0)return n?{shown:u+l+d,value:null}:t?{shown:``,value:null}:{shown:h(0),value:0};let c=i.replace(/^0+(?=\\d)/,``)||`0`,f=a.formatToParts(Number(c)).filter(e=>e.type===`integer`||e.type===`group`).map(e=>e.value).join(``);o!==void 0&&(f+=s+o);let p=r.formatToParts(n?-1:1).map(e=>e.type===`integer`?f:e.type===`fraction`||e.type===`decimal`?``:e.value).join(``),m=Number((n?`-`:``)+c+(o?`.`+o:``));return{shown:u+p+d,value:Number.isFinite(m)?m:null}},display:h,parse:function(e){let t=m(p(e.trim().replace(new RegExp(y8(c),`g`),``)));if(!/\\d/.test(t))return null;let n=Number(t);return Number.isFinite(n)?n:null},caretAfter:function(e,t){let n=0,r=e.startsWith(u)?u.length:0,i=e.endsWith(d)?e.length-d.length:e.length;for(;r<i&&n<t;){let t=e[r++];(/\\d/.test(t)||t===s||t===l||t===`-`)&&n++}return r},plain:e=>String(e).replace(`.`,s),tooLong:e=>(e.split(`.`)[1]?.length??0)>i}}(r)),l=e=>e===null?r.allowEmpty?null:Math.max(0,r.min??0):r.min!==void 0&&r.min!==null&&e<r.min?r.min:r.max!==void 0&&r.max!==null&&e>r.max?r.max:e,u=N(r.modelValue??null),d=N(c.value.display(u.value));function f(e){u.value=e,d.value=c.value.display(e),s.value&&(s.value.value=d.value)}L(()=>r.modelValue,e=>f(e??null)),L(c,()=>f(u.value));function p(e,t,n){let i=c.value,{shown:o,value:l}=i.typed(t,r.allowEmpty);d.value=o;let f=s.value;f.value=o;let p=i.caretAfter(o,/\\d/.test(t)?n:o.length);f.setSelectionRange(p,p),function(e,t){Object.is(t,u.value)||(u.value=t,a(`input`,{originalEvent:e,value:t}))}(e,l)}let m=()=>r.disabled||r.readonly;function h(e,t,n){let i=s.value,a=c.value,o=i.value,l=i.selectionStart??o.length,u=i.selectionEnd??l,d=a.canonical(o.slice(0,l)),f=a.canonical(o.slice(u));l===u&&n===`back`&&(d=d.slice(0,-1)),l===u&&n===`forward`&&(f=f.slice(1));let m=a.canonical(t,!0);if(m===`.`||m===`-`&&!n){if(m===`.`&&(!a.decimals||r.readonly))return;if(m===`.`&&(d+f).includes(`.`)){let e=a.caretAfter(o,(d+f).indexOf(`.`)+1);i.setSelectionRange(e,e);return}if(m===`-`&&(!a.negative||d!==``||f.startsWith(`-`)))return}let h=a.tidy(d+m+f);m&&!n&&a.tooLong(d+m+f)||p(e,h,Math.max(0,d.length+m.length))}function g(e){if(m()||e.ctrlKey||e.metaKey||e.altKey||e.key===`Enter`||e.key.length!==1)return;e.preventDefault();let t=c.value;(/\\d/.test(e.key)||e.key===`-`||e.key===t.decimalSign)&&h(e,e.key)}function _(e){if(r.disabled||e.defaultPrevented)return;let t=e.key;if(t===`Enter`){b();return}if(t===`ArrowUp`||t===`ArrowDown`){e.preventDefault(),r.readonly||S(e,t===`ArrowUp`?1:-1);return}let n=t===`Home`?r.min:t===`End`?r.max:void 0;n!=null&&!r.readonly&&!e.shiftKey?(e.preventDefault(),ee(e,n)):r.readonly||t!==`Backspace`&&t!==`Delete`||e.ctrlKey||e.metaKey||e.altKey||(e.preventDefault(),h(e,``,t===`Backspace`?`back`:`forward`))}function v(e){if(e.preventDefault(),m())return;let t=e.clipboardData?.getData(`text/plain`)??``,n=c.value.parse(t);n!==null&&h(e,c.value.plain(n))}function y(e){let t=e.target,n=c.value;if(m()){t.value=d.value;return}let r=t.selectionStart??t.value.length;p(e,n.tidy(n.canonical(t.value)),n.canonical(t.value.slice(0,r)).length)}function b(){let e=c.value,t=l(e.parse(s.value.value));f(t),a(`update:modelValue`,t)}function x(e){if(r.readonly)a(`blur`,{originalEvent:e,value:s.value.value});else{let t=s.value.value;a(`blur`,{originalEvent:e,value:t}),b()}}function S(e,t){if(m())return;let n=c.value.parse(s.value.value)??0,i=10**Math.max(C(n),C(r.step));ee(e,l((Math.round(n*i)+Math.round(r.step*i)*t)/i))}function ee(e,t){let n=!Object.is(t,u.value);f(t),a(`update:modelValue`,t),n&&a(`input`,{originalEvent:e,value:t})}let C=e=>(String(e).split(`.`)[1]??``).length,w;function T(){clearTimeout(w),w=void 0}rl(T),el(()=>{s.value&&(s.value.value=d.value),xi()});let te=J(()=>Object.fromEntries(Object.entries(o).filter(([e])=>!e.startsWith(`aria-`)&&e!==`class`))),E=J(()=>({...Object.fromEntries(Object.entries(o).filter(([e])=>e.startsWith(`aria-`))),...r.ariaLabel?{\"aria-label\":r.ariaLabel}:{},...r.ariaLabelledby?{\"aria-labelledby\":r.ariaLabelledby}:{},...r.inputProps,...r.pt?.pcInputText?.root})),ne=J(()=>w0(`oui-inputnumber`,{\"oui-inputnumber-fluid\":r.fluid,\"oui-inputnumber-stacked\":r.showButtons,\"oui-inputnumber-sm\":r.size===`small`,\"oui-invalid\":r.invalid},o.class)),re=J(()=>w0(`oui-input oui-inputnumber-input`,{\"oui-input-sm\":r.size===`small`,\"oui-input-fluid\":r.fluid,\"oui-invalid\":r.invalid},r.inputClass));return t({input:s}),(t,n)=>(B(),V(`span`,ps(te.value,{class:ne.value}),[U(`input`,ps({id:e.inputId,ref_key:`field`,ref:s,type:`text`,role:`spinbutton`,autocomplete:`off`,inputmode:e.min!==void 0&&e.min>=0?c.value.decimals?`decimal`:`numeric`:`text`,class:re.value,style:e.inputStyle,placeholder:e.placeholder,disabled:e.disabled,readonly:e.readonly,\"aria-valuenow\":u.value??void 0,\"aria-valuemin\":e.min,\"aria-valuemax\":e.max,\"aria-invalid\":e.invalid||void 0,\"data-invalid\":e.invalid||void 0},E.value,{onKeypress:g,onKeydown:_,onPaste:v,onInput:y,onFocus:n[0]||=e=>a(`focus`,e),onBlur:x}),null,16,b8),e.showButtons?(B(),V(`span`,x8,[(B(),V(K,null,Ea([[1,`up`],[-1,`down`]],([t,n])=>U(`button`,{key:n,type:`button`,tabindex:`-1`,\"aria-hidden\":`true`,class:i([`oui-inputnumber-button`,`oui-inputnumber-`+n]),disabled:e.disabled,onMousedown:e=>function(e,t){if(m()||e.button!==0)return;e.preventDefault(),s.value?.focus();let n=r=>{w=setTimeout(()=>{S(e,t),n(40)},r)};S(e,t),T(),n(500)}(e,t),onMouseup:T,onMouseleave:T},[q(bg,{name:t>0?`angleUp`:`angleDown`,size:e.size===`small`?12:14},null,8,[`name`,`size`])],42,S8)),64))])):G(``,!0)],16))}});Y(),Y(),Y();var w8={info:5e3,success:5e3,warn:8e3,error:0},T8=on({list:[]}),E8=new Map,ex=new Map,tx=new Set,nx=1,rx=typeof document<`u`,ix=()=>!rx||document.visibilityState!==`hidden`&&(typeof document.hasFocus!=`function`||document.hasFocus()),ax=ix();function ox(e){let t=E8.get(e),n=ex.get(e);t&&n&&(clearTimeout(t),E8.delete(e),n.ms=Math.max(1e3,n.ms-(Date.now()-n.since)))}function sx(e){let t=ex.get(e);t&&!E8.has(e)&&!tx.has(e)&&ax&&(t.since=Date.now(),E8.set(e,setTimeout(()=>lx(e),t.ms)))}function cx(){let e=ix();if(e!==ax){ax=e;for(let e of[...ex.keys()])(ax?sx:ox)(e)}}rx&&typeof window<`u`&&(document.addEventListener(`visibilitychange`,cx),window.addEventListener(`focus`,cx),window.addEventListener(`blur`,cx),window.addEventListener(`pointerdown`,cx,!0),window.addEventListener(`keydown`,cx,!0));function lx(e){clearTimeout(E8.get(e)),E8.delete(e),ex.delete(e),tx.delete(e),T8.list=T8.list.filter(t=>t.id!==e)}function ux(e){tx.add(e),ox(e)}function dx(e){let t=e.tone??`info`,n=t===`error`?0:e.timeout??(e.action?Math.max(8e3,w8[t]):w8[t]),r=e.key?T8.list.find(t=>t.key===e.key):void 0;for(r&&lx(r.id);T8.list.length>=4;)lx((T8.list.find(e=>e.tone!==`error`&&!e.action)??T8.list[0]).id);let i=nx++;return T8.list=[...T8.list,{id:i,tone:t,title:e.title,body:e.body,action:e.action,key:e.key,timeout:n}],n>0&&(ex.set(i,{ms:n,since:Date.now()}),sx(i)),i}var fx=sn(T8);Y(),Y(),Y(),Y(),Y(),Y(),Y();var px=[`data-position`,`aria-label`],mx=[`data-toast-id`,`data-tone`,`data-toast-tone`,`role`,`aria-live`,`onMouseenter`,`onMouseleave`,`onFocusin`,`onFocusout`],hx={class:`oui-toast-text`},gx={key:0,class:`oui-toast-body`},_x=[`onClick`],vx=[`aria-label`,`title`,`onClick`],yx=R({__name:`OuiToastHost`,props:{closeLabel:{},label:{},position:{}},setup(e){let t=e,n={info:`info`,success:`success`,warn:`warn`,error:`danger`},r={info:ch,success:eh,warn:fh,error:ih},a=new Map;function o(e,t){let n=t.currentTarget;queueMicrotask(()=>{!n.matches(`:hover`)&&!n.contains(document.activeElement)&&function(e){tx.delete(e),sx(e)}(e)})}return L(()=>fx.list.map(e=>e.id),e=>{let t=document.activeElement instanceof HTMLElement?document.activeElement.closest(`[data-toast-id]`):null,n=Number(t?.dataset.toastId);if(t&&!e.includes(n)){let e=a.get(n),t=e?.isConnected?e:document.querySelector(`main, #app`);t&&!t.hasAttribute(`tabindex`)&&!t.matches(`a[href], button, input, select, textarea`)&&t.setAttribute(`tabindex`,`-1`),t?.focus({preventScroll:!0})}for(let t of a.keys())e.includes(t)||a.delete(t)},{flush:`sync`}),(e,s)=>(B(),V(`section`,{class:`oui-toasts`,\"data-position\":t.position??`bottom-right`,\"aria-label\":t.label??P(Ep)().common.notifications},[q(cp,{name:`oui-toast`},{default:I(()=>[(B(!0),V(K,null,Ea(P(fx).list,e=>(B(),V(`div`,{key:e.id,class:i([`oui-toast`,{\"oui-toast-compact\":e.action&&P(fx).list.length>=3}]),\"data-toast-id\":e.id,\"data-tone\":n[e.tone],\"data-toast-tone\":e.tone,role:e.tone===`error`?`alert`:`status`,\"aria-live\":e.tone===`error`?`assertive`:`polite`,\"aria-atomic\":`true`,onMouseenter:t=>P(ux)(e.id),onMouseleave:t=>o(e.id,t),onFocusin:t=>function(e,t){ux(e);let n=t.relatedTarget;n instanceof HTMLElement&&!t.currentTarget.contains(n)&&a.set(e,n)}(e.id,t),onFocusout:t=>o(e.id,t)},[q(um,{icon:r[e.tone],size:14,tile:``,tone:n[e.tone]},null,8,[`icon`,`tone`]),U(`p`,hx,[U(`strong`,null,j(e.title),1),e.body?(B(),V(`span`,gx,j(` `+e.body),1)):G(``,!0)]),e.action?(B(),V(`button`,{key:0,type:`button`,class:`oui-toast-action`,onClick:t=>function(e,t){try{t()}finally{lx(e)}}(e.id,e.action.run)},j(e.action.label),9,_x)):G(``,!0),U(`button`,{type:`button`,class:`oui-toast-close`,\"aria-label\":t.closeLabel??P(Ep)().common.close,title:t.closeLabel??P(Ep)().common.close,onClick:t=>P(lx)(e.id)},[q(um,{icon:P(ph),size:14},null,8,[`icon`])],8,vx)],42,mx))),128))]),_:1})],8,px))}});Y(),Y();var bx=Symbol(`organizer`);function xx(){let e=ia(bx);if(!e)throw Error(`Organizer store is not provided`);return e}Y();var Sx=[`role`,`aria-live`],Cx={class:`oui-message-content`},wx={class:`oui-message-text`},Tx=[`aria-label`],Ex=R({__name:`Message`,props:{severity:{default:`info`},closable:{type:Boolean},size:{}},emits:[`close`],setup(e,{emit:t}){let n=e,r=t,a=N(!0),o=J(()=>n.severity===`error`||n.severity===`warn`);function s(e){a.value=!1,r(`close`,e)}return(t,r)=>a.value?(B(),V(`div`,{key:0,class:i([`oui-message`,`oui-message-${n.severity}`,{\"oui-message-sm\":e.size===`small`}]),role:o.value?`alert`:`status`,\"aria-live\":o.value?`assertive`:`polite`,\"aria-atomic\":`true`},[U(`div`,Cx,[z(t.$slots,`icon`),U(`div`,wx,[z(t.$slots,`default`)]),e.closable?(B(),V(`button`,{key:0,type:`button`,class:`oui-message-close`,\"aria-label\":P(tm)().aria.close,onClick:s},[z(t.$slots,`closeicon`,{},()=>[q(bg,{name:`times`,size:13})])],8,Tx)):G(``,!0)])],10,Sx)):G(``,!0)}});Y();var e5=[`data-checked`,`data-disabled`],t5=[`id`,`name`,`checked`,`data-checked`,`disabled`,`aria-invalid`],n5=R({inheritAttrs:!1,__name:`RadioButton`,props:{modelValue:{},value:{},binary:{type:Boolean},name:{},inputId:{},invalid:{type:Boolean},disabled:{type:Boolean},readonly:{type:Boolean},size:{}},emits:[`update:modelValue`,`change`],setup(e,{emit:t}){let n=e,r=t,i=ro(),a=N(null),o=J(()=>n.binary?!!n.modelValue:n.modelValue!==void 0&&T0(n.modelValue,n.value));async function s(e){n.readonly||(r(`update:modelValue`,n.binary?!0:n.value),r(`change`,e)),await xi();let t=a.value?.name?document.querySelectorAll(`input.oui-radio-input[name=\"${CSS.escape(a.value.name)}\"]`):a.value?[a.value]:[];for(let e of t)e.checked=e.dataset.checked===`true`}let c=()=>{a.value&&(a.value.checked=o.value)};L(o,c,{flush:`post`}),el(c);let l=J(()=>Object.fromEntries(Object.entries(i).filter(([e])=>e===`style`||e===`title`||e.startsWith(`data-`)))),u=J(()=>Object.fromEntries(Object.entries(i).filter(([e])=>!(e===`class`||e===`style`||e===`title`||e.startsWith(`data-`))))),d=J(()=>w0(`oui-radio`,{\"oui-invalid\":n.invalid,\"oui-disabled\":n.disabled},i.class));return(t,n)=>(B(),V(`span`,ps(l.value,{class:d.value,\"data-checked\":o.value||void 0,\"data-disabled\":e.disabled||void 0}),[U(`input`,ps(u.value,{id:e.inputId,ref_key:`input`,ref:a,type:`radio`,class:`oui-radio-input`,name:e.name,checked:o.value,\"data-checked\":o.value,disabled:e.disabled,\"aria-invalid\":e.invalid||void 0,onChange:s}),null,16,t5),n[0]||=U(`span`,{class:`oui-radio-box`,\"aria-hidden\":`true`},[U(`span`,{class:`oui-radio-dot`})],-1)],16,e5))}}),r5=e=>e>0?Math.max(.1,Math.round(e/1e5)/10):0,i5=new Intl.PluralRules(`pl-PL`),a5=(e,t,n,r)=>{let i=i5.select(e);return i===`one`?t:i===`few`?n:r},o5=new Intl.PluralRules(`ru-RU`),s5=(e,t,n,r)=>{let i=o5.select(e);return i===`one`?t:i===`many`?r:n},$=(e,t,n)=>e===1?t:n,c5=new Map([[`pt`,`pt-BR`],[`es`,`es`],[`de`,`de`],[`zh`,`zh-CN`],[`pl`,`pl`],[`ru`,`ru`]]),l5={en:`en-US`,\"pt-BR\":`pt-BR`,es:`es`,de:`de`,\"zh-CN\":`zh-CN`,pl:`pl-PL`,ru:`ru-RU`};function u5(e){if(e===`es`||e===`de`){let t=(typeof navigator<`u`?navigator.languages??[]:[]).find(t=>t.toLowerCase().startsWith(e+`-`));if(t&&Intl.NumberFormat.supportedLocalesOf(t).length)return t}return l5[e]}var d5=new Map;function f5(e){let t=d5.get(e);t||(t=new Intl.NumberFormat(u5(e),{maximumFractionDigits:2}),d5.set(e,t));let n=t;return e=>n.format(e)}var p5={en:function(e){return{title:`Organizer`,sub:`Shape-Aware Arrange: fits and fills the plate by each part's outline.`,spacingLabel:`Spacing between parts`,spacingHelp:`Gap kept between each part's top-down outline, the bed edge and excluded areas. When the plate prints one object at a time, Orca's extruder clearance can raise it; the result says so.`,goHelp:`Fits the plate's objects and adds nothing. The result is a new file; your project is not changed.`,fillHelp:`Arranges the originals, then takes turns adding copies of parts that fit, up to 300 copies. Parts that did not fit are listed separately.`,busyHint:`A run is in progress. Wait for it to finish, or cancel it, to change these.`,adv:`Advanced`,advMeta:`rotation, copies, edge margin`,help:`How it works`,result:`Result`,nothingYet:`Nothing arranged yet`,nothingYetText:`Arrange fits the plate's objects by their real outline. Fill then adds copies until nothing more fits. The result is a new file; your project is not changed.`,again:`New arrangement`,statusOffline:`No answer`,statusProblem:`No project`,statusReading:`Reading…`,rotationLabel:`Rotation`,optAuto:`Any angle`,optRight:`Keep angle or align to bed axes`,copiesLabel:`Most copies to add when filling`,copiesHelp:`Fill stops after this many copies, or sooner when the plate is full. Leave it empty to fill the plate (up to 300).`,copiesEmpty:`Until full`,marginErr:`Enter 0 to 50 mm with at most one decimal place.`,marginLabel:`Bed edge margin`,marginHelp:`Extra room kept free along every bed edge, on top of the spacing, so a skirt or brim fits. 0 mm keeps the usual layout (up to 50 mm).`,optKeep:`Do not rotate`,rotationHelp:`Any angle tries orientations in 1° steps. Axis alignment keeps the current angle or uses 0°, 90°, 180° or 270° relative to the bed. Do not rotate keeps the current angle.`,cancel:`Cancel`,cancelPending:`Cancelling…`,open:`Open in OrcaSlicer`,openAgain:`Open again`,copy:`Copy path`,retry:`Try again`,retrying:`Trying…`,foot:`Brims, supports and skirts are not counted. Check the plate before printing.`,barLabel:`Progress`,loadingLabel:`Loading the project`,go:e=>`Arrange plate `+e.plate,fill:e=>`Fill plate `+e.plate,goNone:`Arrange current plate`,fillNone:`Fill current plate`,untitled:`untitled`,untitledProject:`Untitled project`,ref:e=>e.name+`, plate `+e.plate,sep:`: `,list:`, `,ctx:t=>t.name+` · plate `+t.plate+` selected`+(t.objects==null?``:` · `+e(t.objects)+` `+$(t.objects,`object`,`objects`)+` in the project`),ctxProblem:`Could not read the project. Open a project in OrcaSlicer, then try again.`,reading:`Reading project…`,emptyProject:`No objects found in the project. Add parts to a plate first.`,starting:`Starting…`,spacingErr:`Enter a spacing of 0 mm or more.`,spacingPasteErr:`Paste a number in millimetres with up to three decimal places. The only optional unit is mm.`,stale:e=>`The run below is for `+e.ref+`, not the current selection.`,offline:`Organizer is not answering.`,offlineHelp:`Check that it is enabled under Plugins in OrcaSlicer. Retrying automatically.`,bridgeMissing:`Waiting for the OrcaSlicer connection. Open Organizer in OrcaSlicer. This panel will reconnect automatically.`,launchMissing:`The plugin did not confirm the start. Check saved copies before starting again.`,checkRun:`Check status`,phase:{read:`Reading the project…`,footprint:`Measuring part outlines`,place:`Placing parts`,patterns:`Trying repeating patterns`,fill:`Adding copies`},plateLabel:e=>`Plate `+e.plate,countShort:t=>e(t.i+1)+` of `+e(t.n),count:t=>t.n==null?e(t.count??0)+` `+$(t.count??0,`copy`,`copies`)+` added`:e(t.i+1)+` of `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: cancelling…`,cancelled:e=>e.ref+`: cancelled. No arranged copy was saved or opened.`,cancelRemaining:e=>e.ref+`: cancelled. A temporary file remains at`,retryCleanup:`Retry file removal`,saving:e=>e.ref+`: saving the arranged copy…`,act:{arrange:`arrange`,fill:`fill`},failed:e=>e.ref+`: could not `+e.act+`.`,startFailed:e=>`Could not start: `+e.why,next:`Next: `,detailsLabel:`Technical details`,detailsCopy:`Copy`,detailsCopied:`Copied`,err:{bad_number:[`Spacing must be a number, 0 mm or more.`,`Enter a value such as 2 and try again.`],bad_step:[`The rotation step must be a number, 0° or more.`,`Use a step such as 15, or 0 to keep each part's orientation, and try again.`],bad_res:[`The grid size must be a number above 0 mm.`,`Use a grid size such as 0.5 and try again.`],bad_copies:t=>[`The number of copies must be a whole number from 1 to `+e(t.max)+`.`,`Enter a number of copies such as 10, or leave it empty to fill the plate, and try again.`],bad_rotation:[`Choose a rotation mode that keeps the angle, aligns to the bed axes or allows any angle.`,`Choose one of the three options.`],selection_changed:[`The selected project or plate changed.`,`Check the current selection and click again.`],no_model:[`The project file has no 3D model.`,`Save the project again in OrcaSlicer and retry.`],bad_unit:e=>[`The project uses `+e.unit+` as its unit; only millimetres can be arranged.`,`Convert the model to millimetres in OrcaSlicer, save it and retry.`],no_build:[`The project file has no build section.`,`Save the project again in OrcaSlicer and retry.`],bad_settings:e=>[e.whole?`The project file has a setting that is not a number.`:`The project has an invalid setting.`,`Save the project again in OrcaSlicer and retry.`],build_layout:[`The project file's layout cannot be edited safely.`,`Save the project again in OrcaSlicer (this rewrites the file) and retry.`],plate_missing:e=>[`Plate `+e.plate+` is not in the project's plate list.`,`Select an existing plate and retry.`],plate_gone:e=>[`Plate `+e.plate+` does not exist: the project has `+e.plates+` `+$(e.plates,`plate`,`plates`)+`.`,`Select one of the existing plates and retry.`],plate_locked:e=>[`Plate `+e.plate+` is locked in OrcaSlicer.`,`Unlock the plate in OrcaSlicer, then try again.`],plate_empty:e=>[`Plate `+e.plate+` has no printable objects.`,`Select another plate, or add parts to this one.`],bed_small:t=>[`The bed is smaller than the `+e(t.res)+` mm grid used to place parts.`,`Check the printer's bed shape in OrcaSlicer.`],spacing_large:t=>[`A spacing of `+e(t.spacing)+` mm leaves no room on this bed.`,`Enter a spacing below `+e(t.limit)+` mm and try again.`],bad_margin:t=>[`The bed edge margin must be a number from 0 to `+e(t.max)+` mm.`,`Enter a margin such as 5, or 0 for none, and try again.`],margin_large:t=>[`A bed edge margin of `+e(t.margin)+` mm leaves no room on this bed.`,`Enter a margin below `+e(t.limit)+` mm, or a smaller spacing, and try again.`],clearance_large:t=>[`The plate prints by object, and the printer's extruder clearance radius of `+e(t.clearance)+` mm leaves no room on this bed.`,`Set the extruder clearance radius below `+e(t.limit)+` mm in the printer settings, or print layer by layer, and try again.`],missing_requirements:e=>[`Arrange and Fill need `+e.names+`, which could not be loaded.`,`Reinstall the plugin from Orca Cloud, restart OrcaSlicer and try again.`],unexpected:[`Something unexpected went wrong.`,`Try again. If it keeps happening, the details below help to diagnose it.`]},saveBusy:`Another window is using the copies folder. Run Arrange or Fill again when it finishes.`,saveFailed:e=>e.ref+`: could not save the arranged copy.\n"
    "Nothing was opened; earlier copies are unchanged.`,res:{placed:t=>`Placed `+e(t.placed)+` `+$(t.placed,`object`,`objects`)+`.`,added:t=>`Filled the plate with `+e(t.added)+` extra `+$(t.added,`copy`,`copies`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Stopped at the `+e(t.max)+`-copy limit.`,tower:`Kept an estimated prime tower area free, brim included. Its real size is only known after slicing: check it in Orca.`,clearance:t=>`Print sequence is By object: kept `+e(t.clearance)+` mm XY clearance between parts. Orca still checks height and print order.`,keep:`Rotation was off: every part kept its orientation.`,right:`Parts kept their angle or aligned to the bed axes.`,unplaced:e=>`Did not fit (moved above the plate): `+e.names},resWhat:{arrange:e=>`Plate `+e.plate+` arranged`,fill:e=>`Plate `+e.plate+` filled`},checkTitle:`Check before printing`,open_:{asked:`OrcaSlicer was asked to open this copy, in a new window unless single-instance mode is on.`,dirty:`If the copy did not open, save or discard your changes in OrcaSlicer, then open it by hand.`,later:`Finished while the panel was closed. The copy is not open yet.`,failed:`Could not open it automatically. Open the file by hand.`,none:`Could not find OrcaSlicer to open it. Open the file by hand.`},copied:`Path copied.`,close:`Close`,savedTitle:`Saved copies`,savedRecovery:`Recovery folder`,savedBusy:`Close other OrcaSlicer windows to check which copies can be moved.`,savedUnavailable:`Could not check saved copies. Check access to the plugin folder and try again.`,savedChanged:`The list of eligible copies changed. Review it and confirm again.`,savedMeta:t=>e(t.count)+` `+$(t.count,`copy`,`copies`)+`, `+e(r5(t.bytes))+` MB`,savedText:t=>`You can move copies older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` to a recovery folder. The open project and the last successful copy stay here. Check for edits first.`,savedRemove:t=>`Move copies older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` (`+e(t.old)+`)`,savedNone:t=>`No copies older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` are eligible to move.`,savedConfirmTitle:`Move old copies?`,savedConfirmText:t=>`Move `+e(t.old)+` `+$(t.old,`copy`,`copies`)+` older than `+e(t.days)+` `+$(t.days,`day`,`days`)+` (`+e(r5(t.bytes))+` MB) to a recovery folder in plugin storage? To free up disk space, delete the files there manually.`,savedConfirm:`Move`,savedKeep:`Keep them`,savedRemoved:t=>`Moved `+e(t.count)+` `+$(t.count,`copy`,`copies`)+` (`+e(r5(t.bytes))+` MB).`,savedFailed:t=>`Could not move `+e(t.failed)+` `+$(t.failed,`copy`,`copies`)+`. Close any open copies and try again.`,savedNothing:`Nothing was moved.`,notifications:`Notifications`,copyFail:`Copy failed. Path selected. Press Ctrl+C (⌘C on Mac).`,req:`Requirements`,reqBlocked:e=>`Arrange and Fill are off: `+e.names+` could not be loaded. See Requirements below.`,reqMissing:`Not found`,reqWhy:`Needed to measure part outlines.`,reqFix:`OrcaSlicer installs it with the plugin. Reinstall the plugin from Orca Cloud so OrcaSlicer installs its packages again, then restart OrcaSlicer.`,reqCheck:`Check again`,reqChecking:`Checking…`}},\"pt-BR\":function(e){return{title:`Organizer`,sub:`Shape-Aware Arrange: encaixa e preenche a placa pelo contorno de cada peça.`,spacingLabel:`Espaçamento entre peças`,spacingHelp:`Folga mantida entre o contorno de cada peça visto de cima, a borda da mesa e as áreas excluídas. Se a placa imprime um objeto por vez, a folga da extrusora do Orca pode aumentá-la; o resultado avisa.`,goHelp:`Encaixa os objetos da placa e não adiciona nada. O resultado é um arquivo novo; o seu projeto não é alterado.`,fillHelp:`Arruma os originais e adiciona em rodízio até 300 cópias das peças que couberam. As peças que não couberam aparecem em uma lista separada.`,busyHint:`Uma execução está em andamento. Aguarde o fim, ou cancele, para alterar estes campos.`,adv:`Avançado`,advMeta:`rotação, cópias, margem da borda`,help:`Como funciona`,result:`Resultado`,nothingYet:`Nada arrumado ainda`,nothingYetText:`Arrumar encaixa os objetos da placa pelo contorno real. Preencher depois adiciona cópias até não caber mais nada. O resultado é um arquivo novo; o seu projeto não é alterado.`,again:`Nova arrumação`,statusOffline:`Sem resposta`,statusProblem:`Sem projeto`,statusReading:`Lendo…`,rotationLabel:`Rotação`,optAuto:`Qualquer ângulo`,optRight:`Manter o ângulo ou alinhar aos eixos da mesa`,copiesLabel:`Máximo de cópias ao preencher`,copiesHelp:`O preenchimento para depois deste número de cópias, ou antes, se a placa encher. Deixe vazio para preencher a placa (até 300).`,copiesEmpty:`Até encher`,marginErr:`Digite de 0 a 50 mm com no máximo uma casa decimal.`,marginLabel:`Margem da borda da mesa`,marginHelp:`Espaço extra mantido livre ao longo de cada borda da mesa, além do espaçamento, para caber um skirt ou brim. 0 mm mantém o arranjo usual (até 50 mm).`,optKeep:`Não girar`,rotationHelp:`Qualquer ângulo testa orientações de 1° em 1°. O alinhamento aos eixos mantém o ângulo atual ou usa 0°, 90°, 180° ou 270° em relação à mesa. Não girar mantém o ângulo atual.`,cancel:`Cancelar`,cancelPending:`Cancelando…`,open:`Abrir no OrcaSlicer`,openAgain:`Abrir de novo`,copy:`Copiar caminho`,retry:`Tentar novamente`,retrying:`Tentando…`,foot:`Brim, suportes e skirt não entram na conta. Confira a placa antes de imprimir.`,barLabel:`Progresso`,loadingLabel:`Carregando o projeto`,go:e=>`Arrumar placa `+e.plate,fill:e=>`Preencher placa `+e.plate,goNone:`Arrumar placa atual`,fillNone:`Preencher placa atual`,untitled:`sem título`,untitledProject:`Projeto sem título`,ref:e=>e.name+`, placa `+e.plate,sep:`: `,list:`, `,ctx:t=>t.name+` · placa `+t.plate+` selecionada`+(t.objects==null?``:` · `+e(t.objects)+` `+$(t.objects,`objeto`,`objetos`)+` no projeto`),ctxProblem:`Não foi possível ler o projeto. Abra um projeto no OrcaSlicer e tente novamente.`,reading:`Lendo o projeto…`,emptyProject:`Nenhum objeto encontrado no projeto. Adicione peças a uma placa primeiro.`,starting:`Iniciando…`,spacingErr:`Informe um espaçamento de 0 mm ou mais.`,spacingPasteErr:`Cole um número em milímetros com até três casas decimais. A única unidade opcional é mm.`,stale:e=>`A execução abaixo é de `+e.ref+`, não da seleção atual.`,offline:`O Organizer não está respondendo.`,offlineHelp:`Confira se ele está ativado em Plugins no OrcaSlicer. Tentando de novo automaticamente.`,bridgeMissing:`Aguardando a conexão com o OrcaSlicer. Abra o Organizer no OrcaSlicer. O painel vai se reconectar automaticamente.`,launchMissing:`O plugin não confirmou o início. Confira as cópias salvas antes de iniciar de novo.`,checkRun:`Verificar andamento`,phase:{read:`Lendo o projeto…`,footprint:`Medindo o contorno das peças`,place:`Posicionando as peças`,patterns:`Testando padrões repetidos`,fill:`Adicionando cópias`},plateLabel:e=>`Placa `+e.plate,countShort:t=>e(t.i+1)+` de `+e(t.n),count:t=>t.n==null?e(t.count??0)+` `+$(t.count??0,`cópia adicionada`,`cópias adicionadas`):e(t.i+1)+` de `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: cancelando…`,cancelled:e=>e.ref+`: cancelado. Nenhuma cópia arrumada foi salva ou aberta.`,cancelRemaining:e=>e.ref+`: cancelado. Ainda há um arquivo temporário em`,retryCleanup:`Tentar remover o arquivo de novo`,saving:e=>e.ref+`: salvando a cópia arrumada…`,act:{arrange:`arrumar`,fill:`preencher`},failed:e=>e.ref+`: não foi possível `+e.act+`.`,startFailed:e=>`Não foi possível iniciar: `+e.why,next:`Próximo passo: `,detailsLabel:`Detalhes técnicos`,detailsCopy:`Copiar`,detailsCopied:`Copiado`,err:{bad_number:[`O espaçamento deve ser um número de 0 mm ou mais.`,`Digite um valor como 2 e tente novamente.`],bad_step:[`O passo de rotação deve ser um número de 0° ou mais.`,`Use um passo como 15, ou 0 para manter a orientação de cada peça, e tente novamente.`],bad_res:[`O tamanho da grade deve ser um número acima de 0 mm.`,`Use um tamanho de grade como 0,5 e tente novamente.`],bad_copies:t=>[`O número de cópias deve ser um número inteiro de 1 a `+e(t.max)+`.`,`Digite um número de cópias como 10, ou deixe vazio para preencher a placa, e tente novamente.`],bad_rotation:[`A rotação pode manter o ângulo, alinhar aos eixos da mesa ou permitir qualquer ângulo.`,`Escolha uma das três opções.`],selection_changed:[`O projeto ou a placa selecionada mudou.`,`Confira a seleção atual e clique de novo.`],no_model:[`O arquivo do projeto não tem modelo 3D.`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],bad_unit:e=>[`O projeto usa `+e.unit+` como unidade; só é possível arrumar em milímetros.`,`Converta o modelo para milímetros no OrcaSlicer, salve e tente novamente.`],no_build:[`O arquivo do projeto não tem a seção de montagem (build).`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],bad_settings:e=>[e.whole?`O arquivo do projeto tem uma configuração que não é um número.`:`O projeto tem uma configuração inválida.`,`Salve o projeto de novo no OrcaSlicer e tente novamente.`],build_layout:[`A estrutura do arquivo do projeto não pode ser editada com segurança.`,`Salve o projeto de novo no OrcaSlicer (isso reescreve o arquivo) e tente novamente.`],plate_missing:e=>[`A placa `+e.plate+` não está na lista de placas do projeto.`,`Selecione uma placa existente e tente novamente.`],plate_gone:e=>[`A placa `+e.plate+` não existe: o projeto tem `+e.plates+` `+$(e.plates,`placa`,`placas`)+`.`,`Selecione uma das placas existentes e tente novamente.`],plate_locked:e=>[`A placa `+e.plate+` está travada no OrcaSlicer.`,`Destrave a placa no OrcaSlicer e tente novamente.`],plate_empty:e=>[`A placa `+e.plate+` não tem objetos imprimíveis.`,`Selecione outra placa ou adicione peças a esta.`],bed_small:t=>[`A mesa é menor que a grade de `+e(t.res)+` mm usada para posicionar as peças.`,`Confira o formato da mesa da impressora no OrcaSlicer.`],spacing_large:t=>[`Um espaçamento de `+e(t.spacing)+` mm não deixa espaço nesta mesa.`,`Digite um espaçamento menor que `+e(t.limit)+` mm e tente novamente.`],bad_margin:t=>[`A margem da borda da mesa deve ser um número de 0 a `+e(t.max)+` mm.`,`Digite uma margem como 5, ou 0 para nenhuma, e tente novamente.`],margin_large:t=>[`Uma margem da borda de `+e(t.margin)+` mm não deixa espaço nesta mesa.`,`Digite uma margem menor que `+e(t.limit)+` mm, ou um espaçamento menor, e tente novamente.`],clearance_large:t=>[`A placa imprime um objeto por vez, e o raio de folga da extrusora da impressora, de `+e(t.clearance)+` mm, não deixa espaço nesta mesa.`,`Defina o raio de folga da extrusora abaixo de `+e(t.limit)+` mm nas configurações da impressora, ou imprima camada por camada, e tente novamente.`],missing_requirements:e=>[`Arrumar e Preencher precisam de `+e.names+`, que não puderam ser carregados.`,`Reinstale o plugin pelo Orca Cloud, reinicie o OrcaSlicer e tente novamente.`],unexpected:[`Algo inesperado deu errado.`,`Tente novamente. Se continuar, o detalhe técnico abaixo ajuda a diagnosticar.`]},saveBusy:`Outra janela está usando a pasta de cópias. Quando ela terminar, use Arrumar ou Preencher de novo.`,saveFailed:e=>e.ref+`: não foi possível salvar a cópia arrumada.\n"
    "Nada foi aberto; as cópias anteriores continuam intactas.`,res:{placed:t=>e(t.placed)+` `+$(t.placed,`objeto posicionado`,`objetos posicionados`)+`.`,added:t=>`Placa preenchida com `+e(t.added)+` `+$(t.added,`cópia extra`,`cópias extras`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Parou no limite de `+e(t.max)+` `+$(t.max,`cópia`,`cópias`)+`.`,tower:`Área estimada da torre de limpeza (prime tower) mantida livre, brim incluído. O tamanho real só é conhecido depois do fatiamento: confira no Orca.`,clearance:t=>`A sequência de impressão é Por objeto: mantida folga XY de `+e(t.clearance)+` mm entre as peças. O Orca ainda confere altura e ordem de impressão.`,keep:`Rotação desligada: cada peça manteve a orientação.`,right:`As peças mantiveram o ângulo ou foram alinhadas aos eixos da mesa.`,unplaced:e=>`Não couberam (movidas para fora da placa): `+e.names},resWhat:{arrange:e=>`Placa `+e.plate+` arrumada`,fill:e=>`Placa `+e.plate+` preenchida`},checkTitle:`Confira antes de imprimir`,open_:{asked:`O OrcaSlicer recebeu o pedido para abrir esta cópia em uma nova janela, a menos que o modo de instância única esteja ativado.`,dirty:`Se a cópia não abriu, salve ou descarte as suas alterações no OrcaSlicer e depois abra-a manualmente.`,later:`Concluído com o painel fechado. A cópia ainda não foi aberta.`,failed:`Não foi possível abrir automaticamente. Abra o arquivo manualmente.`,none:`Não foi possível encontrar o OrcaSlicer para abrir a cópia. Abra o arquivo manualmente.`},copied:`Caminho copiado.`,close:`Fechar`,savedTitle:`Cópias salvas`,savedRecovery:`Pasta de recuperação`,savedBusy:`Feche as outras janelas do OrcaSlicer para verificar quais cópias podem ser movidas.`,savedUnavailable:`Não foi possível verificar as cópias salvas. Confira o acesso à pasta do plugin e tente de novo.`,savedChanged:`A lista de cópias disponíveis mudou. Confira a lista e confirme de novo.`,savedMeta:t=>e(t.count)+` `+$(t.count,`cópia`,`cópias`)+`, `+e(r5(t.bytes))+` MB`,savedText:t=>`É possível mover cópias com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` para uma pasta de recuperação. O projeto aberto e a última cópia criada com sucesso ficam aqui. Confira se houve edições.`,savedRemove:t=>`Mover cópias com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` (`+e(t.old)+`)`,savedNone:t=>`Não há cópias com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` disponíveis para mover.`,savedConfirmTitle:`Mover cópias antigas?`,savedConfirmText:t=>`Mover `+e(t.old)+` `+$(t.old,`cópia`,`cópias`)+` com mais de `+e(t.days)+` `+$(t.days,`dia`,`dias`)+` (`+e(r5(t.bytes))+` MB) para uma pasta de recuperação no armazenamento do plugin? Para liberar espaço, exclua os arquivos dessa pasta manualmente.`,savedConfirm:`Mover`,savedKeep:`Manter`,savedRemoved:t=>e(t.count)+` `+$(t.count,`cópia movida`,`cópias movidas`)+` (`+e(r5(t.bytes))+` MB).`,savedFailed:t=>`Não foi possível mover `+e(t.failed)+` `+$(t.failed,`cópia`,`cópias`)+`. Feche as cópias abertas e tente de novo.`,savedNothing:`Nada foi movido.`,notifications:`Notificações`,copyFail:`Falha ao copiar. Caminho selecionado. Use Ctrl+C. No Mac, ⌘C.`,req:`Requisitos`,reqBlocked:e=>`Arrumar e Preencher estão desativados: `+e.names+` não puderam ser carregados. Veja Requisitos abaixo.`,reqMissing:`Não encontrado`,reqWhy:`Necessário para medir o contorno das peças.`,reqFix:`O OrcaSlicer instala junto com o plugin. Reinstale o plugin pelo Orca Cloud para o OrcaSlicer instalar os pacotes de novo e reinicie o OrcaSlicer.`,reqCheck:`Verificar de novo`,reqChecking:`Verificando…`}},es:function(e,t){return{title:`Organizer`,sub:`Shape-Aware Arrange: organiza y llena la cama según el contorno de cada pieza.`,spacingLabel:`Separación entre piezas`,spacingHelp:`Distancia que se mantiene entre el contorno de cada pieza visto desde arriba, el borde de la cama y las áreas excluidas. Si la cama se imprime objeto por objeto, el margen del extrusor de Orca puede aumentarla; el resultado lo indica.`,goHelp:`Organiza los objetos de la cama y no añade nada. El resultado es un archivo nuevo; tu proyecto no se modifica.`,fillHelp:`Organiza los originales y después añade por turnos hasta 300 copias de las piezas que caben. Las piezas que no caben aparecen en una lista aparte.`,busyHint:`Hay una ejecución en curso. Espera a que termine, o cancélala, para cambiar estos ajustes.`,adv:`Avanzado`,advMeta:`rotación, copias, margen del borde`,help:`Cómo funciona`,result:`Resultado`,nothingYet:`Todavía no hay nada organizado`,nothingYetText:`Organizar acomoda los objetos de la cama según su contorno real. Llenar añade después copias hasta que no quepa nada más. El resultado es un archivo nuevo; tu proyecto no se modifica.`,again:`Nueva organización`,statusOffline:`Sin respuesta`,statusProblem:`Sin proyecto`,statusReading:`Leyendo…`,rotationLabel:`Rotación`,optAuto:`Cualquier ángulo`,optRight:`Mantener el ángulo o alinear con los ejes de la cama`,copiesLabel:`Máximo de copias al llenar`,copiesHelp:`Llenar se detiene al llegar a este número de copias, o antes si la cama se llena. Déjalo vacío para llenar la cama (hasta 300).`,copiesEmpty:`Hasta llenar`,marginErr:`Introduce de 0 a 50 mm con un decimal como máximo.`,marginLabel:`Margen del borde de la cama`,marginHelp:`Espacio extra que se deja libre a lo largo de cada borde de la cama, además de la separación, para que quepan una falda o un borde de adherencia. 0 mm mantiene la disposición habitual (hasta 50 mm).`,optKeep:`No girar`,rotationHelp:`Cualquier ángulo prueba orientaciones en pasos de 1°. La alineación con los ejes mantiene el ángulo actual o usa 0°, 90°, 180° o 270° respecto a la cama. No girar mantiene el ángulo actual.`,cancel:`Cancelar`,cancelPending:`Cancelando…`,open:`Abrir en OrcaSlicer`,openAgain:`Abrir de nuevo`,copy:`Copiar ruta`,retry:`Reintentar`,retrying:`Reintentando…`,foot:`El borde de adherencia, los soportes y la falda no se incluyen. Revisa la cama antes de imprimir.`,barLabel:`Progreso`,loadingLabel:`Cargando el proyecto`,go:e=>`Organizar cama `+e.plate,fill:e=>`Llenar cama `+e.plate,goNone:`Organizar la cama actual`,fillNone:`Llenar la cama actual`,untitled:`sin título`,untitledProject:`Proyecto sin título`,ref:e=>e.name+`, cama `+e.plate,sep:`: `,list:`, `,ctx:n=>n.name+` · cama `+n.plate+` seleccionada`+(n.objects==null?``:` · `+(n=>e(n)+` `+t(n,`objeto`,`objetos`))(n.objects)+` en el proyecto`),ctxProblem:`No se pudo leer el proyecto. Abre un proyecto en OrcaSlicer e inténtalo de nuevo.`,reading:`Leyendo el proyecto…`,emptyProject:`No se encontraron objetos en el proyecto. Primero añade piezas a una cama.`,starting:`Iniciando…`,spacingErr:`Escribe una separación de 0 mm o más.`,spacingPasteErr:`Pega un número en milímetros con hasta tres decimales. La única unidad opcional es mm.`,stale:e=>`La ejecución de abajo es de `+e.ref+`, no de la selección actual.`,offline:`Organizer no responde.`,offlineHelp:`Comprueba que esté activado en Plugins de OrcaSlicer. Se reintenta automáticamente.`,bridgeMissing:`Esperando la conexión con OrcaSlicer. Abre Organizer en OrcaSlicer. El panel se volverá a conectar automáticamente.`,launchMissing:`El plugin no confirmó el inicio. Revisa las copias guardadas antes de volver a empezar.`,checkRun:`Comprobar estado`,phase:{read:`Leyendo el proyecto…`,footprint:`Midiendo el contorno de las piezas`,place:`Colocando las piezas`,patterns:`Probando patrones repetidos`,fill:`Añadiendo copias`},plateLabel:e=>`Cama `+e.plate,countShort:t=>e(t.i+1)+` de `+e(t.n),count:n=>n.n==null?e(n.count??0)+` `+t(n.count??0,`copia añadida`,`copias añadidas`):e(n.i+1)+` de `+e(n.n)+(n.subject?` · `+n.subject:``),cancelling:e=>e.ref+`: cancelando…`,cancelled:e=>e.ref+`: cancelado. No se guardó ni se abrió ninguna copia organizada.`,cancelRemaining:e=>e.ref+`: cancelado. Queda un archivo temporal en`,retryCleanup:`Volver a intentar eliminar el archivo`,saving:e=>e.ref+`: guardando la copia organizada…`,act:{arrange:`organizar`,fill:`llenar`},failed:e=>e.ref+`: no se pudo `+e.act+`.`,startFailed:e=>`No se pudo iniciar: `+e.why,next:`Siguiente paso: `,detailsLabel:`Detalles técnicos`,detailsCopy:`Copiar`,detailsCopied:`Copiado`,err:{bad_number:[`La separación debe ser un número de 0 mm o más.`,`Escribe un valor como 2 e inténtalo de nuevo.`],bad_step:[`El paso de rotación debe ser un número de 0° o más.`,`Usa un paso como 15, o 0 para mantener la orientación de cada pieza, e inténtalo de nuevo.`],bad_res:[`El tamaño de la cuadrícula debe ser un número mayor que 0 mm.`,`Usa un tamaño de cuadrícula como `+e(.5)+` e inténtalo de nuevo.`],bad_copies:t=>[`El número de copias debe ser un número entero de 1 a `+e(t.max)+`.`,`Escribe un número de copias como 10, o déjalo vacío para llenar la cama, e inténtalo de nuevo.`],bad_rotation:[`La rotación permite mantener el ángulo, alinear con los ejes de la cama o usar cualquier ángulo.`,`Elige una de las tres opciones.`],selection_changed:[`Ha cambiado el proyecto o la cama seleccionada.`,`Comprueba la selección actual y vuelve a pulsar el botón.`],no_model:[`El archivo del proyecto no tiene ningún modelo 3D.`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],bad_unit:e=>[`El proyecto usa `+e.unit+` como unidad; solo se puede organizar en milímetros.`,`Convierte el modelo a milímetros en OrcaSlicer, guárdalo y vuelve a intentarlo.`],no_build:[`El archivo del proyecto no tiene la sección de construcción (build).`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],bad_settings:e=>[e.whole?`El archivo del proyecto tiene un ajuste que no es un número.`:`El proyecto contiene un ajuste no válido.`,`Guarda el proyecto de nuevo en OrcaSlicer y vuelve a intentarlo.`],build_layout:[`La estructura del archivo del proyecto no se puede editar de forma segura.`,`Guarda el proyecto de nuevo en OrcaSlicer (esto reescribe el archivo) y vuelve a intentarlo.`],plate_missing:e=>[`La cama `+e.plate+` no está en la lista de camas del proyecto.`,`Selecciona una cama existente y vuelve a intentarlo.`],plate_gone:e=>[`La cama `+e.plate+` no existe: el proyecto tiene `+e.plates+` `+t(e.plates,`cama`,`camas`)+`.`,`Selecciona una de las camas existentes y vuelve a intentarlo.`],plate_locked:e=>[`La cama `+e.plate+` está bloqueada en OrcaSlicer.`,`Desbloquea la cama en OrcaSlicer y vuelve a intentarlo.`],plate_empty:e=>[`La cama `+e.plate+` no tiene objetos imprimibles.`,`Selecciona otra cama o añade piezas a esta.`],bed_small:t=>[`La cama de impresión es más pequeña que la cuadrícula de `+e(t.res)+` mm que se usa para colocar las piezas.`,`Revisa la forma de la cama de impresión en OrcaSlicer.`],spacing_large:t=>[`Una separación de `+e(t.spacing)+` mm no deja espacio en esta cama.`,`Escribe una separación menor que `+e(t.limit)+` mm e inténtalo de nuevo.`],bad_margin:t=>[`El margen del borde de la cama debe ser un número de 0 a `+e(t.max)+` mm.`,`Escribe un margen como 5, o 0 para ninguno, e inténtalo de nuevo.`],margin_large:t=>[`Un margen del borde de `+e(t.margin)+` mm no deja espacio en esta cama.`,`Escribe un margen menor que `+e(t.limit)+` mm, o una separación menor, e inténtalo de nuevo.`],clearance_large:t=>[`La cama se imprime por objeto, y el radio del margen del extrusor de la impresora, de `+e(t.clearance)+` mm, no deja espacio en esta cama.`,`Define el radio del margen del extrusor por debajo de `+e(t.limit)+` mm en los ajustes de la impresora, o imprime por capa, e inténtalo de nuevo.`],missing_requirements:e=>[`Organizar y Llenar necesitan `+e.names+`, que no se pudieron cargar.`,`Reinstala el plugin desde Orca Cloud, reinicia OrcaSlicer y vuelve a intentarlo.`],unexpected:[`Algo inesperado salió mal.`,`Inténtalo de nuevo. Si sigue ocurriendo, los detalles de abajo ayudan a diagnosticarlo.`]},saveBusy:`Otra ventana está usando la carpeta de copias. Cuando termine, vuelve a organizar o rellenar la placa.`,saveFailed:e=>e.ref+`: no se pudo guardar la copia organizada.\n"
    "No se abrió nada; las copias anteriores no cambiaron.`,res:{placed:n=>e(n.placed)+` `+t(n.placed,`objeto colocado`,`objetos colocados`)+`.`,added:n=>`Se llenó la cama con `+e(n.added)+` `+t(n.added,`copia más`,`copias más`)+(n.per?` (`+n.per+`).`:`.`),limit:n=>`Se detuvo en el límite de `+e(n.max)+` `+t(n.max,`copia`,`copias`)+`.`,tower:`Se dejó libre un área estimada para la torre de purga, borde de adherencia incluido. Su tamaño real solo se conoce después de laminar: revísalo en Orca.`,clearance:t=>`La secuencia de impresión es “Por objeto”: se mantuvo un margen XY de `+e(t.clearance)+` mm entre las piezas. Orca aún comprueba la altura y el orden de impresión.`,keep:`Rotación desactivada: cada pieza mantuvo su orientación.`,right:`Las piezas mantuvieron su ángulo o se alinearon con los ejes de la cama.`,unplaced:e=>`No cupieron (se movieron fuera de la cama): `+e.names},resWhat:{arrange:e=>`Cama `+e.plate+` organizada`,fill:e=>`Cama `+e.plate+` llena`},checkTitle:`Revisa antes de imprimir`,open_:{asked:`Se pidió a OrcaSlicer que abriera esta copia, en una ventana nueva salvo que el modo de instancia única esté activado.`,dirty:`Si la copia no se abrió, guarda o descarta tus cambios en OrcaSlicer y luego ábrela a mano.`,later:`Terminó con el panel cerrado. La copia aún no se ha abierto.`,failed:`No se pudo abrir automáticamente. Abre el archivo manualmente.`,none:`No se encontró OrcaSlicer para abrir la copia. Abre el archivo manualmente.`},copied:`Ruta copiada.`,close:`Cerrar`,savedTitle:`Copias guardadas`,savedRecovery:`Carpeta de recuperación`,savedBusy:`Cierra las demás ventanas de OrcaSlicer para ver qué copias se pueden mover.`,savedUnavailable:`No se pudieron comprobar las copias guardadas. Revisa el acceso a la carpeta del plugin y vuelve a intentarlo.`,savedChanged:`La lista de copias disponibles ha cambiado. Revísala y vuelve a confirmar.`,savedMeta:n=>e(n.count)+` `+t(n.count,`copia`,`copias`)+`, `+e(r5(n.bytes))+` MB`,savedText:n=>`Puedes mover las copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` a una carpeta de recuperación. El proyecto abierto y la última copia creada correctamente se quedan aquí. Revisa los cambios antes de moverlas.`,savedRemove:n=>`Mover copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` (`+e(n.old)+`)`,savedNone:n=>`No hay copias de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` que se puedan mover.`,savedConfirmTitle:`¿Mover copias antiguas?`,savedConfirmText:n=>`¿Mover `+e(n.old)+` `+t(n.old,`copia`,`copias`)+` de más de `+e(n.days)+` `+t(n.days,`día`,`días`)+` (`+e(r5(n.bytes))+` MB) a una carpeta de recuperación del plugin? Para liberar espacio, borra los archivos de esa carpeta manualmente.`,savedConfirm:`Mover`,savedKeep:`Conservarlas`,savedRemoved:n=>e(n.count)+` `+t(n.count,`copia movida`,`copias movidas`)+` (`+e(r5(n.bytes))+` MB).`,savedFailed:n=>`No se pudo mover `+e(n.failed)+` `+t(n.failed,`copia`,`copias`)+`. Cierra las copias abiertas y vuelve a intentarlo.`,savedNothing:`No se movió nada.`,notifications:`Notificaciones`,copyFail:`La ruta no se copió. Está marcada. Pulsa Ctrl+C. En Mac, ⌘C.`,req:`Requisitos`,reqBlocked:e=>`Organizar y Llenar están desactivados: no se pudo cargar `+e.names+`. Consulta Requisitos más abajo.`,reqMissing:`No encontrado`,reqWhy:`Necesario para medir el contorno de las piezas.`,reqFix:`OrcaSlicer lo instala junto con el plugin. Reinstala el plugin desde Orca Cloud para que OrcaSlicer vuelva a instalar sus paquetes y reinicia OrcaSlicer.`,reqCheck:`Comprobar de nuevo`,reqChecking:`Comprobando…`}},de:function(e,t){return{title:`Organizer`,sub:`Shape-Aware Arrange: ordnet und füllt die Platte nach dem Umriss jedes Teils.`,spacingLabel:`Abstand zwischen Teilen`,spacingHelp:`Abstand zwischen dem Umriss jedes Teils (von oben gesehen), dem Rand des Druckbetts und ausgenommenen Bereichen. Wird die Platte nach Objekt gedruckt, kann Orcas Extruder-Freiraum ihn vergrößern; das Ergebnis weist darauf hin.`,goHelp:`Ordnet die Objekte der Platte an und fügt nichts hinzu. Das Ergebnis ist eine neue Datei; Ihr Projekt bleibt unverändert.`,fillHelp:`Ordnet die Originale an und fügt abwechselnd bis zu 300 Kopien der passenden Teile hinzu. Teile ohne Platz werden separat aufgeführt.`,busyHint:`Ein Durchlauf läuft gerade. Warten Sie, bis er fertig ist, oder brechen Sie ihn ab, um diese Einstellungen zu ändern.`,adv:`Erweitert`,advMeta:`Drehung, Kopien, Randabstand`,help:`So funktioniert es`,result:`Ergebnis`,nothingYet:`Noch nichts angeordnet`,nothingYetText:`Anordnen platziert die Objekte der Platte nach ihrem tatsächlichen Umriss. Füllen fügt danach Kopien hinzu, bis nichts mehr passt. Das Ergebnis ist eine neue Datei; Ihr Projekt bleibt unverändert.`,again:`Neue Anordnung`,statusOffline:`Keine Antwort`,statusProblem:`Kein Projekt`,statusReading:`Wird gelesen…`,rotationLabel:`Drehung`,optAuto:`Beliebiger Winkel`,optRight:`Winkel beibehalten oder an Bettachsen ausrichten`,copiesLabel:`Maximale Anzahl Kopien beim Füllen`,copiesHelp:`Füllen endet nach dieser Anzahl von Kopien oder früher, wenn die Platte voll ist. Leer lassen, um die Platte zu füllen (höchstens 300).`,copiesEmpty:`Bis voll`,marginErr:`Geben Sie 0 bis 50 mm mit höchstens einer Nachkommastelle ein.`,marginLabel:`Abstand zum Druckbettrand`,marginHelp:`Zusätzlicher Freiraum entlang jedes Druckbettrands, über den Abstand hinaus, damit Umrandung oder Rand (Brim) passen. 0 mm behält die übliche Anordnung bei (bis 50 mm).`,optKeep:`Nicht drehen`,rotationHelp:`Beliebiger Winkel prüft Ausrichtungen in 1°-Schritten. Die Ausrichtung an den Bettachsen behält den aktuellen Winkel bei oder nutzt 0°, 90°, 180° oder 270° zum Druckbett. Nicht drehen behält den Winkel bei.`,cancel:`Abbrechen`,cancelPending:`Wird abgebrochen…`,open:`In OrcaSlicer öffnen`,openAgain:`Erneut öffnen`,copy:`Pfad kopieren`,retry:`Erneut versuchen`,retrying:`Neuer Versuch…`,foot:`Rand (Brim), Stützen und Umrandung sind nicht eingerechnet. Prüfen Sie die Platte vor dem Drucken.`,barLabel:`Fortschritt`,loadingLabel:`Projekt wird geladen`,go:e=>`Platte `+e.plate+` anordnen`,fill:e=>`Platte `+e.plate+` füllen`,goNone:`Aktuelle Platte anordnen`,fillNone:`Aktuelle Platte füllen`,untitled:`unbenannt`,untitledProject:`Unbenanntes Projekt`,ref:e=>e.name+`, Platte `+e.plate,sep:`: `,list:`, `,ctx:n=>n.name+` · Platte `+n.plate+` ausgewählt`+(n.objects==null?``:` · `+(n=>e(n)+` `+t(n,`Objekt`,`Objekte`))(n.objects)+` im Projekt`),ctxProblem:`Das Projekt konnte nicht gelesen werden. Öffnen Sie ein Projekt in OrcaSlicer und versuchen Sie es erneut.`,reading:`Projekt wird gelesen…`,emptyProject:`Im Projekt wurden keine Objekte gefunden. Legen Sie zuerst Teile auf eine Platte.`,starting:`Wird gestartet…`,spacingErr:`Geben Sie einen Abstand von 0 mm oder mehr ein.`,spacingPasteErr:`Fügen Sie eine Zahl in Millimetern mit bis zu drei Nachkommastellen ein. Als Einheit ist nur mm zulässig.`,stale:e=>`Der Durchlauf unten gehört zu `+e.ref+`, nicht zur aktuellen Auswahl.`,offline:`Organizer antwortet nicht.`,offlineHelp:`Prüfen Sie, ob es in OrcaSlicer unter Plugins aktiviert ist. Es wird automatisch erneut versucht.`,bridgeMissing:`Warten auf die Verbindung mit OrcaSlicer. Öffnen Sie Organizer in OrcaSlicer. Die Verbindung wird automatisch wiederhergestellt.`,launchMissing:`Das Plugin hat den Start nicht bestätigt. Prüfen Sie vor einem erneuten Start die gespeicherten Kopien.`,checkRun:`Status prüfen`,phase:{read:`Projekt wird gelesen…`,footprint:`Umrisse der Teile werden gemessen`,place:`Teile werden platziert`,patterns:`Wiederholmuster werden ausprobiert`,fill:`Kopien werden hinzugefügt`},plateLabel:e=>`Platte `+e.plate,countShort:t=>e(t.i+1)+` von `+e(t.n),count:n=>n.n==null?e(n.count??0)+` `+t(n.count??0,`Kopie`,`Kopien`)+` hinzugefügt`:e(n.i+1)+` von `+e(n.n)+(n.subject?` · `+n.subject:``),cancelling:e=>e.ref+`: wird abgebrochen…`,cancelled:e=>e.ref+`: abgebrochen. Es wurde keine angeordnete Kopie gespeichert oder geöffnet.`,cancelRemaining:e=>e.ref+`: abgebrochen. Eine temporäre Datei ist noch vorhanden unter`,retryCleanup:`Datei erneut löschen`,saving:e=>e.ref+`: angeordnete Kopie wird gespeichert…`,act:{arrange:`Anordnen`,fill:`Füllen`},failed:e=>e.ref+`: `+e.act+` ist fehlgeschlagen.`,startFailed:e=>`Start nicht möglich: `+e.why,next:`Nächster Schritt: `,detailsLabel:`Technische Details`,detailsCopy:`Kopieren`,detailsCopied:`Kopiert`,err:{bad_number:[`Der Abstand muss eine Zahl von 0 mm oder mehr sein.`,`Geben Sie einen Wert wie 2 ein und versuchen Sie es erneut.`],bad_step:[`Der Drehschritt muss eine Zahl von 0° oder mehr sein.`,`Verwenden Sie einen Schritt wie 15, oder 0, um die Ausrichtung jedes Teils beizubehalten, und versuchen Sie es erneut.`],bad_res:[`Die Rastergröße muss eine Zahl über 0 mm sein.`,`Verwenden Sie eine Rastergröße wie `+e(.5)+` und versuchen Sie es erneut.`],bad_copies:t=>[`Die Anzahl der Kopien muss eine ganze Zahl von 1 bis `+e(t.max)+` sein.`,`Geben Sie eine Anzahl wie 10 ein, oder lassen Sie das Feld leer, um die Platte zu füllen, und versuchen Sie es erneut.`],bad_rotation:[`Die Drehung kann den Winkel beibehalten, an den Bettachsen ausrichten oder jeden Winkel zulassen.`,`Wählen Sie eine der drei Optionen.`],selection_changed:[`Das ausgewählte Projekt oder die Platte hat sich geändert.`,`Prüfen Sie die aktuelle Auswahl und klicken Sie erneut.`],no_model:[`Die Projektdatei enthält kein 3D-Modell.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],bad_unit:e=>[`Das Projekt verwendet `+e.unit+` als Einheit; angeordnet werden kann nur in Millimetern.`,`Wandeln Sie das Modell in OrcaSlicer in Millimeter um, speichern Sie es und versuchen Sie es noch einmal.`],no_build:[`Die Projektdatei enthält keinen Build-Abschnitt.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],bad_settings:e=>[e.whole?`Die Projektdatei enthält eine Einstellung, die keine Zahl ist.`:`Das Projekt enthält eine ungültige Einstellung.`,`Speichern Sie das Projekt erneut in OrcaSlicer und versuchen Sie es noch einmal.`],build_layout:[`Der Aufbau der Projektdatei lässt sich nicht sicher bearbeiten.`,`Speichern Sie das Projekt erneut in OrcaSlicer (dabei wird die Datei neu geschrieben) und versuchen Sie es noch einmal.`],plate_missing:e=>[`Platte `+e.plate+` steht nicht in der Plattenliste des Projekts.`,`Wählen Sie eine vorhandene Platte und versuchen Sie es noch einmal.`],plate_gone:e=>[`Platte `+e.plate+` gibt es nicht: Das Projekt hat `+e.plates+` `+t(e.plates,`Platte`,`Platten`)+`.`,`Wählen Sie eine der vorhandenen Platten und versuchen Sie es noch einmal.`],plate_locked:e=>[`Platte `+e.plate+` ist in OrcaSlicer gesperrt.`,`Entsperren Sie die Platte in OrcaSlicer und versuchen Sie es noch einmal.`],plate_empty:e=>[`Platte `+e.plate+` enthält keine druckbaren Objekte.`,`Wählen Sie eine andere Platte oder legen Sie Teile auf diese.`],bed_small:t=>[`Das Druckbett ist kleiner als das Raster von `+e(t.res)+` mm, mit dem Teile platziert werden.`,`Prüfen Sie die Druckbettform des Druckers in OrcaSlicer.`],spacing_large:t=>[`Ein Abstand von `+e(t.spacing)+` mm lässt auf diesem Druckbett keinen Platz.`,`Geben Sie einen Abstand unter `+e(t.limit)+` mm ein und versuchen Sie es erneut.`],bad_margin:t=>[`Der Abstand zum Druckbettrand muss eine Zahl von 0 bis `+e(t.max)+` mm sein.`,`Geben Sie einen Wert wie 5 ein, oder 0 für keinen, und versuchen Sie es erneut.`],margin_large:t=>[`Ein Abstand zum Druckbettrand von `+e(t.margin)+` mm lässt auf diesem Druckbett keinen Platz.`,`Geben Sie einen Randabstand unter `+e(t.limit)+` mm oder einen kleineren Teileabstand ein und versuchen Sie es erneut.`],clearance_large:t=>[`Die Platte wird nach Objekt gedruckt, und der Radius des Extruder-Freiraums des Druckers von `+e(t.clearance)+` mm lässt auf diesem Druckbett keinen Platz.`,`Stellen Sie den Radius des Extruder-Freiraums in den Drucker-Einstellungen unter `+e(t.limit)+` mm ein oder drucken Sie „Nach Ebene“, und versuchen Sie es erneut.`],missing_requirements:e=>[`Anordnen und Füllen benötigen `+e.names+`, konnten aber nicht geladen werden.`,`Installieren Sie das Plugin aus Orca Cloud neu, starten Sie OrcaSlicer neu und versuchen Sie es erneut.`],unexpected:[`Etwas Unerwartetes ist schiefgegangen.`,`Versuchen Sie es erneut. Tritt der Fehler weiter auf, helfen die Details unten bei der Diagnose.`]},saveBusy:`Ein anderes Fenster verwendet den Ordner für Kopien. Wiederhole das Anordnen oder Füllen, sobald der Ordner frei ist.`,saveFailed:e=>e.ref+`: Die angeordnete Kopie konnte nicht gespeichert werden.\n"
    "Es wurde nichts geöffnet; frühere Kopien sind unverändert.`,res:{placed:n=>e(n.placed)+` `+t(n.placed,`Objekt`,`Objekte`)+` platziert.`,added:n=>`Platte mit `+e(n.added)+` zusätzlichen `+t(n.added,`Kopie`,`Kopien`)+` gefüllt`+(n.per?` (`+n.per+`).`:`.`),limit:n=>`Bei der Grenze von `+e(n.max)+` `+t(n.max,`Kopie`,`Kopien`)+` angehalten.`,tower:`Eine geschätzte Fläche für den Reinigungsturm wurde freigehalten, Rand (Brim) eingeschlossen. Seine tatsächliche Größe steht erst nach dem Slicen fest: Prüfen Sie sie in Orca.`,clearance:t=>`Die Druckreihenfolge ist „Nach Objekt“: Zwischen den Teilen wurden `+e(t.clearance)+` mm XY-Freiraum eingehalten. Höhe und Reihenfolge der Objekte prüft Orca weiterhin.`,keep:`Die Drehung war deaktiviert: Jedes Teil hat seine Ausrichtung behalten.`,right:`Die Teile behielten ihren Winkel bei oder wurden an den Bettachsen ausgerichtet.`,unplaced:e=>`Kein Platz (neben die Platte verschoben): `+e.names},resWhat:{arrange:e=>`Platte `+e.plate+` angeordnet`,fill:e=>`Platte `+e.plate+` gefüllt`},checkTitle:`Vor dem Drucken prüfen`,open_:{asked:`OrcaSlicer wurde gebeten, diese Kopie in einem neuen Fenster zu öffnen, sofern der Einzelinstanzmodus nicht aktiv ist.`,dirty:`Falls sich die Kopie nicht geöffnet hat, speichern oder verwerfen Sie Ihre Änderungen in OrcaSlicer und öffnen Sie sie dann von Hand.`,later:`Fertig geworden, während das Panel geschlossen war. Die Kopie ist noch nicht geöffnet.`,failed:`Automatisches Öffnen ist fehlgeschlagen. Öffnen Sie die Datei von Hand.`,none:`OrcaSlicer wurde zum Öffnen nicht gefunden. Öffnen Sie die Datei von Hand.`},copied:`Pfad kopiert.`,close:`Schließen`,savedTitle:`Gespeicherte Kopien`,savedRecovery:`Wiederherstellungsordner`,savedBusy:`Schließen Sie andere OrcaSlicer-Fenster, um verschiebbare Kopien zu ermitteln.`,savedUnavailable:`Gespeicherte Kopien konnten nicht geprüft werden. Prüfen Sie den Zugriff auf den Plugin-Ordner und versuchen Sie es erneut.`,savedChanged:`Die Liste der verschiebbaren Kopien hat sich geändert. Prüfen und bestätigen Sie sie erneut.`,savedMeta:n=>e(n.count)+` `+t(n.count,`Kopie`,`Kopien`)+`, `+e(r5(n.bytes))+` MB`,savedText:n=>`Sie können Kopien, die älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` sind, in einen Wiederherstellungsordner verschieben. Das offene Projekt und die letzte erfolgreiche Kopie bleiben hier. Prüfen Sie vorher Ihre Änderungen.`,savedRemove:n=>`Kopien älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` verschieben (`+e(n.old)+`)`,savedNone:n=>`Keine Kopie älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` kann verschoben werden.`,savedConfirmTitle:`Alte Kopien verschieben?`,savedConfirmText:n=>e(n.old)+` `+t(n.old,`Kopie`,`Kopien`)+` älter als `+e(n.days)+` `+t(n.days,`Tag`,`Tage`)+` (`+e(r5(n.bytes))+` MB) in einen Wiederherstellungsordner des Plugins verschieben? Um Speicherplatz freizugeben, löschen Sie die Dateien dort manuell.`,savedConfirm:`Verschieben`,savedKeep:`Behalten`,savedRemoved:n=>e(n.count)+` `+t(n.count,`Kopie`,`Kopien`)+` verschoben (`+e(r5(n.bytes))+` MB).`,savedFailed:n=>`Verschieben fehlgeschlagen für `+e(n.failed)+` `+t(n.failed,`Kopie`,`Kopien`)+`. Schließen Sie geöffnete Kopien und versuchen Sie es erneut.`,savedNothing:`Es wurde nichts verschoben.`,notifications:`Benachrichtigungen`,copyFail:`Pfad nicht kopiert. Er ist markiert. Drücken Sie Strg+C (⌘C auf dem Mac).`,req:`Voraussetzungen`,reqBlocked:e=>`Anordnen und Füllen sind aus: `+e.names+` konnte nicht geladen werden. Siehe Voraussetzungen unten.`,reqMissing:`Nicht gefunden`,reqWhy:`Wird benötigt, um die Umrisse der Teile zu messen.`,reqFix:`OrcaSlicer installiert es mit dem Plugin. Installieren Sie das Plugin aus Orca Cloud neu, damit OrcaSlicer seine Pakete erneut installiert, und starten Sie OrcaSlicer neu.`,reqCheck:`Erneut prüfen`,reqChecking:`Wird geprüft…`}},\"zh-CN\":function(e){return{title:`Organizer`,sub:`Shape-Aware Arrange：按每个零件的轮廓摆放并铺满盘。`,spacingLabel:`零件间距`,spacingHelp:`每个零件的俯视轮廓与其他零件、热床边缘及不可打印区域之间保留的间隙。如果该盘逐件打印，Orca 的挤出机避让空间可能会加大间距，结果中会说明。`,goHelp:`摆放盘上的对象，不添加任何内容。结果是一个新文件，不会更改您的项目。`,fillHelp:`先排列原件，再轮流为能放下的零件添加副本，最多添加 300 个。放不下的零件会单独列出。`,busyHint:`任务正在运行。请等待完成或取消后再更改这些设置。`,adv:`高级`,advMeta:`旋转、副本、边缘留白`,help:`工作原理`,result:`结果`,nothingYet:`尚未摆放`,nothingYetText:`“自动摆放”按真实轮廓摆放盘上的对象。“铺满”随后添加副本，直到放不下为止。结果是一个新文件，不会更改您的项目。`,again:`重新摆放`,statusOffline:`无响应`,statusProblem:`无项目`,statusReading:`读取中…`,rotationLabel:`旋转`,optAuto:`任意角度`,optRight:`保留原角度或与热床坐标轴对齐`,copiesLabel:`铺满时最多添加的副本数`,copiesHelp:`达到此副本数后停止铺满；盘已满时会提前停止。留空则铺满整个盘（最多 300 个）。`,copiesEmpty:`直到铺满`,marginErr:`请输入 0 到 50 毫米之间的数值，最多保留一位小数。`,marginLabel:`热床边缘留白`,marginHelp:`在间距之外，沿热床各边额外保留的空白，用于放置裙边或 Brim。0 mm 保持原有摆放（最多 50 mm）。`,optKeep:`不旋转`,rotationHelp:`任意角度会以 1° 为步长尝试不同方向。与坐标轴对齐时会保留原角度，或相对于热床使用 0°、90°、180° 或 270°。不旋转会保留原角度。`,cancel:`取消`,cancelPending:`正在取消…`,open:`在 OrcaSlicer 中打开`,openAgain:`再次打开`,copy:`复制路径`,retry:`重试`,retrying:`正在重试…`,foot:`间距不包含 Brim、支撑和裙边。打印前请检查该盘。`,barLabel:`进度`,loadingLabel:`正在加载项目`,go:e=>`自动摆放盘 `+e.plate,fill:e=>`铺满盘 `+e.plate,goNone:`自动摆放当前盘`,fillNone:`铺满当前盘`,untitled:`未命名`,untitledProject:`未命名项目`,ref:e=>e.name+`，盘 `+e.plate,sep:`：`,list:`、`,ctx:t=>t.name+` · 已选择盘 `+t.plate+(t.objects==null?``:` · 项目中有 `+e(t.objects)+` 个对象`),ctxProblem:`无法读取项目。请在 OrcaSlicer 中打开项目后重试。`,reading:`正在读取项目…`,emptyProject:`项目中没有对象。请先向盘中添加零件。`,starting:`正在启动…`,spacingErr:`请输入不小于 0 mm 的间距。`,spacingPasteErr:`请粘贴以毫米为单位的数值，最多保留三位小数。可省略单位，也可在末尾加上 mm。`,stale:e=>`下方的任务属于“`+e.ref+`”，不属于当前选择。`,offline:`Organizer 无响应。`,offlineHelp:`请确认它已在 OrcaSlicer 的“插件”中启用。正在自动重试。`,bridgeMissing:`正在等待连接 OrcaSlicer。请在 OrcaSlicer 中打开 Organizer。此面板会自动重新连接。`,launchMissing:`插件尚未确认是否已开始。再次开始前，请检查已保存的副本。`,checkRun:`检查状态`,phase:{read:`正在读取项目…`,footprint:`正在测量零件轮廓`,place:`正在摆放零件`,patterns:`正在尝试重复排列`,fill:`正在添加副本`},plateLabel:e=>`盘 `+e.plate,countShort:t=>e(t.i+1)+` / `+e(t.n),count:t=>t.n==null?`已添加 `+e(t.count??0)+` 个副本`:e(t.i+1)+` / `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`：正在取消…`,cancelled:e=>e.ref+`：已取消。未保存或打开排列后的副本。`,cancelRemaining:e=>e.ref+`：已取消。临时文件仍保留在`,retryCleanup:`重试删除文件`,saving:e=>e.ref+`：正在保存摆放后的副本…`,act:{arrange:`自动摆放`,fill:`铺满`},failed:e=>e.ref+`：无法`+e.act+`。`,startFailed:e=>`无法开始：`+e.why,next:`下一步：`,detailsLabel:`技术详情`,detailsCopy:`复制`,detailsCopied:`已复制`,err:{bad_number:[`间距必须是不小于 0 mm 的数字。`,`请输入 2 之类的数值后重试。`],bad_step:[`旋转步长必须是不小于 0° 的数字。`,`请使用 15 之类的步长（0 表示保持每个零件的朝向）后重试。`],bad_res:[`网格大小必须是大于 0 mm 的数字。`,`请使用 `+e(.5)+` 之类的网格大小后重试。`],bad_copies:t=>[`副本数必须是 1 到 `+e(t.max)+` 之间的整数。`,`请输入 10 之类的副本数，或留空以铺满整个盘，然后重试。`],bad_rotation:[`旋转模式可保留原角度、与热床坐标轴对齐或允许任意角度。`,`请从三个选项中选择一个。`],selection_changed:[`所选项目或盘已更改。`,`请检查当前选择，然后再次点击。`],no_model:[`项目文件中没有 3D 模型。`,`请在 OrcaSlicer 中重新保存项目后重试。`],bad_unit:e=>[`项目使用的单位是 `+e.unit+`；只能摆放以毫米为单位的项目。`,`请在 OrcaSlicer 中将模型转换为毫米，保存后重试。`],no_build:[`项目文件中没有构建（build）部分。`,`请在 OrcaSlicer 中重新保存项目后重试。`],bad_settings:e=>[e.whole?`项目文件中有一项设置不是数字。`:`项目中存在无效设置。`,`请在 OrcaSlicer 中重新保存项目后重试。`],build_layout:[`无法安全地编辑该项目文件的结构。`,`请在 OrcaSlicer 中重新保存项目（这会重写文件）后重试。`],plate_missing:e=>[`盘 `+e.plate+` 不在项目的盘列表中。`,`请选择一个已有的盘后重试。`],plate_gone:e=>[`盘 `+e.plate+` 不存在：项目共有 `+e.plates+` 个盘。`,`请选择一个已有的盘后重试。`],plate_locked:e=>[`盘 `+e.plate+` 已在 OrcaSlicer 中锁定。`,`请在 OrcaSlicer 中解锁该盘，然后重试。`],plate_empty:e=>[`盘 `+e.plate+` 上没有可打印的对象。`,`请选择其他盘，或向该盘添加零件。`],bed_small:t=>[`热床小于摆放零件所用的 `+e(t.res)+` mm 网格。`,`请在 OrcaSlicer 中检查打印机的热床形状。`],spacing_large:t=>[e(t.spacing)+` mm 的间距在此热床上放不下任何零件。`,`请输入小于 `+e(t.limit)+` mm 的间距后重试。`],bad_margin:t=>[`热床边缘留白必须是 0 到 `+e(t.max)+` mm 之间的数字。`,`请输入 5 之类的数值（0 表示不留白）后重试。`],margin_large:t=>[e(t.margin)+` mm 的边缘留白在此热床上放不下任何零件。`,`请输入小于 `+e(t.limit)+` mm 的留白，或减小间距后重试。`],clearance_large:t=>[`该盘逐件打印，而打印机的挤出机避让半径为 `+e(t.clearance)+` mm，在此热床上放不下任何零件。`,`请在打印机设置中将挤出机避让半径设为小于 `+e(t.limit)+` mm，或改为逐层打印，然后重试。`],missing_requirements:e=>[`自动摆放和铺满需要 `+e.names+`，但无法加载。`,`请从 Orca Cloud 重新安装插件，重启 OrcaSlicer 后重试。`],unexpected:[`发生了意外错误。`,`请重试。如果问题仍然出现，下方的详情有助于诊断。`]},saveBusy:`另一个窗口正在使用副本文件夹。请等它完成后重新排列或铺满打印盘。`,saveFailed:e=>e.ref+`：无法保存摆放后的副本。\n"
    "未打开任何文件；之前的副本保持不变。`,res:{placed:t=>`已摆放 `+e(t.placed)+` 个对象。`,added:t=>`已用 `+e(t.added)+` 个额外副本铺满该盘`+(t.per?`（`+t.per+`）。`:`。`),limit:t=>`已达到 `+e(t.max)+` 个副本的上限，停止添加。`,tower:`已为擦拭塔预留估算区域（含 Brim）。其实际大小要在切片后才能确定，请在 Orca 中检查。`,clearance:t=>`打印顺序为“逐件”：零件之间保留了 `+e(t.clearance)+` mm 的 XY 间隙。高度和打印顺序仍由 Orca 检查。`,keep:`旋转已关闭：每个零件都保持了原有朝向。`,right:`零件保留了原角度或已与热床坐标轴对齐。`,unplaced:e=>`放不下（已移到盘外）：`+e.names},resWhat:{arrange:e=>`盘 `+e.plate+` 已摆放`,fill:e=>`盘 `+e.plate+` 已铺满`},checkTitle:`打印前请检查`,open_:{asked:`已请求 OrcaSlicer 打开此副本；除非已开启单实例模式，否则会在新窗口中打开。`,dirty:`如果副本没有打开，请在 OrcaSlicer 中保存或放弃更改，然后手动打开它。`,later:`任务在面板关闭期间完成。该副本尚未打开。`,failed:`无法自动打开。请手动打开文件。`,none:`未找到用于打开的 OrcaSlicer。请手动打开文件。`},copied:`路径已复制。`,close:`关闭`,savedTitle:`已保存的副本`,savedRecovery:`恢复文件夹`,savedBusy:`请关闭其他 OrcaSlicer 窗口，以检查可以移动哪些副本。`,savedUnavailable:`无法检查已保存的副本。请检查插件文件夹的访问权限后重试。`,savedChanged:`可移动的副本列表已更改。请检查并再次确认。`,savedMeta:t=>e(t.count)+` 个副本，`+e(r5(t.bytes))+` MB`,savedText:t=>`可以将超过 `+e(t.days)+` 天 的副本移至恢复文件夹。当前打开的项目和上次成功生成的副本会保留在这里。请先检查是否有修改。`,savedRemove:t=>`移动超过 `+e(t.days)+` 天 的副本（`+e(t.old)+` 个）`,savedNone:t=>`没有超过 `+e(t.days)+` 天 且可移动的副本。`,savedConfirmTitle:`移动旧副本？`,savedConfirmText:t=>`要将超过 `+e(t.days)+` 天 的 `+e(t.old)+` 个副本（`+e(r5(t.bytes))+` MB）移至插件存储区的恢复文件夹吗？如需释放磁盘空间，请手动删除该文件夹中的文件。`,savedConfirm:`移动`,savedKeep:`保留`,savedRemoved:t=>`已移动 `+e(t.count)+` 个副本（`+e(r5(t.bytes))+` MB）。`,savedFailed:t=>`无法移动 `+e(t.failed)+` 个副本。请关闭已打开的副本后重试。`,savedNothing:`未移动任何副本。`,notifications:`通知`,copyFail:`无法自动复制。路径已选中：请按 Ctrl+C（Mac 上按 ⌘C）。`,req:`依赖项`,reqBlocked:e=>`自动摆放和铺满已停用：无法加载 `+e.names+`。请查看下方的依赖项。`,reqMissing:`未找到`,reqWhy:`用于测量零件轮廓。`,reqFix:`OrcaSlicer 会随插件一起安装它。请从 Orca Cloud 重新安装插件，让 OrcaSlicer 重新安装所需的包，然后重启 OrcaSlicer。`,reqCheck:`重新检查`,reqChecking:`正在检查…`}},pl:function(e,t){let n=a5,r=t=>e(t)+` `+n(t,`obiekt`,`obiekty`,`obiektów`);return{title:`Organizer`,sub:`Shape-Aware Arrange: rozmieszcza i wypełnia płytę według konturu każdej części.`,spacingLabel:`Odstęp między częściami`,spacingHelp:`Odstęp zachowywany między konturem każdej części widzianym z góry, krawędzią stołu i obszarami wykluczonymi. Gdy płyta drukuje się obiekt po obiekcie, prześwit ekstrudera w Orca może go zwiększyć; wynik o tym informuje.`,goHelp:`Rozmieszcza obiekty z płyty i niczego nie dodaje. Wynik to nowy plik; twój projekt się nie zmieni.`,fillHelp:`Rozmieszcza oryginały, a następnie dodaje na zmianę do 300 kopii części, które się zmieściły. Pozostałe części są na osobnej liście.`,busyHint:`Trwa operacja. Poczekaj na jej zakończenie lub ją anuluj, aby zmienić te ustawienia.`,adv:`Zaawansowane`,advMeta:`obrót, kopie, margines`,help:`Jak to działa`,result:`Wynik`,nothingYet:`Nic jeszcze nie rozmieszczono`,nothingYetText:`Rozmieść układa obiekty z płyty według ich rzeczywistego konturu. Wypełnij dodaje potem kopie, aż nic więcej się nie zmieści. Wynik to nowy plik; twój projekt się nie zmieni.`,again:`Nowe rozmieszczenie`,statusOffline:`Brak odpowiedzi`,statusProblem:`Brak projektu`,statusReading:`Wczytywanie…`,rotationLabel:`Obrót`,optAuto:`Dowolny kąt`,optRight:`Zachowaj kąt lub wyrównaj do osi stołu`,copiesLabel:`Maksymalna liczba kopii przy wypełnianiu`,copiesHelp:`Wypełnianie kończy się po tylu kopiach albo wcześniej, gdy płyta jest pełna. Zostaw puste, aby wypełnić płytę (do 300).`,copiesEmpty:`Do pełna`,marginErr:`Wpisz od 0 do 50 mm z najwyżej jednym miejscem po przecinku.`,marginLabel:`Margines od krawędzi stołu`,marginHelp:`Dodatkowe wolne miejsce wzdłuż każdej krawędzi stołu, oprócz odstępu, aby zmieścił się skirt lub brim. 0 mm zachowuje zwykły układ (do 50 mm).`,optKeep:`Nie obracaj`,rotationHelp:`Dowolny kąt sprawdza ustawienia co 1°. Wyrównanie do osi zachowuje bieżący kąt lub ustawia 0°, 90°, 180° albo 270° względem stołu. Nie obracaj zachowuje bieżący kąt.`,cancel:`Anuluj`,cancelPending:`Anulowanie…`,open:`Otwórz w OrcaSlicer`,openAgain:`Otwórz ponownie`,copy:`Kopiuj ścieżkę`,retry:`Spróbuj ponownie`,retrying:`Ponawianie…`,foot:`Brim, podpory i skirt nie są uwzględniane. Przed drukiem sprawdź płytę.`,barLabel:`Postęp`,loadingLabel:`Wczytywanie projektu`,go:e=>`Rozmieść płytę `+e.plate,fill:e=>`Wypełnij płytę `+e.plate,goNone:`Rozmieść bieżącą płytę`,fillNone:`Wypełnij bieżącą płytę`,untitled:`bez nazwy`,untitledProject:`Projekt bez nazwy`,ref:e=>e.name+`, płyta `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · wybrana płyta `+e.plate+(e.objects==null?``:` · `+r(e.objects)+` w projekcie`),ctxProblem:`Nie można odczytać projektu. Otwórz projekt w OrcaSlicer i spróbuj ponownie.`,reading:`Wczytywanie projektu…`,emptyProject:`W projekcie nie znaleziono obiektów. Najpierw dodaj części na płytę.`,starting:`Uruchamianie…`,spacingErr:`Wpisz odstęp 0 mm lub większy.`,spacingPasteErr:`Wklej liczbę w milimetrach z maksymalnie trzema miejscami po przecinku. Opcjonalnie dodaj jednostkę mm.`,stale:e=>`Poniższa operacja dotyczy: `+e.ref+`, a nie bieżącego wyboru.`,offline:`Organizer nie odpowiada.`,offlineHelp:`Sprawdź, czy jest włączony w oknie Wtyczki w OrcaSlicer. Ponawianie odbywa się automatycznie.`,bridgeMissing:`Oczekiwanie na połączenie z OrcaSlicer. Otwórz Organizer w OrcaSlicer. Panel automatycznie wznowi połączenie.`,launchMissing:`Wtyczka nie potwierdziła rozpoczęcia. Przed ponownym uruchomieniem sprawdź zapisane kopie.`,checkRun:`Sprawdź stan`,phase:{read:`Wczytywanie projektu…`,footprint:`Mierzenie konturów części`,place:`Rozmieszczanie części`,patterns:`Sprawdzanie powtarzalnych wzorów`,fill:`Dodawanie kopii`},plateLabel:e=>`Płyta `+e.plate,countShort:t=>e(t.i+1)+` z `+e(t.n),count:t=>t.n==null?`Dodano `+e(t.count??0)+` `+n(t.count??0,`kopię`,`kopie`,`kopii`):e(t.i+1)+` z `+e(t.n)+(t.subject?` · `+t.subject:``),cancelling:e=>e.ref+`: anulowanie…`,cancelled:e=>e.ref+`: anulowano. Nie zapisano ani nie otwarto rozmieszczonej kopii.`,cancelRemaining:e=>e.ref+`: anulowano. Pozostał plik tymczasowy w`,retryCleanup:`Ponów usuwanie pliku`,saving:e=>e.ref+`: zapisywanie rozmieszczonej kopii…`,act:{arrange:`rozmieścić`,fill:`wypełnić`},failed:e=>e.ref+`: nie udało się `+e.act+`.`,startFailed:e=>`Nie można uruchomić: `+e.why,next:`Następny krok: `,detailsLabel:`Szczegóły techniczne`,detailsCopy:`Kopiuj`,detailsCopied:`Skopiowano`,err:{bad_number:[`Odstęp musi być liczbą równą 0 mm lub większą.`,`Wpisz wartość, np. 2, i spróbuj ponownie.`],bad_step:[`Krok obrotu musi być liczbą równą 0° lub większą.`,`Użyj kroku, np. 15, albo 0, aby zachować orientację każdej części, i spróbuj ponownie.`],bad_res:[`Rozmiar siatki musi być liczbą większą od 0 mm.`,`Użyj rozmiaru siatki, np. `+e(.5)+`, i spróbuj ponownie.`],bad_copies:t=>[`Liczba kopii musi być liczbą całkowitą od 1 do `+e(t.max)+`.`,`Wpisz liczbę kopii, np. 10, albo zostaw pole puste, aby wypełnić płytę, i spróbuj ponownie.`],bad_rotation:[`Obrót może zachować kąt, wyrównać do osi stołu lub dopuścić dowolny kąt.`,`Wybierz jedną z trzech opcji.`],selection_changed:[`Wybrany projekt lub płyta uległy zmianie.`,`Sprawdź bieżący wybór i kliknij ponownie.`],no_model:[`Plik projektu nie zawiera modelu 3D.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],bad_unit:e=>[`Projekt używa jednostki `+e.unit+`; rozmieszczać można tylko w milimetrach.`,`Przelicz model na milimetry w OrcaSlicer, zapisz go i spróbuj jeszcze raz.`],no_build:[`Plik projektu nie zawiera sekcji build.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],bad_settings:e=>[e.whole?`Plik projektu zawiera ustawienie, które nie jest liczbą.`:`Projekt zawiera nieprawidłowe ustawienie.`,`Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.`],build_layout:[`Układu pliku projektu nie da się bezpiecznie edytować.`,`Zapisz projekt ponownie w OrcaSlicer (plik zostanie zapisany od nowa) i spróbuj jeszcze raz.`],plate_missing:e=>[`Płyty `+e.plate+` nie ma na liście płyt projektu.`,`Wybierz istniejącą płytę i spróbuj jeszcze raz.`],plate_gone:e=>[`Płyta `+e.plate+` nie istnieje: projekt ma `+e.plates+` `+n(e.plates,`płytę`,`płyty`,`płyt`)+`.`,`Wybierz jedną z istniejących płyt i spróbuj jeszcze raz.`],plate_locked:e=>[`Płyta `+e.plate+` jest zablokowana w OrcaSlicer.`,`Odblokuj płytę w OrcaSlicer i spróbuj jeszcze raz.`],plate_empty:e=>[`Płyta `+e.plate+` nie ma obiektów do druku.`,`Wybierz inną płytę albo dodaj na nią części.`],bed_small:t=>[`Stół jest mniejszy niż siatka `+e(t.res)+` mm, na której rozmieszczane są części.`,`Sprawdź kształt stołu drukarki w OrcaSlicer.`],spacing_large:t=>[`Przy odstępie `+e(t.spacing)+` mm na tym stole nie zostaje miejsca.`,`Wpisz odstęp mniejszy niż `+e(t.limit)+` mm i spróbuj ponownie.`],bad_margin:t=>[`Margines od krawędzi stołu musi być liczbą od 0 do `+e(t.max)+` mm.`,`Wpisz margines, np. 5, albo 0, aby go nie stosować, i spróbuj ponownie.`],margin_large:t=>[`Przy marginesie `+e(t.margin)+` mm na tym stole nie zostaje miejsca.`,`Wpisz margines mniejszy niż `+e(t.limit)+` mm albo mniejszy odstęp i spróbuj ponownie.`],clearance_large:t=>[`Płyta drukuje się „Według obiektu”, a promień prześwitu ekstrudera drukarki wynoszący `+e(t.clearance)+` mm nie zostawia miejsca na tym stole.`,`Ustaw w ustawieniach drukarki promień prześwitu ekstrudera mniejszy niż `+e(t.limit)+` mm albo drukuj „Według warstwy” i spróbuj ponownie.`],missing_requirements:e=>[`Rozmieść i Wypełnij wymagają pakietów `+e.names+`, których nie udało się wczytać.`,`Zainstaluj ponownie wtyczkę z Orca Cloud, uruchom ponownie OrcaSlicer i spróbuj jeszcze raz.`],unexpected:[`Wystąpił nieoczekiwany błąd.`,`Spróbuj ponownie. Jeśli to się powtarza, szczegóły poniżej pomogą ustalić przyczynę.`]},saveBusy:`Inne okno korzysta z folderu kopii. Gdy skończy, ponów rozmieszczanie lub wypełnianie płyty.`,saveFailed:e=>e.ref+`: nie udało się zapisać rozmieszczonej kopii.\n"
    "Niczego nie otwarto; wcześniejsze kopie się nie zmieniły.`,res:{placed:e=>`Rozmieszczono `+r(e.placed)+`.`,added:t=>`Wypełniono płytę: dodano `+e(t.added)+` `+n(t.added,`kopię`,`kopie`,`kopii`)+(t.per?` (`+t.per+`).`:`.`),limit:t=>`Zatrzymano na limicie `+e(t.max)+` kopii.`,tower:`Zostawiono wolny szacowany obszar na wieżę czyszczącą, razem z brimem. Jej rzeczywisty rozmiar będzie znany dopiero po cięciu: sprawdź go w Orca.`,clearance:t=>`Kolejność drukowania to „Według obiektu”: zachowano `+e(t.clearance)+` mm prześwitu XY między częściami. Wysokość i kolejność obiektów nadal sprawdza Orca.`,keep:`Obrót był wyłączony: każda część zachowała swoją orientację.`,right:`Części zachowały kąt lub zostały wyrównane do osi stołu.`,unplaced:e=>`Nie zmieściły się (przeniesione nad płytę): `+e.names},resWhat:{arrange:e=>`Płyta `+e.plate+` rozmieszczona`,fill:e=>`Płyta `+e.plate+` wypełniona`},checkTitle:`Sprawdź przed drukiem`,open_:{asked:`Poproszono OrcaSlicer o otwarcie tej kopii w nowym oknie, chyba że włączony jest tryb jednej instancji.`,dirty:`Jeśli kopia się nie otworzyła, zapisz lub odrzuć zmiany w OrcaSlicer, a potem otwórz ją ręcznie.`,later:`Zakończono, gdy panel był zamknięty. Kopia nie jest jeszcze otwarta.`,failed:`Nie udało się otworzyć automatycznie. Otwórz plik ręcznie.`,none:`Nie znaleziono OrcaSlicer, aby otworzyć kopię. Otwórz plik ręcznie.`},copied:`Skopiowano ścieżkę.`,close:`Zamknij`,savedTitle:`Zapisane kopie`,savedRecovery:`Folder odzyskiwania`,savedBusy:`Zamknij inne okna OrcaSlicer, aby sprawdzić, które kopie można przenieść.`,savedUnavailable:`Nie udało się sprawdzić zapisanych kopii. Sprawdź dostęp do folderu wtyczki i spróbuj ponownie.`,savedChanged:`Lista dostępnych kopii uległa zmianie. Sprawdź ją i potwierdź ponownie.`,savedMeta:t=>e(t.count)+` `+n(t.count,`kopia`,`kopie`,`kopii`)+`, `+e(r5(t.bytes))+` MB`,savedText:t=>`Kopie starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` można przenieść do folderu odzyskiwania. Otwarty projekt i ostatnia poprawnie utworzona kopia pozostaną tutaj. Najpierw sprawdź zmiany.`,savedRemove:t=>`Przenieś kopie starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` (`+e(t.old)+`)`,savedNone:t=>`Nie ma kopii starszych niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+`, które można przenieść.`,savedConfirmTitle:`Przenieść stare kopie?`,savedConfirmText:t=>`Przenieść `+e(t.old)+` `+n(t.old,`kopię`,`kopie`,`kopii`)+` starsze niż `+e(t.days)+` `+n(t.days,`dzień`,`dni`,`dni`)+` (`+e(r5(t.bytes))+` MB) do folderu odzyskiwania wtyczki? Aby zwolnić miejsce na dysku, ręcznie usuń pliki z tego folderu.`,savedConfirm:`Przenieś`,savedKeep:`Zachowaj`,savedRemoved:t=>`Przeniesiono `+e(t.count)+` `+n(t.count,`kopię`,`kopie`,`kopii`)+` (`+e(r5(t.bytes))+` MB).`,savedFailed:t=>`Nie udało się przenieść `+e(t.failed)+` `+n(t.failed,`kopii`,`kopii`,`kopii`)+`. Zamknij otwarte kopie i spróbuj ponownie.`,savedNothing:`Nic nie przeniesiono.`,notifications:`Powiadomienia`,copyFail:`Błąd kopiowania. Ścieżka zaznaczona. Użyj Ctrl+C. Na Macu ⌘C.`,req:`Wymagania`,reqBlocked:e=>`Rozmieść i Wypełnij są wyłączone: nie udało się wczytać `+e.names+`. Zobacz Wymagania poniżej.`,reqMissing:`Nie znaleziono`,reqWhy:`Potrzebne do pomiaru konturów części.`,reqFix:`OrcaSlicer instaluje je razem z wtyczką. Zainstaluj ponownie wtyczkę z Orca Cloud, aby OrcaSlicer znów zainstalował jej pakiety, a potem uruchom ponownie OrcaSlicer.`,reqCheck:`Sprawdź ponownie`,reqChecking:`Sprawdzanie…`}},ru:function(e,t){let n=s5,r=t=>e(t)+` `+n(t,`модель`,`модели`,`моделей`),i=t=>e(t)+` `+n(t,`копия`,`копии`,`копий`);return{title:`Organizer`,sub:`Shape-Aware Arrange: расставляет модели и заполняет стол по контуру каждой детали.`,spacingLabel:`Отступ между деталями`,spacingHelp:`Зазор между контуром каждой детали (вид сверху), краем стола и запретными зонами. Если модели печатаются по очереди, безопасная зона экструдера в Orca может его увеличить; результат об этом сообщит.`,goHelp:`Расставляет модели на столе и ничего не добавляет. Результат сохраняется в новый файл; ваш проект не меняется.`,fillHelp:`Сначала расставляет оригиналы, затем по очереди добавляет до 300 копий поместившихся деталей. Не поместившиеся детали перечислены отдельно.`,busyHint:`Задача выполняется. Дождитесь её завершения или отмените её, чтобы изменить эти настройки.`,adv:`Дополнительно`,advMeta:`вращение, копии, поле у края`,help:`Как это работает`,result:`Результат`,nothingYet:`Пока ничего не расставлено`,nothingYetText:`«Расставить» размещает модели на столе по их реальному контуру. «Заполнить» затем добавляет копии, пока они помещаются. Результат сохраняется в новый файл; ваш проект не меняется.`,again:`Новая расстановка`,statusOffline:`Нет ответа`,statusProblem:`Нет проекта`,statusReading:`Чтение…`,rotationLabel:`Вращение`,optAuto:`Любой угол`,optRight:`Сохранить угол или выровнять по осям стола`,copiesLabel:`Максимум копий при заполнении`,copiesHelp:`Заполнение остановится после этого числа копий или раньше, если стол заполнен. Оставьте поле пустым, чтобы заполнить стол (до 300).`,copiesEmpty:`Пока есть место`,marginErr:`Введите от 0 до 50 мм с точностью до одного знака после запятой.`,marginLabel:`Поле у края стола`,marginHelp:`Дополнительное свободное место вдоль каждого края стола, сверх отступа, чтобы поместились юбка или кайма. 0 мм сохраняет обычную раскладку (до 50 мм).`,optKeep:`Не вращать`,rotationHelp:`В режиме «Любой угол» проверяются положения с шагом 1°. Выравнивание по осям сохраняет исходный угол или задаёт 0°, 90°, 180° или 270° относительно стола. Режим «Не вращать» сохраняет исходный угол.`,cancel:`Отмена`,cancelPending:`Отмена…`,open:`Открыть в OrcaSlicer`,openAgain:`Открыть снова`,copy:`Копировать путь`,retry:`Повторить`,retrying:`Повтор…`,foot:`Кайма, поддержки и юбка не учитываются. Проверьте стол перед печатью.`,barLabel:`Ход выполнения`,loadingLabel:`Загрузка проекта`,go:e=>`Расставить на столе `+e.plate,fill:e=>`Заполнить стол `+e.plate,goNone:`Расставить на текущем столе`,fillNone:`Заполнить текущий стол`,untitled:`без названия`,untitledProject:`Проект без названия`,ref:e=>e.name+`, стол `+e.plate,sep:`: `,list:`, `,ctx:e=>e.name+` · выбран стол `+e.plate+(e.objects==null?``:` · `+r(e.objects)+` в проекте`),ctxProblem:`Не удалось прочитать проект. Откройте проект в OrcaSlicer и повторите попытку.`,reading:`Чтение проекта…`,emptyProject:`В проекте нет моделей. Сначала добавьте детали на стол.`,starting:`Запуск…`,spacingErr:`Введите отступ 0 мм или больше.`,spacingPasteErr:`Вставьте число в миллиметрах с точностью до трёх знаков после запятой. Допустимо добавить только единицу mm.`,stale:e=>`Задача ниже относится к «`+e.ref+`», а не к текущему выбору.`,offline:`Organizer не отвечает.`,offlineHelp:`Проверьте, что он включён в разделе «Плагины» в OrcaSlicer. Повторная попытка выполняется автоматически.`,bridgeMissing:`Ожидание соединения с OrcaSlicer. Откройте Organizer в OrcaSlicer. Панель подключится автоматически.`,launchMissing:`Плагин не подтвердил запуск. Перед повторным запуском проверьте сохранённые копии.`,checkRun:`Проверить состояние`,phase:{read:`Чтение проекта…`,footprint:`Измерение контуров деталей`,place:`Размещение деталей`,patterns:`Перебор повторяющихся шаблонов`,fill:`Добавление копий`},plateLabel:e=>`Стол `+e.plate,countShort:t=>e(t.i+1)+` из `+e(t.n),count:t=>{if(t.n!=null)return e(t.i+1)+` из `+e(t.n)+(t.subject?` · `+t.subject:``);let r=t.count??0;return n(r,`Добавлена`,`Добавлено`,`Добавлено`)+` `+i(r)},cancelling:e=>e.ref+`: отмена…`,cancelled:e=>e.ref+`: отменено. Копия с расставленными деталями не сохранена и не открыта.`,cancelRemaining:e=>e.ref+`: отменено. Остался временный файл по пути`,retryCleanup:`Повторить удаление файла`,saving:e=>e.ref+`: сохранение расставленной копии…`,act:{arrange:`расставить модели`,fill:`заполнить стол`},failed:e=>e.ref+`: не удалось `+e.act+`.`,startFailed:e=>`Не удалось запустить: `+e.why,next:`Что делать: `,detailsLabel:`Технические подробности`,detailsCopy:`Копировать`,detailsCopied:`Скопировано`,err:{bad_number:[`Отступ должен быть числом не меньше 0 мм.`,`Введите значение, например 2, и повторите попытку.`],bad_step:[`Шаг вращения должен быть числом не меньше 0°.`,`Укажите шаг, например 15, или 0, чтобы сохранить ориентацию каждой детали, и повторите попытку.`],bad_res:[`Размер сетки должен быть числом больше 0 мм.`,`Укажите размер сетки, например `+e(.5)+`, и повторите попытку.`],bad_copies:t=>[`Количество копий должно быть целым числом от 1 до `+e(t.max)+`.`,`Введите число копий, например 10, или оставьте поле пустым, чтобы заполнить стол, и повторите попытку.`],bad_rotation:[`Можно сохранить угол, выровнять детали по осям стола или разрешить любой угол вращения.`,`Выберите один из трёх вариантов.`],selection_changed:[`Выбранный проект или стол изменился.`,`Проверьте текущий выбор и нажмите ещё раз.`],no_model:[`В файле проекта нет 3D-модели.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],bad_unit:e=>[`В проекте используются единицы `+e.unit+`; расставлять можно только модели в миллиметрах.`,`Переведите модель в миллиметры в OrcaSlicer, сохраните её и повторите попытку.`],no_build:[`В файле проекта нет раздела build.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],bad_settings:e=>[e.whole?`В файле проекта есть настройка, значение которой не является числом.`:`В проекте есть недопустимое значение параметра.`,`Сохраните проект в OrcaSlicer заново и повторите попытку.`],build_layout:[`Структуру файла проекта нельзя безопасно изменить.`,`Сохраните проект в OrcaSlicer заново (файл будет перезаписан) и повторите попытку.`],plate_missing:e=>[`Стола `+e.plate+` нет в списке столов проекта.`,`Выберите существующий стол и повторите попытку.`],plate_gone:e=>[`Стола `+e.plate+` нет: в проекте `+e.plates+` `+n(e.plates,`стол`,`стола`,`столов`)+`.`,`Выберите один из существующих столов и повторите попытку.`],plate_locked:e=>[`Стол `+e.plate+` заблокирован в OrcaSlicer.`,`Разблокируйте стол в OrcaSlicer и повторите попытку.`],plate_empty:e=>[`На столе `+e.plate+` нет моделей для печати.`,`Выберите другой стол или добавьте детали на этот.`],bed_small:t=>[`Стол меньше сетки `+e(t.res)+` мм, по которой размещаются детали.`,`Проверьте форму стола принтера в OrcaSlicer.`],spacing_large:t=>[`При отступе `+e(t.spacing)+` мм на этом столе не остаётся места.`,`Введите отступ меньше `+e(t.limit)+` мм и повторите попытку.`],bad_margin:t=>[`Поле у края стола должно быть числом от 0 до `+e(t.max)+` мм.`,`Введите значение, например 5, или 0 без поля, и повторите попытку.`],margin_large:t=>[`При поле у края `+e(t.margin)+` мм на этом столе не остаётся места.`,`Введите поле меньше `+e(t.limit)+` мм или уменьшите отступ и повторите попытку.`],clearance_large:t=>[`Модели печатаются по очереди, а безопасная зона экструдера радиусом `+e(t.clearance)+` мм не оставляет места на этом столе.`,`Укажите в настройках принтера радиус безопасной зоны экструдера меньше `+e(t.limit)+` мм или печатайте послойно и повторите попытку.`],missing_requirements:e=>[`Для «Расставить» и «Заполнить» нужны компоненты: `+e.names+`. Их не удалось загрузить.`,`Переустановите плагин из Orca Cloud, перезапустите OrcaSlicer и повторите попытку.`],unexpected:[`Произошла непредвиденная ошибка.`,`Повторите попытку. Если ошибка повторяется, подробности ниже помогут найти причину.`]},saveBusy:`Другое окно использует папку с копиями. Когда оно закончит, повторите размещение или заполнение стола.`,saveFailed:e=>e.ref+`: не удалось сохранить расставленную копию.\n"
    "Ничего не открыто; предыдущие копии не изменились.`,res:{placed:e=>n(e.placed,`Размещена`,`Размещено`,`Размещено`)+` `+r(e.placed)+`.`,added:e=>`Стол заполнен: `+(e=>n(e,`добавлена`,`добавлено`,`добавлено`)+` `+i(e))(e.added)+(e.per?` (`+e.per+`).`:`.`),limit:t=>`Достигнут предел в `+e(t.max)+` `+n(t.max,`копию`,`копии`,`копий`)+`.`,tower:`Под черновую башню с каймой оставлено место примерного размера. Её реальный размер станет известен только после нарезки: проверьте его в Orca.`,clearance:t=>`Печать моделей по очереди: между деталями оставлено `+e(t.clearance)+` мм безопасного зазора по XY. Высоту и порядок печати по-прежнему проверяет Orca.`,keep:`Вращение было выключено: все детали сохранили ориентацию.`,right:`Детали сохранили исходный угол или были выровнены по осям стола.`,unplaced:e=>`Не поместились (вынесены за пределы стола): `+e.names},resWhat:{arrange:e=>`Стол `+e.plate+`: модели расставлены`,fill:e=>`Стол `+e.plate+` заполнен`},checkTitle:`Проверьте перед печатью`,open_:{asked:`OrcaSlicer получил запрос на открытие этой копии в новом окне, если не включён режим одного экземпляра.`,dirty:`Если копия не открылась, сохраните или отмените изменения в OrcaSlicer, затем откройте её вручную.`,later:`Завершено, пока панель была закрыта. Копия ещё не открыта.`,failed:`Не удалось открыть автоматически. Откройте файл вручную.`,none:`Не удалось найти OrcaSlicer, чтобы открыть копию. Откройте файл вручную.`},copied:`Путь скопирован.`,close:`Закрыть`,savedTitle:`Сохранённые копии`,savedRecovery:`Папка восстановления`,savedBusy:`Закройте другие окна OrcaSlicer, чтобы проверить, какие копии можно переместить.`,savedUnavailable:`Не удалось проверить сохранённые копии. Проверьте доступ к папке плагина и повторите попытку.`,savedChanged:`Список доступных копий изменился. Проверьте его и подтвердите снова.`,savedMeta:t=>i(t.count)+`, `+e(r5(t.bytes))+` МБ`,savedText:t=>`Копии старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` можно переместить в папку восстановления. Открытый проект и последняя успешно созданная копия останутся здесь. Сначала проверьте изменения.`,savedRemove:t=>`Переместить копии старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` (`+e(t.old)+`)`,savedNone:t=>`Нет доступных для перемещения копий старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+`.`,savedConfirmTitle:`Переместить старые копии?`,savedConfirmText:t=>`Переместить `+e(t.old)+` `+n(t.old,`копию`,`копии`,`копий`)+` старше `+e(t.days)+` `+n(t.days,`дня`,`дней`,`дней`)+` (`+e(r5(t.bytes))+` МБ) в папку восстановления плагина? Чтобы освободить место на диске, удалите файлы из этой папки вручную.`,savedConfirm:`Переместить`,savedKeep:`Оставить`,savedRemoved:t=>`Перемещено `+e(t.count)+` `+n(t.count,`копия`,`копии`,`копий`)+` (`+e(r5(t.bytes))+` МБ).`,savedFailed:t=>`Не удалось переместить `+e(t.failed)+` `+n(t.failed,`копию`,`копии`,`копий`)+`. Закройте открытые копии и повторите попытку.`,savedNothing:`Ничего не перемещено.`,notifications:`Уведомления`,copyFail:`Путь не скопирован, но выделен. Нажмите Ctrl+C (⌘C на Mac).`,req:`Требования`,reqBlocked:e=>`«Расставить» и «Заполнить» отключены: не удалось загрузить `+e.names+`. См. «Требования» ниже.`,reqMissing:`Не найдено`,reqWhy:`Нужно для измерения контуров деталей.`,reqFix:`OrcaSlicer устанавливает это вместе с плагином. Переустановите плагин из Orca Cloud, чтобы OrcaSlicer заново установил его пакеты, затем перезапустите OrcaSlicer.`,reqCheck:`Проверить снова`,reqChecking:`Проверка…`}}},m5=new Map;function h5(e){let t=m5.get(e);return t||(t=p5[e](f5(e),function(e){let t=new Intl.PluralRules(l5[e]);return(e,n,r)=>t.select(e)===`one`?n:r}(e)),m5.set(e,t)),t}var g5=h5(`en`);function _5(){let e=globalThis.orca;return!e||typeof e.postMessage!=`function`||typeof e.onMessage!=`function`?null:e}Y();var v5={key:0,class:`saved-section`},y5={key:0,id:`saved-unavailable`,class:`oui-meta`,role:`status`},b5={class:`saved-body`},x5={class:`oui-meta`},S5={key:0,class:`oui-meta`},C5={key:2,id:`saved-none`,class:`oui-meta`},w5={key:2,id:`saved-recovery`,class:`oui-meta`,role:`status`},T5=R({__name:`SavedCopies`,setup(e){let{s:t,state:n,removeCopies:r,offerChanged:i}=xx(),a=N(!1),o=N(``);function s(){o.value=n.saved?.token??``,a.value=!!o.value}function c(){a.value=!1,r(o.value)}return L(()=>n.saved?.token,e=>{a.value&&o.value!==e&&(a.value=!1,i())}),(e,r)=>P(n).savedUnavailable||P(n).saved?.count||P(n).recovery?(B(),V(`div`,v5,[P(n).savedUnavailable?(B(),V(`p`,y5,j(P(t).savedUnavailable),1)):P(n).saved&&P(n).saved.count>0?(B(),H(P(og),{key:1,id:`saved`,title:P(t).savedTitle,meta:P(t).savedMeta(P(n).saved)},{default:I(()=>[U(`div`,b5,[U(`p`,x5,j(P(t).savedText({days:P(n).saved.days})),1),P(n).saved.busy?(B(),V(`p`,S5,j(P(t).savedBusy),1)):P(n).saved.old>0&&P(n).saved.token?(B(),H(ev,{key:1,id:`saved-remove`,class:`saved-remove`,type:`button`,severity:`secondary`,size:`small`,label:P(t).savedRemove({old:P(n).saved.old,days:P(n).saved.days}),onClick:s},null,8,[`label`])):(B(),V(`p`,C5,j(P(t).savedNone({days:P(n).saved.days})),1))]),q(P(u6),{visible:a.value,\"onUpdate:visible\":r[0]||=e=>a.value=e,class:`saved-confirm`,title:P(t).savedConfirmTitle,\"confirm-label\":P(t).savedConfirm,\"cancel-label\":P(t).savedKeep,danger:``,onConfirm:c},{default:I(()=>[U(`p`,null,j(P(t).savedConfirmText({old:P(n).saved.old,bytes:P(n).saved.old_bytes,days:P(n).saved.days})),1)]),_:1},8,[`visible`,`title`,`confirm-label`,`cancel-label`])]),_:1},8,[`title`,`meta`])):G(``,!0),P(n).recovery?(B(),V(`p`,w5,[W(j(P(t).savedRecovery),1),r[1]||=U(`br`,null,null,-1),U(`code`,null,j(P(n).recovery),1)])):G(``,!0)])):G(``,!0)}}),E5=(e,t)=>{let n=e.__vccOpts||e;for(let[e,r]of t)n[e]=r;return n},e7=E5(T5,[[`__scopeId`,`data-v-a6ce5179`]]);Y();var t7={id:`spacing-label`,for:`spacing`},n7=[`id`],r7={class:`actions`},i7={class:`more-body`},a7={class:`rotation`,\"aria-describedby\":`rotation-help`},o7={id:`rotation-label`},s7={id:`rotation-help`},c7=[`for`],l7={class:`oui-field`},u7={class:`labelled`},d7={for:`copies`},f7={id:`copies-help`},p7={class:`labelled`},m7={for:`margin`},h7={id:`margin-help`},g7={class:`more-body`},_7={id:`subtitle`,class:`oui-meta`},v7={class:`terms`},y7={id:`spacing-help`,class:`oui-meta`},b7={id:`go-help`,class:`oui-meta`},x7={id:`fill-help`,class:`oui-meta`},S7={key:1,class:`reqs`,\"aria-labelledby\":`req`},C7={id:`req`,class:`reqs-title`},w7=[`data-req`],T7={class:`oui-meta fix`},E7={key:2,id:`busy-hint`,class:`oui-sr`},e9={id:`foot`,class:`foot`},t9=E5(R({__name:`ArrangeForm`,setup(e){let{s:t,lang:n,state:r,goLabel:i,fillLabel:a,blockedBy:o,blockedText:s,ctxProblem:c,run:l,recheck:u,setSpacing:d,rejectPaste:f,setRotation:p,setCopies:m,setMargin:h}=xx(),g=J(()=>u5(n.value)),_=J(()=>new Intl.NumberFormat(g.value).formatToParts(1.5).find(e=>e.type===`decimal`)?.value??`.`);function v(e){[`.`,`,`].includes(e.key)&&e.key!==_.value&&(e.preventDefault(),e.stopPropagation(),e.target?.dispatchEvent(new KeyboardEvent(`keypress`,{key:_.value,bubbles:!0,cancelable:!0})))}function y(e,t){if(t&&!/^(?:\\d+|\\d*[.,]\\d)$/.test(e))return NaN;if(/^(?:\\d+|\\d*[.,]\\d{1,3})$/.test(e))return Number(e.replace(`,`,`.`));let n=new Intl.NumberFormat(g.value).formatToParts(12345.6).find(e=>e.type===`group`)?.value;if(!n)return NaN;let[r,i,a]=e.split(_.value);if(a!==void 0||i!==void 0&&!/^\\d{1,3}$/.test(i))return NaN;let o=r.split(n.trim()?n:/[ \\u00a0\\u202f]/);return o.length<2||!/^\\d{1,3}$/.test(o[0])||o.slice(1).some(e=>!/^\\d{3}$/.test(e))?NaN:Number(o.join(``)+(i?`.`+i:``))}function b(e){e.preventDefault(),e.stopPropagation();let t=(e.clipboardData?.getData(`text`)??``).trim().replace(/\\s*mm$/i,``),n=e.target instanceof HTMLInputElement&&e.target.id===`margin`,r=y(t,n);e.target instanceof HTMLInputElement&&(e.target.value=Number.isFinite(r)&&(!n||r<=50)?r.toLocaleString(g.value)+` mm`:``),n?h(r):Number.isFinite(r)?d(r):f()}function x(e){let t=e.target;if(!(t instanceof HTMLInputElement)||!t.value)return;let n=t.value.replace(/\\s*mm$/,``),r=y(n,!0);!Number.isFinite(r)||r>50?(t.value=``,h(NaN)):t.value=n.replace(/[.,]/,_.value)+` mm`}let S=J(()=>[{value:`auto`,label:t.value.optAuto},{value:`right`,label:t.value.optRight},{value:`keep`,label:t.value.optKeep}]),ee=J(()=>({pcInputText:{root:{\"aria-describedby\":r.validation?`spacing-error spacing-help`:`spacing-help`}}})),C=J(()=>o.value===`req-hint`?s.value:o.value===`context-problem`?c.value:o.value===`offline`?t.value.offline:``),w=e=>[e,C.value?o.value+`-reason`:o.value].filter(Boolean).join(` `),T=J(()=>!!o.value),te=J(()=>r.requirements.filter(e=>e.status===`missing`));return(e,n)=>(B(),V(`form`,{class:`form`,novalidate:``,onSubmit:n[3]||=dp(()=>{},[`prevent`])},[U(`div`,{class:`oui-field`,onKeypressCapture:v,onPasteCapture:b},[U(`label`,t7,j(P(t).spacingLabel),1),q(C8,{\"input-id\":`spacing`,\"model-value\":P(r).spacing,min:0,step:.5,\"min-fraction-digits\":0,\"max-fraction-digits\":3,locale:g.value,suffix:` mm`,\"show-buttons\":``,disabled:P(r).busy,invalid:P(r).spacingInvalid,pt:ee.value,title:P(t).spacingHelp,fluid:``,\"onUpdate:modelValue\":P(d)},null,8,[`model-value`,`locale`,`disabled`,`invalid`,`pt`,`title`,`onUpdate:modelValue`]),P(r).validation?(B(),H(Ex,{key:0,id:`spacing-error`,severity:`error`,closable:!1},{default:I(()=>[W(j(P(r).pasteError?P(t).spacingPasteErr:P(t).spacingErr),1)]),_:1})):G(``,!0)],32),C.value?(B(),V(`span`,{key:0,id:P(o)+`-reason`,class:`oui-sr`},j(C.value),9,n7)):G(``,!0),U(`div`,r7,[q(ev,{id:`go`,label:P(i),disabled:T.value,\"aria-describedby\":w(`go-help`),title:P(t).goHelp,onClick:n[0]||=e=>P(l)(`arrange`)},{icon:I(()=>[q(P(um),{icon:P(Tm),size:14},null,8,[`icon`])]),_:1},8,[`label`,`disabled`,`aria-describedby`,`title`]),q(ev,{id:`fill`,label:P(a),severity:`secondary`,disabled:T.value,\"aria-describedby\":w(`fill-help`),title:P(t).fillHelp,onClick:n[1]||=e=>P(l)(`fill`)},{icon:I(()=>[q(P(um),{icon:P(sh),size:14},null,8,[`icon`])]),_:1},8,[`label`,`disabled`,`aria-describedby`,`title`])]),q(P(og),{id:`adv`,class:`more`,title:P(t).adv,meta:P(t).advMeta},{default:I(()=>[U(`div`,i7,[U(`fieldset`,a7,[U(`legend`,o7,j(P(t).rotationLabel),1),q(P(cb),{class:`hint`,label:P(t).rotationLabel},{default:I(()=>[U(`span`,s7,j(P(t).rotationHelp),1)]),_:1},8,[`label`]),(B(!0),V(K,null,Ea(S.value,e=>(B(),V(`div`,{key:e.value,class:`choice`},[q(n5,{\"model-value\":P(r).rotation,\"input-id\":`rotation-`+e.value,name:`rotation`,value:e.value,disabled:P(r).busy,\"onUpdate:modelValue\":P(p)},null,8,[`model-value`,`input-id`,`value`,`disabled`,`onUpdate:modelValue`]),U(`label`,{for:`rotation-`+e.value},j(e.label),9,c7)]))),128))]),U(`div`,l7,[U(`div`,u7,[U(`label`,d7,j(P(t).copiesLabel),1),q(P(cb),{label:P(t).copiesLabel},{default:I(()=>[U(`span`,f7,j(P(t).copiesHelp),1)]),_:1},8,[`label`])]),q(C8,{\"input-id\":`copies`,\"model-value\":P(r).copies,min:1,max:P(300),\"max-fraction-digits\":0,\"use-grouping\":!1,disabled:P(r).busy,pt:{pcInputText:{root:{\"aria-describedby\":`copies-help`}}},placeholder:P(t).copiesEmpty,\"show-buttons\":``,fluid:``,\"onUpdate:modelValue\":P(m)},null,8,[`model-value`,`max`,`disabled`,`placeholder`,`onUpdate:modelValue`])]),U(`div`,{class:`oui-field`,onKeypressCapture:v,onPasteCapture:b,onBlurCapture:x,onKeydownCapture:pp(x,[`enter`])},[U(`div`,p7,[U(`label`,m7,j(P(t).marginLabel),1),q(P(cb),{label:P(t).marginLabel},{default:I(()=>[U(`span`,h7,j(P(t).marginHelp),1)]),_:1},8,[`label`])]),q(C8,{\"input-id\":`margin`,\"model-value\":P(r).margin,min:0,max:P(50),step:1,\"min-fraction-digits\":0,\"max-fraction-digits\":1,locale:g.value,suffix:` mm`,disabled:P(r).busy,invalid:P(r).marginInvalid,pt:{pcInputText:{root:{\"aria-describedby\":P(r).marginInvalid?`margin-error margin-help`:`margin-help`}}},\"show-buttons\":``,fluid:``,\"onUpdate:modelValue\":P(h)},null,8,[`model-value`,`max`,`locale`,`disabled`,`invalid`,`pt`,`onUpdate:modelValue`]),P(r).marginInvalid?(B(),H(Ex,{key:0,id:`margin-error`,severity:`error`,closable:!1},{default:I(()=>[W(j(P(t).marginErr),1)]),_:1})):G(``,!0)],32)])]),_:1},8,[`title`,`meta`]),q(P(og),{id:`help`,class:`more`,title:P(t).help},{default:I(()=>[U(`div`,g7,[U(`p`,_7,j(P(t).sub),1),U(`dl`,v7,[U(`dt`,null,j(P(t).spacingLabel),1),U(`dd`,y7,j(P(t).spacingHelp),1),U(`dt`,null,j(P(i)),1),U(`dd`,b7,j(P(t).goHelp),1),U(`dt`,null,j(P(a)),1),U(`dd`,x7,j(P(t).fillHelp),1)])])]),_:1},8,[`title`]),q(e7,{class:`more`}),te.value.length?(B(),V(`section`,S7,[U(`h2`,C7,j(P(t).req),1),q(P(o8),{\"check-label\":P(r).rechecking?P(t).reqChecking:P(t).reqCheck,checking:P(r).rechecking,onCheck:n[2]||=e=>P(u)()},{default:I(()=>[(B(!0),V(K,null,Ea(te.value,e=>(B(),V(`div`,{key:e.id,class:`req`,\"data-req\":e.id},[q(P(t8),{name:e.name,why:P(t).reqWhy,status:`missing`,\"status-label\":P(t).reqMissing},null,8,[`name`,`why`,`status-label`]),e.detail?(B(),H(P(vh),{key:0,label:P(t).detailsLabel,text:e.detail,\"copy-label\":P(t).detailsCopy,\"copied-label\":P(t).detailsCopied},null,8,[`label`,`text`,`copy-label`,`copied-label`])):G(``,!0)],8,w7))),128)),U(`p`,T7,j(P(t).reqFix),1)]),_:1},8,[`check-label`,`checking`])])):G(``,!0),P(r).busy?(B(),V(`p`,E7,j(P(t).busyHint),1)):G(``,!0),U(`p`,e9,[q(P(um),{icon:P(fh),size:14,tone:`warn`},null,8,[`icon`]),U(`span`,null,j(P(t).foot),1)])],32))}}),[[`__scopeId`,`data-v-b07f5d19`]]);Y();var n9=[`aria-label`],r9=E5(R({__name:`JobProgress`,setup(e){let{s:t,state:n,percent:r,jobView:a,countText:o,cancel:s}=xx();return(e,c)=>P(n).busy?(B(),V(`section`,{key:0,id:`job`,class:i([`job`,{\"count-detail\":P(r)==null}]),\"aria-label\":P(t).barLabel},[q(P(T6),{compact:``,name:P(a).name,progress:P(r),\"progress-label\":P(t).barLabel,count:P(a).figure,detail:P(a).detail,\"progress-text\":P(o)||void 0},{status:I(()=>[q(P(nb),{state:`busy`,label:P(a).phase},null,8,[`label`])]),actions:I(()=>[q(ev,{id:`cancel`,label:P(n).cancelling?P(t).cancelPending:P(t).cancel,severity:`secondary`,\"aria-disabled\":P(n).cancelling,\"aria-busy\":P(n).cancelling,fluid:``,onClick:c[0]||=e=>P(s)()},{icon:I(()=>[q(P(um),{icon:P(ph),size:14},null,8,[`icon`])]),_:1},8,[`label`,`aria-disabled`,`aria-busy`])]),_:1},8,[`name`,`progress`,`progress-label`,`count`,`detail`,`progress-text`])],10,n9)):G(``,!0)}}),[[`__scopeId`,`data-v-f6b12717`]]),i9=`data:image/png;base64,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`;Y();var a9=[`src`],o9=[`title`,`aria-busy`],s9=[`aria-label`],c9={class:`oui-sr`},l9={class:`context-where`,\"aria-hidden\":`true`},u9={class:`context-name oui-truncate`},d9=R({__name:`PanelHeader`,setup(e){let{s:t,state:n,ctxText:r,ctxProblem:i,plateText:a,projectName:o,loading:s,again:c}=xx();return(e,l)=>(B(),H(P(Cm),{name:P(t).title},eo({mark:I(()=>[U(`img`,{src:P(i9),alt:``},null,8,a9)]),status:I(()=>[U(`span`,{id:`context`,class:`context oui-truncate`,title:P(s)?P(t).loadingLabel:P(r),\"aria-busy\":P(s)},[P(n).offline?(B(),H(P(nb),{key:0,state:`offline`,label:P(t).statusOffline},null,8,[`label`])):P(s)?(B(),V(K,{key:1},[q(P(nb),{state:`connecting`,label:P(t).statusReading},null,8,[`label`]),U(`span`,{id:`loading`,class:`oui-sr`,role:`progressbar`,\"aria-label\":P(t).loadingLabel},null,8,s9)],64)):P(i)?(B(),H(P(nb),{key:2,state:`warn`,label:P(t).statusProblem},null,8,[`label`])):P(a)?(B(),V(K,{key:3},[U(`span`,c9,j(P(r)),1),U(`span`,l9,[U(`strong`,u9,j(P(o)),1),W(` · `+j(P(a)),1)])],64)):(B(),V(K,{key:4},[W(j(P(r)),1)],64))],8,o9)]),_:2},[P(n).resultVisible&&!P(n).formOpen&&!P(n).busy?{name:`actions`,fn:I(()=>[q(ev,{id:`again`,class:`again`,\"aria-label\":P(t).again,title:P(t).again,severity:`secondary`,size:`small`,onClick:l[0]||=e=>P(c)()},{icon:I(()=>[q(P(um),{icon:P(Tm),size:14},null,8,[`icon`])]),_:1},8,[`aria-label`,`title`])]),key:`0`}:void 0]),1032,[`name`]))}});Y();var f9={id:`offline-text`},p9=E5(R({__name:`PanelNotices`,setup(e){let{s:t,state:n,staleText:r,ctxProblem:i,ctxDetail:a,blockedText:o,empty:s,retry:c,poll:l}=xx();return(e,u)=>(B(),V(K,null,[q(P(Eh),{show:P(n).offline,id:`offline`,tone:`error`,title:P(t).offline,dismissible:!P(n).bridgeMissing,\"dismiss-key\":`offline:${P(n).offlineAt}`,\"close-label\":P(t).close},{actions:I(()=>[q(ev,{id:`retry`,label:P(n).retrying?P(t).retrying:P(t).retry,severity:`secondary`,text:``,size:`small`,loading:P(n).retrying,onClick:u[0]||=e=>P(c)()},{icon:I(()=>[q(P(um),{icon:P(dh),size:14},null,8,[`icon`])]),_:1},8,[`label`,`loading`])]),default:I(()=>[U(`span`,f9,j(P(n).bridgeMissing?P(t).bridgeMissing:P(t).offlineHelp),1)]),_:1},8,[`show`,`title`,`dismissible`,`dismiss-key`,`close-label`]),q(P(Eh),{show:P(n).launchMissing,id:`launch-missing`,tone:`warn`,title:P(t).launchMissing},{actions:I(()=>[q(ev,{id:`check-run`,label:P(t).checkRun,severity:`secondary`,text:``,size:`small`,onClick:u[1]||=e=>P(l)()},null,8,[`label`])]),_:1},8,[`show`,`title`]),q(P(Eh),{show:!!P(i),id:`context-problem`,tabindex:`-1`,class:`context-problem`,tone:`warn`,role:`alert`,title:P(i),dismissible:``,\"dismiss-key\":`ctx-problem:${P(a)}`,\"close-label\":P(t).close,details:P(a),\"details-label\":P(t).detailsLabel,\"copy-label\":P(t).detailsCopy,\"copied-label\":P(t).detailsCopied},null,8,[`show`,`title`,`dismiss-key`,`close-label`,`details`,`details-label`,`copy-label`,`copied-label`]),q(P(Eh),{show:P(s),id:`empty`,tabindex:`-1`,tone:`info`,title:P(t).emptyProject},null,8,[`show`,`title`]),q(P(Eh),{show:!!P(o),id:`req-hint`,tabindex:`-1`,tone:`warn`,title:P(o),dismissible:``,\"dismiss-key\":`req:${P(o)}`,\"close-label\":P(t).close},null,8,[`show`,`title`,`dismiss-key`,`close-label`]),q(P(Eh),{show:!!(P(n).stale||P(n).staleRef),id:`stale`,tone:`warn`,title:P(r),dismissible:``,\"dismiss-key\":`stale:${P(r)}`,\"close-label\":P(t).close},null,8,[`show`,`title`,`dismiss-key`,`close-label`])],64))}}),[[`__scopeId`,`data-v-17cd1df7`]]);Y();var m9={key:0,class:`outcome`,\"aria-hidden\":`true`},h9={key:1,class:`checks`},g9={id:`checks-title`,class:`checks-title`},_9={\"aria-labelledby\":`checks-title`},v9=[`data-i`],y9=[`data-i`],b9=E5(R({__name:`ResultCard`,setup(e){let{s:t,state:n,statusView:r,result:i,open:a,pathCopied:o}=xx(),s=J(()=>r.value.lines.map((e,t)=>({...e,index:t}))),c=(...e)=>s.value.filter(t=>e.includes(t.kind)),l=J(()=>c(`check`)),u=J(()=>c(`note`)),d=J(()=>c(`open`)[0]),f={asked:`pending`,later:`idle`,dirty:`warn`,failed:`warn`,none:`warn`},p=J(()=>i.value.open===`failed`||i.value.open===`none`),m=J(()=>i.value.open===`asked`),h=()=>typeof navigator<`u`&&!!navigator.clipboard&&typeof navigator.clipboard.writeText==`function`,g=J(()=>!r.value.error&&!!(n.stale||n.staleRef)),_=J(()=>g.value?c(`main`,`info`):[]),v=J(()=>g.value?c(`warn`):[]);return(e,r)=>P(n).resultVisible?(B(),H(P(v8),{id:`result`,key:P(n).path??``,class:`result`,title:P(i).name,file:P(i).file,meta:P(i).meta,path:P(n).path,failed:p.value||!h(),labels:{open:m.value?t.value.openAgain:t.value.open,copyPath:h()?t.value.copy:void 0,copied:t.value.copied},asked:m.value,bare:``,\"open-id\":`open`,onOpen:r[0]||=e=>P(a)(),onCopied:P(o)},eo({default:I(()=>[_.value.length||v.value.length?(B(),V(`div`,m9,[(B(!0),V(K,null,Ea(_.value,e=>(B(),V(`p`,{key:e.key},j(e.text),1))),128)),(B(!0),V(K,null,Ea(v.value,e=>(B(),H(P(nb),{key:e.key,state:`warn`,variant:`plain`},{default:I(()=>[W(j(e.text),1)]),_:2},1024))),128))])):G(``,!0),l.value.length?(B(),V(`div`,h9,[U(`p`,g9,[q(P(um),{icon:P(fh),size:14,tone:`warn`},null,8,[`icon`]),W(j(P(t).checkTitle),1)]),U(`ul`,_9,[(B(!0),V(K,null,Ea(l.value,e=>(B(),V(`li`,{key:e.key,\"data-i\":e.index},j(e.text),9,v9))),128))])])):G(``,!0),(B(!0),V(K,null,Ea(u.value,e=>(B(),V(`p`,{key:e.key,class:`note`,\"data-i\":e.index},j(e.text),9,y9))),128))]),_:2},[d.value?{name:`status`,fn:I(()=>[q(P(nb),{id:`open-status`,state:f[P(i).open??`later`],variant:`plain`,\"data-i\":d.value.index},{default:I(()=>[W(j(d.value.text),1)]),_:1},8,[`state`,`data-i`])]),key:`0`}:void 0]),1032,[`title`,`file`,`meta`,`path`,`failed`,`labels`,`asked`,`onCopied`])):G(``,!0)}}),[[`__scopeId`,`data-v-63b7d02b`]]);Y();var x9=[`aria-busy`],S9=[`data-i`],C9=[`data-i`],w9=[`data-i`],T9=[`data-i`],E9=E5(R({__name:`StatusBlock`,setup(e){let{s:t,state:n,statusView:r,retryCleanup:a}=xx(),o=e=>({head:e[0],rest:e.slice(1)}),s=J(()=>r.value.lines.map((e,t)=>({...e,index:t}))),c=J(()=>r.value.error),l=J(()=>n.status?.kind===`job`&&n.status.msg?.remaining),u=J(()=>s.value.filter(e=>e.kind===`main`||e.kind===`cause`||e.kind===`next`||e.kind===`info`)),d=J(()=>s.value.filter(e=>e.kind===`warn`)),f=J(()=>s.value.filter(e=>e.kind!==`detail`)),p=J(()=>s.value.find(e=>e.kind===`detail`)),m=J(()=>n.resultVisible&&!c.value&&!!(n.stale||n.staleRef)),h=(e,t=``)=>`status:${e}:${n.job??``}:${t}`;return L(J(()=>c.value?[]:d.value.map(e=>h(`warn`,e.text))),(e,t)=>t.filter(t=>!e.includes(t)).forEach(e=>{try{sessionStorage.removeItem(`oui-banner:`+e)}catch{}})),(e,r)=>(B(),V(K,null,[U(`div`,{id:`status`,class:i([`status`,{\"oui-sr\":P(n).busy||m.value}]),role:`status`,\"aria-live\":`polite`,\"aria-atomic\":`true`,\"aria-busy\":P(n).busy},[P(n).busy||m.value?(B(!0),V(K,{key:0},Ea([...u.value,...d.value],e=>(B(),V(`span`,{key:e.key,\"data-i\":e.index,class:`line`},j(e.text),9,S9))),128)):(B(),V(K,{key:1},[q(P(Eh),{show:!c.value&&u.value.length>0,role:`none`,tone:P(n).resultVisible?`success`:`neutral`,title:o(u.value).head?.text??``,\"data-i\":o(u.value).head?.index,dismissible:!l.value,\"dismiss-key\":h(`outcome`,o(u.value).head?.text),\"close-label\":P(t).close},eo({_:2},[o(u.value).rest.length?{name:`default`,fn:I(()=>[(B(!0),V(K,null,Ea(o(u.value).rest,e=>(B(),V(`span`,{key:e.key,class:i([`line`,e.kind]),\"data-i\":e.index},j(e.text),11,C9))),128))]),key:`0`}:void 0,l.value?{name:`actions`,fn:I(()=>[q(ev,{id:`retry-cleanup`,label:P(t).retryCleanup,severity:`secondary`,text:``,size:`small`,onClick:r[0]||=e=>P(a)()},null,8,[`label`])]),key:`1`}:void 0]),1032,[`show`,`tone`,`title`,`data-i`,`dismissible`,`dismiss-key`,`close-label`]),(B(!0),V(K,null,Ea(d.value,e=>(B(),H(P(Eh),{key:e.key,show:!c.value,role:`none`,tone:`warn`,title:e.text,\"data-i\":e.index,dismissible:``,\"dismiss-key\":h(`warn`,e.text),\"close-label\":P(t).close},null,8,[`show`,`title`,`data-i`,`dismiss-key`,`close-label`]))),128))],64))],10,x9),q(P(Eh),{show:c.value,id:`status-error`,tone:`error`,title:o(f.value).head?.text??``,\"data-i\":o(f.value).head?.index,dismissible:``,\"dismiss-key\":`${h(`error`,o(f.value).head?.text)}:${P(n).errorSeq}`,\"close-label\":P(t).close,details:p.value?.text,\"details-label\":P(t).detailsLabel,\"copy-label\":P(t).detailsCopy,\"copied-label\":P(t).detailsCopied},eo({_:2},[o(f.value).rest.length?{name:`default`,fn:I(()=>[(B(!0),V(K,null,Ea(o(f.value).rest,e=>(B(),V(`span`,{key:e.key,class:i([`line`,e.kind]),\"data-i\":e.index},j(e.text),11,w9))),128))]),key:`0`}:void 0,p.value?{name:`details`,fn:I(()=>[U(`span`,{\"data-i\":p.value.index},j(p.value.text),9,T9)]),key:`1`}:void 0]),1032,[`show`,`title`,`data-i`,`dismiss-key`,`close-label`,`details`,`details-label`,`copy-label`,`copied-label`])],64))}}),[[`__scopeId`,`data-v-ea86d963`]]),eS=`data:image/webp;base64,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`;Y();var tS={class:`oui-page panel`},nS=[`data-view`,`data-result`],rS={class:`pane-side`},iS=R({__name:`App`,props:{organizer:{}},setup(e){ra(bx,e.organizer);let{s:t,lang:n,state:r,blockedBy:a,start:o,stop:s}=e.organizer,c=J(()=>r.busy?`running`:r.resultVisible&&!r.formOpen?`result`:`form`),l=J(()=>!r.busy&&!r.resultVisible);return aa(()=>{document.documentElement.lang=n.value,document.title=t.value.title,Sp(n.value)}),L(()=>r.focus,async e=>{if(!e||(await xi(),e.seq!==r.focus?.seq)||e.id===`go`&&document.activeElement!==document.body&&document.activeElement?.id!==`cancel`)return;let t=document.getElementById(e.id);e.id===`margin`&&t?.closest(`details`)?.setAttribute(`open`,``);for(let e of[t,document.getElementById(`retry`),document.getElementById(a.value),document.getElementById(`spacing`),document.getElementById(`go`)])if(!(!e||e.matches(`:disabled`)||e.closest(`[hidden], [inert]`))&&(e.focus(),document.activeElement===e))break}),el(o),rl(s),(e,n)=>(B(),V(K,null,[q(d9),U(`main`,tS,[q(p9),U(`div`,{class:`grid`,\"data-view\":c.value,\"data-result\":P(r).resultVisible||void 0},[q(t9,{class:`pane-form`}),U(`div`,rS,[q(E9),q(P(gb),{class:i([`side`,{idle:l.value}]),title:P(t).result,icon:P(oh),tone:`neutral`},{default:I(()=>[q(r9),q(b9),l.value?(B(),H(P(mg),{key:0,image:P(eS),title:P(t).nothingYet,text:P(t).nothingYetText},null,8,[`image`,`title`,`text`])):G(``,!0)]),_:1},8,[`class`,`title`,`icon`])])],8,nS)]),q(P(yx),{class:`arrange-notices`,position:`bottom-left`,\"close-label\":P(t).close,label:P(t).notifications},null,8,[`close-label`,`label`])],64))}});function aS(e){let t=e.trim(),n=/^rgba?\\(\\s*(\\d+)[ ,]+(\\d+)[ ,]+(\\d+)/i.exec(t);if(n)return[Number(n[1]),Number(n[2]),Number(n[3])];let r=/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(t);if(r){let e=r[1].length===3?[...r[1]].map(e=>e+e).join(``):r[1];return[0,2,4].map(t=>parseInt(e.slice(t,t+2),16))}return null}function oS([e,t,n]){let[r,i,a]=[e,t,n].map(e=>{let t=e/255;return t<=.03928?t/12.92:((t+.055)/1.055)**2.4});return .2126*r+.7152*i+.0722*a}function sS(e){let t=aS(e);if(t)return t;try{let t=document.createElement(`canvas`).getContext(`2d`);return t?(t.fillStyle=`#000`,t.fillStyle=e,aS(t.fillStyle)):null}catch{return null}}function cS(e,t,n={}){let r=e=>t.split(`.`).reduce((e,t)=>e==null?e:e[t],e),i=r(h5(e))??r(g5);return typeof i==`function`?i(n):String(i)}function lS(e,t,n){return n.split(`\n"
    "`).map((n,r)=>({key:`${e}-${r}`,kind:t,text:n}))}function uS(e,t,n){let r=!!t&&t.code!==`unexpected`&&t.code in g5.err,[i,a]=function(e,t,n){let r=h5(e).err[t],i=typeof r==`function`?r(n??{code:t}):r;return[i[0],i[1]]}(e,r?t.code:`unexpected`,t),o=r||!n?[]:[{key:`detail`,kind:`detail`,text:n}];return{why:i,lines:[...lS(`next`,`next`,h5(e).next+a),...o]}}Y(),Y(),document.body.classList.add(`orca-ui`);var dS=null;function fS(){let e=function(){try{for(let e of[document.documentElement,document.body]){let t=e?getComputedStyle(e).getPropertyValue(`--orca-bg`):``,n=t?sS(t):null;if(n)return oS(n)<.4?`dark`:`light`}return window.matchMedia&&window.matchMedia(`(prefers-color-scheme: dark)`).matches?`dark`:`light`}catch{return`light`}}();e!==dS&&(dS=e,om(e))}fS();var pS=function(e,t={}){let n=t.now??Date.now,r=t.navigatorLanguage??(typeof navigator<`u`?navigator.language:null),i=on({hostLang:null,ctx:null,context:``,stale:``,staleRef:null,status:null,offline:!e,bridgeMissing:!e,launchMissing:!1,selection:``,offlineAt:0,retrying:!1,busy:!1,cancelling:!1,path:null,resultVisible:!1,formOpen:!1,job:null,errorSeq:0,spacing:2,rotation:`auto`,copies:null,margin:0,marginInvalid:!1,spacingInvalid:!1,pasteError:!1,validation:!1,focus:null,requirements:[],saved:null,savedUnavailable:!1,recovery:``,rechecking:!1}),a=null,o=null,s=null,c=new Set,l=-1,u=!1,d=n(),f=0,p=0,m=!1,h=!0,g,_=J(()=>(e=>c5.get((e||``).toLowerCase().split(/[-_]/)[0])??`en`)(i.hostLang||r)),v=J(()=>h5(_.value)),y=(e,t)=>cS(_.value,e,t),b=e=>function(e,t){let n=h5(e);return n.ref({name:t.stem||n.untitled,plate:t.plate})}(_.value,e),x=J(()=>!i.ctx&&!i.context||!!i.ctx?.plate&&!i.selection),S=J(()=>i.ctx&&i.ctx.problem?v.value.ctxProblem:``),ee=J(()=>i.ctx?.problem??``),C=J(()=>{let e=i.ctx;return e&&e.plate?v.value.ctx({name:e.name||v.value.untitledProject,plate:e.plate,objects:e.objects}):S.value?S.value:i.context||v.value.reading}),w=J(()=>i.ctx&&i.ctx.plate?v.value.go({plate:i.ctx.plate}):v.value.goNone),T=J(()=>i.ctx&&i.ctx.plate?v.value.fill({plate:i.ctx.plate}):v.value.fillNone),te=J(()=>i.ctx&&i.ctx.plate?v.value.plateLabel({plate:i.ctx.plate}):``),E=J(()=>i.ctx&&i.ctx.plate?i.ctx.name||v.value.untitledProject:``),ne=J(()=>i.requirements.filter(e=>e.status===`missing`).map(e=>e.name)),re=J(()=>ne.value.length?v.value.reqBlocked({names:ne.value.join(v.value.list)}):``),ie=J(()=>i.staleRef?v.value.stale({ref:b(i.staleRef)}):i.stale),ae=J(()=>!!i.ctx&&!i.ctx.problem&&i.ctx.objects===0),oe=J(()=>i.busy?`busy-hint`:ne.value.length?`req-hint`:i.offline?`offline`:x.value?`context`:S.value?`context-problem`:ae.value?`empty`:``),se=J(()=>{let e=(e,t=`info`)=>lS(`info`,t,e),t=i.status;if(t?.kind===`starting`)return{lines:e(v.value.starting),error:!1,progress:null};if(t?.kind===`job`){let n=t.msg?function(e,t,n){let r=h5(e),i=f5(e),a=n.plate==null?``:t(n),o={ref:a};switch(n.code){case`reading`:return{lines:lS(`info`,`info`,a+r.sep+r.reading),progress:null};case`progress`:{let e=n.phase&&g5.phase[n.phase]?r.phase[n.phase]:null;return e?{lines:lS(`info`,`info`,a+r.sep+e),progress:{i:n.i??0,n:n.n??null,count:n.count??null,subject:n.subject??``}}:null}case`cancelling`:return{lines:lS(`info`,`info`,r.cancelling(o)),progress:null};case`cancelled`:return{lines:lS(`info`,`info`,n.remaining?r.cancelRemaining(o)+` `+n.remaining:r.cancelled(o)),progress:null};case`saving`:return{lines:lS(`info`,`info`,r.saving(o)),progress:null};case`failed`:{let t=uS(e,n.cause,n.detail);return{lines:[...lS(`main`,`main`,r.failed({ref:a,act:r.act[n.action??`arrange`]})),...lS(`cause`,`cause`,t.why),...t.lines],progress:null}}case`save_failed`:{let[e,...t]=r.saveFailed({ref:a}).split(`\n"
    "`),i=n.detail?[{key:`detail`,kind:`detail`,text:n.detail}]:[],o=n.saveBusy?lS(`next`,`next`,r.saveBusy):[];return{lines:[...lS(`main`,`main`,e),...lS(`info`,`info`,t.join(`\n"
    "`)),...o,...i],progress:null}}case`start_failed`:{let t=uS(e,n.cause,n.detail);return{lines:[...lS(`main`,`main`,r.startFailed({why:t.why})),...t.lines],progress:null}}case`done`:{let e=[[`main`,r.res.placed({placed:n.placed??0})]];if(n.added){let t=Object.entries(n.by_object??{}).map(([e,t])=>e+` ×`+i(t)).join(r.list);e.push([`info`,r.res.added({added:n.added,per:t})]),n.limit&&e.push([`info`,r.res.limit({max:n.max??0})])}return n.tower&&e.push([`check`,r.res.tower]),n.clearance!=null&&e.push([`check`,r.res.clearance({clearance:n.clearance})]),n.keep&&e.push([`note`,r.res.keep]),n.right&&e.push([`note`,r.res.right]),n.unplaced&&n.unplaced.length&&e.push([`warn`,r.res.unplaced({names:n.unplaced.join(r.list)})]),n.open&&r.open_[n.open]&&e.push([`open`,r.open_[n.open]]),{lines:e.map(([e,t],n)=>({key:`res-${n}`,kind:e,text:t})),progress:null}}}return null}(_.value,b,t.msg):null;return n?{lines:n.lines,error:t.error,progress:i.busy?n.progress:null}:{lines:e(t.hasPath?t.text.split(`\n"
    "`).filter(e=>!e.startsWith(`Saved as: `)).join(`\n"
    "`):t.text),error:t.error,progress:null}}return{lines:[],error:!1,progress:null}}),ce=J(()=>se.value.progress),D=J(()=>!!ce.value&&(ce.value.n!=null||ce.value.count!=null)),le=J(()=>{let e=ce.value;return e&&e.n!=null&&e.n>0?Math.round(e.i/e.n*100):null}),ue=J(()=>ce.value&&D.value?v.value.count(ce.value):``),de=J(()=>{let e=i.status,t=e?.kind===`job`?e.msg:null,n=t&&t.plate!=null?b(t)+v.value.sep:``,r=se.value.lines[0]?.text??``,a=t?.plate??i.ctx?.plate??null,o=ce.value;return{phase:(e=>e.charAt(0).toLocaleUpperCase()+e.slice(1))(n&&r.startsWith(n)?r.slice(n.length):r),name:t?.stem||i.ctx?.name||v.value.untitledProject,detail:[a!=null&&!(e=>!i.offline&&!x.value&&!S.value&&i.ctx?.plate===e)(a)?v.value.plateLabel({plate:a}):``,o?o.n==null?ue.value:o.subject:``].filter(Boolean).join(` · `),figure:o&&o.n!=null?v.value.countShort({i:o.i,n:o.n}):o&&o.count!=null?`+`+f5(_.value)(o.count):``}}),fe=J(()=>{let e=i.status,t=e?.kind===`job`&&e.msg?.code===`done`&&e.msg.plate!=null?e.msg:null,n=(i.path??``).split(/[\\\\/]/).pop()??``,r=/-arranged-(\\d{4})(\\d\\d)(\\d\\d)-(\\d\\d)(\\d\\d)\\d\\d-[^-]*$/.exec(n)?.slice(1).map(Number),a=r?new Intl.DateTimeFormat(u5(_.value),{hour:`numeric`,minute:`2-digit`}).format(new Date(r[0],r[1]-1,r[2],r[3],r[4])):``;return{file:n,name:t?t.stem||v.value.untitledProject:n,meta:[t?v.value.resWhat[t.action===`fill`&&t.added?`fill`:`arrange`]({plate:t.plate}):``,a].filter(Boolean).join(` · `),open:t?.open??null}}),O=()=>{let e=typeof document<`u`?document.activeElement:null;return!e||e===document.body?`body`:e.id},k=e=>{i.focus={id:e,seq:++p}};function pe(e){let t=i.busy,n=O();i.busy=e,e||(i.cancelling=!1);let r=typeof document<`u`&&!!document.activeElement?.closest(`.pane-form`);e&&!t&&(n===`go`||n===`fill`||r)&&k(`cancel`),!e&&t&&(n===`cancel`||n===`body`)&&k(i.resultVisible?`open`:`go`)}function A(t){if(!h||t.seq!=null&&t.seq<=l)return;if(t.seq!=null&&(l=t.seq),d=n(),i.bridgeMissing=!1,(i.offline||i.retrying)&&(i.offline=!1,i.retrying=!1),t.lang&&(i.hostLang=t.lang),`context`in t&&(i.context=t.context||``),t.ctx&&(i.ctx=t.ctx,i.selection=t.selection??``),t.requirements){let e=ne.value.length>0&&t.requirements.some(e=>e.status===`unknown`);e||(i.requirements=t.requirements),i.rechecking=e}t.prefs&&!m&&!i.busy&&function(e){m=!0,typeof e.spacing==`number`&&Number.isFinite(e.spacing)&&e.spacing>=0&&(i.spacing=e.spacing),(e.rotation===`auto`||e.rotation===`right`||e.rotation===`keep`)&&(i.rotation=e.rotation),Number.isInteger(e.copies)&&e.copies>=1&&e.copies<=300&&(i.copies=e.copies),typeof e.margin==`number`&&Number.isInteger(e.margin*10)&&e.margin>=0&&e.margin<=50&&(i.margin=e.margin)}(t.prefs),`copies`in t&&(i.saved=t.copies??null,i.savedUnavailable=t.copies===null),t.removed&&function(e){e.recovery&&(i.recovery=e.recovery),e.unavailable?dx({tone:`warn`,title:v.value.savedUnavailable,key:`copies`}):e.changed?me():e.failed?dx({tone:`warn`,title:v.value.savedFailed({failed:e.failed}),key:`copies`}):e.count?dx({tone:`success`,title:v.value.savedRemoved({count:e.count,bytes:e.bytes}),key:`copies`}):dx({tone:`info`,title:v.value.savedNothing,key:`copies`})}(t.removed);let r=i.status?.kind===`starting`,f=!!t.request&&s?.request===t.request,p=!!t.job&&!!t.request&&(f||c.has(t.request));if((!t.sync||t.start||t.busy||f||(t.job??null)!==a||!s&&!u)&&!(t.start_error&&t.request&&(c.delete(t.request),s&&!f))){if((f||t.start||t.busy||t.start_error||t.msg?.code===`start_failed`)&&(s=null,i.launchMissing=!1),t.sync||t.start||p)u=!1,(t.job!==a||r)&&(i.cancelling=!1),a=t.job??null,i.job=a,t.request&&a&&c.delete(t.request)&&t.busy&&(i.cancelling=!0,e?.postMessage({action:`cancel`,job:a})),t.path||(i.resultVisible=!1,i.path=null);else if(`job`in t&&t.job!==a)return;`stale`in t&&(i.stale=t.stale||``,i.staleRef=t.stale_ref||null),t.start&&(i.validation=!1,i.stale=``,i.staleRef=null),`text`in t&&(i.status={kind:`job`,msg:t.msg||null,text:t.text??``,error:!!t.error,hasPath:!!t.path},t.msg?.code===`start_failed`&&(i.cancelling=!1,u=!t.sync&&!t.busy&&(r||!!t.start_error))&&(i.resultVisible=!1,i.path=null,i.stale=``,i.staleRef=null),t.error&&!(`job`in t)&&i.errorSeq++),t.path&&(o=t.job??null,i.path!==t.path&&(i.formOpen=!1),i.path=t.path,i.resultVisible=!0),`busy`in t&&pe(!!t.busy),t.relay&&!i.cancelling&&e?.postMessage({action:t.relay,job:t.job??null})}}function me(){dx({tone:`warn`,title:v.value.savedChanged,key:`copies`})}function he(){e||(e=_5())?.onMessage(A),e?.postMessage({action:`hello`})}function ge(){if(!document.hidden){if(!e)he();else if(!s&&i.cancelling&&a){let t=a;e.postMessage({action:`cancel`,job:t}),e.postMessage({action:`poll`,cancel:t})}else e.postMessage(s?{action:`poll`,request:s.request}:{action:`poll`})}}function _e(){h&&(t.onTick?.(),s&&!i.launchMissing&&n()-s.at>=1e4&&(i.launchMissing=!0,i.status=null,pe(!1)),!document.hidden&&n()-d>=1e4&&n()-f>1e4&&(i.offline||(i.offlineAt=n()),i.offline=!0,i.retrying=!1),ge(),g=setTimeout(_e,i.busy?1e3:3e3))}let ve=()=>{document.hidden||(d=n(),ge())};return e?.onMessage(A),{state:i,lang:_,s:v,t:y,loading:x,ctxText:C,ctxProblem:S,ctxDetail:ee,goLabel:w,fillLabel:T,staleText:ie,missing:ne,blockedText:re,blockedBy:oe,empty:ae,plateText:te,projectName:E,statusView:se,progress:ce,hasCount:D,percent:le,countText:ue,jobView:de,result:fe,run:function(t){if(oe.value||!i.ctx?.plate||!i.selection||!e)return;m=!0;let r=i.spacing;if(i.pasteError||r==null||!Number.isFinite(r)||r<0){i.validation=!0,i.spacingInvalid=!0,k(`spacing`);return}if(i.marginInvalid){k(`margin`);return}i.validation=!1,i.status={kind:`starting`},i.launchMissing=!1;let a=crypto.getRandomValues(new Uint32Array(4)).join(`-`);s={request:a,at:n()},i.path=null,i.stale=``,i.staleRef=null,i.resultVisible=!1,i.formOpen=!1,i.cancelling=!1,pe(!0);let o=t===`fill`&&i.copies!=null?{copies:i.copies}:{},c=i.margin?{margin:i.margin}:{};e.postMessage({action:t,request:a,selection:i.selection,plate:i.ctx.plate,spacing:r,rotation:i.rotation,...o,...c})},poll:ge,rejectPaste:function(){m=!0,i.spacing=null,i.pasteError=i.spacingInvalid=i.validation=!0,k(`spacing`)},retryCleanup:function(){e?.postMessage({action:`retry_cleanup`,job:a})},setSpacing:function(e){m=!0,i.pasteError&&e==null||(i.pasteError=!1,i.spacing=e,i.spacingInvalid=!1,i.validation=!1)},setRotation:function(e){m=!0,i.rotation=e},setCopies:function(e){m=!0,i.copies=e},setMargin:function(e){m=!0,i.marginInvalid&&e==null||(i.marginInvalid=e!=null&&(!Number.isInteger(e*10)||e<0||e>50),i.margin=i.marginInvalid?null:e)},cancel:function(){i.busy&&!i.cancelling&&(i.cancelling=!0,s?(c.add(s.request),ge()):e?.postMessage({action:`cancel`,job:a}))},open:function(){e?.postMessage({action:`open`,job:o})},pathCopied:function(e){dx(e?{tone:`success`,title:v.value.copied,key:`copy`}:{tone:`warn`,title:v.value.copyFail,key:`copy`})},again:function(){i.formOpen=!0,k(`spacing`)},recheck:function(){i.rechecking=!0,e?.postMessage({action:`recheck`})},removeCopies:function(t){i.saved?.token===t?e?.postMessage({action:`remove_copies`,token:t}):me()},offerChanged:me,retry:function(){let t=!!e;if(i.retrying=!0,f=n(),(s||i.cancelling)&&e)return ge();he(),e?t&&ge():i.retrying=!1},start:function(){t.onTick?.(),document.addEventListener(`visibilitychange`,ve),window.addEventListener(`focus`,ge),he(),g=setTimeout(_e,1e3)},stop:function(){h=!1,g!==void 0&&clearTimeout(g),document.removeEventListener(`visibilitychange`,ve),window.removeEventListener(`focus`,ge)},onMessage:A}}(_5(),{onTick:fS}),mS=gp(iS,{organizer:pS});typeof document<`u`&&function(e=document){if(im(e),rm.has(e)||typeof MutationObserver!=`function`||typeof Node!=`function`)return;rm.add(e);let t=new MutationObserver(()=>{im(e),n()});function n(){e.head?t.observe(e.head,{childList:!0,subtree:!0,characterData:!0}):t.observe(e.documentElement,{childList:!0});let n=e.getElementById(`orca-plugin-defaults`);n&&!e.head?.contains(n)&&t.observe(n,{childList:!0,subtree:!0,characterData:!0})}n()}(),function(e){if(typeof document>`u`){Sp(e);return}let t=document.documentElement,n=bp(t.lang);Sp(bp(e)===`en`&&n?n:e),Cp||typeof MutationObserver>`u`||(Cp=!0,new MutationObserver(()=>{let e=bp(t.lang);e&&(xp.value=e)}).observe(t,{attributes:!0,attributeFilter:[`lang`]}))}(`en`),function(e,t=document.documentElement){am=e;let n=t.dataset.orcaUiTheme;(n===`light`||n===`dark`)&&om(n,t)}(`sky`),mS.mount(`#app`);</script>\n"
    "  <style rel=\"stylesheet\" crossorigin>/*! tailwindcss v4.3.5 | MIT License | https://tailwindcss.com */\n"
    "@layer properties{@supports (((-webkit-hyphens:none)) and (not (margin-trim:block))) or ((-moz-orient:inline) and (not (color:rgb(from red r g b)))){*,:before,:after,::backdrop{--tw-rotate-x:initial;--tw-rotate-y:initial;--tw-rotate-z:initial;--tw-skew-x:initial;--tw-skew-y:initial;--tw-border-style:solid;--tw-shadow:0 0 #0000;--tw-shadow-color:initial;--tw-shadow-alpha:100%;--tw-inset-shadow:0 0 #0000;--tw-inset-shadow-color:initial;--tw-inset-shadow-alpha:100%;--tw-ring-color:initial;--tw-ring-shadow:0 0 #0000;--tw-inset-ring-color:initial;--tw-inset-ring-shadow:0 0 #0000;--tw-ring-inset:initial;--tw-ring-offset-width:0px;--tw-ring-offset-color:#fff;--tw-ring-offset-shadow:0 0 #0000;--tw-outline-style:solid;--tw-blur:initial;--tw-brightness:initial;--tw-contrast:initial;--tw-grayscale:initial;--tw-hue-rotate:initial;--tw-invert:initial;--tw-opacity:initial;--tw-saturate:initial;--tw-sepia:initial;--tw-drop-shadow:initial;--tw-drop-shadow-color:initial;--tw-drop-shadow-alpha:100%;--tw-drop-shadow-size:initial}}}@layer orca-host;@layer theme{:root,:host{--text-lg--line-height:calc(1.75 / 1.125);--default-transition-duration:.15s;--default-transition-timing-function:cubic-bezier(.4, 0, .2, 1);--default-font-family:var(--oui-font);--default-mono-font-family:var(--oui-mono)}}@layer base{*,:after,:before,::backdrop{box-sizing:border-box;border:0 solid;margin:0;padding:0}::file-selector-button{box-sizing:border-box;border:0 solid;margin:0;padding:0}html,:host{-webkit-text-size-adjust:100%;tab-size:4;line-height:1.5;font-family:var(--default-font-family,-apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Helvetica Neue\", \"Noto Sans\", Arial, sans-serif, \"Apple Color Emoji\", \"Segoe UI Emoji\", \"Segoe UI Symbol\", \"Noto Color Emoji\");font-feature-settings:var(--default-font-feature-settings,normal);font-variation-settings:var(--default-font-variation-settings,normal);-webkit-tap-highlight-color:transparent}abbr:where([title]){-webkit-text-decoration:underline dotted;text-decoration:underline dotted}code,kbd,samp,pre{font-family:var(--default-mono-font-family,ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", \"Courier New\", monospace);font-feature-settings:var(--default-mono-font-feature-settings,normal);font-variation-settings:var(--default-mono-font-variation-settings,normal);font-size:1em}sub,sup{vertical-align:baseline;font-size:75%;line-height:0;position:relative}img,svg,video,canvas,audio,iframe,embed,object{vertical-align:middle;display:block}button,input,select,optgroup,textarea{font:inherit;font-feature-settings:inherit;font-variation-settings:inherit;letter-spacing:inherit;color:inherit;opacity:1;background-color:#0000;border-radius:0}::file-selector-button{font:inherit;font-feature-settings:inherit;font-variation-settings:inherit;letter-spacing:inherit;color:inherit;opacity:1;background-color:#0000;border-radius:0}::placeholder{opacity:1}@supports (not ((-webkit-appearance:-apple-pay-button))) or (contain-intrinsic-size:1px){::placeholder{color:currentColor}@supports (color:color-mix(in lab, red, red)){::placeholder{color:color-mix(in oklab, currentcolor 50%, transparent)}}}::-webkit-datetime-edit{display:inline-flex}::-webkit-datetime-edit{padding-block:0}[hidden]:where(:not([hidden=until-found])){display:none!important}*,:after,:before,::backdrop{margin:revert-layer;padding:revert-layer;border:revert-layer}::file-selector-button{margin:revert-layer;padding:revert-layer;border:revert-layer}*,:after,:before{box-sizing:border-box}html,:host{line-height:revert-layer;-webkit-text-size-adjust:revert-layer;tab-size:revert-layer;font-feature-settings:revert-layer;font-variation-settings:revert-layer;-webkit-tap-highlight-color:revert-layer;font-family:revert-layer}hr{height:revert-layer;color:revert-layer;border-top-width:revert-layer}abbr:where([title]){-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;text-decoration:revert-layer}h1,h2,h3,h4,h5,h6{font-size:revert-layer;font-weight:revert-layer}a{color:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;-webkit-text-decoration:revert-layer;text-decoration:revert-layer}b,strong{font-weight:revert-layer}code,kbd,samp,pre{font-feature-settings:revert-layer;font-variation-settings:revert-layer;font-family:revert-layer;font-size:revert-layer}small{font-size:revert-layer}sub,sup{font-size:revert-layer;line-height:revert-layer;position:revert-layer;vertical-align:revert-layer}sub{bottom:revert-layer}sup{top:revert-layer}table{text-indent:revert-layer;border-color:revert-layer;border-collapse:revert-layer}:-moz-focusring:where(:not(iframe)){outline:revert-layer}progress{vertical-align:revert-layer}summary{display:revert-layer}ol,ul,menu{list-style:revert-layer}img,svg,video,canvas,audio,iframe,embed,object{display:revert-layer;vertical-align:revert-layer}img,video{max-width:revert-layer;height:revert-layer}button,input,select,optgroup,textarea{font:revert-layer;font-feature-settings:revert-layer;font-variation-settings:revert-layer;letter-spacing:revert-layer;color:revert-layer;border-radius:revert-layer;background-color:revert-layer;opacity:revert-layer}::file-selector-button{font:revert-layer;font-feature-settings:revert-layer;font-variation-settings:revert-layer;letter-spacing:revert-layer;color:revert-layer;border-radius:revert-layer;background-color:revert-layer;opacity:revert-layer}:where(select:is([multiple],[size])) optgroup{font-weight:revert-layer}:where(select:is([multiple],[size])) optgroup option{padding-inline-start:revert-layer}::file-selector-button{margin-inline-end:revert-layer}::placeholder{opacity:revert-layer;color:revert-layer}textarea{resize:revert-layer}::-webkit-search-decoration{-webkit-appearance:revert-layer}::-webkit-date-and-time-value{min-height:revert-layer;text-align:revert-layer}::-webkit-datetime-edit{display:revert-layer;padding-block:revert-layer}::-webkit-datetime-edit-fields-wrapper{padding:revert-layer}::-webkit-datetime-edit-year-field{padding-block:revert-layer}::-webkit-datetime-edit-month-field{padding-block:revert-layer}::-webkit-datetime-edit-day-field{padding-block:revert-layer}::-webkit-datetime-edit-hour-field{padding-block:revert-layer}::-webkit-datetime-edit-minute-field{padding-block:revert-layer}::-webkit-datetime-edit-second-field{padding-block:revert-layer}::-webkit-datetime-edit-millisecond-field{padding-block:revert-layer}::-webkit-datetime-edit-meridiem-field{padding-block:revert-layer}::-webkit-calendar-picker-indicator{line-height:revert-layer}:-moz-ui-invalid{box-shadow:revert-layer}button,input:where([type=button],[type=reset],[type=submit]){appearance:revert-layer}::file-selector-button{appearance:revert-layer}::-webkit-inner-spin-button{height:revert-layer}::-webkit-outer-spin-button{height:revert-layer}:root{--oui-system-font:system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, \"Noto Sans\", \"Liberation Sans\", \"DejaVu Sans\", sans-serif;--oui-font:\"Manrope\", var(--oui-system-font);--oui-mono:ui-monospace, \"SF Mono\", \"Cascadia Mono\", Menlo, Consolas, monospace;--oui-text-xs:11px;--oui-text-sm:12px;--oui-text-md:13px;--oui-text-lg:15px;--oui-text-xl:20px;--oui-text-2xl:28px;--oui-text-3xl:40px;--oui-s1:4px;--oui-s2:8px;--oui-s3:12px;--oui-s4:16px;--oui-s5:20px;--oui-s6:24px;--oui-s8:32px;--oui-radius-sm:3px;--oui-radius:4px;--oui-radius-lg:6px;--oui-radius-xl:8px;--oui-control:32px;--oui-control-sm:26px;--oui-shadow-panel:0 1px 2px #0000000d;--oui-shadow-overlay:0 10px 28px #00000029;--oui-mask:#1018285c;--oui-ramp-0:#fff;--oui-ramp-50:#f8f8f8;--oui-ramp-100:#f4f4f4;--oui-ramp-200:#eee;--oui-ramp-300:#dbdbdb;--oui-ramp-400:#acacac;--oui-ramp-500:#7c8282;--oui-ramp-600:#5c5f61;--oui-ramp-700:#363636;--oui-ramp-800:#2c2c2e;--oui-ramp-900:#262e30;--oui-ramp-950:#1a1a1c;--oui-button-edge:var(--oui-control-border)}@supports (color:color-mix(in lab, red, red)){:root{--oui-button-edge:color-mix(in srgb, var(--oui-control-border) 45%, var(--oui-control))}}:root{--oui-fast:.12s;--oui-base:.18s;--oui-ease:cubic-bezier(.2, 0, 0, 1)}.orca-dark{--oui-shadow-panel:0 0 0 transparent;--oui-shadow-overlay:0 10px 28px #00000073;--oui-mask:#0009;--oui-ramp-0:#fff;--oui-ramp-50:#efeff0;--oui-ramp-100:#e5e5e6;--oui-ramp-200:#b2b3b5;--oui-ramp-300:#909090;--oui-ramp-400:#818183;--oui-ramp-500:#65656a;--oui-ramp-600:#4a4a51;--oui-ramp-700:#3e3e45;--oui-ramp-800:#36363b;--oui-ramp-900:#2d2d31;--oui-ramp-950:#242428;--oui-button-edge:var(--oui-control)}:root:lang(ru),:root:lang(pl),:root:lang(cs){--oui-font:var(--oui-system-font)}html{font-family:var(--oui-font);background:var(--oui-background);min-height:100%;font-size:13px}body.orca-ui{color:var(--oui-text);background:var(--oui-background);flex-direction:column;min-height:100dvh;margin:0;display:flex}body.orca-ui>#app{flex-direction:column;flex:1 0 auto;min-width:0;display:flex}body.orca-ui>#app>:where(:only-child,.oui-page,main){flex:1 0 auto}:where(body.orca-ui>#app>*){width:100%}.orca-ui{font-family:inherit;font-size:var(--oui-text-md);accent-color:var(--oui-primary-mark);caret-color:var(--oui-text);text-underline-offset:.2em;-webkit-font-smoothing:antialiased;text-rendering:optimizelegibility;line-height:1.4}.orca-ui *,.orca-ui :before,.orca-ui :after{box-sizing:border-box}.orca-ui [hidden]{display:none!important}.orca-ui :where(button,input,select,textarea){font:inherit}.orca-ui :where(h1,h2,h3,h4,p,dl,dd,ul,ol,figure){margin:0}.orca-ui :where(h1){font-size:var(--oui-text-lg);letter-spacing:-.005em;font-weight:650;line-height:1.3}.orca-ui :where(h2,h3){font-size:var(--oui-text-md);font-weight:650;line-height:1.4}.orca-ui a{color:var(--oui-primary-text)}.orca-ui ::selection{color:var(--oui-on-primary);background:var(--oui-primary)}.orca-ui :where(table,output,.oui-num,.oui-number,.oui-inputnumber-input){font-variant-numeric:tabular-nums}.orca-ui :where(th,td).oui-num,.orca-ui :where(th,td).oui-end{text-align:end}.orca-ui :where(button,a,input,select,textarea,summary,[tabindex]):focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.orca-ui :where(h1,h2,h3,h4,h5,h6)[tabindex=\"-1\"]:focus-visible{outline:none}.orca-ui :where(input,select,textarea){scroll-margin-block:80px}.orca-dark{--lightningcss-light: ;--lightningcss-dark:initial;color-scheme:dark}@media (prefers-reduced-motion:reduce){.orca-ui *,.orca-ui :before,.orca-ui :after{scroll-behavior:auto!important;transition:none!important;animation-duration:.01ms!important;animation-iteration-count:1!important}}@media (forced-colors:active){.orca-ui :where(button,a,input,select,textarea,summary,[tabindex]):focus-visible{outline:2px solid highlight}}}@layer components{.oui-label{font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);font-weight:600;line-height:1.3}.oui-meta{font-size:var(--oui-text-sm);color:var(--oui-muted);line-height:1.4}.oui-muted{color:var(--oui-muted)}.oui-strong{font-weight:600}.oui-mono{font-family:var(--oui-mono);font-size:.94em}.oui-truncate{text-overflow:ellipsis;white-space:nowrap;min-width:0;overflow:hidden}.oui-error-detail{white-space:pre-wrap;overflow-wrap:anywhere;font-family:var(--oui-mono);font-size:var(--oui-text-sm)}.oui-sr{clip-path:inset(50%);white-space:nowrap;width:1px;height:1px;position:absolute;overflow:hidden}.oui-page{gap:var(--oui-s3);padding:var(--oui-s3) var(--oui-s4) var(--oui-s6);align-content:start;display:grid;container:oui-page/inline-size}.oui-stack{gap:var(--oui-s3);align-content:start;min-width:0;display:grid}.oui-row{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-spacer{flex:1 1 0}.oui-divider{background:var(--oui-border);border:0;height:1px;margin:0}.oui-well{background:var(--oui-inset);border-radius:var(--oui-radius)}.oui-cards{--oui-cards-gap:var(--oui-s2);gap:var(--oui-cards-gap);grid-template-columns:repeat(auto-fit, minmax(clamp(25% - var(--oui-cards-gap), (var(--oui-cards-4,900px) - 100%) * 999, clamp(50% - var(--oui-cards-gap), (var(--oui-cards-2,440px) - 100%) * 999, 100%)), 1fr));display:grid}.oui-field{gap:var(--oui-s1);min-width:0;display:grid}.oui-field>label{font-size:var(--oui-text-sm);color:var(--oui-muted);font-weight:600}.oui-table-wrap{max-width:100%;position:relative;overflow:auto}.oui-table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}.oui-table th{padding:6px var(--oui-s3);text-align:start;font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;white-space:nowrap;color:var(--oui-muted);background:var(--oui-raised);border-bottom:1px solid var(--oui-border);font-weight:600}.oui-table td{height:40px;padding:6px var(--oui-s3);border-bottom:1px solid var(--oui-border)}.oui-table tbody tr:last-child td{border-bottom:0}.oui-table :is(th,td).oui-num{text-align:end}.oui-table[data-dense]{font-size:var(--oui-text-sm)}.oui-table[data-dense] :is(th,td){height:30px;padding-block:4px}:where([data-tone]){--oui-tone:var(--oui-muted);--oui-tone-soft:var(--oui-raised);--oui-tone-on:var(--oui-surface)}[data-tone=primary]{--oui-tone:var(--oui-primary-text);--oui-tone-soft:var(--oui-primary-soft);--oui-tone-on:var(--oui-surface)}[data-tone=accent]{--oui-tone:var(--oui-accent);--oui-tone-soft:var(--oui-accent-soft);--oui-tone-on:var(--oui-on-accent)}[data-tone=teal]{--oui-tone:var(--oui-teal);--oui-tone-soft:var(--oui-teal-soft);--oui-tone-on:var(--oui-on-teal)}[data-tone=sky]{--oui-tone:var(--oui-sky);--oui-tone-soft:var(--oui-sky-soft);--oui-tone-on:var(--oui-on-sky)}[data-tone=cobalt]{--oui-tone:var(--oui-cobalt);--oui-tone-soft:var(--oui-cobalt-soft);--oui-tone-on:var(--oui-on-cobalt)}[data-tone=violet]{--oui-tone:var(--oui-violet);--oui-tone-soft:var(--oui-violet-soft);--oui-tone-on:var(--oui-on-violet)}[data-tone=magenta]{--oui-tone:var(--oui-magenta);--oui-tone-soft:var(--oui-magenta-soft);--oui-tone-on:var(--oui-on-magenta)}[data-tone=lime]{--oui-tone:var(--oui-lime);--oui-tone-soft:var(--oui-lime-soft);--oui-tone-on:var(--oui-on-lime)}[data-tone=orange]{--oui-tone:var(--oui-orange);--oui-tone-soft:var(--oui-orange-soft);--oui-tone-on:var(--oui-on-orange)}[data-tone=success]{--oui-tone:var(--oui-success);--oui-tone-soft:var(--oui-success-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=warn]{--oui-tone:var(--oui-warning);--oui-tone-soft:var(--oui-warning-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=danger]{--oui-tone:var(--oui-danger);--oui-tone-soft:var(--oui-danger-bg);--oui-tone-on:var(--oui-on-state)}[data-tone=info]{--oui-tone:var(--oui-info);--oui-tone-soft:var(--oui-info-bg);--oui-tone-on:var(--oui-on-state)}.oui-hero{gap:var(--oui-s3);min-width:0;padding:var(--oui-s4);border-radius:var(--oui-radius-lg);background:var(--oui-raised);display:grid}.oui-hero[data-tone]{background:var(--oui-tone-soft);box-shadow:inset 0 0 0 1px var(--oui-tone)}@supports (color:color-mix(in lab, red, red)){.oui-hero[data-tone]{box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 40%, transparent)}}.oui-dash{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}.oui-dash>:where(.oui-dash-top){grid-column:1/-1;min-width:0}.oui-dash-main,.oui-dash-side{gap:var(--oui-s3);align-content:start;min-width:0;display:grid}@container oui-page (width>=1000px){.oui-dash{grid-template-columns:minmax(0,2fr) minmax(320px,1fr)}}.oui-dash-pair{gap:var(--oui-s3);grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));align-items:start;min-width:0;display:grid}.oui-split{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}@container oui-page (width>=900px){.oui-split[data-rail]{grid-template-columns:260px minmax(0,1fr)}.oui-split[data-detail]{grid-template-columns:minmax(0,1fr) 320px}}@container oui-page (width>=1300px){.oui-split[data-rail][data-detail]{grid-template-columns:260px minmax(0,1fr) 320px}}.oui-skeleton{border-radius:var(--oui-radius-sm);background:var(--oui-border);height:12px;animation:1.6s ease-in-out infinite oui-pulse;display:block}@keyframes oui-pulse{50%{opacity:.45}}@keyframes oui-turn{to{transform:rotate(1turn)}}.oui-chip{align-items:center;gap:var(--oui-s1);border-radius:var(--oui-radius-sm);height:20px;font-size:var(--oui-text-xs);letter-spacing:.02em;white-space:nowrap;color:var(--oui-muted);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);padding:0 6px;font-weight:600;display:inline-flex}.oui-chip[data-tone]{color:var(--oui-tone);background:var(--oui-tone-soft);box-shadow:inset 0 0 0 1px var(--oui-tone)}@supports (color:color-mix(in lab, red, red)){.oui-chip[data-tone]{box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 30%, transparent)}}.oui-chip[data-solid]{color:var(--oui-tone-on);background:var(--oui-tone);box-shadow:none}.oui-slot-badge{border-radius:var(--oui-radius);min-width:26px;height:22px;font-size:var(--oui-text-sm);color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-control-border);place-items:center;padding:0 6px;font-weight:700;display:inline-grid}.oui-slot-badge[data-tool]{box-shadow:none;color:var(--oui-on-tool)}.oui-slot-badge[data-tool=\"1\"]{background:var(--oui-tool1)}.oui-slot-badge[data-tool=\"2\"]{background:var(--oui-tool2)}.oui-slot-badge[data-tool=\"3\"]{background:var(--oui-tool3)}.oui-slot-badge[data-tool=\"4\"]{background:var(--oui-tool4)}.oui-glyph{flex:none;display:block;overflow:visible}.oui-glyph[data-glyph=spinner]{animation:2s linear infinite oui-turn}.oui-btn{--oui-btn-bg:var(--oui-primary);--oui-btn-fg:var(--oui-on-primary);--oui-btn-edge:var(--oui-primary);--oui-btn-bg-hover:var(--oui-primary-hover);--oui-btn-edge-hover:var(--oui-primary-hover);--oui-btn-bg-active:var(--oui-btn-bg-hover);font:inherit;white-space:nowrap;color:var(--oui-btn-fg);background:var(--oui-btn-bg);border:1px solid var(--oui-btn-edge);cursor:pointer;-webkit-user-select:none;user-select:none;border-radius:4px;justify-content:center;align-items:center;gap:6px;margin:0;padding:6px 12px;font-size:13px;font-weight:400;line-height:18px;text-decoration:none;transition:background .12s,color .12s,border-color .12s,outline-color .12s,box-shadow .12s;display:inline-flex;position:relative;overflow:hidden}.oui-btn:not(:disabled):hover{background:var(--oui-btn-bg-hover);border-color:var(--oui-btn-edge-hover)}.oui-btn:not(:disabled):active{background:var(--oui-btn-bg-active);border-color:var(--oui-btn-edge-hover)}.oui-btn:disabled{opacity:.45;cursor:not-allowed}.oui-btn-label{font-weight:600}.oui-btn-sm{padding:3px 8px;font-size:12px}.oui-btn-icon-only{gap:0;width:32px;height:32px;padding-inline:0}.oui-btn-icon-only.oui-btn-sm{width:26px;height:26px}.oui-btn-rounded{border-radius:2rem}.oui-btn-rounded.oui-btn-icon-only{border-radius:50%}.oui-btn-fluid{width:100%}.oui-btn-danger{--oui-btn-bg:var(--oui-danger-solid);--oui-btn-fg:var(--oui-on-danger-solid);--oui-btn-edge:var(--oui-danger-solid);--oui-btn-bg-hover:var(--oui-danger-solid-hover);--oui-btn-edge-hover:var(--oui-danger-solid-hover)}.oui-btn-secondary{--oui-btn-bg:var(--oui-control);--oui-btn-fg:var(--oui-text);--oui-btn-edge:var(--oui-control-hover);--oui-btn-bg-hover:var(--oui-control-hover);--oui-btn-edge-hover:var(--oui-button-edge)}.oui-btn-success{--oui-btn-tone:var(--oui-success);--oui-btn-tint:var(--oui-success-bg)}.oui-btn-info,.oui-btn-help,.oui-btn-contrast{--oui-btn-tone:var(--oui-info);--oui-btn-tint:var(--oui-info-bg)}.oui-btn-warn{--oui-btn-tone:var(--oui-warning);--oui-btn-tint:var(--oui-warning-bg)}.oui-btn-success,.oui-btn-info,.oui-btn-help,.oui-btn-contrast,.oui-btn-warn{--oui-btn-bg:var(--oui-btn-tint);--oui-btn-fg:var(--oui-btn-tone);--oui-btn-edge:color-mix(in srgb, var(--oui-btn-tone) 32%, transparent);--oui-btn-bg-hover:var(--oui-btn-tint);--oui-btn-edge-hover:var(--oui-btn-tone)}.oui-btn-outlined{--oui-btn-bg:transparent;--oui-btn-fg:var(--oui-primary-text);--oui-btn-edge:color-mix(in srgb, var(--oui-primary-text) 56%, transparent);--oui-btn-bg-hover:var(--oui-primary-soft);--oui-btn-edge-hover:var(--oui-btn-edge)}.oui-btn-outlined.oui-btn-danger{--oui-btn-fg:var(--oui-danger);--oui-btn-edge:color-mix(in srgb, var(--oui-danger) 56%, transparent);--oui-btn-bg-hover:var(--oui-danger-bg)}.oui-btn-outlined.oui-btn-secondary{--oui-btn-fg:var(--oui-text);--oui-btn-edge:var(--oui-control-border);--oui-btn-bg-hover:var(--oui-raised)}.oui-btn-outlined:is(.oui-btn-success,.oui-btn-info,.oui-btn-help,.oui-btn-contrast,.oui-btn-warn){--oui-btn-fg:var(--oui-btn-tone);--oui-btn-edge:color-mix(in srgb, var(--oui-btn-tone) 56%, transparent);--oui-btn-bg-hover:var(--oui-btn-tint)}.oui-btn-text{--oui-btn-bg:transparent;--oui-btn-fg:var(--oui-primary-text);--oui-btn-edge:transparent;--oui-btn-bg-hover:var(--oui-primary-soft);--oui-btn-edge-hover:transparent}.oui-btn-text.oui-btn-danger{--oui-btn-fg:var(--oui-danger);--oui-btn-bg-hover:var(--oui-danger-bg)}.oui-btn-text.oui-btn-secondary{--oui-btn-fg:var(--oui-text);--oui-btn-bg-hover:var(--oui-control);--oui-btn-bg-active:var(--oui-control-hover)}.oui-btn-text:is(.oui-btn-success,.oui-btn-info,.oui-btn-help,.oui-btn-contrast,.oui-btn-warn){--oui-btn-fg:var(--oui-btn-tone);--oui-btn-bg-hover:var(--oui-btn-tint)}.oui-btn-link{--oui-btn-bg:transparent;--oui-btn-fg:var(--oui-primary);--oui-btn-edge:transparent;--oui-btn-bg-hover:transparent;--oui-btn-edge-hover:transparent}.oui-btn-link:not(:disabled):hover .oui-btn-label{text-decoration:underline}.oui-btn:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-dialog-mask{background:var(--oui-mask);z-index:1101;pointer-events:auto;color:var(--oui-text);animation:oui-fade-in .18s var(--oui-ease);justify-content:center;align-items:center;font-size:13px;line-height:1.4;display:flex;position:fixed;inset:0}.oui-dialog-mask-clear{pointer-events:none;background:0 0;animation:none}.oui-dialog{will-change:transform;pointer-events:auto;max-width:calc(100% - 16px);max-height:90%;color:var(--oui-text);background:var(--oui-surface);border:1px solid var(--oui-border);box-shadow:var(--oui-shadow-overlay);animation:oui-dialog-in .18s var(--oui-ease);border-radius:8px;outline:none;flex-direction:column;display:flex;transform:translate(0)}.oui-dialog-header{overflow-wrap:anywhere;flex:none;justify-content:space-between;align-items:center;max-height:50vh;padding:16px 20px 12px;display:flex;overflow:auto}.oui-dialog-title,.oui-dialog-slot-title{min-width:0}.oui-dialog-title{font-size:15px;font-weight:600}.oui-dialog-header-actions{align-items:center;gap:6.5px;display:flex}.oui-dialog-content{flex:auto;padding:0 20px 20px;overflow:auto}.oui-dialog-footer{flex:none;justify-content:flex-end;gap:8px;padding:0 20px 16px;display:flex}.oui-input,.oui-textarea{font:inherit;color:var(--oui-text);background:var(--oui-surface);border:1px solid var(--oui-control-border);appearance:none;border-radius:4px;margin:0;padding:6px 10px;font-size:13px;font-weight:400;transition:background .12s,color .12s,border-color .12s,outline-color .12s,box-shadow .12s}.oui-input{line-height:1.4}.oui-textarea{line-height:inherit}:is(.oui-input,.oui-textarea).oui-invalid{border-color:var(--oui-danger)}:is(.oui-input,.oui-textarea):enabled:is(:hover,:focus){border-color:var(--oui-primary-mark)}:is(.oui-input,.oui-textarea):enabled:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:1px}:is(.oui-input,.oui-textarea):disabled{opacity:1;color:var(--oui-muted);background:var(--oui-raised)}:is(.oui-input,.oui-textarea)::placeholder{color:var(--oui-muted)}:is(.oui-input,.oui-textarea).oui-invalid::placeholder{color:var(--oui-danger)}:is(.oui-input,.oui-textarea).oui-mono{font-family:inherit;font-size:13px}.oui-input.oui-inputnumber-input,:is(.oui-input,.oui-textarea).oui-num{font-variant-numeric:tabular-nums}:is(.oui-input,.oui-textarea).oui-input-sm{padding:3px 8px;font-size:12px}:is(.oui-input,.oui-textarea).oui-input-fluid{width:100%}.oui-inputnumber{display:inline-flex;position:relative}.oui-inputnumber-input{flex:auto}.oui-inputnumber-fluid{width:100%}.oui-inputnumber-fluid>.oui-inputnumber-input{width:1%}.oui-inputnumber-stacked>.oui-inputnumber-input{padding-right:36px}.oui-inputnumber-buttons{z-index:1;flex-direction:column;width:26px;display:flex;position:absolute;top:1px;bottom:1px;right:1px}.oui-inputnumber-button{color:var(--oui-ramp-400);cursor:pointer;background:0 0;border:0;flex:auto;justify-content:center;align-items:center;margin:0;padding:0;transition:background .12s,color .12s;display:flex;position:relative}.oui-inputnumber-up{border-radius:0 3px 0 0}.oui-inputnumber-down{border-radius:0 0 3px}.oui-inputnumber-button:not(:disabled):hover{background:var(--oui-raised);color:var(--oui-control-border)}.oui-inputnumber-button:disabled{cursor:auto}.oui-message{--oui-msg-fg:var(--oui-info);--oui-msg-bg:var(--oui-info-bg);outline:1px solid color-mix(in srgb, var(--oui-msg-fg) 32%, transparent);background:var(--oui-msg-bg);color:var(--oui-text);border-radius:4px}.oui-message-success{--oui-msg-fg:var(--oui-success);--oui-msg-bg:var(--oui-success-bg)}.oui-message-warn{--oui-msg-fg:var(--oui-warning);--oui-msg-bg:var(--oui-warning-bg)}.oui-message-error{--oui-msg-fg:var(--oui-danger);--oui-msg-bg:var(--oui-danger-bg)}.oui-message-secondary,.oui-message-contrast{--oui-msg-fg:var(--oui-muted);--oui-msg-bg:var(--oui-raised)}.oui-message-content{align-items:center;gap:8px;padding:6px 10px;display:flex}.oui-message-text{min-width:0;font-weight:500}.oui-message-sm{font-size:.875rem}.oui-message-sm .oui-message-content{padding:4.875px 8.125px}.oui-message-close{width:22.8px;height:22.8px;color:inherit;cursor:pointer;transition:background var(--oui-transition);background:0 0;border:0;border-radius:50%;flex:none;justify-content:center;align-items:center;margin-inline-start:auto;padding:0;display:flex}.oui-message-close:hover{background:color-mix(in srgb, var(--oui-msg-fg) 16%, transparent)}.oui-radio{vertical-align:bottom;-webkit-user-select:none;user-select:none;flex:none;width:16px;height:16px;display:inline-flex;position:relative}.oui-radio-input{opacity:0;z-index:1;cursor:pointer;appearance:none;width:100%;height:100%;margin:0;padding:0;position:absolute;inset:0}.oui-radio-box{border:1px solid var(--oui-control-border);background:var(--oui-surface);border-radius:50%;justify-content:center;align-items:center;width:16px;height:16px;transition:background .12s,color .12s,border-color .12s,box-shadow .12s,outline-color .12s;display:flex}.oui-radio-dot{background:0 0;border-radius:50%;width:9.75px;height:9.75px;transition:transform .12s;transform:scale(.1)}.oui-radio[data-checked]>.oui-radio-box{border-color:var(--oui-primary);background:var(--oui-primary)}.oui-radio[data-checked] .oui-radio-dot{background:var(--oui-on-primary);transform:scale(1)}.oui-radio-input:enabled:hover+.oui-radio-box{border-color:var(--oui-primary-mark)}.oui-radio-input:focus-visible+.oui-radio-box{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-radio.oui-invalid>.oui-radio-box{border-color:var(--oui-danger)}.oui-radio.oui-disabled,.oui-radio-input:disabled{cursor:not-allowed}.oui-radio.oui-disabled>.oui-radio-box{border-color:var(--oui-control-border);background:var(--oui-raised)}.oui-radio.oui-disabled[data-checked] .oui-radio-dot{background:var(--oui-muted)}}@layer utilities{.\\@container{container-type:inline-size}.invisible{visibility:hidden}.visible{visibility:visible}.absolute{position:absolute}.fixed{position:fixed}.relative{position:relative}.static{position:static}.sticky{position:sticky}.container{width:100%}@media (width>=40rem){.container{max-width:40rem}}@media (width>=48rem){.container{max-width:48rem}}@media (width>=64rem){.container{max-width:64rem}}@media (width>=80rem){.container{max-width:80rem}}@media (width>=96rem){.container{max-width:96rem}}.\\!hidden{display:none!important}.block{display:block}.contents{display:contents}.flex{display:flex}.grid{display:grid}.hidden{display:none}.inline{display:inline}.table{display:table}.flex-shrink,.shrink{flex-shrink:1}.flex-grow,.grow{flex-grow:1}.border-collapse{border-collapse:collapse}.transform{transform:var(--tw-rotate-x, ) var(--tw-rotate-y, ) var(--tw-rotate-z, ) var(--tw-skew-x, ) var(--tw-skew-y, )}.resize{resize:both}.flex-wrap{flex-wrap:wrap}.rounded{border-radius:.25rem}.border{border-style:var(--tw-border-style);border-width:1px}.text-lg{font-size:var(--oui-text-lg);line-height:var(--tw-leading,var(--text-lg--line-height))}.text-md{font-size:var(--oui-text-md)}.underline{text-decoration-line:underline}.shadow{--tw-shadow:0 1px 3px 0 var(--tw-shadow-color,#0000001a), 0 1px 2px -1px var(--tw-shadow-color,#0000001a);box-shadow:var(--tw-inset-shadow), var(--tw-inset-ring-shadow), var(--tw-ring-offset-shadow), var(--tw-ring-shadow), var(--tw-shadow)}.ring{--tw-ring-shadow:var(--tw-ring-inset, ) 0 0 0 calc(1px + var(--tw-ring-offset-width)) var(--tw-ring-color,currentcolor);box-shadow:var(--tw-inset-shadow), var(--tw-inset-ring-shadow), var(--tw-ring-offset-shadow), var(--tw-ring-shadow), var(--tw-shadow)}.outline{outline-style:var(--tw-outline-style);outline-width:1px}.blur{--tw-blur:blur(8px);filter:var(--tw-blur, ) var(--tw-brightness, ) var(--tw-contrast, ) var(--tw-grayscale, ) var(--tw-hue-rotate, ) var(--tw-invert, ) var(--tw-saturate, ) var(--tw-sepia, ) var(--tw-drop-shadow, )}.\\!filter{filter:var(--tw-blur, ) var(--tw-brightness, ) var(--tw-contrast, ) var(--tw-grayscale, ) var(--tw-hue-rotate, ) var(--tw-invert, ) var(--tw-saturate, ) var(--tw-sepia, ) var(--tw-drop-shadow, )!important}.filter{filter:var(--tw-blur, ) var(--tw-brightness, ) var(--tw-contrast, ) var(--tw-grayscale, ) var(--tw-hue-rotate, ) var(--tw-invert, ) var(--tw-saturate, ) var(--tw-sepia, ) var(--tw-drop-shadow, )}.transition{transition-property:color,background-color,border-color,outline-color,text-decoration-color,fill,stroke,--tw-gradient-from,--tw-gradient-via,--tw-gradient-to,opacity,box-shadow,transform,translate,scale,rotate,filter,-webkit-backdrop-filter,backdrop-filter,display,content-visibility,overlay,pointer-events;transition-timing-function:var(--tw-ease,var(--default-transition-timing-function));transition-duration:var(--tw-duration,var(--default-transition-duration))}.select-all{-webkit-user-select:all;user-select:all}}@font-face{font-family:Manrope;src:url(data:font/woff2;base64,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)format(\"woff2\");font-weight:400 700;font-style:normal;font-display:swap}@property --tw-rotate-x{syntax:\"*\";inherits:false}@property --tw-rotate-y{syntax:\"*\";inherits:false}@property --tw-rotate-z{syntax:\"*\";inherits:false}@property --tw-skew-x{syntax:\"*\";inherits:false}@property --tw-skew-y{syntax:\"*\";inherits:false}@property --tw-border-style{syntax:\"*\";inherits:false;initial-value:solid}@property --tw-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-shadow-color{syntax:\"*\";inherits:false}@property --tw-shadow-alpha{syntax:\"<percentage>\";inherits:false;initial-value:100%}@property --tw-inset-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-inset-shadow-color{syntax:\"*\";inherits:false}@property --tw-inset-shadow-alpha{syntax:\"<percentage>\";inherits:false;initial-value:100%}@property --tw-ring-color{syntax:\"*\";inherits:false}@property --tw-ring-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-inset-ring-color{syntax:\"*\";inherits:false}@property --tw-inset-ring-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-ring-inset{syntax:\"*\";inherits:false}@property --tw-ring-offset-width{syntax:\"<length>\";inherits:false;initial-value:0}@property --tw-ring-offset-color{syntax:\"*\";inherits:false;initial-value:#fff}@property --tw-ring-offset-shadow{syntax:\"*\";inherits:false;initial-value:0 0 #0000}@property --tw-outline-style{syntax:\"*\";inherits:false;initial-value:solid}@property --tw-blur{syntax:\"*\";inherits:false}@property --tw-brightness{syntax:\"*\";inherits:false}@property --tw-contrast{syntax:\"*\";inherits:false}@property --tw-grayscale{syntax:\"*\";inherits:false}@property --tw-hue-rotate{syntax:\"*\";inherits:false}@property --tw-invert{syntax:\"*\";inherits:false}@property --tw-opacity{syntax:\"*\";inherits:false}@property --tw-saturate{syntax:\"*\";inherits:false}@property --tw-sepia{syntax:\"*\";inherits:false}@property --tw-drop-shadow{syntax:\"*\";inherits:false}@property --tw-drop-shadow-color{syntax:\"*\";inherits:false}@property --tw-drop-shadow-alpha{syntax:\"<percentage>\";inherits:false;initial-value:100%}@property --tw-drop-shadow-size{syntax:\"*\";inherits:false}.oui-icon{flex:none;display:block}.oui-icon[data-tone]{color:var(--oui-tone)}.oui-tile{border-radius:var(--oui-radius);color:var(--oui-tone);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);flex:none;place-items:center;display:inline-grid}.oui-appbar{z-index:10;background:var(--oui-surface);box-shadow:0 1px 0 var(--oui-border);position:sticky;top:0;container:oui-appbar/inline-size}.oui-appbar-row{align-items:stretch;gap:0 var(--oui-s4);min-height:44px;padding:0 var(--oui-s4);display:flex}.oui-appbar-id{align-items:center;gap:var(--oui-s2);flex:none;display:flex}.oui-appbar-mark{border-radius:var(--oui-radius-lg);width:26px;height:26px;color:var(--oui-on-solid);background:var(--oui-accent-solid);place-items:center;display:grid}.oui-appbar-mark :is(svg,img){width:17px;height:17px;display:block}.oui-appbar-name{letter-spacing:-.005em;white-space:nowrap;font-size:14px;font-weight:700}.oui-appbar-tabs{flex:none;align-items:stretch;display:flex}.oui-appbar-tab{cursor:pointer;color:var(--oui-muted);white-space:nowrap;transition:color var(--oui-fast);background:0 0;border:0;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex;position:relative}.oui-appbar-tab:hover{color:var(--oui-text)}.orca-ui .oui-appbar-tab:focus-visible{outline-offset:-3px;border-radius:var(--oui-radius)}.oui-appbar-tab[aria-selected=true]{color:var(--oui-text)}.oui-appbar-tab[aria-selected=true]:after{content:\"\";background:var(--oui-accent);border-radius:2px 2px 0 0;height:2px;position:absolute;inset:auto 8px 0}.oui-appbar-count{min-width:18px;font-size:var(--oui-text-xs);text-align:center;color:var(--oui-muted);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);border-radius:9px;padding:0 5px;line-height:18px}.oui-appbar-attention{background:var(--oui-warning);border-radius:50%;flex:none;width:7px;height:7px}.oui-appbar-status{justify-content:flex-end;align-items:center;gap:var(--oui-s2);min-width:0;font-size:var(--oui-text-sm);color:var(--oui-muted);white-space:nowrap;flex:0 auto;display:flex;overflow:hidden}.oui-appbar-status>.oui-status{flex:none}.oui-appbar-status>:not(.oui-status){text-overflow:ellipsis;min-width:0;overflow:hidden}.oui-appbar-actions{align-items:center;gap:var(--oui-s2);flex:none;display:flex}:where(.oui-appbar-row[data-stacked]){flex-wrap:wrap}:where(.oui-appbar-row[data-stacked])>:is(.oui-appbar-id,.oui-appbar-status,.oui-appbar-actions){min-height:40px}:where(.oui-appbar-row[data-stacked])>.oui-appbar-status{flex:999 1 0}:where(.oui-appbar-row[data-stacked]>.oui-appbar-status)>.oui-status{flex:0 auto}:where(.oui-appbar-row[data-crowded])>.oui-appbar-actions{padding-bottom:var(--oui-s2);flex-wrap:wrap;flex:1 0 100%;order:4;justify-content:flex-end}:where(.oui-appbar-row[data-crowded])>.oui-appbar-status>.oui-status{flex:none}:where(.oui-appbar-row[data-stacked])>.oui-appbar-tabs{min-width:0;box-shadow:inset 0 1px 0 var(--oui-border);flex-wrap:wrap;flex:1 0 100%;order:5;margin-inline:-10px}:where(.oui-appbar-row[data-stacked]) .oui-appbar-tab{min-height:36px}.oui-details{text-align:start;min-width:0}.oui-details-summary{border-radius:var(--oui-radius);min-height:24px;font-size:var(--oui-text-sm);color:var(--oui-muted);cursor:pointer;-webkit-user-select:none;user-select:none;align-items:center;gap:4px;padding:0 6px 0 2px;font-weight:600;list-style:none;display:inline-flex}.oui-details-summary::-webkit-details-marker{display:none}.oui-details-summary:hover{color:var(--oui-text)}.oui-details-summary>.oui-icon{transition:transform var(--oui-fast) var(--oui-ease)}.oui-details[open]>.oui-details-summary>.oui-icon{transform:rotate(90deg)}.oui-details-body{justify-items:start;gap:var(--oui-s2);margin-top:var(--oui-s1);display:grid}.oui-details-text{width:100%;max-height:180px;padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-inset);-webkit-user-select:text;user-select:text;overflow:auto}.oui-details-copy{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);font:inherit;font-size:var(--oui-text-sm);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-details-copy:hover{background:var(--oui-raised)}.oui-banner{border-radius:var(--oui-radius-lg);background:var(--oui-tone-soft);min-width:0;max-width:100%;min-height:36px;box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 40%, transparent);flex-wrap:wrap;align-content:center;align-items:flex-start;gap:4px 10px;padding:4px 8px 4px 12px;display:flex}.oui-banner[data-tone=info]{background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border)}.oui-banner-icon{margin-top:4px}.oui-banner-text{flex:150px;min-width:0;padding-block:3px}.oui-banner-text>strong{margin-inline-end:4px;font-weight:700}.oui-banner-actions{flex-wrap:wrap;gap:6px;margin-block:-1px;margin-inline-start:auto;display:flex}.oui-banner-details{flex:1 0 100%}.oui-banner[data-dismissible]{position:relative}.oui-banner[data-dismissible=actions]{padding-inline-end:40px}.oui-banner[data-dismissible=text]>.oui-banner-text:before{content:\"\";float:right;width:30px;height:18px}.oui-banner-close{border-radius:var(--oui-radius);width:28px;height:28px;color:var(--oui-muted);cursor:pointer;background:0 0;border:0;place-items:center;display:inline-grid;position:absolute;top:4px;right:6px}@media (width<=640px){.oui-banner-text{flex-basis:calc(100% - 26px)}.oui-banner-actions{margin-inline-start:26px}}.oui-banner[data-compact]{min-height:32px;padding-block:2px}.oui-banner[data-compact]:not([data-open]) .oui-banner-text{white-space:nowrap;align-items:baseline;min-width:0;padding-block:4px;display:flex}.oui-banner[data-compact]:not([data-open]) .oui-banner-text>strong{text-overflow:ellipsis;flex:0 auto;min-width:0;overflow:hidden}.oui-banner[data-compact]:not([data-open]) .oui-banner-body{text-overflow:ellipsis;flex:1 1 0;min-width:0;overflow:hidden}.oui-banner[data-compact]:not([data-open]) .oui-banner-body :is(p,ol,ul,li){margin:0;padding:0;display:inline}.oui-banner[data-compact]:not([data-open]) .oui-banner-body li+li:before{content:\" · \"}.oui-banner[data-compact][data-open] .oui-banner-body :is(p,ol,ul){margin:var(--oui-s1) 0 0}.oui-banner[data-compact][data-open] .oui-banner-body :is(ol,ul){padding-inline-start:1.25em}.oui-banner[data-compact] .oui-banner-actions{flex-wrap:nowrap}.oui-banner-more{border-radius:var(--oui-radius);min-height:24px;font:inherit;font-size:var(--oui-text-sm);color:var(--oui-text);cursor:pointer;text-underline-offset:2px;background:0 0;border:0;padding:2px 6px;text-decoration:underline}.oui-banner-close:hover{color:var(--oui-text)}.oui-banner-more:hover,.oui-banner-close:hover{background:color-mix(in srgb, var(--oui-tone) 14%, transparent)}.oui-disclosure{min-width:0}.oui-disclosure-summary{cursor:pointer;border-radius:var(--oui-radius);-webkit-user-select:none;user-select:none;list-style:none;display:block}.oui-disclosure-summary::-webkit-details-marker{display:none}.oui-disclosure-head{align-items:center;gap:var(--oui-s2);min-height:32px;padding:0 var(--oui-s2) 0 var(--oui-s1);display:flex}.oui-disclosure-summary:hover{background:var(--oui-raised)}.oui-disclosure-chevron{color:var(--oui-muted);transition:transform var(--oui-fast) var(--oui-ease);flex:none}.oui-disclosure[open]>.oui-disclosure-summary .oui-disclosure-chevron{transform:rotate(90deg)}.oui-disclosure-title{overflow-wrap:anywhere;flex:auto;min-width:0;font-weight:600}.oui-disclosure-meta{flex:none;margin-inline-start:auto}.oui-disclosure-body{padding:var(--oui-s2) 0 var(--oui-s1) calc(var(--oui-s1) + 14px + var(--oui-s2))}.oui-disclosure[data-boxed]{border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border)}.oui-disclosure[data-boxed]>.oui-disclosure-summary{border-radius:var(--oui-radius-lg)}.oui-disclosure[data-boxed]>.oui-disclosure-summary>.oui-disclosure-head{min-height:40px;padding-inline:var(--oui-s3)}.oui-disclosure[data-boxed][open]>.oui-disclosure-summary{box-shadow:inset 0 -1px 0 var(--oui-border)}.oui-disclosure[data-boxed]>.oui-disclosure-body{padding:var(--oui-s3)}@media (prefers-reduced-motion:reduce){.oui-disclosure-chevron{transition:none}}.oui-empty{align-content:center;justify-items:center;gap:var(--oui-s3);padding:var(--oui-s6) var(--oui-s4);text-align:center;min-height:100%;display:grid}.oui-empty-text{gap:2px;max-width:44ch;display:grid}.oui-empty-mark{border-radius:var(--oui-radius);width:34px;height:34px;color:var(--oui-muted);background:var(--oui-raised);place-items:center;display:grid}.oui-empty-image{object-fit:contain;width:144px;height:144px;display:block}.oui-empty[data-compact] .oui-empty-image{width:56px;height:56px}.oui-empty .oui-strong{font-weight:700}.oui-empty-spin{border:2px solid;border-right-color:#0000;border-radius:50%;width:16px;height:16px;animation:.9s linear infinite oui-turn}.oui-empty[data-compact]{text-align:start;padding:var(--oui-s3) var(--oui-s4);justify-content:center;place-items:center start;gap:var(--oui-s3);grid-template-columns:auto minmax(0,auto) auto}.oui-empty>.oui-empty-details{text-align:center;width:100%;max-width:60ch}.oui-empty[data-compact]>.oui-empty-details{text-align:start;grid-column:1/-1}.oui-empty[data-compact] .oui-empty-mark{width:30px;height:30px}.oui-camera{aspect-ratio:var(--oui-camera-w,16) / var(--oui-camera-h,9);background:var(--oui-inset);border-radius:0 0 var(--oui-radius-lg) var(--oui-radius-lg);min-height:120px;display:grid;position:relative;overflow:hidden}.oui-camera-picture{object-fit:cover;width:100%;height:100%;min-height:0;display:block}.oui-camera[data-fit=contain] .oui-camera-picture{object-fit:contain}.oui-camera>.oui-empty{min-height:0}.oui-camera-overlay{inset:auto var(--oui-s2) var(--oui-s2);gap:var(--oui-s1);pointer-events:none;flex-wrap:wrap;display:flex;position:absolute}.oui-camera-overlay>.oui-chip{color:#fff;box-shadow:none;background:#0000009e}@keyframes oui-fade-in{0%{opacity:0}}@keyframes oui-dialog-in{0%{opacity:0;transform:scale(.93)}}.oui-dialog[data-dlg]{width:420px;max-width:calc(100vw - 32px);overflow-y:auto}.oui-confirm-body{gap:var(--oui-s2);overflow-wrap:anywhere;color:var(--oui-text);display:grid}.orca-ui .oui-dialog[data-dlg] .oui-dialog-title{overflow-wrap:anywhere;min-width:0}.orca-ui .oui-dialog[data-dlg] .oui-dialog-footer{flex-wrap:wrap}.orca-ui .oui-dialog-footer .oui-btn[data-dlg]{white-space:normal;overflow-wrap:anywhere}@media (width<=240px),(height<=320px){.oui-dialog[data-dlg]{max-width:calc(100vw - 12px)}.orca-ui .oui-dialog[data-dlg] :is(.oui-dialog-header,.oui-dialog-content,.oui-dialog-footer){padding:var(--oui-s2)}.orca-ui .oui-dialog[data-dlg] .oui-dialog-footer .oui-btn{padding-inline:var(--oui-s1);flex-grow:1}}@media (height<=320px),(width<=128px){.orca-ui .oui-dialog[data-dlg] .oui-dialog-content{flex:none;overflow:visible}}.oui-control-row{align-items:center;gap:var(--oui-s2) var(--oui-s3);grid-template-columns:minmax(84px,1fr) minmax(0,auto) auto;min-height:44px;display:grid}.oui-control-row-label{align-items:center;gap:var(--oui-s2);min-width:0;display:flex}.oui-control-row-value{color:var(--oui-muted);text-align:end}.oui-control-row-control{justify-content:flex-end;align-items:center;gap:var(--oui-s1);display:flex}.oui-controls{gap:var(--oui-s3) var(--oui-s8);grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));align-items:start;display:grid}.oui-controls-group{min-width:0;display:grid}.oui-controls-group>.oui-label{align-items:center;gap:var(--oui-s1);min-height:22px;display:flex}.oui-controls-group>:where(.oui-control-row,.oui-setpoint)+:where(.oui-control-row,.oui-setpoint){border-top:1px solid var(--oui-border)}.oui-menu[role=menu]{z-index:1102;pointer-events:auto;box-sizing:border-box;border-radius:var(--oui-radius);background:var(--oui-raised);min-width:min(176px, var(--oui-menu-width));max-width:var(--oui-menu-width);overscroll-behavior:contain;box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-overlay);padding:4px;position:fixed;top:0;left:0;overflow:auto}.oui-menu[role=menu]>.oui-menu-item{align-items:center;gap:var(--oui-s2);border-radius:var(--oui-radius-sm);width:100%;min-height:30px;font:inherit;color:var(--oui-text);cursor:pointer;text-align:start;white-space:normal;overflow-wrap:anywhere;background:0 0;border:0;padding:4px 8px;display:flex}.oui-menu[role=menu]>.oui-menu-item>.oui-icon{color:var(--oui-muted);flex:none}.oui-menu[role=menu]>.oui-menu-item:hover,.oui-menu[role=menu]>.oui-menu-item:focus-visible{background:var(--oui-control)}.oui-menu[role=menu]>.oui-menu-item:hover>.oui-icon,.oui-menu[role=menu]>.oui-menu-item:focus-visible>.oui-icon{color:var(--oui-text)}.oui-menu[role=menu]>.oui-menu-item:disabled{opacity:.45;cursor:not-allowed}.oui-menu[role=menu]>.oui-menu-item[data-danger],.oui-menu[role=menu]>.oui-menu-item[data-danger]>.oui-icon{color:var(--oui-danger)}.oui-menu[role=menu]>.oui-menu-sep{background:var(--oui-border);border:0;height:1px;margin:4px 2px}.oui-dash-board{gap:var(--oui-s2);min-width:0;display:grid}.oui-dash-bar{align-items:center;gap:var(--oui-s1);min-height:var(--oui-control-sm);flex-wrap:wrap;display:flex}.oui-dash-bar[data-away]{flex-wrap:nowrap;display:inline-flex}.oui-dash-bar[data-away]>.oui-spacer{display:none}.oui-dash-pick{min-width:160px;max-width:260px}.oui-dash-strip{gap:var(--oui-s2);padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border);display:grid}.oui-dash-name{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}.oui-dash-error{color:var(--oui-danger);font-size:var(--oui-text-sm);flex-basis:100%}.oui-dash-cell[data-open]{z-index:4}.oui-dash-pop{z-index:2;gap:var(--oui-s2);width:max-content;min-width:200px;max-width:min(320px,100vw - 32px);padding:var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-overlay);cursor:default;-webkit-user-select:text;user-select:text;display:grid;position:absolute;top:44px}.oui-dash-pop[data-side=end]{right:6px}.oui-dash-pop[data-side=start]{left:6px}.oui-dash-set-row{align-items:center;gap:var(--oui-s2);cursor:pointer;min-height:28px;display:flex}.oui-dash-set-row[data-kind=choice]{gap:var(--oui-s1);cursor:default;display:grid}.oui-dash-set-row[data-kind=choice]>span{font-size:var(--oui-text-sm);color:var(--oui-muted);font-weight:600}.oui-dash-pop-close{justify-self:end}.oui-dash-cat{gap:var(--oui-s1) var(--oui-s3);grid-template-columns:repeat(auto-fill,minmax(min(100%,260px),1fr));display:grid}.oui-dash-cat-item{align-items:center;gap:var(--oui-s2);min-height:36px;display:flex}.oui-dash-cat-text{flex:auto;min-width:0;display:grid}.oui-dash-hint{margin:0}.oui-dash-empty{padding:var(--oui-s6);text-align:center;grid-column:1/-1;margin:0}.oui-dash-grid{grid-template-columns:repeat(12,minmax(0,1fr));grid-auto-rows:minmax(32px,auto);gap:12px;min-width:0;display:grid;position:relative}.oui-dash-cell{min-width:0;position:relative}.oui-dash-grid[data-packed]>.oui-dash-cell{align-self:start}.oui-dash-cell[data-fill]{min-height:0;container:oui-cell/size}.oui-dash-body,.oui-dash-body>.oui-panel{height:100%;min-height:0}.oui-dash-body>.oui-panel>.oui-panel-body{min-height:0;container:oui-widget/inline-size}.oui-dash-cell[data-fill] .oui-dash-body>.oui-panel>.oui-panel-body{overflow:auto;container:oui-widget/size}.oui-dash-grid[data-max] .oui-dash-body>.oui-panel>.oui-panel-body{overflow:auto}.oui-dash-grid[data-narrow]{flex-direction:column;display:flex}.oui-dash-grid[data-narrow]>.oui-dash-cell{container:oui-cell/inline-size}.oui-dash-grid[data-narrow] .oui-dash-body>.oui-panel>.oui-panel-body{overflow:visible;container:oui-widget/inline-size}.oui-dash-grid:not([data-narrow]) [data-fill] .oui-panel-body>.oui-camera{width:min(100%, 100cqh * var(--oui-camera-w,16) / var(--oui-camera-h,9));border-radius:0;min-height:0;margin:0 auto auto}.oui-dash-grid:not([data-narrow]) [data-fill] .oui-panel-body:has(>.oui-camera){background:var(--oui-inset);border-radius:0 0 var(--oui-radius-lg) var(--oui-radius-lg);display:flex}.oui-dash-grid[data-max]{display:block}.oui-dash-board[data-editing] .oui-dash-body>.oui-panel>.oui-panel-head>*{visibility:hidden}.oui-dash-board[data-editing] .oui-dash-grid{background-image:radial-gradient(circle, var(--oui-control-border) 1px, transparent 1.4px);background-position:-6px -6px;background-size:calc(8.33333% + 1px) 44px;min-height:160px}.oui-dash-frame{z-index:1;border-radius:var(--oui-radius-lg);background:color-mix(in srgb, var(--oui-background) 45%, transparent);box-shadow:inset 0 0 0 1px var(--oui-control-border);cursor:grab;touch-action:none;-webkit-user-select:none;user-select:none;position:absolute;inset:0}.oui-dash-frame:hover{box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-dash-frame:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-dash-frame-bar{align-items:center;gap:var(--oui-s1);border-radius:var(--oui-radius);background:var(--oui-raised);max-width:calc(100% - 12px);box-shadow:inset 0 0 0 1px var(--oui-border);padding:2px;display:flex;position:absolute;inset:6px 6px auto auto}.oui-dash-frame-name{text-overflow:ellipsis;white-space:nowrap;flex:0 auto;min-width:0;padding:2px 6px;font-weight:700;overflow:hidden}.oui-dash-frame-name>.oui-num{color:var(--oui-muted);margin-inline-start:var(--oui-s2);font-weight:400}.oui-dash-cell[data-dragged]{z-index:3}.oui-dash-cell[data-dragged] .oui-dash-frame{cursor:grabbing;background:color-mix(in srgb, var(--oui-surface) 60%, transparent);box-shadow:inset 0 0 0 1px var(--oui-primary-mark), var(--oui-shadow-overlay)}.oui-dash-slot{border-radius:var(--oui-radius-lg);background:var(--oui-primary-soft);box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-dash-handle{background:var(--oui-surface);width:10px;height:10px;box-shadow:inset 0 0 0 1px var(--oui-control-border);border-radius:2px;position:absolute}.oui-dash-frame:hover>.oui-dash-handle,.oui-dash-frame:focus-visible>.oui-dash-handle,.oui-dash-cell[data-dragged] .oui-dash-handle{box-shadow:inset 0 0 0 1.5px var(--oui-primary-mark)}.oui-dash-handle[data-handle=n],.oui-dash-handle[data-handle=s]{cursor:ns-resize;width:24px;height:6px;left:calc(50% - 12px)}.oui-dash-handle[data-handle=e],.oui-dash-handle[data-handle=w]{cursor:ew-resize;width:6px;height:24px;top:calc(50% - 12px)}.oui-dash-handle[data-handle=n]{top:0}.oui-dash-handle[data-handle=s]{bottom:0}.oui-dash-handle[data-handle=e]{right:0}.oui-dash-handle[data-handle=w]{left:0}.oui-dash-handle[data-handle=nw]{cursor:nwse-resize;top:0;left:0}.oui-dash-handle[data-handle=se]{cursor:nwse-resize;bottom:0;right:0}.oui-dash-handle[data-handle=ne]{cursor:nesw-resize;top:0;right:0}.oui-dash-handle[data-handle=sw]{cursor:nesw-resize;bottom:0;left:0}@media (prefers-reduced-motion:no-preference){.oui-dash-cell:not([data-dragged]){transition:transform var(--oui-fast) var(--oui-ease)}}@media (forced-colors:active){.oui-dash-frame{border:1px solid canvastext}.oui-dash-handle{background:canvastext}}.oui-job{min-width:0;container:oui-job/inline-size}.oui-job-block{align-items:center;gap:var(--oui-s3) var(--oui-s5);grid-template-columns:minmax(0,1fr);min-width:0;display:grid}.oui-job-block[data-thumb]{grid-template-columns:auto minmax(0,1fr)}.oui-job-block[data-thumb]>:not(.oui-job-thumb,.oui-job-id){grid-column:1/-1}.oui-job-thumb{border-radius:var(--oui-radius);background:var(--oui-inset);width:72px;height:72px;box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-job-thumb>:is(img,svg){object-fit:contain;max-width:100%;max-height:100%;display:block}.oui-job-id{gap:2px;min-width:0;display:grid}.oui-job-status{margin-bottom:2px}.oui-job-name{font-size:var(--oui-text-lg);overflow-wrap:anywhere;-webkit-line-clamp:2;line-clamp:2;-webkit-box-orient:vertical;font-weight:700;line-height:1.3;display:-webkit-box;overflow:hidden}.oui-job-detail{font-size:var(--oui-text-sm);color:var(--oui-muted)}.oui-job-progress{align-items:center;gap:var(--oui-s3);min-width:0;display:flex}.oui-job-figure{min-width:2.4ch;font-size:var(--oui-text-2xl);letter-spacing:-.02em;flex:none;font-weight:700;line-height:1}.oui-job-figure>span{letter-spacing:0;color:var(--oui-muted);margin-inline-start:.08em;font-size:.5em;font-weight:600}.oui-job-bar{background:var(--oui-border);border-radius:4px;flex:1 1 0;min-width:60px;height:8px;overflow:hidden}.oui-job-bar>span{border-radius:inherit;background:var(--oui-primary-mark);height:100%;transition:width .4s linear;display:block}.oui-job-bar[data-indeterminate]>span{width:32%;animation:oui-slide 1.4s var(--oui-ease) infinite}.oui-job-stats{align-items:center;gap:var(--oui-s2) var(--oui-s5);flex-wrap:wrap;display:flex}.oui-job-actions{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}@container oui-job (width>=640px){.oui-job:not([data-compact])>.oui-job-block{grid-template-columns:minmax(0,1fr) fit-content(48%);grid-template-areas:\"id actions\"\"stats actions\"\"progress progress\"}.oui-job:not([data-compact])>.oui-job-block[data-thumb]{grid-template-columns:auto minmax(0,1fr) fit-content(48%);grid-template-areas:\"thumb id actions\"\"thumb stats actions\"\"progress progress progress\"}.oui-job:not([data-compact])>.oui-job-block>.oui-job-thumb{grid-area:thumb;align-self:start}.oui-job:not([data-compact])>.oui-job-block>.oui-job-id{grid-area:id}.oui-job:not([data-compact])>.oui-job-block>.oui-job-stats{grid-area:stats}.oui-job:not([data-compact])>.oui-job-block>.oui-job-progress{grid-area:progress}.oui-job:not([data-compact])>.oui-job-block>.oui-job-actions{grid-area:actions;justify-content:flex-end;align-self:start}}@container oui-job (width>=1100px){.oui-job:not([data-compact])>.oui-job-block{grid-template-columns:minmax(180px,1fr) minmax(220px,1.1fr) auto auto;grid-template-areas:none}.oui-job:not([data-compact])>.oui-job-block[data-thumb]{grid-template-columns:auto minmax(180px,1fr) minmax(220px,1.1fr) auto auto;grid-template-areas:none}.oui-job:not([data-compact])>.oui-job-block>:is(.oui-job-thumb,.oui-job-id,.oui-job-progress,.oui-job-stats,.oui-job-actions){grid-area:auto;align-self:auto}}.oui-job[data-compact] .oui-job-block{gap:var(--oui-s2)}.oui-job[data-compact] .oui-job-name{font-size:var(--oui-text-md);-webkit-line-clamp:1;line-clamp:1}.oui-job[data-compact] .oui-job-figure{font-size:var(--oui-text-xl)}.oui-job[data-compact] .oui-job-thumb{width:44px;height:44px}.oui-job[data-stale] .oui-job-bar>span{background:var(--oui-control-border)}.oui-job[data-stale] .oui-job-figure{color:var(--oui-muted)}@keyframes oui-slide{0%{transform:translate(-100%)}to{transform:translate(320%)}}.oui-kv{gap:6px var(--oui-s4);grid-template-columns:max-content minmax(0,1fr);display:grid}.oui-kv-row{display:contents}.oui-kv dt{color:var(--oui-muted)}.oui-kv dd{overflow-wrap:anywhere;min-width:0}.oui-kv[data-inline]{gap:var(--oui-s3) var(--oui-s6);flex-wrap:wrap;display:flex}.oui-kv[data-inline] .oui-kv-row{gap:2px;display:grid}.oui-kv[data-inline] dt{font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;font-weight:600}.oui-kv[data-inline] dd{font-weight:600}.oui-status{--oui-status:var(--oui-muted);--oui-status-bg:var(--oui-raised);width:fit-content;min-width:0;max-width:100%;height:22px;font-size:var(--oui-text-sm);white-space:nowrap;color:var(--oui-status);background:var(--oui-status-bg);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-status) 32%, transparent);border-radius:11px;align-items:center;gap:5px;padding:0 9px 0 7px;font-weight:650;line-height:1;display:inline-flex}.oui-status[data-variant=plain]{height:auto;box-shadow:none;background:0 0;border-radius:0;padding:0;line-height:1.3}.oui-status[data-state=ok]{--oui-status:var(--oui-success);--oui-status-bg:var(--oui-success-bg)}.oui-status:is([data-state=busy],[data-state=pending]){--oui-status:var(--oui-info);--oui-status-bg:var(--oui-info-bg)}.oui-status:is([data-state=warn],[data-state=stale]){--oui-status:var(--oui-warning);--oui-status-bg:var(--oui-warning-bg)}.oui-status[data-state=error]{--oui-status:var(--oui-danger);--oui-status-bg:var(--oui-danger-bg)}.oui-status-label{text-overflow:ellipsis;overflow:hidden}.oui-status-dot{background:currentColor;border-radius:50%;flex:none;width:8px;height:8px}.oui-status[data-state=idle] .oui-status-dot{background:0 0;box-shadow:inset 0 0 0 1.5px}.oui-status[data-state=connecting] .oui-status-dot{background:0 0;border:1.5px solid;border-right-color:#0000;width:10px;height:10px;animation:.9s linear infinite oui-turn}.oui-status[data-state=busy] .oui-status-dot{position:relative}.oui-status[data-state=busy] .oui-status-dot:after{content:\"\";opacity:0;pointer-events:none;animation:oui-halo 2s var(--oui-ease) infinite;background:currentColor;border-radius:50%;position:absolute;inset:0}@keyframes oui-halo{0%{opacity:.5;transform:scale(1)}70%,to{opacity:0;transform:scale(2.25)}}@media (prefers-reduced-motion:reduce){.oui-status[data-state=busy] .oui-status-dot:after{animation:none}}.oui-fleet{gap:var(--oui-s3);grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));margin:0;padding:0;list-style:none;display:grid}.oui-fleet-card{align-content:start;gap:var(--oui-s3);min-width:0;padding:var(--oui-s3);background:var(--oui-surface);border:1px solid var(--oui-border);border-radius:var(--oui-radius-lg);display:grid}.oui-fleet-card[data-active]{border-color:var(--oui-primary-mark);box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-fleet-head{align-items:center;gap:var(--oui-s2);min-width:0;display:flex}.oui-fleet-id{flex:auto;min-width:0;display:grid}.oui-fleet-head>.oui-status{flex:none}.oui-fleet-pic{cursor:pointer;border-radius:var(--oui-radius);overflow:hidden}.oui-fleet-pic>.oui-camera{border-radius:var(--oui-radius)}.oui-fleet-foot{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-height:26px;display:flex}.oui-fleet-foot>.oui-status{flex:none}.oui-fleet-actions{justify-content:flex-end;gap:var(--oui-s2);flex-wrap:wrap;margin-inline-start:auto;display:flex}.oui-fleet-summary{gap:var(--oui-s2);margin:0 0 var(--oui-s3);flex-wrap:wrap;padding:0;list-style:none;display:flex}.oui-fleet-summary .oui-num{font-weight:700}.oui-fleet[data-dense]{gap:var(--oui-s2);grid-template-columns:repeat(auto-fill,minmax(min(100%,210px),1fr))}.oui-fleet[data-dense] .oui-fleet-card{gap:var(--oui-s2);padding:var(--oui-s2)}.oui-fleet[data-dense] .oui-kv[data-inline]{gap:var(--oui-s1) var(--oui-s4)}.oui-fleet[data-dense] .oui-camera{min-height:0}.oui-thumb{border-radius:var(--oui-radius-sm);color:var(--oui-muted);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);vertical-align:middle;flex:none;justify-content:center;align-items:center;display:inline-flex;overflow:hidden}.oui-thumb>img{object-fit:contain;flex:none;display:block}.oui-files{min-width:0;height:var(--oui-files-height,auto);min-height:min(360px, var(--oui-files-height,360px));padding-block-end:var(--oui-files-room,0px);container:oui-files/inline-size}.oui-files-grid{height:100%;min-height:inherit;background:var(--oui-surface);border-radius:var(--oui-radius-lg);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);grid-template-columns:232px minmax(0,1fr) 300px;display:grid;position:relative;overflow:hidden}.oui-files-grid[data-flat]{grid-template-columns:minmax(0,1fr) 300px}.oui-files-listfoot{padding:var(--oui-s2) var(--oui-s3);border-top:1px solid var(--oui-border)}.oui-files-rail{border-inline-end:1px solid var(--oui-border);background:var(--oui-raised);flex-direction:column;min-width:0;min-height:0;display:flex}.oui-files-railhead{padding:var(--oui-s3) var(--oui-s3) var(--oui-s1)}.oui-files-tree{min-height:0;padding:0 var(--oui-s1) var(--oui-s2);flex:auto;overflow-y:auto}.oui-files-folder{min-height:30px;border-radius:var(--oui-radius);cursor:pointer;color:var(--oui-text);align-items:center;gap:6px;padding-inline-end:var(--oui-s2);display:flex}.oui-files-folder:hover{background:var(--oui-control)}.oui-files-folder[aria-selected=true]{background:var(--oui-control);box-shadow:inset 2px 0 0 var(--oui-primary-mark);font-weight:650}.orca-ui .oui-files-folder:focus-visible{outline-offset:-2px}.oui-files-grid[data-dragging] .oui-files-folder[data-refused]{opacity:.45;background:0 0}.oui-files-grid[data-dragging] .oui-files-folder[data-drop]{background:var(--oui-primary-soft);box-shadow:inset 0 0 0 2px var(--oui-primary-mark)}html[data-oui-drag],html[data-oui-drag] *{-webkit-user-select:none;user-select:none;cursor:grabbing!important}html[data-oui-drag=refused],html[data-oui-drag=refused] *{cursor:not-allowed!important}.oui-files-twisty{width:18px;height:22px;color:var(--oui-muted);border-radius:var(--oui-radius-sm);flex:none;place-items:center;display:grid}.oui-files-twisty[data-branch]:hover{color:var(--oui-text);background:var(--oui-control-hover)}.oui-files-foldername{flex:1 1 0}.oui-files-newfolder{align-items:flex-start;gap:6px;padding-block:3px;padding-inline-end:var(--oui-s2);display:flex}.oui-files-newfolder>.oui-icon,.oui-files-newfolder>svg{margin-top:6px}.oui-files-newname{flex:1 1 0;gap:2px;min-width:0;display:grid}.oui-files-newname>input{width:100%;min-width:0}.oui-files-nameerror{font-size:var(--oui-text-xs);color:var(--oui-danger)}.oui-files-newname>.oui-files-nameerror{white-space:normal}.oui-files-hit{color:inherit;text-decoration:underline;-webkit-text-decoration-color:var(--oui-primary-mark);text-decoration-color:var(--oui-primary-mark);text-underline-offset:2px;background:0 0;padding:0;font-weight:800}.oui-files-views{border-radius:var(--oui-radius);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);margin-inline-start:auto;padding:2px;display:inline-flex}.oui-files-view{border-radius:var(--oui-radius-sm);width:28px;height:24px;color:var(--oui-muted);cursor:pointer;background:0 0;border:0;place-items:center;display:grid}.oui-files-view:hover{color:var(--oui-text)}.oui-files-view[aria-pressed=true]{color:var(--oui-text);background:var(--oui-control);box-shadow:inset 0 0 0 1px var(--oui-control-border)}.oui-files-cards{gap:var(--oui-s2);padding:var(--oui-s3);grid-template-columns:repeat(auto-fill,minmax(min(128px,100%),1fr));display:grid}.oui-files-card{border-radius:var(--oui-radius);grid-template-rows:auto auto;gap:6px;min-width:0;padding:6px;display:grid}.oui-files-cardpic{aspect-ratio:4/3;border-radius:var(--oui-radius-sm);color:var(--oui-muted);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-files-cardpic>img{object-fit:contain;-webkit-user-drag:none;width:100%;height:100%;display:block}@media (height<=420px){.oui-files-cardpic{width:100%;max-height:max(40px,25vh)}}.oui-files-cardtext{gap:2px;min-width:0;display:grid}.oui-files-cardname{overflow-wrap:break-word;word-break:normal;-webkit-line-clamp:2;-webkit-box-orient:vertical;font-weight:600;display:-webkit-box;overflow:hidden}.oui-files-card.oui-files-skeleton>.oui-skeleton:last-child{height:12px}.oui-files-moveto{width:100%}.oui-files-railfoot{padding:var(--oui-s3);border-top:1px solid var(--oui-border)}.oui-files-list{flex-direction:column;min-width:0;min-height:0;display:flex}.oui-files-toolbar,.oui-files-bar,.oui-files-listfoot{flex:none}.orca-ui .oui-files-list:focus-visible{outline-offset:-2px}.oui-files-toolbar{align-items:center;gap:var(--oui-s2) var(--oui-s3);min-height:48px;padding:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;display:flex}.oui-files-path{flex-wrap:wrap;flex:0 auto;align-items:center;gap:2px;min-width:0;margin:0;padding:0;list-style:none;display:flex}.oui-files-path>li{align-items:center;gap:2px;min-width:0;display:inline-flex}.oui-files-path strong{padding:0 4px;font-weight:700}.oui-files-crumb{border-radius:var(--oui-radius-sm);color:var(--oui-muted);cursor:pointer;background:0 0;border:0;padding:2px 4px}.oui-files-crumb:hover{color:var(--oui-text);background:var(--oui-control)}.oui-files-tools{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;margin-inline-start:auto;display:flex}.oui-files-tools>[role=group]{flex-wrap:wrap;max-width:100%}.oui-files-grid[data-flat] .oui-files-tools{flex:auto;margin-inline-start:0}.oui-files-folderactions{align-items:center;gap:var(--oui-s1);display:flex}.oui-files-bar{align-items:center;gap:var(--oui-s2);min-height:40px;padding:4px var(--oui-s3);background:var(--oui-raised);border-block:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-files-move{min-width:150px}.oui-files-scroll{min-height:0;flex:auto;padding-block-end:var(--oui-files-pane-room,0px);overflow:auto}.oui-files-table{border-collapse:collapse;table-layout:fixed;width:100%}.oui-files-table th{z-index:1;height:30px;padding:0 var(--oui-s3);text-align:start;background:var(--oui-surface);box-shadow:inset 0 -1px 0 var(--oui-border);position:sticky;top:0}.oui-files-table .oui-files-row{scroll-margin-block-start:30px}.oui-files-table th.oui-files-col-size{width:96px}.oui-files-table th.oui-files-col-modified{width:168px}.oui-files-table th.oui-files-extra{letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);white-space:nowrap;text-overflow:ellipsis;overflow:hidden}@container oui-files (width<=1100px){.oui-files-table .oui-files-extra{display:none}}@container oui-files (width>=880px){.oui-files-grid[data-flat] .oui-files-table .oui-files-extra{display:table-cell}}.oui-files-scroll[data-blank]>:is(.oui-files-table,.oui-files-cards){display:none}.oui-files-table th.oui-num,.oui-files-table td.oui-num{text-align:end}.oui-files-sort{cursor:pointer;font-size:var(--oui-text-xs);letter-spacing:.05em;text-transform:uppercase;color:var(--oui-muted);background:0 0;border:0;align-items:center;gap:2px;padding:0;font-weight:600;display:inline-flex}.oui-files-sort:hover{color:var(--oui-text)}.oui-files-table td{height:44px;padding:0 var(--oui-s3);border-bottom:1px solid var(--oui-border);white-space:nowrap;text-overflow:ellipsis;overflow:hidden}.oui-files-table :is(th,td).oui-files-check{width:36px;padding:0 0 0 var(--oui-s3);overflow:visible}.oui-files-check>input{cursor:pointer;width:16px;height:16px;margin:0;display:block}.oui-files-row{cursor:default;-webkit-user-select:none;user-select:none;-webkit-user-drag:none}.oui-files-row img{-webkit-user-drag:none}.oui-files-row:hover{background:var(--oui-raised)}.oui-files-row:is([aria-selected=true],[aria-current]){background:var(--oui-primary-soft)}.oui-files-row[data-dragged],.oui-files-folder[data-dragged]{opacity:.5}.orca-ui .oui-files-row:focus-visible{outline-offset:-2px}.oui-files-name{align-items:center;gap:var(--oui-s2);min-width:0;display:flex}.oui-files-name>.oui-truncate{font-weight:600}.oui-files-skeleton td{height:44px;padding:0 var(--oui-s3);border-bottom:1px solid var(--oui-border)}.oui-files-detail{align-content:start;gap:var(--oui-s3);min-width:0;min-height:0;padding:var(--oui-s3);border-inline-start:1px solid var(--oui-border);grid-auto-rows:max-content;display:grid;overflow-y:auto}.oui-files-preview{aspect-ratio:16/10;border-radius:var(--oui-radius);background:var(--oui-inset);box-shadow:inset 0 0 0 1px var(--oui-border);place-items:center;display:grid;overflow:hidden}.oui-files-preview>img{object-fit:contain;width:100%;height:100%;display:block}.oui-files-detailhead{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.orca-ui .oui-files-detailname{min-width:0;font-size:var(--oui-text-lg);overflow-wrap:anywhere;font-weight:700}.oui-files-detailactions{gap:var(--oui-s2);padding-top:var(--oui-s1);flex-wrap:wrap;display:flex}.oui-files-detailactions button{scroll-margin-block:var(--oui-s2)}.oui-files-names{gap:2px;min-width:0;margin:0;padding:0;list-style:none;display:grid}.oui-files-names>.oui-mono{white-space:pre-wrap;overflow-wrap:anywhere}.oui-files-ghost{z-index:1000;align-items:center;gap:var(--oui-s2);pointer-events:none;opacity:.88;max-width:280px;color:var(--oui-text);background:var(--oui-raised);border-radius:var(--oui-radius);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-overlay);will-change:transform;padding:4px 10px 4px 4px;font-weight:600;display:flex;position:fixed;top:0;left:0}.oui-files-ghostcount{min-width:18px;height:18px;font-size:var(--oui-text-xs);text-align:center;color:var(--oui-on-primary);background:var(--oui-primary);border-radius:9px;padding:0 5px;font-weight:700;line-height:18px;position:absolute;top:-7px;left:26px}@container oui-files (width<=980px){.oui-files-grid{grid-template-rows:minmax(0,1fr) fit-content(40%);grid-template-columns:208px minmax(0,1fr)}.oui-files-grid[data-flat]{grid-template-columns:minmax(0,1fr)}.oui-files-detail{border-inline-start:0;border-top:1px solid var(--oui-border);grid-column:1/-1;grid-template-columns:160px minmax(0,1fr)}.oui-files-detail>.oui-files-preview{grid-row:span 3}.oui-files-detail>.oui-empty{padding-block:var(--oui-s3);grid-column:1/-1}.oui-files-detailactions{bottom:calc(-1 * var(--oui-s3));z-index:1;margin-inline:calc(-1 * var(--oui-s3));padding:var(--oui-s2) var(--oui-s3);background:var(--oui-surface);box-shadow:0 -1px 0 var(--oui-border);grid-column:1/-1;position:sticky}}@container oui-files (width<=620px){.oui-files-grid{grid-template-rows:fit-content(26%) minmax(0,1fr) fit-content(30%);grid-template-columns:minmax(0,1fr)}.oui-files-grid[data-flat]{grid-template-rows:minmax(0,1fr) fit-content(40%)}.oui-files-rail{border-inline-end:0;border-bottom:1px solid var(--oui-border)}.oui-files-table .oui-files-col-modified{display:none}.oui-files-detail{grid-template-columns:96px minmax(0,1fr)}}@container oui-files (width<=200px){.oui-files-toolbar,.oui-files-bar{padding-inline:6px}.orca-ui :is(.oui-files-tools,.oui-files-bar) .oui-btn{white-space:normal;overflow-wrap:anywhere;padding-inline:3px}.oui-files-table :is(th,td){padding-inline:2px}.oui-files-table :is(th,td).oui-files-check{width:22px;padding-inline-start:3px}.oui-files-table th.oui-files-col-size{width:min(44%,60px)}.oui-files-sort{overflow-wrap:anywhere;max-width:100%}.oui-files-name{grid-template-columns:minmax(0,1fr);gap:0;display:grid}.oui-files-name>.oui-thumb,.oui-files-name>.oui-thumb img{max-width:18px;max-height:18px}}.oui-files[data-grow] .oui-files-grid{grid-template-rows:none}.oui-files[data-grow] .oui-files-tree{overflow-y:visible}.oui-formrow{align-items:center;gap:var(--oui-s1) var(--oui-s4);min-height:48px;padding:var(--oui-s2) var(--oui-s4);grid-template-columns:minmax(140px,2fr) minmax(0,3fr);display:grid}.oui-formrow-label{gap:1px;min-width:0;display:grid}.oui-formrow-label>:first-child{font-weight:600}.oui-formrow-control{justify-content:flex-start;align-items:center;gap:var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-formrow-control>:where(.oui-input,.oui-password){flex:160px;min-width:0;max-width:100%}.oui-formrow-control>:where(.oui-inputnumber){flex:0 220px;min-width:0;max-width:100%}.oui-formrow-control>:where(.oui-select){flex:220px;min-width:0;max-width:min(100%,340px)}.oui-formrow-control>:where(.oui-select-fluid,.oui-inputnumber-fluid){flex:160px;max-width:100%}.oui-formrow-error{font-size:var(--oui-text-sm);color:var(--oui-danger);flex:1 0 100%}.oui-formrow[data-end] .oui-formrow-control{justify-content:flex-end}.oui-formrow[data-end] .oui-formrow-error{text-align:end}.oui-formrow[data-stacked]{grid-template-columns:minmax(0,1fr)}.oui-formrow[data-stacked] .oui-formrow-control{justify-content:flex-start}@container oui-form (width<=420px){.oui-formrow{grid-template-columns:minmax(0,1fr)}.oui-formrow:is([data-end],:not([data-end])) .oui-formrow-control{justify-content:flex-start}.oui-formrow:is([data-end],:not([data-end])) .oui-formrow-error{text-align:start}}.oui-hint{flex:none;display:inline-flex;position:relative}.oui-hint-btn{width:22px;height:22px;color:var(--oui-muted);cursor:help;background:0 0;border:0;border-radius:50%;place-items:center;padding:0;display:inline-grid}.oui-hint-btn:hover,.oui-hint-btn[aria-expanded=true]{color:var(--oui-text);background:var(--oui-control)}.oui-hint-bubble{z-index:20;width:max-content;max-width:min(300px,100vw - 16px);padding:var(--oui-s2) 10px;border-radius:var(--oui-radius-lg);font-size:var(--oui-text-sm);text-align:start;white-space:normal;color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-control-border), var(--oui-shadow-overlay);font-weight:400;line-height:1.45;position:absolute;top:calc(100% + 4px);left:-8px}.oui-panel{background:var(--oui-surface);border-radius:var(--oui-radius-lg);min-width:0;box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);flex-direction:column;display:flex}.oui-panel[data-fill]{height:100%;min-height:0}.oui-panel-head{align-items:center;gap:var(--oui-s1) var(--oui-s2);min-height:40px;padding:4px var(--oui-s2) 4px var(--oui-s3);border-bottom:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-panel-title{overflow-wrap:anywhere;flex:none;max-width:100%;font-weight:700}.oui-panel-icon+.oui-panel-title{max-width:calc(100% - 16px - var(--oui-s2))}.oui-panel-meta{text-overflow:ellipsis;white-space:nowrap;flex:1 1 0;min-width:0;overflow:hidden}.oui-panel-meta:has(>.oui-status){flex:0 auto}.oui-panel-actions{justify-content:flex-end;align-items:center;gap:var(--oui-s1);flex-wrap:wrap;min-width:0;max-width:100%;margin-inline-start:auto;display:flex}.oui-panel-head>:last-child:not(.oui-panel-actions){margin-inline-end:var(--oui-s1)}.oui-panel-body{min-width:0;padding:var(--oui-s3);flex:auto}.oui-panel[data-flush]>.oui-panel-body{padding:0}.oui-panel[data-fill]>.oui-panel-body{min-height:0;overflow:auto}.oui-panel-foot{align-items:center;gap:var(--oui-s2);padding:var(--oui-s2) var(--oui-s3);border-top:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-formsection{container:oui-form/inline-size}.orca-ui .oui-formsection:focus{outline:none}.oui-formsection-desc{padding:var(--oui-s3) var(--oui-s4) 0;max-width:72ch}.oui-formsection-rows>*+*{border-top:1px solid var(--oui-border)}.oui-list{margin:0;padding:0;list-style:none}.oui-listrow{align-items:stretch;gap:var(--oui-s2);min-height:52px;border-bottom:1px solid var(--oui-border);padding-inline-end:var(--oui-s2);display:flex}.oui-list>.oui-listrow:last-child{border-bottom:0}.oui-listrow-main{align-items:center;gap:var(--oui-s3);min-width:0;padding:var(--oui-s2) 0 var(--oui-s2) var(--oui-s4);flex:1 1 0;display:flex}.orca-ui .oui-listrow-pick{appearance:none;font:inherit;color:inherit;text-align:start;cursor:pointer;background:0 0;border:0}.orca-ui .oui-listrow-pick:focus-visible{outline-offset:-2px}.oui-listrow-pick:hover{background:var(--oui-raised)}.oui-listrow[data-selected]{background:var(--oui-primary-soft);box-shadow:inset 3px 0 0 var(--oui-primary-mark)}.oui-listrow[data-selected] .oui-listrow-pick:hover{background:0 0}.oui-listrow-actions{align-items:center;gap:var(--oui-s1);flex:none;display:flex}.oui-level{background:var(--oui-border);border-radius:3px;min-width:32px;height:6px;display:block;overflow:hidden}.oui-level>span{background:var(--oui-success);border-radius:3px;min-width:3px;height:100%;display:block}.oui-level[data-tone=low]>span{background:var(--oui-warning)}.oui-level[data-tone=critical]>span{background:var(--oui-danger)}.oui-level[data-unknown]{background:repeating-linear-gradient(135deg, var(--oui-border) 0 3px, transparent 3px 6px)}.oui-level[data-unknown]>span{display:none}.oui-pagehead{align-items:center;gap:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;min-width:0;min-height:32px;display:flex}.oui-pagehead-lead{flex:none;align-items:center;display:flex}.oui-pagehead-id{align-items:baseline;gap:0 var(--oui-s3);flex-wrap:wrap;flex:200px;min-width:0;display:flex}.orca-ui .oui-pagehead-title{font-size:var(--oui-text-lg);letter-spacing:-.005em;font-weight:700}.oui-pagehead-meta{min-width:0}.oui-pagehead-actions{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;margin-inline-start:auto;display:flex}.oui-printers{padding:var(--oui-s2) var(--oui-s4) 0;flex:1 0 100%;margin:0;list-style:none;display:grid}.oui-formrow .oui-printers{padding:0}.oui-printer{align-items:center;gap:var(--oui-s2);border-bottom:1px solid var(--oui-border);min-height:48px;display:flex}.oui-printer:last-child{border-bottom:0}.oui-printer[data-editing]{padding-block:var(--oui-s2);display:block}.oui-printer-edit .oui-formrow{padding-inline:0}.oui-printer-editactions{justify-content:flex-end;gap:var(--oui-s2);padding-top:var(--oui-s1);flex-wrap:wrap;display:flex}.oui-printer>.oui-input{flex:140px;min-width:0}.oui-printer-id{flex:auto;min-width:0;display:grid}.oui-printer>:not(.oui-printer-id,.oui-input){flex:none}.oui-printer>[data-test=printer-use],.oui-printer>[data-test=printer-active]{justify-content:center;min-width:72px}@supports (grid-template-columns:subgrid){.oui-printers{column-gap:var(--oui-s2);grid-template-columns:minmax(0,1fr) repeat(3,auto)}.oui-printer{grid-column:1/-1;grid-template-columns:subgrid;display:grid}.oui-printer>.oui-input{grid-column:1/-1}.oui-printer>[data-test=printer-use],.oui-printer>[data-test=printer-active]{justify-self:stretch;width:auto}}.oui-printer-select{width:clamp(132px,30vw,200px)}.oui-printer-select .oui-select-label{min-width:0}.oui-printer-select-value{text-overflow:ellipsis;white-space:nowrap;min-width:0;display:block;overflow:hidden}.oui-printer-select-detail{color:var(--oui-muted)}.oui-printer-option{min-width:0;line-height:1.3;display:grid}.oui-printer-select-spin{border:2px solid;border-right-color:#0000;border-radius:50%;width:12px;height:12px;animation:.9s linear infinite oui-turn}.oui-match{align-content:start;gap:var(--oui-s2);flex:100%;min-width:0;display:grid}.oui-match-head{align-items:center;gap:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;display:flex}.oui-match-name{overflow-wrap:anywhere;flex:160px;align-items:center;gap:6px;min-width:0;font-weight:650;display:flex}.oui-match-name[data-none]{color:var(--oui-muted);font-weight:500}.oui-match-unsure{color:var(--oui-warning);cursor:help;flex:none;place-items:center;display:inline-grid}.oui-match-change{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);font:inherit;color:var(--oui-text);background:var(--oui-surface);cursor:pointer;flex:none;align-items:center;gap:6px;margin-inline-start:auto;padding:0 10px;font-weight:600;display:inline-flex}.oui-match-chevron{transition:transform .15s var(--oui-ease);flex:none}.oui-match[data-open] .oui-match-chevron{transform:rotate(180deg)}.oui-match-trigger{background:0 0;border-color:#0000;justify-self:start;min-width:0;max-width:100%;margin-inline:-6px 0;padding:0 6px;font-weight:650}.oui-match-trigger>[data-none]{color:var(--oui-muted);font-weight:500}.oui-match-trigger>.oui-match-chevron{color:var(--oui-muted)}.oui-match-change:hover:not(:disabled){background:var(--oui-raised)}.oui-match-change:disabled{opacity:.55;cursor:not-allowed}.oui-match-list{border-radius:var(--oui-radius);background:var(--oui-inset);gap:2px;margin:0;padding:4px;list-style:none;display:grid}.oui-match-option{border-radius:var(--oui-radius-sm);width:100%;font:inherit;color:var(--oui-text);cursor:pointer;text-align:start;background:0 0;border:0;gap:2px;padding:6px 8px;display:grid}.oui-match-option:hover:not(:disabled),.oui-match-option:focus-visible{background:var(--oui-control)}.oui-match-option[aria-current]{background:var(--oui-primary-soft)}.oui-match-option:disabled{opacity:.55;cursor:not-allowed}.oui-match-option-name{align-items:center;gap:6px;min-width:0;font-weight:600;display:flex}.oui-match-option-name>.oui-icon{color:var(--oui-primary-mark);flex:none}.oui-readout{align-content:start;gap:2px;min-width:0;display:grid}.oui-readout[data-icon]{column-gap:var(--oui-s2);grid-template-columns:auto minmax(0,1fr)}.oui-readout-icon{grid-row:1/span 2;align-self:center}.oui-readout[data-icon]>.oui-readout-sub{grid-column:2}.oui-readout-value[data-tone]{color:var(--oui-tone)}.oui-readout-value{font-size:var(--oui-text-xl);letter-spacing:-.01em;overflow-wrap:anywhere;font-weight:700;line-height:1.15}.oui-readout-value[data-unit]{white-space:nowrap;overflow-wrap:normal}.oui-readout[data-size=sm] .oui-readout-value{font-size:var(--oui-text-lg);letter-spacing:0;line-height:1.3}.oui-readout[data-size=lg] .oui-readout-value{font-size:var(--oui-text-2xl);letter-spacing:-.015em}.oui-readout[data-size=hero]{gap:6px}.oui-readout[data-size=hero] .oui-readout-value{font-size:var(--oui-text-3xl);letter-spacing:-.02em;line-height:1.05}.oui-readout-unit{letter-spacing:0;color:var(--oui-muted);margin-inline-start:.18em;font-size:.6em;font-weight:600}.oui-readout-value[data-tone] .oui-readout-unit{color:inherit}.oui-readout[data-size=hero] .oui-readout-value{font-weight:700}.oui-readout[data-size=sm] .oui-readout-unit{font-size:.8em}.oui-readout[data-incomplete] .oui-readout-value{color:var(--oui-muted);text-underline-offset:.16em;padding-bottom:.12em;-webkit-text-decoration:underline dashed;text-decoration:underline dashed;text-decoration-thickness:1px}.oui-readout[data-stale] .oui-readout-value{color:var(--oui-muted)}.oui-req{align-items:flex-start;gap:var(--oui-s2) var(--oui-s4);padding:var(--oui-s3) var(--oui-s4);flex-wrap:wrap;display:flex;container:oui-req/inline-size}.oui-req-id{flex:240px;gap:2px;min-width:0;display:grid}.oui-req-name{font-weight:650}.oui-req-detail{overflow-wrap:anywhere}.oui-req-install{align-items:center;gap:2px var(--oui-s2);flex-wrap:wrap;margin-top:2px;display:flex}.oui-req-link{font:inherit;color:var(--oui-primary-text);text-align:start;overflow-wrap:anywhere;cursor:pointer;background:0 0;border:0;align-items:center;gap:4px;padding:0;font-weight:600;display:inline-flex}.oui-req-link:hover{text-decoration:underline}.oui-req-url{font-family:var(--oui-mono);overflow-wrap:anywhere;-webkit-user-select:all;user-select:all}.oui-req-side{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;flex:none;margin-inline-start:auto;display:flex}.oui-req-check{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-req-check:hover:not(:disabled){background:var(--oui-raised)}.oui-req-check:disabled{opacity:.55;cursor:not-allowed}.oui-reqs-rows>*+*{border-top:1px solid var(--oui-border)}.oui-reqs-foot{padding:var(--oui-s2) var(--oui-s4) var(--oui-s3);border-top:1px solid var(--oui-border);justify-content:flex-end;display:flex}.oui-companions{display:grid}.oui-companion{align-items:flex-start;gap:var(--oui-s2) var(--oui-s4);padding:var(--oui-s3) var(--oui-s4);border-top:1px solid var(--oui-border);flex-wrap:wrap;display:flex}.oui-companion:first-child{border-top:0}.oui-companion-id{flex:220px;gap:2px;min-width:0;display:grid}.oui-companion-name{font-weight:650}.oui-companion-version{margin-inline-start:.5em;font-weight:400}.oui-companion-side{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;flex:none;margin-inline-start:auto;display:flex}.oui-companion-link{font:inherit;color:var(--oui-primary-text);cursor:pointer;background:0 0;border:0;align-items:center;gap:4px;padding:0;font-weight:600;display:inline-flex}.oui-companion-link:hover{text-decoration:underline}.oui-companion-url{font-family:var(--oui-mono);overflow-wrap:anywhere;-webkit-user-select:all;user-select:all}.oui-companion-btn{height:var(--oui-control-sm);border:1px solid var(--oui-control-border);border-radius:var(--oui-radius);color:var(--oui-text);background:var(--oui-surface);cursor:pointer;align-items:center;gap:6px;padding:0 10px;font-weight:600;display:inline-flex}.oui-companion-btn:hover:not(:disabled){background:var(--oui-raised)}.oui-companion-btn:disabled{opacity:.55;cursor:not-allowed}.oui-companions-check{margin:var(--oui-s2) var(--oui-s4) var(--oui-s3);justify-self:end}.oui-savebar-state{flex:none;display:inline-flex}.oui-savebar-state:empty{width:0;margin-inline-end:calc(-1 * var(--oui-s3))}.oui-saved{gap:var(--oui-s2);min-width:0;padding:var(--oui-s3);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel);display:grid;container:oui-saved/inline-size}.oui-saved-head{align-items:baseline;gap:0 var(--oui-s3);flex-wrap:wrap;min-width:0;display:flex}.oui-saved-title{overflow-wrap:anywhere;flex:auto;min-width:0;font-weight:650}.oui-saved-meta{flex:none}.oui-saved-actions{align-items:center;gap:var(--oui-s1) var(--oui-s2);flex-wrap:wrap;min-width:0;display:flex}.oui-saved-actions>.oui-btn{white-space:normal;max-width:100%}.oui-saved-actions .oui-btn-label{overflow-wrap:break-word;flex:0 auto;min-width:0}.oui-saved[data-bare]{box-shadow:none;background:0 0;border-radius:0;padding:0}.oui-saved-status>.oui-status{white-space:normal;align-items:flex-start;width:auto;font-weight:600}.oui-saved-status>.oui-status>:first-child{margin-top:2px}.oui-saved-status>.oui-status>.oui-status-dot{margin-top:5px}.oui-saved-status>.oui-status>.oui-status-label{overflow:visible}.oui-saved-where{gap:2px;min-width:0;display:grid}.oui-saved-path{padding:var(--oui-s2) var(--oui-s3);border-radius:var(--oui-radius);overflow-wrap:anywhere;color:var(--oui-text);background:var(--oui-inset);-webkit-user-select:text;user-select:text;display:block}.oui-saved-notes{gap:var(--oui-s1);padding-top:var(--oui-s2);border-top:1px solid var(--oui-border);font-size:var(--oui-text-sm);color:var(--oui-muted);overflow-wrap:anywhere;display:grid}@container oui-saved (width<=240px){.oui-saved-actions>.oui-btn:first-child{flex:100%}}.oui-spark{flex:none;display:block;overflow:visible}.oui-spark-line{fill:none;stroke:var(--oui-tone);stroke-width:2px;stroke-linecap:round;stroke-linejoin:round}.oui-spark-area{fill:color-mix(in srgb, var(--oui-tone) 34%, transparent);stroke:none}.oui-spark-target{fill:none;stroke:var(--oui-tone);stroke-width:1px;stroke-dasharray:2 3}.oui-spark-dot{fill:var(--oui-tone);stroke:var(--oui-surface);stroke-width:1.5px}.oui-spark rect{fill:color-mix(in srgb, var(--oui-tone) 55%, var(--oui-tone-soft))}.oui-spark rect.oui-spark-last{fill:var(--oui-tone)}.oui-spark-none{stroke:var(--oui-control-border);stroke-width:1.5px;stroke-dasharray:3 4;fill:none}.oui-setpoint{container:oui-setpoint/inline-size}.oui-setpoint-row{align-items:center;gap:var(--oui-s2) var(--oui-s3);grid-template-columns:minmax(84px,1fr) minmax(160px,max-content) minmax(0,1fr) auto;min-height:44px;display:grid}.oui-setpoint-label{align-items:center;gap:var(--oui-s2);min-width:0;color:var(--oui-text);display:flex}.oui-setpoint-spark{justify-self:start}.oui-setpoint-phase{color:var(--oui-tone);font-weight:600}.oui-setpoint-read{display:grid}.oui-setpoint-now[data-tone=neutral]{color:var(--oui-text)}.oui-setpoint-now{color:var(--oui-tone);font-size:var(--oui-text-xl);letter-spacing:-.01em;font-weight:700;line-height:1.15}.oui-setpoint-unit{margin-inline-start:.2em;font-size:.6em;font-weight:600}.oui-setpoint-control{align-items:center;gap:var(--oui-s1);grid-column:-2/-1;display:flex}.oui-setpoint-error{padding-bottom:var(--oui-s2);font-size:var(--oui-text-sm);text-align:end;color:var(--oui-danger);grid-column:1/-1}@container oui-setpoint (width<=520px){.oui-setpoint-spark{display:none}.oui-setpoint-row{grid-template-columns:minmax(84px,2fr) minmax(140px,3fr) auto}}@container oui-setpoint (width<=400px){.oui-setpoint-row{grid-template-columns:minmax(0,1fr) auto}.oui-setpoint-control{grid-column:1/-1;justify-content:flex-end}}.oui-settings{--oui-settings-offset:44px;height:max(240px, calc(100vh - var(--oui-settings-offset)));height:max(240px, calc(100dvh - var(--oui-settings-offset)));container:oui-settings/inline-size}.oui-settings-grid{gap:0 var(--oui-s4);height:100%;padding:var(--oui-s3) var(--oui-s4) 0;grid-template:\"nav body\"minmax(0,1fr)\"foot foot\"/208px minmax(0,1fr);display:grid}.oui-settings-nav{grid-area:nav;min-height:0;overflow-y:auto}.oui-settings-tabs{align-content:start;gap:1px;display:grid}.oui-settings-link{align-items:center;gap:var(--oui-s2);border-radius:var(--oui-radius);text-align:start;cursor:pointer;width:100%;min-height:34px;transition:background var(--oui-fast), color var(--oui-fast);background:0 0;border:0;padding:0 10px;font-weight:600;display:flex}.orca-ui .oui-settings-link{color:var(--oui-muted)}.orca-ui .oui-settings-link:hover{color:var(--oui-text);background:var(--oui-raised)}.orca-ui .oui-settings-link[aria-selected=true]{color:var(--oui-text);background:var(--oui-control);box-shadow:inset 2px 0 0 var(--oui-primary-mark)}.oui-settings-flag{color:var(--oui-warning);margin-inline-start:auto}.oui-settings-link[data-state=error] .oui-settings-flag{color:var(--oui-danger)}.oui-settings-body{overscroll-behavior:contain;gap:var(--oui-s3);max-width:960px;min-height:0;padding-bottom:var(--oui-s4);grid-area:body;grid-template-columns:minmax(0,1fr);align-content:start;display:grid;overflow-y:auto}.orca-ui .oui-settings-body:focus{outline:none}.oui-settings-body>.oui-stack{display:contents}.oui-settings-foot{z-index:5;align-items:center;gap:var(--oui-s2) var(--oui-s3);margin-inline:calc(-1 * var(--oui-s4));padding:var(--oui-s2) var(--oui-s4);background:var(--oui-surface);border-top:1px solid var(--oui-border);flex-wrap:wrap;grid-area:foot;display:flex;position:sticky;bottom:0}.oui-settings-grid[data-layout=stack]{grid-template:\"body\"minmax(0,1fr)\"foot\"/minmax(0,1fr)}.oui-settings-grid[data-layout=stack]>.oui-settings-body{justify-self:center;width:100%;max-width:1280px}@container oui-settings (width>=1000px){.oui-settings-grid[data-layout=stack]>.oui-settings-body{grid-template-columns:repeat(2,minmax(0,1fr))}.oui-settings-grid[data-layout=stack]>.oui-settings-body>.oui-stack{display:grid}}@container oui-settings (width<=820px){.oui-settings-grid:not([data-layout=stack]){grid-template:\"nav\"\"body\"minmax(0,1fr)\"foot\"/minmax(0,1fr)}.oui-settings-nav{overflow:visible}.oui-settings-tabs{gap:var(--oui-s1);padding-bottom:var(--oui-s2);scrollbar-width:none;display:flex;overflow-x:auto}.oui-settings-link{flex:none;width:auto}}.spg-bar{display:none}@container oui-settings (width>=700px) and (width<=820px){.spg .oui-settings-grid{grid-template:\"nav body\"minmax(0,1fr)\"foot foot\"/208px minmax(0,1fr)}.spg .oui-settings-nav{overflow-y:auto}.spg .oui-settings-tabs{gap:1px;padding-bottom:0;display:grid;overflow:visible}.spg .oui-settings-link{width:100%}}@container oui-settings (width<=699.98px){.spg .oui-settings-tabs{gap:1px;padding-bottom:0;display:grid;overflow:visible}.spg .oui-settings-link{width:100%;min-height:44px}.spg:not([data-open]) .oui-settings-grid{grid-template-rows:minmax(0,1fr) auto;grid-template-areas:\"nav\"\"foot\"}.spg:not([data-open]) .oui-settings-nav{overflow-y:auto}.spg:not([data-open]) .oui-settings-body{display:none}.orca-ui .spg:not([data-open]) .oui-settings-link{color:var(--oui-text);background:var(--oui-surface);box-shadow:none;border-radius:0}.orca-ui .spg:not([data-open]) .oui-settings-link:hover{background:var(--oui-raised)}.spg:not([data-open]) .oui-settings-tabs{border-radius:var(--oui-radius-lg);box-shadow:inset 0 0 0 1px var(--oui-border);background:var(--oui-border);overflow:hidden}.spg:not([data-open]) .oui-settings-link:after{content:\"\";border:solid var(--oui-muted);border-width:0 2px 2px 0;flex:none;width:7px;height:7px;margin-inline:auto 4px;transform:rotate(-45deg)}.spg:not([data-open]) .oui-settings-link:has(.oui-settings-flag):after{margin-inline-start:0}.spg:not([data-open]) .oui-settings-flag{margin-inline-end:var(--oui-s1)}.spg[data-open] .oui-settings-grid{grid-template-rows:minmax(0,1fr) auto;grid-template-areas:\"body\"\"foot\"}.spg[data-open] .oui-settings-nav{display:none}.spg-bar{display:flex}.spg-back-icon{transform:scaleX(-1)}}.oui-spool{isolation:isolate;flex:none;display:block;position:relative}.oui-spool img{object-fit:contain;-webkit-user-select:none;user-select:none;width:100%;max-width:100%;height:100%;max-height:100%;display:block}.oui-spool-wind{background:var(--oui-spool-paint);-webkit-mask:var(--oui-spool-map) center / 100% 100% no-repeat;-webkit-mask:var(--oui-spool-map) center / 100% 100% no-repeat;mask:var(--oui-spool-map) center / 100% 100% no-repeat;position:absolute;inset:0}.oui-spool-wind img{mix-blend-mode:hard-light}.oui-spool-unknown{z-index:1;color:var(--oui-text);background:var(--oui-surface);box-shadow:0 0 0 1px color-mix(in srgb, var(--oui-text) 35%, transparent), 0 1px 2px #00000040;border-radius:50%;place-items:center;font-weight:700;line-height:1;display:grid;position:absolute;top:-2px;right:-2px}.oui-spool:after{content:\"\";z-index:-1;background:radial-gradient(closest-side,#00000047,#0000);border-radius:50%;height:8%;position:absolute;bottom:1%;left:14%;right:14%}.orca-dark .oui-spool-body{filter:drop-shadow(0 0 .6px #ffffff8c)drop-shadow(0 0 6px #ffffff1a)}.orca-dark .oui-spool[data-dark] .oui-spool-body{filter:drop-shadow(0 0 .7px #fffffff2)drop-shadow(0 0 1.2px #fff9)drop-shadow(0 0 6px #ffffff24)}.orca-dark .oui-spool[data-dark] .oui-spool-wind{background:linear-gradient(#ffffff29, #ffffff29), var(--oui-spool-paint)}.oui-slot{gap:var(--oui-s2);min-width:0;padding:var(--oui-s2) var(--oui-s1) var(--oui-s2);border-radius:var(--oui-radius-lg);background:var(--oui-raised);box-shadow:inset 0 0 0 1px var(--oui-border);flex-direction:column;display:flex}.oui-slot[data-active]{box-shadow:inset 0 0 0 2px var(--oui-primary-mark)}.oui-slot[data-empty]{min-height:48px;padding-block:var(--oui-s1);box-shadow:none;outline:1.5px dashed var(--oui-control-border);outline-offset:-1.5px;background:0 0;flex-flow:wrap;align-self:start;align-items:center}.oui-slot[data-empty]>.oui-slot-main{flex:auto}.oui-slot[data-empty]>.oui-slot-actions{margin-top:0;padding-top:0}.oui-slot[data-empty]>.oui-slot-extra{flex:1 0 100%}.oui-slot>:not(.oui-slot-strip){padding-inline:6px}.oui-slot-strip{border:1px solid color-mix(in srgb, var(--oui-text) 34%, transparent);background-clip:padding-box;border-radius:3px;height:6px;margin:-2px 2px 0;display:block}.oui-slot-strip[data-unknown]{background:repeating-linear-gradient(135deg, transparent 0 4px, color-mix(in srgb, var(--oui-control-border) 55%, transparent) 4px 5px)}.oui-slot-head{justify-content:space-between;align-items:center;gap:var(--oui-s2);min-height:22px;display:flex}.oui-slot-main{align-items:center;gap:var(--oui-s3);min-width:0;display:flex}.oui-slot-id{gap:1px;min-width:0;display:grid}.oui-slot-name{-webkit-line-clamp:2;line-clamp:2;overflow-wrap:anywhere;-webkit-box-orient:vertical;font-weight:700;display:-webkit-box;overflow:hidden}.oui-slot[data-empty] .oui-slot-name{color:var(--oui-muted);font-weight:500}.oui-slot-amount{gap:5px;line-height:20px;display:grid}.oui-slot-amount strong{font-size:var(--oui-text-lg);font-weight:700}.oui-slot-extra{gap:var(--oui-s2);display:grid}.oui-slot-actions{gap:var(--oui-s1);padding-top:var(--oui-s1);flex-wrap:wrap;margin-top:auto;display:flex}.oui-swatch{background:var(--oui-swatch);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-text) 38%, transparent);border-radius:50%;flex:none;display:inline-block}.oui-swatch[data-unknown]{background:repeating-linear-gradient(135deg, transparent 0 2px, color-mix(in srgb, var(--oui-muted) 60%, transparent) 2px 3px)}.oui-spick{gap:var(--oui-s2);min-width:0;display:grid}.oui-spick-q{width:100%;min-width:0}.oui-spick-mats{flex-wrap:wrap;gap:4px;display:flex}.orca-ui .oui-spick-mat{height:var(--oui-control-sm);border-radius:var(--oui-radius);font:inherit;font-size:var(--oui-text-sm);cursor:pointer;border:0;padding:0 10px;font-weight:600}.orca-ui .oui-spick-mat:hover{color:var(--oui-text)}.orca-ui .oui-spick-mat[aria-pressed=true]{background:var(--oui-primary-soft);color:var(--oui-text);box-shadow:inset 0 0 0 1px var(--oui-primary-mark)}.oui-spick-grid{flex-wrap:wrap;gap:6px;max-height:240px;padding:2px;display:flex;overflow:auto}.orca-ui .oui-spick-c{border-radius:var(--oui-radius-sm);cursor:pointer;background:0 0;border:0;place-items:center;width:40px;height:40px;padding:0;display:grid;position:relative}.orca-ui .oui-spick-c:hover{background:var(--oui-control)}.orca-ui .oui-spick-c:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:0}.orca-ui .oui-spick-c[aria-current=true]{box-shadow:inset 0 0 0 2px var(--oui-primary-mark)}.oui-spick-dot{place-items:center;width:40px;height:36px;display:grid;position:relative}.oui-spick-grid[data-named]{max-height:320px}.orca-ui .oui-spick-grid[data-named] .oui-spick-c{align-content:start;justify-items:center;gap:1px;width:72px;height:auto;min-height:66px;padding:2px 2px 4px}.oui-spick-name{-webkit-line-clamp:2;line-clamp:2;max-width:100%;font-size:var(--oui-text-xs);text-align:center;overflow-wrap:anywhere;color:var(--oui-text);-webkit-box-orient:vertical;line-height:1.25;display:-webkit-box;overflow:hidden}.oui-spick-hint{margin:0}.oui-spick-n{background:var(--oui-raised);min-width:16px;color:var(--oui-text);text-align:center;box-shadow:0 0 0 1px var(--oui-border);border-radius:8px;padding:0 3px;font-size:10px;font-weight:700;line-height:16px;position:absolute;inset:auto 0 0 auto}.orca-ui .oui-spick-none{height:40px;padding:0 var(--oui-s2);border:1px dashed var(--oui-control-border);border-radius:var(--oui-radius-sm);color:var(--oui-text);font:inherit;font-size:var(--oui-text-sm);cursor:pointer;background:0 0}.orca-ui .oui-spick-none[aria-current=true]{border-style:solid;border-color:var(--oui-primary-mark)}.oui-spick-empty{padding:var(--oui-s2);margin:0}.oui-spick-sub{margin:0 0 var(--oui-s2);align-items:center;gap:6px;display:flex}.oui-spick-list{gap:2px;max-height:min(60vh,420px);display:grid;overflow:auto}.orca-ui .oui-spick-row{content-visibility:auto;contain-intrinsic-size:auto 46px;align-items:center;gap:var(--oui-s2);min-width:0;padding:6px var(--oui-s2);border-radius:var(--oui-radius-sm);color:var(--oui-text);font:inherit;text-align:start;cursor:pointer;background:0 0;border:0;display:flex}.orca-ui .oui-spick-row:hover,.orca-ui .oui-spick-row:focus-visible{background:var(--oui-control)}.orca-ui .oui-spick-row[aria-current=true]{background:var(--oui-primary-soft)}.oui-spick-t{flex:1;min-width:0;display:grid}.oui-spick-w{flex:none;justify-items:end;gap:4px;width:84px;display:grid}.oui-spick-w .oui-level{width:100%}.oui-toasts{right:16px;bottom:var(--oui-toast-bottom,16px);z-index:1100;gap:var(--oui-s2);width:min(380px,100% - 32px);max-height:calc(100% - var(--oui-toast-bottom,16px) - 16px);pointer-events:none;flex-direction:column;display:flex;position:fixed}.oui-toasts[data-position=bottom-left]{left:16px;right:auto}.oui-toasts[data-position=top-right]{bottom:auto;top:var(--oui-toast-top,56px);max-height:calc(100% - var(--oui-toast-top,56px) - 16px)}.oui-toast{pointer-events:auto;min-height:44px;max-height:max-content;scroll-padding-block:var(--oui-s1);align-items:start;gap:var(--oui-s2);border-radius:var(--oui-radius-lg);color:var(--oui-text);background:var(--oui-surface);box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--oui-tone) 50%, transparent), inset 3px 0 0 var(--oui-tone), var(--oui-shadow-overlay);flex-basis:100vh;grid-template-columns:auto minmax(0,1fr);grid-auto-flow:column;padding:8px 6px 8px 10px;display:grid;overflow-y:auto}.oui-toast>.oui-icon{margin-top:1px}.oui-toast-text{overflow-wrap:anywhere;max-height:100%;padding-top:2px;overflow-y:auto}.oui-toast-text:focus-visible{outline:2px solid var(--oui-primary-mark);outline-offset:2px}.oui-toast-text>strong{font-weight:700}.oui-toast-action,.oui-toast-close{border-radius:var(--oui-radius);cursor:pointer;background:0 0;border:0;place-items:center;min-height:28px;display:inline-grid}.oui-toast-action{overflow-wrap:anywhere;max-width:144px;color:var(--oui-primary-text);padding:0 8px;font-weight:650}@media (width<=420px){.oui-toast-action{grid-area:2/1/auto/4;justify-self:end;max-width:100%}}.oui-toast-close{width:28px;color:var(--oui-muted)}.oui-toast-action:hover,.oui-toast-close:hover{color:var(--oui-text);background:var(--oui-raised)}@media (width<=420px) and (height<=440px){.oui-toasts{gap:var(--oui-s1)}.oui-toast-compact{gap:2px var(--oui-s1);grid-template-rows:minmax(20px,1fr) auto;padding-block:3px 4px}.oui-toast-compact>.oui-tile{max-width:20px;max-height:20px}.oui-toast-compact .oui-toast-action{min-height:24px;padding-inline:var(--oui-s1);font-size:var(--oui-text-sm);grid-column:1/3}.oui-toast-compact .oui-toast-close{grid-area:1/3/3;align-self:center}.oui-toast-compact :is(.oui-toast-text,.oui-toast-action):focus-visible{outline-offset:0}}@media (width<=220px){.oui-toast{gap:2px var(--oui-s1);grid-template-rows:auto minmax(20px,1fr);grid-template-columns:minmax(0,1fr) auto;padding:4px 4px 4px 6px}.oui-toast .oui-toast-close{grid-area:1/2}.oui-toast-text{grid-area:2/1/3/-1}.oui-toast .oui-toast-action{font-size:var(--oui-text-sm);grid-area:3/1/4/-1;justify-self:stretch;padding:1px 0;line-height:1.2}.oui-toast :focus-visible{outline-offset:0}.oui-toasts:has(>.oui-toast+.oui-toast){pointer-events:auto;overflow-y:auto}.oui-toast:not(:only-child){min-height:60px}.oui-toast:not(:only-child):has(>.oui-toast-action){row-gap:1px;min-height:114px;padding-block:2px}}.oui-toast-enter-active,.oui-toast-leave-active{transition:opacity var(--oui-base) var(--oui-ease), transform var(--oui-base) var(--oui-ease)}.oui-toast-enter-from,.oui-toast-leave-to{opacity:0;transform:translate(12px)}.oui-toasts[data-position=bottom-left] :is(.oui-toast-enter-from,.oui-toast-leave-to){transform:translate(-12px)}.oui-toast-leave-active{width:100%;position:absolute}.oui-toast-move{transition:transform var(--oui-base) var(--oui-ease)}@media (prefers-reduced-motion:reduce){.oui-toast-enter-active,.oui-toast-leave-active,.oui-toast-move{transition:none}.oui-toasts[data-position] :is(.oui-toast-enter-from,.oui-toast-leave-to){transform:none}}.oui-toolbar{align-items:center;gap:var(--oui-s2);min-width:0;padding:var(--oui-s2) var(--oui-s3);flex-wrap:wrap;display:flex}.oui-toolbar>:where(.oui-input,.oui-iconfield){flex:180px;min-width:0;max-width:320px}.oui-toolbar-summary{white-space:nowrap;margin-inline-start:var(--oui-s1)}.oui-toolbar-end{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;margin-inline-start:auto;display:flex}.saved-section[data-v-a6ce5179]{gap:var(--oui-s2);min-width:0;display:grid}.saved-body[data-v-a6ce5179]{gap:var(--oui-s2);justify-items:start;min-width:0;display:grid}.saved-body p[data-v-a6ce5179],#saved-recovery[data-v-a6ce5179]{overflow-wrap:anywhere}#saved-recovery code[data-v-a6ce5179]{-webkit-user-select:text;user-select:text}.saved-remove[data-v-a6ce5179]{white-space:normal;text-align:start;overflow-wrap:anywhere;max-width:100%}@media (width>=140px) and (width<=240px) and (height>=210px) and (height<=320px){.oui-dialog.saved-confirm[data-dlg]{max-width:100%;max-height:100%}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-header{padding:2px var(--oui-s1)}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-title{line-height:1.2}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-content{flex:auto;min-height:2.8em;padding-block:0;overflow-y:auto}.orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-footer{padding:var(--oui-s1) var(--oui-s4);row-gap:var(--oui-s1)}}.form[data-v-b07f5d19]{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-content:start;min-width:0;display:grid}.form p[data-v-b07f5d19],.form label[data-v-b07f5d19],.form legend[data-v-b07f5d19],.form dt[data-v-b07f5d19],.form dd[data-v-b07f5d19]{overflow-wrap:anywhere}.actions[data-v-b07f5d19]{gap:var(--oui-s2);grid-template-columns:minmax(0,1fr);display:grid}.actions>.oui-btn[data-v-b07f5d19]{min-height:calc(var(--oui-control) + var(--oui-s2));white-space:normal;font-size:14px}.actions[data-v-b07f5d19] .oui-btn-label{overflow-wrap:break-word;-webkit-hyphens:auto;hyphens:auto;flex:0 auto;min-width:0}.more[data-v-b07f5d19] .oui-disclosure-head{flex-wrap:wrap;row-gap:0}.more[data-v-b07f5d19] .oui-disclosure-meta{overflow-wrap:anywhere;flex:0 auto;margin-inline-start:0}.more[data-v-b07f5d19] .oui-disclosure-title{-webkit-hyphens:auto;hyphens:auto;flex:0 auto}#help[data-v-b07f5d19]:not([open])::details-content{display:none}#adv[data-v-b07f5d19] .oui-hint-bubble{overflow-wrap:anywhere;max-width:min(300px,100cqi)}@container oui-page (width<=180px){.more[data-v-b07f5d19] .oui-disclosure-head{grid-template-columns:auto minmax(0,1fr);display:grid}.more[data-v-b07f5d19] .oui-disclosure-meta{grid-column:1/-1}.more[data-v-b07f5d19] .oui-disclosure-body{padding-inline-start:0}.actions>.oui-btn[data-v-b07f5d19]{padding-inline:var(--oui-s1)}.actions[data-v-b07f5d19] .oui-icon{display:none}}.more+.more[data-v-b07f5d19]{margin-top:calc(-1 * var(--oui-s2))}.more-body[data-v-b07f5d19]{gap:var(--oui-s3);display:grid}.rotation[data-v-b07f5d19]{border:0;min-width:0;margin:0;padding:0}.rotation legend[data-v-b07f5d19]{float:left;font-size:var(--oui-text-sm);color:var(--oui-muted);margin-inline-end:var(--oui-s1);padding:0;font-weight:600;line-height:22px}.rotation>.choice[data-v-b07f5d19]{clear:both;padding-top:var(--oui-s2)}.labelled[data-v-b07f5d19]{align-items:center;gap:var(--oui-s1);min-width:0;display:flex}.choice[data-v-b07f5d19]{align-items:flex-start;gap:var(--oui-s2);display:flex}.terms[data-v-b07f5d19]{gap:calc(var(--oui-s1) / 2);display:grid}.reqs[data-v-b07f5d19]{padding-top:var(--oui-s3);border-top:1px solid var(--oui-border);grid-template-columns:minmax(0,1fr);display:grid}.reqs-title[data-v-b07f5d19]{font-weight:650}.reqs[data-v-b07f5d19] :is(.oui-req,.oui-reqs-foot){padding-inline:0}.req[data-v-b07f5d19]{gap:calc(var(--oui-s1) / 2);min-width:0;padding-bottom:var(--oui-s2);display:grid}.req[data-v-b07f5d19] .oui-req{padding-bottom:0}.req[data-v-b07f5d19] .oui-req-side{max-width:100%}.fix[data-v-b07f5d19]{padding-block:var(--oui-s2)}.foot[data-v-b07f5d19]{align-items:flex-start;gap:var(--oui-s1);font-size:var(--oui-text-sm);display:flex}.foot>.oui-icon[data-v-b07f5d19]{margin-top:calc(var(--oui-s1) / 2);flex:none}.terms dt[data-v-b07f5d19]{font-weight:600}.terms dd+dt[data-v-b07f5d19]{margin-top:var(--oui-s2)}.count-detail[data-v-f6b12717] .oui-job-detail,.job[data-v-f6b12717] .oui-btn{white-space:normal;overflow-wrap:anywhere}.job[data-v-f6b12717] .oui-job-status{max-width:100%}.job[data-v-f6b12717] .oui-job-progress{flex-wrap:wrap}@media (width<=240px){.job[data-v-f6b12717] .oui-btn>.oui-icon{display:none}}.job[data-v-f6b12717]{min-width:0;overflow:hidden}.oui-appbar-mark:has(img){background:0 0}.oui-appbar-mark img{width:26px;height:26px}.context{display:block}.context>.oui-status{vertical-align:middle}.context-where{justify-content:flex-end;column-gap:var(--oui-s1);flex-wrap:wrap;display:flex}.context-name{color:var(--oui-text);font-weight:650}@container oui-appbar (width<=520px){.context-where{display:none}}#again{padding-inline:0}@container oui-appbar (width>=645px){.oui-appbar-actions:has(>#again){display:none}}@container oui-appbar (width<=644px){.oui-appbar-row:has(#again){gap:0 var(--oui-s2)}.oui-appbar-row:has(#again)>.oui-spacer{display:none}.oui-appbar-row:has(#again)>.oui-appbar-status{flex:1 1 0;justify-content:flex-end}}@container oui-appbar (width<=240px){.oui-appbar-row{padding-inline:var(--oui-s2);grid-template-columns:minmax(0,1fr) auto;column-gap:0;display:grid}.oui-appbar-id,.oui-appbar-row:has(#again){column-gap:var(--oui-s1)}.oui-appbar-row:has(#again) .oui-appbar-mark,.oui-appbar-row>.oui-spacer{display:none}.oui-appbar-name{white-space:normal;overflow-wrap:anywhere}.oui-appbar-actions{grid-area:1/2;padding-bottom:0}.oui-appbar-status{grid-area:2/1/auto/-1;justify-content:center;min-height:0}}@container oui-page (width<=180px){#retry[data-v-17cd1df7] .oui-icon{display:none}}.result[data-v-63b7d02b] .oui-saved-actions>.oui-btn:first-child{flex:100%}.result[data-v-63b7d02b] .oui-saved-meta{overflow-wrap:anywhere;flex:0 auto;min-width:0}.result[data-v-63b7d02b] .oui-saved-notes{color:inherit;font-size:inherit;border-top:0;padding-top:0}.outcome[data-v-63b7d02b]{gap:calc(var(--oui-s1) / 2);display:grid}.result[data-v-63b7d02b] .oui-status[data-variant=plain]{align-items:flex-start;gap:var(--oui-s1);white-space:normal;min-width:0;font-weight:400;display:flex}.result[data-v-63b7d02b] .oui-status[data-variant=plain]>:first-child{flex:none;margin-top:3px}.result[data-v-63b7d02b] .oui-status-label{overflow-wrap:anywhere;overflow:visible}.checks[data-v-63b7d02b]{gap:var(--oui-s1);padding-top:var(--oui-s2);border-top:1px solid var(--oui-border);display:grid}.checks-title[data-v-63b7d02b]{align-items:center;gap:var(--oui-s1);font-weight:650;display:flex}.checks ul[data-v-63b7d02b]{gap:var(--oui-s1);color:var(--oui-muted);font-size:var(--oui-text-sm);margin:0;padding-inline-start:var(--oui-s5);list-style:outside;display:grid}.note[data-v-63b7d02b]{color:var(--oui-muted);font-size:var(--oui-text-sm)}.status[data-v-ea86d963]{gap:var(--oui-s2);min-width:0;display:grid}.status[data-v-ea86d963]:empty{display:none}.line[data-v-ea86d963]{overflow-wrap:anywhere;display:block}[data-v-ea86d963] .oui-banner-text{overflow-wrap:anywhere}@container oui-page (width<=620px){.status[data-v-ea86d963]{gap:var(--oui-s1)}}@font-face{font-family:OuiCJKPunct;src:local(PingFang SC),local(PingFangSC-Regular),local(Hiragino Sans GB),local(HiraginoSansGB-W3),local(Microsoft YaHei),local(Noto Sans CJK SC),local(NotoSansCJKsc-Regular),local(Noto Sans SC);unicode-range:U+2018-201F,U+2026,U+3000-303F,U+FF00-FFEF}:root:lang(zh){--oui-font:\"OuiCJKPunct\", \"Manrope\", system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif}.panel{padding:var(--oui-s3)}.panel .oui-details-text{max-height:none;overflow:visible}.context>.oui-status,.panel .oui-status[data-variant=badge]{white-space:normal;overflow-wrap:anywhere;height:auto;min-height:22px;line-height:1.3}.panel .oui-banner-text,.panel .oui-banner-actions{overflow-wrap:anywhere}.panel .oui-banner-actions .oui-btn{white-space:normal;max-width:100%}@container oui-page (width<=180px){.panel .oui-banner{padding-inline:var(--oui-s2)}.panel .oui-banner-text{flex-basis:100%}.panel .oui-banner-text:before{display:none}.panel .oui-banner-actions{margin-inline-start:0}.panel .oui-banner-actions .oui-btn{padding-inline:var(--oui-s1)}.panel .oui-details-summary{overflow-wrap:anywhere}.panel .oui-details-copy,.panel .oui-req-check{height:auto;min-height:var(--oui-control-sm);overflow-wrap:anywhere;max-width:100%}}.panel>*{width:100%;min-width:0;max-width:936px}@container oui-page (width>=1200px){.panel>*{margin-inline:auto}}.grid{gap:var(--oui-s3);grid-template-columns:minmax(0,1fr);align-items:start;min-width:0;display:grid}.pane-side{gap:var(--oui-s2);grid-template-columns:minmax(0,1fr);align-content:start;min-width:0;display:grid}.pane-side:not(:has(>:not(.oui-sr,:empty))){display:none}@container oui-page (width<=620px){.grid:not([data-result])>.pane-side,.grid[data-view=result]>.pane-side{order:-1}.grid[data-view=running]>.pane-form,.grid[data-view=result]>.pane-form,.grid .idle,.pane-side:not(:has(>:not(.oui-sr,:empty,.idle))){display:none}.pane-side{gap:var(--oui-s1)}.side>.oui-panel-head{display:none}.side>.oui-panel-body{padding:var(--oui-s2)}}@container oui-page (width>=621px){.grid{gap:var(--oui-s4);grid-template-columns:minmax(280px,360px) minmax(0,560px)}.pane-form{padding:var(--oui-s4);border-radius:var(--oui-radius-lg);background:var(--oui-surface);box-shadow:inset 0 0 0 1px var(--oui-border), var(--oui-shadow-panel)}.grid .result .row{align-items:center;gap:var(--oui-s2);flex-wrap:wrap;display:flex}.grid .result .row>.oui-btn{white-space:nowrap}}@media (width<=220px){.arrange-notices .oui-toast{flex-wrap:wrap;justify-content:space-between;gap:2px;padding:4px 4px 4px 6px}.arrange-notices .oui-toast-text{flex-basis:100%;order:1}}\n"
    "/*$vite$:1*/</style>\n"
    "</head>\n"
    "<body class=\"orca-ui\"><div id=\"app\"></div></body>\n"
    "</html>\n"
)
# <<< PANEL_HTML

# >>> MESH_PY (generated by ui/scripts/embed.mjs from @orca-plugins/ui-foundation/python/mesh.py; do not edit by hand)
MESH_FOUNDATION = "6.2.1"
MESH_PY_SHA256 = "c2914da6216a685a06fb47d78a0e2e74293b984858a9a5bacf041346dab21833"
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
    "        # A checkout can have an unrelated system/ beside orca_plugins. Worktrees use a .git file.\n"
    "        if os.path.exists(os.path.join(cur, \".git\")):\n"
    "            return \"\"\n"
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
    "        self._superseded = False\n"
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
    "            self._superseded = False\n"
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
    "            elif self._joined:\n"
    "                self._superseded = True   # only an explicit join can reclaim a replaced session\n"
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
    "                try:\n"
    "                    self.sync_legacy(legacy())\n"
    "                except Exception as e:\n"
    "                    self.log(\"mesh: legacy presence failed (%r)\" % (e,))\n"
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
    "                reg = _registry()\n"
    "                # File first: join cannot replace us between the ownership check and the atomic write.\n"
    "                with reg.lock:\n"
    "                    owner = reg.entries.get(self.id, {}).get(\"session\")\n"
    "                    if self._left or self._superseded or owner != (self.session if self._joined else None):\n"
    "                        return False\n"
    "                    if self._leader(_read_json(path), now):\n"
    "                        _write_json(path, doc)\n"
    "                        return True\n"
    "            self.log(\"mesh: another process leads legacy presence\")\n"
    "        except _LockTimeout:\n"
    "            self.log(\"mesh: legacy presence lock timeout\")\n"
    "        return False\n"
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
    "        except _LockTimeout:\n"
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
    "class _LockTimeout(TimeoutError):\n"
    "    pass\n"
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
    "                    raise _LockTimeout(\"%s is busy in another window\" % os.path.basename(self.path))\n"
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


# English cause and next step per error the page explains; the page has the same wording, by `code`, in every language.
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

    def _save_failed(self, error):
        detail = str(error)
        if not self._discard_stage():
            detail += f"\nCheck the file at {self.stage}"
        self._end("failed", save_failed_text(self.label, detail), {"code": "save_failed", "detail": detail})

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
                linked = _publish(self.stage, self.dst)
                published = None
                try:
                    published = _identity(self.dst.lstat())
                    # a link is the stage itself; a copy has its bytes
                    if not _verify(self.dst, self._staged if linked else published, self._checksum):
                        raise OSError("Temporary file changed")
                except OSError:
                    if linked:
                        _unlink_alias(self.dst, self.stage)
                    elif published:
                        with contextlib.suppress(OSError):
                            if _identity(self.dst.lstat())[:2] == published[:2]:
                                self.dst.unlink()
                    raise
                if linked:
                    self._staged = published
                for f in previous:
                    if f != marker and re.fullmatch(r"last-copy\.[0-9a-f]{12}", f.name):
                        _unlink_quietly(f)
        except _LockBusy:  # the next poll retries
            with self.lock:
                self.state, self.result = "ready", (self.summary, self.done_msg)
            return
        except Exception as e:
            if created:
                _unlink_quietly(marker)
            self._save_failed(e)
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
        self._seq = itertools.count(time.monotonic_ns() // 1000 + 1)  # outranks a reloaded plugin's old replies
        self._window = self._offer = None
        self._locks = contextlib.ExitStack()

    def attach(self, sink):
        if sink not in self.sinks:
            self.sinks.append(sink)

    def detach(self, sink):
        if sink in self.sinks:
            self.sinks.remove(sink)

    def post(self, **msg):
        msg["seq"] = next(self._seq)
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
            # the Organizer tab never gets worker-thread posts (post_message is not documented thread-safe), so it asks;
            # a ready job is finished here on the UI thread, opened only if this page watched it
            if job is not None:
                watched = self.clock() - job.seen <= WATCH_GAP
                job.seen = self.clock()
                if "cancel" in data:  # a cancellation poll never publishes, even with a stale id
                    if data["cancel"] == job.id:
                        job.cancel()
                elif job.state == "ready" and request != job.request:  # an unacknowledged start may have a queued Cancel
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
        # The worker waits for this lock, so its first post follows the start. A job is announced only once its thread
        # runs: a failed start leaves no job id behind.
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


# The Script's result, the only text outside the page, keyed by host language prefix; ui/src/messages*.ts has the rest.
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

# ---- the plugin mesh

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
        # Registry only (Layer A): no data root or ready(), so leaving writes nothing outside the storage folder.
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


# The tab icon: the brand tile (assets/orca-cloud/orca_organizer-tile.png), 40x40 RGBA, transparent surround.
# OrcaSlicer reads a page icon from a file (20 px, 40 on 2x), so get_icon() writes it to the storage folder.
ICON_FILE = "organizer-icon.png"  # no organizer-icon.svg next to it: the host would load an .svg of the same name first
ICON_PNG = base64.b64decode(PANEL_HTML[ICON_START:ICON_END], validate=True)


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
                # Called only when the plugin is disabled, reloaded or removed. A thread cannot be stopped from
                # outside and the next load has a new session: the worker stops and discards its temporary output.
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


# ---- CLI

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
