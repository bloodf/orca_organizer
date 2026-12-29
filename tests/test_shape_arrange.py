"""End-to-end check: build an Orca-style 3MF, arrange it, verify the geometry of the result.

Run: uv run --python 3.12 --with numpy --with pillow python tests/test_shape_arrange.py
"""

import json
import math
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shape_arrange as sa  # noqa: E402
from test_packing import gap  # noqa: E402

sa._deps()  # numpy and Pillow load on first need; these tests call the core directly

BED_W, BED_H = 75.0, 56.0


def box(x0, y0, x1, y1, h=2.0):
    v = [(x, y, z) for z in (0, h) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v, f


def comb():
    """60 x 38 mm comb: 8 mm spine, five 4 mm teeth with 8 mm gaps. Concave, interlocks with itself at 180 deg."""
    boxes = [box(0, 0, 60, 8)] + [box(2 + 12 * i, 8, 6 + 12 * i, 38) for i in range(5)]
    verts, faces = [], []
    for v, f in boxes:
        faces += [(a + len(verts), b + len(verts), c + len(verts)) for a, b, c in f]
        verts += v
    return verts, faces


def mesh_xml(oid, mesh):
    v, f = mesh
    vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in v)
    ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
    return f'<object id="{oid}" type="model"><mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh></object>'


def tf(angle_deg, x, y):
    m = np.eye(4)
    a = math.radians(angle_deg)
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    m[:2, 3] = (x, y)
    return sa._mat_to_3mf(m)


def make_project(path: Path):
    """Two plates. Plate 1: one block (must not move). Plate 2: two combs + one small block."""
    ns = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
          'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"')
    sub = {  # external object files, like Orca/Bambu write them
        "3D/Objects/object_1.model": mesh_xml(1, comb()),
        "3D/Objects/object_3.model": mesh_xml(3, box(0, 0, 20, 20)),
        "3D/Objects/object_5.model": mesh_xml(5, box(0, 0, 10, 10)),
    }
    objects = "".join(
        f'<object id="{oid}" p:UUID="0000000{oid}-0000-0000-0000-000000000000" type="model"><components>'
        f'<component p:path="/{f}" objectid="{sid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></components></object>'
        for oid, sid, f in [(2, 1, "3D/Objects/object_1.model"), (4, 3, "3D/Objects/object_3.model"),
                            (6, 5, "3D/Objects/object_5.model")])
    px = BED_W * 1.2  # plate 2 origin x
    items = "".join([
        f'<item objectid="4" p:UUID="a1" transform="{tf(0, 20, 20)}" printable="1"/>',          # plate 1
        f'<item objectid="2" p:UUID="a2" transform="{tf(30, px + 5, 5)}" printable="1"/>',      # plate 2 comb #0
        f'<item objectid="2" p:UUID="a3" transform="{tf(-10, px + 10, 30)}" printable="1"/>',   # plate 2 comb #1
        f'<item objectid="6" p:UUID="a4" transform="{tf(0, px + 60, 40)}" printable="1"/>',     # plate 2 small block
    ])
    main = f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" {ns}><resources>{objects}</resources><build p:UUID="b">{items}</build></model>'

    def plate(pid, members):
        mi = "".join(f'<model_instance><metadata key="object_id" value="{o}"/><metadata key="instance_id" value="{i}"/></model_instance>'
                     for o, i in members)
        return f'<plate><metadata key="plater_id" value="{pid}"/>{mi}</plate>'

    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>'
                '<object id="2"><metadata key="name" value="comb"/><part id="1" subtype="normal_part"/></object>'
                '<object id="4"><metadata key="name" value="block"/><part id="3" subtype="normal_part"/></object>'
                '<object id="6"><metadata key="name" value="small"/><part id="5" subtype="normal_part"/></object>'
                + plate(1, [(4, 0)]) + plate(2, [(2, 0), (2, 1), (6, 0)]) + '</config>')
    project = {"printable_area": ["0x0", f"{BED_W:g}x0", f"{BED_W:g}x{BED_H:g}", f"0x{BED_H:g}"],
               "bed_exclude_area": ["0x0"]}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("_rels/.rels", '<Relationships><Relationship Target="/3D/3dmodel.model" Id="rel0" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", main)
        for name, body in sub.items():
            z.writestr(name, f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" {ns}><resources>{body}</resources><build/></model>')
        z.writestr("Metadata/model_settings.config", settings)
        z.writestr("Metadata/project_settings.config", json.dumps(project))


def footprint(item, origin, res=0.1):
    """Exact-ish top-down footprint of an item on the plate grid (no spacing, fine raster)."""
    img = Image.new("1", (int(BED_W / res) + 1, int(BED_H / res) + 1), 0)
    draw = ImageDraw.Draw(img)
    for v, t in item.parts:
        px = (v[:, :2] - origin) / res
        for tri in px[t].tolist():
            draw.polygon([tuple(p) for p in tri], fill=1)
    return np.array(img, dtype=bool), px


def rectangle(w, h):
    return {"printable_area": ["0x0", f"{w}x0", f"{w}x{h}", f"0x{h}"]}


def test_cross_plate_obstacles_do_not_move_or_overlap():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        for locked, printable, preset in [(0, "1", sa.AUTO), (1, "1", {"step": 0}), (1, "false", {"step": 0})]:
            plates = ('<config><plate><metadata key="plater_id" value="1"/>'
                      f'<metadata key="locked" value="{locked}"/></plate>'
                      '<plate><metadata key="plater_id" value="2"/></plate></config>')
            fixed = tf(0, 95, 45)
            simple_project(src, [box(0, 0, 100, 10), box(0, 0, 10, 10)],
                           [(0, fixed), (1, tf(0, 125, 5))], rectangle(100, 100), plates)
            rewrite_entry(src, "3D/3dmodel.model",
                          lambda b: b.replace(b"<item ", f'<item printable="{printable}" '.encode(), 1))
            report = sa.arrange_3mf(src, dst, sa.Params(plate=2, **preset))
            assert report["placed"] == 1 and not report["unplaced"]
            out = sa.Package(dst)
            bar, block = out.items()
            out.close()
            assert np.array_equal(bar.transform, sa._mat_from_3mf(fixed))
            xy = block.parts[0][0][:, :2]
            assert xy[:, 0].min() >= 120 and xy[:, 0].max() <= 220
            assert xy[:, 1].max() <= 43 or xy[:, 1].min() >= 57 or xy[:, 0].min() >= 197, xy


def test_nearly_equal_scales_do_not_share_masks_or_lattice_spots():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        for length, scales in [(100000, [0.000400, 0.000449]), (50000, [0.000800, 0.000849])]:
            for order in [scales, scales[::-1]]:
                for fill, preset in [(False, {"step": 0}), (True, {"step": 0}), (False, sa.AUTO), (True, sa.AUTO)]:
                    transforms = [(0, f"{s} 0 0 0 1 0 0 0 1 {x} 2 0") for s, x in zip(order, (2, 50))]
                    simple_project(src, [box(0, 0, length, 15)], transforms, rectangle(97, 65 if fill else 28))
                    report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, fill=fill, copies=2, **preset))
                    assert report["placed"] == 2 and report["added"] == (2 if fill else 0), report
                    out = sa.Package(dst)
                    # The first four box vertices are its base. Test the actual edges after reopening
                    # because the Auto result can be rotated and its bounding boxes can overlap.
                    polygons = [v[:4, :2] for it in out.items() for v, _ in it.parts]
                    out.close()
                    assert len(polygons) == (4 if fill else 2)
                    for i, polygon in enumerate(polygons):
                        for other in polygons[:i]:
                            assert gap(polygon, other) >= 1 - 1e-6, (polygon, other)


def test_interlocking_combs_fit_on_plate_2():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        report = sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1.0, step=90, res=0.25))
        assert report["unplaced"] == [], report
        assert report["placed"] == 3

        before, after = sa.Package(src), sa.Package(dst)
        b_items, a_items = before.items(), after.items()

        # plate 1 block untouched, byte-for-byte
        assert np.allclose(b_items[0].transform, a_items[0].transform)
        # every other zip entry untouched
        for name in before.names - {before.main_name}:
            assert before.zip.read(name) == after.zip.read(name), name

        origin = sa.plate_origin(2, 2, BED_W, BED_H)
        masks = []
        for it in a_items[1:]:
            xy = np.concatenate([v[:, :2] for v, _ in it.parts]) - origin
            assert xy.min() >= -1e-6 and xy[:, 0].max() <= BED_W and xy[:, 1].max() <= BED_H, (it.name, xy.min(0), xy.max(0))
            z = np.concatenate([v[:, 2] for v, _ in it.parts])
            assert abs(z.min()) < 1e-6, "parts must stay on the bed"
            masks.append(footprint(it, origin)[0])
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                assert not (masks[i] & masks[j]).any(), f"items {i} and {j} overlap"

        # the two combs only fit side by side if their teeth interlock: bounding boxes must overlap
        boxes = [np.r_[np.concatenate([v[:, :2] for v, _ in it.parts]).min(0),
                       np.concatenate([v[:, :2] for v, _ in it.parts]).max(0)] for it in a_items[1:3]]
        (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = boxes
        assert min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0), "combs did not interlock"


def star(r_out=9.0, r_in=3.5, points=6, h=2.0):
    """Concave star prism: top/bottom fans are enough for a footprint."""
    ring = [((r_out if k % 2 == 0 else r_in) * math.cos(math.pi * k / points),
             (r_out if k % 2 == 0 else r_in) * math.sin(math.pi * k / points)) for k in range(2 * points)]
    n = len(ring)
    verts = [(0, 0, 0), (0, 0, h)] + [(x, y, 0) for x, y in ring] + [(x, y, h) for x, y in ring]
    faces = [(0, 2 + (k + 1) % n, 2 + k) for k in range(n)] + [(1, 2 + n + k, 2 + n + (k + 1) % n) for k in range(n)]
    return verts, faces


def test_crowded_plate_spacing_zero_with_obstacle():
    """60 stars + a non-printable block on a 100 mm bed, spacing 0: no overlaps, overflow leaves the plate."""
    bed = 100.0
    rng = np.random.default_rng(7)
    ns = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
    objects = mesh_xml(1, star()) + mesh_xml(2, box(-15, -15, 15, 15))
    items = f'<item objectid="2" transform="{tf(0, 50, 50)}" printable="0"/>' + "".join(
        f'<item objectid="1" transform="{tf(rng.uniform(0, 360), rng.uniform(0, bed), rng.uniform(0, bed))}"/>'
        for _ in range(60))
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        with zipfile.ZipFile(src, "w") as z:
            z.writestr("3D/3dmodel.model", f'<model unit="millimeter" {ns}><resources>{objects}</resources><build>{items}</build></model>')
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=0, step=15, res=0.5),
                                bed=[(0, 0), (bed, 0), (bed, bed), (0, bed)])
        assert report["placed"] + len(report["unplaced"]) == 60 and report["unplaced"], report

        res = 0.05
        on_plate = []
        for it in sa.Package(dst).items():
            xy = np.concatenate([v[:, :2] for v, _ in it.parts])
            inside = xy.min() >= 0 and xy.max() <= bed
            off = xy[:, 1].min() >= bed  # overflow row sits above the plate
            assert inside or off, (it.name, xy.min(0), xy.max(0))
            if inside:
                img = Image.new("1", (int(bed / res), int(bed / res)), 0)
                draw = ImageDraw.Draw(img)
                for v, t in it.parts:
                    for tri in (v[:, :2] / res)[t].tolist():
                        draw.polygon([tuple(q) for q in tri], fill=1)
                on_plate.append(np.array(img, dtype=bool))
        total = np.sum(on_plate, axis=0)
        assert (total > 1).sum() <= 4, f"overlap of {(total > 1).sum()} cells at {res} mm"


def test_auto_mode_refines_to_fit_tight_interlock():
    """Plugin presets: 0.5 mm can't interlock the combs, the automatic 0.25 mm retry can.

    1.2 mm spacing: since 0.9.0 the derived margin lets 0.5 mm interlock them at 1 mm, so the
    gap is set where only the finer grid still fits (1.1 to 1.25 mm do; 1.3 mm fits neither)."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        coarse = sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1.2, step=15, res=0.5))
        auto = sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1.2, **sa.AUTO))
        assert coarse["unplaced"] and not auto["unplaced"], (coarse, auto)


def merge(*meshes):
    verts, faces = [], []
    for v, f in meshes:
        faces += [(a + len(verts), b + len(verts), c + len(verts)) for a, b, c in f]
        verts += v
    return verts, faces


def box3(x0, y0, z0, x1, y1, z1):
    v, f = box(x0, y0, x1, y1, z1 - z0)
    return [(x, y, z + z0) for x, y, z in v], f


def simple_project(path: Path, objects: list, items: list, settings: dict, model_settings: str = ""):
    """Plain 3MF: objects = [mesh], items = [(object index, transform string)]."""
    ns = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
    res = "".join(mesh_xml(i + 1, m) for i, m in enumerate(objects))
    build = "".join(f'<item objectid="{o + 1}" transform="{t}"/>' for o, t in items)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/3dmodel.model", f'<model unit="millimeter" {ns}><resources>{res}</resources><build>{build}</build></model>')
        z.writestr("Metadata/project_settings.config", json.dumps(settings))
        if model_settings:
            z.writestr("Metadata/model_settings.config", model_settings)


def projections(path: Path, bed: float, res=0.05):
    """Full top-down projection (every height) of each item, plus its XY bounds."""
    out = []
    for it in sa.Package(path).items():
        img = Image.new("1", (int(bed / res), int(bed / res)), 0)
        draw = ImageDraw.Draw(img)
        for v, t in it.parts:
            for tri in (v[:, :2] / res)[t].tolist():
                draw.polygon([tuple(q) for q in tri], fill=1)
        xy = np.concatenate([v[:, :2] for v, _ in it.parts])
        out.append((np.array(img, dtype=bool), xy.min(0), xy.max(0)))
    return out


def test_overhangs_block_space_at_every_height():
    """A mushroom (4 mm stem, 30 mm cap at z=20) must keep blocks out from under its cap."""
    bed = 60.0
    mushroom = merge(box3(13, 13, 0, 17, 17, 20), box3(0, 0, 20, 30, 30, 22))
    block = box(0, 0, 8, 8)
    settings = {"printable_area": ["0x0", "60x0", "60x60", "0x60"]}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [mushroom, block], [(0, tf(0, 5, 5))] + [(1, tf(0, 20, 20))] * 6, settings)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=0.5, step=90, res=0.25))
        assert report["placed"] >= 4, report
        masks = []
        for m, lo, hi in projections(dst, bed):
            if lo[1] >= bed:  # overflow row above the plate
                continue
            assert lo.min() >= -1e-6 and hi.max() <= bed + 1e-6, f"part off the bed: {lo}, {hi}"
            masks.append(m)
        total = np.sum(masks, axis=0)
        assert (total > 1).sum() == 0, "a part was placed under the mushroom cap"


def test_by_object_sequence_keeps_extruder_clearance():
    bed = 120.0
    settings = {"printable_area": ["0x0", "120x0", "120x120", "0x120"],
                "print_sequence": "by object", "extruder_clearance_radius": "20"}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 50, 50))] * 3, settings)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=90, res=0.5))
        assert report["placed"] == 3 and report["spacing"] == 20, report
        boxes = [(lo, hi) for _, lo, hi in projections(dst, bed, res=0.5)]
        for i in range(3):
            for j in range(i + 1, 3):
                (alo, ahi), (blo, bhi) = boxes[i], boxes[j]
                gap = np.maximum(np.maximum(blo - ahi, alo - bhi), 0)
                assert np.hypot(*gap) >= 20 - 0.5, f"parts {i},{j} only {np.hypot(*gap):.1f} mm apart"


def test_fill_plate_adds_registered_copies_without_overlap():
    """Fill plate 1 (one 20 mm block) of the two-plate project; plate 2 must not change."""
    import re

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        report = sa.arrange_3mf(src, dst, sa.Params(plate=1, spacing=2, step=90, res=0.5, fill=True))
        # 75 x 56 bed, 20 mm blocks with 2 mm gaps and edge margin: 3 x 2 = 6 in total
        assert report["placed"] == 1 and report["added"] == 5, report

        out = sa.Package(dst)
        items = out.items()
        assert len(items) == 4 + 5
        new_tags = re.findall(r"<item\b[^>]*>", out.main_text)[4:]
        assert all('objectid="4"' in t and "p:UUID=" in t for t in new_tags), new_tags
        assert len({re.search(r'p:UUID="([^"]+)"', t).group(1) for t in new_tags}) == 5

        plates = out.settings["plates"]
        assert plates[1] == {("4", k) for k in range(6)}, plates[1]
        assert plates[2] == {("2", 0), ("2", 1), ("6", 0)}
        ids = re.findall(r'key="identify_id" value="(\d+)"', out.zip.read("Metadata/model_settings.config").decode())
        assert len(ids) == len(set(ids)), "identify_id must stay unique"

        before = sa.Package(src).items()
        for b, a in zip(before[1:4], items[1:4]):  # plate 2 untouched
            assert np.allclose(b.transform, a.transform)

        origin = sa.plate_origin(1, 2, BED_W, BED_H)
        masks = []
        for it in [items[0]] + items[4:]:
            xy = np.concatenate([v[:, :2] for v, _ in it.parts]) - origin
            assert xy.min() >= -1e-6 and xy[:, 0].max() <= BED_W and xy[:, 1].max() <= BED_H, xy
            masks.append(footprint(it, origin)[0])
        assert (np.sum(masks, axis=0) > 1).sum() == 0, "copies overlap"


def test_identical_brackets_tile_in_a_repeating_pattern():
    """20 L-brackets (100 x 75 mm, 11 mm arms) on a 256 mm bed. Greedy placement alone fits 13 here;
    tiling them as a repeating pattern fits 18. No two may overlap."""
    bracket = merge(box(0, 0, 100, 11), box(0, 11, 11, 75))
    bed = {"printable_area": ["0x0", "256x0", "256x256", "0x256"]}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [bracket], [(0, tf(0, 5 + 3 * i, 5 + 3 * i)) for i in range(20)], bed)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=15, res=0.5))
        assert report["placed"] >= 18, report
        masks = [m for m, lo, hi in projections(dst, 256.0, 0.1) if lo[1] < 256]
        assert len(masks) == report["placed"]
        assert (np.sum(masks, axis=0) > 1).sum() == 0, "brackets overlap"


def test_pattern_never_adds_unasked_copies_or_drops_originals():
    """Repeating patterns must not add copies when Fill is off, nor push an original off the plate when filling."""
    bed = {"printable_area": ["0x0", "100x0", "100x100", "0x100"]}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        # five 10 mm blocks and a bar too long for the bed: arrange leaves the bar over, adds nothing
        simple_project(src, [box(0, 0, 10, 10), box(0, 0, 160, 2)],
                       [(0, tf(0, 5 + 15 * i, 5)) for i in range(5)] + [(1, tf(0, 0, 50))], bed)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=15, res=0.5))
        assert report["placed"] == 5 and report["added"] == 0, report

        # thirty 10 mm blocks and one 50 mm block: fill must keep the big block on the plate
        simple_project(src, [box(0, 0, 10, 10), box(0, 0, 50, 50)],
                       [(0, tf(0, 2 * i, 2 * i)) for i in range(30)] + [(1, tf(0, 20, 20))], bed)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=15, res=0.5, fill=True))
        assert report["placed"] == 31 and report["unplaced"] == [], report
        masks = [m for m, lo, hi in projections(dst, 100.0, 0.1) if lo[1] < 100]
        assert len(masks) == 31 + report["added"]
        assert (np.sum(masks, axis=0) > 1).sum() == 0, "parts overlap"


TOWER = {"printable_area": ["0x0", "100x0", "100x100", "0x100"], "enable_prime_tower": "1",
         "wipe_tower_x": ["60"], "wipe_tower_y": ["60"], "prime_tower_width": "30",
         "prime_tower_brim_width": "3", "filament_prime_volume": ["45", "45"], "layer_height": "0.2"}


def test_prime_tower_brim_auto_zero_and_invalid():
    """-1 is Orca's auto brim (at most 8 mm), 0 is no brim and an empty value the 3 mm default; text is explained."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        for value, brim in (("-1", 8), (-1, 8), ("0", 0), (0, 0), ("", 3), (None, 3), ("3", 3)):
            simple_project(src, [box(0, 0, 10, 10)] * 2, [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))],
                           {**TOWER, "prime_tower_brim_width": value}, filament_settings(1, 2))
            pkg = sa.Package(src)
            got = {tuple(np.round(p, 6)) for p in pkg.prime_tower(1, pkg.items()).reshape(-1, 2).tolist()}
            pkg.close()
            assert got == {tuple(np.round(p, 6)) for p in upstream_tower_corners(60, 60, 30, 30, brim, 0)}, value
        for fill in (False, True):  # auto brim arranges and fills
            simple_project(src, [box(0, 0, 10, 10)] * 2, [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))],
                           {**TOWER, "prime_tower_brim_width": "-1"}, filament_settings(1, 2))
            report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, step=90, res=0.5, fill=fill))
            assert report["prime_tower"] and report["placed"] == 2, report
            dst.unlink()
        simple_project(src, [box(0, 0, 10, 10)] * 2, [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))],
                       {**TOWER, "prime_tower_brim_width": "auto"}, filament_settings(1, 2))
        pkg = sa.Package(src)
        error = expect_error(lambda: pkg.prime_tower(1, pkg.items()), "prime_tower_brim_width")
        pkg.close()
        assert error.code == "bad_settings"


def filament_settings(*slots):
    objs = "".join(f'<object id="{i + 1}"><metadata key="name" value="o{i + 1}"/>'
                   f'<metadata key="extruder" value="{e}"/></object>' for i, e in enumerate(slots))
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<config>{objs}</config>'


def tower_overlap(path: Path) -> int:
    """Cells (0.25 mm) where any part sits on the reserved tower area incl. brim."""
    res, x0, x1 = 0.25, 60 - 3, 60 + 30 + 3
    hits = 0
    for m, lo, hi in projections(path, 100.0, res):
        if lo[1] >= 100:  # overflow row
            continue
        hits += int(m[int(x0 / res):int(x1 / res), int(x0 / res):int(x1 / res)].sum())
    return hits


def test_sparse_tower_coordinates_keep_the_selected_plate_index():
    plates = ''.join(f'<plate><metadata key="plater_id" value="{i}"/></plate>' for i in (1, 2, 3))
    meta = filament_settings(1, 2).replace("</config>", plates + "</config>")
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        def run(x, y):
            settings = dict(rectangle(80, 60), enable_prime_tower="1", prime_tower_width="12",
                            prime_tower_brim_width="1", wipe_tower_x=x, wipe_tower_y=y)
            simple_project(src, [box(0, 0, 10, 10)] * 2, [(0, tf(0, 102, 7)), (1, tf(0, 120, 7))], settings, meta)
            return sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1, step=0))
        # a list shorter than the plate number falls back to its first value, like Orca's get_at
        for x, y in [(["", "34", "5"], [None, "24", "5"]), ([None, "34"], ["", "24"]), ("34", "24"), (["34"], ["24"])]:
            report = run(x, y)
            assert report["prime_tower"] and report["placed"] == 2
            out = sa.Package(dst)
            for item in out.items():
                xy = item.parts[0][0][:, :2] - [96, 0]
                lo, hi = xy.min(0), xy.max(0)
                assert hi[0] <= 32 or lo[0] >= 48 or hi[1] <= 22 or lo[1] >= 44.75, xy
            out.close()
            dst.unlink()
        for x, y, key in [(["5", ""], ["5", None], "x"), ([], "24", "x"),
                          ("34", [5, None, 5], "y"), (None, 24, "x"), (34, "NaN", "y")]:
            error = expect_error(lambda: run(x, y), "wipe_tower_" + key)
            assert error.code == "bad_settings" and not dst.exists()


def test_prime_tower_is_kept_free_with_two_filaments():
    blocks = [(0, tf(0, 5 + 12 * (i % 8), 5 + 12 * (i // 8))) for i in range(12)] + \
             [(1, tf(0, 5 + 12 * (i % 8), 50 + 12 * (i // 8))) for i in range(12)]
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10), box(0, 0, 10, 10)], blocks, TOWER, filament_settings(1, 2))
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, step=90, res=0.5, fill=True))
        assert report["prime_tower"], report
        assert tower_overlap(dst) == 0, "a part was placed on the prime tower"


def test_single_filament_plate_has_no_tower():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], TOWER, filament_settings(1))
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, step=90, res=0.5, fill=True))
        assert not report["prime_tower"], report
        assert tower_overlap(dst) > 0, "with one filament the tower area should be usable"


def test_painted_part_needs_a_tower():
    star_mesh = box(0, 0, 10, 10)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [star_mesh], [(0, tf(0, 5, 5))], TOWER, filament_settings(1))
        with zipfile.ZipFile(src) as z:
            files = {n: z.read(n) for n in z.namelist()}
        files["3D/3dmodel.model"] = files["3D/3dmodel.model"].replace(b'<triangle ', b'<triangle paint_color="0C" ', 1)
        with zipfile.ZipFile(src, "w") as z:
            for n, b in files.items():
                z.writestr(n, b)
        pkg = sa.Package(src)
        assert pkg.prime_tower(1, pkg.items()) is not None


def test_missing_plate_is_an_error():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        make_project(src)
        try:
            sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(plate=3))
        except ValueError as e:
            assert "plate 3" in str(e)
        else:
            raise AssertionError("expected ValueError")


def expect_error(fn, *needles, exc=ValueError):
    try:
        fn()
    except exc as e:
        for n in needles:
            assert n in str(e), (n, str(e))
        return e
    raise AssertionError(f"expected {exc.__name__} mentioning {needles}")


def rewrite_entry(path: Path, name: str, edit):
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    files[name] = edit(files[name])
    with zipfile.ZipFile(path, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)


def upstream_tower_corners(x, y, width, depth, brim, angle_deg):
    """Orca's first_layer_wipe_tower_corners: local corners (brim included), rotate about the
    tower's local origin, then translate to (x, y). Written out by hand, independent of the plugin."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    local = [(-brim, -brim), (width + brim, -brim), (width + brim, depth + brim), (-brim, depth + brim)]
    return [(px * c - py * s + x, px * s + py * c + y) for px, py in local]


def polygon_mask(poly, bed, res):
    img = Image.new("1", (int(bed / res), int(bed / res)), 0)
    ImageDraw.Draw(img).polygon([(px / res, py / res) for px, py in poly], fill=1)
    return np.array(img, dtype=bool)


def test_rotated_prime_tower_matches_orca_corners():
    """C1: the reserve rotates about the tower's local origin (its x/y), like Orca, at 0, 90 and an oblique angle;
    and Fill never puts a part on that independently computed area."""
    for angle, x, y in ((0, 60, 60), (90, 60, 60), (30, 40, 20)):
        cfg = {**TOWER, "wipe_tower_x": [str(x)], "wipe_tower_y": [str(y)], "wipe_tower_rotation_angle": str(angle)}
        expected = upstream_tower_corners(x, y, 30, 30, 3, angle)
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
            simple_project(src, [box(0, 0, 10, 10), box(0, 0, 10, 10)], [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))],
                           cfg, filament_settings(1, 2))
            pkg = sa.Package(src)
            tris = pkg.prime_tower(1, pkg.items())
            pkg.close()
            got = {tuple(np.round(p, 6)) for p in tris.reshape(-1, 2).tolist()}
            want = {tuple(np.round(p, 6)) for p in expected}
            assert got == want, (angle, sorted(got), sorted(want))

            report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, step=90, res=0.5, fill=True))
            assert report["prime_tower"] and report["added"] > 0, report
            res = 0.25
            reserve = polygon_mask(expected, 100.0, res)
            overlap = sum(int((m & reserve).sum()) for m, lo, hi in projections(dst, 100.0, res) if lo[1] < 100)
            assert overlap == 0, f"{overlap} cells of parts on the {angle} deg tower"


def test_fill_uses_placed_originals_and_separates_same_named_objects():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        for small, preset in [(1, sa.AUTO), (1, {"step": 0}), (10, {"step": 0})]:
            simple_project(src, [box(0, 0, 8, 8), box(0, 0, 100, 5)],
                           [(0, tf(0, 5, 5))] * small + [(1, tf(0, 0, 25))], rectangle(60, 60))
            report = sa.arrange_3mf(src, dst, sa.Params(fill=True, copies=4, **preset))
            assert report["placed"] == small and report["unplaced"] == ["object 2"], report
            assert report["added_by_object"] == {"object 1": 4}, report
            out = sa.Package(dst)
            assert [it.object_id for it in out.items()][-4:] == ["1"] * 4
            out.close()
        names = filament_settings(1, 1).replace('value="o1"', 'value="Case"').replace('value="o2"', 'value="Case"')
        simple_project(src, [box(0, 0, 8, 8)] * 2, [(0, tf(0, 5, 5)), (1, tf(0, 20, 5))], rectangle(60, 60), names)
        report = sa.arrange_3mf(src, dst, sa.Params(step=0, fill=True, copies=4))
        out = sa.Package(dst)
        assert [it.object_id for it in out.items()][-4:] == ["1", "2", "1", "2"]
        out.close()
        assert report["added_by_object"] == {"Case (#1)": 2, "Case (#2)": 2}, report


def test_fill_takes_turns_between_models_on_the_pattern_path():
    """C4: two models with equal geometry but distinct identities get equal shares of the copies,
    also when the repeating-pattern (lattice) layout wins."""
    cfg = {"printable_area": ["0x0", "60x0", "60x60", "0x60"]}
    used = []
    real = sa._lattice_layout

    def spy(*a, **k):
        out = real(*a, **k)
        used.append(out)
        return out

    sa._lattice_layout = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
            simple_project(src, [box(0, 0, 10, 10), box(0, 0, 10, 10)], [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))], cfg)
            report = sa.arrange_3mf(src, dst, sa.Params(step=90, spacing=1, res=0.5, fill=True))
            out = sa.Package(dst)
            counts = {}
            for it in out.items():
                counts[it.object_id] = counts.get(it.object_id, 0) + 1
            out.close()
            assert used and used[-1] is not None and len(used[-1][2]) == report["added"], "pattern path not taken"
            assert report["placed"] == 2 and report["unplaced"] == [], report
            assert report["added"] >= 10 and abs(counts["1"] - counts["2"]) <= 1, (counts, report)
            assert sum(report["added_by_object"].values()) == report["added"], report
            masks = [m for m, lo, hi in projections(dst, 60.0, 0.1) if lo[1] < 60]
            assert len(masks) == 2 + report["added"]
            assert (np.sum(masks, axis=0) > 1).sum() == 0, "copies overlap"
    finally:
        sa._lattice_layout = real


def test_non_millimetre_unit_is_rejected_before_writing():
    """C5: unit="inch" (main model or a referenced model file) fails with a clear error and no output."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 1, 1)], [(0, tf(0, 0, 0))], {})
        rewrite_entry(src, "3D/3dmodel.model", lambda b: b.replace(b'unit="millimeter"', b'unit="inch"'))
        bed = [(0, 0), (60, 0), (60, 60), (0, 60)]
        expect_error(lambda: sa.arrange_3mf(src, dst, sa.Params(step=0), bed=bed), "inch", "millimeter")
        assert not dst.exists()

        make_project(src)
        rewrite_entry(src, "3D/Objects/object_5.model", lambda b: b.replace(b'unit="millimeter"', b'unit="micron"'))
        expect_error(lambda: sa.arrange_3mf(src, dst, sa.Params(plate=2, step=90)), "micron")
        assert not dst.exists()


CORE_URI = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"


def test_wrapped_transforms_and_config_quotes_survive_fill():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        note = '<!-- <m:item objectid="1" transform="not a matrix"/> -->'
        metadata = ("<config><!-- <plate></plate> --><plate><metadata value='1' key='plater_id'/>"
                    "<model_instance><metadata value='90' key='identify_id'/></model_instance></plate></config>")
        for quote in ["'", '"']:
            tags = []
            for i, angle in enumerate([30, 15, 20]):
                value = tf(angle, 10, 7 + i * 15).replace(" ", "\n", 1)
                flag = ("true", "1", "false")[i]
                tags.append(f"<m:item objectid='1' note='a > b transform=\"vendor\"' "
                            f"transform = {quote}{value}{quote} printable='{flag}'/>")
            raw_project(src, f'<model {CORE_NS}><resources>{mesh_xml(1, box(0, 0, 10, 7))}</resources>'
                             f'<m:build xmlns:m="{CORE_URI}">{note}{"".join(tags)}</m:build></model>',
                        {"Metadata/model_settings.config": metadata,
                         "Metadata/project_settings.config": json.dumps(rectangle(80, 60))})
            result = sa.arrange_3mf(src, dst, sa.Params(step=0, fill=True, copies=1))
            assert result["placed"] == 2 and result["added"] == 1
            with zipfile.ZipFile(dst) as z:
                main = z.read("3D/3dmodel.model").decode()
                config = z.read("Metadata/model_settings.config").decode()
            items = ET.fromstring(main).find(sa.CORE + "build").findall(sa.CORE + "item")
            assert len(items) == 4 and tags[2] in main and note in main
            for item, angle in zip(items, [30, 15, 20]):
                assert item.get("note") == 'a > b transform="vendor"'
                assert np.isclose(sa._z_angle(sa._mat_from_3mf(item.get("transform"))), angle)
            assert config.startswith(metadata.split("</plate>")[0])
            ids = [i.get("value") for i in ET.fromstring(config).iter("metadata") if i.get("key") == "identify_id"]
            assert ids == ["90", "91"]


def test_broken_final_xml_is_never_published():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        for method in ["_add_items", "_add_plate_instances"]:
            pkg = sa.Package(src)
            setattr(pkg, method, lambda text, *args: text + "<broken>")
            expect_error(lambda: pkg.write(dst, {}, [("4", np.eye(4))]), "XML")
            assert not dst.exists()


def test_prefixed_build_section_is_arranged_and_filled():
    """C6: <m:build>/<m:item> bound to the core namespace is edited in place; other bytes are kept."""
    cfg = {"printable_area": ["0x0", "60x0", "60x60", "0x60"]}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 70, 70)), (0, tf(0, 80, 80))], cfg)
        rewrite_entry(src, "3D/3dmodel.model", lambda b: b
                      .replace(b"<build>", f'<m:build xmlns:m="{CORE_URI}">'.encode())
                      .replace(b"</build>", b"</m:build>")
                      .replace(b"<item objectid=", b"<m:item objectid = "))
        before = sa.Package(src).main_text
        report = sa.arrange_3mf(src, dst, sa.Params(step=90, spacing=1, res=0.5, fill=True))
        assert report["placed"] == 2 and report["added"] > 0, report
        out = sa.Package(dst)
        text = out.main_text
        assert text[:text.index("<m:build")] == before[:before.index("<m:build")], "bytes before build changed"
        root = __import__("xml.etree.ElementTree", fromlist=["x"]).fromstring(text)
        items = root.find(f"{{{CORE_URI}}}build").findall(f"{{{CORE_URI}}}item")
        assert len(items) == 2 + report["added"] == len(out.items())
        for it in out.items():
            xy = np.concatenate([v[:, :2] for v, _ in it.parts])
            assert xy.min() >= -1e-6 and xy.max() <= 60 + 1e-6, xy
        out.close()


def test_ambiguous_prefixed_build_is_refused():
    """C6: when the text scan and the XML parser disagree about the build items, refuse instead of guessing."""
    cfg = {"printable_area": ["0x0", "60x0", "60x60", "0x60"]}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], cfg)
        rewrite_entry(src, "3D/3dmodel.model", lambda b: b
                      .replace(b"<build>", f'<m:build xmlns:m="{CORE_URI}">'.encode()).replace(b"</build>", b"</m:build>")
                      .replace(b"<item ", b'<m:item xmlns:m="urn:vendor" objectid="1"/><m:item ', 1))
        expect_error(lambda: sa.arrange_3mf(src, dst, sa.Params(step=90)), "build")
        assert not dst.exists()


def test_refine_keeps_rotation_disabled():
    """C7: step=0 means no rotation, also in the finer retry. A 16 x 5 part on a 10 x 20 bed stays unrotated."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 16, 5)], [(0, tf(0, 0, 0))], {"printable_area": ["0x0", "10x0", "10x20", "0x20"]})
        report = sa.arrange_3mf(src, dst, sa.Params(step=0, spacing=0, refine=True))
        out = sa.Package(dst)
        angle = sa._z_angle(out.items()[0].transform)
        out.close()
        assert abs(angle) < 1e-9, angle
        assert report["unplaced"], report


def test_invalid_parameters_and_config_are_rejected_early():
    """C8: bad numbers fail as ValueError before any rasterising; config booleans are normalised."""
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 0, 0))], {"printable_area": ["0x0", "60x0", "60x60", "0x60"]})
        for bad, needle in ((dict(res=0), "res"), (dict(res=-1), "res"), (dict(res=float("nan")), "res"),
                            (dict(spacing=float("inf")), "spacing"), (dict(spacing=-1), "spacing"),
                            (dict(step=float("nan")), "step"), (dict(plate=0), "plate"), (dict(plate=True), "plate"),
                            (dict(fill="yes"), "fill"), (dict(refine=1), "refine")):
            expect_error(lambda: sa.plan_3mf(src, sa.Params(**bad)), needle)
        for bed in ([(0, 0), (0, 0), (0, 0)], [(0, 0), (float("inf"), 0), (10, 10)], [(0, 0), (10, 0)]):
            plain = Path(d, "plain.3mf")
            simple_project(plain, [box(0, 0, 10, 10)], [(0, tf(0, 0, 0))], {})
            expect_error(lambda: sa.plan_3mf(plain, sa.Params(step=0), bed=bed), "bed")

        for value, on in (("1", True), ("true", True), (True, True), (1, True), (["1"], True),
                          ("0", False), ("false", False), (False, False), (0, False), (None, False)):
            simple_project(src, [box(0, 0, 10, 10)] * 2, [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))],
                           {**TOWER, "enable_prime_tower": value}, filament_settings(1, 2))
            pkg = sa.Package(src)
            assert (pkg.prime_tower(1, pkg.items()) is not None) == on, value
            pkg.close()
        simple_project(src, [box(0, 0, 10, 10)] * 2, [(0, tf(0, 0, 0)), (1, tf(0, 20, 0))],
                       {**TOWER, "enable_prime_tower": "maybe"}, filament_settings(1, 2))
        pkg = sa.Package(src)
        expect_error(lambda: pkg.prime_tower(1, pkg.items()), "enable_prime_tower")
        pkg.close()


def test_write_failure_keeps_earlier_output_and_leaves_no_partial_file():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        dst.write_bytes(b"earlier result")
        pkg, (new, copies), _ = sa.plan_3mf(src, sa.Params(plate=2, spacing=1, step=90, res=0.25))
        real = zipfile.ZipFile.writestr
        calls = []

        def boom(self, info, data, *a, **k):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("disk full")
            return real(self, info, data, *a, **k)

        zipfile.ZipFile.writestr = boom
        try:
            expect_error(lambda: pkg.write(dst, new, copies, 2), "disk full", exc=OSError)
        finally:
            zipfile.ZipFile.writestr = real
        assert dst.read_bytes() == b"earlier result"
        assert sorted(p.name for p in Path(d).iterdir()) == ["in.3mf", "out.3mf"], list(Path(d).iterdir())
        pkg2, (new, copies), _ = sa.plan_3mf(src, sa.Params(plate=2, spacing=1, step=90, res=0.25))
        expect_error(lambda: pkg2.write(dst, new, copies, 2, overwrite=False), "exists", exc=FileExistsError)
        assert dst.read_bytes() == b"earlier result"


def instances_project(path: Path):
    """Two plates; object 2 has three instances, object 4 one. The plate list is stale, as Orca writes
    it after instances were added or deleted: plate 1 claims all three instances of object 2 although
    #1 and #2 sit on plate 2 (stacked, like "Set number of instances" leaves them), and plate 2 lists
    instance ids that no longer exist. Orca ignores this list and assigns instances by position."""
    ns = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
          'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"')
    sub = {"3D/Objects/object_1.model": mesh_xml(1, box(0, 0, 20, 12)),
           "3D/Objects/object_3.model": mesh_xml(3, box(0, 0, 10, 10))}
    objects = "".join(
        f'<object id="{oid}" p:UUID="0000000{oid}-0000-0000-0000-000000000000" type="model"><components>'
        f'<component p:path="/{f}" objectid="{sid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></components></object>'
        for oid, sid, f in [(2, 1, "3D/Objects/object_1.model"), (4, 3, "3D/Objects/object_3.model")])
    px = BED_W * 1.2  # plate 2 origin x
    items = "".join([
        f'<item objectid="2" p:UUID="a1" transform="{tf(0, 20, 20)}" printable="1"/>',        # A#0, plate 1
        f'<item objectid="2" p:UUID="a1" transform="{tf(0, px + 27, 22)}" printable="1"/>',   # A#1, plate 2
        f'<item objectid="2" p:UUID="a1" transform="{tf(0, px + 31, 26)}" printable="1"/>',   # A#2, on A#1
        f'<item objectid="4" p:UUID="a4" transform="{tf(0, px + 5, 5)}" printable="1"/>',     # B#0, plate 2
    ])
    main = (f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" {ns}><resources>{objects}'
            f'</resources><build p:UUID="b">{items}</build></model>')

    def plate(pid, members):
        mi = "".join(f'<model_instance><metadata key="object_id" value="{o}"/><metadata key="instance_id" value="{i}"/>'
                     f'<metadata key="identify_id" value="{n}"/></model_instance>' for o, i, n in members)
        return f'<plate><metadata key="plater_id" value="{pid}"/>{mi}</plate>'

    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>'
                '<object id="2"><metadata key="name" value="bar"/><part id="1" subtype="normal_part"/></object>'
                '<object id="4"><metadata key="name" value="small"/><part id="3" subtype="normal_part"/></object>'
                + plate(1, [(2, 0, 540), (2, 1, 544), (2, 2, 545)])
                + plate(2, [(4, 0, 546), (2, 5, 0), (2, 6, 0)]) + '</config>')
    project = {"printable_area": ["0x0", f"{BED_W:g}x0", f"{BED_W:g}x{BED_H:g}", f"0x{BED_H:g}"]}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/3dmodel.model", main)
        for name, body in sub.items():
            z.writestr(name, f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" {ns}>'
                             f'<resources>{body}</resources><build/></model>')
        z.writestr("Metadata/model_settings.config", settings)
        z.writestr("Metadata/project_settings.config", json.dumps(project))


def test_instances_follow_their_position_not_a_stale_plate_list():
    """Regression (0.9.5): with instances, parts overlapped on the plate. Plate membership came from
    model_settings.config, which Orca leaves stale for instances; instances sitting on the arranged
    plate were neither moved nor kept clear of. Membership now follows position, like Orca's own."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        instances_project(src)
        before = sa.Package(src).items()
        origin = sa.plate_origin(2, 2, BED_W, BED_H)
        for fill in (False, True):
            report = sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1, step=90, res=0.5, fill=fill))
            assert report["placed"] == 3 and report["unplaced"] == [], report
            after = sa.Package(dst).items()
            assert np.allclose(before[0].transform, after[0].transform), "plate 1 instance must not move"
            masks = []
            for it in after[1:]:
                xy = np.concatenate([v[:, :2] for v, _ in it.parts]) - origin
                assert xy.min() >= -1e-6 and xy[:, 0].max() <= BED_W and xy[:, 1].max() <= BED_H, (it.name, xy.min(0))
                masks.append(footprint(it, origin)[0])
            assert (np.sum(masks, axis=0) > 1).sum() == 0, f"parts overlap on plate 2 (fill={fill})"
            if fill:
                assert report["added"] > 0, report

        report = sa.arrange_3mf(src, dst, sa.Params(plate=1, spacing=1, step=90, res=0.5))
        assert report["placed"] == 1, report
        after = sa.Package(dst).items()
        for b, a in zip(before[1:], after[1:]):  # instances on plate 2 stay there
            assert np.allclose(b.transform, a.transform)


def instance_variants_project(path: Path, bed: float):
    """One concave L (object 2, mesh in a referenced file like Orca writes it) with seven instances, each
    with its own transform, and a block with two instances. Plate 1: the L as is, turned 37 degrees,
    mirrored, scaled 1.3 and turned, mirrored and turned, and one stacked exactly on the first (a new
    instance before it was moved); plate 2: one L and both blocks. The plate list only knows the first
    instance of each object (stale, as after adding instances), and an <assemble> section is present."""
    ns = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
          'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"')
    sub = {"3D/Objects/object_1.model": mesh_xml(1, merge(box(0, 0, 30, 8), box(0, 8, 8, 30))),
           "3D/Objects/object_3.model": mesh_xml(3, box(0, 0, 10, 10))}
    objects = "".join(
        f'<object id="{oid}" p:UUID="0000000{oid}-0000-0000-0000-000000000000" type="model"><components>'
        f'<component p:path="/{f}" objectid="{sid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></components></object>'
        for oid, sid, f in [(2, 1, "3D/Objects/object_1.model"), (4, 3, "3D/Objects/object_3.model")])

    def m(angle=0.0, x=0.0, y=0.0, mirror=False, scale=1.0):
        a = np.eye(4)
        a[0, 0] = -1.0 if mirror else 1.0
        a[:3, :3] *= scale
        return sa._mat_from_3mf(tf(angle, x, y)) @ a

    px = bed * 1.2  # plate 2 origin x
    l_items = [m(0, 10, 10), m(37, 50, 20), m(0, 90, 10, mirror=True), m(90, 40, 60, scale=1.3),
               m(120, 90, 80, mirror=True), m(0, 10, 10), m(15, px + 20, 20)]
    b_items = [m(0, px + 70, 70), m(0, px + 75, 75)]
    items = "".join(f'<item objectid="{oid}" p:UUID="i{n}" transform="{sa._mat_to_3mf(t)}" printable="1"/>'
                    for n, (oid, t) in enumerate([(2, t) for t in l_items] + [(4, t) for t in b_items]))
    main = (f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" {ns}><resources>{objects}'
            f'</resources><build p:UUID="b">{items}</build></model>')
    assemble = "".join(f'<assemble_item object_id="2" instance_id="{i}" transform="{sa._mat_to_3mf(t)}" offset="0 0 0"/>'
                       for i, t in enumerate(l_items))
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>'
                '<object id="2"><metadata key="name" value="ell"/><part id="1" subtype="normal_part"/></object>'
                '<object id="4"><metadata key="name" value="block"/><part id="3" subtype="normal_part"/></object>'
                '<plate><metadata key="plater_id" value="1"/><model_instance><metadata key="object_id" value="2"/>'
                '<metadata key="instance_id" value="0"/><metadata key="identify_id" value="10"/></model_instance></plate>'
                '<plate><metadata key="plater_id" value="2"/><model_instance><metadata key="object_id" value="4"/>'
                '<metadata key="instance_id" value="0"/><metadata key="identify_id" value="11"/></model_instance></plate>'
                f'<assemble>{assemble}</assemble></config>')
    project = {"printable_area": ["0x0", f"{bed:g}x0", f"{bed:g}x{bed:g}", f"0x{bed:g}"]}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/3dmodel.model", main)
        for name, body in sub.items():
            z.writestr(name, f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" {ns}>'
                             f'<resources>{body}</resources><build/></model>')
        z.writestr("Metadata/model_settings.config", settings)
        z.writestr("Metadata/project_settings.config", json.dumps(project))


def test_instances_with_their_own_transforms_never_overlap():
    """Report "with instances the parts overlap": instances mirrored, scaled or turned on their own,
    stacked, on two plates, with a stale plate list, Arrange and Fill, rotation on and off. On plate 1
    no two footprints share a cell (0.05 mm), each instance keeps its own mirror and scale, and plate 2
    does not move. The plan is also checked as Orca rebuilds the plates when it opens the copy."""
    bed = 120.0
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        instance_variants_project(src, bed)
        before = sa.Package(src).items()
        for fill, step in ((False, 15.0), (True, 15.0), (False, 0.0), (True, 0.0)):
            report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, step=step, res=0.5, fill=fill))
            assert report["placed"] == 6 and report["unplaced"] == [], (fill, step, report)
            after = sa.Package(dst).items()
            assert len(after) == len(before) + report["added"]
            on_plate = [it for it in after if sa._plate_of(it, [(0, 0), (bed, 0), (bed, bed), (0, bed)], 2) == 1]
            assert len(on_plate) == 6 + report["added"], (fill, step, len(on_plate))
            for b, a in zip(before, after):
                if b.index >= 6:  # plate 2: untouched
                    assert np.allclose(b.transform, a.transform), b.index
                lin_b, lin_a = b.transform[:3, :3], a.transform[:3, :3]
                assert np.isclose(np.linalg.det(lin_b), np.linalg.det(lin_a)), "mirror or scale changed"
            masks = [m for m, lo, hi in projections(dst, bed) if hi[0] <= bed]
            assert len(masks) == len(on_plate)
            assert (np.sum(masks, axis=0) > 1).sum() == 0, f"parts overlap on plate 1 (fill={fill}, step={step})"
            if fill:
                assert report["added"] > 0, report


def test_plate_beyond_1_without_plate_list_is_refused():
    """A plain 3MF has no plate list: Orca puts everything on plate 1, so plate 2 must not be invented."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], {"printable_area": ["0x0", "60x0", "60x60", "0x60"]})
        try:
            sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1, step=90))
        except sa.PlanError as e:
            assert e.code == "plate_gone" and e.args_ == {"plate": 2, "plates": 1}, (e.code, e.args_)
        else:
            raise AssertionError("plate 2 of a project without plates was arranged")
        assert not dst.exists()


def lock_plate(src: Path, dst: Path, pid: int, value: str = "true"):
    """Copy of `src` with plate `pid` locked the way OrcaSlicer writes it (bbs_3mf.cpp LOCK_ATTR, boolalpha)."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name == "Metadata/model_settings.config":
                tag = f'<metadata key="plater_id" value="{pid}"/>'
                data = data.decode().replace(tag, tag + f'<metadata key="locked" value="{value}"/>').encode()
            zout.writestr(name, data)


def test_a_locked_plate_is_not_arranged():
    """OrcaSlicer refuses to auto-arrange a locked plate; so does the plugin, for Arrange and Fill."""
    with tempfile.TemporaryDirectory() as d:
        base, src, dst = Path(d, "base.3mf"), Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(base)
        lock_plate(base, src, 2)
        for fill in (False, True):
            e = expect_error(lambda: sa.arrange_3mf(src, dst, sa.Params(plate=2, spacing=1, step=90, fill=fill)), "locked")
            assert e.code == "plate_locked" and e.args_ == {"plate": 2}, (e.code, e.args_)
            assert not dst.exists()
        sa.arrange_3mf(src, dst, sa.Params(plate=1, spacing=1, step=90))  # the other plate is not locked
        lock_plate(base, src, 2, "false")
        sa.arrange_3mf(src, Path(d, "out2.3mf"), sa.Params(plate=2, spacing=1, step=90))


def test_bad_project_setting_is_not_reported_as_bad_spacing():
    """The page explains `bad_number` as a spacing error; a broken printer setting must not claim that."""
    blocks = [(0, tf(0, 5, 5)), (1, tf(0, 20, 5))]
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)] * 2, blocks, {**TOWER, "layer_height": "0"}, filament_settings(1, 2))
        try:
            sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(spacing=1, step=90))
        except ValueError as e:
            assert sa.error_args(e)["code"] != "bad_number", sa.error_args(e)
            assert "layer_height" in str(e)
        else:
            raise AssertionError("layer_height 0 was accepted")


def test_spacing_too_large_for_the_bed_is_refused_quickly():
    """A typo like 2000 mm must not rasterise a 8000 x 8000 halo per rotation (minutes, gigabytes)."""
    import time

    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], {"printable_area": ["0x0", "60x0", "60x40", "0x40"]})
        t0 = time.monotonic()
        try:
            sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(spacing=2000, **sa.AUTO))
        except sa.PlanError as e:
            assert e.code == "spacing_large" and e.args_ == {"spacing": 2000, "limit": 20}, (e.code, e.args_)
        else:
            raise AssertionError("2000 mm spacing on a 60 x 40 bed was accepted")
        assert time.monotonic() - t0 < 5
        # just below the limit still runs: a part fits only if the bed is wider than twice the spacing
        report = sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(spacing=12, step=90))
        assert report["placed"] == 1, report


def test_spacing_limit_names_the_extruder_clearance_when_it_set_the_spacing():
    """By object, the printer's clearance radius can raise the spacing past the limit; the
    error must not blame the 2 mm the user typed."""
    settings = {"printable_area": ["0x0", "120x0", "120x120", "0x120"],
                "print_sequence": "by object", "extruder_clearance_radius": "65"}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5)), (0, tf(0, 30, 5))], settings)
        try:
            sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(spacing=2, step=90))
        except sa.PlanError as e:
            assert e.code == "clearance_large" and e.args_ == {"clearance": 65, "limit": 60}, (e.code, e.args_)
            why, nxt = sa.error_en(sa.error_args(e))
            assert "extruder clearance radius" in why and "65" in why, why
        else:
            raise AssertionError("a 65 mm clearance radius on a 120 mm bed was accepted")


def test_bad_rotation_step_and_grid_have_their_own_cause():
    """A bad step or grid size is explained like a bad spacing, not as an unexpected error."""
    for params, code in ((sa.Params(step=-1), "bad_step"), (sa.Params(step=math.nan), "bad_step"),
                         (sa.Params(res=0), "bad_res"), (sa.Params(res="x"), "bad_res"),
                         (sa.Params(spacing=-1), "bad_number")):
        try:
            sa.check_params(params)
        except sa.PlanError as e:
            assert e.code == code, (params, e.code)
            why, nxt = sa.error_en(sa.error_args(e))
            assert "{" not in why + nxt and why.endswith(".") and nxt.endswith("."), (why, nxt)
        else:
            raise AssertionError(f"{params} was accepted")


def test_fill_stops_at_the_requested_number_of_copies():
    """Fill adds at most `copies` copies, on the pattern path (identical parts) and the greedy path."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)  # plate 1: one 20 mm block, room for 5 more
        for copies, added in ((3, 3), (1, 1), (sa.MAX_COPIES, 5)):
            report = sa.arrange_3mf(src, dst, sa.Params(plate=1, spacing=2, step=90, fill=True, copies=copies))
            assert report["added"] == added, (copies, report)
            assert len(sa.Package(dst).items()) == 4 + added
            msg = sa.result_msg(report, sa.Params(plate=1, spacing=2, fill=True, copies=copies))
            assert msg["max"] == copies and msg["limit"] == (added == copies), msg
        simple_project(src, [box(0, 0, 10, 10), box(0, 0, 6, 6)], [(0, tf(0, 5, 5)), (1, tf(0, 30, 5))],
                       {"printable_area": ["0x0", "80x0", "80x80", "0x80"]})
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=90, fill=True, copies=7))
        assert report["added"] == 7 and sum(report["added_by_object"].values()) == 7, report
    for bad in (0, sa.MAX_COPIES + 1, 2.5, True, "3"):
        try:
            sa.check_params(sa.Params(fill=True, copies=bad))
        except sa.PlanError as e:
            assert e.code == "bad_copies" and e.args_ == {"max": sa.MAX_COPIES}, (bad, e.code, e.args_)
        else:
            raise AssertionError(f"copies={bad!r} was accepted")


def xy_boxes(path: Path):
    out = []
    for it in sa.Package(path).items():
        xy = np.concatenate([v[:, :2] for v, _ in it.parts])
        out.append((xy.min(0), xy.max(0)))
    return out


def test_parts_that_do_not_fit_are_parked_clear_of_parts_already_parked():
    """Leftovers go in a row above the plate grid. Parts parked there by an earlier run (or from
    another plate in the same column) must not be stacked on by the next leftovers."""
    plates = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>'
              '<plate><metadata key="plater_id" value="1"/></plate></config>')
    settings = {"printable_area": ["0x0", "60x0", "60x60", "0x60"]}
    items = [(0, tf(0, 2 + 15 * i, 2)) for i in range(3)] + [(1, tf(0, 0, 70))]  # last: parked earlier
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 40, 40), box(0, 0, 30, 30)], items, settings, plates)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=90))
        assert report["placed"] == 1 and len(report["unplaced"]) == 2, report
        boxes = xy_boxes(dst)
        assert np.allclose(boxes[3][0], (0, 70)), "the part parked earlier must not move"
        parked = [b for b in boxes if b[0][1] >= 60]
        assert len(parked) == 3, parked
        assert sorted(lo[0] for lo, _ in parked) == [0, 35, 80]
        for i in range(3):
            for j in range(i + 1, 3):
                (alo, ahi), (blo, bhi) = parked[i], parked[j]
                assert (ahi <= blo).any() or (bhi <= alo).any(), f"parked parts overlap: {parked[i]} {parked[j]}"


def convex_hull(points):
    pts = sorted(set(map(tuple, np.round(points, 6).tolist())))

    def chain(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(chain(pts) + chain(pts[::-1]))


def hull_gap(a, b, step=0.05):
    """Smallest distance between two convex polygons (0 when they overlap), by dense boundary sampling."""
    def inside(p, poly):
        e = np.roll(poly, -1, axis=0) - poly
        return bool(np.all(e[:, 0] * (p[1] - poly[:, 1]) - e[:, 1] * (p[0] - poly[:, 0]) >= -1e-9))

    def boundary(poly):
        out = []
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            n = max(2, int(np.hypot(*(q - p)) / step))
            out.append(p + np.linspace(0, 1, n, endpoint=False)[:, None] * (q - p))
        return np.concatenate(out)
    if inside(a[0], b) or inside(b[0], a):
        return 0.0
    pa, pb = boundary(a), boundary(b)
    return float(np.sqrt(((pa[:, None] - pb[None]) ** 2).sum(-1)).min())


def test_by_object_clearance_is_kept_between_convex_hulls():
    """Orca checks print-by-object clearance between convex hulls, so concave parts must not nest
    inside each other's hull even when their outlines are far enough apart."""
    ell = merge(box(0, 0, 40, 8), box(0, 8, 8, 40))  # 40 x 40 L, 8 mm arms: a 32 x 32 notch
    settings = {"printable_area": ["0x0", "100x0", "100x100", "0x100"],
                "print_sequence": "by object", "extruder_clearance_radius": "5"}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [ell], [(0, tf(0, 5, 5)), (0, tf(0, 55, 55))], settings)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=1, step=90, res=0.5))
        assert report["placed"] == 2 and report["spacing"] == 5, report
        hulls = [convex_hull(np.concatenate([v[:, :2] for v, _ in it.parts])) for it in sa.Package(dst).items()]
        gap = hull_gap(*hulls)
        assert gap >= 5 - 0.05, f"convex hulls only {gap:.2f} mm apart"


def test_text_and_svg_parts_with_an_undeclared_prefix_are_read():
    """Orca Cloud report "unbound prefix: line 27, column 3": OrcaSlicer writes <slic3rpe:text>/<slic3rpe:shape> for
    text and SVG parts into model_settings.config without declaring slic3rpe."""
    settings = {"printable_area": ["0x0", "80x0", "80x80", "0x80"]}
    model_settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n <object id="1">\n'
                      '  <metadata key="name" value="sign"/>\n  <part id="1" subtype="normal_part">\n'
                      '   <slic3rpe:text text="Hi" font_id="x"/>\n  </part>\n  <part id="2" subtype="modifier_part">\n'
                      '   <slic3rpe:shape filepath="a.svg" scale="1"/>\n  </part>\n </object>\n</config>\n')
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 50, 50))] * 2, settings, model_settings)
        assert sa.Package(src).settings["names"] == {"1": "sign"}
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=90, res=0.5))
        assert report["placed"] == 2, report
    try:
        sa._xml("<a><x:y></z:w></a>")
    except sa.ET.ParseError:
        pass   # still malformed: the real error is kept
    else:
        raise AssertionError("malformed XML was accepted")


def test_fill_stopped_by_the_copy_limit_sits_in_the_middle():
    """Orca Cloud request: on a big bed the copy limit left a triangle in one corner; the cluster is centred now."""
    bed = 200.0
    settings = {"printable_area": ["0x0", "200x0", "200x200", "0x200"]}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 20, 20))], settings)
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, step=90, res=0.5, fill=True, copies=7))
        assert report["placed"] == 1 and report["added"] == 7, report
        xy = np.concatenate([np.concatenate([v[:, :2] for v, _ in it.parts]) for it in sa.Package(dst).items()])
        middle = (xy.min(0) + xy.max(0)) / 2
        assert np.all(np.abs(middle - bed / 2) <= 2), middle


# ---------------------------------------------------------------- edge cases of reading and writing a 3MF

CORE_NS = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'


def raw_project(path: Path, main: str, extra=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/3dmodel.model", main)
        for name, body in (extra or {}).items():
            z.writestr(name, body)


def test_invalid_geometry_never_writes_a_copy():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        verts, faces = box(0, 0, 5, 5)

        def refused(mesh, cause, item="", component=""):
            parent = f'<object id="2"><components><component objectid="1" {component}/></components></object>'
            raw_project(src, f'<model {CORE_NS}><resources>{mesh_xml(1, mesh)}{parent}</resources>'
                             f'<build><item objectid="2" {item}/></build></model>')
            expect_error(lambda: sa.arrange_3mf(src, dst), "object 2" if item else "object 1", cause)
            assert not dst.exists()

        for tail in ("10", "0 0 0 0", "nan 0 0", "0 inf 0", "0 -inf 0", "x 0 0", ""):
            attr = f'transform="1 0 0 0 1 0 0 0 1 {tail}"' if tail else 'transform=""'
            refused((verts, faces), "transform", item=attr)
            refused((verts, faces), "transform", component=attr)
        for index in (-1, len(verts)):
            refused((verts, [(index, 2, 1)]), "triangle index")
        for value in (math.nan, math.inf, -math.inf):
            refused(([(value, 0, 0)] + verts[1:], faces), "non-finite vertex")
        refused((verts, faces), "transformed vertex", component='transform="1e308 0 0 0 1 0 0 0 1 0 0 0"')


def test_impossible_parts_skip_raster_and_park_in_order():
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        bed = [(0, 0), (100, 0), (100, 100), (0, 100)]
        meshes = [box(0, 0, 500, 500), box(0, 0, 5, 600), box(0, 0, 115, 4)]
        for mixed in (False, True):
            order = [1, 0] + ([2] if mixed else [])
            simple_project(src, meshes, [(i, tf(0, 0, 0)) for i in order], {})
            with patch.object(sa, "_base_raster", wraps=sa._base_raster) as raster:
                report = sa.arrange_3mf(src, dst, sa.Params(step=45, fill=not mixed), bed)
                assert raster.call_count == int(mixed)
            assert report["unplaced"] == ["object 1", "object 2"] and report["placed"] == int(mixed)
            pkg = sa.Package(dst)
            first, second, *_ = pkg.items()
            assert np.allclose(sa._xy_box(first)[0], (505, 110))
            assert np.allclose(sa._xy_box(second)[0], (0, 110))
            pkg.close()
            dst.unlink()


def test_oversized_parking_and_pattern_selection():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        bed = [(0, 0), (100, 0), (100, 100), (0, 100)]
        meshes = [box(0, 0, w, h) for w, h in [(150, 150), (20, 20), (5, 160), (60, 15)]]
        # The oversized square parks first but cannot displace the six-bar pattern.
        for order, parked in [
            ([1] * 20 + [0], [(20, 0), (16, 155), (17, 180), (18, 205), (19, 230)]),
            ([2, 0], [(1, 0), (0, 155)]),
            ([0] + [3] * 6, [(0, 0)]),
        ]:
            simple_project(src, meshes, [(i, tf(0, 0, 0)) for i in order], {})
            report = sa.arrange_3mf(src, dst, sa.Params(step=90, res=1, spacing=2, refine=False), bed)
            assert report["placed"] == len(order) - len(parked)
            assert report["unplaced"] == [f"object {order[i] + 1}" for i, _ in parked]
            boxes = xy_boxes(dst)
            for i, x in parked:
                assert np.allclose(boxes[i][0], (x, 110))
            for i, (lo, hi) in enumerate(boxes):
                for a, b in boxes[:i]:
                    assert np.any(hi + 2 <= a) or np.any(b + 2 <= lo)
            dst.unlink()


def test_cancel_during_read_raster_and_parking():
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        for size, code, count in [(5, "read", 4), (5, "footprint", 2), (500, "footprint", 3)]:
            simple_project(src, [box(0, 0, size, size)], [(0, tf(0, 0, 0))] * 2, {})
            calls = []

            def stop(i, n, phase):
                calls.append(phase.code)
                if calls.count(code) == count:
                    raise sa.Cancelled()

            with patch.object(sa, "CHECK_EVERY", 0), patch.object(sa.Image, "new", wraps=sa.Image.new) as new:
                expect_error(lambda: sa.arrange_3mf(src, dst, progress=stop), exc=sa.Cancelled)
                assert all(call.args[0] != "L" for call in new.call_args_list)
            assert not dst.exists()


def test_malformed_and_incomplete_projects_are_refused_with_their_cause():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        with zipfile.ZipFile(src, "w") as z:  # no 3D model part at all
            z.writestr("Metadata/project_settings.config", "{}")
        assert expect_error(lambda: sa.Package(src), "no 3D model").code == "no_model"
        raw_project(src, f'<model unit="millimeter" {CORE_NS}><resources/></model>')  # no <build>
        pkg = sa.Package(src)
        assert expect_error(pkg.items, "no <build>").code == "no_build"
        pkg.close()
        raw_project(src, f'<model unit="millimeter" {CORE_NS}><resources/><build/></model>',
                    {"Metadata/model_settings.config": "<config><object id='1'>"})  # truncated: not a prefix problem
        expect_error(lambda: sa.Package(src), exc=sa.ET.ParseError)
        # an item whose object is not in the file
        raw_project(src, f'<model unit="millimeter" {CORE_NS}><resources/><build><item objectid="9"/></build></model>')
        pkg = sa.Package(src)
        expect_error(pkg.items, "object 9 not found")
        pkg.close()
        expect_error(lambda: sa.Package(Path(d, "missing.3mf")), exc=FileNotFoundError)


def test_items_without_transform_modifiers_and_empty_meshes_are_read():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        modifier = mesh_xml(2, box(0, 0, 5, 5))
        empty = '<object id="3" type="model"><mesh><vertices/><triangles/></mesh></object>'
        parent = ('<object id="4" type="model"><components><component objectid="1"/>'
                  '<component objectid="2"/><component objectid="3"/></components></object>')
        main = (f'<model unit="millimeter" {CORE_NS}><resources>{mesh_xml(1, box(0, 0, 10, 10))}{modifier}{empty}'
                f'{parent}</resources><build><item objectid="4"/></build></model>')
        settings = ('<config><object id="4"><part id="1" subtype="normal_part"/><part id="2" subtype="modifier_part"/>'
                    '<part id="3"/></object></config>')  # no name: "object 4"
        raw_project(src, main, {"Metadata/model_settings.config": settings})
        pkg = sa.Package(src)
        [it] = pkg.items()
        assert np.array_equal(it.transform, np.eye(4)) and it.name == "object 4"
        assert len(it.parts) == 1 and it.filaments == {1} and not it.painted, it  # modifier and empty mesh skipped
        assert pkg.clearance(1) == 0.0 and pkg.prime_tower(1, [it]) is None
        pkg.close()


def test_print_by_object_clearance_reads_lists_and_empty_values():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        for value, want in (([], 0.0), (["12", "30"], 30.0), ("", 0.0), (None, 0.0), ("7.5", 7.5)):
            simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 20, 20))],
                           {"print_sequence": "by object", "extruder_clearance_radius": value})
            pkg = sa.Package(src)
            assert pkg.clearance(1) == want, (value, pkg.clearance(1))
            pkg.close()


def test_prime_tower_without_a_position_reserves_nothing():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 20, 20))], {"enable_prime_tower": "1"})
        pkg = sa.Package(src)
        it = pkg.items()[0]
        it.filaments = {1, 2}
        assert pkg.prime_tower(1, [it]) is None  # no wipe_tower_x / _y
        pkg.close()


def test_writing_into_an_empty_build_and_items_without_transform():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        raw_project(src, f'<model unit="millimeter" {CORE_NS}><resources>{mesh_xml(1, box(0, 0, 5, 5))}</resources>'
                         f'<build /></model>')
        pkg = sa.Package(src)
        pkg.write(dst, {}, [("1", np.eye(4))])
        out = sa.Package(dst)
        assert [it.object_id for it in out.items()] == ["1"]
        out.close()
        raw_project(src, f'<model unit="millimeter" {CORE_NS}><resources>{mesh_xml(1, box(0, 0, 5, 5))}</resources>'
                         f'<build><item objectid="1"/></build></model>')
        pkg = sa.Package(src)
        moved = np.eye(4)
        moved[:2, 3] = (7, 8)
        pkg.write(dst, {0: moved})
        out = sa.Package(dst)
        assert np.allclose(out.items()[0].transform, moved)
        out.close()


def test_plate_instances_need_the_plate_in_the_list():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        make_project(src)
        pkg = sa.Package(src)
        text = pkg._text("Metadata/model_settings.config")
        assert expect_error(lambda: pkg._add_plate_instances(text, [("2", np.eye(4))], 5), "plate 5").code == "plate_missing"
        assert pkg._add_plate_instances("<config/>", [("2", np.eye(4))], 5) == "<config/>"  # no plate list: plate 1
        pkg.close()


def test_output_that_appears_while_writing_is_not_overwritten():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        pkg = sa.Package(src)
        real = pkg.zip.close

        def close_and_race():
            real()
            pkg.zip.close = real  # once: another program saves the same name while the copy is written
            dst.write_bytes(b"someone else")
        pkg.zip.close = close_and_race
        expect_error(lambda: pkg.write(dst, {}, overwrite=False), "already exists", exc=FileExistsError)
        assert dst.read_bytes() == b"someone else" and [p.name for p in Path(d).iterdir() if p.suffix == ".tmp"] == []


def test_no_clobber_publication_races_and_unsupported_filesystems():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        make_project(src)
        gate, results = threading.Barrier(2, timeout=10), []
        link, replace = sa.os.link, Path.replace
        def concurrent_link(source, target):
            gate.wait()
            link(source, target)
        def late_writer(path, target):
            if target == dst:
                dst.write_bytes(b"earlier file")
            return replace(path, target)
        def writer(i):
            matrix = np.eye(4)
            matrix[0, 3] = i
            try:
                sa.Package(src).write(dst, {0: matrix}, overwrite=False)
                results.append(i)
            except FileExistsError:
                results.append(None)
        try:
            sa.os.link, Path.replace = concurrent_link, late_writer
            workers = [threading.Thread(target=writer, args=(i,)) for i in (15, 25)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(20)
            assert len(results) == 2 and results.count(None) == 1, results
            out = sa.Package(dst)
            assert out.items()[0].transform[0, 3] == next(i for i in results if i)
            out.close()
            dst.unlink()
            def denied(*_):
                raise OSError("links unsupported")
            sa.os.link = denied
            expect_error(lambda: sa.Package(src).write(dst, {}, overwrite=False), "unsupported", exc=OSError)
            assert not dst.exists() and not list(Path(d).glob("*.tmp"))
        finally:
            sa.os.link, Path.replace = link, replace
        dst.write_bytes(b"replace me")
        sa.Package(src).write(dst, {})
        assert zipfile.is_zipfile(dst)


def test_plan_refuses_an_empty_plate_and_a_bed_smaller_than_the_grid():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        raw_project(src, f'<model unit="millimeter" {CORE_NS}><resources>{mesh_xml(1, box(0, 0, 5, 5))}</resources>'
                         f'<build><item objectid="1" printable="0"/></build></model>')
        assert expect_error(lambda: sa.plan_3mf(src, sa.Params()), "no printable").code == "plate_empty"
        simple_project(src, [box(0, 0, 0.5, 0.5)], [(0, tf(0, 0, 0))],
                       {"printable_area": ["0x0", "0.8x0", "0.8x0.8", "0x0.8"]})
        e = expect_error(lambda: sa.plan_3mf(src, sa.Params(spacing=0, res=0.5)), "smaller than")
        assert e.code == "bed_small" and e.args_ == {"res": 0.5}


def test_geometry_helpers_at_their_limits():
    flat = [(np.array([[0.0, 0, 0], [1, 1, 0], [2, 2, 0]]), np.array([[0, 1, 2]]))]
    assert sa._hull_parts(flat) is flat  # a line has no hull to fill
    m = np.array([[True, False], [False, False]])
    out = sa._dilate(m, 0)
    assert np.array_equal(out, m) and out is not m
    assert sa._plate_of(sa.Item(0, "1", np.eye(4)), sa.DEFAULT_BED, 1) is None  # no parts: on no plate
    origin, blocked = sa._bed_grid([(0, 0), (10, 0), (10, 10), (0, 10)], [[(0, 0), (4, 0), (4, 4), (0, 4)]], 1.0)
    assert blocked[1, 1] and not blocked[7, 7]  # the excluded corner is blocked, the rest is free
    assert sa._mat_from_3mf(None).tolist() == np.eye(4).tolist()



def bed_of(settings: dict):
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 5, 5)], [(0, tf(0, 0, 0))], settings)
        pkg = sa.Package(src)
        try:
            return pkg.bed()
        finally:
            pkg.close()


def test_exclude_areas_are_read_like_orcaslicer():
    """OrcaSlicer reads bed_exclude_area four points at a time ("exclude areas are always rectangle"). A point list
    that is not whole rectangles (Anycubic Kobra 3: outer plus inner ring) stays one polygon."""
    square = ["0x0", "200x0", "200x200", "0x200"]
    _, ex = bed_of({"printable_area": square,
                    "bed_exclude_area": ["0x0", "10x0", "10x10", "0x10", "100x100", "110x100", "110x110", "100x110"]})
    assert ex == [[(0, 0), (10, 0), (10, 10), (0, 10)], [(100, 100), (110, 100), (110, 110), (100, 110)]], ex
    origin, blocked = sa._bed_grid([(0, 0), (200, 0), (200, 200), (0, 200)], ex, 1.0)
    assert not blocked[50, 50]  # no diagonal band between the two rectangles
    # These rectangles have equal and opposite signed areas. Only their individual areas matter.
    _, opposite = bed_of({"printable_area": square, "bed_exclude_area":
                          ["0x0", "10x0", "10x10", "0x10", "0x60", "10x60", "10x50", "0x50"]})
    assert len(opposite) == 2 and opposite[1] == [(0, 60), (10, 60), (10, 50), (0, 50)]
    kobra = "0x0,255x0,255x255,0x255,0x0,2x2,2x253,253x253,253x2,2x2".split(",")
    _, ex = bed_of({"printable_area": ["0x0", "255x0", "255x255", "0x255"], "bed_exclude_area": kobra})
    assert len(ex) == 1 and len(ex[0]) == 10, ex
    assert bed_of({"printable_area": square, "bed_exclude_area": ["0x0"]})[1] == []


def test_malformed_beds_and_clearances_never_write_output():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        invalid = {"printable_area": [[], None, ["0x0", "40x0"], ["0x0", "40x0", "40x40", "0xnan"],
                                      ["0x0", "10x10", "20x20"], ["0x0", "40x0x1", "0x40"],
                                      ["0x0", "40x40", "0x40", "40x0"], ["0x0", "35x40", "0x40", "40x0"],
                                      ["0x0", "40x0", "20x0", "20x40", "0x40"]],
                   "extruder_clearance_radius": [["NaN", "15"], ["15", "-1"], -2, True, "Inf", [None, "9"]],
                   "extruder_clearance_max_radius": [float("inf"), False, "nan"]}
        for key, values in invalid.items():
            for value in values:
                cfg = {**rectangle(50, 50), "print_sequence": "by object", key: value}
                simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5)), (0, tf(0, 15, 5))], cfg)
                error = expect_error(lambda: sa.arrange_3mf(src, dst, sa.Params(step=0, spacing=1)), key)
                assert error.code == "bad_settings" and error.args_ == {"key": key} and not dst.exists()
        assert bed_of({"printable_area": ["-20x-10", "20x-10", "20x10", "-20x10"]})[0][0] == (-20, -10)
        assert bed_of({"printable_area": ["0x0", "20x0", "20x10", "0x10", "0x0"]})[0]
        for data in (b"null", b"[]", b"not json", b""):
            simple_project(src, [box(0, 0, 5, 5)], [(0, tf(0, 0, 0))], rectangle(32, 32))
            rewrite_entry(src, "Metadata/project_settings.config", lambda _: data)
            error = expect_error(lambda: sa.arrange_3mf(src, dst, sa.Params(step=0)), "project_settings")
            assert error.code == "bad_settings" and not dst.exists()


def test_unreadable_printer_settings_are_a_named_cause():
    """A malformed bed or clearance value says which setting, not a bare Python error."""
    for settings, key in (({"printable_area": ["0x0", "ax0", "60x60", "0x60"]}, "printable_area"),
                          ({"printable_area": ["0x0", "60x0", "60x60", "0x60"], "print_sequence": "by object",
                            "extruder_clearance_radius": "wide"}, "extruder_clearance_radius")):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "in.3mf")
            simple_project(src, [box(0, 0, 5, 5)], [(0, tf(0, 5, 5))], settings)
            e = expect_error(lambda: sa.plan_3mf(src, sa.Params()), key)
            assert e.code == "bad_settings" and e.args_ == {"key": key}, (e.code, e.args_)


def test_only_the_area_every_extruder_reaches_is_used():
    """Bambu Lab H2D: each nozzle reaches part of the 350 mm bed; OrcaSlicer arranges on the shared area."""
    bed = ["0x0", "350x0", "350x320", "0x320"]
    poly, ex = bed_of({"printable_area": bed,
                       "extruder_printable_area": ["0x0,325x0,325x320,0x320", "25x0,350x0,350x320,25x320"]})
    assert poly == [(0, 0), (350, 0), (350, 320), (0, 320)]  # the plate itself keeps its size
    origin, blocked = sa._bed_grid(poly, ex, 1.0)
    assert blocked[160, 10] and blocked[160, 340] and not blocked[160, 175], "strips one nozzle cannot reach are blocked"
    _, ex = bed_of({"printable_area": bed,  # no overlap: the whole bed, as in OrcaSlicer
                    "extruder_printable_area": ["0x0,100x0,100x320,0x320", "200x0,350x0,350x320,200x320"]})
    assert ex == []
    _, ex = bed_of({"printable_area": bed, "extruder_printable_area": ["0x0,350x0,350x320,0x320"]})
    assert ex == []  # one extruder reaching the whole bed adds nothing
    for odd in ([""], ["", ""], ["0x0,325x0,325x320"], ["0,1,2,3"]):  # empty or not rectangles: ignored, as before
        assert bed_of({"printable_area": bed, "extruder_printable_area": odd})[1] == [], odd


def test_command_line_refuses_conflicting_or_malformed_options():
    import contextlib
    import io
    import runpy

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "in.3mf"), Path(d, "out.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], {})
        argv, err = sys.argv, io.StringIO()
        try:
            for extra, says in ((["--auto", "--step", "15"], "--auto"), (["--auto", "--res", "1"], "--auto"),
                                (["--bed", "wide"], "--bed"), *[([f"--bed={size}"], "--bed")
                                 for size in ("-40x40", "40x-1", "0x40", "40x0", "nanx40", "40xinf")]):
                sys.argv = ["shape_arrange.py", str(src), str(dst), "--bed", "60x40", *extra]
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    try:
                        runpy.run_path(str(Path(sa.__file__)), run_name="__main__")
                    except SystemExit as e:
                        assert e.code == 2, (extra, e.code)
                    else:
                        raise AssertionError(f"{extra} was accepted")
                assert says in err.getvalue() and "Traceback" not in err.getvalue(), err.getvalue()
                assert not dst.exists()
                err.seek(0), err.truncate()
        finally:
            sys.argv = argv


def test_command_line_arranges_fills_and_draws_a_preview():
    import contextlib
    import io
    import runpy

    with tempfile.TemporaryDirectory() as d:
        src, dst, png = Path(d, "in.3mf"), Path(d, "out.3mf"), Path(d, "out.png")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], {})  # no printer settings: --bed says
        argv, out, err = sys.argv, io.StringIO(), io.StringIO()
        try:
            for extra in ([], ["--auto"]):
                sys.argv = ["shape_arrange.py", str(src), str(dst), "--bed", "60x40", "--fill", "--copies", "3",
                            "--preview", str(png), *extra]
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    runpy.run_path(str(Path(sa.__file__)), run_name="__main__")
                report = json.loads(out.getvalue())
                out.seek(0), out.truncate()
                assert report["placed"] == 1 and report["added"] == 3 and report["output"] == str(dst), report
                assert Image.open(png).size == (180, 120) and "Footprint" in err.getvalue()
        finally:
            sys.argv = argv



def test_copies_may_be_a_whole_float_but_nothing_else():
    assert sa.check_params(sa.Params(fill=True, copies=10.0)).copies == 10
    assert type(sa.check_params(sa.Params(fill=True, copies=10.0)).copies) is int
    for bad in (10.5, True, math.nan, math.inf, -math.inf, 0.0, 301.0, "10", None):
        e = expect_error(lambda: sa.check_params(sa.Params(fill=True, copies=bad)), "copies")
        assert e.code == "bad_copies", bad


def test_settings_that_are_not_numbers_are_explained():
    def project(settings):
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 20, 20))], {}, settings)
        return src

    with tempfile.TemporaryDirectory() as d:
        for settings, key in (
            ('<config><plate><metadata key="plater_id" value="abc"/></plate></config>', "plater_id"),
            ('<config><plate><metadata key="plater_id" value="1"/><model_instance><metadata key="object_id" value="1"/>'
             '<metadata key="instance_id" value="x"/></model_instance></plate></config>', "instance_id"),
            ('<config><plate><metadata key="plater_id" value="1"/><model_instance><metadata key="object_id" value="1"/>'
             '<metadata key="instance_id"/></model_instance></plate></config>', "instance_id"),
            ('<config><object id="1"><metadata key="extruder" value="red"/><part id="1"/></object></config>', "extruder"),
            ('<config><object id="1"><part id="1"><metadata key="extruder" value="2.5"/></part></object></config>',
             "extruder"),
        ):
            src = project(settings)
            e = expect_error(lambda: sa.plan_3mf(src, sa.Params()), key)
            assert isinstance(e, sa.PlanError) and e.code == "bad_settings", (key, e)
            why, nxt = sa.error_en(sa.error_args(e))
            assert "not a number" in why and nxt.startswith("Save the project again"), why



def test_public_fill_keeps_eighteen_tiles_clear_of_the_prime_tower():
    """Exercise project read, tower reservation, planner and written 3MF, not just nest()."""
    from test_packing import check_layout, rect
    cfg = {'printable_area': ['0x0', '270x0', '270x270', '0x270'],
           'enable_prime_tower': '1', 'wipe_tower_x': ['5'], 'wipe_tower_y': ['228'],
           'prime_tower_width': '29', 'prime_tower_brim_width': '3', 'layer_height': '0.2'}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, 'input.3mf'), Path(d, 'output.3mf')
        simple_project(src, [box(0, 0, 48, 69)], [(0, tf(0, 50, 50))], cfg, filament_settings(1))
        with zipfile.ZipFile(src) as z:
            files = {n: z.read(n) for n in z.namelist()}
        files['3D/3dmodel.model'] = files['3D/3dmodel.model'].replace(b'<triangle ', b'<triangle paint_color="0C" ', 1)
        with zipfile.ZipFile(src, 'w') as z:
            for name, data in files.items():
                z.writestr(name, data)
        original = src.read_bytes()
        report = sa.arrange_3mf(src, dst, sa.Params(spacing=2, res=0.5, step=90, fill=True))
        assert report['placed'] == 1 and report['added'] == 17 and report['unplaced'] == [], report
        assert report['prime_tower'] and src.read_bytes() == original
        pkg = sa.Package(dst)
        try:
            items = pkg.items()
            assert len(items) == 18 and len({it.index for it in items}) == 18
            pieces = [[v[:4, :2]] for it in items for v, _ in it.parts]
            check_layout(pieces, 2, [rect(2, 225, 37, 260)], bed=270)
        finally:
            pkg.close()

def _edge_gap(path, w, h):
    """Smallest distance from any arranged part to the bed edge, and how many parts there are."""
    items = sa.Package(path).items()
    boxes = [sa._xy_box(it) for it in items]
    return min(min(lo[0], lo[1], w - hi[0], h - hi[1]) for lo, hi in boxes), len(items)


def test_bed_edge_margin_keeps_parts_away_from_every_edge():
    """`margin` (skirts, brims) insets the usable bed on all sides, on top of the spacing; 0 changes nothing."""
    settings = {"printable_area": ["0x0", "100x0", "100x80", "0x80"]}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 50, 40))], settings)
        base = sa.Params(spacing=2, step=90, fill=True)
        out0, out1, out8 = (Path(d, f"out{m}.3mf") for m in ("0", "1", "8"))
        sa.arrange_3mf(src, out0, base)
        sa.arrange_3mf(src, out1, sa.replace(base, margin=0.0))
        assert out0.read_bytes() == out1.read_bytes(), "margin 0 must leave the layout unchanged"
        gap0, n0 = _edge_gap(out0, 100, 80)
        assert gap0 < 8, gap0  # without a margin, the fill comes close to the edge
        report = sa.arrange_3mf(src, out8, sa.replace(base, margin=8.0))
        gap8, n8 = _edge_gap(out8, 100, 80)
        assert gap8 >= 8 + 2 - 1e-6, gap8  # margin plus the spacing kept from the edge
        assert n8 < n0 and report["added"] == n8 - 1 and not report["unplaced"], (n0, n8, report)


def test_bed_edge_margin_out_of_range_has_its_own_cause():
    for margin in (-1, 50.5, math.nan, math.inf, "5", True, None):
        try:
            sa.check_params(sa.Params(margin=margin))
        except sa.PlanError as e:
            assert e.code == "bad_margin" and e.args_ == {"max": 50.0}, (margin, e.code, e.args_)
            why, nxt = sa.error_en(sa.error_args(e))
            assert why == "The bed edge margin must be a number from 0 to 50 mm.", why
        else:
            raise AssertionError(f"margin {margin!r} was accepted")
    for margin in (0, 0.0, 12.5, 50):
        assert sa.check_params(sa.Params(margin=margin)).margin == margin
    settings = {"printable_area": ["0x0", "60x0", "60x40", "0x40"]}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.3mf")
        simple_project(src, [box(0, 0, 10, 10)], [(0, tf(0, 5, 5))], settings)
        try:  # half the short side is 20 mm: the 2 mm spacing leaves 18 mm for the margin
            sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(spacing=2, step=90, margin=18))
        except sa.PlanError as e:
            assert e.code == "margin_large" and e.args_ == {"margin": 18, "limit": 18}, (e.code, e.args_)
            why, nxt = sa.error_en(sa.error_args(e))
            assert "18 mm" in why and nxt == "Enter a margin below 18 mm, or a smaller spacing, and try again.", nxt
        else:
            raise AssertionError("an 18 mm margin with 2 mm spacing on a 60 x 40 bed was accepted")
        report = sa.arrange_3mf(src, Path(d, "out.3mf"), sa.Params(spacing=2, step=90, margin=3))
        assert report["placed"] == 1, report


if __name__ == "__main__":
    test_bed_edge_margin_keeps_parts_away_from_every_edge()
    test_bed_edge_margin_out_of_range_has_its_own_cause()
    test_malformed_beds_and_clearances_never_write_output()
    test_sparse_tower_coordinates_keep_the_selected_plate_index()
    test_fill_uses_placed_originals_and_separates_same_named_objects()
    test_cross_plate_obstacles_do_not_move_or_overlap()
    test_nearly_equal_scales_do_not_share_masks_or_lattice_spots()
    test_wrapped_transforms_and_config_quotes_survive_fill()
    test_broken_final_xml_is_never_published()
    test_no_clobber_publication_races_and_unsupported_filesystems()
    test_a_locked_plate_is_not_arranged()
    test_unreadable_printer_settings_are_a_named_cause()
    test_command_line_refuses_conflicting_or_malformed_options()
    test_exclude_areas_are_read_like_orcaslicer()
    test_only_the_area_every_extruder_reaches_is_used()
    test_plate_beyond_1_without_plate_list_is_refused()
    test_bad_project_setting_is_not_reported_as_bad_spacing()
    test_spacing_too_large_for_the_bed_is_refused_quickly()
    test_by_object_clearance_is_kept_between_convex_hulls()
    test_parts_that_do_not_fit_are_parked_clear_of_parts_already_parked()
    test_bad_rotation_step_and_grid_have_their_own_cause()
    test_fill_stops_at_the_requested_number_of_copies()
    test_spacing_limit_names_the_extruder_clearance_when_it_set_the_spacing()
    test_instances_follow_their_position_not_a_stale_plate_list()
    test_instances_with_their_own_transforms_never_overlap()
    test_rotated_prime_tower_matches_orca_corners()
    test_prime_tower_brim_auto_zero_and_invalid()
    test_fill_takes_turns_between_models_on_the_pattern_path()
    test_non_millimetre_unit_is_rejected_before_writing()
    test_prefixed_build_section_is_arranged_and_filled()
    test_ambiguous_prefixed_build_is_refused()
    test_refine_keeps_rotation_disabled()
    test_invalid_parameters_and_config_are_rejected_early()
    test_write_failure_keeps_earlier_output_and_leaves_no_partial_file()
    test_public_fill_keeps_eighteen_tiles_clear_of_the_prime_tower()
    test_interlocking_combs_fit_on_plate_2()
    test_crowded_plate_spacing_zero_with_obstacle()
    test_auto_mode_refines_to_fit_tight_interlock()
    test_overhangs_block_space_at_every_height()
    test_by_object_sequence_keeps_extruder_clearance()
    test_fill_plate_adds_registered_copies_without_overlap()
    test_identical_brackets_tile_in_a_repeating_pattern()
    test_pattern_never_adds_unasked_copies_or_drops_originals()
    test_prime_tower_is_kept_free_with_two_filaments()
    test_single_filament_plate_has_no_tower()
    test_painted_part_needs_a_tower()
    test_missing_plate_is_an_error()
    test_text_and_svg_parts_with_an_undeclared_prefix_are_read()
    test_fill_stopped_by_the_copy_limit_sits_in_the_middle()
    test_invalid_geometry_never_writes_a_copy()
    test_impossible_parts_skip_raster_and_park_in_order()
    test_oversized_parking_and_pattern_selection()
    test_cancel_during_read_raster_and_parking()
    test_malformed_and_incomplete_projects_are_refused_with_their_cause()
    test_items_without_transform_modifiers_and_empty_meshes_are_read()
    test_print_by_object_clearance_reads_lists_and_empty_values()
    test_prime_tower_without_a_position_reserves_nothing()
    test_writing_into_an_empty_build_and_items_without_transform()
    test_plate_instances_need_the_plate_in_the_list()
    test_output_that_appears_while_writing_is_not_overwritten()
    test_plan_refuses_an_empty_plate_and_a_bed_smaller_than_the_grid()
    test_geometry_helpers_at_their_limits()
    test_command_line_arranges_fills_and_draws_a_preview()
    test_copies_may_be_a_whole_float_but_nothing_else()
    test_settings_that_are_not_numbers_are_explained()
    print("ok")
