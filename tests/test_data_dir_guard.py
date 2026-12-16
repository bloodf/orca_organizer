"""A source checkout is never taken for OrcaSlicer's data folder.

The owner's checkout root is itself a folder named orca_plugins, like OrcaSlicer's <data dir>/orca_plugins, so a
walk-up from a path in the checkout would take the checkout's parent for the data dir and write <parent>/organizer/...
Organizer derives no data folder at all (its mesh entry is memory only, root ""), and everything it writes stays in
plugin.storage(). This proves both against this checkout, and that a real install layout still resolves.

Run: uv run --python 3.12 --with numpy --with pillow python tests/test_data_dir_guard.py
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import test_plugin as tp  # noqa: E402  the stub orca host and its helpers
import test_shape_arrange as t  # noqa: E402


def checkout_parent():
    """The parent of the nearest orca_plugins folder above this checkout (None when there is none)."""
    return next((p.parent for p in [ROOT, *ROOT.parents] if p.name == "orca_plugins"), None)


def snapshot(parent):
    """The names in `parent` (a leak adds one) and the mtimes of everything under <parent>/organizer and
    <parent>/orca_organizer (a leak writes there). Not the siblings' mtimes: other work in them must not fail this."""
    if parent is None:
        return {}
    seen = {name: None for name in os.listdir(parent)}
    for name in ("organizer", "orca_organizer"):
        for base, dirs, files in os.walk(parent / name):
            for n in dirs + files:
                path = os.path.join(base, n)
                seen[path] = os.stat(path).st_mtime_ns
    return seen


def test_a_storage_path_in_a_real_data_dir_resolves_to_it():
    mesh = t.sa._mesh_module()
    with tempfile.TemporaryDirectory() as d:
        data = Path(d) / "OrcaSlicer"
        (data / "system").mkdir(parents=True)  # OrcaSlicer makes it at startup, before any plugin loads
        for storage in (["orca_organizer"], ["_subscribed", "u", "organizer", "__whl_extracted__", "shape_arrange"],
                        ["plugin_data", "organizer"], ["plugin_data", "_subscribed", "u", "organizer"]):
            path = data.joinpath("orca_plugins", *storage)
            path.mkdir(parents=True)
            assert Path(mesh.data_root(str(path))).resolve() == data.resolve(), storage


def flow(tmp: Path):
    """Load, the tab, one Arrange, a mesh beat, unload, with the host's storage at <tmp>/storage."""
    project = tmp / "proj.3mf"
    t.make_project(project)
    sa, log, _, _, ui = tp.load(tmp, project)
    page = tp.page_of(sa, log)
    try:
        page.get_ui()
        m = sa._mesh_state["mesh"]
        assert m.root == "" and m._presence_path(sa.MESH_ID) == "", "memory-only mesh: no data folder"
        assert Path(sa._storage_path()).resolve().is_relative_to(tmp.resolve()), sa._storage_path()
        page.on_message({**tp.selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        tp.drive_page(page, log, lambda: job.state == "done", ui)
        m.beat()
    finally:
        page.on_unload()


def test_the_plugin_derives_no_data_dir_and_writes_nothing_next_to_the_checkout():
    parent = checkout_parent()
    before = snapshot(parent)
    with tempfile.TemporaryDirectory() as d:
        flow(Path(d))
    assert snapshot(parent) == before


def test_storage_in_a_checkout_named_orca_plugins_writes_only_inside_it():
    """The bug's layout, wherever the suite runs: storage below an orca_plugins folder with no system/ beside it."""
    with tempfile.TemporaryDirectory() as d:
        top = Path(d)
        tmp = top / "orca_plugins" / "orca_organizer"
        tmp.mkdir(parents=True)
        flow(tmp)
        assert [p.name for p in top.iterdir()] == ["orca_plugins"], list(top.iterdir())
        assert [p.name for p in (top / "orca_plugins").iterdir()] == ["orca_organizer"]


if __name__ == "__main__":
    test_a_storage_path_in_a_real_data_dir_resolves_to_it()
    test_the_plugin_derives_no_data_dir_and_writes_nothing_next_to_the_checkout()
    test_storage_in_a_checkout_named_orca_plugins_writes_only_inside_it()
    print("ok")
