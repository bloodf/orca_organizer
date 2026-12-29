"""Plugin glue against a stub `orca` module: UI-thread export, worker nesting, UI-thread finish,
plus the job lifecycle: close/reopen, cancel, failed writes, earlier results kept.

Run: uv run --python 3.12 --with numpy --with pillow python tests/test_plugin.py

Races are driven with events (a gate inside the nesting call), never with sleeps.
Every wait has a deadline, so a broken finish fails the test instead of hanging it.
"""

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_shape_arrange as t  # noqa: E402  builds projects; import before the stub is fine

DEADLINE = 60.0


def install_stub(tmp: Path, project: Path, pages: bool = True, base_hooks: bool = True,
                 page_register_fails: bool = False):
    """`pages=False` is a host without Pages; `base_hooks=False` a Pages base without on_load/on_unload."""
    ui_thread = threading.get_ident()
    log = {"export_thread": None, "exports": [], "posts": [], "perms": None, "panels": [],
           "project": project, "project_path": str(tmp / "My Project.3mf"), "plate_index": 1,
           "objects": 3, "caps": [], "page_posts": [], "hooks": [], "lang": "pt_BR"}

    class Panel:
        def __init__(self, on_message, **_):
            self.on_message = on_message
            self.open = True
            self.done = threading.Event()
            log["panels"].append(self)

        def post(self, msg):
            if not self.open:  # a closed page drops messages, relays included
                return
            log["posts"].append(msg)
            # the real page relays {"relay": ...} back as a message on the UI thread;
            # emulate by queueing it for the "UI loop" below
            if msg.get("relay"):
                pending.append((self, {"action": msg["relay"], "job": msg["job"]}))
            if msg.get("done"):
                self.done.set()

        def is_open(self):
            return self.open

        def show(self):
            pass

        def close(self):
            self.open = False

    class Plater:
        project_path = property(lambda self: log["project_path"])

        def is_project_dirty(self):
            return log.get("dirty", False)

        def export_3mf_copy(self, path):
            log["export_thread"] = threading.get_ident()
            log["exports"].append(Path(path))
            shutil.copy(log["project"], path)

    def storage():
        # Like OrcaSlicer 2.5: only answered inside a plugin callback (here: while registering), never from a
        # panel or page message, where the real host raises this exact error.
        if not log.get("in_callback"):
            raise RuntimeError("plugin.storage() must be called from a plugin callback")
        return str(tmp / "storage")

    def app_info():
        if threading.get_ident() != ui_thread:
            raise RuntimeError("app_info must be called on the main thread")
        return {"version": "2.5.3", "build": "", "mode": "release", "language": log["lang"] or "",
                "app_config_version": "2.5.3"}

    pending = []
    orca = types.ModuleType("orca")
    orca.base = object
    orca.plugin = lambda c: log.setdefault("plugin", c)

    def register(c):
        if page_register_fails and c.__name__ == "OrganizerPage":
            raise ValueError("Pages is not available in this host")
        log["caps"].append(c)

    orca.register_capability = register
    orca.request_permissions = lambda **kw: log.update(perms=kw)
    orca.script = types.SimpleNamespace(ScriptPluginCapabilityBase=object)
    orca.ExecutionResult = types.SimpleNamespace(success=lambda m: m)
    orca.host = types.SimpleNamespace(
        model=lambda: types.SimpleNamespace(current_plate_index=log["plate_index"],  # 0-based
                                            objects=lambda: list(range(log["objects"]))),
        plater=lambda: Plater(),
        plugin=types.SimpleNamespace(storage=storage),
        # OrcaSlicer 2.5.x: the language is a key of app_info(), which only answers on the UI thread
        # (PluginHostApp.cpp require_main_thread). There is no app_language() in any released build.
        app_info=lambda: app_info(),
        ui=types.SimpleNamespace(create_dock_panel=lambda **kw: Panel(**kw)),
    )
    if pages:
        class PagesBase:
            def post_message(self, data):  # the host's bridge to orca.onMessage
                log["page_posts"].append((dict(data), threading.get_ident()))

        if base_hooks:
            # Like OrcaSlicer's pybind11 base: on_load/on_unload are C++ virtuals, so calling the base from an
            # override dispatches back to the override. The real host recurses until the stack overflows.
            def virtual(name):
                def hook(self):
                    log["hooks"].append("base " + name)
                    if len(log["hooks"]) > 20:
                        raise AssertionError("base %s re-entered the override: infinite recursion" % name)
                    getattr(type(self), name)(self)
                return hook

            PagesBase.on_load = virtual("on_load")
            PagesBase.on_unload = virtual("on_unload")
        orca.pages = types.SimpleNamespace(PagesPluginCapabilityBase=PagesBase)
    sys.modules["orca"] = orca
    return log, pending, ui_thread


def load(tmp: Path, project: Path, **host):
    log, pending, ui_thread = install_stub(tmp, project, **host)
    sys.modules.pop("shape_arrange", None)
    import shape_arrange as sa

    opened = []
    sa._open_in_orca = lambda p: (opened.append((p, threading.get_ident())), True)[1]
    log["in_callback"] = True
    log["plugin"]().register_capabilities()
    log["in_callback"] = False
    log["cap"] = log["caps"][0]  # the Script
    log["cap"]().execute()
    return sa, log, pending, opened, ui_thread


def pump(pending, until, deliver=True):
    """The "UI loop": deliver relayed messages on this thread until `until()` holds."""
    end = time.monotonic() + DEADLINE
    while not until():
        assert time.monotonic() < end, "timed out waiting for the plugin"
        while deliver and pending:
            panel, msg = pending.pop(0)
            panel.on_message(msg)
        time.sleep(0.01)


def gate(sa):
    """Hold the worker inside plan_3mf until released. Returns (started, release)."""
    real = sa.plan_3mf
    started, release = threading.Event(), threading.Event()

    def gated(src, p, progress=None, **kw):
        started.set()
        assert release.wait(DEADLINE), "test never released the worker"
        return real(src, p, progress=progress, **kw)

    sa.plan_3mf = gated
    return started, release


def join(job):
    job.thread.join(DEADLINE)
    assert not job.thread.is_alive(), "worker did not stop"


def selection(sa):
    """The plate, opaque project selection and unique request a fresh click sends."""
    form = sa._session._form(sa._context_info())
    return {"plate": form["ctx"]["plate"], "selection": form["selection"], "request": sa.uuid.uuid4().hex}


def outputs(tmp: Path):
    return sorted((tmp / "storage").glob("*.3mf"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_arrange_runs_off_ui_thread_and_finishes_on_it():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui_thread = load(tmp, project)
        panel = sa._panel
        real_write, writers = sa.Package.write, []

        def write(self, *a, **kw):
            writers.append(threading.get_ident())
            return real_write(self, *a, **kw)

        sa.Package.write = write

        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # double click while busy: ignored
        pump(pending, panel.done.is_set)

        final = log["posts"][-1]
        assert final["done"] and final["text"].startswith("Placed 3 objects."), final
        assert any("Placing" in m.get("text", "") for m in log["posts"]), "no progress posted"
        assert log["export_thread"] == ui_thread and len(log["exports"]) == 1
        assert writers and ui_thread not in writers, "rewriting the 3MF must not block the UI thread"
        assert opened and opened[0][1] == ui_thread, "launch must happen on the UI thread"
        out = opened[0][0]
        assert out.name.startswith("My Project-arranged-") and out.exists()
        assert f"Saved as: {out}" in final["text"] and final["path"] == str(out)
        assert sum(1 for m in log["posts"] if m.get("relay")) == 1, "second click started a second job"
        assert not log["exports"][0].exists(), "a finished job keeps no snapshot"


def test_fill_button_adds_copies():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        sa._current_plate = lambda: 1
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "fill", "spacing": 2})
        pump(pending, panel.done.is_set)
        final = log["posts"][-1]["text"]
        assert "Filled the plate with" in final and "block ×" in final, final
        [out] = outputs(tmp)
        pkg = sa.Package(out)
        assert len(pkg.items()) > 4
        pkg.close()


def test_fill_takes_a_copy_limit_from_the_page():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        sa._current_plate = lambda: 1
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "fill", "spacing": 2, "copies": 0})
        assert sa._session.job is None and log["page_posts"][-1][0]["msg"]["cause"] == {"code": "bad_copies", "max": 300}
        page.on_message({**selection(sa), "action": "fill", "spacing": 2, "copies": 2})
        job = sa._session.job
        assert job.p.copies == 2
        drive_page(page, log, lambda: job.state == "done", ui)
        assert job.done_msg["added"] == 2 and job.done_msg["limit"] and job.done_msg["max"] == 2, job.done_msg
        assert "Stopped at the 2-copy limit." in job.summary, job.summary
        page.on_message({**selection(sa), "action": "fill", "spacing": 2})  # no limit sent: as many as fit, up to MAX_COPIES
        assert sa._session.job.p.copies == sa.MAX_COPIES
        drive_page(page, log, lambda: sa._session.job.state == "done", ui)


def test_closed_panel_keeps_the_job_and_reopening_recovers_the_result():
    """C2: closing the panel loses the relay; the reopened panel's hello saves the result (no surprise
    launch), shows its path and can open it. finish is tied to the job id and idempotent."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        started, release = gate(sa)
        first = sa._panel
        first.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        first.close()
        release.set()
        join(job)
        assert not outputs(tmp) and job.stage.exists()
        saved = digest(job.stage)
        assert job.state == "ready" and not pending and not opened, "result must wait, not vanish"

        log["cap"]().execute()  # reopen: a new panel joins the same session
        second = sa._panel
        assert second is not first and second in sa._session.sinks
        second.on_message({"action": "hello"})
        assert first not in sa._session.sinks, "a closed panel is dropped"
        assert job.state == "done" and not opened, "recovery saves but does not launch by itself"
        [out] = outputs(tmp)
        assert digest(out) == saved and not job.stage.exists()
        final = log["posts"][-1]
        assert final["job"] == job.id and final["path"] == str(out) and "Finished while" in final["text"], final

        second.on_message({"action": "finish", "job": job.id})  # duplicate relay: harmless
        second.on_message({"action": "finish", "job": "stale"})
        assert outputs(tmp) == [out] and not opened
        second.on_message({"action": "open", "job": job.id})
        assert [p for p, _ in opened] == [out]

        second.on_message({"action": "hello"})  # reload after done: same state comes back
        sync = log["posts"][-1]
        assert sync["sync"] and sync["job"] == job.id and sync["path"] == str(out) and not sync["busy"], sync


def test_one_job_at_a_time_with_its_own_files_and_earlier_results_kept():
    """C2/C3: a second request while a job runs exports nothing; each job reads its own snapshot and
    writes a new file; the earlier result is never overwritten, even for the same project name."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        one, two = tmp / "one.3mf", tmp / "two.3mf"
        cfg = {"printable_area": ["0x0", "60x0", "60x60", "0x60"]}
        t.simple_project(one, [t.box(0, 0, 10, 10)], [(0, t.tf(0, 0, 0))], cfg)
        t.simple_project(two, [t.box(0, 0, 10, 10)], [(0, t.tf(0, 0, 0))] * 2, cfg)
        sa, log, pending, opened, _ = load(tmp, one)
        sa._current_plate = lambda: 1
        panel = sa._panel
        started, release = gate(sa)
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        a = sa._session.job
        assert started.wait(DEADLINE)
        log["project"] = two  # the user switches project while A runs
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        assert len(log["exports"]) == 1 and sa._session.job is a, "second job started while the first ran"
        assert log["posts"][-1]["sync"] and log["posts"][-1]["busy"]
        release.set()
        pump(pending, lambda: a.state == "done")
        assert "Placed 1 object" in a.summary, a.summary  # A computed its own snapshot
        [out_a] = outputs(tmp)
        before = digest(out_a)

        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        b = sa._session.job
        pump(pending, lambda: b.state == "done")
        assert "Placed 2 object" in b.summary, b.summary
        assert b.src != a.src and b.dst != a.dst and b.dst.name.startswith("My Project-arranged-")
        assert outputs(tmp) == sorted([out_a, b.dst]) and digest(out_a) == before


def test_cancel_while_running_writes_and_opens_nothing():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        started, release = gate(sa)
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        panel.on_message({"action": "cancel", "job": "other"})  # stale id: ignored
        assert not job.cancelled.is_set()
        panel.on_message({"action": "cancel", "job": job.id})
        n = len(log["posts"])
        assert "cancelling" in log["posts"][-1]["text"]
        release.set()
        join(job)
        pump(pending, lambda: True)
        panel.on_message({"action": "finish", "job": job.id})
        assert job.state == "cancelled" and outputs(tmp) == [] and not opened
        after = [m for m in log["posts"][n:] if m.get("job") == job.id]
        assert len(after) == 2 and after[0]["done"] and "cancelled" in after[0]["text"], after
        # the late relay is answered with the job as it ended, so a page that took it for "saving" settles at once
        assert after[1]["sync"] and not after[1]["busy"] and after[1]["msg"]["code"] == "cancelled", after
        assert not job.src.exists() and not job.src.parent.exists(), "cancelled job keeps no snapshot"
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # a new job can start afterwards
        pump(pending, lambda: sa._session.job.state == "done")


def test_cancel_racing_the_end_of_the_calculation_wins_cleanly():
    """The worker has its result but has not published it yet when Cancel arrives: no relay, no file."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        real = sa.plan_3mf
        computed, release = threading.Event(), threading.Event()

        def held(src, p, progress=None, **kw):
            out = real(src, p, progress=progress, **kw)
            computed.set()
            assert release.wait(DEADLINE), "test never released the worker"
            return out

        sa.plan_3mf = held
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert computed.wait(DEADLINE)
        panel.on_message({"action": "cancel", "job": job.id})
        release.set()
        join(job)
        assert job.state == "cancelled" and not pending and job.result is None
        assert not any(m.get("relay") for m in log["posts"]) and outputs(tmp) == [] and not opened


def test_cancel_after_the_result_and_before_finish_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        join(job)
        assert job.state == "ready" and pending, "relay should be waiting"
        panel.on_message({"action": "cancel", "job": job.id})
        pump(pending, lambda: not pending)  # the old relay arrives late
        assert job.state == "cancelled" and outputs(tmp) == [] and not opened


def test_cancel_after_staging_reports_a_locked_file_and_retries_only_that_file():
    for mode in ("ready", "unload", "writing", "replacement"):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            src = tmp / "source.3mf"
            t.make_project(src)
            sa, log, pending, opened, _ = load(tmp, src)
            page = page_of(sa, log)
            page.get_ui()
            panel = sa._panel
            writing, release = threading.Event(), threading.Event()
            real_write = sa.Package.write
            def held(self, *args, **kwargs):
                real_write(self, *args, **kwargs)
                writing.set()
                assert release.wait(DEADLINE)
                raise OSError("write interrupted")
            if mode == "writing":
                sa.Package.write = held
            panel.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "keep"})
            job = sa._session.job
            if mode == "writing":
                assert writing.wait(DEADLINE)
            else:
                join(job)
                assert job.state == "ready"
            assert not job.dst.exists() and job.stage.is_file()
            assert sa._session.copies()["count"] == 0
            real = Path.unlink
            def blocked(path, *args, **kwargs):
                if path == job.stage:
                    raise PermissionError("in use")
                return real(path, *args, **kwargs)
            Path.unlink = blocked
            try:
                if mode == "unload":
                    page.on_unload()
                else:
                    panel.on_message({"action": "cancel", "job": job.id})
                release.set()
                join(job)
                panel.on_message({"action": "finish", "job": job.id})
                panel.on_message({"action": "open", "job": job.id})
                assert not opened and job.state == "cancelled" and not job.active and job.path is None
                assert job.msg["remaining"] == str(job.stage) and "Nothing was written" not in job.text
                assert job.stage.exists() and not outputs(tmp)
            finally:
                Path.unlink = real
            panel.on_message({"action": "retry_cleanup", "job": "old"})
            assert job.stage.exists()
            if mode == "replacement":
                job.stage.write_bytes(b"not the temporary file")
            panel.on_message({"action": "retry_cleanup", "job": job.id})
            assert job.state == "cancelled" and not opened and not outputs(tmp)
            if mode == "replacement":
                assert job.stage.read_bytes() == b"not the temporary file" and job.msg["remaining"]
            else:
                assert not job.stage.exists() and not job.msg.get("remaining")


def test_write_failure_reports_and_keeps_earlier_results():
    if os.name == "nt" or os.geteuid() == 0:
        print("skip: needs POSIX permissions as a normal user")
        return
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        storage = tmp / "storage"
        storage.mkdir(exist_ok=True)
        earlier = storage / "My Project-arranged-earlier.3mf"
        earlier.write_bytes(b"earlier result")
        started, release = gate(sa)
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        storage.chmod(0o555)
        try:
            release.set()
            join(job)
            pump(pending, panel.done.is_set)
        finally:
            storage.chmod(0o755)
        final = log["posts"][-1]
        assert job.state == "failed" and "could not save" in final["text"] and not final["busy"], final
        assert not opened and earlier.read_bytes() == b"earlier result" and outputs(tmp) == [earlier]
        assert job.src.exists() and project.exists(), "snapshot kept for diagnosis, project untouched"
        assert not list(storage.glob("*.tmp"))


def test_cancel_while_saving_answers_and_leaves_no_file():
    """The write runs on the worker, so Cancel is handled while it saves; the saved copy is then removed."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        real = sa.Package.write
        writing, release = threading.Event(), threading.Event()

        def held(self, *a, **kw):
            writing.set()
            assert release.wait(DEADLINE), "test never released the write"
            return real(self, *a, **kw)

        sa.Package.write = held
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert writing.wait(DEADLINE)
        panel.on_message({"action": "cancel", "job": job.id})  # the UI thread is free while the worker saves
        assert job.cancelled.is_set() and "cancelling" in log["posts"][-1]["text"]
        release.set()
        join(job)
        pump(pending, lambda: True)
        assert job.state == "cancelled" and outputs(tmp) == [] and not opened
        assert not any(m.get("relay") for m in log["posts"]) and not list((tmp / "storage").glob("*.tmp"))


def _locked_snapshots(sa):
    """Make deleting any snapshot fail, as on Windows while another program holds the file. Returns the restore."""
    real = sa.Path.unlink

    def unlink(self, *a, **kw):
        if self.name in ("source.3mf", sa.RUNNING_FILE):
            raise PermissionError(13, "The process cannot access the file", str(self))
        return real(self, *a, **kw)

    sa.Path.unlink = unlink
    return lambda: setattr(sa.Path, "unlink", real)


def test_snapshot_cleanup_failure_still_finishes_and_frees_the_session():
    """A snapshot that cannot be deleted is left behind; the saved result still ends the job, and the next run starts."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        restore = _locked_snapshots(sa)
        try:
            panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
            job = sa._session.job
            pump(pending, panel.done.is_set)
            final = log["posts"][-1]
            assert job.state == "done" and not job.active and final["done"] and not final["busy"], final
            assert not final["error"] and final["path"] == str(job.dst) and job.dst.exists() and opened, final
            panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
            second = sa._session.job
            assert second is not job, "a stuck job kept the next run from starting"
            pump(pending, lambda: second.state == "done")
        finally:
            restore()


def test_snapshot_cleanup_failure_still_ends_a_cancelled_job():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        started, release = gate(sa)
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        restore = _locked_snapshots(sa)
        try:
            panel.on_message({"action": "cancel", "job": job.id})
            release.set()
            join(job)
            final = [m for m in log["posts"] if m.get("job") == job.id][-1]
            assert job.state == "cancelled" and final["done"] and not final["busy"], final
            assert outputs(tmp) == [] and not opened
        finally:
            restore()


def test_open_failure_still_shows_the_saved_path():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)

        def broken(path):
            raise OSError("no launcher permission")

        sa._open_in_orca = broken
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        pump(pending, panel.done.is_set)
        final = log["posts"][-1]
        [out] = outputs(tmp)
        assert sa._session.job.state == "done" and final["path"] == str(out), final
        assert f"Saved as: {out}" in final["text"] and "Could not open it automatically" in final["text"]
        assert final["msg"]["open"] == "failed" and "no launcher permission" in final["msg"]["detail"], final


def test_bad_spacing_is_rejected_before_export():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        for bad in (-1, None, "abc", float("inf"), float("nan"), True):
            panel.on_message({**selection(sa), "action": "arrange", "spacing": bad})
            msg = log["posts"][-1]
            assert "spacing" in msg["text"].lower() and not msg["busy"], (bad, msg)
        assert log["exports"] == [] and sa._session.job is None


def test_result_text_is_honest_about_estimates_and_limits():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, *_ = load(tmp, project)
        report = {"placed": 2, "added": sa.MAX_COPIES, "added_by_object": {"a": 150, "b": 150},
                  "prime_tower": True, "spacing": 20.0, "unplaced": ["c"]}
        text = sa._summary(report, sa.Params(spacing=2))
        for needle in ("estimated prime tower", "only known after slicing", "XY clearance",
                       "Orca still checks", f"{sa.MAX_COPIES}-copy limit", "a ×150, b ×150", "moved above"):
            assert needle in text, (needle, text)
        # The page is the compiled Vue app: its live region is a compiled prop, not literal markup. The
        # states of the region are tested on the real components (ui/tests); here only that it ships.
        import re

        assert re.search(r"role:\s*[\"'`]status[\"'`]", sa.PANEL_HTML) and re.search(r"[\"']?aria-live[\"']?:\s*[\"'`]polite[\"'`]", sa.PANEL_HTML)
        assert '<html lang="en">' in sa.PANEL_HTML and "up to 300" in sa.PANEL_HTML


# ---------------------------------------------------------------- the Organizer tab (Pages)

def page_of(sa, log):
    """The host builds the tab's capability, then shows the tab, which calls get_ui()."""
    page = log["caps"][1]()
    page.on_load()
    return page


def page_polls(log, ui_thread):
    return [m for m, th in log["page_posts"] if th != ui_thread]


def drive_page(page, log, until, ui_thread):
    """What the tab's JavaScript does: poll, on the UI thread, until `until()` holds."""
    end = time.monotonic() + DEADLINE
    while not until():
        assert time.monotonic() < end, "timed out waiting for the plugin"
        page.on_message({"action": "poll"})
        time.sleep(0.01)
    assert page_polls(log, ui_thread) == [], "post_message was called off the UI thread"


def test_pages_capability_registered_next_to_the_script():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, *_ = load(tmp, project)
        assert [c.__name__ for c in log["caps"]] == ["ArrangeScript", "OrganizerPage"]
        assert log["perms"] == {"threading": True}
        page = log["caps"][1]()
        assert page.get_name() == "Organizer" and ";" not in page.get_name()
        assert page.get_ui() == sa.PANEL_HTML and sa._page_sink in sa._session.sinks
        page.on_load()  # must not call the virtual base hook: in Orca that recursed and crashed the app
        page.on_unload()
        assert log["hooks"] == [] and sa._page_sink not in sa._session.sinks


def _close_to_tile(path: Path, size: int) -> bool:
    """The image at `path` is `size` px square and matches the brand tile scaled to that size."""
    from PIL import Image, ImageChops, ImageStat

    icon = Image.open(path).convert("RGB")
    tile = Image.open(ROOT / "assets" / "orca-cloud" / "orca_organizer-tile.png").convert("RGB")
    tile = tile.resize((size, size), Image.Resampling.LANCZOS)
    return icon.size == (size, size) and max(ImageStat.Stat(ImageChops.difference(icon, tile)).mean) < 4


def _is_tab_tile(path: Path) -> bool:
    """40x40 RGBA (20 px tab, 2x): the tile's white surround transparent, its middle opaque and the tile's colour."""
    from PIL import Image

    icon = Image.open(path)
    tile = Image.open(ROOT / "assets" / "orca-cloud" / "orca_organizer-tile.png").convert("RGB")
    if icon.size != (40, 40) or icon.mode != "RGBA":
        return False
    corners_clear = all(icon.getpixel(xy)[3] == 0 for xy in ((0, 0), (39, 0), (0, 39), (39, 39)))
    middle, want = icon.getpixel((20, 20)), tile.getpixel((256, 256))
    return corners_clear and middle[3] == 255 and max(abs(a - b) for a, b in zip(middle, want)) < 24


def test_tab_icon_is_the_brand_tile():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, *_ = load(tmp, project)
        page = log["caps"][1]()
        path = Path(page.get_icon())
        assert path == tmp / "storage" / "organizer-icon.png" and path.read_bytes() == sa.ICON_PNG
        assert not path.with_suffix(".svg").exists()  # the host would load an .svg of the same name first
        assert _is_tab_tile(path) and len(sa.ICON_PNG) < 8_000
        path.write_bytes(b"stale")  # an older or damaged copy is replaced
        from unittest.mock import patch
        with patch.object(Path, "replace", side_effect=OSError("locked")):
            assert page.get_icon() == ""
            assert path.read_bytes() == b"stale" and not list(path.parent.glob("organizer-icon.png.*.tmp"))
        assert Path(page.get_icon()) == path and path.read_bytes() == sa.ICON_PNG
    assert _close_to_tile(ROOT / "assets" / "icon.png", 256)  # the icon attached to each release


def test_old_hosts_keep_only_the_script():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project, pages=False)
        assert [c.__name__ for c in log["caps"]] == ["ArrangeScript"] and sa.OrganizerPage is None
        sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # the Script path still works
        pump(pending, sa._panel.done.is_set)
        assert opened and sa._session.job.state == "done"
    with tempfile.TemporaryDirectory() as d:  # Pages exists but registering it is refused
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project, page_register_fails=True)
        assert [c.__name__ for c in log["caps"]] == ["ArrangeScript"]


def test_page_hooks_are_safe_without_base_hooks():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, *_ = load(tmp, project, base_hooks=False)
        page = log["caps"][1]()
        page.on_load()
        page.get_ui()
        page.on_unload()  # the base has no hooks: must not raise
        page.on_unload()  # and a second unload is harmless
        assert sa._session.sinks == [log["panels"][0]]


def test_page_arranges_and_opens_without_the_plugin_manager():
    """Hello, Arrange, progress by polling, finish and open: all through the tab, on the UI thread."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({"action": "hello"})
        (hello, _), = log["page_posts"]
        assert hello["sync"] and hello["job"] is None and not hello["busy"], hello
        assert hello["context"] == "My Project · plate 2 selected · 3 objects in the project", hello
        assert hello["ctx"] == {"plate": 2, "objects": 3, "name": "My Project", "problem": None} and hello["lang"] == "pt_BR" and hello["stale"] == ""

        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        page.on_message({**selection(sa), "action": "fill", "spacing": 1})  # a second click: shows the running job
        assert len(log["exports"]) == 1 and sa._session.job is job
        drive_page(page, log, lambda: job.state == "done", ui)
        page.on_message({"action": "poll"})
        final = log["page_posts"][-1][0]
        [out] = outputs(tmp)
        assert final["sync"] and final["job"] == job.id and final["path"] == str(out) and not final["busy"], final
        assert f"Saved as: {out}" in final["text"] and not final["error"]
        assert [p for p, _ in opened] == [out] and opened[0][1] == ui, "opened once, on the UI thread"
        assert not any(m.get("relay") for m, _ in log["page_posts"]), "the tab needs no relay"
        page.on_message({"action": "finish", "job": job.id})  # nothing more to write
        page.on_message({"action": "open", "job": job.id})
        assert [p for p, _ in opened] == [out, out]


def test_script_panel_and_page_share_one_session():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        dock, page = sa._panel, page_of(sa, log)
        page.get_ui()
        started, release = gate(sa)
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # started from the tab
        job = sa._session.job
        assert started.wait(DEADLINE)
        dock.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # the Script's panel: no second job
        dock.on_message({"action": "hello"})
        assert len(log["exports"]) == 1 and sa._session.job is job
        assert log["posts"][-1]["sync"] and log["posts"][-1]["job"] == job.id and log["posts"][-1]["busy"]
        page.on_message({"action": "poll"})
        assert log["page_posts"][-1][0]["job"] == job.id and log["page_posts"][-1][0]["busy"]
        dock.on_message({"action": "cancel", "job": job.id})  # cancelled from the other entry
        release.set()
        join(job)
        page.on_message({"action": "poll"})
        last = log["page_posts"][-1][0]
        assert job.state == "cancelled" and not last["busy"] and "cancelled" in last["text"], last
        assert outputs(tmp) == [] and not opened and page_polls(log, ui) == []
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # and the next run can start from either
        job2 = sa._session.job
        assert job2 is not job
        pump(pending, lambda: job2.state == "done")  # the dock relays finish; the page's poll is a no-op
        page.on_message({"action": "poll"})
        assert len(opened) == 1 and len(outputs(tmp)) == 1


def test_page_stale_ids_are_rejected():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        started, release = gate(sa)
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        for action in ("cancel", "finish", "open"):
            for bad in ("old-job", None, 7):
                page.on_message({"action": action, "job": bad})
        page.on_message({"action": "finish", "job": job.id})  # right id, wrong state: nothing to finish
        assert job.state == "running" and not job.cancelled.is_set() and not opened and outputs(tmp) == []
        release.set()
        drive_page(page, log, lambda: job.state == "done", ui)
        page.on_message({"action": "cancel", "job": "old-job"})
        page.on_message({"action": "cancel", "job": job.id})  # done: cancelling changes nothing
        assert job.state == "done" and len(outputs(tmp)) == 1


def test_page_that_looked_away_saves_without_opening():
    """Silence longer than WATCH_GAP means nobody watched: save, show the path, do not launch."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        now = [100.0]
        sa._session.clock = lambda: now[0]
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        join(job)
        assert job.state == "ready"
        now[0] += sa.WATCH_GAP + 1  # the tab was hidden meanwhile
        page.on_message({"action": "poll"})
        [out] = outputs(tmp)
        assert job.state == "done" and not opened
        assert "Finished while the panel was closed" in job.text and str(out) in job.text
        page.on_message({"action": "open", "job": job.id})
        assert [p for p, _ in opened] == [out]


def test_reloaded_tab_recovers_state_and_unload_stops_posts():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        started, release = gate(sa)
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        page.on_message({"action": "hello"})  # the user reloaded the tab mid-run
        sync = log["page_posts"][-1][0]
        assert sync["sync"] and sync["job"] == job.id and sync["busy"] and "reading project" in sync["text"], sync
        page.on_unload()  # plugin disabled or reloaded (OrcaSlicer calls on_unload only then): the run ends
        n = len(log["page_posts"])
        release.set()
        join(job)
        sa._session.post(text="x")
        assert len(log["page_posts"]) == n, "an unloaded tab received a post"
        assert job.state == "cancelled" and not opened and outputs(tmp) == [], (job.state, outputs(tmp))
        page2 = page_of(sa, log)  # enabled again: the tab is rebuilt, asks for state
        page2.get_ui()
        page2.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["job"] == job.id and not log["page_posts"][-1][0]["busy"]


def test_context_reports_stale_runs_and_empty_projects():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        drive_page(page, log, lambda: job.state == "done", ui)
        page.on_message({"action": "poll"})
        assert log["page_posts"][-1][0]["stale"] == ""
        log["project_path"] = str(job.dst)  # the arranged copy opened in this window: still this run's selection
        page.on_message({"action": "poll"})
        assert log["page_posts"][-1][0]["stale"] == "" and log["page_posts"][-1][0]["stale_ref"] is None
        log["project_path"] = str(tmp / "My Project.3mf")
        log["plate_index"] = 0  # the user selects another plate
        page.on_message({"action": "poll"})
        stale = log["page_posts"][-1][0]["stale"]
        assert stale == "The run below is for My Project, plate 2, not the current selection.", stale
        log["project_path"] = str(tmp / "Other.3mf")
        log["plate_index"] = 1
        log["objects"] = 0
        page.on_message({"action": "poll"})
        msg = log["page_posts"][-1][0]
        assert "Other · plate 2 selected · 0 objects" in msg["context"] and msg["ctx"]["objects"] == 0
        assert msg["stale"].startswith("The run below is for My Project, plate 2"), msg["stale"]
        sa.orca.host.model = lambda: (_ for _ in ()).throw(RuntimeError("no model"))  # count unavailable
        page.on_message({"action": "poll"})
        assert log["page_posts"][-1][0]["ctx"]["objects"] is None


def test_keep_orientation_option():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "sideways"})
        assert log["exports"] == [] and sa._session.job is None, "bad option must not start a run"
        assert "rotation" in log["page_posts"][-1][0]["text"].lower() and log["page_posts"][-1][0]["error"]
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "keep"})
        job = sa._session.job
        assert job.p.step == 0 and job.p.res == sa.AUTO["res"] and job.p.refine
        drive_page(page, log, lambda: job.state == "done", ui)
        assert "Rotation was off" in job.summary
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # default stays automatic
        assert sa._session.job.p.step == sa.AUTO["step"]
        drive_page(page, log, lambda: sa._session.job.state == "done", ui)


def test_right_angle_rotation_option():
    """'right' turns parts only in 90 degree steps: each part ends at its own angle or square to the bed."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)  # combs on plate 2 sit at 30 and -10 degrees
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "right"})
        job = sa._session.job
        assert job.p.step == 90 and job.p.res == sa.AUTO["res"] and job.p.refine
        drive_page(page, log, lambda: job.state == "done", ui)
        assert "Parts kept their angle or aligned to the bed axes." in job.summary, job.summary
        assert job.done_msg["right"] and not job.done_msg["keep"]
        before = {it.index: sa._z_angle(it.transform) for it in sa.Package(project).items()}
        for it in sa.Package(job.path).items()[1:]:
            a = sa._z_angle(it.transform)
            assert min(abs(math.remainder(a, 90)), abs(math.remainder(a - before[it.index], 360))) < 1e-6, (it.name, a)


def test_click_requires_the_same_plate_and_project_before_export():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "source.3mf"
        t.make_project(src)
        sa, log, *_ = load(tmp, src)
        page = page_of(sa, log)
        page.get_ui()
        for surface in [sa._panel, page]:
            for action in ("arrange", "fill"):
                for change in ("plate", "project", "missing"):
                    log.update(project_path=str(tmp / "one" / "Project.3mf"), plate_index=1)
                    surface.on_message({"action": "poll"})
                    offered = log["posts"][-1]
                    assert str(tmp) not in offered.get("selection", "")
                    click = {"action": action, "spacing": 2, "plate": 2, "selection": offered.get("selection"),
                             "request": sa.uuid.uuid4().hex}
                    if change == "plate":
                        log["plate_index"] = 0
                    elif change == "project":
                        log["project_path"] = str(tmp / "two" / "Project.3mf")
                    else:
                        click.pop("selection")
                    surface.on_message(click)
                    failure = log["posts"][-1]
                    assert not log["exports"] and sa._session.job is None
                    assert failure["start_error"] and failure["request"] == click["request"]
                    assert failure["msg"]["cause"]["code"] == "selection_changed"
                    assert failure["ctx"]["plate"] == log["plate_index"] + 1
                    surface.on_message({"action": "poll", "request": click["request"]})
                    assert log["posts"][-1]["request"] == click["request"] and log["posts"][-1]["start_error"]


def test_poll_can_acknowledge_a_lost_start_without_publishing_before_cancel():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "source.3mf"
        t.make_project(src)
        sa, log, pending, opened, ui = load(tmp, src)
        page = page_of(sa, log)
        page.get_ui()
        for surface in [sa._panel, page]:
            surface.on_message({"action": "poll"})
            offer = log["posts"][-1]
            request = sa.uuid.uuid4().hex
            click = {"action": "arrange", "spacing": 1, "rotation": "keep", "request": request,
                     "selection": offer.get("selection"), "plate": offer["ctx"]["plate"]}
            surface.on_message(click)
            job = sa._session.job
            join(job)
            start = next(m for m in log["posts"] if m.get("job") == job.id and m.get("start"))
            assert start["request"] == request
            surface.on_message({"action": "poll", "request": request})
            sync = log["posts"][-1]
            assert sync["busy"] and sync["request"] == request and sync["job"] == job.id
            assert sync["seq"] > start["seq"] and not opened and not outputs(tmp)
            # Drop the first Cancel after acknowledgement. A stale poll from the other
            # surface cannot cancel this job or authorize publication.
            other = page if surface is sa._panel else sa._panel
            other.on_message({"action": "poll", "cancel": "old"})
            assert job.state == "ready" and not opened and not outputs(tmp)
            surface.on_message({"action": "poll", "cancel": job.id})
            assert job.state == "cancelled" and not opened and not outputs(tmp)
            surface.on_message({"action": "cancel", "job": job.id})
            surface.on_message(click)  # duplicate delivery must not start another copy
            assert job.state == "cancelled" and sa._session.job is job and not opened
        assert len(log["exports"]) == 2


def test_failed_start_preserves_preferences_on_disk_and_in_memory():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "source.3mf"
        sa, log, *_ = load(tmp, src)
        saved = {"spacing": 2, "rotation": "right", "copies": 7}
        path = Path(sa._storage_path()) / sa.PREFS_FILE
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(saved))
        assert sa._session.prefs() == saved
        real = threading.Thread.start
        def denied(self):
            raise PermissionError("worker unavailable")
        for reason in ("export", "thread"):
            if reason == "thread":
                t.make_project(src)
                threading.Thread.start = denied
            try:
                sa._panel.on_message({**selection(sa), "action": "fill", "spacing": 5, "rotation": "keep", "copies": 12})
            finally:
                threading.Thread.start = real
            assert log["posts"][-1]["start_error"] and sa._session.job is None
            assert sa._session.prefs() == saved and json.loads(path.read_text()) == saved


def test_last_settings_are_remembered_for_the_next_session():
    """The page opens with the spacing, rotation and copy limit of the last run, also after a restart."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["prefs"] == {}, "nothing remembered yet"
        sa._current_plate = lambda: 1
        page.on_message({**selection(sa), "action": "fill", "spacing": 3.5, "rotation": "right", "copies": 2})
        drive_page(page, log, lambda: sa._session.job.state == "done", ui)
        saved = {"spacing": 3.5, "rotation": "right", "copies": 2}
        assert log["page_posts"][-1][0]["prefs"] == saved
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "sideways"})  # refused: not remembered
        page.on_message({"action": "poll"})
        assert log["page_posts"][-1][0]["prefs"] == saved

        sa, log, pending, opened, ui = load(tmp, project)  # OrcaSlicer restarted
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["prefs"] == saved
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # arrange keeps the copy limit it did not use
        drive_page(page, log, lambda: sa._session.job.state == "done", ui)
        assert log["page_posts"][-1][0]["prefs"] == {"spacing": 1, "rotation": "auto", "copies": 2}

        prefs = tmp / "storage" / "settings.json"
        prefs.write_text('{"spacing": -1, "rotation": "x", "copies": 9999, "other": 1}')
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["prefs"] == {}, "invalid values are dropped"
        prefs.write_text("{not json")
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["prefs"] == {} and not log["page_posts"][-1][0].get("error")


def test_settings_are_read_once_storage_is_known():
    """A sync before the storage folder is known must not hide the saved settings for the whole session."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa = load(tmp, project)[0]
        (tmp / "settings.json").write_text('{"spacing": 2, "rotation": "keep"}')
        known = []

        def storage():
            if not known:
                raise RuntimeError("the plugin's storage folder is not known yet")
            return str(tmp)

        session = sa._Session(storage)
        assert session.prefs() is None  # not known yet: nothing sent, nothing cached
        known.append(True)
        assert session.prefs() == {"spacing": 2, "rotation": "keep"}


def test_failed_run_is_flagged_as_error_for_the_page():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        sa._current_plate = lambda: 9  # no such plate: the plan fails
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        drive_page(page, log, lambda: job.state == "failed", ui)
        page.on_message({"action": "poll"})
        msg = log["page_posts"][-1][0]
        assert msg["error"] and not msg["busy"], msg
        assert not msg["text"].startswith("error:") and ": error:" not in msg["text"], "no machine prefix"
        assert "Plate 9 does not exist: the project has 2 plates." in msg["text"], msg["text"]
        assert "Next: Select one of the existing plates" in msg["text"] and "Details:" not in msg["text"]
        assert msg["msg"]["code"] == "failed" and msg["msg"]["cause"] == {"code": "plate_gone", "plate": 9, "plates": 2}
        assert msg["msg"]["action"] == "arrange" and msg["msg"]["plate"] == 9 and msg["msg"]["stem"] == "My Project"
        assert job.src.exists(), "snapshot of a failed run stays for diagnosis"
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # a failed run does not block the next one
        assert sa._session.job is not job


def test_old_failed_snapshots_are_pruned_but_never_a_running_job():
    """Failed runs keep their snapshot for diagnosis, but only the newest few and only for a while."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        jobs = tmp / "storage" / "jobs"
        now = time.time()
        for i in range(sa.JOBS_KEEP + 5):  # newest first: job00 is the newest
            work = jobs / f"job{i:02d}"
            work.mkdir(parents=True)
            (work / "source.3mf").write_bytes(b"x")
            os.utime(work, (now - 60 * i, now - 60 * i))
        old = jobs / "ancient"
        old.mkdir()
        os.utime(old, (now - sa.JOBS_MAX_AGE - 60, now - sa.JOBS_MAX_AGE - 60))
        started, release = gate(sa)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        left = sorted(p.name for p in jobs.iterdir())
        assert job.id in left and "ancient" not in left, left
        assert len(left) == sa.JOBS_KEEP, left
        assert [n for n in left if n.startswith("job")] == [f"job{i:02d}" for i in range(sa.JOBS_KEEP - 1)], left
        sa.JOBS_KEEP = 0  # even with nothing to keep, the running job's snapshot stays
        sa._session._prune_jobs(jobs)
        assert [p.name for p in jobs.iterdir()] == [job.id]
        release.set()
        drive_page(page, log, lambda: job.state == "done", ui)


def test_unexpected_failure_keeps_the_raw_error_as_details():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)

        def boom(*a, **k):
            raise RuntimeError("zip is corrupt")

        sa.plan_3mf = boom
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "fill", "spacing": 1})
        job = sa._session.job
        drive_page(page, log, lambda: job.state == "failed", ui)
        page.on_message({"action": "poll"})
        msg = log["page_posts"][-1][0]
        assert msg["msg"]["cause"] == {"code": "unexpected"} and msg["msg"]["detail"] == "zip is corrupt"
        assert msg["msg"]["action"] == "fill"
        assert "could not fill." in msg["text"] and "Details: zip is corrupt" in msg["text"], msg["text"]
        assert "Next: Try again" in msg["text"]


def test_progress_is_structured_and_counts_only_real_totals():
    """The page draws a determinate bar from `i`/`n`, never from parsing the English text."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        sa._current_plate = lambda: 1
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "fill", "spacing": 2})
        pump(pending, panel.done.is_set)
        prog = [m["msg"] for m in log["posts"] if m.get("msg") and m["msg"]["code"] == "progress"]
        phases = {m["phase"] for m in prog}
        assert {"read", "place"} <= phases and "fill" in phases, phases
        for m in prog:
            if m["phase"] in ("place", "footprint", "patterns"):
                assert m["n"] and 0 <= m["i"] < m["n"] and m["count"] is None, m
            else:  # no stable total: a count at most, never a bar
                assert m["n"] is None, m
            assert m["plate"] == 1 and m["stem"] == "My Project"
        fills = [m for m in prog if m["phase"] == "fill"]
        assert fills and all(isinstance(m["count"], int) for m in fills), fills
        texts = [m["text"] for m in log["posts"] if m.get("msg") and m["msg"]["code"] == "progress"]
        assert any("Placing" in x and "(1/" in x for x in texts)
        assert all("(" not in x.split(": ", 1)[1] for x in texts if "Filling" in x or "Reading" in x), texts


def test_host_language_is_passed_to_the_page():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["lang"] == "pt_BR"
        assert log["page_posts"][-1][0]["ctx"] == {"plate": 2, "objects": 3, "name": "My Project", "problem": None}
        log["lang"] = None  # not offered: nothing invented, the page falls back to the browser's language
        sa._session.lang = None
        page.on_message({"action": "hello"})
        assert log["page_posts"][-1][0]["lang"] is None
        info = sa.orca.host.app_info
        del sa.orca.host.app_info  # a host without the API
        page.on_message({"action": "poll"})
        assert log["page_posts"][-1][0]["lang"] is None
        log["lang"] = "pt_BR"
        sa.orca.host.app_info = info
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        pump(pending, panel.done.is_set)
        assert all(m.get("lang") == "pt_BR" for m in log["posts"] if "text" in m and m.get("job")), "worker posts carry the cached language"


def test_script_result_and_page_language_follow_the_host_in_all_seven_languages():
    """Orca's own language codes reach the page untouched (it maps them), and the Script's result, the one
    sentence the plugin says outside its page, is written in that language."""
    said = {"en": "Panel opened", "pt_BR": "Painel aberto", "es": "Panel abierto", "de": "Panel geöffnet",
            "zh_CN": "面板已打开", "pl_PL": "Otwarto panel", "ru_RU": "Панель открыта"}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        assert set(sa.PANEL_OPENED) == {"en", "pt", "es", "de", "zh", "pl", "ru"} and len(set(sa.PANEL_OPENED.values())) == 7
        page = page_of(sa, log)
        page.get_ui()
        for code, want in (*said.items(), ("zh_TW", said["zh_CN"]), ("es_MX", said["es"]), ("de-CH", said["de"]), ("pl", said["pl_PL"]), ("PL-pl", said["pl_PL"]), ("ru", said["ru_RU"]), ("RU-ru", said["ru_RU"]),
                           ("pt_PT", said["pt_BR"]), ("fr", said["en"]), ("", said["en"]), (None, said["en"])):
            log["lang"] = code
            sa._session.lang = None
            assert log["cap"]().execute() == want, code
            page.on_message({"action": "hello"})
            assert log["page_posts"][-1][0]["lang"] == (code or None), code
        del sa.orca.host.app_info  # a host without the API: English, and no error
        assert log["cap"]().execute() == "Panel opened"


def test_host_language_reads_app_info_then_the_old_app_language():
    """Released OrcaSlicer (2.5.0 to 2.5.3) has only app_info()["language"]; a pre-2.5 nightly had app_language().
    Both are read, app_info first; neither gives None (the page then uses the browser's language)."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        host = sa.orca.host
        log["lang"] = "ru_RU"
        assert sa._host_language() == "ru_RU" and log["cap"]().execute() == "Панель открыта"
        info = host.app_info
        del host.app_info
        host.app_language = lambda: "de_DE"  # an old build with only app_language
        assert sa._host_language() == "de_DE"
        host.app_info = info  # both: app_info wins
        assert sa._host_language() == "ru_RU"
        host.app_info = lambda: {"language": ""}  # app_info without a language: the old call still counts
        assert sa._host_language() == "de_DE"
        del host.app_info, host.app_language  # neither
        assert sa._host_language() is None and log["cap"]().execute() == "Panel opened"
        host.app_info = lambda: (_ for _ in ()).throw(RuntimeError("app_info must be called on the main thread"))
        assert sa._host_language() is None


def test_every_user_reachable_error_has_cause_and_next_step():
    """Each PlanError code has English cause + next step; the page's tables (every language) are checked in test_panel_js."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, *_ = load(tmp, project)
        import ast

        tree = ast.parse(Path(sa.__file__).read_text())
        codes = {c.args[1].value for c in ast.walk(tree) if isinstance(c, ast.Call)
                 and getattr(c.func, "id", "") == "PlanError" and len(c.args) > 1 and isinstance(c.args[1], ast.Constant)}
        assert codes == set(sa.ERRORS_EN), (codes ^ set(sa.ERRORS_EN))
        for code in codes:
            why, nxt = sa.error_en({"code": code, "plate": 3, "plates": 1, "unit": "inch", "res": 0.5,
                                      "spacing": 300, "limit": 37.5, "clearance": 65, "max": 300,
                                    "names": "numpy", "margin": 12})
            assert why.endswith(".") and nxt.endswith(".") and "{" not in why + nxt, (code, why, nxt)
        assert sa.error_en({"code": "plate_gone", "plate": 3, "plates": 1})[0].endswith("the project has 1 plate.")
        assert isinstance(sa.PlanError("x", "plate_empty", plate=1), ValueError)  # old callers still catch ValueError


def test_result_message_is_structured_and_open_wording_is_neutral():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        sa._current_plate = lambda: 1
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        pump(pending, panel.done.is_set)
        final = log["posts"][-1]
        msg = final["msg"]
        assert msg["code"] == "done" and msg["open"] == "asked" and msg["placed"] > 0 and msg["added"] == 0
        assert msg["keep"] is False and msg["unplaced"] == [] and msg["tower"] in (True, False)
        low = final["text"].lower()
        # OrcaSlicer 2.5.3 sends a project opened from outside to a new window unless single-instance mode is on
        # (GUI_App::MacOpenFiles, InstanceCheck.cpp): the panel says so. What it does with the open project is not said.
        assert "orcaslicer was asked to open this copy, in a new window unless single-instance mode is on" in low
        for claim in ("saved your project", "replaces", "project is saved", "unsaved"):
            assert claim not in low, claim
        panel.on_message({"action": "open", "job": sa._session.job.id})
        again = log["posts"][-1]
        assert again["msg"]["code"] == "done" and again["msg"]["open"] == "asked" and again["path"] == final["path"]
        sa._open_in_orca = lambda p: False
        panel.on_message({"action": "open", "job": sa._session.job.id})
        assert log["posts"][-1]["msg"]["open"] == "none" and "Open the file by hand" in log["posts"][-1]["text"]
        # Unsaved changes in the open project: OrcaSlicer may keep it, and the panel says so instead of "asked".
        sa._open_in_orca = lambda p: True
        log["dirty"] = True
        panel.on_message({"action": "open", "job": sa._session.job.id})
        assert log["posts"][-1]["msg"]["open"] == "dirty" and "If the copy did not open" in log["posts"][-1]["text"]


def test_start_error_is_explained_for_the_page():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        panel = sa._panel
        panel.on_message({**selection(sa), "action": "arrange", "spacing": -1})
        msg = log["posts"][-1]
        assert msg["error"] and msg["msg"]["code"] == "start_failed" and msg["msg"]["cause"]["code"] == "bad_number"
        assert msg["text"].startswith("Could not start: Spacing must be a number, 0 mm or more.\nNext: Enter a value")
        assert "Error:" not in msg["text"] and "Details:" not in msg["text"]
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "sideways"})
        assert log["posts"][-1]["msg"]["cause"]["code"] == "bad_rotation" and "rotation" in log["posts"][-1]["text"].lower()


def test_plugin_loads_without_numpy_and_pillow_and_refuses_to_run():
    """OrcaSlicer's pip install of numpy/Pillow failed: the plugin still loads, registers and opens its panel,
    reports both as missing, and refuses Arrange and Fill before exporting anything."""
    import builtins

    real = builtins.__import__

    def no_deps(name, *a, **kw):
        if name.split(".")[0] in ("numpy", "PIL"):
            raise ImportError(f"No module named {name!r}")
        return real(name, *a, **kw)

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        builtins.__import__ = no_deps
        try:
            sa, log, pending, opened, _ = load(tmp, project)
            assert sa.np is None and sa.Image is None
            panel = sa._panel
            panel.on_message({"action": "hello"})  # first sync: the imports start on a worker, the page waits
            assert {r["status"] for r in log["posts"][-1]["requirements"]} <= {"unknown", "missing"}
            pump(pending, lambda: sa._DEPS is not None and not sa._checking.is_set())
            panel.on_message({"action": "poll"})
            rows = {r["id"]: r for r in log["posts"][-1]["requirements"]}
            assert [rows[i]["status"] for i in ("numpy", "pillow")] == ["missing", "missing"], rows
            assert "ImportError" in rows["numpy"]["detail"] and rows["numpy"]["version"] is None
            for action in ("arrange", "fill"):
                panel.on_message({**selection(sa), "action": action, "spacing": 1})
                msg = log["posts"][-1]
                assert msg["error"] and msg["msg"]["cause"] == {"code": "missing_requirements", "names": "numpy, Pillow"}
                assert msg["text"].startswith("Could not start: Arrange and Fill need numpy, Pillow")
            assert log["exports"] == [] and sa._session.job is None
            panel.on_message({"action": "recheck"})  # still not installed
            assert log["posts"][-1]["requirements"][0]["status"] in ("unknown", "missing")  # on a worker; may be done
            pump(pending, lambda: not sa._checking.is_set())
            panel.on_message({"action": "poll"})
            assert log["posts"][-1]["requirements"][0]["status"] == "missing"
        finally:
            builtins.__import__ = real
        panel.on_message({"action": "recheck"})  # installed meanwhile: Check again finds them and Arrange runs
        pump(pending, lambda: not sa._checking.is_set())
        panel.on_message({"action": "poll"})
        rows = {r["id"]: r for r in log["posts"][-1]["requirements"]}
        assert rows["numpy"]["status"] == rows["pillow"]["status"] == "ok" and rows["numpy"]["version"]
        sa._current_plate = lambda: 1
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        pump(pending, panel.done.is_set)
        assert not log["posts"][-1]["error"] and len(opened) == 1


def test_requirements_are_reported_found_with_their_version():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        sa._deps()
        calls = []
        sa._load_deps = lambda: calls.append(1) or {}
        sa._session.sync()
        rows = log["posts"][-1]["requirements"]
        assert [(r["id"], r["status"], r["detail"]) for r in rows] == [("numpy", "ok", None), ("pillow", "ok", None)]
        assert rows[0]["version"] == sa.np.__version__
        sa._panel.on_message({"action": "recheck"})
        assert calls == [], "nothing missing: Check again retries no import"


def test_nothing_is_checked_at_import_or_while_registering():
    """Requirements are checked only after the plugin loaded: importing the module, defining its classes,
    registering its capabilities and opening its panel import neither numpy nor Pillow."""
    import builtins

    real, tried = builtins.__import__, []

    def no_deps(name, *a, **kw):
        if name.split(".")[0] in ("numpy", "PIL"):
            tried.append(name)
            raise ImportError(f"No module named {name!r}")
        return real(name, *a, **kw)

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        builtins.__import__ = no_deps
        try:
            sa, log, *_ = load(tmp, project)  # import, register_capabilities, Script execute (opens the panel)
            page = page_of(sa, log)
            page.get_ui()
        finally:
            builtins.__import__ = real
        assert tried == [] and sa._DEPS is None and sa.np is None, tried


def test_check_again_runs_off_the_ui_thread_and_sees_new_installs():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        sa._DEPS = {"numpy": ImportError("gone"), "pillow": "13"}  # a first check that found numpy missing
        real, threads = sa._load_deps, []
        sa._load_deps = lambda: (threads.append(threading.get_ident()), real())[1]
        import importlib

        real_invalidate, invalidated = importlib.invalidate_caches, []
        importlib.invalidate_caches = lambda: invalidated.append(threading.get_ident())
        try:
            sa._panel.on_message({"action": "recheck"})
            pump(pending, lambda: not sa._checking.is_set())
        finally:
            importlib.invalidate_caches = real_invalidate
        assert threads and ui not in threads, "Check again imported on the UI thread"
        assert invalidated and ui not in invalidated, "import caches are refreshed before the retry"
        sa._panel.on_message({"action": "poll"})
        assert [r["status"] for r in log["posts"][-1]["requirements"]] == ["ok", "ok"]


def test_start_does_not_wait_for_the_first_check():
    """Arrange clicked while numpy and Pillow are still loading: the UI thread starts the run at once and the worker
    waits for the imports."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        real, release, entered = sa._load_deps, threading.Event(), threading.Event()

        def slow():
            entered.set()
            assert release.wait(DEADLINE)
            return real()

        sa._load_deps = slow
        sa._current_plate = lambda: 1
        panel = sa._panel
        panel.on_message({"action": "hello"})  # starts the check, which now holds the imports
        assert entered.wait(DEADLINE)
        assert log["posts"][-1]["requirements"][0]["status"] == "unknown"
        began = time.monotonic()
        panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        assert time.monotonic() - began < 5 and sa._session.job.state == "running", "the UI thread waited"
        release.set()
        pump(pending, panel.done.is_set)
        assert not log["posts"][-1]["error"] and len(opened) == 1


def test_package_names_what_is_missing():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        sa._DEPS = {"numpy": "2", "pillow": ImportError("No module named 'PIL'")}
        try:
            sa.Package(project)
        except sa.PlanError as e:
            assert sa.error_args(e) == {"code": "missing_requirements", "names": "Pillow"}
            assert sa.failure_text("arrange", "P, plate 1", sa.error_args(e), str(e)).split("\n")[1] == \
                "Arrange and Fill need Pillow, which could not be loaded."
        else:
            raise AssertionError("Package opened without Pillow")


# ---------------------------------------------------------------- host edges: launcher, host API gaps, file system errors

def test_launcher_finds_orcaslicer_on_each_platform():
    import subprocess

    real_sys, real_popen, real_env = t.sa.sys, subprocess.Popen, os.environ.get("APPIMAGE")
    launched, reaped = [], threading.Semaphore(0)

    class Proc:  # the launcher child is waited for off the UI thread, so it never lingers as a zombie
        def __init__(self, cmd):
            launched.append(cmd)

        def wait(self):
            reaped.release()
    subprocess.Popen = Proc
    try:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = tmp / "a b.3mf"
            app = tmp / "OrcaSlicer.app"
            (app / "Contents" / "Resources").mkdir(parents=True)
            t.sa.sys = types.SimpleNamespace(platform="darwin", prefix=str(app / "Contents" / "Resources"), executable="")
            assert t.sa._open_in_orca(out) and launched[-1] == ["open", "-a", str(app.resolve()), str(out)]
            t.sa.sys = types.SimpleNamespace(platform="darwin", prefix=str(tmp), executable="")
            assert t.sa._open_in_orca(out) and launched[-1] == ["open", "-a", "OrcaSlicer", str(out)]  # not inside a bundle
            os.environ["APPIMAGE"] = "/opt/Orca.AppImage"
            t.sa.sys = types.SimpleNamespace(platform="linux", prefix=str(tmp), executable="")
            assert t.sa._open_in_orca(out) and launched[-1] == ["/opt/Orca.AppImage", str(out)]
            py = tmp / "python" / "python.exe"
            py.parent.mkdir()
            py.write_bytes(b"")
            t.sa.sys = types.SimpleNamespace(platform="win32", prefix=str(py.parent), executable=str(py))
            assert t.sa._open_in_orca(out) is False and len(launched) == 3  # python.exe is not OrcaSlicer: nothing launched
            (tmp / "orca-slicer.exe").write_bytes(b"")
            assert t.sa._open_in_orca(out) and launched[-1] == [str(tmp / "orca-slicer.exe"), str(out)]
            for _ in launched:
                assert reaped.acquire(timeout=DEADLINE), "a launcher child was never waited for"
    finally:
        t.sa.sys, subprocess.Popen = real_sys, real_popen
        if real_env is None:
            os.environ.pop("APPIMAGE", None)
        else:
            os.environ["APPIMAGE"] = real_env


def test_host_without_plate_index_dirty_flag_or_object_count():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        host = sa.orca.host
        host.model = lambda: types.SimpleNamespace()  # no current_plate_index, no objects
        assert sa._current_plate() == 1
        info = sa._context_info()
        assert info["objects"] is None and info["plate"] == 1 and sa._context() == "My Project · plate 1 selected"

        class Plater:
            project_path = ""

            def is_project_dirty(self):
                raise RuntimeError("not in this host")
        host.plater = Plater
        assert sa._project_dirty() is False  # cannot say: not dirty
        assert sa._context_info()["name"] is None and sa._context().startswith("Untitled project")


def test_a_failing_page_is_logged_once_and_the_others_still_get_posts():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)

        class Broken:
            calls = 0

            def is_open(self):
                return True

            def post(self, msg):
                Broken.calls += 1
                raise RuntimeError("page gone")
        broken = Broken()
        sa._session.attach(broken)
        sa._session.attach(broken)  # attached once
        before = len(log["posts"])
        sa._session.post(text="a")
        sa._session.post(text="b")
        assert Broken.calls == 2 and sa._session._warned == {id(broken)}
        assert [m["text"] for m in log["posts"][before:]] == ["a", "b"]
        sa._session.detach(broken)
        sa._session.detach(broken)  # detaching twice is harmless


def test_unexpected_start_error_is_logged_and_explained():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)

        def boom(_):
            raise RuntimeError("disk on fire")
        sa._session.start = lambda action, data: boom(data)
        sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        last = log["posts"][-1]
        assert last["msg"]["cause"] == {"code": "unexpected"} and last["error"] and "disk on fire" in last["text"]
        sa._panel.on_message("not a dict")  # ignored, no post
        assert log["posts"][-1] is last


def test_failed_export_leaves_no_job_folder():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)

        class Plater:
            project_path = str(tmp / "P.3mf")

            def export_3mf_copy(self, path):
                Path(path).write_bytes(b"partial")
                raise OSError("export refused")
        sa.orca.host.plater = Plater
        sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        assert "export refused" in log["posts"][-1]["text"] and sa._session.job is None
        assert list((tmp / "storage" / "jobs").iterdir()) == []


def test_job_folders_that_cannot_be_removed_do_not_stop_the_run():
    import shutil as sh

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        jobs = tmp / "jobs"
        for i in range(sa_keep() + 2):
            (jobs / f"old{i}").mkdir(parents=True)
        session = t.sa._Session(lambda: str(tmp))
        real = sh.rmtree

        def refuse(path, *a, **kw):
            raise PermissionError(f"in use: {path}")
        sh.rmtree = refuse
        try:
            session._prune_jobs(jobs)  # logged, not raised
        finally:
            sh.rmtree = real
        assert len(list(jobs.iterdir())) == sa_keep() + 2
        session._prune_jobs(tmp / "nowhere")  # no jobs folder yet
        (tmp / "afile").write_bytes(b"")
        session._prune_jobs(tmp / "afile")  # not a folder (or not listable): logged, not raised


def test_failed_marker_write_leaves_no_job_folder():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        marker = sa.RUNNING_FILE
        sa.RUNNING_FILE = "missing-dir/RUNNING"  # the marker write fails after the export succeeded
        try:
            sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        finally:
            sa.RUNNING_FILE = marker
        assert log["posts"][-1]["error"] and sa._session.job is None
        assert list((tmp / "storage" / "jobs").iterdir()) == []


def sa_keep():
    return t.sa.JOBS_KEEP


def test_storage_and_icon_when_the_host_does_not_answer():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        sa._storage_dir["path"] = None
        log["in_callback"] = False
        try:
            sa._storage_path()
        except RuntimeError as e:
            assert "reopen the Organizer" in str(e)
        else:
            raise AssertionError("expected RuntimeError")
        assert sa._icon_path() == ""  # no storage folder: no icon, no error
        blocker = tmp / "blocker"
        blocker.write_text("a file where the folder should be")
        sa.orca.host.plugin.storage = lambda: str(blocker / "storage")
        assert sa._icon_path() == ""  # cannot be written: no icon, no error


def test_script_shows_the_open_panel_instead_of_a_second_one():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        first = sa._panel
        log["cap"]().execute()
        assert sa._panel is first and len(log["panels"]) == 1
        first.close()
        log["cap"]().execute()
        assert sa._panel is not first and len(log["panels"]) == 2


def test_requirements_check_is_not_started_twice():
    sa = t.sa
    started = []
    real = sa.threading.Thread
    sa.threading.Thread = lambda **kw: types.SimpleNamespace(start=lambda: started.append(kw))
    try:
        saved, sa._DEPS = sa._DEPS, None
        sa._warm_deps()
        sa._warm_deps()  # a check already runs
        assert len(started) == 1 and sa._checking.is_set()
        sa._checking.clear()
        sa._DEPS = {"numpy": "2", "pillow": "11"}
        sa._warm_deps(refresh=True)  # nothing missing: nothing to retry
        assert len(started) == 1
    finally:
        sa.threading.Thread, sa._DEPS = real, saved
        sa._checking.clear()



def test_rearranging_the_opened_copy_keeps_one_suffix_in_its_name():
    """The plugin opens each copy, so the next run's project is the last copy: its name must not grow."""
    import re as _re

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        started, release = gate(sa)
        release.set()
        for _ in range(10):
            sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
            job = sa._session.job
            name = job.dst.name
            assert len(_re.findall(r"-arranged-\d{8}-\d{6}-[0-9a-f]{6}", name)) == 1, name
            assert _re.fullmatch(r"My Project-arranged-\d{8}-\d{6}-[0-9a-f]{6}\.3mf", name), name
            job.cancel()
            join(job)
            log["project_path"] = str(tmp / "storage" / name)  # OrcaSlicer now has the copy open
        log["project_path"] = str(tmp / "my-arranged-plan.3mf")  # a name that only looks like it is kept whole
        sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        assert sa._session.job.dst.name.startswith("my-arranged-plan-arranged-")
        sa._session.job.cancel()
        join(sa._session.job)


def test_a_requirements_check_that_cannot_start_says_why_and_can_be_retried():
    sa = t.sa
    real = sa.threading.Thread

    class Refused:
        def __init__(self, **kw):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")
    saved = sa._DEPS
    try:
        sa._DEPS = None
        sa.threading.Thread = Refused
        sa._warm_deps()
        assert not sa._checking.is_set(), "a check that never started must not look like it is running"
        rows = sa.requirements(wait=False)
        assert [r["status"] for r in rows] == ["missing", "missing"], rows
        assert all("can't start new thread" in r["detail"] for r in rows), rows
        sa.threading.Thread = real
        sa._warm_deps(refresh=True)  # Check again
        end = time.monotonic() + DEADLINE
        while sa._checking.is_set():
            assert time.monotonic() < end
            time.sleep(0.01)
        assert [r["status"] for r in sa.requirements(wait=False)] == ["ok", "ok"]
    finally:
        sa.threading.Thread, sa._DEPS = real, saved
        sa._checking.clear()


def test_page_copies_sent_as_a_whole_float_are_accepted():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, _ = load(tmp, project)
        started, release = gate(sa)
        sa._panel.on_message({**selection(sa), "action": "fill", "spacing": 2, "copies": 10.0})
        job = sa._session.job
        assert job is not None and job.p.copies == 10 and type(job.p.copies) is int, log["posts"][-1]
        job.cancel()
        release.set()
        join(job)



# ---------------------------------------------------------------- two OrcaSlicer windows or processes, one storage folder

def test_a_second_window_does_not_undo_the_first_windows_settings():
    """Each window keeps its own session; settings.json is shared. A run in one must not write back the other's
    stale copy of the file."""
    sa = t.sa
    with tempfile.TemporaryDirectory() as d:
        a, b = sa._Session(lambda: d), sa._Session(lambda: d)
        assert a.prefs() == {} and b.prefs() == {}  # both windows opened before any run
        b._remember("fill", {"rotation": "keep", "copies": 5}, sa.Params(spacing=3, copies=5, fill=True))
        a._remember("arrange", {"rotation": "auto"}, sa.Params(spacing=1))
        saved = json.loads(Path(d, sa.PREFS_FILE).read_text(encoding="utf-8"))
        assert saved == {"spacing": 1, "rotation": "auto", "copies": 5}, saved  # arrange keeps the limit B set
        assert a.prefs() == saved


def test_settings_that_cannot_be_read_right_now_are_not_overwritten():
    """Another window replacing settings.json can make a read fail for a moment (Windows: sharing violation)."""
    sa = t.sa
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, sa.PREFS_FILE)
        path.write_text('{"spacing": 4, "rotation": "right", "copies": 7}', encoding="utf-8")
        session = sa._Session(lambda: d)
        real = Path.read_text

        def busy(self, *a, **kw):
            if self.name == sa.PREFS_FILE:
                raise PermissionError("being replaced by another process")
            return real(self, *a, **kw)
        Path.read_text = busy
        try:
            session._remember("arrange", {"rotation": "auto"}, sa.Params(spacing=1))
        finally:
            Path.read_text = real
        assert json.loads(path.read_text(encoding="utf-8")) == {"spacing": 4, "rotation": "right", "copies": 7}
        session._remember("arrange", {"rotation": "auto"}, sa.Params(spacing=1))  # readable again: saved
        assert json.loads(path.read_text(encoding="utf-8")) == {"spacing": 1, "rotation": "auto", "copies": 7}


def test_pruning_never_removes_a_job_another_window_is_running():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        started, release = gate(sa)
        page = page_of(sa, log)
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        job = sa._session.job
        assert started.wait(DEADLINE)
        jobs = tmp / "storage" / "jobs"
        now = time.time()
        os.utime(job.src.parent, (now - 120, now - 120))
        for i in range(sa.JOBS_KEEP + 2):  # failed runs of the other window, all newer
            (jobs / f"other{i:02d}").mkdir()
        other = sa._Session(lambda: str(tmp / "storage"))  # the second window, with no job of its own
        other._prune_jobs(jobs)
        assert job.src.is_file(), "the other window deleted a running job's project snapshot"
        assert len([p for p in jobs.iterdir() if p.name.startswith("other")]) == sa.JOBS_KEEP - 1
        release.set()
        drive_page(page, log, lambda: job.state == "done", ui)
        assert not job.src.parent.exists(), "a finished job leaves no folder behind"


def test_the_tab_icon_is_never_seen_half_written():
    """Two windows start together: one writes the icon while the other's host reads it."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        icon = tmp / "storage" / sa.ICON_FILE
        icon.unlink(missing_ok=True)
        seen = []
        real = Path.write_bytes

        def slow(self, data):
            n = real(self, data[: len(data) // 2])  # half way through the write, the other window reads
            seen.append(icon.read_bytes() if icon.exists() else None)
            return n + (real(self, data) - len(data) // 2)
        Path.write_bytes = slow
        log["in_callback"] = True
        try:
            assert sa._icon_path() == str(icon)
        finally:
            Path.write_bytes = real
            log["in_callback"] = False
        assert seen and all(b in (None, sa.ICON_PNG) for b in seen), "the icon was readable half written"
        assert icon.read_bytes() == sa.ICON_PNG and [p.name for p in icon.parent.glob("*.tmp")] == []



# ---------------------------------------------------------------- outside review, 2026-12

def test_a_result_finished_before_the_saving_post_is_not_overwritten():
    """The page's poll can finish the job on the UI thread between the worker marking it ready and posting
    "saving": the saved result must stay what the job says."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        real_init, polled = sa._Job.__init__, []

        class RacingLock:  # the worker's lock; once it lets go of a ready job, the UI thread's poll runs first
            def __init__(self, job):
                self.job, self.inner = job, threading.RLock()  # like the job's own lock: post() re-enters it

            def __enter__(self):
                return self.inner.__enter__()

            def __exit__(self, *exc):
                self.inner.__exit__(*exc)
                if self.job.state == "ready" and not polled and threading.current_thread() is self.job.thread:
                    polled.append(True)
                    page.on_message({"action": "poll"})

        def init(self, *a, **kw):
            real_init(self, *a, **kw)
            self.lock = RacingLock(self)
        sa._Job.__init__ = init
        try:
            page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
            job = sa._session.job
            join(job)
        finally:
            sa._Job.__init__ = real_init
        assert polled
        assert job.state == "done", job.state
        assert job.snapshot()["msg"]["code"] == "done" and job.snapshot()["path"], job.snapshot()


def test_a_worker_that_cannot_start_leaves_no_stuck_job():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        real = threading.Thread.start

        def denied(self):
            raise PermissionError("threads are not allowed")
        threading.Thread.start = denied
        try:
            page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        finally:
            threading.Thread.start = real
        last = log["page_posts"][-1][0]
        assert last["error"] and not last["busy"] and "threads are not allowed" in last["text"], last
        assert sa._session.job is None or not sa._session.job.active
        assert list((tmp / "storage" / "jobs").iterdir()) == [], "the snapshot and its running marker are left"
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # the next click runs
        job = sa._session.job
        drive_page(page, log, lambda: job.state == "done", ui)
        # After a finished job, a worker that cannot start announces nothing: the page never hears of a new job
        # it would have to forget again, and the finished one stays the session's job
        seen = len(log["page_posts"])
        threading.Thread.start = denied
        try:
            page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
        finally:
            threading.Thread.start = real
        posts = [m for m, *_ in log["page_posts"][seen:]]
        assert not any(m.get("start") for m in posts), posts
        assert posts[-1]["error"] and posts[-1]["msg"]["code"] == "start_failed" and posts[-1]["start_error"], posts
        assert sa._session.job is job and job.state == "done"
        # an error that does not answer Arrange or Fill is not marked as a start: the page keeps the result
        real_sync = sa._session.sync

        def broken():
            raise RuntimeError("context unreadable")
        sa._session.sync = broken
        try:
            page.on_message({"action": "poll"})
        finally:
            sa._session.sync = real_sync
        last = log["page_posts"][-1][0]
        assert last["msg"]["code"] == "start_failed" and "start_error" not in last, last


def test_settings_are_not_sent_until_they_are_known():
    """A sync before storage is known, or while settings.json cannot be read, sends no settings (the page takes
    the first ones it gets) and caches nothing, so the saved ones arrive on a later sync."""
    sa = t.sa
    with tempfile.TemporaryDirectory() as d:
        Path(d, sa.PREFS_FILE).write_text('{"spacing": 3, "rotation": "keep"}', encoding="utf-8")
        known = []

        def storage():
            if not known:
                raise RuntimeError("the plugin's storage folder is not known yet")
            return d
        session = sa._Session(storage)
        assert session.prefs() is None
        known.append(True)
        real = Path.read_text

        def busy(self, *a, **kw):
            if self.name == sa.PREFS_FILE:
                raise PermissionError("being replaced by another process")
            return real(self, *a, **kw)
        Path.read_text = busy
        try:
            assert session.prefs() is None
        finally:
            Path.read_text = real
        assert session.prefs() == {"spacing": 3, "rotation": "keep"}

def test_a_saved_rotation_of_the_wrong_type_is_dropped():
    """settings.json edited by hand: a list or object as rotation is ignored, not a TypeError on every sync."""
    sa = t.sa
    with tempfile.TemporaryDirectory() as d:
        for bad in ("[]", "{}", "[1]", "null", "90"):
            Path(d, sa.PREFS_FILE).write_text('{"spacing": 3, "rotation": %s}' % bad, encoding="utf-8")
            assert sa._Session(lambda: d).prefs() == {"spacing": 3}, bad


def test_two_windows_saving_settings_at_once_lose_nothing():
    """Window A (Arrange) reads settings.json; window B (Fill) saves a new copy limit before A writes. A must not
    write its stale read back: the read, merge and replace are one locked step across processes."""
    sa = t.sa
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, sa.PREFS_FILE)
        path.write_text('{"spacing": 2, "rotation": "auto", "copies": 10}', encoding="utf-8")
        a, b = sa._Session(lambda: d), sa._Session(lambda: d)
        read_once, go_on = threading.Event(), threading.Event()
        real = sa._Session._read_prefs

        def slow_read(folder):
            found = real(folder)
            if threading.current_thread().name == "window-a" and not read_once.is_set():
                read_once.set()
                assert go_on.wait(DEADLINE)
            return found
        sa._Session._read_prefs = staticmethod(slow_read)
        try:
            win_a = threading.Thread(name="window-a", target=a._remember,
                                     args=("arrange", {"rotation": "auto"}, sa.Params(spacing=5)))
            win_a.start()
            assert read_once.wait(DEADLINE)
            win_b = threading.Thread(name="window-b", target=b._remember,
                                     args=("fill", {"rotation": "auto", "copies": 99}, sa.Params(spacing=2, copies=99, fill=True)))
            win_b.start()
            win_b.join(0.5)  # with a lock B waits for A; without one it has written by now
            go_on.set()
            win_a.join(DEADLINE)
            win_b.join(DEADLINE)
        finally:
            sa._Session._read_prefs = staticmethod(real)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["copies"] == 99, saved
        assert [p.name for p in Path(d).iterdir() if p.suffix == ".tmp"] == []



def test_settings_held_by_a_stuck_window_are_left_alone():
    sa = t.sa
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, sa.PREFS_FILE)
        path.write_text('{"spacing": 4, "copies": 7}', encoding="utf-8")
        session = sa._Session(lambda: d)
        real_wait = sa.LOCK_WAIT
        sa.LOCK_WAIT = 0.1
        try:
            with sa._file_lock(Path(d, sa.PREFS_FILE + ".lock")):  # another window holds it and does not let go
                start = time.monotonic()
                session._remember("arrange", {"rotation": "keep"}, sa.Params(spacing=1))
                assert time.monotonic() - start < 2, "the UI thread waited too long"
        finally:
            sa.LOCK_WAIT = real_wait
        assert json.loads(path.read_text(encoding="utf-8")) == {"spacing": 4, "copies": 7}
        session._remember("arrange", {"rotation": "keep"}, sa.Params(spacing=1))  # free again: saved
        assert json.loads(path.read_text(encoding="utf-8")) == {"spacing": 1, "rotation": "keep", "copies": 7}



def test_a_poll_never_sees_a_finished_job_with_its_running_text():
    """_end changes the state; a poll right after must already get the final text and message with it."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        real_init, seen = sa._Job.__init__, []

        class WatchedLock:  # what a poll would read the moment the worker lets go of the lock
            def __init__(self, job):
                self.job, self.inner = job, threading.RLock()  # like the job's own lock: post() re-enters it

            def __enter__(self):
                return self.inner.__enter__()

            def __exit__(self, *exc):
                self.inner.__exit__(*exc)
                if not self.job.active and threading.current_thread() is self.job.thread and not seen:
                    seen.append(None)  # first: snapshot() takes this lock again
                    seen[0] = self.job.snapshot()

        def init(self, *a, **kw):
            real_init(self, *a, **kw)
            self.lock = WatchedLock(self)

        def broken(src, p, progress=None, **kw):
            progress(0, 1, sa.Phase("Placing parts", "place"))
            raise RuntimeError("geometry exploded")
        sa._Job.__init__, real_plan = init, sa.plan_3mf
        sa.plan_3mf = broken
        try:
            page.on_message({**selection(sa), "action": "arrange", "spacing": 1})
            join(sa._session.job)
        finally:
            sa._Job.__init__, sa.plan_3mf = real_init, real_plan
        [snap] = seen
        assert not snap["busy"] and snap["error"], snap
        assert snap["msg"]["code"] == "failed" and "geometry exploded" in snap["text"], snap



# ---------------------------------------------------------------- the plugin mesh (ui-foundation python/mesh.py, embedded)

def registry():
    return sys.modules.get("orca_plugin_mesh")


def test_organizer_joins_the_plugin_mesh_and_leaves_with_its_tab():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, *_ = load(tmp, project)
        entry = registry().entries["organizer"]
        assert entry["name"] == "Organizer" and entry["version"] == sa.VERSION, entry
        assert entry["foundation"] == sa.MESH_FOUNDATION and entry["page"] == {"kind": "tab", "label": "Organizer"}
        assert entry["state"] == "ready" and entry["caps"] == {} and entry["printers"] == []
        assert "organizer_mesh" not in sys.modules, "the embedded module stays private to this plugin"
        assert any(th.name == "organizer-mesh" for th in threading.enumerate()), "no beat thread"
        page = page_of(sa, log)
        page.get_ui()
        page.on_unload()
        assert "organizer" not in registry().entries, "still listed after the tab unloaded"
        page.on_load()  # the tab loads again: back on the mesh
        assert registry().entries["organizer"]["session"] != entry["session"]
        page.on_unload()


def test_a_mesh_beat_that_cannot_start_is_replaced_by_the_page_polls():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        real = threading.Thread.start

        def denied(self):
            if self.name == "organizer-mesh":
                raise PermissionError("threads are not allowed")
            return real(self)
        threading.Thread.start = denied
        try:
            sa, log, *_ = load(tmp, project)
        finally:
            threading.Thread.start = real
        assert "organizer" in registry().entries, "the plugin must still join"
        page = page_of(sa, log)
        page.get_ui()
        registry().entries = {**registry().entries, "organizer": {**registry().entries["organizer"], "ts": 0}}
        page.on_message({"action": "poll"})
        assert registry().entries["organizer"]["ts"] > 0, "a page poll did not keep the entry fresh"
        page.on_unload()


def test_a_broken_mesh_never_stops_the_plugin():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        page.on_unload()
        sa.MESH_PY = "raise ImportError('a future mesh.py this file cannot run')"
        sa._mesh_state["module"] = None
        page.on_load()
        assert "organizer" not in registry().entries
        page.get_ui()
        page.on_message({**selection(sa), "action": "arrange", "spacing": 1})  # Arrange still runs
        job = sa._session.job
        drive_page(page, log, lambda: job.state == "done", ui)


def test_leaving_the_mesh_writes_nothing_outside_the_storage_folder():
    """Like OrcaSlicer: storage lives under <data dir>/orca_plugins/<plugin>/; unload must not create <data dir>/organizer."""
    with tempfile.TemporaryDirectory() as d:
        data = Path(d) / "OrcaSlicer"
        (data / "system").mkdir(parents=True)  # OrcaSlicer makes it at startup, before any plugin loads
        tmp = data / "orca_plugins" / "orca_organizer"
        tmp.mkdir(parents=True)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, *_ = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        assert "organizer" in registry().entries, "the registry must still work"
        page.on_unload()
        assert "organizer" not in registry().entries
        assert sorted(p.name for p in data.iterdir()) == ["orca_plugins", "system"], list(data.iterdir())


def test_the_plugin_version_constant_is_the_metadata_version():
    sa = t.sa
    header = re.search(r'^# version = "([^"]+)"', Path(sa.__file__).read_text(encoding="utf-8"), re.M).group(1)
    assert sa.VERSION == header


def test_saved_copies_are_listed_and_old_ones_removed_only_when_asked():
    """The panel shows how many arranged copies the storage folder holds and their size, and removes the ones older
    than COPIES_OLD_DAYS only when the page asks (the page asks after the user confirms). Nothing else is touched:
    newer copies, the copy open in OrcaSlicer, the last run's copy, other files, and folders."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        page = page_of(sa, log)
        page.get_ui()
        storage = tmp / "storage"
        storage.mkdir(exist_ok=True)
        old = time.time() - (sa.COPIES_OLD_DAYS + 1) * 86400

        def copy(name, size, mtime=None):
            f = storage / name
            f.write_bytes(b"x" * size)
            if mtime:
                os.utime(f, (mtime, mtime))
            return f

        a = copy("A-arranged-20261101-101010-aaaaaa.3mf", 100, old)
        b = copy("B-arranged-20261102-101010-bbbbbb.3mf", 200, old)
        open_now = copy("C-arranged-20261103-101010-cccccc.3mf", 400, old)  # open in OrcaSlicer: kept
        new = copy("D-arranged-20261212-101010-dddddd.3mf", 800)
        other = copy("notes.3mf", 1600, old)  # not the plugin's name: never counted or removed
        (storage / "E-arranged-20261101-101010-eeeeee.3mf").mkdir()  # a folder with the name: left alone
        (tmp / "via-link").symlink_to(storage, target_is_directory=True)
        log["project_path"] = str(tmp / "via-link" / open_now.name)  # the same file, spelled another way
        page.on_message({"action": "poll"})
        copies = log["page_posts"][-1][0]["copies"]
        token = copies["token"]
        assert copies == {"count": 4, "bytes": 1500, "old": 2, "old_bytes": 300, "days": sa.COPIES_OLD_DAYS,
                          "token": token}, copies
        page.on_message({"action": "remove_copies", "token": token})
        last = log["page_posts"][-1][0]
        recovery = Path(last["removed"]["recovery"])
        assert recovery.parent == storage and recovery.name.startswith("removed-")
        assert last["removed"] == {"count": 2, "bytes": 300, "failed": 0, "recovery": str(recovery)}, last
        assert (recovery / a.name).read_bytes() == b"x" * 100
        assert last["copies"] == {"count": 2, "bytes": 1200, "old": 0, "old_bytes": 0, "days": sa.COPIES_OLD_DAYS}
        assert not a.exists() and not b.exists() and open_now.exists() and new.exists() and other.exists()
        assert [p.read_bytes() for p in storage.glob("removed-*/*.3mf") if p.name == a.name] == [b"x" * 100]
        page.on_message({"action": "poll"})
        assert "removed" not in log["page_posts"][-1][0], "a poll does not repeat the removal's outcome"

        c = copy("F-arranged-20261101-101010-ffffff.3mf", 50, old)  # one that cannot be removed: counted, kept
        token = sa._session.copies()["token"]
        real = sa.Path.rename

        def refuse(self, *args, **kw):
            if self == c:
                raise PermissionError("in use")
            return real(self, *args, **kw)
        sa.Path.rename = refuse
        try:
            page.on_message({"action": "remove_copies", "token": token})
        finally:
            sa.Path.rename = real
        assert log["page_posts"][-1][0]["removed"] == {"count": 0, "bytes": 0, "failed": 1} and c.exists()


def test_saved_copies_are_unknown_until_storage_is():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        project = tmp / "proj.3mf"
        t.make_project(project)
        sa, log, pending, opened, ui = load(tmp, project)
        sa._storage_dir["path"] = None
        assert sa._session.copies() is None
        sa._session.remove_copies()
        assert log["posts"][-1]["removed"]["unavailable"]


def old_copy(folder, name):
    path = folder / f"{name}-arranged-20261101-010203-aaaaaa.3mf"
    path.write_bytes(b"old")
    old = time.time() - 8 * 86400
    os.utime(path, (old, old))
    return path


def test_cleanup_requires_the_unchanged_offer_and_a_readable_folder():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sa, log, *_ = load(tmp, tmp / "source.3mf")
        session, folder = sa._session, Path(sa._storage_path())
        folder.mkdir(exist_ok=True)
        a, b = old_copy(folder, "A"), old_copy(folder, "B")
        log["project_path"] = str(a)

        def remove(token):
            session.on_message({"action": "remove_copies", "token": token})
            return log["posts"][-1]

        def offered():
            offer = session.copies()
            assert offer["token"] == session.copies()["token"]
            return offer["token"]

        assert remove(None)["removed"]["changed"]
        token = offered()
        log["project_path"] = str(b)  # same count, different candidate
        assert remove(token)["removed"]["changed"] and a.exists() and b.exists()
        token = offered()
        log["project_path"] = str(tmp / "another.3mf")  # one becomes two
        assert remove(token)["copies"]["old"] == 2 and a.exists() and b.exists()
        token = offered()
        old = a.stat().st_mtime_ns
        a.rename(tmp / "backup")
        a.write_bytes(b"new")
        os.utime(a, ns=(old, old))
        assert remove(token)["removed"]["changed"] and a.read_bytes() == b"new" and b.exists()
        token = offered()
        c = old_copy(folder, "C")
        assert remove(token)["removed"]["changed"] and len(outputs(tmp)) == 3
        token = offered()
        c.write_bytes(b"edited")
        assert remove(token)["removed"]["changed"] and len(outputs(tmp)) == 3
        token = offered()
        real = Path.iterdir
        def denied(path):
            if path == folder:
                raise PermissionError("listing denied")
            return real(path)
        Path.iterdir = denied
        try:
            reply = remove(token)
            assert reply["removed"]["unavailable"] and reply["copies"] is None
        finally:
            Path.iterdir = real
        assert remove(token)["removed"]["changed"] and len(outputs(tmp)) == 3


def test_cleanup_detects_a_replacement_during_the_move():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sa, log, *_ = load(tmp, tmp / "source.3mf")
        folder = Path(sa._storage_path())
        a, b = old_copy(folder, "A"), old_copy(folder, "B")
        token = sa._session.copies()["token"]
        rename = Path.rename

        def replace(path, dst):
            if path == a:
                rename(path, tmp / "original")
                path.write_bytes(b"other work")
            return rename(path, dst)

        Path.rename = replace
        try:
            sa._session.remove_copies(token)
        finally:
            Path.rename = rename
        removed = log["posts"][-1]["removed"]
        assert removed.get("changed") and removed["count"] == 0
        assert a.read_bytes() == b"other work" and b.read_bytes() == b"old"


def test_publishing_does_not_touch_a_replaced_stage_or_existing_marker():
    for mode in ("stage", "marker", "destination"):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            src = tmp / "test.3mf"
            t.make_project(src)
            sa, log, pending, opened, _ = load(tmp, src)
            sa._panel.on_message({**selection(sa), "action": "arrange", "spacing": 1, "rotation": "keep"})
            job = sa._session.job
            join(job)
            assert job.state == "ready"
            marker = job.dst.parent / f"last-copy.{job.id}"
            other = {"stage": job.stage, "marker": marker, "destination": job.dst}[mode]
            other.write_bytes(b"previous work")
            job.finish(open_now=True)
            assert job.state == "failed" and not opened and job.path is None
            assert other.read_bytes() == b"previous work"
            assert mode == "destination" or not job.dst.exists()
            assert mode == "marker" or not marker.exists()


def test_cleanup_protects_other_windows_aliases_and_the_last_success_after_restart():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "source.3mf"
        t.make_project(src)
        a, left, *_ = load(tmp, src)
        folder = Path(a._storage_path())
        folder.mkdir(exist_ok=True)
        old = old_copy(folder, "A")
        token = a._session.copies()["token"]
        b, right, *_ = load(tmp, src)
        right["project_path"] = str(old)
        a._session.on_message({"action": "remove_copies", "token": token})
        assert old.exists() and left["posts"][-1]["removed"]["changed"]
        assert a._session.copies()["busy"] and not a._session.copies()["old"]
        right["plate_index"] = 0
        b._session.on_message({**selection(b), "action": "arrange", "rotation": "keep", "spacing": 1})
        job = b._session.job
        join(job)
        job.finish(open_now=False)
        age = time.time() - 8 * 86400
        os.utime(job.path, (age, age))
        right["project_path"] = str(job.path)
        assert not a._session.copies()["old"] and job.path.exists()
        src.write_bytes(b"invalid project")
        b._session.on_message({**selection(b), "action": "arrange", "spacing": 1})
        join(b._session.job)
        assert b._session.job.state == "failed"
        page_of(a, left).on_unload()
        page_of(b, right).on_unload()
        c, current, *_ = load(tmp, src)
        alias = tmp / "alias.3mf"
        alias.symlink_to(old)
        current["project_path"] = str(alias)
        assert c._session.copies()["old"] == 0
        current["project_path"] = str(src)
        offer = c._session.copies()
        assert offer["old"] == 1 and offer["old_bytes"] == 3
        c._session.on_message({"action": "remove_copies", "token": offer["token"]})
        assert not old.exists() and job.path.exists()
        assert current["posts"][-1]["removed"]["count"] == 1
        page_of(c, current).on_unload()


def test_dependencies_are_ranged_and_ci_tests_the_same_ranges():
    """OrcaSlicer installs what the metadata block asks for; CI and the release job must test exactly that."""
    root = Path(t.sa.__file__).parent
    deps = json.loads(re.search(r"^# dependencies = (\[.*\])$", (root / "shape_arrange.py").read_text(encoding="utf-8"), re.M).group(1))
    assert len(deps) == 2 and all(re.fullmatch(r"[a-z]+>=[\d.]+,<[\d.]+", d) for d in deps), deps
    for workflow in ("ci.yml", "release.yml"):
        text = (root / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
        runs = [line for line in text.splitlines() if "uv run" in line]
        assert runs and all(all(f'--with "{d}"' in line for d in deps) for line in runs), (workflow, runs)


if __name__ == "__main__":
    test_click_requires_the_same_plate_and_project_before_export()
    test_poll_can_acknowledge_a_lost_start_without_publishing_before_cancel()
    test_cancel_after_staging_reports_a_locked_file_and_retries_only_that_file()
    test_failed_start_preserves_preferences_on_disk_and_in_memory()
    test_cleanup_requires_the_unchanged_offer_and_a_readable_folder()
    test_cleanup_detects_a_replacement_during_the_move()
    test_publishing_does_not_touch_a_replaced_stage_or_existing_marker()
    test_cleanup_protects_other_windows_aliases_and_the_last_success_after_restart()
    test_saved_copies_are_listed_and_old_ones_removed_only_when_asked()
    test_saved_copies_are_unknown_until_storage_is()
    if os.name == "posix":
        import subprocess
        subprocess.run([sys.executable, "-IB", str(ROOT / "tests" / "test_project_files.py")], check=True, timeout=DEADLINE)
    test_dependencies_are_ranged_and_ci_tests_the_same_ranges()
    test_arrange_runs_off_ui_thread_and_finishes_on_it()
    test_fill_button_adds_copies()
    test_fill_takes_a_copy_limit_from_the_page()
    test_closed_panel_keeps_the_job_and_reopening_recovers_the_result()
    test_one_job_at_a_time_with_its_own_files_and_earlier_results_kept()
    test_cancel_while_running_writes_and_opens_nothing()
    test_cancel_racing_the_end_of_the_calculation_wins_cleanly()
    test_cancel_after_the_result_and_before_finish_writes_nothing()
    test_write_failure_reports_and_keeps_earlier_results()
    test_cancel_while_saving_answers_and_leaves_no_file()
    test_snapshot_cleanup_failure_still_finishes_and_frees_the_session()
    test_snapshot_cleanup_failure_still_ends_a_cancelled_job()
    test_open_failure_still_shows_the_saved_path()
    test_bad_spacing_is_rejected_before_export()
    test_result_text_is_honest_about_estimates_and_limits()
    test_pages_capability_registered_next_to_the_script()
    test_tab_icon_is_the_brand_tile()
    test_old_hosts_keep_only_the_script()
    test_page_hooks_are_safe_without_base_hooks()
    test_page_arranges_and_opens_without_the_plugin_manager()
    test_script_panel_and_page_share_one_session()
    test_page_stale_ids_are_rejected()
    test_page_that_looked_away_saves_without_opening()
    test_reloaded_tab_recovers_state_and_unload_stops_posts()
    test_context_reports_stale_runs_and_empty_projects()
    test_keep_orientation_option()
    test_right_angle_rotation_option()
    test_last_settings_are_remembered_for_the_next_session()
    test_settings_are_read_once_storage_is_known()
    test_failed_run_is_flagged_as_error_for_the_page()
    test_old_failed_snapshots_are_pruned_but_never_a_running_job()
    test_unexpected_failure_keeps_the_raw_error_as_details()
    test_progress_is_structured_and_counts_only_real_totals()
    test_host_language_is_passed_to_the_page()
    test_script_result_and_page_language_follow_the_host_in_all_seven_languages()
    test_host_language_reads_app_info_then_the_old_app_language()
    test_every_user_reachable_error_has_cause_and_next_step()
    test_result_message_is_structured_and_open_wording_is_neutral()
    test_start_error_is_explained_for_the_page()
    test_plugin_loads_without_numpy_and_pillow_and_refuses_to_run()
    test_requirements_are_reported_found_with_their_version()
    test_nothing_is_checked_at_import_or_while_registering()
    test_check_again_runs_off_the_ui_thread_and_sees_new_installs()
    test_start_does_not_wait_for_the_first_check()
    test_package_names_what_is_missing()
    test_launcher_finds_orcaslicer_on_each_platform()
    test_host_without_plate_index_dirty_flag_or_object_count()
    test_a_failing_page_is_logged_once_and_the_others_still_get_posts()
    test_unexpected_start_error_is_logged_and_explained()
    test_failed_export_leaves_no_job_folder()
    test_failed_marker_write_leaves_no_job_folder()
    test_job_folders_that_cannot_be_removed_do_not_stop_the_run()
    test_storage_and_icon_when_the_host_does_not_answer()
    test_script_shows_the_open_panel_instead_of_a_second_one()
    test_requirements_check_is_not_started_twice()
    test_rearranging_the_opened_copy_keeps_one_suffix_in_its_name()
    test_a_requirements_check_that_cannot_start_says_why_and_can_be_retried()
    test_page_copies_sent_as_a_whole_float_are_accepted()
    test_a_second_window_does_not_undo_the_first_windows_settings()
    test_settings_that_cannot_be_read_right_now_are_not_overwritten()
    test_pruning_never_removes_a_job_another_window_is_running()
    test_the_tab_icon_is_never_seen_half_written()
    test_a_result_finished_before_the_saving_post_is_not_overwritten()
    test_a_worker_that_cannot_start_leaves_no_stuck_job()
    test_settings_are_not_sent_until_they_are_known()
    test_a_saved_rotation_of_the_wrong_type_is_dropped()
    test_two_windows_saving_settings_at_once_lose_nothing()
    test_settings_held_by_a_stuck_window_are_left_alone()
    test_a_poll_never_sees_a_finished_job_with_its_running_text()
    test_organizer_joins_the_plugin_mesh_and_leaves_with_its_tab()
    test_a_mesh_beat_that_cannot_start_is_replaced_by_the_page_polls()
    test_a_broken_mesh_never_stops_the_plugin()
    test_leaving_the_mesh_writes_nothing_outside_the_storage_folder()
    test_the_plugin_version_constant_is_the_metadata_version()
    print("ok")
