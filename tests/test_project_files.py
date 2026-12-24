"""POSIX file races. Run with python tests/test_project_files.py (no slicer or raster libraries)."""

import contextlib
import errno
import io
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shape_arrange as sa  # noqa: E402


def project(label):
    """A small, deterministic 3MF. The two labels have equal byte length."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr(zipfile.ZipInfo("[Content_Types].xml"),
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                   '</Types>')
        z.writestr(zipfile.ZipInfo("_rels/.rels"),
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="r" Target="/3D/3dmodel.model" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr(zipfile.ZipInfo("3D/3dmodel.model"),
                   f'<model xmlns="{sa.CORE[1:-1]}" unit="millimeter" xml:lang="en-US">'
                   f'<metadata name="Title">{label}</metadata><resources><object id="1" type="model"><mesh>'
                   '<vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>'
                   '<vertex x="0" y="1" z="0"/><vertex x="0" y="0" z="1"/></vertices>'
                   '<triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
                   '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/></triangles>'
                   '</mesh></object></resources><build><item objectid="1"/></build></model>')
    return data.getvalue()


@contextlib.contextmanager
def holding(path, edit=None):
    """Keep a real descriptor open until the parent closes the pipe. No scheduling sleeps."""
    command = """
import fcntl, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, '.')
import shape_arrange as sa
p = Path(sys.argv[1])
with p.open('r+b') as f:
    if sys.argv[2] == 'lock':
        fcntl.flock(f, fcntl.LOCK_EX)
    else:
        sa.LOCK_WAIT = 0
        plugin = SimpleNamespace(storage=lambda: str(p.parent))
        sa.orca = SimpleNamespace(host=SimpleNamespace(plugin=plugin, plater=lambda: SimpleNamespace(project_path=str(p))))
        sa._session = sa._Session(sa._storage_path)
        sa._remember_storage()
    print('ready', flush=True)
    data = sys.stdin.buffer.read()
    if data:
        f.write(data)
        f.truncate()
"""
    action = "edit" if edit else "lock"
    with subprocess.Popen([sys.executable, "-IB", "-c", command, path, action], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            assert select.select([child.stdout], [], [], 15)[0] and child.stdout.readline() == b"ready\n"
            yield
        finally:
            try:
                child.communicate(input=edit, timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                raise
            assert child.returncode == 0


def save(path, data, *, replace=True):
    """A second process saves the project, optionally in place with the original mtime."""
    command = """
import os, sys
from pathlib import Path
p = Path(sys.argv[1])
if sys.argv[2] == 'replace':
    tmp = p.with_suffix('.new')
    tmp.write_bytes(sys.stdin.buffer.read())
    tmp.replace(p)
else:
    st = p.stat()
    p.write_bytes(sys.stdin.buffer.read())
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
"""
    subprocess.run([sys.executable, "-IB", "-c", command, path, "replace" if replace else "edit"],
                   input=data, check=True, timeout=15)


@unittest.skipUnless(os.name == "posix", "POSIX file races")
class ProjectFiles(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.window = SimpleNamespace(project_path="")
        host = SimpleNamespace(plater=lambda: self.window)
        self.enterContext(patch.object(sa, "orca", SimpleNamespace(host=host)))
        self.session = sa._Session(lambda: self.folder)
        self.session.watch_window(self.folder)
        self.addCleanup(self.session._locks.close)
        self.posts = []
        self.session.attach(SimpleNamespace(is_open=lambda: True, post=self.posts.append))
        self.original, self.edited = project("saved"), project("edits")

    def old(self, name):
        path = self.folder / f"{name}-arranged-20261101-010203-aaaaaa.3mf"
        path.write_bytes(self.original)
        old = time.time() - (sa.COPIES_OLD_DAYS + 1) * 86400
        os.utime(path, (old, old))
        return path

    def remove(self, token):
        self.session.remove_copies(token)
        return self.posts[-1]["removed"]

    def readable(self, path, data):
        self.assertTrue(path.is_file(), f"Missing project file {path}")
        self.assertEqual(path.read_bytes(), data)
        with zipfile.ZipFile(path) as z:
            self.assertIsNone(z.testzip())
            model = sa.ET.fromstring(z.read("3D/3dmodel.model"))
            self.assertEqual(model.find(sa.CORE + "build/" + sa.CORE + "item").get("objectid"), "1")

    def test_project_locked_by_an_external_editor_can_be_retried(self):
        a, b = map(self.old, "AB")
        token = self.session.copies()["token"]
        with holding(a):
            removed = self.remove(token)
            self.assertEqual((removed["count"], removed["failed"]), (1, 1))
            self.readable(a, self.original)
            self.readable(Path(removed["recovery"]) / b.name, self.original)
        retry = self.remove(self.session.copies()["token"])
        self.assertEqual((retry["count"], retry["failed"]), (1, 0))
        self.readable(Path(retry["recovery"]) / a.name, self.original)

    def test_editor_registering_while_busy_protects_the_open_copy(self):
        path = self.old("Open")
        token = self.session.copies()["token"]
        with contextlib.ExitStack() as stack:
            with sa._file_lock(self.folder / "copies.lock"):
                stack.enter_context(holding(path, self.edited))
            self.assertTrue(self.remove(token).get("changed"))
            self.assertTrue(self.session.copies()["busy"])
            self.readable(path, self.original)
        self.readable(path, self.edited)
        fresh = self.session.copies()
        self.assertNotIn("busy", fresh)
        self.assertEqual(fresh["old"], 0)

    def test_editor_arriving_during_move_gets_its_file_back(self):
        a, b = map(self.old, "AB")
        token = self.session.copies()["token"]
        rename = Path.rename

        def opened(path, dst):
            if path == a:
                stack.enter_context(holding(path, self.edited))
            return rename(path, dst)

        with contextlib.ExitStack() as stack, patch.object(Path, "rename", opened):
            result = self.remove(token)
            self.assertTrue(result.get("changed"), result)
            self.assertEqual(result["count"], 0)
            self.assertTrue(self.session.copies()["busy"])
            self.readable(a, self.original)
            self.readable(b, self.original)
        self.readable(a, self.edited)

    def test_same_size_edit_during_move_only_moves_the_confirmed_prefix(self):
        a, b, c = map(self.old, "ABC")
        token = self.session.copies()["token"]
        rename = Path.rename

        def edit(path, dst):
            if path == b:
                save(path, self.edited, replace=False)
            return rename(path, dst)

        with patch.object(Path, "rename", edit):
            result = self.remove(token)
        self.assertTrue(result.get("changed"), result)
        self.assertEqual((result["count"], result["bytes"], result["failed"]), (1, len(self.original), 0))
        folder = Path(result["recovery"])
        self.assertEqual(list(folder.iterdir()), [folder / a.name])
        self.readable(folder / a.name, self.original)
        self.readable(b, self.edited)
        self.readable(c, self.original)
        self.assertTrue(self.remove(token)["changed"])

    def test_replacement_and_a_second_save_during_rollback_keep_both(self):
        a, b = map(self.old, "AB")
        token = self.session.copies()["token"]
        rename = Path.rename
        later = project("later")

        def race(path, dst):
            if path == a:
                save(path, self.edited)
                rename(path, dst)
                save(path, later)
                return dst
            return rename(path, dst)

        with patch.object(Path, "rename", race):
            result = self.remove(token)
        self.assertTrue(result["changed"])
        self.assertEqual((result["count"], result["failed"]), (0, 1))
        self.readable(Path(result["recovery"]) / a.name, self.edited)
        self.readable(a, later)
        self.readable(b, self.original)

    def test_rollback_preserves_a_new_save_in_the_recovery_folder(self):
        a = self.old("Changed")
        token = self.session.copies()["token"]
        rename, link = Path.rename, os.link

        def changed(path, dst):
            save(path, self.edited)
            return rename(path, dst)

        def restored(src, dst):
            link(src, dst)
            save(src, self.original)

        with patch.object(Path, "rename", changed), patch.object(os, "link", restored):
            result = self.remove(token)
        self.assertTrue(result["changed"])
        self.readable(a, self.edited)
        self.assertIn("recovery", result)
        self.readable(Path(result["recovery"]) / a.name, self.original)

    def job(self, job_id="0123456789ab"):
        work = self.folder / "jobs" / job_id
        work.mkdir(parents=True)
        src = work / "source.3mf"
        src.write_bytes(self.original)
        dst = self.folder / f"Saved-arranged-20261101-010203-{job_id[:6]}.3mf"
        job = self.session.job = sa._Job(self.session, job_id, sa.Params(), "Saved", src, dst)
        job.request = "request"
        return job

    def work(self, job):
        # Replace only the geometry planner. The worker owns the real stage and writes a ZIP to it.
        report = dict(placed=1, added=0, prime_tower=False, spacing=1, unplaced=[])
        pkg = SimpleNamespace(write=lambda *a, stage, **kw: stage.write(self.edited), close=lambda: None)
        with patch.object(sa, "plan_3mf", return_value=(pkg, ({}, []), report)):
            job.work()

    def ready(self, job_id="0123456789ab"):
        job = self.job(job_id)
        self.work(job)
        self.assertEqual(job.state, "ready")
        self.readable(job.stage, self.edited)
        return job

    def test_contended_cleanup_and_publication_recover_after_release(self):
        path, last = self.old("Old"), self.old("Last")
        marker = self.folder / "last-copy.000000000000"
        marker.write_text(last.name)
        token = self.session.copies()["token"]
        job = self.ready()
        with holding(self.folder / "copies.lock"), patch.object(sa, "LOCK_WAIT", 0):
            self.assertTrue(self.remove(token)["unavailable"])
            self.assertIsNone(self.posts[-1]["copies"])
            job.finish(False)
            self.assertEqual(job.state, "ready")  # the next poll publishes it
            self.assertFalse(job.dst.exists())
            self.readable(job.stage, self.edited)
            self.readable(job.src, self.original)
            self.assertEqual(marker.read_text(), last.name)
        self.assertTrue(self.remove(token)["changed"])
        self.readable(path, self.original)
        self.readable(last, self.original)
        fresh = self.session.copies()
        self.assertEqual(fresh["old"], 1)
        self.readable(Path(self.remove(fresh["token"])["recovery"]) / path.name, self.original)
        retry = self.ready("abcdef123456")
        retry.finish(False)
        self.assertEqual(retry.state, "done")
        self.readable(retry.path, self.edited)
        self.readable(last, self.original)
        self.assertEqual((self.folder / f"last-copy.{retry.id}").read_text(), retry.dst.name)

    def test_busy_finish_does_not_wait_on_the_ui_thread(self):
        job = self.ready()
        job.src.with_name(sa.RUNNING_FILE).touch()
        lock = self.folder / "copies.lock"
        lock.touch()
        launch = self.enterContext(patch.object(sa, "_open_in_orca"))
        posts = len(self.posts)
        with holding(lock), patch.object(sa.time, "sleep", side_effect=AssertionError) as sleep:
            self.session.on_message({"action": "finish", "job": job.id})
            sleep.assert_not_called()
        launch.assert_not_called()
        # a finished run is kept, not failed: the stage stays and the next poll publishes it
        self.assertEqual((job.state, job.msg["code"]), ("ready", "saving"))
        self.assertTrue(all(post["busy"] for post in self.posts[posts:]))
        self.assertFalse(job.dst.exists())
        self.assertFalse(list(self.folder.glob("last-copy.*")))
        self.readable(job.stage, self.edited)
        self.readable(job.src, self.original)
        job.finish(False)
        self.assertEqual(job.state, "done", job.msg)
        self.readable(job.path, self.edited)
        self.assertFalse(job.stage.exists())
        self.assertEqual((self.folder / f"last-copy.{job.id}").read_text(), job.dst.name)

    def test_filesystem_faults_are_not_reported_as_window_contention(self):
        real_open = Path.open
        for number in (errno.ETIMEDOUT, errno.ENOLCK, errno.EACCES):
            with self.subTest(error=errno.errorcode[number]):
                job = self.ready(f"{number:012x}")
                marker = self.folder / f"last-copy.{job.id}"
                failure = OSError(number, "filesystem fault")

                def open_file(path, *args, **kwargs):
                    if path == marker:
                        raise failure
                    return real_open(path, *args, **kwargs)

                fault = (patch.object(Path, "open", open_file) if number == errno.ETIMEDOUT
                         else patch.object(sa.fcntl, "flock", side_effect=failure))
                with fault, patch.object(sa.time, "sleep", side_effect=AssertionError):
                    job.finish(False)
                self.assertEqual((job.state, job.msg["code"]), ("failed", "save_failed"))
                self.assertIn("filesystem fault", job.msg["detail"])
                self.assertFalse(marker.exists() or job.stage.exists() or job.dst.exists())
                self.readable(job.src, self.original)
                with sa._file_lock(self.folder / "copies.lock", wait=0):
                    pass

    def test_worker_tracks_the_file_it_opened(self):
        job = self.job()
        real_open = Path.open

        def swapped(path, mode="r", *args, **kw):
            stream = real_open(path, mode, *args, **kw)
            if path == job.stage and mode.startswith("x"):
                save(path, self.original)
            return stream

        with patch.object(Path, "open", swapped):
            self.work(job)
        job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIn(str(job.stage), job.msg["detail"])
        self.assertFalse(job.dst.exists())
        self.readable(job.stage, self.original)
        self.readable(job.src, self.original)

    def test_same_size_edit_while_linking_does_not_publish_a_broken_zip(self):
        job = self.ready()
        link = os.link

        def changed(src, dst):
            save(src, bytes(len(self.edited)), replace=False)
            link(src, dst)

        with patch.object(os, "link", changed):
            job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertFalse(job.dst.exists())
        self.assertFalse(list(self.folder.glob("last-copy.*")))
        self.assertEqual(job.stage.read_bytes(), bytes(len(self.edited)))
        self.readable(job.src, self.original)

    def test_replacement_immediately_before_link_is_not_published(self):
        job = self.ready()
        link = os.link

        def swapped(src, dst):
            save(src, b"unfinished")
            link(src, dst)

        with patch.object(os, "link", swapped):
            job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIsNone(job.path)
        self.assertFalse(job.dst.exists())
        self.assertFalse(list(self.folder.glob("last-copy.*")))
        self.assertEqual(job.stage.read_bytes(), b"unfinished")
        self.readable(job.src, self.original)

    def test_replacement_immediately_after_link_is_not_unlinked(self):
        job = self.ready()
        link = os.link

        def swapped(src, dst):
            link(src, dst)
            save(src, self.original)

        with patch.object(os, "link", swapped):
            job.finish(False)
        self.assertEqual(job.state, "done")
        self.readable(job.path, self.edited)
        self.readable(job.stage, self.original)

    def scanned(self, path):
        """What antivirus scanners, sync clients and Windows' late timestamp updates do: new times and
        attributes (which also move ctime), the bytes untouched."""
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns + 7_000_000_000, st.st_mtime_ns + 3_000_000_000))
        os.chmod(path, 0o444)
        os.chmod(path, 0o644)

    def test_metadata_drift_after_staging_still_publishes(self):
        job = self.ready()
        self.scanned(job.stage)
        job.finish(False)
        self.assertEqual(job.state, "done", job.msg)
        self.readable(job.path, self.edited)
        self.assertFalse(job.stage.exists())  # the stage is still recognised as ours and cleaned up

    def test_metadata_drift_while_linking_still_publishes(self):
        job = self.ready()
        link = os.link

        def touched(src, dst):
            link(src, dst)
            self.scanned(Path(dst))

        with patch.object(os, "link", touched):
            job.finish(False)
        self.assertEqual(job.state, "done", job.msg)
        self.readable(job.path, self.edited)

    def test_transient_sharing_violation_is_retried_on_windows(self):
        calls = []

        def busy():  # a scanner holds the file unshared for a moment
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError(13, "The process cannot access the file")
            return "linked"

        with patch.object(sa.os, "name", "nt"), patch.object(sa.time, "sleep") as sleep:
            self.assertEqual(sa._shared_retry(busy), "linked")
        self.assertEqual((len(calls), sleep.call_count), (3, 2))
        with patch.object(sa.os, "name", "nt"), patch.object(sa.time, "sleep"), self.assertRaises(PermissionError):
            sa._shared_retry(lambda: (_ for _ in ()).throw(PermissionError(13, "held")))  # a lasting lock still fails

    def test_sharing_violation_is_not_retried_elsewhere(self):
        job = self.ready()
        with patch.object(os, "link", side_effect=PermissionError(13, "denied")) as link:
            job.finish(False)
        self.assertEqual((job.state, link.call_count), ("failed", 1))
        self.assertFalse(job.dst.exists())

    def test_filesystem_without_hard_links_publishes_a_verified_copy(self):
        job = self.ready()
        with patch.object(os, "link", side_effect=OSError(errno.EPERM, "Operation not permitted")):
            job.finish(False)
        self.assertEqual(job.state, "done", job.msg)
        self.readable(job.path, self.edited)
        self.assertEqual(job.path.stat().st_nlink, 1)
        self.assertFalse(job.stage.exists())
        self.assertEqual((self.folder / f"last-copy.{job.id}").read_text(), job.dst.name)

    def test_copy_changed_after_publication_is_refused(self):
        job = self.ready()
        publish = sa._publish

        def tampered(src, dst):
            linked = publish(src, dst)
            with open(dst, "r+b") as f:  # same size, other bytes
                f.write(bytes(len(self.edited)))
            return linked

        with patch.object(os, "link", side_effect=OSError(errno.EXDEV, "Cross-device link")), \
                patch.object(sa, "_publish", tampered):
            job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIn("Temporary file changed", job.msg["detail"])
        self.assertIsNone(job.path)
        self.assertFalse(job.dst.exists())
        self.assertFalse(list(self.folder.glob("last-copy.*")))

    def test_copy_publication_never_overwrites_and_removes_only_its_partial_file(self):
        tmp, out = self.folder / "stage.tmp", self.folder / "out.3mf"
        tmp.write_bytes(self.edited)
        out.write_bytes(b"theirs")
        with patch.object(os, "link", side_effect=OSError(errno.ENOTSUP, "Operation not supported")):
            with self.assertRaises(FileExistsError):
                sa._publish(tmp, out)
            self.assertEqual(out.read_bytes(), b"theirs")
            out.unlink()
            with patch.object(sa.shutil, "copyfileobj", side_effect=OSError(errno.ENOSPC, "No space")), \
                    self.assertRaises(OSError):
                sa._publish(tmp, out)
            self.assertFalse(out.exists())
            self.assertFalse(sa._publish(tmp, out))
        self.readable(out, self.edited)
        self.readable(tmp, self.edited)

    def test_drifted_stage_with_other_bytes_is_refused(self):
        job = self.ready()
        save(job.stage, bytes(len(self.edited)), replace=False)  # same size, mtime kept
        self.scanned(job.stage)
        job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIn("Temporary file changed", job.msg["detail"])
        self.assertFalse(job.dst.exists())
        self.assertEqual(job.stage.read_bytes(), bytes(len(self.edited)))  # not ours to delete

    def test_symlinked_stage_is_refused(self):
        job = self.ready()
        twin = self.folder / "twin.3mf"
        twin.write_bytes(self.edited)  # the very same bytes, behind a link
        job.stage.unlink()
        job.stage.symlink_to(twin)
        job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIn("Temporary file changed", job.msg["detail"])
        self.assertFalse(job.dst.exists())
        self.assertTrue(job.stage.is_symlink())
        self.readable(twin, self.edited)

    def test_hard_linked_stage_is_refused(self):
        job = self.ready()
        alias = self.folder / "alias.3mf"
        os.link(job.stage, alias)  # another name could change the copy after publication
        job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIn("Temporary file changed", job.msg["detail"])
        self.assertFalse(job.dst.exists())

    def test_published_copy_swapped_for_a_link_is_refused(self):
        job = self.ready()
        link = os.link
        twin = self.folder / "twin.3mf"
        twin.write_bytes(self.edited)

        def swapped(src, dst):
            link(src, dst)
            Path(dst).unlink()
            Path(dst).symlink_to(twin)

        with patch.object(os, "link", swapped):
            job.finish(False)
        self.assertEqual(job.state, "failed")
        self.assertIn("Temporary file changed", job.msg["detail"])
        self.assertIsNone(job.path)

    def test_verify_needs_the_exact_bytes(self):
        job = self.ready()
        staged = sa._identity(job.stage.lstat())
        self.assertTrue(sa._verify(job.stage, staged, job._checksum))
        self.assertFalse(sa._verify(job.stage, staged, bytes(32)))
        self.assertFalse(sa._verify(job.stage, staged, None))
        self.assertFalse(sa._verify(job.stage, None, job._checksum))


class FakeMsvcrt:
    """Windows byte-range locks: refuses `busy` lock attempts with EACCES, as another process's lock does."""
    LK_UNLCK, LK_NBLCK = 0, 2

    def __init__(self, busy=0):
        self.busy, self.calls = busy, []

    def locking(self, fd, mode, nbytes):
        self.calls.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))
        if mode == self.LK_NBLCK and self.busy:
            self.busy -= 1
            raise OSError(errno.EACCES, "Permission denied")


class HostBranches(unittest.TestCase):
    """Windows branches with a fake msvcrt and launcher, and posts from two threads. Deterministic on any OS."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def windows(self, busy=0):
        fake = FakeMsvcrt(busy)
        self.enterContext(patch.object(sa.os, "name", "nt"))
        self.enterContext(patch.object(sa, "msvcrt", fake))
        self.enterContext(patch.object(sa.time, "sleep"))
        return fake

    def test_windows_file_lock_retries_a_held_lock_and_unlocks_from_the_start(self):
        fake = self.windows(busy=1)
        lock = self.folder / "copies.lock"
        with sa._file_lock(lock, wait=5):
            self.assertEqual(fake.calls, [(fake.LK_NBLCK, 1, 0)] * 2)
        self.assertEqual(fake.calls[-1], (fake.LK_UNLCK, 1, 0))
        fake.busy = 10**6
        with self.assertRaises(sa._LockBusy), sa._file_lock(lock, wait=0):
            pass
        failing = FakeMsvcrt()
        failing.locking = lambda *_: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error"))
        with patch.object(sa, "msvcrt", failing), self.assertRaises(OSError) as raised, sa._file_lock(lock, wait=0):
            pass
        self.assertNotIsInstance(raised.exception, sa._LockBusy)  # a fault is not another window

    def test_windows_window_lock_is_created_under_the_folder_lock(self):
        fake = self.windows()
        session = sa._Session(lambda: self.folder)
        session.watch_window(self.folder)
        self.addCleanup(session._locks.close)
        self.assertRegex(session._window.name, r"window-[0-9a-f]{32}\.lock")
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), sorted(["copies.lock", session._window.name]))
        # folder lock taken, window lock taken, folder lock released; the window lock stays held
        self.assertEqual([mode for mode, *_ in fake.calls], [fake.LK_NBLCK, fake.LK_NBLCK, fake.LK_UNLCK])
        session._locks.close()
        self.assertEqual(fake.calls[-1][0], fake.LK_UNLCK)

    def test_windows_launcher_prefers_an_orcaslicer_executable(self):
        launched = []
        popen = self.enterContext(patch.object(sa.subprocess, "Popen", side_effect=lambda cmd: launched.append(cmd)
                                               or SimpleNamespace(wait=lambda: None)))
        out = self.folder / "copy.3mf"
        exe = self.folder / "OrcaSlicer.exe"
        exe.write_bytes(b"")
        prefix = self.folder / "python"
        with patch.object(sa, "sys", SimpleNamespace(platform="win32", executable=str(exe), prefix=str(prefix))):
            self.assertTrue(sa._open_in_orca(out))
        self.assertEqual(launched, [[str(exe), str(out)]])
        exe.unlink()
        with patch.object(sa, "sys", SimpleNamespace(platform="win32", executable="", prefix=str(prefix))):
            self.assertFalse(sa._open_in_orca(out))  # nothing named Orca: nothing launched
        self.assertEqual(popen.call_count, 1)

    def test_post_sequence_is_unique_and_increasing_across_threads(self):
        start = time.monotonic_ns() // 1000
        session = sa._Session(lambda: self.folder)
        seen = []
        session.attach(SimpleNamespace(is_open=lambda: True, post=lambda msg: seen.append(msg["seq"])))
        workers = [threading.Thread(target=lambda: [session.post() for _ in range(2000)]) for _ in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30)
        self.assertEqual(len(set(seen)), 8000)
        self.assertGreater(min(seen), start)
        session.post()
        self.assertEqual(seen[-1], max(seen))


if __name__ == "__main__":
    unittest.main(verbosity=2)
