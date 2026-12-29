"""The Organizer panel is a Vue 3 + Tailwind CSS app (ui/, ui-foundation 6) built into one offline HTML page that is embedded in
shape_arrange.py as PANEL_HTML. This file checks the three links of that chain:

1. the embedded page is exactly what ui/ builds, and is self-contained (no network, no eval, no sibling files);
2. the plugin's English wording and the page's English wording are the same (fixtures written by Python);
3. the Vue component tests (ui/tests, vitest + jsdom) pass: all panel states, messages, focus, protocol.

Run: uv run --python 3.12 --with numpy --with pillow python tests/test_panel_js.py
Regenerate the English fixtures after changing plugin wording: ... python tests/test_panel_js.py --write-fixtures
Needs `node`/`npm` and `npm ci` in ui/; without them the test fails rather than passing silently.
"""

import ast
import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "ui"
FIXTURES = UI / "tests" / "fixtures" / "english.json"
sys.path.insert(0, str(ROOT))

import shape_arrange as sa  # noqa: E402  (no `orca` module here: only the page source is used)


def english_fixtures() -> list[dict]:
    """(structured message, English text) pairs built by the plugin's own Python, so the page's
    English can never drift from what the plugin writes."""
    label, ref = "P, plate 2", {"stem": "P", "plate": 2}
    out = []
    for code in sa.ERRORS_EN:
        cause = {"code": code, "plate": 3, "plates": 2, "unit": "inch", "res": 0.5, "spacing": 300, "limit": 37.5, "clearance": 65, "max": 300,
                 "names": "numpy, Pillow", "margin": 12}
        for action in ("arrange", "fill"):
            out.append({"msg": {**ref, "action": action, "code": "failed", "cause": cause, "detail": "d"},
                        "text": sa.failure_text(action, label, cause, "d"), "error": True})
        out.append({"msg": {"code": "start_failed", "cause": cause, "detail": "d"},
                    "text": sa.start_failed_text(cause, "d"), "error": True})
    cause = {"code": "bad_settings", "whole": True, "key": "plater_id"}
    out.append({"msg": {**ref, "action": "fill", "code": "failed", "cause": cause},
                "text": sa.failure_text("fill", label, cause, ""), "error": True})
    cause = {"code": "unexpected"}
    out.append({"msg": {**ref, "action": "fill", "code": "failed", "cause": cause, "detail": "boom"},
                "text": sa.failure_text("fill", label, cause, "boom"), "error": True})
    out.append({"msg": {"code": "start_failed", "cause": cause, "detail": "boom"},
                "text": sa.start_failed_text(cause, "boom"), "error": True})
    out.append({"msg": {**ref, "action": "arrange", "code": "save_failed", "detail": "disk full"},
                "text": sa.save_failed_text(label, "disk full"), "error": True})
    for code, text in (("cancelled", sa.CANCELLED), ("cancelling", "cancelling…"), ("saving", "saving the arranged copy…")):
        out.append({"msg": {**ref, "action": "arrange", "code": code}, "text": f"{label}: {text}"})
    out.append({"msg": {**ref, "code": "cancelled", "remaining": "/example/arranged.tmp"},
                "text": f"{label}: {sa.CANCEL_REMAINS} /example/arranged.tmp"})
    out.append({"msg": {"stem": None, "plate": 1, "action": "arrange", "code": "cancelled"},
                "text": f"untitled, plate 1: {sa.CANCELLED}"})
    out.append({"msg": None, "text": "unused", "stale": f"The run below is for {label}, not the current selection.",
                "stale_ref": {**ref, "action": "arrange"}})
    reports = [
        ({"placed": 2, "added": sa.MAX_COPIES, "added_by_object": {"a": 150, "b": 150}, "prime_tower": True,
          "spacing": 20.0, "unplaced": ["c", "d"]}, sa.Params(spacing=2, step=0)),
        ({"placed": 1, "added": 0, "added_by_object": {}, "prime_tower": False, "spacing": 2.0, "unplaced": []},
         sa.Params(spacing=2)),
        ({"placed": 5, "added": 1, "added_by_object": {"block": 1}, "prime_tower": False, "spacing": 12.5,
          "unplaced": []}, sa.Params(spacing=2)),
        ({"placed": 3, "added": 0, "added_by_object": {}, "prime_tower": False, "spacing": 2.0, "unplaced": []},
         sa.Params(spacing=2, step=90)),
        ({"placed": 1, "added": 12, "added_by_object": {"block": 12}, "prime_tower": False, "spacing": 2.0,
          "unplaced": []}, sa.Params(spacing=2, fill=True, copies=12)),
    ]
    for report, p in reports:
        for how in ("asked", "dirty", "later", "failed", "none"):
            tail = sa.OPEN_EN[how].format(detail="no permission")
            msg = {**ref, "action": "fill", "code": "done", **sa.result_msg(report, p), "open": how,
                   "detail": "no permission"}
            text = sa._summary(report, p) + "\nSaved as: /s/P-arranged.3mf\n" + tail
            out.append({"msg": msg, "text": "\n".join(line for line in text.split("\n") if not line.startswith("Saved as: ")),
                        "path": "/s/P-arranged.3mf"})
    return out


def posted_codes() -> tuple[list, list]:
    """Progress phases (`Phase(text, code)`) and job message codes (`{"code": ...}` literals that are not error
    causes) the plugin can post: the page must describe each one in every language, not print Python's English."""
    tree = ast.parse(Path(sa.__file__).read_text(encoding="utf-8"))
    phases, codes = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Phase" and isinstance(n.args[1], ast.Constant):
            phases.add(n.args[1].value)
        if isinstance(n, ast.Dict):
            codes |= {v.value for k, v in zip(n.keys, n.values)
                      if isinstance(k, ast.Constant) and k.value == "code" and isinstance(v, ast.Constant)}
    return sorted(phases), sorted(codes - set(sa.ERRORS_EN) - {"unexpected"})


def fixtures_json() -> str:
    phases, job_codes = posted_codes()
    return json.dumps({"error_codes": sorted(sa.ERRORS_EN), "phases": phases, "job_codes": job_codes,
                       "cases": english_fixtures()}, indent=1, ensure_ascii=False) + "\n"


def tool(name: str) -> str:
    exe = shutil.which(name)
    assert exe, f"{name} is required for the panel tests"
    return exe


def test_english_fixtures_are_current():
    assert FIXTURES.is_file(), f"{FIXTURES} is missing: run this file with --write-fixtures"
    assert FIXTURES.read_text(encoding="utf-8") == fixtures_json(), (
        "plugin wording changed: run `python tests/test_panel_js.py --write-fixtures` and make the Vue panel match")


def test_embedded_page_is_the_built_page():
    html = sa.PANEL_HTML
    sha = hashlib.sha256(html.encode("utf-8")).hexdigest()
    assert sha == sa.PANEL_HTML_SHA256, "embedded page does not match its declared hash"
    built = UI / "dist" / "index.html"
    if built.is_file():  # always the case in CI, after `npm run build`
        assert hashlib.sha256(built.read_bytes()).hexdigest() == sha, "stale: run `npm run build` in ui/"
    assert html.startswith("<!doctype html>") and '<html lang="en">' in html and "<title>Organizer</title>" in html
    assert '<div id="app"></div>' in html
    assert sa.ICON_PNG == (ROOT / "assets" / "orca_organizer-mark-40.png").read_bytes()
    assert "data:image/png;base64," + base64.b64encode(sa.ICON_PNG).decode("ascii") in html


def test_embedded_page_is_offline_and_needs_no_unsafe_eval():
    html = sa.PANEL_HTML
    assert not re.search(r"<script[^>]*\ssrc=", html), "external script"
    assert not re.search(r"<link[^>]*\shref=", html), "external stylesheet or preload"
    # Only a real import names a url( or a quoted path.
    assert not re.search(r"@import\s*(?:url\(|[\"'])|url\(\s*[\"']?(?!data:)", html), "external CSS resource"
    assert not re.search(r"<iframe|<object|<embed", html, re.I)
    assert not re.search(r"\beval\(|new Function|\bFunction\(", html), "needs unsafe-eval: templates must be compiled ahead of time"
    assert not re.search(r"\bfetch\(|XMLHttpRequest|WebSocket|sendBeacon|importScripts", html), "the page only talks to the host bridge"
    # Tailwind CSS's MIT licence comment names its site: a comment, never loaded. Only that exact comment is set aside.
    code = re.sub(r"/\*! tailwindcss v[\d.]+ \| MIT License \| https://tailwindcss\.com \*/", "", html)
    urls = set(re.findall(r"https?://[^\s\"'`)<>]+", code))
    # XML namespaces and a Vue error-doc string, never loaded
    allowed = ("http://www.w3.org/", "https://vuejs.org/error-reference")
    assert all(u.startswith(allowed) for u in urls), urls
    assert "bootstrap" not in html.lower() and "cdn." not in html.lower()


def test_expanded_details_grow_with_the_page():
    """One scroll owner per view: the page. The foundation's Technical details box caps its height and scrolls inside
    the scrolling page; the panel lifts the cap with a more specific rule, so a long import error makes the page longer."""
    rules = re.findall(r"([^{}]*\.oui-details-text[^{}]*)\{([^}]*)\}", sa.PANEL_HTML)
    assert rules, "no Technical details style in the embedded page"
    capped = [sel for sel, body in rules if re.search(r"max-height:\s*(?!none)", body) or re.search(r"overflow(-y)?:\s*(auto|scroll)", body)]
    lifted = [sel for sel, body in rules if re.search(r"max-height:\s*none", body) and re.search(r"overflow:\s*visible", body)]
    assert lifted, f"the details box keeps its own scroll: {capped}"
    assert any(sel.strip().startswith(".panel ") for sel in lifted), f"the lifting rule must outrank the foundation's: {lifted}"


def test_shipped_file_carries_the_bundled_licence_notices():
    # The release uploads this very file; the page in it bundles Manrope (SIL OFL 1.1) and Lucide icons (ISC),
    # whose notices must travel with every copy, and Vue, Reka UI, Tailwind CSS, clsx, tailwind-merge, Floating UI,
    # VueUse, TanStack Virtual, aria-hidden and ohash.
    shipped = Path(sa.__file__).read_text(encoding="utf-8")
    block = shipped[shipped.index("# >>> PANEL_HTML"):shipped.index("# <<< PANEL_HTML")]
    assert "SIL Open Font License, Version 1.1" in block and "Copyright 2018 The Manrope Project Authors" in block
    assert "Copyright (c) 2026 Lucide Icons and Contributors" in block and "ISC License" in block
    names = ("AriaHidden", "Clsx", "FloatingUI", "Lucide", "Manrope", "Ohash", "RekaUI", "TailwindCSS", "TailwindMerge",
             "TanStackVirtual", "Vue", "VueUse")
    licenses = UI / "node_modules" / "@orca-plugins" / "ui-foundation" / "licenses"
    assert tuple(sorted(p.stem for p in licenses.glob("*.txt"))) == names, "the foundation's notices changed"
    sources = {name: licenses / f"{name}.txt" for name in names}
    sources.update({"Orca-UI-Foundation.txt": licenses.parent / "LICENSE", "GPL-3.0-or-later.txt": ROOT / "LICENSE"})
    notices = block.split("ICON_START =", 1)[0]
    assert tuple(re.findall(r"^# ---- (\S+) ", notices, re.M)) == tuple(sources)
    for name, source in sources.items():
        text = source.read_text(encoding="utf-8").rstrip()
        body = "\n".join(("# " + line) if line else "#" for line in text.split("\n")) + "\n"
        assert notices.count(body) == 1 and notices.split(f"# ---- {name} ", 1)[1].split("\n", 1)[1].startswith(body), name


def test_embed_checks_icon_and_licence_sources():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ui = root / "ui"
        foundation = Path("node_modules/@orca-plugins/ui-foundation")
        for name in ("scripts/embed.mjs", foundation / "package.json", foundation / "LICENSE", foundation / "python/mesh.py"):
            (ui / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(UI / name, ui / name)
        shutil.copytree(UI / foundation / "licenses", ui / foundation / "licenses")
        (root / "assets").mkdir()
        (root / "assets/orca_organizer-mark-40.png").write_bytes(sa.ICON_PNG)
        shutil.copy(ROOT / "LICENSE", root)
        script = Path(shutil.copy(ROOT / "shape_arrange.py", root))
        page = ui / "dist/index.html"
        page.parent.mkdir()
        icon = "data:image/png;base64," + base64.b64encode(sa.ICON_PNG).decode()

        def embed(*args):
            return subprocess.run([tool("node"), "scripts/embed.mjs", *args], cwd=ui, capture_output=True, text=True)

        for invalid in ("", icon + icon):
            page.write_text(invalid)
            assert "Expected exactly one Organizer icon" in embed().stderr
        page.write_text("😀" + icon, encoding="utf-8")
        assert embed().returncode == embed("--check").returncode == 0
        generated = script.read_text(encoding="utf-8")
        assert f"ICON_START = {1 + len('data:image/png;base64,')}\n" in generated
        snapshot = script.read_bytes()

        def rejected():
            for args in ((), ("--check",)):
                assert embed(*args).returncode != 0
                assert script.read_bytes() == snapshot

        licences = ui / foundation / "licenses"
        for source in (root / "LICENSE", ui / foundation / "LICENSE", licences / "AriaHidden.txt"):
            original = source.read_bytes()
            source.write_bytes(original.split(b"\n", 1)[1])
            assert "stale" in embed("--check").stderr
            source.unlink()
            rejected()
            source.write_bytes(b" \t\n")
            rejected()
            source.write_bytes(original)
        (licences / "Extra.txt").write_bytes(b"extra")
        rejected()


def test_embedded_mesh_is_the_pinned_foundation_copy():
    """python/mesh.py of the pinned ui-foundation, byte for byte (ui/scripts/embed.mjs writes it; CI's check:embedded
    and this test fail when the pin moved without a rebuild)."""
    src = UI / "node_modules" / "@orca-plugins" / "ui-foundation" / "python" / "mesh.py"
    assert src.is_file(), "run `npm ci` in ui/ first"
    text = src.read_text(encoding="utf-8")
    assert sa.MESH_PY == text and hashlib.sha256(text.encode("utf-8")).hexdigest() == sa.MESH_PY_SHA256
    pkg = json.loads((UI / "node_modules" / "@orca-plugins" / "ui-foundation" / "package.json").read_text(encoding="utf-8"))
    assert sa.MESH_FOUNDATION == pkg["version"]


def test_vue_component_tests_pass():
    assert (UI / "node_modules").is_dir(), "run `npm ci` in ui/ first"
    r = subprocess.run([tool("npm"), "test", "--silent"], cwd=UI, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-2000:]
    print(re.sub(r"\x1b\[[0-9;]*m", "", r.stdout).strip().splitlines()[-4:])


# The foundation 6 has no PrimeVue: no PrimeUI licence key (and so no expiry) may ride along in the page.
KEY_RE = re.compile(r"(eyJ[A-Za-z0-9_-]+)\.[A-Za-z0-9_-]+")


def primeui_keys(html: str) -> list[dict]:
    """Payloads of the PrimeUI licence keys in the page (base64url JSON with "product": "primeui")."""
    found = []
    for m in KEY_RE.finditer(html):
        raw = m.group(1)
        try:
            doc = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("product") == "primeui":
            found.append(doc)
    return found


def test_embedded_page_carries_nothing_of_primevue():
    html = sa.PANEL_HTML
    assert primeui_keys(html) == [], "a PrimeUI key is in the page"
    for gone in ("PrimeVue", "primevue", "@primeuix", "p-license-host"):
        assert gone not in html, gone


def test_key_gate_catches_one():
    def key(exp):
        payload = base64.urlsafe_b64encode(json.dumps({"product": "primeui", "exp": exp}).encode()).decode().rstrip("=")
        return f"x='{payload}.sig'"
    assert [k["exp"] for k in primeui_keys(key(5))] == [5]
    assert primeui_keys("eyJub3Q.x eyJ!!") == []


def test_page_version_is_the_plugin_version():
    assert json.loads((UI / "package.json").read_text(encoding="utf-8"))["version"] == sa.VERSION


if __name__ == "__main__":
    if "--write-fixtures" in sys.argv:
        FIXTURES.parent.mkdir(parents=True, exist_ok=True)
        FIXTURES.write_text(fixtures_json(), encoding="utf-8")
        print(f"wrote {FIXTURES}")
        sys.exit(0)
    test_english_fixtures_are_current()
    test_page_version_is_the_plugin_version()
    test_embedded_page_carries_nothing_of_primevue()
    test_key_gate_catches_one()
    test_embedded_page_is_the_built_page()
    test_embedded_page_is_offline_and_needs_no_unsafe_eval()
    test_expanded_details_grow_with_the_page()
    test_shipped_file_carries_the_bundled_licence_notices()
    test_embed_checks_icon_and_licence_sources()
    test_embedded_mesh_is_the_pinned_foundation_copy()
    test_vue_component_tests_pass()
    print("ok")
