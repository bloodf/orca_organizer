"""Imports happen at load, never inside a function. OrcaSlicer audits each file a plugin opens, and the bytecode-cache
write of a module first imported inside a function body reaches that audit with no path, so the owner sees a
permission prompt that cannot name its target (ui-foundation 5.22.0 did this with `import math`).

numpy and Pillow are the one allowed exception: they are loaded on first need, off the UI thread and after OrcaSlicer
has installed them (see _load_deps; test_plugin checks nothing is loaded while the plugin registers)."""
import ast
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAZY = {"numpy", "PIL"}


def function_level_imports(source):
    found = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Import):
                mods = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods = {(node.module or "").split(".")[0]}
            else:
                continue
            if mods - LAZY:
                found.append("%s() imports %s" % (getattr(fn, "name", "lambda"), ", ".join(sorted(mods - LAZY))))
    return found


def test_no_function_level_imports():
    with open(os.path.join(ROOT, "shape_arrange.py"), encoding="utf-8") as f:
        assert function_level_imports(f.read()) == []


def module_imports(source):
    """Every module name the source imports, wherever the import statement sits."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


# Extension modules (no bytecode cache to write), loaded by the embedded mesh.py for its file lock.
NO_PYC = {"fcntl", "msvcrt"}


def test_embedded_mesh_imports_are_loaded_by_the_plugin():
    """mesh.py is embedded as text (MESH_PY) and run on the tab's on_load or the Script's execute, both plugin
    callbacks: a stdlib module only it imports (secrets did) is first imported there. The plugin imports them first."""
    with open(os.path.join(ROOT, "shape_arrange.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    mesh = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "MESH_PY" for t in n.targets))
    own = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    assert module_imports(mesh) - own - NO_PYC - {"__future__"} == set()


# Orca Cloud's review refuses a Python module over 150 kB (Spooler's i18n.py hit it). The embedded page is not under
# that rule: Organizer 0.19.1, an 821 kB file that is mostly PANEL_HTML, was accepted. So each Python module is
# gated: the plugin's own code (generated blocks left out) and the embedded mesh.py. The page keeps its own gate
# (PAGE_LIMIT in ui/scripts/embed.mjs, run by `npm run check:embedded`).
PY_MODULE_CAP = 150_000
GENERATED = re.compile(r"^# >>> (PANEL_HTML|MESH_PY) .*?^# <<< \1$", re.S | re.M)


def oversized_modules(source):
    """Python modules in the plugin file at or over PY_MODULE_CAP bytes (UTF-8): its own code and MESH_PY."""
    own = GENERATED.sub("", source)
    mesh = next((ast.literal_eval(n.value) for n in ast.parse(source).body
                 if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "MESH_PY" for t in n.targets)), "")
    sizes = {"shape_arrange.py (own code)": len(own.encode()), "mesh.py (embedded)": len(mesh.encode())}
    return {name: size for name, size in sizes.items() if size >= PY_MODULE_CAP}


def test_each_python_module_is_under_the_orca_cloud_review_cap():
    with open(os.path.join(ROOT, "shape_arrange.py"), encoding="utf-8") as f:
        source = f.read()
    assert GENERATED.search(source), "generated blocks not found: the size gate would measure the page"
    assert oversized_modules(source) == {}, oversized_modules(source)


def test_size_gate_catches_one():
    page = "# >>> PANEL_HTML (generated)\nPANEL_HTML = '%s'\n# <<< PANEL_HTML\n" % ("x" * 200_000)
    assert oversized_modules("A = 1\n" + page) == {}
    assert list(oversized_modules("A = '%s'\n" % ("x" * 150_000))) == ["shape_arrange.py (own code)"]
    assert list(oversized_modules("MESH_PY = '%s'\n" % ("x" * 150_000))) == ["shape_arrange.py (own code)", "mesh.py (embedded)"]


def test_scan_catches_one():
    assert function_level_imports("def f():\n    import math\n") == ["f() imports math"]
    assert function_level_imports("def f():\n    import numpy\n") == []


if __name__ == "__main__":
    test_no_function_level_imports()
    test_embedded_mesh_imports_are_loaded_by_the_plugin()
    test_scan_catches_one()
    test_each_python_module_is_under_the_orca_cloud_review_cap()
    test_size_gate_catches_one()
    print("ok")
