"""Imports happen at load, never inside a function. OrcaSlicer audits each file a plugin opens, and the bytecode-cache
write of a module first imported inside a function body reaches that audit with no path, so the owner sees a
permission prompt that cannot name its target (ui-foundation 5.22.0 did this with `import math`).

numpy and Pillow are the one allowed exception: they are loaded on first need, off the UI thread and after OrcaSlicer
has installed them (see _load_deps; test_plugin checks nothing is loaded while the plugin registers)."""
import ast
import os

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
    """Top-level names a module's own imports load (try/except fallbacks included), function bodies left out."""
    found = set()
    for node in ast.parse(source).body:
        for sub in ast.walk(node) if isinstance(node, ast.Try) else [node]:
            if isinstance(sub, ast.Import):
                found |= {a.name.split(".")[0] for a in sub.names}
            elif isinstance(sub, ast.ImportFrom) and sub.module and not sub.level:
                found.add(sub.module.split(".")[0])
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


def test_scan_catches_one():
    assert function_level_imports("def f():\n    import math\n") == ["f() imports math"]
    assert function_level_imports("def f():\n    import numpy\n") == []


if __name__ == "__main__":
    test_no_function_level_imports()
    test_embedded_mesh_imports_are_loaded_by_the_plugin()
    test_scan_catches_one()
    print("ok")
