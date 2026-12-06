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


def test_scan_catches_one():
    assert function_level_imports("def f():\n    import math\n") == ["f() imports math"]
    assert function_level_imports("def f():\n    import numpy\n") == []


if __name__ == "__main__":
    test_no_function_level_imports()
    test_scan_catches_one()
    print("ok")
