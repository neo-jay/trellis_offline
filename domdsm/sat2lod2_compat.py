"""Run SAT2LoD2's geometry branch inside the TRELLIS base environment.

Why this file exists
--------------------
The DOM/DSM experiment previously needed its own venv only because of a few
missing packages and two pieces of Python-2 era API usage. Neither is a real
reason to ship a second environment to the customer:

  * missing packages  -> rdp, pyshp, affine, fast-simplification, rasterio are
                          pure additions; they do not touch numpy/scipy/torch.
  * np.int            -> removed in numpy>=1.24. The upstream uses it only for
                          array slicing indices, where `int` is equivalent.
  * PyQt5             -> used solely for a progress dialog and a message box in
                          the interactive GUI. Stubbed below.

The upstream source is NOT modified on disk. Every compatibility shim is applied
at import time in this process, so `source/SAT2LoD2` stays byte-identical to
commit dc85a9785713e7fe411f71514c4fc17ba6c9fd00.
"""

import sys
import types


def install_numpy_aliases():
    """Restore the aliases numpy removed in 1.24.

    Upstream uses np.int only as a slice index (`astype(np.int)` then
    `arr[a:b]`), so the builtin int is an exact substitute. np.float and
    np.bool are mapped defensively; the current tree does not use them.
    """
    import numpy as np

    # Only np.int is actually used by this tree (3 call sites in
    # building_modelfit.py). Presence is checked against np.__dict__ rather than
    # via hasattr/getattr: numba installs a module __getattr__ that emits a
    # "will become a scalar" FutureWarning for np.bool / np.object.
    restored = []
    for alias, replacement in (("int", int), ("float", float), ("bool", bool), ("object", object)):
        if alias in np.__dict__:
            continue
        setattr(np, alias, replacement)
        restored.append(f"np.{alias}")
    if restored:
        print("[compat] numpy aliases restored:", ", ".join(restored), flush=True)


class _NullWidget:
    """Absorbing stand-in for any Qt widget.

    Ui_MainWindow.setupUi() runs ~180 lines of widget construction. None of it
    matters for the geometry branch, so any attribute access returns a callable
    that returns another absorbing object (needed for getattr-style chaining
    such as self.buttonBox.accepted.connect(...)).
    """

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _NullWidget()

    def __call__(self, *args, **kwargs):
        return _NullWidget()

    def __bool__(self):
        return True

    def __iter__(self):
        return iter(())


class _NullProgressDialog(_NullWidget):
    """Stand-in for QtWidgets.QProgressDialog: records the last label/value."""

    def __init__(self, *args, **kwargs):
        self.value = 0
        self.label = ""

    def setLabelText(self, text):
        self.label = text
        print(f"[progress] {text}", flush=True)

    def setValue(self, value):
        self.value = int(value)


class _NullMessageBox(_NullWidget):
    Ok = 1

    @staticmethod
    def information(parent, title, message):
        print(f"[notice] {title}: {message}", flush=True)
        return _NullMessageBox.Ok

    @staticmethod
    def warning(parent, title, message):
        print(f"[warning] {title}: {message}", flush=True)
        return _NullMessageBox.Ok

    @staticmethod
    def critical(parent, title, message):
        print(f"[error] {title}: {message}", flush=True)
        return _NullMessageBox.Ok


class _NullMainWindow(_NullWidget):
    """QMainWindow replacement; run_fit_main must not need real widgets."""

    def __init__(self, *args, **kwargs):
        object.__setattr__(self, "setupUi", lambda *a, **k: None)


def install_qt_stub():
    """Provide just enough PyQt5 for the headless geometry branch.

    SAT2LoD2.py imports PyQt5 at module level and uses it for the interactive
    form only. run_fit_main() touches QProgressDialog and QMessageBox.
    """
    try:
        import PyQt5  # noqa: F401
        print("[compat] PyQt5 present, no stub needed", flush=True)
        return False
    except ImportError:
        pass

    qtcore = types.ModuleType("PyQt5.QtCore")
    qtgui = types.ModuleType("PyQt5.QtGui")
    qtwidgets = types.ModuleType("PyQt5.QtWidgets")

    class _Qt:
        WindowModal = 0
        AlignCenter = 0
        IBeamCursor = 0

    class _QCoreApplication:
        @staticmethod
        def translate(*a, **k):
            return a[-1] if a else ""

    class _QRect(_NullWidget):
        pass

    class _QCursor(_NullWidget):
        pass

    qtcore.Qt = _Qt
    qtcore.QRect = _QRect
    qtcore.QCoreApplication = _QCoreApplication
    qtcore.QtCore = qtcore
    qtgui.QCursor = _QCursor
    qtwidgets.QProgressDialog = _NullProgressDialog
    qtwidgets.QMessageBox = _NullMessageBox
    qtwidgets.QMainWindow = _NullMainWindow
    qtwidgets.QApplication = type("QApplication", (), {"__init__": lambda self, *a, **k: None,
                                                       "processEvents": staticmethod(lambda *a, **k: None),
                                                       "quit": lambda self: None})
    qtwidgets.QWidget = _NullWidget
    qtwidgets.QDialog = _NullWidget
    qtwidgets.QLabel = _NullWidget
    qtwidgets.QLineEdit = _NullWidget
    qtwidgets.QProgressBar = _NullWidget

    pyqt5 = types.ModuleType("PyQt5")
    pyqt5.QtCore = qtcore
    pyqt5.QtGui = qtgui
    pyqt5.QtWidgets = qtwidgets
    pyqt5.Qt = _Qt

    sys.modules.setdefault("PyQt5", pyqt5)
    sys.modules.setdefault("PyQt5.QtCore", qtcore)
    sys.modules.setdefault("PyQt5.QtGui", qtgui)
    sys.modules.setdefault("PyQt5.QtWidgets", qtwidgets)
    print("[compat] PyQt5 stubbed (headless, progress + notice to stdout)", flush=True)
    return True


def install_trimesh_shim():
    """Upstream calls simplify_quadratic_decimation, removed in trimesh 4.x.

    The upstream passes a face count (1000), so map to the modern
    face_count= keyword rather than the old percent semantics.
    """
    import trimesh

    if hasattr(trimesh.Trimesh, "simplify_quadratic_decimation"):
        return False

    def legacy_decimation(mesh, face_count):
        print(f"[compat] decimation: {len(mesh.faces)} faces -> target {face_count}", flush=True)
        if len(mesh.faces) <= face_count:
            return mesh.copy()
        return mesh.simplify_quadric_decimation(face_count=face_count)

    trimesh.Trimesh.simplify_quadratic_decimation = legacy_decimation
    print("[compat] trimesh legacy decimation shim installed", flush=True)
    return True


def install_ragged_array_shim():
    """Keep numpy's pre-1.24 ragged-array behaviour for object arrays.

    Upstream builds heterogeneous lists and passes them straight to np.array(),
    e.g. building_polygon.py:39

        temp_line = np.array(line_p)      # [angle(float), pt1(2,), pt2(2,), j(int)]

    numpy 1.24 removed the implicit "create an object array" path and raises
    ValueError("setting an array element with a sequence ... inhomogeneous
    shape"). The venv pinned numpy 1.23.5, which is why this only appears in the
    base environment.

    We cannot downgrade numpy (TRELLIS needs 1.26). Instead np.array is wrapped:
    on that specific ValueError it retries once with dtype=object. Any list that
    *can* form a homogeneous array is untouched, so numeric behaviour elsewhere
    is unchanged.
    """
    import numpy as np

    original = np.array
    if getattr(original, "_trellis_ragged_shim", False):
        return False

    def array_compat(obj, *args, **kwargs):
        try:
            return original(obj, *args, **kwargs)
        except ValueError as exc:
            if "inhomogeneous shape" not in str(exc) or "dtype" in kwargs or args:
                raise
            return original(obj, *args, dtype=object, **kwargs)

    array_compat._trellis_ragged_shim = True
    array_compat.__wrapped__ = original
    array_compat.__doc__ = original.__doc__
    np.array = array_compat
    print("[compat] np.array ragged-list fallback installed", flush=True)
    return True


class _LenientArray:
    """Not used directly; kept for reference of the numpy-version differences."""


def _rewrite_empty_list_compare(source):
    """Replace `x != []` / `x == []` with len-based checks, via AST.

    numpy 1.23 returned True/False for `array(2,4) != []` (with a
    DeprecationWarning); numpy 1.26 raises
        ValueError: operands could not be broadcast together with shapes (2,4) (0,)
    There are 11 such comparisons in the upstream tree and all of them mean
    "drop empty entries", so the rewrite is behaviour-preserving:

        x != []   ->  len(x) > 0
        x == []   ->  len(x) == 0

    The file on disk is never modified; only the module source executed by the
    import system is rewritten.
    """
    import ast

    class Transformer(ast.NodeTransformer):
        def visit_Compare(self, node):
            # Do NOT generic_visit first: `x != []` inside a list comprehension
            # lives in the comprehension's own expression, and the rewrite only
            # ever affects the comparison node itself.
            if len(node.ops) != 1:
                return node
            op = node.ops[0]
            right = node.comparators[0]
            if not (isinstance(right, ast.List) and not right.elts):
                return self.generic_visit(node)
            if not isinstance(op, (ast.Eq, ast.NotEq)):
                return self.generic_visit(node)
            inner = self.visit(node.left)
            call = ast.Call(func=ast.Name(id="len", ctx=ast.Load()),
                            args=[inner], keywords=[])
            replacement = ast.Compare(
                left=call,
                ops=[ast.Gt() if isinstance(op, ast.NotEq) else ast.Eq()],
                comparators=[ast.Constant(value=0)])
            return ast.copy_location(replacement, node)

    tree = Transformer().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    return compile(tree, "<sat2lod2-compat>", "exec")


def install_source_rewrites(code_dir):
    """Register an import hook that applies the AST rewrite to upstream modules."""
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import pathlib

    code_dir = pathlib.Path(code_dir).resolve()
    targets = {
        "building_polygon", "building_decomposition", "building_refinement",
        "building_modelfit", "building_obj", "dsm2mesh", "SAT2LoD2", "hrnet_seg",
    }

    class RewritingLoader(importlib.machinery.SourceFileLoader):
        def source_to_code(self, data, path, *, _optimize=-1):
            source = data.decode("utf-8") if isinstance(data, bytes) else data
            if "!= []" in source or "== []" in source:
                try:
                    return _rewrite_empty_list_compare(source)
                except SyntaxError:
                    pass
            return super().source_to_code(data, path, _optimize=_optimize)

        def get_code(self, fullname):
            # Bypass __pycache__: an existing .pyc would skip source_to_code and
            # silently restore the un-rewritten bytecode.
            source_path = self.get_filename(fullname)
            with open(source_path, "rb") as handle:
                source_bytes = handle.read()
            return self.source_to_code(source_bytes, source_path)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in targets:
                return None
            file = code_dir / f"{fullname}.py"
            if not file.is_file():
                return None
            return importlib.util.spec_from_loader(
                fullname, RewritingLoader(fullname, str(file)))

    if any(isinstance(f, Finder) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, Finder())
    print("[compat] import hook installed for empty-list comparisons", flush=True)
    return True


def install_all(code_dir=None):
    install_numpy_aliases()
    install_ragged_array_shim()
    install_trimesh_shim()
    install_qt_stub()
    if code_dir is not None:
        install_source_rewrites(code_dir)


if __name__ == "__main__":
    install_all()
    print("[compat] all shims installed; python", sys.version.split()[0], flush=True)
