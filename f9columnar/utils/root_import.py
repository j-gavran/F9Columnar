import faulthandler
import importlib.abc
import importlib.machinery
import logging
import os
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

ROOT_PATH_ENV = "COLUMNAR_ROOT_PATH"

_root_module: ModuleType | None = None


class _RootPathFinder(importlib.abc.MetaPathFinder):
    """Find the PyROOT packages."""

    def __init__(self, directory: str) -> None:
        self.directory = directory

    def find_spec(self, fullname: str, path: Any = None, target: ModuleType | None = None) -> ModuleSpec | None:
        if fullname not in ("ROOT", "cppyy", "JupyROOT", "JsMVA"):
            return None

        return importlib.machinery.PathFinder.find_spec(fullname, [self.directory])


def root_python_dir(path: str) -> str:
    """The directory that holds the `ROOT` package of the ROOT installation at `path`.

    Parameters
    ----------
    path : str
        A ROOT installation prefix, as `/opt/root` of the binary distribution, or the directory that holds the `ROOT`
        package, as `/usr/lib/python3.14/site-packages` of a system installation.
    """
    base = os.path.abspath(os.path.expanduser(path))
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"

    candidates = [base, os.path.join(base, "lib")]
    for lib in ("lib", "lib64"):
        candidates.append(os.path.join(base, lib, version, "site-packages"))

    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "ROOT", "__init__.py")):
            return candidate

    raise ImportError(f"{ROOT_PATH_ENV}={path!r} holds no ROOT package, looked for ROOT/__init__.py in {candidates}.")


def import_root() -> Any:
    """Import PyROOT, from `COLUMNAR_ROOT_PATH` if it is set, and give the `ROOT` module."""
    global _root_module

    if _root_module is not None:
        return _root_module

    root_path = os.environ.get(ROOT_PATH_ENV) or None
    if root_path is not None:
        directory = root_python_dir(root_path)
        if not any(isinstance(finder, _RootPathFinder) and finder.directory == directory for finder in sys.meta_path):
            sys.meta_path.insert(0, _RootPathFinder(directory))

    try:
        import ROOT

        # the first attribute loads the libraries and runs the ROOT setup
        ROOT.gROOT.SetBatch(True)
        version = int(ROOT.gROOT.GetVersionInt())
    except ImportError as err:
        raise ImportError(f"PyROOT could not be imported ({err}).") from err

    # ROOT installs crash handlers for 11 signals, give them back to Python (faulthandler, torch workers)
    ROOT.gSystem.ResetSignals()
    if faulthandler.is_enabled():
        faulthandler.enable()

    # 6.40 is the first release with `ROOT.Experimental.ML.RDataLoader`
    if version < 64000:
        raise ImportError(f"ROOT {ROOT.gROOT.GetVersion()} is too old, f9columnar needs ROOT >= 6.40.")

    logging.info(f"Using ROOT {ROOT.gROOT.GetVersion()} from {os.path.dirname(ROOT.__file__)}.")

    _root_module = ROOT
    return ROOT


def root_available() -> bool:
    """`True` if `import_root` works in this environment."""
    try:
        import_root()
    except ImportError:
        return False

    return True


def root_required() -> bool:
    """`True` if `F9_REQUIRE_ROOT=1`, so tests fail instead of skip without ROOT."""
    return os.environ.get("F9_REQUIRE_ROOT", "0") == "1"
