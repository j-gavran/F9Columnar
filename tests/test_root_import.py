"""PyROOT from `COLUMNAR_ROOT_PATH`."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from f9columnar.utils.root_import import ROOT_PATH_ENV, root_available, root_python_dir, root_required

REPO_ROOT = Path(__file__).resolve().parents[1]

HAS_ROOT = root_available()
if not HAS_ROOT and root_required():
    raise RuntimeError(f"F9_REQUIRE_ROOT=1, but PyROOT is not available. Set {ROOT_PATH_ENV}.")


def _run_python(code: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run `code` in a fresh interpreter, so its imports never touch the test process."""
    full_env = dict(os.environ) | {"PYTHONPATH": str(REPO_ROOT)} | (env or {})
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=full_env, timeout=300
    )


def test_root_python_dir_takes_a_prefix_or_a_package_directory(tmp_path: Path) -> None:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    layouts = {
        "binary": tmp_path / "root" / "lib",
        "gnuinstall": tmp_path / "usr" / "lib" / version / "site-packages",
        "site": tmp_path / "site-packages",
    }
    for directory in layouts.values():
        (directory / "ROOT").mkdir(parents=True)
        (directory / "ROOT" / "__init__.py").write_text("")

    assert root_python_dir(str(tmp_path / "root")) == str(layouts["binary"])
    assert root_python_dir(str(tmp_path / "usr")) == str(layouts["gnuinstall"])
    assert root_python_dir(str(layouts["site"])) == str(layouts["site"])

    with pytest.raises(ImportError, match=ROOT_PATH_ENV):
        root_python_dir(str(tmp_path / "nothing"))


def test_the_root_path_gives_only_the_root_packages(tmp_path: Path) -> None:
    """A system site-packages holds its own numpy, which must never replace the numpy of the environment."""
    site = tmp_path / "site-packages"
    for package, body in (
        ("ROOT", "WHERE = 'root-path'\n"),
        ("cppyy", "WHERE = 'root-path'\n"),
        ("numpy", "raise ImportError('the numpy of the ROOT path was imported')\n"),
    ):
        (site / package).mkdir(parents=True)
        (site / package / "__init__.py").write_text(body)

    result = _run_python(
        f"""
        import sys
        from f9columnar.utils.root_import import _RootPathFinder
        sys.meta_path.insert(0, _RootPathFinder({str(site)!r}))
        import ROOT, cppyy, numpy
        assert ROOT.WHERE == cppyy.WHERE == "root-path"
        assert not numpy.__file__.startswith({str(site)!r})
        assert {str(site)!r} not in sys.path
        """
    )
    assert result.returncode == 0, result.stderr


def test_import_root_names_the_variable_when_root_is_missing(tmp_path: Path) -> None:
    result = _run_python(
        """
        from f9columnar.utils.root_import import import_root, root_available
        assert not root_available()
        try:
            import_root()
        except ImportError as err:
            print(err)
        """,
        env={ROOT_PATH_ENV: str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert ROOT_PATH_ENV in result.stdout


@pytest.mark.skipif(not HAS_ROOT, reason=f"PyROOT is not available, set {ROOT_PATH_ENV}")
def test_import_root_loads_root() -> None:
    result = _run_python(
        """
        import faulthandler
        faulthandler.enable()
        from f9columnar.utils import root_import
        ROOT = root_import.import_root()
        assert faulthandler.is_enabled()
        assert ROOT.gROOT.GetVersionInt() >= 64000
        assert ROOT.gROOT.IsBatch()
        assert root_import.import_root() is ROOT
        assert ROOT.RDataFrame(10).Count().GetValue() == 10
        assert hasattr(ROOT.Experimental.ML, "RDataLoader")
        """
    )
    assert result.returncode == 0, result.stderr
