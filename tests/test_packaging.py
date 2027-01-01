"""Build the wheel and sdist, install the wheel into a fresh virtual environment and smoke test the entry points.

Opt in with EF_PACKAGING_TESTS=1 (it needs the full source tree with pyproject.toml and the `build` package).
Set EF_BUILD_NO_ISOLATION=1 to build without downloading the build backend (offline clusters).
Run as: EF_PACKAGING_TESTS=1 python -m pytest -m packaging tests/test_packaging.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = [
    pytest.mark.packaging,
    pytest.mark.skipif(os.environ.get("EF_PACKAGING_TESTS") != "1", reason="set EF_PACKAGING_TESTS=1 to build and install"),
    pytest.mark.skipif(not (ROOT / "pyproject.toml").exists(), reason="needs the full source tree"),
]


def _version() -> str:
    ns: dict = {}
    exec((ROOT / "expertflow" / "_version.py").read_text(), ns)
    return ns["__version__"]


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONNOUSERSITE"] = "1"
    return env


@pytest.fixture(scope="module")
def dist(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    cmd = [sys.executable, "-m", "build", "--wheel", "--sdist", "--outdir", str(out), str(ROOT)]
    if os.environ.get("EF_BUILD_NO_ISOLATION") == "1":
        cmd.insert(3, "--no-isolation")
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out


@pytest.fixture(scope="module")
def venv(dist, tmp_path_factory) -> Path:
    """Fresh venv that sees this interpreter's installed dependencies (torch etc.) but not the source tree."""
    d = tmp_path_factory.mktemp("venv") / "v"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(d)], check=True)
    py = d / "bin" / "python"
    # A venv made from inside another venv only inherits the base interpreter's site-packages, so point it at the
    # dependency locations of the running interpreter explicitly. The source tree itself is never added.
    site = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    deps = {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
    deps |= {p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p}
    deps = {p for p in deps if Path(p).resolve() != ROOT}
    (Path(site) / "_ef_ci_deps.pth").write_text("\n".join(sorted(deps)) + "\n")
    whl = next(dist.glob("expertflow-*.whl"))
    r = subprocess.run([str(py), "-m", "pip", "install", "--no-deps", "--no-index", str(whl)],
                       capture_output=True, text=True, env=_clean_env())
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return d


def test_wheel_contents(dist):
    whl = next(dist.glob("expertflow-*.whl"))
    assert whl.name.startswith(f"expertflow-{_version()}-py3-none-any")
    names = zipfile.ZipFile(whl).namelist()
    assert "expertflow/__init__.py" in names and "expertflow/api_types.py" in names and "expertflow/py.typed" in names
    assert not [n for n in names if n.startswith(("tests/", "lab/", "results/", "plans/", "site/", "ops/"))]
    assert any(n.endswith("licenses/LICENSE") for n in names)
    meta = zipfile.ZipFile(whl).read(f"expertflow-{_version()}.dist-info/METADATA").decode()
    assert "Requires-Python: >=3.11" in meta
    assert "License-Expression: Apache-2.0" in meta
    eps = zipfile.ZipFile(whl).read(f"expertflow-{_version()}.dist-info/entry_points.txt").decode()
    for ep in ("expertflow = expertflow.public_cli:main", "ef = expertflow.cli:main",
               "expertflow-server = expertflow.server.serve:main", "expertflow-bench = expertflow.bench.cli:main"):
        assert ep in eps, ep


def test_sdist_contents(dist):
    sd = next(dist.glob("expertflow-*.tar.gz"))
    names = {n.split("/", 1)[1] for n in tarfile.open(sd).getnames() if "/" in n}
    for need in ("LICENSE", "NOTICE", "README.md", "pyproject.toml", "lab/gate.py", "data/manifest.json"):
        assert need in names, need
    assert not [n for n in names if n.startswith(("results/raw", "data/prepared", "data/raw", "ops/", ".git"))]


def test_installed_import_is_from_wheel(venv, tmp_path):
    py = venv / "bin" / "python"
    r = subprocess.run([str(py), "-c", "import expertflow, expertflow._version as v, expertflow.api_types; "
                        "print(expertflow.__file__); print(v.__version__)"],
                       capture_output=True, text=True, env=_clean_env(), cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    path, ver = r.stdout.split()
    assert str(venv) in path and str(ROOT) not in path
    assert ver == _version()


def test_ef_help(venv, tmp_path):
    r = subprocess.run([str(venv / "bin" / "ef"), "--help"], capture_output=True, text=True, env=_clean_env(), cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "usage" in r.stdout.lower()


def test_expertflow_version(venv, tmp_path):
    if not (ROOT / "expertflow" / "public_cli.py").exists():
        pytest.skip("expertflow/public_cli.py not present in this tree yet")
    r = subprocess.run([str(venv / "bin" / "expertflow"), "version"], capture_output=True, text=True, env=_clean_env(), cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    assert _version() in r.stdout
