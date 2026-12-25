"""What the build and CI files promise: every Python the package claims is tested (issue 39), and the kernel links
libpython for ``cargo test`` but never in the wheel (issue 49)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_ci_tests_every_python_the_package_claims():
    claimed = set(
        re.findall(r'"Programming Language :: Python :: (3\.\d+)"', read("pyproject.toml"))
    )
    matrix = re.search(r"python-version: \[([^\]]*)\]", read(".github/workflows/ci.yml"))
    assert claimed and matrix is not None
    assert claimed <= set(re.findall(r"3\.\d+", matrix.group(1)))


def test_the_kernel_leaves_linking_to_maturin():
    """``extension-module`` stops every binary linking libpython, the test binary of ``cargo test`` included."""
    manifest = "\n".join(
        line for line in read("kernel/Cargo.toml").splitlines() if not line.startswith("#")
    )
    assert "extension-module" not in manifest


@pytest.mark.parametrize(
    "path", ["kernel/pyproject.toml", "Dockerfile", "Makefile", ".github/workflows/ci.yml"]
)
def test_every_build_asks_for_a_maturin_that_says_it_is_building_an_extension(path):
    """maturin 1.9.4 is the first to set PYO3_BUILD_EXTENSION_MODULE; an older one would link the wheel to libpython."""
    text = read(path)
    asked = re.findall(r"maturin>=(\d+)\.(\d+)(?:\.(\d+))?", text)
    assert asked, f"{path} installs maturin without saying which"
    assert all((int(a), int(b), int(c or 0)) >= (1, 9, 4) for a, b, c in asked), asked
    assert not re.search(r"pip\)? install [^\n]*(?<![\w\"-])maturin(?![\w>=-])", text, re.I)


def test_the_installed_extension_does_not_link_libpython():
    annex_kernel = pytest.importorskip("annex_kernel")
    libraries = list(Path(annex_kernel.__file__).parent.glob("*.so"))
    if not libraries or shutil.which("readelf") is None:
        pytest.skip("needs an ELF build and readelf")
    for library in libraries:
        done = subprocess.run(
            ["readelf", "-d", str(library)], capture_output=True, text=True, check=True, timeout=60
        )
        assert "NEEDED" in done.stdout and "libpython" not in done.stdout, done.stdout
