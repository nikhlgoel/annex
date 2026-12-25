"""``annex kernel``: which backend is active, why not the native one, and a benchmark that also checks that the two give
the same answers (issue 9)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

import annex  # noqa: E402
from annex import kernel  # noqa: E402
from annex.cli import app  # noqa: E402
from annex.index.hnsw import HNSWIndex  # noqa: E402
from annex.index.hnsw_native import NativeHNSWIndex  # noqa: E402
from annex.types import Metric  # noqa: E402

native_only = pytest.mark.skipif(not kernel.HAS_NATIVE_GRAPH, reason="annex-kernel not installed")
SMALL = ["--n", "400", "--graph-n", "60", "--dim", "8", "--queries", "5", "-k", "3"]


def report(*args: str, blocked: bool = False, fake: Path | None = None, **env: str) -> str:
    """``annex kernel`` in a process of its own, so that the import of the extension happens afresh."""
    path = [str(Path(annex.__file__).parents[1])]
    if fake is not None:
        path.insert(0, str(fake))
    code = "import sys\n" + ("sys.modules['annex_kernel'] = None\n" if blocked else "")
    code += "from annex.cli import app\napp(['kernel', *sys.argv[1:]])\n"
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(path), **env),
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def fields(text: str) -> dict[str, str]:
    return {line[:13].strip(): line[13:].strip() for line in text.splitlines() if line[:13].strip()}


def fake_kernel(tmp_path: Path, body: str) -> Path:
    (tmp_path / "annex_kernel").mkdir()
    (tmp_path / "annex_kernel" / "__init__.py").write_text(body, encoding="utf-8")
    return tmp_path


def test_without_the_extension_it_says_so_and_why():
    got = fields(report(blocked=True))
    assert got["backend"] == "numpy"
    assert got["reason"] == "annex-kernel is not installed; using NumPy"
    assert got["graph"] == "python: annex-kernel is not installed; using NumPy"
    assert "to build" in got and "error" not in got


def test_an_extension_that_does_not_load_is_not_called_missing(tmp_path):
    fake = fake_kernel(tmp_path, "raise ImportError('undefined symbol: PyFoo in /some/where.so')\n")
    got = fields(report(fake=fake))
    assert got["backend"] == "numpy"
    assert got["reason"] == "annex-kernel is installed but did not load (ImportError); using NumPy"
    assert got["error"] == "undefined symbol: PyFoo in /some/where.so"


def test_the_text_of_a_load_error_stays_out_of_stats(tmp_path):
    fake = fake_kernel(tmp_path, "raise ImportError('cannot open /home/someone/lib.so')\n")
    code = "from annex import kernel; print(kernel.info()['native_reason'])"
    path = os.pathsep.join([str(fake), str(Path(annex.__file__).parents[1])])
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=path),
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    assert "did not load" in done.stdout and "/home/someone" not in done.stdout


def test_an_extension_that_is_too_old_is_named(tmp_path):
    got = fields(report(fake=fake_kernel(tmp_path, "__version__ = '0.1.0'\n")))
    assert got["backend"] == "numpy"
    assert got["reason"] == "annex-kernel 0.1.0 is older than 0.2.0; using NumPy"


@native_only
def test_with_the_extension_it_names_version_and_instruction_set():
    got = fields(report())
    assert got["backend"].startswith(f"rust: annex-kernel {kernel.NATIVE_VERSION}, ")
    assert got["backend"].endswith(str(kernel.info()["isa"]))
    assert got["graph"] == "native" and "reason" not in got
    forced = fields(report(ANNEX_KERNEL_ISA="scalar", ANNEX_NATIVE_GRAPH="0"))
    assert forced["backend"].endswith("scalar (ANNEX_KERNEL_ISA=scalar)")
    assert forced["graph"] == "python: ANNEX_NATIVE_GRAPH=0"


def test_the_benchmark_runs_without_the_extension():
    text = report("--bench", *SMALL, blocked=True)
    assert "exact search, 400 rows" in text and "graph build, 60 rows" in text
    assert "no native kernel to compare with" in text


@native_only
def test_the_benchmark_compares_every_answer():
    text = report("--bench", *SMALL, "--metric", "l2")
    assert "graph search, 60 rows" in text
    assert (
        "answers identical on both backends, bit for bit (5 exact search results, "
        "every neighbour list, 5 graph search results)" in text
    )


class _OneBitOff:
    """The extension with one instruction wrong: every canonical distance it gathers is one bit too large."""

    def __init__(self, real) -> None:
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def canon_gather(self, *args):
        return np.nextafter(self._real.canon_gather(*args), np.inf)


@native_only
def test_a_backend_that_answers_differently_fails_the_command(monkeypatch):
    monkeypatch.setattr(kernel, "_native", _OneBitOff(kernel._native))  # noqa: SLF001
    r = CliRunner().invoke(app, ["kernel", "--bench", *SMALL])
    assert r.exit_code == 1, r.output
    assert "DIFFERENT: exact search: 5 of 5 queries differ" in r.output
    assert "answers identical" not in r.output


def differs(what: str) -> None:
    """The command, run on a kernel that is wrong somewhere, fails and says where: ``what`` and nothing else."""
    r = CliRunner().invoke(app, ["kernel", "--bench", *SMALL])
    assert r.exit_code == 1, r.output
    assert [line for line in r.output.splitlines() if "DIFFERENT" in line] == [f"DIFFERENT: {what}"]
    assert "answers identical" not in r.output


@native_only
def test_a_different_neighbour_list_fails_the_command(monkeypatch):
    real = NativeHNSWIndex.neighbors
    monkeypatch.setattr(NativeHNSWIndex, "neighbors", lambda *a: real(*a)[::-1])
    differs("graph build: the neighbour lists differ")


@native_only
def test_a_different_graph_search_result_fails_the_command(monkeypatch):
    real = NativeHNSWIndex.search

    def off(self, *args, **kw):
        return [(key, float(np.nextafter(d, np.inf))) for key, d in real(self, *args, **kw)]

    monkeypatch.setattr(NativeHNSWIndex, "search", off)
    differs("graph search: 5 of 5 queries differ")


class _NormsOff(_OneBitOff):
    """The extension with every row norm one bit too large, and nothing else wrong."""

    canon_gather = property(lambda self: self._real.canon_gather)

    def row_norms(self, data):
        return np.nextafter(self._real.row_norms(data), np.inf)


@native_only
def test_different_row_norms_fail_the_command(monkeypatch):
    monkeypatch.setattr(kernel, "_native", _NormsOff(kernel._native))  # noqa: SLF001
    differs("row norms differ")


@native_only
def test_the_reference_graph_is_built_and_searched_without_the_extension(monkeypatch):
    """Otherwise the benchmark would compare the kernel's distances with themselves."""
    seen = []
    for name in ("add", "search"):

        def spy(self, *args, _name=name, _real=getattr(HNSWIndex, name), **kw):
            seen.append((_name, kernel.HAS_NATIVE))
            return _real(self, *args, **kw)

        monkeypatch.setattr(HNSWIndex, name, spy)
    r = CliRunner().invoke(app, ["kernel", "--bench", *SMALL])
    assert r.exit_code == 0, r.output
    assert seen == [("add", False)] * 60 + [("search", False)] * 5


def test_the_pure_python_block_never_calls_the_extension(monkeypatch):
    from annex.bench.backends import pure_python

    monkeypatch.setattr(kernel, "_native", object())  # any call into it would fail
    before = kernel.HAS_NATIVE
    data = np.eye(4, dtype=np.float32)
    with pytest.raises(RuntimeError, match="inside"), pure_python():
        assert not kernel.HAS_NATIVE
        kernel.exact_topk(data, kernel.row_norms(data), data[0], Metric.COSINE, 2)
        raise RuntimeError("inside")
    assert kernel.HAS_NATIVE is before


@pytest.mark.parametrize("option", ["--n", "--graph-n", "--dim", "--queries", "-k"])
def test_sizes_must_be_positive(option):
    r = CliRunner().invoke(app, ["kernel", "--bench", option, "0"])
    assert r.exit_code == 1 and f"{option} must be at least 1" in r.output
