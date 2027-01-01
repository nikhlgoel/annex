//! Python bindings for the Annex distance kernels.
//!
//! The extension module is **optional**: `annex.kernel` imports it if present
//! and falls back to NumPy otherwise, so the engine returns the same bits either
//! way and a pure-Python install keeps working. Every function here is a thin
//! marshalling layer - the arithmetic lives in [`core`], which is tested with
//! no Python in the loop.

pub mod core;
pub mod exact;
pub mod gate;
pub mod graph;
#[cfg(feature = "s5")]
pub mod lvq8;
pub mod pq;
pub mod simd;

use std::sync::RwLockReadGuard;

use numpy::ndarray::Dimension;
use numpy::{
    Element, PyArray1, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::core::{
    canon_gather as canon_gather_rows, fast_gather as fast_gather_rows,
    fast_scan as fast_scan_rows, row_norms as row_norms_of, top_k, KernelError, Metric,
};
use crate::exact::{candidates, Bound as ErrorBound};
use crate::gate::{Broken, WriterFirst};
use crate::graph::{Allow, BatchPlan, Graph, GraphError, Saved};
use crate::pq::{CodesOnly, Pq};
use crate::simd::{available_isas, selected_isa, Isa};

/// `(indices, values)` as returned by [`select`].
type Selection<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f32>>);

/// `(keys, distances, counts)` as returned by `search_batch_flat`: the hits of every row one after another, and how
/// many each row has.
type FlatHits<'py> =
    (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u32>>);

/// `(carrier, level, parent, degree, links, entry)`: the fields of `annex.index.saved.SavedGraph`.
type SavedArrays<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    u32,
);

fn metric_from(tag: u8) -> PyResult<Metric> {
    Metric::from_tag(tag).ok_or_else(|| PyValueError::new_err(format!("unknown metric tag {tag}")))
}

fn map_err(err: KernelError) -> PyErr {
    match err {
        KernelError::KeyOutOfBounds { .. } => PyIndexError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn contiguous<'a, T: Element, D: Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
    what: &str,
) -> PyResult<&'a [T]> {
    // `as_slice` takes a Fortran-ordered array too (see `matrix`)
    let slice = if array.is_c_contiguous() { array.as_slice().ok() } else { None };
    slice.ok_or_else(|| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

fn matrix<'a>(data: &'a PyReadonlyArray2<'_, f32>) -> PyResult<(&'a [f32], usize)> {
    let refuse =
        || PyValueError::new_err("data must be C-contiguous; call numpy.ascontiguousarray");
    // `as_slice` also takes a Fortran-ordered matrix and hands out its columns as if they were rows: every distance
    // would be taken against the wrong numbers, silently
    if !data.is_c_contiguous() {
        return Err(refuse());
    }
    let slice = data.as_slice().map_err(|_| refuse())?;
    Ok((slice, data.shape()[1]))
}

/// `(codes, table, books, pairs)` of a product-quantised space: the fields of [`Pq`]. `books` and `pairs` are `None`
/// while vectors are kept beside the codes, and `table` in a purge.
#[derive(FromPyObject)]
struct PqArrays<'py>(
    PyReadonlyArray2<'py, u8>,
    Option<PyReadonlyArray2<'py, f32>>,
    Option<PyReadonlyArray3<'py, f32>>,
    Option<PyReadonlyArray3<'py, f32>>,
);

impl PqArrays<'_> {
    fn view(&self) -> PyResult<Pq<'_>> {
        let PqArrays(codes, table, books, pairs) = self;
        let only = match (books, pairs) {
            (Some(books), Some(pairs)) => Some(CodesOnly {
                books: contiguous(books, "books")?,
                pairs: contiguous(pairs, "pairs")?,
            }),
            _ => None,
        };
        let k = match (table, books) {
            (Some(table), _) => table.shape()[1],
            (None, Some(books)) => books.shape()[1],
            (None, None) => 0,
        };
        Ok(Pq {
            codes: contiguous(codes, "codes")?,
            m: codes.shape()[1],
            k,
            table: table.as_ref().map_or(Ok(&[][..]), |t| contiguous(t, "table"))?,
            only,
        })
    }
}

// The GIL is released around every kernel call. The slices borrowed from NumPy stay valid for
// the whole call (the readonly guards keep the arrays alive and registered as borrowed); like
// any NumPy read, they are only meaningful if no other thread rewrites those rows meanwhile.
// Annex writes a row once, before any reader can reach it; the one exception is erasure, which
// zero-fills rows that are no longer returned.

/// Fast f32 distances from `query` to the rows of `data` named by `keys`. The error against the
/// canonical value is bounded (see `annex.kernel`); the bits are not stable across machines.
#[pyfunction]
#[pyo3(signature = (data, keys, query, metric))]
fn fast_gather<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    keys: PyReadonlyArray1<'py, u32>,
    query: PyReadonlyArray1<'py, f32>,
    metric: u8,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let metric = metric_from(metric)?;
    let (rows, dim) = matrix(&data)?;
    let keys = contiguous(&keys, "keys")?;
    let query = contiguous(&query, "query")?;
    let isa = selected_isa();
    let mut out = vec![0.0f32; keys.len()];
    py.detach(|| fast_gather_rows(isa, rows, dim, keys, query, metric, &mut out))
        .map_err(map_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Fast f32 distances from `query` to every row of `data`.
#[pyfunction]
#[pyo3(signature = (data, query, metric))]
fn fast_scan<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    query: PyReadonlyArray1<'py, f32>,
    metric: u8,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let metric = metric_from(metric)?;
    let (rows, dim) = matrix(&data)?;
    let query = contiguous(&query, "query")?;
    let isa = selected_isa();
    let mut out = vec![0.0f32; data.shape()[0]];
    py.detach(|| fast_scan_rows(isa, rows, dim, query, metric, &mut out)).map_err(map_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// The positions (among `keys`, or among all rows) that may be among the `k` nearest, ascending, with the threshold
/// that ruled the others out; `None` when nothing is ruled out. The fast values are those of `fast_scan` and
/// `fast_gather`, and the rows kept are those `annex.kernel` keeps from them.
#[pyfunction]
#[pyo3(signature = (data, keys, query, norms, metric, k, g, a, qnorm))]
#[allow(clippy::too_many_arguments)]
fn exact_candidates<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    keys: Option<PyReadonlyArray1<'py, u32>>,
    query: PyReadonlyArray1<'py, f32>,
    norms: Option<PyReadonlyArray1<'py, f64>>,
    metric: u8,
    k: usize,
    g: f64,
    a: f64,
    qnorm: f64,
) -> PyResult<Option<(Bound<'py, PyArray1<u32>>, f64)>> {
    let metric = metric_from(metric)?;
    let (rows, dim) = matrix(&data)?;
    let keys = keys.as_ref().map(|keys| contiguous(keys, "keys")).transpose()?;
    let query = contiguous(&query, "query")?;
    let norms = norms.as_ref().map(|norms| contiguous(norms, "norms")).transpose()?;
    let bound = ErrorBound { g, a, qnorm };
    let isa = selected_isa();
    let found = py
        .detach(|| candidates(isa, rows, dim, keys, query, norms, metric, k, bound))
        .map_err(map_err)?;
    Ok(found.map(|c| (PyArray1::from_vec(py, c.positions), c.threshold)))
}

/// Canonical f64 distances from `query` to the rows of `data` named by `keys`: identical bits on
/// every machine, thread count and call shape.
#[pyfunction]
#[pyo3(signature = (data, keys, query, metric))]
fn canon_gather<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    keys: PyReadonlyArray1<'py, u32>,
    query: PyReadonlyArray1<'py, f32>,
    metric: u8,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let metric = metric_from(metric)?;
    let (rows, dim) = matrix(&data)?;
    let keys = contiguous(&keys, "keys")?;
    let query = contiguous(&query, "query")?;
    let mut out = vec![0.0f64; keys.len()];
    py.detach(|| canon_gather_rows(rows, dim, keys, query, metric, &mut out)).map_err(map_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Canonical norms (`sqrt` of the canonical self inner product) of every row of `data`.
#[pyfunction]
#[pyo3(signature = (data,))]
fn row_norms<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (rows, dim) = matrix(&data)?;
    let mut out = vec![0.0f64; data.shape()[0]];
    py.detach(|| row_norms_of(rows, dim, &mut out)).map_err(map_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Name of the fast-kernel instruction set in use (`ANNEX_KERNEL_ISA` can force a lower one).
#[pyfunction]
fn isa() -> &'static str {
    selected_isa().name()
}

/// Names of every fast-kernel instruction set this machine can run.
#[pyfunction]
fn available_isa_names() -> Vec<&'static str> {
    available_isas().into_iter().map(Isa::name).collect()
}

/// The `k` smallest distances, ascending, as `(indices, values)`.
#[pyfunction]
#[pyo3(signature = (dists, k))]
fn select<'py>(
    py: Python<'py>,
    dists: PyReadonlyArray1<'py, f32>,
    k: usize,
) -> PyResult<Selection<'py>> {
    let values =
        dists.as_slice().map_err(|_| PyValueError::new_err("dists must be C-contiguous"))?;
    let picked = py.detach(|| top_k(values, k));
    let (idx, val): (Vec<u32>, Vec<f32>) = picked.into_iter().unzip();
    Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, val)))
}

fn graph_err(err: GraphError) -> PyErr {
    match err {
        GraphError::UnknownKey(_) => PyKeyError::new_err(err.to_string()),
        GraphError::RowOutOfBounds { .. } => PyIndexError::new_err(err.to_string()),
        GraphError::Shape(_) => PyValueError::new_err(err.to_string()),
        GraphError::Worker(_) => PyRuntimeError::new_err(err.to_string()),
    }
}

/// The default batch plan of a bulk build, `(share, max)`: a batch holds at most `1 / share` of the nodes already in the
/// graph and `max` points. The Python reference carries the same two numbers (`annex.index.hnsw`), and a test compares them.
#[pyfunction]
fn batch_plan() -> (usize, usize) {
    let plan = BatchPlan::default();
    (plan.share, plan.max)
}

/// A native HNSW graph (ADR 0009): the same graph `annex.index.hnsw.HNSWIndex` builds, neighbour
/// list for neighbour list, with `add`, `search`, `remove` and `purge` each crossing the boundary
/// once. The vectors stay in the caller's matrix; a key is a row index.
///
/// A reader/writer lock guards the graph: searches and accessors share it, `add`, `add_batch`, `remove` and `purge` take
/// it alone, and a queued writer goes before new readers ([`WriterFirst`]), so a stream of searches cannot keep a write
/// out. No thread blocks on the lock while it holds the GIL: a reader inside may be a search that calls back into Python
/// (an `allow` callable), and it needs the GIL to finish. So a search without a callable takes the lock and runs with the
/// GIL released, a writer waits and writes with the GIL released, and a caller that keeps the GIL (an accessor, a search
/// with a callable) takes the lock only when it is free at once and otherwise waits for it with the GIL released
/// ([`WriterFirst::read_beside`]). A write that panicked leaves the graph refused: every later call raises
/// `RuntimeError`, and the index is rebuilt from the collection's records (L34).
#[pyclass(name = "HnswGraph", module = "annex_kernel")]
struct PyGraph {
    inner: WriterFirst<Graph>,
    /// The row width, fixed at creation: a matrix is checked against it before the lock is taken.
    dim: usize,
}

fn broken(_: Broken) -> PyErr {
    PyRuntimeError::new_err(
        "the native graph is broken: a write panicked while it held the graph; rebuild the index",
    )
}

impl PyGraph {
    /// The graph, shared, for a caller that keeps the GIL.
    fn read_holding_gil(&self, py: Python<'_>) -> PyResult<RwLockReadGuard<'_, Graph>> {
        self.inner.read_beside(|wait| py.detach(wait)).map_err(broken)
    }

    fn check_dim(&self, cols: usize, what: &str) -> PyResult<()> {
        if cols == self.dim {
            Ok(())
        } else {
            Err(PyValueError::new_err(format!("{what} has the wrong number of columns")))
        }
    }

    /// One search, `run`, that returns what `allow` (a callable, which needs the GIL) or `mask` accepts.
    fn ask<T: Send>(
        &self,
        py: Python<'_>,
        allow: Option<Bound<'_, PyAny>>,
        mask: Option<&[bool]>,
        run: impl Fn(&Graph, &mut Allow<'_>) -> Result<T, GraphError> + Sync,
    ) -> PyResult<T> {
        if let Some(callback) = allow {
            // arbitrary predicate: run with the GIL, call it for each candidate that could be returned
            let g = self.read_holding_gil(py)?;
            let mut failure: Option<PyErr> = None;
            let mut call = |key: u32| -> bool {
                if failure.is_some() {
                    return false;
                }
                match callback.call1((key,)).and_then(|v| v.is_truthy()) {
                    Ok(b) => b,
                    Err(e) => {
                        failure = Some(e);
                        false
                    }
                }
            };
            let found = run(&g, &mut Allow::Callback(&mut call));
            return failure.map_or_else(|| found.map_err(graph_err), Err);
        }
        py.detach(|| {
            let g = self.inner.read().map_err(broken)?;
            run(&g, &mut mask.map_or(Allow::All, Allow::Mask)).map_err(graph_err)
        })
    }

    /// The walks of `search_batch` and `search_batch_flat`, with the GIL released.
    #[allow(clippy::too_many_arguments)]
    fn walk_batch(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        queries: PyReadonlyArray2<'_, f32>,
        k: usize,
        ef: usize,
        mask: Option<PyReadonlyArray1<'_, bool>>,
        acorn: bool,
        threads: usize,
    ) -> PyResult<Vec<Vec<(u32, f64)>>> {
        let (rows, cols) = matrix(&data)?;
        self.check_dim(cols, "the matrix")?;
        let (qs, qcols) = matrix(&queries)?;
        self.check_dim(qcols, "the query matrix")?;
        let m = mask.as_ref().map(|m| contiguous(m, "mask")).transpose()?;
        py.detach(|| {
            let g = self.inner.read().map_err(broken)?;
            g.search_batch(rows, qs, k, ef, m, acorn, threads).map_err(graph_err)
        })
    }
}

#[pymethods]
impl PyGraph {
    #[new]
    #[pyo3(signature = (dim, metric, m, m_max0, ef_construction))]
    fn new(
        dim: usize,
        metric: u8,
        m: usize,
        m_max0: usize,
        ef_construction: usize,
    ) -> PyResult<Self> {
        let metric = metric_from(metric)?;
        if dim == 0 || m < 2 || m_max0 < m || ef_construction < m {
            return Err(PyValueError::new_err(
                "need dim >= 1, m >= 2, m_max0 >= m and ef_construction >= m",
            ));
        }
        Ok(PyGraph {
            inner: WriterFirst::new(Graph::new(dim, metric, m, m_max0, ef_construction)),
            dim,
        })
    }

    /// Insert `key` (its row of `data` already written) at `level`; an existing key is unlinked first. `pq`: the arrays of
    /// a product-quantised space, with the table of the vector that `key` gets.
    #[pyo3(signature = (data, key, level, pq=None))]
    fn add(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        key: u32,
        level: usize,
        pq: Option<PqArrays<'_>>,
    ) -> PyResult<()> {
        let (rows, cols) = matrix(&data)?;
        self.check_dim(cols, "the matrix")?;
        let pq = pq.as_ref().map(PqArrays::view).transpose()?;
        py.detach(|| {
            let mut g = self.inner.write().map_err(broken)?;
            match pq {
                Some(pq) => g.add_pq(rows, pq, key, level),
                None => g.add(rows, key, level),
            }
            .map_err(graph_err)
        })
    }

    /// `add` for a row whose vector has not changed: if it was deleted, it stays deleted.
    #[pyo3(signature = (data, key, level, pq=None))]
    fn relink(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        key: u32,
        level: usize,
        pq: Option<PqArrays<'_>>,
    ) -> PyResult<()> {
        let (rows, cols) = matrix(&data)?;
        self.check_dim(cols, "the matrix")?;
        let pq = pq.as_ref().map(PqArrays::view).transpose()?;
        py.detach(|| {
            let mut g = self.inner.write().map_err(broken)?;
            g.relink(rows, pq, key, level).map_err(graph_err)
        })
    }

    /// Insert `keys` (new and distinct, their rows of `data` already written) at `levels` in batches planned on `threads`
    /// threads (0: all the machine's). The graph is the same for every number of threads. See `Graph::add_batch`.
    #[pyo3(signature = (data, keys, levels, threads = 0, share = 8, max_batch = 512))]
    #[allow(clippy::too_many_arguments)] // the arguments are the call's Python signature
    fn add_batch(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        keys: PyReadonlyArray1<'_, u32>,
        levels: PyReadonlyArray1<'_, u64>,
        threads: usize,
        share: usize,
        max_batch: usize,
    ) -> PyResult<()> {
        let (rows, cols) = matrix(&data)?;
        let keys = contiguous(&keys, "keys")?;
        let levels: Vec<usize> = contiguous(&levels, "levels")?
            .iter()
            .map(|&l| usize::try_from(l).unwrap_or(usize::MAX))
            .collect();
        self.check_dim(cols, "the matrix")?;
        let plan = BatchPlan { share, max: max_batch };
        py.detach(|| {
            let mut g = self.inner.write().map_err(broken)?;
            g.add_batch(rows, keys, &levels, threads, plan).map_err(graph_err)
        })
    }

    /// Flag `key` deleted: it stays in the graph for navigation and is never returned.
    fn remove(&self, py: Python<'_>, key: u32) -> PyResult<()> {
        // only a flag to set: done at once if the lock is free, without giving up the GIL
        match self.inner.try_write() {
            Some(g) => g.map_err(broken)?.remove(key).map_err(graph_err),
            None => {
                py.detach(|| self.inner.write().map_err(broken)?.remove(key).map_err(graph_err))
            }
        }
    }

    /// Remove `key` and reconnect what pointed at it. Call before the vector is wiped.
    #[pyo3(signature = (data, key, pq=None))]
    fn purge(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        key: u32,
        pq: Option<PqArrays<'_>>,
    ) -> PyResult<()> {
        let (rows, _) = matrix(&data)?;
        let pq = pq.as_ref().map(PqArrays::view).transpose()?;
        py.detach(|| {
            let mut g = self.inner.write().map_err(broken)?;
            match pq {
                Some(pq) => g.purge_pq(rows, pq, key),
                None => g.purge(rows, key),
            }
            .map_err(graph_err)
        })
    }

    /// The graph as flat arrays for rows `0..rows`: see `Graph::dump`.
    fn dump<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<SavedArrays<'py>> {
        let saved = py.detach(|| self.inner.read().map_err(broken).map(|g| g.dump(rows)))?;
        let s = saved.ok_or_else(|| PyValueError::new_err("this graph has no saved form"))?;
        Ok((
            PyArray1::from_vec(py, s.carrier),
            PyArray1::from_vec(py, s.level),
            PyArray1::from_vec(py, s.parent),
            PyArray1::from_vec(py, s.degree),
            PyArray1::from_vec(py, s.links),
            s.entry,
        ))
    }

    /// Fill this empty graph with what `dump` wrote, without the rows of `gone`: see `Graph::load`.
    #[allow(clippy::too_many_arguments)] // the arguments are the call's Python signature
    fn load(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        carrier: PyReadonlyArray1<'_, u32>,
        level: PyReadonlyArray1<'_, i32>,
        parent: PyReadonlyArray1<'_, u32>,
        degree: PyReadonlyArray1<'_, u32>,
        links: PyReadonlyArray1<'_, u32>,
        entry: u32,
        gone: PyReadonlyArray1<'_, bool>,
        threads: usize,
    ) -> PyResult<()> {
        let (rows, cols) = matrix(&data)?;
        self.check_dim(cols, "the matrix")?;
        let saved = Saved {
            carrier: contiguous(&carrier, "carrier")?,
            level: contiguous(&level, "level")?,
            parent: contiguous(&parent, "parent")?,
            degree: contiguous(&degree, "degree")?,
            links: contiguous(&links, "links")?,
            entry,
        };
        let gone = contiguous(&gone, "gone")?;
        py.detach(|| {
            let mut g = self.inner.write().map_err(broken)?;
            g.load(rows, &saved, gone, threads).map_err(graph_err)
        })
    }

    /// Keep an 8-bit copy of `data` and use it in `search` to skip exact distances that cannot change the answer (S5);
    /// `False` if the kernel was built without the `s5` feature.
    fn enable_codes(&self, py: Python<'_>, data: PyReadonlyArray2<'_, f32>) -> PyResult<bool> {
        let (rows, cols) = matrix(&data)?;
        self.check_dim(cols, "the matrix")?;
        py.detach(|| self.inner.write().map_err(broken)?.enable_codes(rows).map_err(graph_err))
    }

    /// Never skip `key` on the strength of its old code; call before its vector is rewritten.
    fn forget_code(&self, py: Python<'_>, key: u32) {
        py.detach(|| self.inner.write_even_if_broken().forget_code(key))
    }

    /// With codes enabled: walk queries on them and rescore the answers exactly, instead of the lossless skip.
    fn set_walk_codes(&self, py: Python<'_>, on: bool) -> PyResult<()> {
        py.detach(|| {
            self.inner.write().map_err(broken)?.set_walk_codes(on);
            Ok(())
        })
    }

    /// Drop the 8-bit copy. Works on a broken graph too: the codes are copies of vectors, and an erasure must be able
    /// to get rid of them.
    fn disable_codes(&self, py: Python<'_>) {
        py.detach(|| self.inner.write_even_if_broken().disable_codes())
    }

    /// Whether an 8-bit copy is held (also answered by a broken graph).
    #[getter]
    fn has_codes(&self, py: Python<'_>) -> bool {
        py.detach(|| self.inner.write_even_if_broken().has_codes())
    }

    /// Exact distances skipped because of the 8-bit copy, since creation.
    #[getter]
    fn codes_skipped(&self, py: Python<'_>) -> PyResult<u64> {
        Ok(self.read_holding_gil(py)?.codes_skipped())
    }

    /// The `k` nearest accepted keys as `(key, canonical distance)`. `mask` (a bool array indexed by
    /// key) accepts without calling back into Python; `allow` is a callable for anything else.
    #[pyo3(signature = (data, query, k, ef, allow=None, mask=None, acorn=false))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        query: PyReadonlyArray1<'_, f32>,
        k: usize,
        ef: usize,
        allow: Option<Bound<'_, PyAny>>,
        mask: Option<PyReadonlyArray1<'_, bool>>,
        acorn: bool,
    ) -> PyResult<Vec<(u32, f64)>> {
        let (rows, cols) = matrix(&data)?;
        let q = contiguous(&query, "query")?;
        self.check_dim(cols, "the matrix")?;
        let m = mask.as_ref().map(|m| contiguous(m, "mask")).transpose()?;
        self.ask(py, allow, m, |g, allow| g.search(rows, q, k, ef, allow, acorn))
    }

    /// The rows a search in a product-quantised space ranks by their vectors before it answers: see `Graph::search_rows`.
    #[pyo3(signature = (data, query, k, fetch, ef, allow=None, mask=None, acorn=false, pq=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_rows<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
        query: PyReadonlyArray1<'py, f32>,
        k: usize,
        fetch: usize,
        ef: usize,
        allow: Option<Bound<'py, PyAny>>,
        mask: Option<PyReadonlyArray1<'py, bool>>,
        acorn: bool,
        pq: Option<PqArrays<'py>>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let (rows, cols) = matrix(&data)?;
        let q = contiguous(&query, "query")?;
        self.check_dim(cols, "the matrix")?;
        self.check_dim(q.len(), "the query")?;
        let pq = pq.as_ref().map(PqArrays::view).transpose()?;
        let m = mask.as_ref().map(|m| contiguous(m, "mask")).transpose()?;
        let found = self
            .ask(py, allow, m, |g, allow| g.search_rows(rows, pq, q, k, fetch, ef, allow, acorn))?;
        Ok(PyArray1::from_vec(py, found))
    }

    /// `search` for every row of `queries` (an `(n, dim)` float32 matrix), on `threads` threads (0: the machine's, at
    /// most one per query and 64): one lock, one release of the GIL, and row `i` of the answer is what `search` returns
    /// for row `i` with the same arguments, bit for bit. A callable `allow` is not taken (it needs the GIL): call
    /// `search` once per query for that.
    #[pyo3(signature = (data, queries, k, ef, mask=None, acorn=false, threads=0))]
    #[allow(clippy::too_many_arguments)]
    fn search_batch(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        queries: PyReadonlyArray2<'_, f32>,
        k: usize,
        ef: usize,
        mask: Option<PyReadonlyArray1<'_, bool>>,
        acorn: bool,
        threads: usize,
    ) -> PyResult<Vec<Vec<(u32, f64)>>> {
        self.walk_batch(py, data, queries, k, ef, mask, acorn, threads)
    }

    /// `search_batch` as three arrays, so that no Python object is made per hit: the same walks, keys and distances.
    #[pyo3(signature = (data, queries, k, ef, mask=None, acorn=false, threads=0))]
    #[allow(clippy::too_many_arguments)]
    fn search_batch_flat<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
        queries: PyReadonlyArray2<'py, f32>,
        k: usize,
        ef: usize,
        mask: Option<PyReadonlyArray1<'py, bool>>,
        acorn: bool,
        threads: usize,
    ) -> PyResult<FlatHits<'py>> {
        let found = self.walk_batch(py, data, queries, k, ef, mask, acorn, threads)?;
        let (keys, dists, counts) = py.detach(move || {
            let total = found.iter().map(Vec::len).sum();
            let mut keys = Vec::with_capacity(total);
            let mut dists = Vec::with_capacity(total);
            let mut counts = Vec::with_capacity(found.len());
            for row in found {
                counts.push(row.len() as u32); // at most one hit per key, and keys are u32
                for (key, dist) in row {
                    keys.push(key);
                    dists.push(dist);
                }
            }
            (keys, dists, counts)
        });
        Ok((
            PyArray1::from_vec(py, keys),
            PyArray1::from_vec(py, dists),
            PyArray1::from_vec(py, counts),
        ))
    }

    /// The neighbours, on `level`, of the node that carries `key`.
    fn neighbors(&self, py: Python<'_>, key: u32, level: usize) -> PyResult<Vec<u32>> {
        Ok(self.read_holding_gil(py)?.neighbors(key, level))
    }

    /// The node that carries row `key`: `key` itself, unless another node holds the same bytes; `KeyError` if none does.
    fn node_of(&self, py: Python<'_>, key: u32) -> PyResult<u32> {
        self.read_holding_gil(py)?.node_of(key).map_err(graph_err)
    }

    /// The parent, in the spanning tree of layer 0, of the node that carries `key`; `None` for the root.
    fn parent_of(&self, py: Python<'_>, key: u32) -> PyResult<Option<u32>> {
        self.read_holding_gil(py)?.parent_of(key).map_err(graph_err)
    }

    /// The top level of the node that carries `key`; `KeyError` if the row is not in the graph.
    fn level_of(&self, py: Python<'_>, key: u32) -> PyResult<usize> {
        self.read_holding_gil(py)?.level_of(key).map_err(graph_err)
    }

    fn contains(&self, py: Python<'_>, key: u32) -> PyResult<bool> {
        Ok(self.read_holding_gil(py)?.contains(key))
    }

    #[getter]
    fn entry_point(&self, py: Python<'_>) -> PyResult<Option<u32>> {
        Ok(self.read_holding_gil(py)?.entry_point())
    }

    #[getter]
    fn max_level(&self, py: Python<'_>) -> PyResult<i32> {
        Ok(self.read_holding_gil(py)?.max_level())
    }

    /// Rows in the graph minus deleted ones.
    #[getter]
    fn size(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.read_holding_gil(py)?.size())
    }

    /// Rows carried by the node of another row with the same bytes.
    #[getter]
    fn copies(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.read_holding_gil(py)?.copies())
    }

    /// Nodes in the graph (distinct vectors), deleted ones included.
    #[getter]
    fn nodes(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.read_holding_gil(py)?.nodes())
    }

    #[getter]
    fn deleted(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.read_holding_gil(py)?.deleted_count())
    }

    /// Distances evaluated since creation, by every write and by every search that has finished.
    #[getter]
    fn distance_calls(&self, py: Python<'_>) -> PyResult<u64> {
        Ok(self.read_holding_gil(py)?.distance_calls())
    }

    /// `(sum of the degrees on level 0, nodes on level 0)`.
    fn degree_sum_l0(&self, py: Python<'_>) -> PyResult<(u64, usize)> {
        Ok(self.read_holding_gil(py)?.degree_sum_l0())
    }
}

/// Native kernels for Annex. Importing this module is optional - see
/// `annex.kernel`, which falls back to NumPy when it is not installed.
#[pymodule]
fn annex_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyGraph>()?;
    m.add_function(wrap_pyfunction!(exact_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(fast_gather, m)?)?;
    m.add_function(wrap_pyfunction!(batch_plan, m)?)?;
    m.add_function(wrap_pyfunction!(fast_scan, m)?)?;
    m.add_function(wrap_pyfunction!(canon_gather, m)?)?;
    m.add_function(wrap_pyfunction!(row_norms, m)?)?;
    m.add_function(wrap_pyfunction!(isa, m)?)?;
    m.add_function(wrap_pyfunction!(available_isa_names, m)?)?;
    m.add_function(wrap_pyfunction!(select, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::wrap_pymodule;

    /// The extension module links no libpython, a test binary does: the crate's tests can start an interpreter and call
    /// the module through it. With PyO3's `extension-module` feature on, this does not link (issue 49).
    #[test]
    fn the_module_answers_inside_an_embedded_interpreter() {
        Python::initialize();
        Python::attach(|py| {
            let module = wrap_pymodule!(annex_kernel)(py);
            let module = module.bind(py);
            let plan = module.getattr("batch_plan").unwrap().call0().unwrap();
            assert_eq!(plan.extract::<(usize, usize)>().unwrap(), batch_plan());
            let version = module.getattr("__version__").unwrap();
            assert_eq!(version.extract::<String>().unwrap(), env!("CARGO_PKG_VERSION"));
        });
    }
}
