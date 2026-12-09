//! Python bindings for the Annex distance kernels.
//!
//! The extension module is **optional**: `annex.kernel` imports it if present
//! and falls back to NumPy otherwise, so the engine returns the same bits either
//! way and a pure-Python install keeps working. Every function here is a thin
//! marshalling layer - the arithmetic lives in [`core`], which is tested with
//! no Python in the loop.

pub mod core;
pub mod graph;
pub mod simd;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

use numpy::{Element, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;

use crate::core::{
    canon_gather as canon_gather_rows, fast_gather as fast_gather_rows,
    fast_scan as fast_scan_rows, row_norms as row_norms_of, top_k, KernelError, Metric,
};
use crate::graph::{Allow, BatchPlan, Graph, GraphError};
use crate::simd::{available_isas, selected_isa, Isa};

/// `(indices, values)` as returned by [`select`].
type Selection<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f32>>);

fn metric_from(tag: u8) -> PyResult<Metric> {
    Metric::from_tag(tag).ok_or_else(|| PyValueError::new_err(format!("unknown metric tag {tag}")))
}

fn map_err(err: KernelError) -> PyErr {
    match err {
        KernelError::KeyOutOfBounds { .. } => PyIndexError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn contiguous<'a, T: Element>(array: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    array.as_slice().map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

fn matrix<'a>(data: &'a PyReadonlyArray2<'_, f32>) -> PyResult<(&'a [f32], usize)> {
    let slice = data.as_slice().map_err(|_| {
        PyValueError::new_err("data must be C-contiguous; call numpy.ascontiguousarray")
    })?;
    Ok((slice, data.shape()[1]))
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
/// One lock guards the graph. A thread that finds it taken waits with the GIL released, so a search
/// that calls back into Python (an `allow` callable) cannot deadlock a writer on another thread.
#[pyclass(name = "HnswGraph", module = "annex_kernel")]
struct PyGraph {
    inner: Mutex<Graph>,
    /// Writers waiting for the lock. New searches stand aside while it is above zero, so a writer is never starved by readers.
    writers: AtomicUsize,
}

impl PyGraph {
    /// The lock, for a reader (a search or an accessor). While a writer is waiting, a reader waits too, so a stream of
    /// searches cannot keep a writer out (a polling lock did: a write waited minutes behind a tight loop of searches).
    fn lock(&self, py: Python<'_>) -> MutexGuard<'_, Graph> {
        while self.writers.load(Ordering::Acquire) > 0 {
            py.detach(std::thread::yield_now);
        }
        self.acquire(py)
    }

    /// The lock, for a writer (`add`, `add_batch`, `remove`, `purge`): it says it is waiting, and takes its turn as soon as
    /// the searches already inside have finished.
    fn lock_write(&self, py: Python<'_>) -> MutexGuard<'_, Graph> {
        self.writers.fetch_add(1, Ordering::AcqRel);
        let guard = self.acquire(py);
        self.writers.fetch_sub(1, Ordering::AcqRel);
        guard
    }

    /// Take the lock, waiting with the GIL released (the holder may be a search that calls back into Python and needs it).
    fn acquire(&self, py: Python<'_>) -> MutexGuard<'_, Graph> {
        loop {
            match self.inner.try_lock() {
                Ok(guard) => return guard,
                Err(TryLockError::Poisoned(p)) => return p.into_inner(),
                // sleep until it is free (the guard is dropped inside the closure), then try again
                Err(TryLockError::WouldBlock) => py.detach(|| drop(self.inner.lock())),
            }
        }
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
            inner: Mutex::new(Graph::new(dim, metric, m, m_max0, ef_construction)),
            writers: AtomicUsize::new(0),
        })
    }

    /// Insert `key` (its row of `data` already written) at `level`; an existing key is unlinked first.
    fn add(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        key: u32,
        level: usize,
    ) -> PyResult<()> {
        let (rows, cols) = matrix(&data)?;
        let mut g = self.lock_write(py);
        if cols != g.dim() {
            return Err(PyValueError::new_err("the matrix has the wrong number of columns"));
        }
        let g = &mut *g;
        py.detach(|| g.add(rows, key, level)).map_err(graph_err)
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
        let mut g = self.lock_write(py);
        if cols != g.dim() {
            return Err(PyValueError::new_err("the matrix has the wrong number of columns"));
        }
        let g = &mut *g;
        let plan = BatchPlan { share, max: max_batch };
        py.detach(|| g.add_batch(rows, keys, &levels, threads, plan)).map_err(graph_err)
    }

    /// Flag `key` deleted: it stays in the graph for navigation and is never returned.
    fn remove(&self, py: Python<'_>, key: u32) -> PyResult<()> {
        self.lock_write(py).remove(key).map_err(graph_err)
    }

    /// Remove `key` and reconnect what pointed at it. Call before the vector is wiped.
    fn purge(&self, py: Python<'_>, data: PyReadonlyArray2<'_, f32>, key: u32) -> PyResult<()> {
        let (rows, _) = matrix(&data)?;
        let mut g = self.lock_write(py);
        let g = &mut *g;
        py.detach(|| g.purge(rows, key)).map_err(graph_err)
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
        let mut g = self.lock(py);
        if cols != g.dim() {
            return Err(PyValueError::new_err("the matrix has the wrong number of columns"));
        }
        let g = &mut *g;
        if let Some(callback) = allow {
            // arbitrary predicate: run with the GIL, call it for each candidate that could be returned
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
            let found = g.search(rows, q, k, ef, &mut Allow::Callback(&mut call), acorn);
            if let Some(e) = failure {
                return Err(e);
            }
            return found.map_err(graph_err);
        }
        match mask {
            Some(m) => {
                let m = contiguous(&m, "mask")?;
                py.detach(|| g.search(rows, q, k, ef, &mut Allow::Mask(m), acorn))
            }
            None => py.detach(|| g.search(rows, q, k, ef, &mut Allow::All, acorn)),
        }
        .map_err(graph_err)
    }

    /// The neighbours of `key` on `level`.
    fn neighbors(&self, py: Python<'_>, key: u32, level: usize) -> Vec<u32> {
        self.lock(py).neighbors(key, level)
    }

    /// The top level of `key`; `KeyError` if it has no node.
    fn level_of(&self, py: Python<'_>, key: u32) -> PyResult<usize> {
        self.lock(py).level_of(key).map_err(graph_err)
    }

    fn contains(&self, py: Python<'_>, key: u32) -> bool {
        self.lock(py).contains(key)
    }

    #[getter]
    fn entry_point(&self, py: Python<'_>) -> Option<u32> {
        self.lock(py).entry_point()
    }

    #[getter]
    fn max_level(&self, py: Python<'_>) -> i32 {
        self.lock(py).max_level()
    }

    /// Live nodes minus deleted ones.
    #[getter]
    fn size(&self, py: Python<'_>) -> usize {
        self.lock(py).size()
    }

    /// Nodes in the graph, deleted ones included.
    #[getter]
    fn nodes(&self, py: Python<'_>) -> usize {
        self.lock(py).nodes()
    }

    #[getter]
    fn deleted(&self, py: Python<'_>) -> usize {
        self.lock(py).deleted_count()
    }

    #[getter]
    fn distance_calls(&self, py: Python<'_>) -> u64 {
        self.lock(py).distance_calls()
    }

    /// `(sum of the degrees on level 0, nodes on level 0)`.
    fn degree_sum_l0(&self, py: Python<'_>) -> (u64, usize) {
        self.lock(py).degree_sum_l0()
    }
}

/// Native kernels for Annex. Importing this module is optional - see
/// `annex.kernel`, which falls back to NumPy when it is not installed.
#[pymodule]
fn annex_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyGraph>()?;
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
