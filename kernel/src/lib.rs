//! Python bindings for the Annex distance kernels.
//!
//! The extension module is **optional**: `annex.kernel` imports it if present
//! and falls back to NumPy otherwise, so the engine returns the same bits either
//! way and a pure-Python install keeps working. Every function here is a thin
//! marshalling layer - the arithmetic lives in [`core`], which is tested with
//! no Python in the loop.

pub mod core;
pub mod simd;

use numpy::{Element, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::core::{
    canon_gather as canon_gather_rows, fast_gather as fast_gather_rows,
    fast_scan as fast_scan_rows, row_norms as row_norms_of, top_k, KernelError, Metric,
};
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
    py.allow_threads(|| fast_gather_rows(isa, rows, dim, keys, query, metric, &mut out))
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
    py.allow_threads(|| fast_scan_rows(isa, rows, dim, query, metric, &mut out))
        .map_err(map_err)?;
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
    py.allow_threads(|| canon_gather_rows(rows, dim, keys, query, metric, &mut out))
        .map_err(map_err)?;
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
    py.allow_threads(|| row_norms_of(rows, dim, &mut out)).map_err(map_err)?;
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
    let picked = py.allow_threads(|| top_k(values, k));
    let (idx, val): (Vec<u32>, Vec<f32>) = picked.into_iter().unzip();
    Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, val)))
}

/// Native kernels for Annex. Importing this module is optional - see
/// `annex.kernel`, which falls back to NumPy when it is not installed.
#[pymodule]
fn annex_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(fast_gather, m)?)?;
    m.add_function(wrap_pyfunction!(fast_scan, m)?)?;
    m.add_function(wrap_pyfunction!(canon_gather, m)?)?;
    m.add_function(wrap_pyfunction!(row_norms, m)?)?;
    m.add_function(wrap_pyfunction!(isa, m)?)?;
    m.add_function(wrap_pyfunction!(available_isa_names, m)?)?;
    m.add_function(wrap_pyfunction!(select, m)?)?;
    Ok(())
}
