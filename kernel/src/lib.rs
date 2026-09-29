//! Python bindings for the Annex distance kernels.
//!
//! The extension module is **optional**: `annex.kernel` imports it if present
//! and falls back to NumPy otherwise, so the engine behaves identically either
//! way and a pure-Python install keeps working. Every function here is a thin
//! marshalling layer - the arithmetic lives in [`core`], which is tested with
//! no Python in the loop.

pub mod core;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::core::{gather_distances, scan_distances, top_k, KernelError, Metric};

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

/// Distances from `query` to the rows of `data` named by `keys`.
#[pyfunction]
#[pyo3(signature = (data, keys, query, metric))]
fn gather<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    keys: PyReadonlyArray1<'py, u32>,
    query: PyReadonlyArray1<'py, f32>,
    metric: u8,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let metric = metric_from(metric)?;
    let dim = data.shape()[1];
    let matrix = data.as_slice().map_err(|_| {
        PyValueError::new_err("data must be C-contiguous; call numpy.ascontiguousarray")
    })?;
    let keys = keys.as_slice().map_err(|_| PyValueError::new_err("keys must be C-contiguous"))?;
    let query =
        query.as_slice().map_err(|_| PyValueError::new_err("query must be C-contiguous"))?;
    let mut out = vec![0.0f32; keys.len()];
    py.allow_threads(|| gather_distances(matrix, dim, keys, query, metric, &mut out))
        .map_err(map_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Distances from `query` to every row of `data`.
#[pyfunction]
#[pyo3(signature = (data, query, metric))]
fn scan<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    query: PyReadonlyArray1<'py, f32>,
    metric: u8,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let metric = metric_from(metric)?;
    let rows = data.shape()[0];
    let dim = data.shape()[1];
    let matrix = data.as_slice().map_err(|_| PyValueError::new_err("data must be C-contiguous"))?;
    let query =
        query.as_slice().map_err(|_| PyValueError::new_err("query must be C-contiguous"))?;
    let mut out = vec![0.0f32; rows];
    py.allow_threads(|| scan_distances(matrix, dim, query, metric, &mut out)).map_err(map_err)?;
    Ok(PyArray1::from_vec(py, out))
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
    m.add_function(wrap_pyfunction!(gather, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(select, m)?)?;
    Ok(())
}
