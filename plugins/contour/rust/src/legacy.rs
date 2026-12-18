//! Compatibility kernels retained for the private processing._core API.
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};
mod candidates;
mod metrics;
mod responses;
fn size(v: &Bound<'_, PyAny>) -> PyResult<usize> {
    v.getattr("size")?.extract()
}
fn hw(v: &Bound<'_, PyAny>) -> PyResult<(i64, i64)> {
    let shape = v.getattr("shape")?;
    Ok((shape.get_item(0)?.extract()?, shape.get_item(1)?.extract()?))
}
fn u8image<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.utils")?
        .getattr("ensure_uint8")?
        .call1((v,))
}
fn roi<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    x: i64,
    y: i64,
    r: i64,
    b: i64,
) -> PyResult<Bound<'py, PyAny>> {
    v.get_item((
        PySlice::new(py, y as isize, b as isize, 1),
        PySlice::new(py, x as isize, r as isize, 1),
    ))
}
fn candidate<'py>(py: Python<'py>, kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.application.use_cases.processing._core_parts.build_via_vectorization_mask")?
        .getattr("_ViaCandidate")?
        .call((), Some(kwargs))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    responses::register(m)?;
    metrics::register(m)?;
    candidates::register(m)?;
    Ok(())
}
