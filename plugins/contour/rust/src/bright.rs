//! Classical bright-via detector, preserving OpenCV/NumPy primitive semantics.
use pyo3::buffer::{Element, PyBuffer};
use pyo3::prelude::*;
use pyo3::types::PySlice;
type Point = (f64, f64);
type Bbox = (i64, i64, i64, i64);
mod candidates;
mod filters;
mod numeric;
mod pipeline;
mod scoring;

fn number(o: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    o.getattr(name)?.extract()
}
fn gray<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.vision.io_normalize")?
        .getattr("to_gray_u8")?
        .call1((image,))
}
fn size(o: &Bound<'_, PyAny>) -> PyResult<usize> {
    o.getattr("size")?.extract()
}
fn hw(o: &Bound<'_, PyAny>) -> PyResult<(i64, i64)> {
    let shape = o.getattr("shape")?;
    Ok((shape.get_item(0)?.extract()?, shape.get_item(1)?.extract()?))
}
fn roi<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    x: i64,
    y: i64,
    right: i64,
    bottom: i64,
) -> PyResult<Bound<'py, PyAny>> {
    image.get_item((
        PySlice::new(py, y as isize, bottom as isize, 1),
        PySlice::new(py, x as isize, right as isize, 1),
    ))
}
fn array<'py, T: Element + Copy>(
    py: Python<'py>,
    values: &[T],
    shape: Vec<usize>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let result = np.getattr("empty")?.call1((shape, np.getattr(dtype)?))?;
    let buffer = PyBuffer::<T>::get(&result)?;
    let dest = buffer.as_mut_slice(py).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("Expected writable contiguous output")
    })?;
    if dest.len() != values.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Output size mismatch",
        ));
    }
    for (cell, &v) in dest.iter().zip(values) {
        cell.set(v);
    }
    Ok(result)
}
fn f32buffer(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<PyBuffer<f32>> {
    let np = py.import("numpy")?;
    PyBuffer::get(
        &np.getattr("ascontiguousarray")?
            .call1((data, np.getattr("float32")?))?,
    )
}
fn kind<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.vision.via.bright_tophat_dog_parts.bright_via_detection")?
        .getattr(name)
}
fn cancel(py: Python<'_>) -> PyResult<()> {
    py.import("contour.application.preview_cancellation")?
        .getattr("raise_if_preview_cancelled")?
        .call0()?;
    Ok(())
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    numeric::register(m)?;
    filters::register(m)?;
    candidates::register(m)?;
    scoring::register(m)?;
    pipeline::register(m)?;
    Ok(())
}
