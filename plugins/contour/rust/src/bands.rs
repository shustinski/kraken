//! Boundary-region and conductor-band numerical kernels.
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
mod grouping;
mod profiles;
mod regions;

fn scalar(o: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    o.getattr(name)?.extract()
}
fn buffer<T: Element>(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    dtype: &str,
) -> PyResult<PyBuffer<T>> {
    let np = py.import("numpy")?;
    PyBuffer::get(
        &np.getattr("ascontiguousarray")?
            .call1((values, np.getattr(dtype)?))?,
    )
}
fn output<'py, T: Element + Copy>(
    py: Python<'py>,
    values: &[T],
    shape: Vec<usize>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let array = np.getattr("empty")?.call1((shape, np.getattr(dtype)?))?;
    let buf = PyBuffer::<T>::get(&array)?;
    let dest = buf
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected writable contiguous output"))?;
    if dest.len() != values.len() {
        return Err(PyValueError::new_err("Output shape does not match values"));
    }
    for (dst, &src) in dest.iter().zip(values) {
        dst.set(src);
    }
    Ok(array)
}
fn floats(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let buf = buffer::<f32>(py, values, "float32")?;
    Ok(buf
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous values"))?
        .iter()
        .map(|v| v.get())
        .collect())
}
fn statistic(py: Python<'_>, name: &str, values: &[f32]) -> PyResult<f64> {
    let array = output(py, values, vec![values.len()], "float32")?;
    py.import("numpy")?
        .getattr(name)?
        .call1((array,))?
        .extract()
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    profiles::register(m)?;
    regions::register(m)?;
    grouping::register(m)?;
    Ok(())
}
