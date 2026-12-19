//! Domain coordinates use ties-to-even, except an already integral list is truncated.
use pyo3::{
    prelude::*,
    types::{PyFloat, PyInt, PyList, PyTuple},
};

type Value<'py> = Bound<'py, PyAny>;
type Pair<'py> = (Value<'py>, Value<'py>);

fn pair<'py>(point: Value<'py>) -> PyResult<Pair<'py>> {
    if point.is_instance_of::<PyTuple>() {
        return point.extract();
    }
    if let Ok(list) = point.cast::<PyList>() {
        if list.len() == 2 {
            return Ok((list.get_item(0)?, list.get_item(1)?));
        }
    }
    let [x, y] = point.extract::<[Value<'py>; 2]>()?;
    Ok((x, y))
}

fn integral(c: &Value<'_>) -> PyResult<bool> {
    if c.is_instance_of::<PyInt>() {
        return Ok(true);
    }
    if !c.is_instance_of::<PyFloat>() {
        return Ok(false);
    }
    let v = c.extract::<f64>()?;
    Ok((v - v.round_ties_even()).abs() < 1e-9)
}

fn convert<'py>(c: &Value<'py>, truncate: bool) -> PyResult<Value<'py>> {
    let py = c.py();
    if truncate && c.is_exact_instance_of::<PyInt>() {
        return Ok(c.clone());
    }
    if truncate && c.is_instance_of::<PyInt>() {
        return py.get_type::<PyInt>().call1((c,));
    }
    let v = if c.is_instance_of::<PyFloat>() || c.is_instance_of::<PyInt>() {
        c.extract::<f64>()?
    } else {
        py.get_type::<PyFloat>().call1((c,))?.extract::<f64>()?
    };
    let value = if truncate {
        v.trunc()
    } else {
        v.round_ties_even()
    };
    if (i64::MIN as f64..-(i64::MIN as f64)).contains(&value) {
        Ok((value as i64).into_pyobject(py)?.into_any())
    } else {
        // Preserve arbitrary precision and Python's exceptions for infinity and NaN.
        py.get_type::<PyInt>().call1((value,))
    }
}

#[pyfunction]
fn integer_coord<'py>(value: &Value<'py>) -> PyResult<Value<'py>> {
    convert(value, false)
}

fn normalize((x, y): Pair<'_>, truncate: bool) -> PyResult<Pair<'_>> {
    if !truncate && x.is_instance_of::<PyInt>() && y.is_instance_of::<PyInt>() {
        return Ok((x, y));
    }
    Ok((convert(&x, truncate)?, convert(&y, truncate)?))
}

#[pyfunction]
fn integer_point(point: Value<'_>) -> PyResult<Pair<'_>> {
    normalize(pair(point)?, false)
}

#[pyfunction]
pub(crate) fn integer_points<'py>(
    py: Python<'py>,
    points: &Value<'py>,
) -> PyResult<Bound<'py, PyList>> {
    let mut pairs = Vec::new();
    let mut truncate = true;
    for point in points.try_iter()? {
        let p = pair(point?)?;
        truncate = truncate && integral(&p.0)? && integral(&p.1)?;
        pairs.push(p);
    }
    let out = PyList::empty(py);
    for p in pairs {
        out.append(normalize(p, truncate)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn json_points<'py>(py: Python<'py>, points: &Value<'py>) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for point in points.try_iter()? {
        let (x, y) = pair(point?)?;
        out.append(PyList::new(py, [integer_coord(&x)?, integer_coord(&y)?])?)?;
    }
    Ok(out)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(integer_points, m)?)?;
    m.add_function(wrap_pyfunction!(integer_point, m)?)?;
    m.add_function(wrap_pyfunction!(integer_coord, m)?)?;
    m.add_function(wrap_pyfunction!(json_points, m)?)?;
    Ok(())
}

use super::Point;
pub(crate) fn normalize_ring(mut points: Vec<Point>) -> PyResult<Vec<Point>> {
    for &(x, y) in &points {
        for v in [x, y] {
            if v.is_nan() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "cannot convert float NaN to integer",
                ));
            }
            if v.is_infinite() {
                return Err(pyo3::exceptions::PyOverflowError::new_err(
                    "cannot convert float infinity to integer",
                ));
            }
        }
    }
    let all_integer = points.iter().all(|&(x, y)| {
        [x, y]
            .into_iter()
            .all(|v| (v - v.round_ties_even()).abs() < 1e-9)
    });
    for p in &mut points {
        p.0 = if all_integer {
            p.0.trunc()
        } else {
            p.0.round_ties_even()
        };
        p.1 = if all_integer {
            p.1.trunc()
        } else {
            p.1.round_ties_even()
        };
    }
    Ok(points)
}

/// Write directly to a NumPy allocation instead of allocating a Python
/// tuple and two scalar objects per vertex and letting NumPy parse them.
pub(crate) fn point_array<'py, T: pyo3::buffer::Element + Copy>(
    py: Python<'py>,
    points: &[Point],
    dtype: &str,
    cast: impl Fn(f64) -> T,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::{buffer::PyBuffer, exceptions::PyValueError};
    let np = py.import("numpy")?;
    let out = np.call_method1("empty", ((points.len(), 2), np.getattr(dtype)?))?;
    let buffer = PyBuffer::<T>::get(&out)?;
    let data = buffer
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected writable coordinate array"))?;
    if data.len() != points.len() * 2 {
        return Err(PyValueError::new_err("Coordinate array size mismatch"));
    }
    for (row, &(x, y)) in data.chunks_exact(2).zip(points) {
        row[0].set(cast(x));
        row[1].set(cast(y));
    }
    Ok(out)
}
