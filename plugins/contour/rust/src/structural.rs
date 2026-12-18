mod competition;
mod consolidation;
mod endpoints;
mod features;
mod helpers;
mod markers;
mod orchestration;
mod run;
mod wide;
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyByteArray, PyDict},
};
use std::collections::HashMap;
fn cast<'py>(
    np: &Bound<'py, PyModule>,
    a: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    a.call_method1("astype", (np.getattr(name)?,))
}
fn zeros<'py>(py: Python<'py>, a: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr(name)?)?;
    np.call_method("zeros_like", (a,), Some(&kw))
}
fn i32_array<'py>(
    py: Python<'py>,
    values: &[i32],
    shape: Option<(usize, usize)>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let a = np.call_method1(
        "frombuffer",
        (PyByteArray::new(py, &bytes), np.getattr("int32")?),
    )?;
    if let Some(shape) = shape {
        a.call_method1("reshape", (shape,))
    } else {
        Ok(a)
    }
}
#[pyfunction]
fn structural_map<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    op: &str,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let f = cast(&np, values, "float32")?;
    match op {
        "unit_range" => {
            if values.getattr("size")?.extract::<usize>()? == 0 {
                return Ok(f);
            }
            let q = np.call_method1("percentile", (values, (1., 99.5)))?;
            let low = q.get_item(0)?;
            let high = q.get_item(1)?;
            let span = np
                .call_method1("subtract", (&high, &low))?
                .extract::<f64>()?;
            if span <= 1e-6 {
                return zeros(py, values, "float32");
            }
            let lo = low.extract::<f64>()?;
            np.call_method1(
                "clip",
                (
                    np.call_method1("divide", (np.call_method1("subtract", (f, lo))?, span))?,
                    0.,
                    1.,
                ),
            )
        }
        "normalized" => {
            let percentile = p
                .get_item("percentile")?
                .map(|v| v.extract())
                .unwrap_or(Ok(99.))?;
            let scale = if f.getattr("size")?.extract::<usize>()? > 0 {
                np.call_method1("percentile", (&f, percentile))?
                    .extract::<f64>()?
            } else {
                0.
            };
            if scale <= 1e-6 {
                return zeros(py, &f, "float32");
            }
            cast(
                &np,
                &np.call_method1("clip", (np.call_method1("divide", (f, scale))?, 0., 1.))?,
                "float32",
            )
        }
        "terrain" => cast(
            &np,
            &np.call_method1(
                "clip",
                (np.call_method1("multiply", (values, 255.))?, 0., 255.),
            )?,
            "uint8",
        ),
        "float_u8" => cast(
            &np,
            &np.call_method1("clip", (np.call_method1("multiply", (f, 255.))?, 0., 255.))?,
            "uint8",
        ),
        "to_u8" => {
            if values.getattr("dtype")?.eq(np.getattr("uint8")?)? {
                return Ok(values.clone());
            }
            let unit = structural_map(py, &f, "unit_range", p)?;
            structural_map(py, &unit, "terrain", p)
        }
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "Unknown structural map operation",
        )),
    }
}
#[pyfunction]
fn structural_majority_labels<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    count: usize,
    regions: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let labels = np.call_method1("ascontiguousarray", (labels,))?;
    let regions = np.call_method1("ascontiguousarray", (regions,))?;
    let lb = PyBuffer::<i32>::get(&labels)?;
    let rb = PyBuffer::<i32>::get(&regions)?;
    let err = || pyo3::exceptions::PyValueError::new_err("Expected contiguous labels");
    let l = lb.as_slice(py).ok_or_else(err)?;
    let r = rb.as_slice(py).ok_or_else(err)?;
    if l.len() != r.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Label shapes must match",
        ));
    }
    let mut votes: HashMap<(usize, i32), usize> = HashMap::new();
    for (a, b) in l.iter().zip(r) {
        let a = a.get();
        let b = b.get();
        if a > 0 && a as usize <= count && b > 0 {
            *votes.entry((a as usize, b)).or_default() += 1;
        }
    }
    let mut out = vec![0i32; count + 1];
    let mut totals = vec![0usize; count + 1];
    for ((id, region), n) in votes {
        if n > totals[id] || (n == totals[id] && region < out[id]) {
            out[id] = region;
            totals[id] = n;
        }
    }
    i32_array(py, &out, None)
}
#[pyfunction]
fn structural_finalize_labels<'py>(
    py: Python<'py>,
    markers: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let markers = np.call_method1("ascontiguousarray", (markers,))?;
    let h = markers.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    let w = markers.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    if h < 2 || w < 2 {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "FOV restoration requires two rows and columns",
        ));
    }
    let buffer = PyBuffer::<i32>::get(&markers)?;
    let mut values = buffer.to_vec(py)?;
    for x in 0..w {
        if values[x] <= 0 {
            values[x] = values[w + x];
        }
    }
    for x in 0..w {
        let i = (h - 1) * w + x;
        if values[i] <= 0 {
            values[i] = values[(h - 2) * w + x];
        }
    }
    for y in 0..h {
        let i = y * w;
        if values[i] <= 0 {
            values[i] = values[i + 1];
        }
    }
    for y in 0..h {
        let i = y * w + w - 1;
        if values[i] <= 0 {
            values[i] = values[i - 1];
        }
    }
    let mut out: Vec<i32> = values
        .iter()
        .map(|&v| if v > 1 { v - 1 } else { 0 })
        .collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if values[i] >= 0 {
                continue;
            }
            for (dx, dy) in [
                (1isize, 0isize),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                let sx = x as isize - dx;
                let sy = y as isize - dy;
                if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                    let v = values[sy as usize * w + sx as usize];
                    if v > 1 {
                        out[i] = v - 1;
                        break;
                    }
                }
            }
        }
    }
    i32_array(py, &out, Some((h, w)))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    features::register(m)?;
    helpers::register(m)?;
    run::register(m)?;
    orchestration::register(m)?;
    competition::register(m)?;
    wide::register(m)?;
    endpoints::register(m)?;
    consolidation::register(m)?;
    markers::register(m)?;
    m.add_function(wrap_pyfunction!(structural_map, m)?)?;
    m.add_function(wrap_pyfunction!(structural_majority_labels, m)?)?;
    m.add_function(wrap_pyfunction!(structural_finalize_labels, m)?)?;
    Ok(())
}
