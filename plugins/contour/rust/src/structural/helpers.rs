use super::cast;
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
#[pyfunction]
fn structural_rim_walls<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let rim = features.getattr("rim_response")?;
    let limit = np
        .call_method1("percentile", (&rim, 85.))?
        .extract::<f64>()?
        .max(1e-4);
    let walls = cast(
        &np,
        &np.call_method1(
            "where",
            (np.call_method1("greater_equal", (rim, limit))?, 255, 0),
        )?,
        "uint8",
    )?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    cv.call_method1(
        "dilate",
        (walls, np.call_method("ones", ((5, 5),), Some(&kw))?),
    )
}
#[pyfunction]
fn structural_label_mean<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    count: usize,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("minlength", count)?;
    kw.set_item(
        "weights",
        cast(&np, values, "float64")?.call_method0("ravel")?,
    )?;
    let flat = labels.call_method0("ravel")?;
    let sums = np.call_method("bincount", (&flat,), Some(&kw))?;
    kw.del_item("weights")?;
    let counts = cast(
        &np,
        &np.call_method("bincount", (flat,), Some(&kw))?,
        "float64",
    )?;
    np.call_method1("divide", (sums, np.call_method1("maximum", (counts, 1.))?))
}
#[pyfunction]
fn structural_rim_contact<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    count: usize,
    walls: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let dilated = cv.call_method1(
        "dilate",
        (walls, np.call_method("ones", ((3, 3),), Some(&kw))?),
    )?;
    let kw = PyDict::new(py);
    kw.set_item("minlength", count)?;
    kw.set_item(
        "weights",
        cast(
            &np,
            &np.call_method1("greater", (dilated, 0))?
                .call_method0("ravel")?,
            "float64",
        )?,
    )?;
    np.call_method("bincount", (labels.call_method0("ravel")?,), Some(&kw))
}
#[pyfunction]
fn structural_spatial_buckets<'py>(
    py: Python<'py>,
    endpoints: &Bound<'py, PyAny>,
    cell: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if cell == 0. {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "float floor division by zero",
        ));
    }
    let out = PyDict::new(py);
    for (i, e) in endpoints.try_iter()?.enumerate() {
        let e = e?;
        let key = (
            (e.getattr("col")?.extract::<f64>()? / cell).floor() as i64,
            (e.getattr("row")?.extract::<f64>()? / cell).floor() as i64,
        );
        if let Some(list) = out.get_item(key)? {
            list.call_method1("append", (i,))?;
        } else {
            out.set_item(key, vec![i])?;
        }
    }
    Ok(out)
}
#[pyfunction]
fn structural_bucket_neighbors<'py>(
    py: Python<'py>,
    buckets: &Bound<'py, PyDict>,
    col: i64,
    row: i64,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut found = Vec::<usize>::new();
    for dy in -1..=1 {
        for dx in -1..=1 {
            if let Some(indices) = buckets.get_item((col + dx, row + dy))? {
                found.extend(indices.extract::<Vec<usize>>()?);
            }
        }
    }
    PyTuple::new(py, found)
}
#[pyfunction]
fn structural_acute_angle(first: f64, second: f64) -> f64 {
    ((first - second + std::f64::consts::PI * 0.5).rem_euclid(std::f64::consts::PI)
        - std::f64::consts::PI * 0.5)
        .abs()
}
#[pyfunction]
fn structural_boundary_veto(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    veto: f64,
    edge: f64,
    aware: bool,
) -> PyResult<bool> {
    if !aware {
        return Ok(edge >= veto);
    }
    let bands = py.import("contour.vision.metal_recovery.conductor_bands")?;
    let evidence = bands.call_method1("evidence_from_consolidation", (e,))?;
    let kw = PyDict::new(py);
    kw.set_item("edge_veto", veto)?;
    bands
        .call_method(
            "corridor_has_transverse_separator",
            (
                evidence,
                source.getattr("row")?,
                source.getattr("col")?,
                target.getattr("row")?,
                target.getattr("col")?,
            ),
            Some(&kw),
        )?
        .is_truthy()
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_rim_walls, m)?)?;
    m.add_function(wrap_pyfunction!(structural_label_mean, m)?)?;
    m.add_function(wrap_pyfunction!(structural_rim_contact, m)?)?;
    m.add_function(wrap_pyfunction!(structural_spatial_buckets, m)?)?;
    m.add_function(wrap_pyfunction!(structural_bucket_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(structural_acute_angle, m)?)?;
    m.add_function(wrap_pyfunction!(structural_boundary_veto, m)?)?;
    Ok(())
}
