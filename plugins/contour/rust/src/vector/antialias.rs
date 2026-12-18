use super::Point;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use std::collections::HashSet;

#[pyfunction]
pub fn vector_antialias_grade(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<i64> {
    let grade = match py.import("builtins")?.getattr("int")?.call1((value,)) {
        Ok(v) => v,
        Err(e)
            if e.is_instance_of::<pyo3::exceptions::PyTypeError>(py)
                || e.is_instance_of::<pyo3::exceptions::PyValueError>(py) =>
        {
            return Ok(1)
        }
        Err(e) => return Err(e),
    };
    if grade.lt(1)? {
        Ok(1)
    } else if grade.gt(5)? {
        Ok(5)
    } else {
        grade.extract()
    }
}
#[pyfunction]
pub fn vector_exact_dedupe(mut points: Vec<Point>) -> Vec<Point> {
    points.dedup();
    if points.len() >= 2 && points.first() == points.last() {
        points.pop();
    }
    points
}
#[pyfunction]
pub fn vector_simplify_closed(
    py: Python<'_>,
    points: Vec<Point>,
    epsilon: f64,
) -> PyResult<Vec<Point>> {
    let points = vector_exact_dedupe(points);
    if points.len() < 3 || epsilon <= 0. {
        return Ok(points);
    }
    let np = py.import("numpy")?;
    let array = np
        .getattr("asarray")?
        .call1((&points, np.getattr("float32")?))?
        .call_method1("reshape", (-1, 1, 2))?;
    let simplified = py
        .import("cv2")?
        .getattr("approxPolyDP")?
        .call1((array, epsilon, true))?;
    let simplified = vector_exact_dedupe(super::contour_points(py, &simplified)?);
    Ok(if simplified.len() >= 3 {
        simplified
    } else {
        points
    })
}
#[pyfunction]
pub fn vector_point_signature(py: Python<'_>, points: Vec<Point>) -> PyResult<Py<PyAny>> {
    let round = py.import("builtins")?.getattr("round")?;
    let mut out = Vec::new();
    for (x, y) in points {
        out.push((round.call1((x, 6))?, round.call1((y, 6))?));
    }
    Ok(PyTuple::new(py, out)?.into_any().unbind())
}
#[pyfunction]
pub fn vector_antialias_signature(
    py: Python<'_>,
    polygon: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    Ok((
        polygon.getattr("id")?,
        polygon.getattr("is_hole")?.is_truthy()?,
        polygon.getattr("parent_id")?,
        polygon.getattr("category")?.str()?,
        polygon.getattr("shape_hint")?.str()?,
        vector_point_signature(py, polygon.getattr("points")?.extract()?)?.into_bound(py),
    )
        .into_pyobject(py)?
        .into_any()
        .unbind())
}
#[pyfunction]
pub fn vector_antialias_polygon(
    py: Python<'_>,
    polygon: &Bound<'_, PyAny>,
    grade: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if polygon.getattr("shape_hint")?.eq("box")?
        || polygon.getattr("category")?.eq("via")?
        || polygon.getattr("points")?.len()? < 3
    {
        return Ok(polygon.call_method0("clone")?.unbind());
    }
    let epsilon = vector_antialias_grade(py, grade)? as f64;
    let points = vector_simplify_closed(py, polygon.getattr("points")?.extract()?, epsilon)?;
    let clone = polygon.call_method0("clone")?;
    clone.setattr("points", super::finalize::integer_points(py, points)?)?;
    super::postprocess::pp_refresh(&clone)?;
    Ok(clone.unbind())
}
#[pyfunction]
pub fn vector_antialias_ids(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    only: &Bound<'_, PyAny>,
) -> PyResult<Option<HashSet<i64>>> {
    if only.is_none() {
        return Ok(None);
    }
    let int = py.import("builtins")?.getattr("int")?;
    let mut ids = HashSet::new();
    for value in only.try_iter()? {
        ids.insert(int.call1((value?,))?.extract::<i64>()?);
    }
    for p in polygons.try_iter()? {
        let p = p?;
        let parent = p.getattr("parent_id")?;
        if p.getattr("is_hole")?.is_truthy()?
            && !parent.is_none()
            && ids.contains(&int.call1((parent,))?.extract::<i64>()?)
        {
            ids.insert(int.call1((p.getattr("id")?,))?.extract()?);
        }
    }
    Ok(Some(ids))
}
#[pyfunction]
pub fn vector_antialias_polygons(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    grade: &Bound<'_, PyAny>,
    only: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, bool)> {
    let targets = vector_antialias_ids(py, polygons, only)?;
    let output = PyList::empty(py);
    let mut before = Vec::new();
    let mut after = Vec::new();
    for p in polygons.try_iter()? {
        let p = p?;
        let id = p.getattr("id")?.extract::<i64>()?;
        let processed = if targets.as_ref().is_some_and(|s| !s.contains(&id)) {
            p.call_method0("clone")?
        } else {
            vector_antialias_polygon(py, &p, grade)?.into_bound(py)
        };
        before.push(vector_antialias_signature(py, &p)?.into_bound(py));
        after.push(vector_antialias_signature(py, &processed)?.into_bound(py));
        output.append(processed)?;
    }
    let sorted = py.import("builtins")?.getattr("sorted")?;
    let before = sorted.call1((before,))?;
    let after = sorted.call1((after,))?;
    Ok((output.into_any().unbind(), !before.eq(after)?))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_antialias_grade, m)?)?;
    m.add_function(wrap_pyfunction!(vector_exact_dedupe, m)?)?;
    m.add_function(wrap_pyfunction!(vector_simplify_closed, m)?)?;
    m.add_function(wrap_pyfunction!(vector_point_signature, m)?)?;
    m.add_function(wrap_pyfunction!(vector_antialias_signature, m)?)?;
    m.add_function(wrap_pyfunction!(vector_antialias_polygon, m)?)?;
    m.add_function(wrap_pyfunction!(vector_antialias_ids, m)?)?;
    m.add_function(wrap_pyfunction!(vector_antialias_polygons, m)?)?;
    Ok(())
}
