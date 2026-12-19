use super::{Bbox, Point};
use crate::vector::clipboard::clipboard_distance;
use pyo3::{
    prelude::*,
    types::{PyDict, PyFloat, PyInt, PyList, PyTuple},
};
type Hit = Option<(i64, usize)>;
#[pyfunction]
fn editor_bbox_near(bbox: Bbox, target: Point, padding: f64) -> bool {
    let (x, y, w, h) = bbox;
    let pad = padding.max(0.);
    x - pad <= target.0 && target.0 <= x + w + pad && y - pad <= target.1 && target.1 <= y + h + pad
}
enum EdgePolicy {
    ExcludeVertices(f64),
    Nearest,
    IncludeDegenerate,
}
fn edge_search(
    polygons: &Bound<'_, PyDict>,
    ids: Vec<i64>,
    target: Point,
    limit: f64,
    policy: EdgePolicy,
) -> PyResult<Hit> {
    let mut best = limit;
    let mut hit = None;
    for id in ids {
        let Some(p) = polygons.get_item(id)? else {
            continue;
        };
        if !editor_bbox_near(p.getattr("bbox")?.extract()?, target, limit) {
            continue;
        }
        let points = p.getattr("points")?.extract::<Vec<Point>>()?;
        if points.len() < 2 {
            continue;
        }
        for (i, &a) in points.iter().enumerate() {
            let b = points[(i + 1) % points.len()];
            if !matches!(policy, EdgePolicy::IncludeDegenerate)
                && (a.0 - b.0).hypot(a.1 - b.1) < 1e-6
            {
                continue;
            }
            let distance = clipboard_distance(target, a, b);
            if let EdgePolicy::ExcludeVertices(vertex) = policy {
                if distance > limit
                    || (target.0 - a.0).hypot(target.1 - a.1) <= vertex
                    || (target.0 - b.0).hypot(target.1 - b.1) <= vertex
                {
                    continue;
                }
            }
            if distance < best {
                best = distance;
                hit = Some((id, i));
            }
        }
    }
    Ok(hit)
}
#[pyfunction]
fn editor_edge_at(
    polygons: &Bound<'_, PyDict>,
    ids: Vec<i64>,
    target: Point,
    tolerance: f64,
    vertex_tolerance: f64,
) -> PyResult<Hit> {
    edge_search(
        polygons,
        ids,
        target,
        tolerance,
        EdgePolicy::ExcludeVertices(vertex_tolerance),
    )
}
#[pyfunction]
fn editor_nearest_edge(
    polygons: &Bound<'_, PyDict>,
    ids: Vec<i64>,
    target: Point,
    limit: Option<f64>,
) -> PyResult<Hit> {
    edge_search(
        polygons,
        ids,
        target,
        limit.unwrap_or(f64::INFINITY),
        EdgePolicy::Nearest,
    )
}
#[pyfunction]
fn editor_polygon_near_edge(
    polygons: &Bound<'_, PyDict>,
    target: Point,
    tolerance: f64,
) -> PyResult<Option<i64>> {
    Ok(edge_search(
        polygons,
        polygons.keys().extract()?,
        target,
        tolerance,
        EdgePolicy::IncludeDegenerate,
    )?
    .map(|h| h.0))
}
enum VertexPolicy {
    FirstWithin,
    Nearest,
}
fn vertex_search(
    polygons: &Bound<'_, PyDict>,
    ids: Vec<i64>,
    target: Point,
    limit: f64,
    policy: VertexPolicy,
) -> PyResult<Hit> {
    let mut best = limit;
    let mut hit = None;
    for id in ids {
        let Some(p) = polygons.get_item(id)? else {
            continue;
        };
        if !editor_bbox_near(p.getattr("bbox")?.extract()?, target, limit) {
            continue;
        }
        for (i, (x, y)) in p
            .getattr("points")?
            .extract::<Vec<Point>>()?
            .into_iter()
            .enumerate()
        {
            let d = (target.0 - x).hypot(target.1 - y);
            if matches!(policy, VertexPolicy::FirstWithin) && d <= limit {
                return Ok(Some((id, i)));
            }
            if matches!(policy, VertexPolicy::Nearest) && d < best {
                best = d;
                hit = Some((id, i));
            }
        }
    }
    Ok(hit)
}
#[pyfunction]
fn editor_vertex_at(
    polygons: &Bound<'_, PyDict>,
    ids: Vec<i64>,
    target: Point,
    tolerance: f64,
) -> PyResult<Hit> {
    vertex_search(polygons, ids, target, tolerance, VertexPolicy::FirstWithin)
}
#[pyfunction]
fn editor_nearest_vertex(
    polygons: &Bound<'_, PyDict>,
    ids: Vec<i64>,
    target: Point,
    limit: Option<f64>,
) -> PyResult<Hit> {
    vertex_search(
        polygons,
        ids,
        target,
        limit.unwrap_or(f64::INFINITY),
        VertexPolicy::Nearest,
    )
}
#[pyfunction]
fn editor_area_order(polygons: &Bound<'_, PyDict>, ids: Vec<i64>) -> PyResult<Vec<i64>> {
    let mut keyed = ids
        .into_iter()
        .map(|id| {
            Ok((
                id,
                polygons
                    .get_item(id)?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(id))?
                    .getattr("area")?
                    .extract::<f64>()?,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    keyed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    Ok(keyed.into_iter().map(|v| v.0).collect())
}
fn rounded_point<'py>(point: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let py = point.py();
    let a = point.get_item(0)?;
    let b = point.get_item(1)?;
    if a.is_instance_of::<PyInt>() && b.is_instance_of::<PyInt>() {
        return PyTuple::new(py, [a, b]);
    }
    let rounded = [a, b]
        .iter()
        .map(|v| PyFloat::new(py, v.extract::<f64>()?.round_ties_even()).call_method0("__int__"))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, rounded)
}
#[pyfunction]
fn editor_set_vertex<'py>(
    points: &Bound<'py, PyAny>,
    index: usize,
    point: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let py = points.py();
    let values = points.extract::<Vec<Point>>()?;
    let n = values.len();
    let out = PyList::new(py, points.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
    if index >= n {
        return Ok(out);
    }
    let closed =
        n > 2 && (values[0].0 - values[n - 1].0).hypot(values[0].1 - values[n - 1].1) < 1e-5;
    let p = rounded_point(point)?;
    out.set_item(index, &p)?;
    if closed {
        if index == 0 {
            out.set_item(n - 1, &p)?;
        } else if index == n - 1 {
            out.set_item(0, &p)?;
        }
    }
    Ok(out)
}
#[pyfunction]
fn editor_translate_edge<'py>(
    points: &Bound<'py, PyAny>,
    index: isize,
    delta: Point,
) -> PyResult<Bound<'py, PyList>> {
    let py = points.py();
    let n = points.len()?;
    if index < 0 || index as usize >= n {
        return PyList::new(py, points.try_iter()?.collect::<PyResult<Vec<_>>>()?);
    }
    let values = points.extract::<Vec<Point>>()?;
    let out = PyList::new(py, &values)?;
    let closed =
        n > 2 && (values[0].0 - values[n - 1].0).hypot(values[0].1 - values[n - 1].1) < 1e-5;
    let i = index as usize;
    let j = (i + 1) % n;
    for k in [i, j] {
        let p: Point = out.get_item(k)?.extract()?;
        let moved = PyTuple::new(py, [p.0 + delta.0, p.1 + delta.1])?;
        out.set_item(k, rounded_point(moved.as_any())?)?;
    }
    if closed && (i == 0 || j == 0 || i == n - 1 || j == n - 1) {
        out.set_item(n - 1, out.get_item(0)?)?;
    }
    super::integer_points(py, out.as_any())
}
#[pyfunction]
fn editor_insert_index(points: Vec<Point>, target: Point) -> usize {
    if points.len() < 2 {
        return points.len();
    }
    let mut best = f64::INFINITY;
    let mut index = 1;
    for (i, &a) in points.iter().enumerate() {
        let d = clipboard_distance(target, a, points[(i + 1) % points.len()]);
        if d < best {
            best = d;
            index = i + 1;
        }
    }
    index
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(editor_bbox_near, m)?)?;
    m.add_function(wrap_pyfunction!(editor_edge_at, m)?)?;
    m.add_function(wrap_pyfunction!(editor_nearest_edge, m)?)?;
    m.add_function(wrap_pyfunction!(editor_polygon_near_edge, m)?)?;
    m.add_function(wrap_pyfunction!(editor_vertex_at, m)?)?;
    m.add_function(wrap_pyfunction!(editor_nearest_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(editor_area_order, m)?)?;
    m.add_function(wrap_pyfunction!(editor_set_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(editor_translate_edge, m)?)?;
    m.add_function(wrap_pyfunction!(editor_insert_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(editor_insert_index, m)?)?;
    Ok(())
}
#[pyfunction]
fn editor_insert_vertex<'py>(
    points: &Bound<'py, PyAny>,
    index: isize,
    point: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::new(
        points.py(),
        points.try_iter()?.collect::<PyResult<Vec<_>>>()?,
    )?;
    out.insert(
        index.clamp(0, out.len() as isize) as usize,
        rounded_point(point)?,
    )?;
    Ok(out)
}
