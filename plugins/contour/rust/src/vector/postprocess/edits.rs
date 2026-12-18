use super::merge::polygon_map;
use super::roots::pp_centroid;
use super::*;
pub(super) fn clones(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    list(
        py,
        objects(polygons)?
            .into_iter()
            .map(|p| p.call_method0("clone"))
            .collect::<PyResult<_>>()?,
    )
}
fn rounded(p: Point) -> PyResult<Point> {
    for v in [p.0, p.1] {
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
    Ok((p.0.round_ties_even(), p.1.round_ties_even()))
}
pub(super) fn duplicate_closure(points: &[Point], min_len: usize) -> bool {
    points.len() > min_len
        && (points[0].0 - points[points.len() - 1].0)
            .hypot(points[0].1 - points[points.len() - 1].1)
            < 1e-5
}
pub(super) fn first<'py>(
    polygons: &Bound<'py, PyAny>,
    pid: i64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for p in objects(polygons)? {
        if id(&p)? == pid {
            return Ok(Some(p));
        }
    }
    Ok(None)
}
#[pyfunction]
pub fn pp_invalidate(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let by_id = polygon_map(py, polygons)?;
    let mut current = Some(target.clone());
    let mut visited = HashSet::new();
    while let Some(p) = current {
        if !visited.insert(id(&p)?) {
            break;
        }
        p.setattr("cif_paint_ring", Vec::<Point>::new())?;
        current = if let Some(pid) = parent(&p)? {
            by_id.get_item(pid)?
        } else {
            None
        };
    }
    Ok(())
}
#[pyfunction]
pub fn pp_vertex_scoped(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    pid: i64,
    index: isize,
    point: Point,
) -> PyResult<(Py<PyAny>, bool)> {
    let Some(target) = first(polygons, pid)? else {
        return Ok((list(py, objects(polygons)?)?, false));
    };
    if index < 0 || index as usize >= target.getattr("points")?.len()? {
        return Ok((list(py, objects(polygons)?)?, false));
    }
    let clone = target.call_method0("clone")?;
    let mut points = clone.getattr("points")?.extract::<Vec<Point>>()?;
    let moved = rounded(point)?;
    let closed = duplicate_closure(&points, 2);
    let n = points.len();
    points[index as usize] = moved;
    if closed {
        if index == 0 {
            points[n - 1] = moved;
        } else if index as usize == n - 1 {
            points[0] = moved;
        }
    }
    clone.setattr("points", &points)?;
    if !crate::geometry::ring_vertex_move(points, index) {
        return Ok((list(py, objects(polygons)?)?, false));
    }
    let work = pp_replace(py, polygons, &clone)?.into_bound(py);
    pp_invalidate(py, &work, &clone)?;
    pp_refresh(&clone)?;
    Ok((work.unbind(), true))
}
#[pyfunction]
pub fn pp_vertex_clone(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    pid: i64,
    index: isize,
    point: Point,
) -> PyResult<Py<PyAny>> {
    let (work, moved) = pp_vertex_scoped(py, polygons, pid, index, point)?;
    if moved {
        Ok(work)
    } else {
        clones(py, polygons)
    }
}
#[pyfunction]
pub fn pp_vertex_delete(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    pid: i64,
    index: isize,
) -> PyResult<Py<PyAny>> {
    let work = clones(py, polygons)?.into_bound(py);
    let Some(target) = first(&work, pid)? else {
        return Ok(work.unbind());
    };
    let mut points = target.getattr("points")?.extract::<Vec<Point>>()?;
    if index < 0 || index as usize >= points.len() || points.len() <= 3 {
        return Ok(work.unbind());
    }
    points.remove(index as usize);
    target.setattr(
        "points",
        super::super::finalize::integer_points(py, points)?,
    )?;
    pp_invalidate(py, &work, &target)?;
    pp_refresh(&target)?;
    Ok(work.unbind())
}
#[pyfunction]
pub fn pp_edge_clone(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    pid: i64,
    index: isize,
    delta: Point,
) -> PyResult<Py<PyAny>> {
    let work = clones(py, polygons)?.into_bound(py);
    let by_id = polygon_map(py, &work)?;
    let Some(target) = by_id.get_item(pid)? else {
        return Ok(work.unbind());
    };
    let mut points = target.getattr("points")?.extract::<Vec<Point>>()?;
    let n = points.len();
    if index < 0 || index as usize >= n {
        return Ok(work.unbind());
    }
    let start = index as usize;
    let end = (start + 1) % n;
    let closed = duplicate_closure(&points, 2);
    points[start] = rounded((points[start].0 + delta.0, points[start].1 + delta.1))?;
    points[end] = rounded((points[end].0 + delta.0, points[end].1 + delta.1))?;
    if closed && (start == 0 || end == 0 || start == n - 1 || end == n - 1) {
        points[n - 1] = points[0];
    }
    target.setattr("points", &points)?;
    if !crate::geometry::ring_edge_move(points, index) {
        return clones(py, polygons);
    }
    pp_invalidate(py, &work, &target)?;
    pp_refresh(&target)?;
    Ok(work.unbind())
}
#[pyfunction]
pub fn pp_points_clone(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    pid: i64,
    points: Vec<Point>,
) -> PyResult<Py<PyAny>> {
    let work = clones(py, polygons)?.into_bound(py);
    let by_id = polygon_map(py, &work)?;
    let Some(target) = by_id.get_item(pid)? else {
        return Ok(work.unbind());
    };
    let points = super::super::finalize::integer_points(py, points)?;
    target.setattr("points", &points)?;
    if !super::super::finalize::valid(py, &points)? {
        return clones(py, polygons);
    }
    pp_invalidate(py, &work, &target)?;
    pp_refresh(&target)?;
    Ok(work.unbind())
}
#[pyfunction]
pub fn pp_focus(
    py: Python<'_>,
    before: &Bound<'_, PyAny>,
    hint: i64,
    after: &Bound<'_, PyAny>,
) -> PyResult<Option<i64>> {
    let by_id = polygon_map(py, before)?;
    let fallback = if after.len()? > 0 {
        Some(id(&after.get_item(0)?)?)
    } else {
        None
    };
    let Some(selected) = by_id.get_item(hint)? else {
        return Ok(fallback);
    };
    if polygon_map(py, after)?.contains(hint)? {
        return Ok(Some(hint));
    }
    let c = pp_centroid(selected.getattr("points")?.extract()?);
    let mut best = None;
    let mut area = f64::INFINITY;
    for p in objects(after)? {
        if !hole(&p)? && pp_contains(py, &p, c)? {
            let a = p.getattr("area")?.extract::<f64>()?.abs();
            if best.is_none() || a < area {
                area = a;
                best = Some(id(&p)?);
            }
        }
    }
    Ok(best.or(fallback))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_invalidate, m)?)?;
    m.add_function(wrap_pyfunction!(pp_vertex_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_vertex_clone, m)?)?;
    m.add_function(wrap_pyfunction!(pp_vertex_delete, m)?)?;
    m.add_function(wrap_pyfunction!(pp_edge_clone, m)?)?;
    m.add_function(wrap_pyfunction!(pp_points_clone, m)?)?;
    m.add_function(wrap_pyfunction!(pp_focus, m)?)?;
    Ok(())
}
