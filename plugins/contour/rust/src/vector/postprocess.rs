//! Editor postprocessing; polygon records stay owned by the Python UI.
use super::{helpers::Bbox, Point};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet};
use std::collections::{HashMap, HashSet};
mod actions;
mod diagnostics;
mod edits;
mod filters;
pub(super) mod merge;
mod pipeline;
mod repair;
pub(super) mod roots;
mod spikes;

pub(super) fn id(p: &Bound<'_, PyAny>) -> PyResult<i64> {
    p.getattr("id")?.extract()
}
pub(super) fn parent(p: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    p.getattr("parent_id")?.extract()
}
pub(super) fn hole(p: &Bound<'_, PyAny>) -> PyResult<bool> {
    p.getattr("is_hole")?.is_truthy()
}
pub(super) fn objects<'py>(polygons: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    polygons.try_iter()?.collect()
}
pub(super) fn list<'py>(py: Python<'py>, items: Vec<Bound<'py, PyAny>>) -> PyResult<Py<PyAny>> {
    Ok(PyList::new(py, items)?.into_any().unbind())
}
#[pyfunction]
pub fn pp_via(p: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(p.getattr("category")?.str()?.to_str()? == "via"
        || p.getattr("shape_hint")?.str()?.to_str()? == "box")
}
#[pyfunction]
pub fn pp_finite(p: Point) -> bool {
    p.0.is_finite() && p.1.is_finite()
}
#[pyfunction]
pub fn pp_ring_ok(py: Python<'_>, points: Vec<Point>) -> PyResult<bool> {
    if points.len() < 3 {
        Ok(false)
    } else if points.len() > 192 {
        Ok(true)
    } else {
        super::finalize::valid(py, &points)
    }
}
#[pyfunction]
pub fn pp_usable(mut points: Vec<Point>) -> bool {
    if points.len() >= 3 && points.first() == points.last() {
        points.pop();
    }
    let mut coords: Vec<Point> = Vec::new();
    for p in points {
        if coords
            .last()
            .is_some_and(|q| (p.0 - q.0).hypot(p.1 - q.1) < 1e-9)
        {
            continue;
        }
        coords.push(p);
    }
    let distinct: HashSet<(u64, u64)> = coords
        .iter()
        .map(|&(x, y)| {
            (
                if x == 0. { 0 } else { x.to_bits() },
                if y == 0. { 0 } else { y.to_bits() },
            )
        })
        .collect();
    if distinct.len() < 3 {
        return false;
    }
    let mut area = 0.;
    for (i, &(x, y)) in coords.iter().enumerate() {
        let (u, v) = coords[(i + 1) % coords.len()];
        area += x * v - u * y;
    }
    (area.abs() * 0.5).partial_cmp(&1e-6) != Some(std::cmp::Ordering::Less)
        && (area.abs() * 0.5).partial_cmp(&1e-6) != Some(std::cmp::Ordering::Equal)
}
#[pyfunction]
pub fn pp_refresh(p: &Bound<'_, PyAny>) -> PyResult<()> {
    let (a, l, b) = crate::geometry::polygon_metrics(p.getattr("points")?.extract()?)?;
    p.setattr("area", a)?;
    p.setattr("perimeter", l)?;
    p.setattr("bbox", b)
}
#[pyfunction]
pub fn pp_contains(py: Python<'_>, p: &Bound<'_, PyAny>, point: Point) -> PyResult<bool> {
    crate::geometry::contains_polygon(py, p, point, None)
}
#[pyfunction]
pub fn pp_collapse_all(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let mut out = Vec::new();
    for p in objects(polygons)? {
        let q = p.call_method0("clone")?;
        let points = crate::geometry::ring_collapse(q.getattr("points")?.extract()?, true, 3);
        if points.len() >= 3 {
            q.setattr("points", points)?;
            pp_refresh(&q)?;
        }
        out.push(q);
    }
    list(py, out)
}
#[pyfunction]
pub fn pp_collapse_scoped(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    ids: &Bound<'_, PySet>,
) -> PyResult<(Py<PyAny>, HashSet<i64>)> {
    if ids.is_empty() {
        return Ok((polygons.clone().unbind(), HashSet::new()));
    }
    let mut work = objects(polygons)?;
    let mut index = HashMap::new();
    for (i, p) in work.iter().enumerate() {
        index.insert(id(p)?, i);
    }
    let mut changed = HashSet::new();
    for pid in ids.try_iter()? {
        let pid = pid?.extract::<i64>()?;
        let Some(&i) = index.get(&pid) else {
            continue;
        };
        let p = &work[i];
        let old = p.getattr("points")?.extract::<Vec<Point>>()?;
        let points = crate::geometry::ring_collapse(old.clone(), true, 3);
        if points.len() < 3 || points == old {
            continue;
        }
        let q = p.call_method0("clone")?;
        q.setattr("points", points)?;
        pp_refresh(&q)?;
        work[i] = q;
        changed.insert(pid);
    }
    Ok((list(py, work)?, changed))
}
#[pyfunction]
pub fn pp_replace(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    replacement: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut work = objects(polygons)?;
    let target = id(replacement)?;
    for p in &mut work {
        if id(p)? == target {
            *p = replacement.clone();
            break;
        }
    }
    list(py, work)
}
pub(super) fn filter_polygons(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    mut keep: impl FnMut(&Bound<'_, PyAny>) -> PyResult<bool>,
) -> PyResult<Py<PyAny>> {
    let mut out = Vec::new();
    for p in objects(polygons)? {
        if keep(&p)? {
            out.push(p);
        }
    }
    list(py, out)
}
#[pyfunction]
pub fn pp_drop_invalid(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    filter_polygons(py, polygons, |p| {
        let points = p.getattr("points")?.extract::<Vec<Point>>()?;
        Ok(pp_usable(points.clone()) && points.into_iter().all(pp_finite))
    })
}
#[pyfunction]
pub fn pp_filter_usable(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    filter_polygons(py, polygons, |p| {
        Ok(pp_usable(p.getattr("points")?.extract()?))
    })
}
#[pyfunction]
pub fn pp_small_area(p: &Bound<'_, PyAny>, minimum: f64) -> PyResult<bool> {
    Ok(minimum > 0. && p.getattr("area")?.extract::<f64>()?.abs() < minimum)
}
#[pyfunction]
pub fn pp_dissolve_holes(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    minimum: f64,
) -> PyResult<Py<PyAny>> {
    if minimum <= 0. {
        return Ok(polygons.clone().unbind());
    }
    filter_polygons(py, polygons, |p| {
        Ok(!(hole(p)? && pp_small_area(p, minimum)?))
    })
}
#[pyfunction]
pub fn pp_dissolve_holes_scoped(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    minimum: f64,
    ids: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    if minimum <= 0. || ids.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    filter_polygons(py, polygons, |p| {
        Ok(!(ids.contains(&id(p)?) && hole(p)? && pp_small_area(p, minimum)?))
    })
}
#[pyfunction]
pub fn pp_drop_orphans(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let ids = objects(polygons)?
        .iter()
        .map(id)
        .collect::<PyResult<HashSet<_>>>()?;
    filter_polygons(py, polygons, |p| {
        Ok(parent(p)?.is_none_or(|v| ids.contains(&v)))
    })
}
#[pyfunction]
pub fn pp_reparent(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    removed: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    let mut out = Vec::new();
    for p in objects(polygons)? {
        let q = p.call_method0("clone")?;
        if parent(&q)?.is_some_and(|i| removed.contains(&i)) {
            q.setattr("parent_id", py.None())?;
            if !pp_via(&q)? {
                q.setattr("is_hole", false)?;
            }
        }
        out.push(q);
    }
    list(py, out)
}
#[pyfunction]
pub fn pp_root(by_id: &Bound<'_, PyDict>, polygon_id: i64) -> PyResult<Option<i64>> {
    let mut current = polygon_id;
    let mut seen = HashSet::new();
    while let Some(p) = by_id.get_item(current)? {
        if !seen.insert(current) {
            return Ok(Some(current));
        }
        let Some(pid) = parent(&p)? else {
            return Ok(Some(current));
        };
        current = pid;
    }
    Ok(None)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    roots::register(m)?;
    spikes::register(m)?;
    filters::register(m)?;
    merge::register(m)?;
    repair::register(m)?;
    diagnostics::register(m)?;
    actions::register(m)?;
    edits::register(m)?;
    pipeline::register(m)?;
    m.add_function(wrap_pyfunction!(pp_via, m)?)?;
    m.add_function(wrap_pyfunction!(pp_finite, m)?)?;
    m.add_function(wrap_pyfunction!(pp_ring_ok, m)?)?;
    m.add_function(wrap_pyfunction!(pp_usable, m)?)?;
    m.add_function(wrap_pyfunction!(pp_refresh, m)?)?;
    m.add_function(wrap_pyfunction!(pp_contains, m)?)?;
    m.add_function(wrap_pyfunction!(pp_collapse_all, m)?)?;
    m.add_function(wrap_pyfunction!(pp_collapse_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_replace, m)?)?;
    m.add_function(wrap_pyfunction!(pp_drop_invalid, m)?)?;
    m.add_function(wrap_pyfunction!(pp_filter_usable, m)?)?;
    m.add_function(wrap_pyfunction!(pp_small_area, m)?)?;
    m.add_function(wrap_pyfunction!(pp_dissolve_holes, m)?)?;
    m.add_function(wrap_pyfunction!(pp_dissolve_holes_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_drop_orphans, m)?)?;
    m.add_function(wrap_pyfunction!(pp_reparent, m)?)?;
    m.add_function(wrap_pyfunction!(pp_root, m)?)?;
    Ok(())
}
