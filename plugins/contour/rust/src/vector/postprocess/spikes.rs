use super::roots::pp_stamp;
use super::*;

#[pyfunction]
pub fn pp_turn(a: Point, b: Point, c: Point) -> f64 {
    let u = (a.0 - b.0, a.1 - b.1);
    let v = (c.0 - b.0, c.1 - b.1);
    if u.0.hypot(u.1) < 1e-12 || v.0.hypot(v.1) < 1e-12 {
        return std::f64::consts::PI;
    }
    (u.0 * v.1 - u.1 * v.0).atan2(u.0 * v.0 + u.1 * v.1).abs()
}
fn remove_spikes(mut points: Vec<Point>, minimum: f64) -> Vec<Point> {
    if minimum <= 0. || points.len() < 4 {
        return points;
    }
    let limit = minimum.to_radians();
    let cap = 256.max((points.len() * 8).min(points.len() * points.len()));
    for _ in 0..cap {
        if points.len() < 4 {
            break;
        }
        let n = points.len();
        if let Some(i) = (0..n).find(|&i| {
            pp_turn(points[(i + n - 1) % n], points[i], points[(i + 1) % n]) + 1e-9 < limit
        }) {
            points.remove(i);
        } else {
            break;
        }
    }
    points
}
#[pyfunction]
pub fn pp_remove_spikes(
    py: Python<'_>,
    points: &Bound<'_, PyAny>,
    minimum: f64,
) -> PyResult<Py<PyAny>> {
    if minimum <= 0. || points.len()? < 4 {
        return Ok(points.clone().unbind());
    }
    Ok(remove_spikes(points.extract()?, minimum)
        .into_pyobject(py)?
        .into_any()
        .unbind())
}
#[pyfunction]
pub fn pp_spikes_all(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    minimum: f64,
) -> PyResult<Py<PyAny>> {
    if minimum <= 0. {
        return Ok(polygons.clone().unbind());
    }
    let mut out = Vec::new();
    for p in objects(polygons)? {
        if hole(&p)? || p.getattr("points")?.len()? > 192 {
            out.push(p.call_method0("clone")?);
            continue;
        }
        let q = p.call_method0("clone")?;
        let points = remove_spikes(
            super::super::finalize::integer_points(py, q.getattr("points")?.extract()?)?,
            minimum,
        );
        if points.len() < 3 || !pp_ring_ok(py, points.clone())? {
            out.push(p.call_method0("clone")?);
            continue;
        }
        q.setattr("points", points)?;
        pp_refresh(&q)?;
        out.push(q);
    }
    pp_drop_orphans(py, &list(py, out)?.into_bound(py))
}
#[pyfunction]
pub fn pp_spikes_scoped(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    minimum: f64,
    ids: &Bound<'_, PySet>,
) -> PyResult<Py<PyAny>> {
    if minimum <= 0. || ids.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    let mut work = objects(polygons)?;
    let mut index = HashMap::new();
    for (i, p) in work.iter().enumerate() {
        index.insert(id(p)?, i);
    }
    for pid in ids.try_iter()? {
        let pid = pid?.extract::<i64>()?;
        let Some(&i) = index.get(&pid) else {
            continue;
        };
        let p = &work[i];
        if hole(p)? || p.getattr("points")?.len()? > 192 {
            continue;
        }
        let q = p.call_method0("clone")?;
        let points = remove_spikes(
            super::super::finalize::integer_points(py, q.getattr("points")?.extract()?)?,
            minimum,
        );
        if points.len() < 3 || !pp_ring_ok(py, points.clone())? {
            continue;
        }
        q.setattr("points", points)?;
        pp_refresh(&q)?;
        work[i] = q;
    }
    pp_drop_orphans(py, &list(py, work)?.into_bound(py))
}
#[pyfunction]
pub fn pp_invalid_scoped(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    ids: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    if ids.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    filter_polygons(py, polygons, |p| {
        if !ids.contains(&id(p)?) {
            return Ok(true);
        }
        let pts = p.getattr("points")?.extract::<Vec<Point>>()?;
        Ok(pp_usable(pts.clone()) && pts.into_iter().all(pp_finite))
    })
}
#[pyfunction]
pub fn pp_usable_scoped(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    ids: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    if ids.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    filter_polygons(py, polygons, |p| {
        Ok(!ids.contains(&id(p)?) || pp_usable(p.getattr("points")?.extract()?))
    })
}
#[pyfunction]
pub fn pp_family_ids(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    roots: HashSet<i64>,
) -> PyResult<HashSet<i64>> {
    if roots.is_empty() {
        return Ok(HashSet::new());
    }
    let by_id = PyDict::new(py);
    for p in objects(polygons)? {
        by_id.set_item(id(&p)?, p)?;
    }
    let mut ids = HashSet::new();
    for p in objects(polygons)? {
        let pid = id(&p)?;
        if pp_root(&by_id, pid)?.is_some_and(|r| roots.contains(&r)) {
            ids.insert(pid);
        }
    }
    Ok(ids)
}
#[pyfunction]
pub fn pp_affected_ids(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    changed: HashSet<i64>,
) -> PyResult<HashSet<i64>> {
    let by_id = PyDict::new(py);
    for p in objects(polygons)? {
        by_id.set_item(id(&p)?, p)?;
    }
    let mut roots = HashSet::new();
    for id in changed {
        if let Some(root) = pp_root(&by_id, id)? {
            roots.insert(root);
        }
    }
    pp_family_ids(py, polygons, roots)
}
#[pyfunction]
pub fn pp_clip(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    width: i64,
    height: i64,
) -> PyResult<Py<PyAny>> {
    let helpers=py.import("contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon")?.getattr("_mask_helpers")?.call0()?;
    if width <= 1 || height <= 1 || polygons.len()? == 0 {
        return Ok(polygons.clone().unbind());
    }
    let np = py.import("numpy")?;
    let mask = np
        .getattr("zeros")?
        .call1(((height.max(1), width.max(1)), np.getattr("uint8")?))?;
    let clones = objects(polygons)?
        .into_iter()
        .map(|p| p.call_method0("clone"))
        .collect::<PyResult<Vec<_>>>()?;
    if let Err(error) = helpers.get_item(2)?.call1((&mask, clones, (0, 0))) {
        if !error.is_instance_of::<pyo3::exceptions::PyException>(py) {
            return Err(error);
        }
        py.import("logging")?
            .call_method1(
                "getLogger",
                ("contour.application.vector_geometry_postprocess",),
            )?
            .call_method1(
                "warning",
                (
                    "Frame clipping failed; preserving polygons: %s",
                    error.to_string(),
                ),
            )?;
        return Ok(polygons.clone().unbind());
    }
    let extracted = helpers.get_item(1)?.call1((mask, (0, 0)))?;
    pp_stamp(py, polygons, &extracted)?;
    for p in objects(&extracted)? {
        pp_refresh(&p)?;
    }
    pp_drop_orphans(py, &extracted)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_turn, m)?)?;
    m.add_function(wrap_pyfunction!(pp_remove_spikes, m)?)?;
    m.add_function(wrap_pyfunction!(pp_spikes_all, m)?)?;
    m.add_function(wrap_pyfunction!(pp_spikes_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_invalid_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_usable_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_family_ids, m)?)?;
    m.add_function(wrap_pyfunction!(pp_affected_ids, m)?)?;
    m.add_function(wrap_pyfunction!(pp_clip, m)?)?;
    Ok(())
}
