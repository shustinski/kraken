use super::*;

#[pyfunction]
pub fn pp_defer(
    settings: &Bound<'_, PyAny>,
    changed: HashSet<i64>,
    removed: HashSet<i64>,
) -> PyResult<bool> {
    if removed.is_empty() {
        return Ok(false);
    }
    let count = changed.union(&removed).count();
    Ok(count
        >= settings
            .getattr("deferred_geometry_repair_affected_threshold")?
            .extract::<i64>()?
            .max(1) as usize)
}
fn survivors(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    drop: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    let kept = filter_polygons(py, polygons, |p| {
        Ok(!drop.contains(&id(p)?) && !parent(p)?.is_some_and(|pid| drop.contains(&pid)))
    })?;
    pp_drop_orphans(py, &kept.into_bound(py))
}
#[pyfunction]
pub fn pp_drop_small(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    minimum: f64,
    affected: Option<HashSet<i64>>,
) -> PyResult<Py<PyAny>> {
    if minimum <= 0. || affected.as_ref().is_some_and(|s| s.is_empty()) {
        return Ok(polygons.clone().unbind());
    }
    let mut drop = HashSet::new();
    for p in objects(polygons)? {
        let pid = id(&p)?;
        if affected.as_ref().is_some_and(|a| !a.contains(&pid)) {
            continue;
        }
        if !hole(&p)? && !pp_via(&p)? && p.getattr("area")?.extract::<f64>()?.abs() < minimum {
            drop.insert(pid);
        }
    }
    if affected.is_some() && drop.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    survivors(py, polygons, drop)
}
#[pyfunction]
pub fn pp_drop_triangles(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    enabled: bool,
    minimum: f64,
    affected: Option<HashSet<i64>>,
) -> PyResult<Py<PyAny>> {
    if !enabled || affected.as_ref().is_some_and(|s| s.is_empty()) {
        return Ok(polygons.clone().unbind());
    }
    let mut drop = HashSet::new();
    for p in objects(polygons)? {
        let pid = id(&p)?;
        if affected.as_ref().is_some_and(|a| !a.contains(&pid)) {
            continue;
        }
        if hole(&p)?
            || p.getattr("points")?.len()? != 3
            || pp_via(&p)?
            || p.getattr("shape_hint")?.extract::<String>()? == "manual_outline"
        {
            continue;
        }
        if minimum > 0. {
            let mut area = p.getattr("area")?.extract::<f64>()?.abs();
            if area <= 0. {
                area = crate::geometry::polygon_metrics(p.getattr("points")?.extract()?)?
                    .0
                    .abs();
            }
            if area >= minimum {
                continue;
            }
        }
        drop.insert(pid);
    }
    if affected.is_some() && drop.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    survivors(py, polygons, drop)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_defer, m)?)?;
    m.add_function(wrap_pyfunction!(pp_drop_small, m)?)?;
    m.add_function(wrap_pyfunction!(pp_drop_triangles, m)?)?;
    Ok(())
}
