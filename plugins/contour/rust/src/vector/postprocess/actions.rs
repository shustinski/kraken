use super::super::helpers::vector_overlap;
use super::merge::*;
use super::repair::pp_dissolve;
use super::roots::*;
use super::*;

#[pyfunction]
pub fn pp_promoted(polygons: &Bound<'_, PyAny>, removed: HashSet<i64>) -> PyResult<HashSet<i64>> {
    let mut out = HashSet::new();
    for p in objects(polygons)? {
        if parent(&p)?.is_some_and(|r| removed.contains(&r)) && !pp_via(&p)? {
            out.insert(id(&p)?);
        }
    }
    Ok(out)
}
#[pyfunction]
pub fn pp_candidates_removed(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    removed: HashSet<i64>,
    removed_polygons: &Bound<'_, PyAny>,
) -> PyResult<Option<HashSet<i64>>> {
    if removed.is_empty() {
        return Ok(None);
    }
    let boxes = pp_root_boxes(py, polygons)?.into_bound(py);
    let mut seeds = pp_promoted(polygons, removed)?;
    if removed_polygons.is_truthy()? {
        let mut touches = Vec::new();
        for p in objects(removed_polygons)? {
            let bbox = p.getattr("bbox")?;
            if !bbox.is_none() {
                touches.push(bbox.extract::<Bbox>()?);
            }
        }
        if !touches.is_empty() {
            let touch = union_boxes(&touches);
            for (root, bbox) in boxes.iter() {
                if vector_overlap(bbox.extract()?, touch) {
                    seeds.insert(root.extract()?);
                }
            }
        }
    }
    Ok(Some(pp_expand(seeds, &boxes)?))
}
#[pyfunction]
pub fn pp_union_removed(
    py: Python<'_>,
    remaining: &Bound<'_, PyAny>,
    removed: HashSet<i64>,
    removed_polygons: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let candidates = pp_candidates_removed(py, remaining, removed.clone(), removed_polygons)?;
    let mut work = pp_reparent(py, remaining, removed)?.into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    work = pp_merge(py, &work, candidates)?.into_bound(py);
    pp_collapse_all(py, &work)
}
#[pyfunction]
pub fn pp_cleanup_removed(
    py: Python<'_>,
    remaining: &Bound<'_, PyAny>,
    removed: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    let work = pp_reparent(py, remaining, removed)?.into_bound(py);
    pp_drop_orphans(py, &work)
}
#[pyfunction]
pub fn pp_topology_edit(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    changed: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    let work = pp_dissolve(py, polygons, false, Some(changed.clone()))?.into_bound(py);
    if changed.is_empty() {
        return pp_collapse_all(py, &work);
    }
    let original = objects(polygons)?
        .iter()
        .map(id)
        .collect::<PyResult<HashSet<_>>>()?;
    let mut collapse = changed;
    for p in objects(&work)? {
        let pid = id(&p)?;
        if !original.contains(&pid) {
            collapse.insert(pid);
        }
    }
    Ok(pp_collapse_scoped(py, &work, &PySet::new(py, collapse)?)?.0)
}
#[pyfunction]
pub fn pp_merge_edit(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    removed: HashSet<i64>,
    removed_polygons: &Bound<'_, PyAny>,
    changed: Option<HashSet<i64>>,
) -> PyResult<Py<PyAny>> {
    if !removed.is_empty() {
        let candidates = pp_candidates_removed(py, polygons, removed, removed_polygons)?;
        let work = pp_merge(py, polygons, candidates)?.into_bound(py);
        return pp_collapse_all(py, &work);
    }
    if let Some(changed) = changed.filter(|s| !s.is_empty()) {
        let roots = pp_near(py, polygons, changed, false)?;
        let work = pp_merge(py, polygons, Some(roots))?.into_bound(py);
        return pp_collapse_all(py, &work);
    }
    pp_collapse_all(py, polygons)
}
#[pyfunction]
pub fn pp_repair_still_invalid(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    seeds: HashSet<i64>,
) -> PyResult<Py<PyAny>> {
    if seeds.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    let by_id = polygon_map(py, polygons)?;
    let none = py.None().into_bound(py);
    let mut invalid = HashSet::new();
    for pid in seeds {
        if let Some(root) = pp_root(&by_id, pid)? {
            for p in objects(&pp_collect(py, polygons, root, &none, &none)?.into_bound(py))? {
                if super::repair::pp_invalid(&p)? {
                    invalid.insert(id(&p)?);
                }
            }
        }
    }
    if invalid.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    pp_dissolve(py, polygons, false, Some(invalid))
}
#[pyfunction]
pub fn pp_delete_repair(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    changed: HashSet<i64>,
    removed: HashSet<i64>,
    removed_polygons: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let seeds = changed.union(&removed).copied().collect::<HashSet<_>>();
    let mut work = pp_topology_edit(py, polygons, changed.clone())?.into_bound(py);
    if !removed.is_empty() {
        work = pp_cleanup_removed(py, &work, removed.clone())?.into_bound(py);
    }
    if settings.getattr("merge_overlapping_on_edit")?.is_truthy()? && !seeds.is_empty() {
        let changed = if removed.is_empty() {
            Some(changed)
        } else {
            None
        };
        work = pp_merge_edit(py, &work, removed, removed_polygons, changed)?.into_bound(py);
    }
    pp_repair_still_invalid(py, &work, seeds)
}
#[pyfunction]
pub fn pp_heavy_repair(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    changed: HashSet<i64>,
    removed: HashSet<i64>,
    removed_polygons: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let work = pp_topology_edit(py, polygons, changed)?.into_bound(py);
    pp_merge_edit(py, &work, removed, removed_polygons, None)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_promoted, m)?)?;
    m.add_function(wrap_pyfunction!(pp_candidates_removed, m)?)?;
    m.add_function(wrap_pyfunction!(pp_union_removed, m)?)?;
    m.add_function(wrap_pyfunction!(pp_cleanup_removed, m)?)?;
    m.add_function(wrap_pyfunction!(pp_topology_edit, m)?)?;
    m.add_function(wrap_pyfunction!(pp_merge_edit, m)?)?;
    m.add_function(wrap_pyfunction!(pp_repair_still_invalid, m)?)?;
    m.add_function(wrap_pyfunction!(pp_delete_repair, m)?)?;
    m.add_function(wrap_pyfunction!(pp_heavy_repair, m)?)?;
    Ok(())
}
