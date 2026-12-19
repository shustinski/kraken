use super::super::helpers::{number, vector_overlap};
use super::merge::*;
use super::repair::*;
use super::roots::*;
use super::*;
use pyo3::types::PyTuple;

#[pyfunction]
pub fn pp_overlapping_near(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    candidates: HashSet<i64>,
) -> PyResult<HashSet<i64>> {
    if candidates.is_empty() {
        return Ok(HashSet::new());
    }
    let mut roots = conductor_roots(polygons)?;
    if roots.len() < 2 {
        return Ok(HashSet::new());
    }
    roots.sort();
    let by_id = polygon_map(py, polygons)?;
    let children = pp_children(py, polygons)?.into_bound(py);
    let families = PyDict::new(py);
    for &root in &roots {
        families.set_item(
            root,
            pp_collect(py, polygons, root, by_id.as_any(), children.as_any())?.into_bound(py),
        )?;
    }
    let boxes = pp_root_boxes(py, polygons)?.into_bound(py);
    let mut overlapping = HashSet::new();
    for (i, &a) in roots.iter().enumerate() {
        for &b in &roots[i + 1..] {
            if !candidates.contains(&a) && !candidates.contains(&b) {
                continue;
            }
            if pp_overlap_cached(py, a, b, &families, &boxes)? {
                overlapping.insert(a);
                overlapping.insert(b);
            }
        }
    }
    Ok(overlapping)
}
#[pyfunction]
pub fn pp_overlapping(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<HashSet<i64>> {
    pp_overlapping_near(
        py,
        polygons,
        conductor_roots(polygons)?.into_iter().collect(),
    )
}
#[pyfunction]
pub fn pp_overlap_roots(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    removed: &Bound<'_, PyAny>,
    changed: &Bound<'_, PyAny>,
) -> PyResult<HashSet<i64>> {
    let _ = py;
    let mut boxes = Vec::new();
    for p in objects(removed)?.into_iter().chain(objects(changed)?) {
        let bbox = p.getattr("bbox")?;
        if !bbox.is_none() {
            boxes.push(bbox.extract()?);
        }
    }
    if boxes.is_empty() {
        return Ok(HashSet::new());
    }
    let touch = pp_pad(union_boxes(&boxes), 2);
    let mut roots = HashSet::new();
    for p in objects(removed)? {
        if parent(&p)?.is_none() && !hole(&p)? && !pp_via(&p)? {
            roots.insert(id(&p)?);
        }
    }
    for p in objects(polygons)? {
        if parent(&p)?.is_some() || hole(&p)? || pp_via(&p)? {
            continue;
        }
        let bbox = p.getattr("bbox")?;
        if !bbox.is_none() && vector_overlap(pp_pad(bbox.extract()?, 2), touch) {
            roots.insert(id(&p)?);
        }
    }
    Ok(roots)
}
fn copy_reasons<'py>(
    py: Python<'py>,
    existing: &Bound<'py, PyDict>,
    removed: &HashSet<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (key, value) in existing.iter() {
        if !removed.contains(&key.extract::<i64>()?) {
            out.set_item(
                key,
                PyList::new(py, value.try_iter()?.collect::<PyResult<Vec<_>>>()?)?,
            )?;
        }
    }
    Ok(out)
}
fn add_reason(out: &Bound<'_, PyDict>, pid: i64, reason: &str) -> PyResult<()> {
    let reasons = out.call_method1("setdefault", (pid, Vec::<String>::new()))?;
    if !reasons.contains(reason)? {
        reasons.call_method1("append", (reason,))?;
    }
    Ok(())
}
#[pyfunction]
pub fn pp_overlap_patch(
    py: Python<'_>,
    existing: &Bound<'_, PyDict>,
    polygons: &Bound<'_, PyAny>,
    roots: HashSet<i64>,
) -> PyResult<Py<PyDict>> {
    let out = copy_reasons(py, existing, &HashSet::new())?;
    let none = py.None().into_bound(py);
    for &root in &roots {
        for p in objects(&pp_collect(py, polygons, root, &none, &none)?.into_bound(py))? {
            let pid = id(&p)?;
            let Some(reasons) = out.get_item(pid)? else {
                continue;
            };
            let reasons = reasons.extract::<Vec<String>>()?;
            if !reasons.iter().any(|r| r == "overlapping") {
                continue;
            }
            let filtered = reasons
                .into_iter()
                .filter(|r| r != "overlapping")
                .collect::<Vec<_>>();
            if filtered.is_empty() {
                out.del_item(pid)?;
            } else {
                out.set_item(pid, filtered)?;
            }
        }
    }
    for root in pp_overlapping_near(py, polygons, roots)? {
        for p in objects(&pp_collect(py, polygons, root, &none, &none)?.into_bound(py))? {
            add_reason(&out, id(&p)?, "overlapping")?;
        }
    }
    Ok(out.unbind())
}
fn add_area_reasons(
    out: &Bound<'_, PyDict>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let min_outer = number(settings, "min_outer_area_px2")?;
    let min_hole = number(settings, "min_hole_area_to_remove_px2")?;
    for p in objects(polygons)? {
        if hole(&p)? {
            if min_hole > 0. && pp_small_area(&p, min_hole)? {
                add_reason(out, id(&p)?, "small_hole")?;
            }
            continue;
        }
        if pp_via(&p)? {
            continue;
        }
        if min_outer > 0. && p.getattr("area")?.extract::<f64>()?.abs() < min_outer {
            add_reason(out, id(&p)?, "small_object")?;
        }
    }
    Ok(())
}
fn add_ring_reasons(out: &Bound<'_, PyDict>, polygons: &Bound<'_, PyAny>) -> PyResult<()> {
    for p in objects(polygons)? {
        if pp_invalid(&p)? {
            if let Some(reason) = pp_reason(&p)? {
                add_reason(out, id(&p)?, &reason)?;
            }
        }
    }
    Ok(())
}
#[pyfunction]
pub fn pp_needs_repair(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    rings: bool,
    overlap: bool,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    if rings {
        add_ring_reasons(&out, polygons)?;
    }
    if overlap {
        let none = py.None().into_bound(py);
        for root in pp_overlapping(py, polygons)? {
            for p in objects(&pp_collect(py, polygons, root, &none, &none)?.into_bound(py))? {
                add_reason(&out, id(&p)?, "overlapping")?;
            }
        }
    }
    add_area_reasons(&out, polygons, settings)?;
    Ok(out.unbind())
}
#[pyfunction]
pub fn pp_patch_repair(
    existing: &Bound<'_, PyDict>,
    polygons: &Bound<'_, PyAny>,
    removed_ids: HashSet<i64>,
    removed: &Bound<'_, PyAny>,
    changed: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    overlap: bool,
) -> PyResult<Py<PyDict>> {
    let py = existing.py();
    let out = copy_reasons(py, existing, &removed_ids)?;
    // The previous implementation interleaves topology and size reasons for each changed ring.
    for p in objects(changed)? {
        let one = PyList::new(py, [p])?;
        add_ring_reasons(&out, one.as_any())?;
        add_area_reasons(&out, one.as_any(), settings)?;
    }
    if !overlap {
        return Ok(out.unbind());
    }
    let roots = pp_overlap_roots(py, polygons, removed, changed)?;
    pp_overlap_patch(py, &out, polygons, roots)
}
#[pyfunction]
pub fn pp_summary(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, usize)>> {
    let mut counts = HashMap::new();
    let mut order = Vec::new();
    let mut bump = |reason: String| {
        if !counts.contains_key(&reason) {
            order.push(reason.clone());
        }
        *counts.entry(reason).or_insert(0) += 1;
    };
    if settings.is_none() {
        for p in objects(polygons)? {
            if let Some(reason) = pp_reason(&p)? {
                bump(reason);
            }
        }
    } else {
        let reasons = pp_needs_repair(py, polygons, settings, true, true)?.into_bound(py);
        for p in objects(polygons)? {
            if let Some(reason) = reasons.get_item(id(&p)?)? {
                for reason in reason.extract::<Vec<String>>()? {
                    bump(reason);
                }
            }
        }
    }
    Ok(order
        .into_iter()
        .map(|r| {
            let count = counts[&r];
            (r, count)
        })
        .collect())
}
#[pyfunction]
pub fn pp_repair_descriptions(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let members = objects(polygons)?;
    if settings.is_none() {
        for p in &members {
            if pp_explicit(p)? {
                return pp_dissolve(py, polygons, true, None);
            }
        }
        return list(
            py,
            members
                .into_iter()
                .map(|p| p.call_method0("clone"))
                .collect::<PyResult<_>>()?,
        );
    }
    let needs = pp_needs_repair(py, polygons, settings, true, true)?.into_bound(py);
    let mut keyhole = false;
    for p in &members {
        if pp_keyhole(p)? {
            keyhole = true;
            break;
        }
    }
    let clones = members
        .into_iter()
        .map(|p| p.call_method0("clone"))
        .collect::<PyResult<Vec<_>>>()?;
    let mut work = list(py, clones)?.into_bound(py);
    if needs.is_empty() && !keyhole {
        return Ok(work.unbind());
    }
    let mut reasons = HashSet::new();
    for (_, codes) in needs.iter() {
        reasons.extend(codes.extract::<Vec<String>>()?);
    }
    if keyhole || reasons.contains("repeated_vertex") || reasons.contains("self_intersecting") {
        work = pp_dissolve(py, &work, true, None)?.into_bound(py);
    }
    if reasons.contains("overlapping") {
        work = pp_merge(py, &work, None)?.into_bound(py);
        work = pp_dissolve(py, &work, true, None)?.into_bound(py);
    }
    work = pp_dissolve_holes(py, &work, number(settings, "min_hole_area_to_remove_px2")?)?
        .into_bound(py);
    work = super::filters::pp_drop_small(py, &work, number(settings, "min_outer_area_px2")?, None)?
        .into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    pp_collapse_all(py, &work)
}
#[pyfunction]
pub fn pp_points_key(py: Python<'_>, points: Vec<Point>) -> PyResult<Py<PyAny>> {
    let round = py.import("builtins")?.getattr("round")?;
    let n = points.len();
    if n <= 192 {
        let mut out = Vec::new();
        for (x, y) in points {
            out.push((round.call1((x, 4))?, round.call1((y, 4))?));
        }
        return Ok(PyTuple::new(py, out)?.into_any().unbind());
    }
    let mut x = 0.;
    let mut y = 0.;
    for p in points {
        x += p.0;
        y += p.1;
    }
    let inverse = 1. / n as f64;
    Ok((
        "dense",
        n,
        round.call1((x * inverse * 10000.,))?,
        round.call1((y * inverse * 10000.,))?,
    )
        .into_pyobject(py)?
        .into_any()
        .unbind())
}
#[pyfunction]
pub fn pp_signature(py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok((
        id(p)?,
        hole(p)?,
        parent(p)?,
        p.getattr("category")?.str()?,
        p.getattr("shape_hint")?.str()?,
        pp_points_key(py, p.getattr("points")?.extract()?)?.into_bound(py),
    )
        .into_pyobject(py)?
        .into_any()
        .unbind())
}
#[pyfunction]
pub fn pp_signatures(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let mut sorted = objects(polygons)?
        .into_iter()
        .map(|p| Ok((id(&p)?, p)))
        .collect::<PyResult<Vec<_>>>()?;
    sorted.sort_by_key(|p| p.0);
    let signatures = sorted
        .into_iter()
        .map(|(_, p)| pp_signature(py, &p).map(|s| s.into_bound(py)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, signatures)?.into_any().unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_overlapping_near, m)?)?;
    m.add_function(wrap_pyfunction!(pp_overlapping, m)?)?;
    m.add_function(wrap_pyfunction!(pp_overlap_roots, m)?)?;
    m.add_function(wrap_pyfunction!(pp_overlap_patch, m)?)?;
    m.add_function(wrap_pyfunction!(pp_needs_repair, m)?)?;
    m.add_function(wrap_pyfunction!(pp_patch_repair, m)?)?;
    m.add_function(wrap_pyfunction!(pp_summary, m)?)?;
    m.add_function(wrap_pyfunction!(pp_repair_descriptions, m)?)?;
    m.add_function(wrap_pyfunction!(pp_points_key, m)?)?;
    m.add_function(wrap_pyfunction!(pp_signature, m)?)?;
    m.add_function(wrap_pyfunction!(pp_signatures, m)?)?;
    Ok(())
}
