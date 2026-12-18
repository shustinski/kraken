use super::merge::{bbox_points, mask_helpers, polygon_map};
use super::roots::*;
use super::*;

#[pyfunction]
pub fn pp_invalid(p: &Bound<'_, PyAny>) -> PyResult<bool> {
    p.call_method0("description_is_invalid")?.is_truthy()
}
#[pyfunction]
pub fn pp_reason(p: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    p.call_method0("description_invalid_reason")?.extract()
}
#[pyfunction]
pub fn pp_keyhole(p: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(!hole(p)? && pp_reason(p)?.as_deref() == Some("repeated_vertex"))
}
#[pyfunction]
pub fn pp_explicit(p: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(pp_invalid(p)? || pp_keyhole(p)?)
}
#[pyfunction]
pub fn pp_rebuild(py: Python<'_>, family: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let helpers = mask_helpers(py)?;
    let mut points = Vec::new();
    let mut clones = Vec::new();
    for p in objects(family)? {
        points.extend(p.getattr("points")?.extract::<Vec<Point>>()?);
        clones.push(p.call_method0("clone")?);
    }
    if points.is_empty() {
        return list(py, vec![]);
    }
    let (x, y, w, h) = bbox_points(&points, 4)?;
    let np = py.import("numpy")?;
    let mask = np
        .getattr("zeros")?
        .call1(((h.max(1), w.max(1)), np.getattr("uint8")?))?;
    helpers.get_item(2)?.call1((&mask, clones, (x, y)))?;
    let extracted = helpers.get_item(1)?.call1((mask, (x, y)))?;
    pp_stamp(py, family, &extracted)?;
    for p in objects(&extracted)? {
        pp_refresh(&p)?;
    }
    Ok(extracted.unbind())
}
#[pyfunction]
pub fn pp_split_keyhole(py: Python<'_>, family: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let members = objects(family)?;
    let mut has_keyhole = false;
    for p in &members {
        if pp_keyhole(p)? {
            has_keyhole = true;
            break;
        }
    }
    if !has_keyhole {
        return Ok(py.None());
    }
    let mut current = members
        .into_iter()
        .map(|p| p.call_method0("clone"))
        .collect::<PyResult<Vec<_>>>()?;
    let mut changed = false;
    let backend = py.import("contour._native.backend")?;
    let metrics = backend.getattr("polygon_metrics")?;
    let collapse = backend.getattr("pp_recovered")?;
    let polygon_type = py.import("contour.domain")?.getattr("PolygonData")?;
    for _ in 0..8 {
        let mut next = current
            .iter()
            .map(id)
            .collect::<PyResult<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0)
            + 1;
        let mut rebuilt = Vec::new();
        let mut progress = false;
        for p in current {
            if !pp_keyhole(&p)? {
                rebuilt.push(p);
                continue;
            }
            let (outer_points, holes) = crate::cif::cif_split_rings(
                py,
                p.getattr("points")?.extract()?,
                &metrics,
                &collapse,
            )?;
            if holes.is_empty() {
                rebuilt.push(p);
                continue;
            }
            progress = true;
            changed = true;
            let outer = p.call_method0("clone")?;
            outer.setattr("points", outer_points)?;
            pp_refresh(&outer)?;
            let outer_id = id(&outer)?;
            rebuilt.push(outer);
            for points in holes {
                let (area, perimeter, bbox) = crate::geometry::polygon_metrics(points.clone())?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("id", next)?;
                kwargs.set_item("points", points)?;
                kwargs.set_item("is_hole", true)?;
                kwargs.set_item("parent_id", outer_id)?;
                kwargs.set_item("category", p.getattr("category")?.str()?)?;
                kwargs.set_item("shape_hint", p.getattr("shape_hint")?.str()?)?;
                kwargs.set_item("area", area)?;
                kwargs.set_item("perimeter", perimeter)?;
                kwargs.set_item("bbox", bbox)?;
                rebuilt.push(polygon_type.call((), Some(&kwargs))?);
                next += 1;
            }
        }
        current = rebuilt;
        if !progress {
            break;
        }
    }
    if !changed {
        return Ok(py.None());
    }
    for p in &current {
        if pp_explicit(p)? {
            return Ok(py.None());
        }
    }
    list(py, current)
}
#[pyfunction]
pub fn pp_valid_union(py: Python<'_>, family: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let shapely = py.import("shapely")?;
    let polygon_type = py.import("shapely.geometry")?.getattr("Polygon")?;
    let family = objects(family)?;
    let mut parts = Vec::new();
    for p in &family {
        if hole(p)? {
            continue;
        }
        let shell = p.getattr("points")?.extract::<Vec<Point>>()?;
        let pid = id(p)?;
        let mut interiors = Vec::new();
        for h in &family {
            if hole(h)? && parent(h)? == Some(pid) {
                interiors.push(h.getattr("points")?.extract::<Vec<Point>>()?);
            }
        }
        let result = if interiors.is_empty() {
            polygon_type.call1((&shell,))
        } else {
            polygon_type.call1((&shell, interiors))
        };
        let geom = match result {
            Ok(g) => g,
            Err(e)
                if e.is_instance_of::<pyo3::exceptions::PyValueError>(py)
                    || e.is_instance_of::<pyo3::exceptions::PyTypeError>(py) =>
            {
                polygon_type.call1((shell,))?
            }
            Err(e) => return Err(e),
        };
        let repaired = shapely
            .getattr("unary_union")?
            .call1((shapely.getattr("make_valid")?.call1((geom,))?,))?;
        if !repaired.getattr("is_empty")?.is_truthy()? {
            parts.push(repaired);
        }
    }
    Ok(if parts.is_empty() {
        polygon_type.call0()?
    } else {
        shapely.getattr("unary_union")?.call1((parts,))?
    }
    .unbind())
}
#[pyfunction]
pub fn pp_dissolve_family(py: Python<'_>, family: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let repaired = pp_split_keyhole(py, family)?.into_bound(py);
    if !repaired.is_none() {
        return Ok(repaired.unbind());
    }
    let brush = py.import("contour.graphics.brush_vector")?;
    let convert = brush.getattr("shapely_to_polygon_data_list")?;
    let by_id = polygon_map(py, family)?;
    let ids = objects(family)?
        .iter()
        .map(id)
        .collect::<PyResult<Vec<_>>>()?;
    let mut extracted =
        convert.call1((brush.getattr("region_geometry")?.call1((by_id, ids))?,))?;
    if extracted.len()? == 0 {
        extracted = convert.call1((pp_valid_union(py, family)?.into_bound(py),))?;
    }
    if extracted.len()? == 0 {
        extracted = pp_rebuild(py, family)?.into_bound(py);
    }
    if extracted.len()? > 0 {
        let mut needs = false;
        for p in objects(&extracted)? {
            if pp_explicit(&p)? {
                needs = true;
                break;
            }
        }
        if needs {
            let repaired = convert.call1((pp_valid_union(py, &extracted)?.into_bound(py),))?;
            if repaired.len()? > 0 {
                extracted = repaired;
            }
        }
    }
    Ok(extracted.unbind())
}
#[pyfunction]
pub fn pp_dissolve(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    keyholes: bool,
    changed: Option<HashSet<i64>>,
) -> PyResult<Py<PyAny>> {
    let needs = |p: &Bound<'_, PyAny>| {
        if keyholes {
            pp_explicit(p)
        } else {
            pp_invalid(p)
        }
    };
    let members = objects(polygons)?;
    let roots_to_process = if let Some(changed) = &changed {
        if changed.is_empty() {
            return Ok(polygons.clone().unbind());
        }
        let by_id = polygon_map(py, polygons)?;
        let mut roots = HashSet::new();
        let mut any = false;
        for &pid in changed {
            if let Some(root) = pp_root(&by_id, pid)? {
                roots.insert(root);
            }
            if let Some(p) = by_id.get_item(pid)? {
                if needs(&p)? {
                    any = true;
                }
            }
        }
        if roots.is_empty() || !any {
            return Ok(polygons.clone().unbind());
        }
        Some(roots)
    } else {
        let mut any = false;
        for p in &members {
            if needs(p)? {
                any = true;
                break;
            }
        }
        if !any {
            return Ok(polygons.clone().unbind());
        }
        None
    };
    let mut roots = Vec::new();
    for p in &members {
        if parent(p)?.is_none() {
            roots.push(id(p)?);
        }
    }
    let mut consumed = HashSet::new();
    let mut rebuilt = Vec::new();
    let mut next = pp_next_id(polygons)?;
    let none = py.None().into_bound(py);
    for root in roots {
        if roots_to_process
            .as_ref()
            .is_some_and(|r| !r.contains(&root))
        {
            continue;
        }
        let family = pp_collect(py, polygons, root, &none, &none)?.into_bound(py);
        let mut any = false;
        for p in objects(&family)? {
            let pid = id(&p)?;
            if changed.as_ref().is_none_or(|c| c.contains(&pid)) && needs(&p)? {
                any = true;
                break;
            }
        }
        if !any {
            continue;
        }
        let extracted = pp_dissolve_family(py, &family)?.into_bound(py);
        if extracted.len()? == 0 {
            continue;
        }
        pp_stamp(py, &family, &extracted)?;
        for p in objects(&extracted)? {
            pp_refresh(&p)?;
        }
        let extracted = pp_relabel(py, &extracted, next)?.into_bound(py);
        next = pp_next_id(&extracted)?;
        rebuilt.extend(objects(&extracted)?);
        for p in objects(&family)? {
            consumed.insert(id(&p)?);
        }
    }
    if consumed.is_empty() {
        return Ok(polygons.clone().unbind());
    }
    let mut leftovers = Vec::new();
    for p in members {
        if !consumed.contains(&id(&p)?) {
            leftovers.push(p.call_method0("clone")?);
        }
    }
    leftovers.extend(rebuilt);
    pp_drop_orphans(py, &list(py, leftovers)?.into_bound(py))
}
#[pyfunction]
pub fn pp_recovered(ring: Vec<Point>) -> Vec<Point> {
    let cleaned = crate::cif::cif_spikes(ring.clone());
    let collapsed = crate::geometry::ring_collapse(cleaned.clone(), true, 3);
    if collapsed.len() >= 3 {
        collapsed
    } else if cleaned.len() >= 3 {
        cleaned
    } else {
        ring
    }
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_recovered, m)?)?;
    m.add_function(wrap_pyfunction!(pp_invalid, m)?)?;
    m.add_function(wrap_pyfunction!(pp_reason, m)?)?;
    m.add_function(wrap_pyfunction!(pp_keyhole, m)?)?;
    m.add_function(wrap_pyfunction!(pp_explicit, m)?)?;
    m.add_function(wrap_pyfunction!(pp_rebuild, m)?)?;
    m.add_function(wrap_pyfunction!(pp_split_keyhole, m)?)?;
    m.add_function(wrap_pyfunction!(pp_valid_union, m)?)?;
    m.add_function(wrap_pyfunction!(pp_dissolve_family, m)?)?;
    m.add_function(wrap_pyfunction!(pp_dissolve, m)?)?;
    Ok(())
}
