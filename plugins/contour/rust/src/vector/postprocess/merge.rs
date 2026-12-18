use super::super::helpers::vector_overlap;
use super::roots::*;
use super::*;
use std::collections::BTreeMap;

pub(super) fn mask_helpers(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import(
        "contour.application.vector_geometry_postprocess_parts.collapse_redundant_vertices_polygon",
    )?
    .getattr("_mask_helpers")?
    .call0()
}
pub(super) fn polygon_map<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let by_id = PyDict::new(py);
    for p in objects(polygons)? {
        by_id.set_item(id(&p)?, p)?;
    }
    Ok(by_id)
}
pub(super) fn conductor_roots(polygons: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut roots = Vec::new();
    for p in objects(polygons)? {
        if parent(&p)?.is_none() && !hole(&p)? && !pp_via(&p)? {
            roots.push(id(&p)?);
        }
    }
    Ok(roots)
}
pub(crate) fn bbox_points(points: &[Point], padding: i64) -> PyResult<Bbox> {
    if points.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "zero-size array to reduction operation minimum which has no identity",
        ));
    }
    let mut minx = f32::INFINITY;
    let mut miny = f32::INFINITY;
    let mut maxx = f32::NEG_INFINITY;
    let mut maxy = f32::NEG_INFINITY;
    for &(x, y) in points {
        if !x.is_finite() || !y.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "non-finite polygon bounds",
            ));
        }
        minx = minx.min(x as f32);
        miny = miny.min(y as f32);
        maxx = maxx.max(x as f32);
        maxy = maxy.max(y as f32);
    }
    let x = minx.floor() as i64 - padding;
    let y = miny.floor() as i64 - padding;
    Ok((
        x,
        y,
        (maxx.ceil() as i64 + padding - x + 1).max(1),
        (maxy.ceil() as i64 + padding - y + 1).max(1),
    ))
}
fn overlap_masks(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    boxes: [Bbox; 2],
) -> PyResult<bool> {
    let (x, y, w, h) = union_boxes(&boxes);
    let np = py.import("numpy")?;
    let mask1 = np
        .getattr("zeros")?
        .call1(((h.max(1), w.max(1)), np.getattr("uint8")?))?;
    let mask2 = np.getattr("zeros_like")?.call1((&mask1,))?;
    let render = mask_helpers(py)?.get_item(2)?;
    render.call1((&mask1, a, (x, y)))?;
    render.call1((&mask2, b, (x, y)))?;
    let cv = py.import("cv2")?;
    Ok(cv
        .getattr("countNonZero")?
        .call1((cv.getattr("bitwise_and")?.call1((mask1, mask2))?,))?
        .extract::<i64>()?
        > 1)
}
#[pyfunction]
pub fn pp_overlap_cached(
    py: Python<'_>,
    a: i64,
    b: i64,
    families: &Bound<'_, PyDict>,
    boxes: &Bound<'_, PyDict>,
) -> PyResult<bool> {
    if a == b {
        return Ok(false);
    }
    let ba = boxes
        .get_item(a)?
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(a))?
        .extract::<Bbox>()?;
    let bb = boxes
        .get_item(b)?
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(b))?
        .extract::<Bbox>()?;
    if !vector_overlap(ba, bb) {
        return Ok(false);
    }
    overlap_masks(
        py,
        &families
            .get_item(a)?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(a))?,
        &families
            .get_item(b)?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(b))?,
        [ba, bb],
    )
}
#[pyfunction]
pub fn pp_overlap(py: Python<'_>, polygons: &Bound<'_, PyAny>, a: i64, b: i64) -> PyResult<bool> {
    if a == b {
        return Ok(false);
    }
    let none = py.None().into_bound(py);
    let ba = pp_family_box(py, polygons, a, &none, &none, &none)?;
    let bb = pp_family_box(py, polygons, b, &none, &none, &none)?;
    overlap_masks(
        py,
        &pp_collect(py, polygons, a, &none, &none)?.into_bound(py),
        &pp_collect(py, polygons, b, &none, &none)?.into_bound(py),
        [ba, bb],
    )
}
#[pyfunction]
pub fn pp_expand(seeds: HashSet<i64>, boxes: &Bound<'_, PyDict>) -> PyResult<HashSet<i64>> {
    let mut expanded = seeds.clone();
    for seed in seeds {
        let Some(b) = boxes.get_item(seed)? else {
            continue;
        };
        let b = b.extract::<Bbox>()?;
        for (other, bbox) in boxes.iter() {
            let other = other.extract::<i64>()?;
            if !expanded.contains(&other) && vector_overlap(b, bbox.extract()?) {
                expanded.insert(other);
            }
        }
    }
    Ok(expanded)
}
#[pyfunction]
pub fn pp_near(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    ids: HashSet<i64>,
    expand: bool,
) -> PyResult<HashSet<i64>> {
    if ids.is_empty() {
        return Ok(HashSet::new());
    }
    let by_id = polygon_map(py, polygons)?;
    let boxes = pp_root_boxes(py, polygons)?.into_bound(py);
    let mut seeds = HashSet::new();
    let mut touches = Vec::new();
    for pid in ids {
        if let Some(root) = pp_root(&by_id, pid)? {
            seeds.insert(root);
        }
        if let Some(p) = by_id.get_item(pid)? {
            let bbox = p.getattr("bbox")?;
            if !bbox.is_none() {
                touches.push(bbox.extract::<Bbox>()?);
            }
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
    if expand {
        pp_expand(seeds, &boxes)
    } else {
        Ok(seeds)
    }
}
#[pyfunction]
pub fn pp_merge_near(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    ids: &Bound<'_, PyAny>,
    expand: bool,
) -> PyResult<Py<PyAny>> {
    let ids = if ids.is_instance_of::<pyo3::types::PyInt>() {
        HashSet::from([ids.extract()?])
    } else {
        ids.extract()?
    };
    let roots = pp_near(py, polygons, ids, expand)?;
    pp_merge(py, polygons, Some(roots))
}
#[pyfunction]
pub fn pp_merge(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    candidate: Option<HashSet<i64>>,
) -> PyResult<Py<PyAny>> {
    let helpers = mask_helpers(py)?;
    let roots = conductor_roots(polygons)?;
    if roots.len() < 2 || candidate.as_ref().is_some_and(|r| r.is_empty()) {
        return Ok(polygons.clone().unbind());
    }
    let mut ordered = roots.clone();
    ordered.sort();
    let by_id = polygon_map(py, polygons)?;
    let children = pp_children(py, polygons)?.into_bound(py);
    let boxes = pp_root_boxes(py, polygons)?.into_bound(py);
    let families = PyDict::new(py);
    let mut family_roots = candidate
        .clone()
        .unwrap_or_else(|| roots.iter().copied().collect());
    if let Some(candidates) = &candidate {
        for &root in &roots {
            if family_roots.contains(&root) {
                continue;
            }
            let root_box = boxes
                .get_item(root)?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(root))?
                .extract::<Bbox>()?;
            for &candidate in candidates {
                let candidate_box = boxes
                    .get_item(candidate)?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(candidate))?
                    .extract::<Bbox>()?;
                if vector_overlap(root_box, candidate_box) {
                    family_roots.insert(root);
                    break;
                }
            }
        }
    }
    for root in family_roots {
        families.set_item(
            root,
            pp_collect(py, polygons, root, by_id.as_any(), children.as_any())?.into_bound(py),
        )?;
    }
    let mut uf: HashMap<i64, i64> = roots.iter().map(|&r| (r, r)).collect();
    fn find(uf: &HashMap<i64, i64>, mut r: i64) -> i64 {
        while uf[&r] != r {
            r = uf[&r];
        }
        r
    }
    for (i, &a) in ordered.iter().enumerate() {
        for &b in &ordered[i + 1..] {
            if candidate
                .as_ref()
                .is_some_and(|c| !c.contains(&a) && !c.contains(&b))
            {
                continue;
            }
            let ba = boxes.get_item(a)?.unwrap().extract::<Bbox>()?;
            let bb = boxes.get_item(b)?.unwrap().extract::<Bbox>()?;
            if !vector_overlap(ba, bb) {
                continue;
            }
            for root in [a, b] {
                if !families.contains(root)? {
                    families.set_item(
                        root,
                        pp_collect(py, polygons, root, by_id.as_any(), children.as_any())?
                            .into_bound(py),
                    )?;
                }
            }
            if pp_overlap_cached(py, a, b, &families, &boxes)? {
                let ra = find(&uf, a);
                let rb = find(&uf, b);
                if ra != rb {
                    uf.insert(rb, ra);
                }
            }
        }
    }
    let mut clusters: BTreeMap<i64, HashSet<i64>> = BTreeMap::new();
    for root in roots {
        clusters.entry(find(&uf, root)).or_default().insert(root);
    }
    if !clusters.values().any(|c| c.len() > 1) {
        return Ok(polygons.clone().unbind());
    }
    let mut consumed = HashSet::new();
    let mut survivors = Vec::new();
    let mut next = pp_next_id(polygons)?;
    let none = py.None().into_bound(py);
    for members in clusters.values().filter(|m| m.len() > 1) {
        let mut members = members.iter().copied().collect::<Vec<_>>();
        members.sort();
        let mut combined = Vec::new();
        let mut points = Vec::new();
        for root in members {
            let family = pp_collect(py, polygons, root, &none, &none)?.into_bound(py);
            for p in objects(&family)? {
                consumed.insert(id(&p)?);
                let clone = p.call_method0("clone")?;
                points.extend(clone.getattr("points")?.extract::<Vec<Point>>()?);
                combined.push(clone);
            }
        }
        let (x, y, w, h) = bbox_points(&points, 4)?;
        let np = py.import("numpy")?;
        let mask = np
            .getattr("zeros")?
            .call1(((h.max(1), w.max(1)), np.getattr("uint8")?))?;
        let combined = PyList::new(py, combined)?;
        helpers.get_item(2)?.call1((&mask, &combined, (x, y)))?;
        let merged = helpers.get_item(1)?.call1((mask, (x, y)))?;
        pp_stamp(py, combined.as_any(), &merged)?;
        for p in objects(&merged)? {
            pp_refresh(&p)?;
        }
        let merged = pp_relabel(py, &merged, next)?.into_bound(py);
        if merged.len()? > 0 {
            next = pp_next_id(&merged)?;
        }
        survivors.extend(objects(&merged)?);
    }
    let mut leftovers = Vec::new();
    for p in objects(polygons)? {
        if !consumed.contains(&id(&p)?) {
            leftovers.push(p.call_method0("clone")?);
        }
    }
    let leftovers = pp_drop_orphans(py, &list(py, leftovers)?.into_bound(py))?.into_bound(py);
    let mut all = objects(&leftovers)?;
    all.extend(survivors);
    pp_drop_orphans(py, &list(py, all)?.into_bound(py))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_overlap_cached, m)?)?;
    m.add_function(wrap_pyfunction!(pp_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(pp_expand, m)?)?;
    m.add_function(wrap_pyfunction!(pp_near, m)?)?;
    m.add_function(wrap_pyfunction!(pp_merge_near, m)?)?;
    m.add_function(wrap_pyfunction!(pp_merge, m)?)?;
    Ok(())
}
