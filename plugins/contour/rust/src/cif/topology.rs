use super::Ring;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{HashMap, HashSet};
fn area(g: &Bound<'_, PyAny>) -> PyResult<f64> {
    g.getattr("area")?.extract()
}
fn empty(g: &Bound<'_, PyAny>) -> PyResult<bool> {
    g.getattr("is_empty")?.is_truthy()
}
fn id(g: &Bound<'_, PyAny>) -> PyResult<i64> {
    g.getattr("id")?.extract()
}
fn hole(g: &Bound<'_, PyAny>) -> PyResult<bool> {
    g.getattr("is_hole")?.is_truthy()
}
fn collect<'py>(g: Bound<'py, PyAny>, out: &mut Vec<Bound<'py, PyAny>>) -> PyResult<()> {
    if empty(&g)? {
        return Ok(());
    }
    let kind: String = g.getattr("geom_type")?.extract()?;
    match kind.as_str() {
        "Polygon" => out.push(g),
        "MultiPolygon" | "GeometryCollection" => {
            for child in g.getattr("geoms")?.try_iter()? {
                collect(child?, out)?;
            }
        }
        _ => (),
    };
    Ok(())
}
#[pyfunction]
pub fn cif_normalize(
    py: Python<'_>,
    points: Ring,
    ring_coords: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<(Ring, Vec<Ring>)>>> {
    if points.len() < 3 {
        return Ok(None);
    }
    let shape = py
        .import("shapely.geometry")?
        .getattr("Polygon")?
        .call1((points,))?;
    let geom = py
        .import("shapely")?
        .getattr("make_valid")?
        .call1((shape,))?;
    let mut polys = vec![];
    collect(geom, &mut polys)?;
    let mut families = vec![];
    for poly in polys {
        if area(&poly)? <= 1. {
            continue;
        }
        let outer: Ring = ring_coords
            .call1((poly.getattr("exterior")?.getattr("coords")?,))?
            .extract()?;
        if outer.len() < 3 {
            continue;
        }
        let mut holes = vec![];
        for interior in poly.getattr("interiors")?.try_iter()? {
            let ring: Ring = ring_coords
                .call1((interior?.getattr("coords")?,))?
                .extract()?;
            if ring.len() >= 3 {
                holes.push(ring);
            }
        }
        families.push((outer, holes));
    }
    Ok(if families.is_empty() {
        None
    } else {
        Some(families)
    })
}
#[pyfunction]
pub fn cif_family_geometry<'py>(
    py: Python<'py>,
    outer: &Bound<'py, PyAny>,
    holes: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let shell: Ring = outer.getattr("points")?.extract()?;
    let constructor = py.import("shapely.geometry")?.getattr("Polygon")?;
    if shell.len() < 3 {
        return constructor.call0();
    }
    let mut interiors = Vec::<Ring>::new();
    for hole in holes {
        let points: Ring = hole.getattr("points")?.extract()?;
        if points.len() >= 3 {
            interiors.push(points);
        }
    }
    let geom = constructor.call1((shell, interiors))?;
    py.import("shapely")?.getattr("make_valid")?.call1((geom,))
}
#[pyfunction]
pub fn cif_footprint<'py>(
    py: Python<'py>,
    small: Bound<'py, PyAny>,
    large: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let valid = py.import("shapely")?.getattr("make_valid")?;
    let hull = valid.call1((small.getattr("convex_hull")?,))?;
    if empty(&hull)? || area(&hull)? <= area(&small)? + 1. {
        return Ok(small);
    }
    let extra = valid.call1((hull.call_method1("difference", (&small,))?,))?;
    if empty(&extra)? || area(&extra)? <= 1. {
        return Ok(small);
    }
    let covered = large.call_method1("intersection", (&extra,))?;
    if empty(&covered)? || area(&covered)? < 0.5 * area(&extra)? {
        return Ok(small);
    }
    Ok(hull)
}
#[pyfunction]
pub fn cif_punch<'py>(
    py: Python<'py>,
    polygons: Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let mut outers = vec![];
    let mut holes: HashMap<i64, Vec<Bound<'py, PyAny>>> = HashMap::new();
    for p in polygons.iter() {
        if !hole(&p)? {
            outers.push(p);
        } else {
            let parent = p.getattr("parent_id")?;
            if !parent.is_none() {
                holes.entry(parent.extract()?).or_default().push(p);
            }
        }
    }
    if outers.len() < 2 {
        return Ok(polygons);
    }
    let valid = py.import("shapely")?.getattr("make_valid")?;
    let geometry = py.import("shapely.geometry")?;
    let mut geoms = HashMap::new();
    let mut originals = HashMap::new();
    let mut order = Vec::new();
    for outer in &outers {
        let key = id(outer)?;
        geoms.insert(
            key,
            cif_family_geometry(py, outer, holes.get(&key).cloned().unwrap_or_default())?,
        );
        if !originals.contains_key(&key) {
            order.push(key);
        }
        originals.insert(key, outer.clone());
    }
    let mut large_order = order.clone();
    let mut areas = HashMap::new();
    for key in &order {
        areas.insert(*key, area(&originals[key])?);
    }
    large_order.sort_by(|a, b| {
        areas[b]
            .partial_cmp(&areas[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut changed = HashSet::new();
    for large_id in large_order {
        let mut large = geoms[&large_id].clone();
        if empty(&large)? {
            continue;
        }
        for small_id in &order {
            let small = &originals[small_id];
            if *small_id == large_id || areas[small_id] >= areas[&large_id] * 0.5 {
                continue;
            }
            let points: Ring = small.getattr("points")?.extract()?;
            if points.len() < 3 {
                continue;
            }
            let bbox: (f64, f64, f64, f64) = small.getattr("bbox")?.extract()?;
            let center = geometry
                .getattr("Point")?
                .call1((bbox.0 + bbox.2 * 0.5, bbox.1 + bbox.3 * 0.5))?;
            if !large.call_method1("contains", (center,))?.is_truthy()? {
                continue;
            }
            let solid = valid.call1((geometry.getattr("Polygon")?.call1((points,))?,))?;
            if empty(&solid)? || area(&solid)? <= 1. {
                continue;
            }
            let overlap = large.call_method1("intersection", (&solid,))?;
            if empty(&overlap)? || area(&overlap)? < 0.5 * area(&solid)? {
                continue;
            }
            let footprint = cif_footprint(py, solid, large.clone())?;
            let punched = valid.call1((large.call_method1("difference", (footprint,))?,))?;
            if empty(&punched)? || (area(&punched)? - area(&large)?).abs() < 1. {
                continue;
            }
            geoms.insert(large_id, punched.clone());
            large = punched;
            changed.insert(large_id);
        }
    }
    if changed.is_empty() {
        return Ok(polygons);
    }
    let clone = py
        .import("contour.serializers_parts.cif_box_polygon")?
        .getattr("_clone_polygon_with_id")?;
    let pieces = py
        .import("contour.serializers_parts.polygons_shapely_geometry")?
        .getattr("_polygons_from_shapely_geometry")?;
    let rebuilt = PyList::empty(py);
    let mut next = 1i64;
    let mut keys = Vec::new();
    for (i, o) in outers.iter().enumerate() {
        keys.push((id(o)?, i));
    }
    keys.sort_by_key(|x| x.0);
    for (key, index) in keys {
        let outer = &outers[index];
        if !changed.contains(&key) {
            rebuilt.append(clone.call1((outer, next))?)?;
            let parent = next;
            next += 1;
            if let Some(family) = holes.get(&key) {
                for h in family {
                    let cloned = clone.call1((h, next))?;
                    cloned.setattr("is_hole", true)?;
                    cloned.setattr("parent_id", parent)?;
                    rebuilt.append(cloned)?;
                    next += 1;
                }
            }
            continue;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("start_id", next)?;
        let result = pieces.call((&geoms[&key],), Some(&kwargs))?;
        if !result.is_truthy()? {
            rebuilt.append(clone.call1((outer, next))?)?;
            next += 1;
            continue;
        }
        for piece in result.try_iter()? {
            let piece = piece?;
            piece.setattr("category", outer.getattr("category")?.str()?)?;
            piece.setattr("shape_hint", outer.getattr("shape_hint")?.str()?)?;
            next = next.max(id(&piece)? + 1);
            rebuilt.append(piece)?;
        }
    }
    Ok(rebuilt)
}

fn polygon<'py>(
    py: Python<'py>,
    points: Ring,
    key: i64,
    parent: Option<i64>,
    source: Option<&Bound<'py, PyAny>>,
    paint: Option<Ring>,
) -> PyResult<Bound<'py, PyAny>> {
    let domain = py.import("contour.domain")?;
    let metrics = domain
        .getattr("compute_polygon_metrics")?
        .call1((&points,))?;
    let kw = PyDict::new(py);
    kw.set_item("id", key)?;
    kw.set_item("points", points)?;
    kw.set_item("is_hole", parent.is_some())?;
    kw.set_item("parent_id", parent)?;
    kw.set_item("area", metrics.get_item(0)?)?;
    kw.set_item("perimeter", metrics.get_item(1)?)?;
    kw.set_item("bbox", metrics.get_item(2)?)?;
    if let Some(s) = source {
        kw.set_item("category", s.getattr("category")?)?;
        kw.set_item("shape_hint", s.getattr("shape_hint")?)?;
    }
    if let Some(p) = paint {
        kw.set_item("cif_paint_ring", p)?;
    }
    domain.getattr("PolygonData")?.call((), Some(&kw))
}
fn hierarchy(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<i64>>> {
    if value.is_none() || value.len()? == 0 {
        return Ok(vec![]);
    }
    value.get_item(0)?.call_method0("tolist")?.extract()
}
fn holes_count(rows: &[Vec<i64>]) -> usize {
    rows.iter().filter(|r| r[3] >= 0).count()
}
#[pyfunction]
pub fn cif_recover<'py>(
    py: Python<'py>,
    polygons: Bound<'py, PyList>,
    image_size: Option<(i64, i64)>,
    cutout: bool,
    legacy: bool,
    punch: bool,
) -> PyResult<Bound<'py, PyList>> {
    let Some(size) = image_size else {
        return Ok(polygons);
    };
    let recovered = PyList::empty(py);
    let mut next = 1i64;
    let clone = py
        .import("contour.serializers_parts.cif_box_polygon")?
        .getattr("_clone_polygon_with_id")?;
    let paint = py.import("contour.serializers_parts.cif_paint_mask_ring")?;
    let domain = py.import("contour.domain")?;
    let ints = domain.getattr("integer_points")?;
    let metrics = domain.getattr("compute_polygon_metrics")?;
    let should_cutout = py
        .import("contour.application.fix_internal_contours")?
        .getattr("should_use_cutout_display_for_keyhole_family")?;
    for source in polygons.iter() {
        let points: Ring = source.getattr("points")?.extract()?;
        let shape: String = source.getattr("shape_hint")?.extract()?;
        let category: String = source.getattr("category")?.extract()?;
        if shape == "box"
            || category == "via"
            || points.len() < 3
            || !super::duplicate(&super::dedupe(points.clone()))
        {
            recovered.append(clone.call1((&source, next))?)?;
            next += 1;
            continue;
        }
        let mut families = cif_normalize(
            py,
            points.clone(),
            &paint.getattr("_ring_coords_from_shapely")?,
        )?
        .unwrap_or_default();
        let (outer, holes) = super::cif_split_rings(
            py,
            points.clone(),
            &metrics,
            &paint.getattr("_collapse_recovered_outline")?,
        )?;
        if !(families.len() == 1 && !families[0].1.is_empty()) && !holes.is_empty() {
            families = vec![(outer, holes)];
        }
        if !families.is_empty() {
            let authored: Ring = ints.call1((&points,))?.extract()?;
            for (outer, holes) in families {
                let use_cutout = cutout
                    || should_cutout
                        .call1((&authored, &outer, &holes, size))?
                        .is_truthy()?;
                let painting = if use_cutout {
                    ints.call1((&outer,))?.extract()?
                } else {
                    authored.clone()
                };
                let parent = next;
                recovered.append(polygon(
                    py,
                    outer,
                    next,
                    None,
                    Some(&source),
                    Some(painting),
                )?)?;
                next += 1;
                for hole in holes {
                    recovered.append(polygon(
                        py,
                        hole,
                        next,
                        Some(parent),
                        Some(&source),
                        None,
                    )?)?;
                    next += 1;
                }
            }
            continue;
        }
        if !legacy {
            recovered.append(clone.call1((&source, next))?)?;
            next += 1;
            continue;
        }
        let left = (points
            .iter()
            .map(|p| p.0)
            .fold(f64::INFINITY, f64::min)
            .floor() as i64
            - 3)
        .max(0);
        let top = (points
            .iter()
            .map(|p| p.1)
            .fold(f64::INFINITY, f64::min)
            .floor() as i64
            - 3)
        .max(0);
        let right = (points
            .iter()
            .map(|p| p.0)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as i64
            + 3)
        .min(size.0 - 1);
        let bottom = points
            .iter()
            .map(|p| p.1)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as i64
            + 3;
        let np = py.import("numpy")?;
        let cv = py.import("cv2")?;
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("uint8")?)?;
        let mask = np.getattr("zeros")?.call(
            (((bottom - top + 1).max(1), (right - left + 1).max(1)),),
            Some(&kw),
        )?;
        let local = py
            .import("contour.serializers_parts.boundary_vertices_by_distance")?
            .getattr("_to_local_int_points")?
            .call1((&points, left, top))?;
        cv.getattr("fillPoly")?
            .call1((&mask, PyList::new(py, [local])?, 255))?;
        let find = cv.getattr("findContours")?;
        let raw = find.call1((
            &mask,
            cv.getattr("RETR_CCOMP")?,
            cv.getattr("CHAIN_APPROX_SIMPLE")?,
        ))?;
        let raw_count = holes_count(&hierarchy(&raw.get_item(1)?)?);
        let mut best_count = raw_count;
        let mut best: Option<(Bound<'py, PyAny>, Vec<Vec<i64>>)> = None;
        for kernel in [3, 5] {
            let element = cv
                .getattr("getStructuringElement")?
                .call1((cv.getattr("MORPH_RECT")?, (kernel, kernel)))?;
            let kw = PyDict::new(py);
            kw.set_item("iterations", 1)?;
            let closed = cv
                .getattr("morphologyEx")?
                .call((&mask, cv.getattr("MORPH_CLOSE")?, element), Some(&kw))?;
            let result = find.call1((
                closed,
                cv.getattr("RETR_CCOMP")?,
                cv.getattr("CHAIN_APPROX_SIMPLE")?,
            ))?;
            let rows = hierarchy(&result.get_item(1)?)?;
            let count = holes_count(&rows);
            if count > best_count {
                best_count = count;
                best = Some((result.get_item(0)?, rows));
            }
        }
        let Some((contours, rows)) = best else {
            recovered.append(clone.call1((&source, next))?)?;
            next += 1;
            continue;
        };
        if best_count <= raw_count || rows.is_empty() || contours.len()? == 0 {
            recovered.append(clone.call1((&source, next))?)?;
            next += 1;
            continue;
        }
        let convert = py
            .import("contour.serializers_parts.contour_points_polygon")?
            .getattr("_contour_points_to_polygon")?;
        let mut parents = HashMap::new();
        for holes_pass in [false, true] {
            for (index, contour) in contours.try_iter()?.enumerate() {
                let parent = rows[index][3];
                if (parent >= 0) != holes_pass {
                    continue;
                }
                let parent_id = if parent >= 0 {
                    let Some(id) = parents.get(&(parent as usize)) else {
                        continue;
                    };
                    Some(*id)
                } else {
                    None
                };
                let kw = PyDict::new(py);
                kw.set_item("left", left)?;
                kw.set_item("top", top)?;
                kw.set_item("polygon_id", next)?;
                kw.set_item("is_hole", holes_pass)?;
                kw.set_item("parent_id", parent_id)?;
                recovered.append(convert.call((contour?,), Some(&kw))?)?;
                if !holes_pass {
                    parents.insert(index, next);
                }
                next += 1;
            }
        }
    }
    if punch {
        cif_punch(py, recovered)
    } else {
        Ok(recovered)
    }
}
#[pyfunction]
pub fn cif_polygons_from_geometry<'py>(
    py: Python<'py>,
    geometry: Bound<'py, PyAny>,
    start_id: i64,
) -> PyResult<Bound<'py, PyList>> {
    let geom = py
        .import("shapely")?
        .getattr("make_valid")?
        .call1((geometry,))?;
    let mut polys = vec![];
    collect(geom, &mut polys)?;
    let result = PyList::empty(py);
    let mut next = start_id;
    for poly in polys {
        if area(&poly)? <= 1. {
            continue;
        }
        let mut exterior: Ring = poly.getattr("exterior")?.getattr("coords")?.extract()?;
        exterior.pop();
        if exterior.len() < 3 {
            continue;
        }
        let parent = next;
        result.append(polygon(py, exterior, next, None, None, None)?)?;
        next += 1;
        for interior in poly.getattr("interiors")?.try_iter()? {
            let mut points: Ring = interior?.getattr("coords")?.extract()?;
            points.pop();
            if points.len() < 3 {
                continue;
            }
            result.append(polygon(py, points, next, Some(parent), None, None)?)?;
            next += 1;
        }
    }
    Ok(result)
}

#[pyfunction]
pub fn cif_connected<'py>(
    py: Python<'py>,
    outer: Bound<'py, PyAny>,
    holes: Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let shapely = py.import("shapely")?;
    let valid = shapely.getattr("make_valid")?;
    let poly = py.import("shapely.geometry")?.getattr("Polygon")?;
    let geom = valid.call1((poly.call1((outer.getattr("points")?,))?,))?;
    let mut hole_geoms = vec![];
    for h in holes.iter() {
        let points = h.getattr("points")?;
        if points.len()? >= 3 {
            hole_geoms.push(valid.call1((poly.call1((points,))?,))?);
        }
    }
    let material = if hole_geoms.is_empty() {
        valid.call1((geom,))?
    } else {
        valid.call1((geom.call_method1(
            "difference",
            (shapely.getattr("unary_union")?.call1((hole_geoms,))?,),
        )?,))?
    };
    let pieces = cif_polygons_from_geometry(py, material, 1)?;
    let mut outers = vec![];
    for piece in pieces.iter() {
        if !hole(&piece)? {
            outers.push(piece);
        }
    }
    let result = PyList::empty(py);
    if outers.len() <= 1 {
        result.append((outer, holes))?;
        return Ok(result);
    }
    for piece in outers {
        piece.setattr("category", outer.getattr("category")?.str()?)?;
        piece.setattr("shape_hint", outer.getattr("shape_hint")?.str()?)?;
        let family = PyList::empty(py);
        for h in pieces.iter() {
            if hole(&h)? && h.getattr("parent_id")?.eq(piece.getattr("id")?)? {
                h.setattr("category", outer.getattr("category")?.str()?)?;
                h.setattr("shape_hint", outer.getattr("shape_hint")?.str()?)?;
                family.append(h)?;
            }
        }
        result.append((piece, family))?;
    }
    Ok(result)
}
