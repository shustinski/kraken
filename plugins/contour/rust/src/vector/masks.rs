use super::{helpers::Bbox, Point};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{HashMap, HashSet};

#[pyfunction]
pub fn vector_bbox_points(points: Vec<Point>, padding: i64) -> PyResult<Bbox> {
    super::postprocess::merge::bbox_points(&points, padding)
}
#[pyfunction]
pub fn vector_union_boxes(boxes: Vec<Bbox>) -> PyResult<Bbox> {
    if boxes.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "min() arg is an empty sequence",
        ));
    }
    Ok(super::postprocess::roots::union_boxes(&boxes))
}
fn shifted(points: Vec<Point>, origin: (i64, i64)) -> PyResult<Vec<(i64, i64)>> {
    points
        .into_iter()
        .map(|p| {
            let x = p.0 - origin.0 as f64;
            let y = p.1 - origin.1 as f64;
            if !x.is_finite() || !y.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "cannot convert non-finite coordinate to integer",
                ));
            }
            Ok((x.round_ties_even() as i64, y.round_ties_even() as i64))
        })
        .collect()
}
fn shifted_array<'py>(py: Python<'py>, points: Vec<(i64, i64)>) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    np.getattr("asarray")?
        .call1((points, np.getattr("int32")?))?
        .call_method1("reshape", (-1, 1, 2))
}
#[pyfunction]
pub fn vector_fill(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    points: Vec<Point>,
    origin: (i64, i64),
    value: i64,
) -> PyResult<()> {
    let points = shifted(points, origin)?;
    if points.len() >= 3 {
        py.import("cv2")?.getattr("fillPoly")?.call1((
            mask,
            vec![shifted_array(py, points)?],
            value,
        ))?;
    }
    Ok(())
}
#[pyfunction]
pub fn vector_outline(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    points: Vec<Point>,
    origin: (i64, i64),
    value: i64,
) -> PyResult<()> {
    let points = shifted(points, origin)?;
    if points.len() >= 3 {
        let cv = py.import("cv2")?;
        cv.getattr("polylines")?.call1((
            mask,
            vec![shifted_array(py, points)?],
            true,
            value,
            1,
            cv.getattr("LINE_8")?,
        ))?;
    }
    Ok(())
}
#[pyfunction]
pub fn vector_stroke_mask(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    points: Vec<Point>,
    origin: (i64, i64),
    thickness: f64,
) -> PyResult<()> {
    let points = shifted(points, origin)?;
    let width = (thickness.round_ties_even() as i64).max(1);
    let radius = (width / 2).max(1);
    let cv = py.import("cv2")?;
    for pair in points.windows(2) {
        cv.getattr("line")?
            .call1((mask, pair[0], pair[1], 255, width, cv.getattr("LINE_8")?))?;
    }
    let Some(first) = points.first() else {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "list index out of range",
        ));
    };
    let last = points.last().unwrap();
    cv.getattr("circle")?
        .call1((mask, *first, radius, 255, -1, cv.getattr("LINE_8")?))?;
    cv.getattr("circle")?
        .call1((mask, *last, radius, 255, -1, cv.getattr("LINE_8")?))?;
    Ok(())
}
#[pyfunction]
pub fn vector_render_depth(
    polygon: &Bound<'_, PyAny>,
    by_id: &Bound<'_, PyDict>,
    cache: &Bound<'_, PyDict>,
) -> PyResult<usize> {
    let mut current = polygon.clone();
    let mut chain = Vec::new();
    let mut seen = HashSet::new();
    let mut depth = loop {
        let id = current.getattr("id")?.extract::<i64>()?;
        if let Some(cached) = cache.get_item(id)? {
            if !cached.is_none() {
                break cached.extract::<usize>()?;
            }
        }
        if !seen.insert(id) {
            return Err(pyo3::exceptions::PyRecursionError::new_err(
                "maximum recursion depth exceeded",
            ));
        }
        let parent = current.getattr("parent_id")?.extract::<Option<i64>>()?;
        let parent = if let Some(parent) = parent {
            by_id.get_item(parent)?
        } else {
            None
        };
        let Some(parent) = parent else {
            cache.set_item(id, 0)?;
            break 0;
        };
        chain.push(id);
        current = parent;
    };
    for id in chain.into_iter().rev() {
        depth += 1;
        cache.set_item(id, depth)?;
    }
    Ok(depth)
}
#[pyfunction]
pub fn vector_uses_paint(py: Python<'_>, polygon: &Bound<'_, PyAny>) -> PyResult<bool> {
    if polygon.getattr("is_hole")?.is_truthy()? || polygon.getattr("cif_paint_ring")?.len()? == 0 {
        return Ok(false);
    }
    let a = super::finalize::integer_points(py, polygon.getattr("cif_paint_ring")?.extract()?)?;
    let b = super::finalize::integer_points(py, polygon.getattr("points")?.extract()?)?;
    Ok(a != b)
}
#[pyfunction]
pub fn vector_render(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    polygons: &Bound<'_, PyAny>,
    origin: (i64, i64),
) -> PyResult<()> {
    let by_id = PyDict::new(py);
    let cache = PyDict::new(py);
    let mut painted = HashSet::new();
    let mut ordered = Vec::new();
    for polygon in polygons.try_iter()? {
        let polygon = polygon?;
        let id = polygon.getattr("id")?.extract::<i64>()?;
        if vector_uses_paint(py, &polygon)? {
            painted.insert(id);
        }
        by_id.set_item(id, polygon)?;
    }
    for polygon in polygons.try_iter()? {
        let polygon = polygon?;
        ordered.push((
            vector_render_depth(&polygon, &by_id, &cache)?,
            polygon.getattr("id")?.extract::<i64>()?,
            polygon,
        ));
    }
    ordered.sort_by_key(|(depth, id, _)| (*depth, *id));
    let stamp = py
        .import("contour.serializers")?
        .getattr("_stamp_cif_paint_ring_on_mask")?;
    for (depth, _, polygon) in ordered {
        if vector_uses_paint(py, &polygon)? {
            let kwargs = PyDict::new(py);
            kwargs.set_item("value", 255)?;
            stamp.call(
                (mask, polygon.getattr("cif_paint_ring")?, origin),
                Some(&kwargs),
            )?;
            continue;
        }
        if polygon.getattr("is_hole")?.is_truthy()?
            && polygon
                .getattr("parent_id")?
                .extract::<Option<i64>>()?
                .is_some_and(|p| painted.contains(&p))
        {
            continue;
        }
        let points = polygon.getattr("points")?.extract::<Vec<Point>>()?;
        if depth % 2 != 0 {
            vector_fill(py, mask, points.clone(), origin, 0)?;
            vector_outline(py, mask, points, origin, 255)?;
        } else {
            vector_fill(py, mask, points, origin, 255)?;
        }
    }
    Ok(())
}
#[pyfunction]
pub fn vector_mask_polygons(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    origin: (i64, i64),
) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let found = cv.getattr("findContours")?.call1((
        mask,
        cv.getattr("RETR_TREE")?,
        cv.getattr("CHAIN_APPROX_SIMPLE")?,
    ))?;
    let hierarchy = found.get_item(1)?;
    let output = PyList::empty(py);
    if hierarchy.is_none() {
        return Ok(output.into_any().unbind());
    }
    let hierarchy = hierarchy.get_item(0)?;
    let cache = PyDict::new(py);
    let mut kept = Vec::new();
    for (i, c) in found.get_item(0)?.try_iter()?.enumerate() {
        let c = c?;
        if c.is_none() || c.len()? < 3 {
            continue;
        }
        let approx = cv.getattr("approxPolyDP")?.call1((c, 1., true))?;
        let points = super::contour_points(py, &approx)?
            .into_iter()
            .map(|(x, y)| (x + origin.0 as f64, y + origin.1 as f64))
            .collect::<Vec<_>>();
        if points.len() < 3 {
            continue;
        }
        let (area, perimeter, bbox) = crate::geometry::polygon_metrics(points.clone())?;
        if area <= 0. || perimeter <= 0. {
            continue;
        }
        let parent = hierarchy.get_item(i)?.get_item(3)?.extract::<i64>()?;
        let depth = super::helpers::vector_depth(i, &hierarchy, &cache)?;
        kept.push((i, parent, depth, points, area, perimeter, bbox));
    }
    let ids = kept
        .iter()
        .enumerate()
        .map(|(id, p)| (p.0, id + 1))
        .collect::<HashMap<_, _>>();
    let polygon_type = py.import("contour.domain")?.getattr("PolygonData")?;
    for (id, (_, parent, depth, points, area, perimeter, bbox)) in kept.into_iter().enumerate() {
        let kwargs = PyDict::new(py);
        kwargs.set_item("id", id + 1)?;
        kwargs.set_item("points", points)?;
        kwargs.set_item("is_hole", depth % 2 != 0)?;
        kwargs.set_item(
            "parent_id",
            if parent < 0 {
                None
            } else {
                ids.get(&(parent as usize)).copied()
            },
        )?;
        kwargs.set_item("area", area)?;
        kwargs.set_item("perimeter", perimeter)?;
        kwargs.set_item("bbox", bbox)?;
        output.append(polygon_type.call((), Some(&kwargs))?)?;
    }
    Ok(output.into_any().unbind())
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_bbox_points, m)?)?;
    m.add_function(wrap_pyfunction!(vector_union_boxes, m)?)?;
    m.add_function(wrap_pyfunction!(vector_fill, m)?)?;
    m.add_function(wrap_pyfunction!(vector_outline, m)?)?;
    m.add_function(wrap_pyfunction!(vector_stroke_mask, m)?)?;
    m.add_function(wrap_pyfunction!(vector_render_depth, m)?)?;
    m.add_function(wrap_pyfunction!(vector_uses_paint, m)?)?;
    m.add_function(wrap_pyfunction!(vector_render, m)?)?;
    m.add_function(wrap_pyfunction!(vector_mask_polygons, m)?)?;
    Ok(())
}
