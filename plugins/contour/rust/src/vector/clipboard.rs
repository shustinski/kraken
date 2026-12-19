//! Clipboard GEOS operations and editor geometry kernels.
use super::{brush::union_valid, helpers::Bbox, Point};
use pyo3::prelude::*;
type Rect = (f64, f64, f64, f64);

#[pyfunction]
fn clipboard_clip(
    py: Python<'_>,
    geometry: &Bound<'_, PyAny>,
    bounds: Rect,
) -> PyResult<Py<PyAny>> {
    let rectangle = py
        .import("shapely.geometry")?
        .getattr("box")?
        .call1(bounds)?;
    Ok(union_valid(py, &geometry.call_method1("intersection", (rectangle,))?)?.unbind())
}
#[pyfunction]
fn clipboard_valid_union(py: Python<'_>, geometry: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(union_valid(py, geometry)?.unbind())
}
#[pyfunction]
fn clipboard_merge(
    py: Python<'_>,
    first: &Bound<'_, PyAny>,
    second: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    Ok(union_valid(py, &first.call_method1("union", (second,))?)?.unbind())
}
#[pyfunction]
fn clipboard_buffered(geometry: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(geometry.call_method1("buffer", (1e-7,))?.unbind())
}
#[pyfunction]
fn clipboard_intersects(first: &Bound<'_, PyAny>, second: &Bound<'_, PyAny>) -> PyResult<bool> {
    first.call_method1("intersects", (second,))?.extract()
}
#[pyfunction]
fn clipboard_bounds_box(geometry: &Bound<'_, PyAny>) -> PyResult<Bbox> {
    let (x, y, r, b): Rect = geometry.getattr("bounds")?.extract()?;
    Ok((
        x.floor() as i64,
        y.floor() as i64,
        ((r - x).ceil() as i64).max(1),
        ((b - y).ceil() as i64).max(1),
    ))
}
#[pyfunction]
fn clipboard_grid(bbox: Bbox, size: f64, margin: f64) -> PyResult<Vec<(i64, i64)>> {
    if size == 0. {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "float division by zero",
        ));
    }
    let bounds = [
        (bbox.0 as f64 - margin) / size,
        (bbox.0 as f64 + bbox.2 as f64 + margin) / size,
        (bbox.1 as f64 - margin) / size,
        (bbox.1 as f64 + bbox.3 as f64 + margin) / size,
    ];
    if bounds.iter().any(|v| !v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "non-finite grid bounds",
        ));
    }
    let mut result = Vec::new();
    for x in bounds[0].floor() as i64..=bounds[1].floor() as i64 {
        for y in bounds[2].floor() as i64..=bounds[3].floor() as i64 {
            result.push((x, y));
        }
    }
    Ok(result)
}
#[pyfunction]
pub(crate) fn clipboard_distance(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    if dx == 0. && dy == 0. {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
    (p.0 - (a.0 + t * dx)).hypot(p.1 - (a.1 + t * dy))
}
#[pyfunction]
fn clipboard_points_different(a: Vec<Point>, b: Vec<Point>) -> bool {
    a.len() != b.len()
        || a.iter()
            .zip(b)
            .any(|(a, b)| (a.0 - b.0).hypot(a.1 - b.1) > 1e-6)
}
#[pyfunction]
fn clipboard_points_rect(points: Vec<Point>, bbox: Bbox) -> Rect {
    let Some(first) = points.first() else {
        return (bbox.0 as f64, bbox.1 as f64, bbox.2 as f64, bbox.3 as f64);
    };
    let (mut x, mut y, mut r, mut b) = (first.0, first.1, first.0, first.1);
    for p in points {
        x = x.min(p.0);
        y = y.min(p.1);
        r = r.max(p.0);
        b = b.max(p.1);
    }
    (x, y, r - x, b - y)
}
#[pyfunction]
fn clipboard_center(boxes: Vec<Bbox>) -> Point {
    let Some(first) = boxes.first() else {
        return (0., 0.);
    };
    let (mut x, mut y, mut r, mut b) = (first.0, first.1, first.0 + first.2, first.1 + first.3);
    for p in boxes {
        x = x.min(p.0);
        y = y.min(p.1);
        r = r.max(p.0 + p.2);
        b = b.max(p.1 + p.3);
    }
    ((x + r) as f64 / 2., (y + b) as f64 / 2.)
}
#[pyfunction]
fn clipboard_bbox_distance(a: Bbox, b: Bbox) -> f64 {
    let dx = ((a.0 - b.0 - b.2) as f64)
        .max((b.0 - a.0 - a.2) as f64)
        .max(0.);
    let dy = ((a.1 - b.1 - b.3) as f64)
        .max((b.1 - a.1 - a.3) as f64)
        .max(0.);
    dx * dx + dy * dy
}
#[pyfunction]
fn clipboard_snap(a: Point, b: Point) -> Point {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return b;
    }
    let step = std::f64::consts::PI / 4.;
    let angle = (dy.atan2(dx) / step).round_ties_even() * step;
    let distance = dx.hypot(dy);
    (a.0 + angle.cos() * distance, a.1 + angle.sin() * distance)
}
#[pyfunction]
fn clipboard_centered(a: Point, w: f64, h: f64) -> Rect {
    let (w, h) = (w.max(1.), h.max(1.));
    (a.0 - w / 2., a.1 - h / 2., w, h)
}
#[pyfunction]
fn clipboard_label(a: Point, b: Point) -> Point {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let mid = ((a.0 + b.0) / 2., (a.1 + b.1) / 2.);
    let distance = dx.hypot(dy);
    if distance < 1e-6 {
        return (mid.0 + 6., mid.1 - 16.);
    }
    let (mut nx, mut ny) = (-dy / distance, dx / distance);
    if ny > 0. {
        nx *= -1.;
        ny *= -1.;
    }
    (mid.0 + nx * 14., mid.1 + ny * 14.)
}
#[pyfunction]
fn clipboard_clip_bbox(bbox: Bbox, scene: Rect) -> Bbox {
    let x = (scene.0.floor() as i64).max(bbox.0);
    let y = (scene.1.floor() as i64).max(bbox.1);
    let r = (scene.2.ceil() as i64).min(bbox.0 + bbox.2);
    let b = (scene.3.ceil() as i64).min(bbox.1 + bbox.3);
    (x, y, (r - x).max(1), (b - y).max(1))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clipboard_clip, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_colors, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_smallest, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_valid_union, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_merge, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_buffered, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_intersects, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_bounds_box, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_grid, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_distance, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_points_different, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_points_rect, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_center, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_bbox_distance, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_snap, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_centered, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_label, m)?)?;
    m.add_function(wrap_pyfunction!(clipboard_clip_bbox, m)?)?;
    Ok(())
}
#[pyfunction]
fn clipboard_colors(
    polygons: Vec<Bound<'_, PyAny>>,
    frame: Point,
    palette: Vec<String>,
) -> PyResult<std::collections::BTreeMap<i64, String>> {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    let mut conductors = BTreeMap::new();
    for p in &polygons {
        if !p.getattr("is_hole")?.is_truthy()?
            && p.getattr("category")?.str()?.to_str()? == "conductor"
        {
            conductors.insert(
                p.getattr("id")?.extract::<i64>()?,
                p.getattr("bbox")?.extract::<Bbox>()?,
            );
        }
    }
    if conductors.is_empty() {
        return Ok(BTreeMap::new());
    }
    if palette.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err("empty palette"));
    }
    let rgb = palette
        .iter()
        .map(|color| {
            u32::from_str_radix(color.trim_start_matches('#'), 16)
                .map(|v| {
                    [
                        ((v >> 16) & 255) as i64,
                        ((v >> 8) & 255) as i64,
                        (v & 255) as i64,
                    ]
                })
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let proximity = (frame.0.hypot(frame.1) * 0.01).clamp(12., 64.);
    let mut grid: HashMap<(i64, i64), Vec<i64>> = HashMap::new();
    for (&id, &bbox) in &conductors {
        for cell in clipboard_grid(bbox, proximity, proximity)? {
            grid.entry(cell).or_default().push(id);
        }
    }
    let mut neighbors: BTreeMap<i64, BTreeSet<i64>> =
        conductors.keys().map(|&id| (id, BTreeSet::new())).collect();
    for (&id, &bbox) in &conductors {
        let mut candidates = BTreeSet::new();
        for cell in clipboard_grid(bbox, proximity, proximity)? {
            if let Some(ids) = grid.get(&cell) {
                candidates.extend(ids);
            }
        }
        for &other in candidates {
            if other != id
                && clipboard_bbox_distance(bbox, conductors[&other]) <= proximity * proximity
            {
                neighbors.get_mut(&id).expect("conductor").insert(other);
                neighbors.get_mut(&other).expect("conductor").insert(id);
            }
        }
    }
    let mut order = conductors.keys().copied().collect::<Vec<_>>();
    order.sort_by_key(|id| (std::cmp::Reverse(neighbors[id].len()), *id));
    let mut colors: BTreeMap<i64, usize> = BTreeMap::new();
    for id in order {
        let preferred = (id * 7).rem_euclid(palette.len() as i64) as usize;
        let near = neighbors[&id]
            .iter()
            .filter_map(|n| colors.get(n))
            .copied()
            .collect::<Vec<_>>();
        let chosen = if near.is_empty() {
            preferred
        } else {
            (0..palette.len())
                .max_by_key(|&c| {
                    let distance = near
                        .iter()
                        .map(|&n| {
                            rgb[c]
                                .iter()
                                .zip(rgb[n])
                                .map(|(a, b)| (a - b).pow(2))
                                .sum::<i64>()
                        })
                        .min()
                        .expect("nonempty neighbors");
                    (
                        distance,
                        std::cmp::Reverse((c + palette.len() - preferred) % palette.len()),
                    )
                })
                .expect("nonempty palette")
        };
        colors.insert(id, chosen);
    }
    let mut result = colors
        .iter()
        .map(|(&id, &c)| (id, palette[c].clone()))
        .collect::<BTreeMap<_, _>>();
    for p in polygons {
        if p.getattr("is_hole")?.is_truthy()? {
            if let Some(parent) = p.getattr("parent_id")?.extract::<Option<i64>>()? {
                if let Some(&c) = colors.get(&parent) {
                    result.insert(p.getattr("id")?.extract()?, palette[c].clone());
                }
            }
        }
    }
    Ok(result)
}
#[pyfunction]
fn clipboard_smallest(
    py: Python<'_>,
    polygon: &Bound<'_, PyAny>,
    candidates: Vec<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let id = polygon.getattr("id")?.extract::<i64>()?;
    let point = clipboard_center(vec![polygon.getattr("bbox")?.extract()?]);
    let mut chosen = None;
    let mut area = f64::INFINITY;
    for candidate in candidates {
        if candidate.getattr("id")?.extract::<i64>()? != id
            && super::postprocess::pp_contains(py, &candidate, point)?
        {
            let value = candidate.getattr("area")?.extract::<f64>()?;
            if chosen.is_none() || value < area {
                area = value;
                chosen = Some(candidate.unbind());
            }
        }
    }
    Ok(chosen.unwrap_or_else(|| py.None()))
}
