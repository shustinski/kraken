//! Vector ring kernels. OpenCV remains responsible for raster contour tracing.
use pyo3::prelude::*;
type LocalizedRings = (Vec<Vec<Point>>, (i64, i64), (i64, i64));
use std::collections::BTreeSet;
use std::collections::VecDeque;

pub(crate) mod clipboard;
pub(crate) mod extraction;
mod finalize;
mod matching;
mod topology;

mod antialias;
mod brush;
mod brush_ops;
mod debug;
mod helpers;
mod masks;
mod postprocess;
pub(crate) mod width;

pub(super) fn contour_points(py: Python<'_>, contour: &Bound<'_, PyAny>) -> PyResult<Vec<Point>> {
    use pyo3::buffer::PyBuffer;
    // OpenCV tracing returns contiguous int32 contours. Convert as we read
    // instead of allocating a second, float64 array for each contour.
    if let Ok(buffer) = PyBuffer::<i32>::get(contour) {
        if let Some(values) = buffer.as_slice(py) {
            return Ok(values
                .chunks_exact(2)
                .map(|v| (f64::from(v[0].get()), f64::from(v[1].get())))
                .collect());
        }
    }
    let np = py.import("numpy")?;
    let array = np
        .getattr("ascontiguousarray")?
        .call1((contour, np.getattr("float64")?))?;
    let buffer = PyBuffer::<f64>::get(&array)?;
    let values = buffer
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected contiguous points"))?;
    Ok(values
        .chunks_exact(2)
        .map(|p| (p[0].get(), p[1].get()))
        .collect())
}

type Point = (f64, f64);

#[pyfunction]
fn vector_corners(points: Vec<Point>, step: usize, max_angle: f64) -> BTreeSet<usize> {
    let n = points.len();
    if n < 5 {
        return BTreeSet::new();
    }
    (0..n)
        .filter(|&i| {
            let a = points[(i + n - step % n) % n];
            let b = points[i];
            let c = points[(i + step) % n];
            let u = (a.0 as f32 - b.0 as f32, a.1 as f32 - b.1 as f32);
            let v = (c.0 as f32 - b.0 as f32, c.1 as f32 - b.1 as f32);
            (u.0 * u.0 + u.1 * u.1).sqrt() >= 1e-6
                && (v.0 * v.0 + v.1 * v.1).sqrt() >= 1e-6
                && vector_vertex_angle(a, b, c) <= max_angle
        })
        .collect()
}

#[pyfunction]
fn vector_adaptive(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    epsilon: f64,
    preserve: bool,
) -> PyResult<Py<PyAny>> {
    if epsilon <= 0. || contour.is_none() || contour.len()? < 3 {
        return Ok(contour.clone().unbind());
    }
    let cv = py.import("cv2")?;
    let simplified = cv
        .getattr("approxPolyDP")?
        .call1((contour, epsilon, true))?;
    if simplified.is_none() || simplified.len()? < 3 {
        return Ok(contour.clone().unbind());
    }
    if !preserve || contour.len()? < 5 {
        return Ok(simplified.unbind());
    }
    let points = contour_points(py, contour)?;
    let simple = contour_points(py, &simplified)?;
    let distance = |a: Point, b: Point| {
        let dx = a.0 as f32 - b.0 as f32;
        let dy = a.1 as f32 - b.1 as f32;
        dx * dx + dy * dy
    };
    let mut selected = BTreeSet::new();
    for &p in &simple {
        let mut best = 0;
        let mut score = f32::INFINITY;
        for (i, &q) in points.iter().enumerate() {
            let d = distance(p, q);
            if d < score {
                score = d;
                best = i;
            }
        }
        selected.insert(best);
    }
    let limit = if epsilon <= 1.5 {
        150.
    } else if epsilon <= 3. {
        140.
    } else {
        130.
    };
    for i in vector_corners(points.clone(), 2, limit) {
        if !simple
            .iter()
            .any(|&p| distance(points[i], p).sqrt() as f64 <= 1.5_f64.max(epsilon * 1.2))
        {
            selected.insert(i);
        }
    }
    if selected.len() < 3 || selected.len() <= simplified.len()? {
        return Ok(simplified.unbind());
    }
    Ok(contour
        .get_item(selected.into_iter().collect::<Vec<_>>())?
        .unbind())
}

#[pyfunction]
fn vector_collinear(a: Point, b: Point, c: Point) -> bool {
    let u = (b.0 - a.0, b.1 - a.1);
    let v = (c.0 - b.0, c.1 - b.1);
    let n = u.0.hypot(u.1);
    let m = v.0.hypot(v.1);
    n < 1e-6
        || m < 1e-6
        || (u.0 * v.0 + u.1 * v.1 >= 0.
            && (u.0 * v.1 - u.1 * v.0).abs() <= 0.35_f64.to_radians().sin() * n * m)
}

#[pyfunction]
fn vector_remove_collinear(points: Vec<Point>) -> Vec<Point> {
    if points.len() < 4 {
        return points;
    }
    let mut result = VecDeque::new();
    for p in points {
        while result.len() >= 2
            && vector_collinear(result[result.len() - 2], result[result.len() - 1], p)
        {
            result.pop_back();
        }
        result.push_back(p);
    }
    while result.len() >= 4 {
        let n = result.len();
        if vector_collinear(result[n - 1], result[0], result[1]) {
            result.pop_front();
        } else if vector_collinear(result[n - 2], result[n - 1], result[0]) {
            result.pop_back();
        } else {
            break;
        }
    }
    result.into_iter().collect()
}

#[pyfunction]
fn vector_dedupe(points: Vec<Point>, min_dist: f64) -> Vec<Point> {
    if points.len() < 2 {
        return points;
    }
    let mut result = vec![points[0]];
    for p in &points[1..] {
        let q = result[result.len() - 1];
        if (p.0 - q.0).hypot(p.1 - q.1) >= min_dist {
            result.push(*p);
        }
    }
    let a = result[0];
    let b = result[result.len() - 1];
    if result.len() >= 2 && (a.0 - b.0).hypot(a.1 - b.1) < min_dist {
        result.pop();
    }
    if result.len() < 3 {
        points
    } else {
        result
    }
}

#[pyfunction]
fn vector_compress_axes(mut points: Vec<Point>, tolerance: f64) -> Vec<Point> {
    while points.len() >= 4 {
        let n = points.len();
        let found = (0..n).find(|&i| {
            let a = points[(i + n - 1) % n];
            let b = points[i];
            let c = points[(i + 1) % n];
            ((a.0 - b.0).abs() <= tolerance && (b.0 - c.0).abs() <= tolerance)
                || ((a.1 - b.1).abs() <= tolerance && (b.1 - c.1).abs() <= tolerance)
        });
        if let Some(i) = found {
            points.remove(i);
        } else {
            break;
        }
    }
    points
}

#[pyfunction]
fn vector_vertex_angle(a: Point, b: Point, c: Point) -> f64 {
    // Match NumPy float32 subtraction, norm and dot before conversion to Python float.
    let u = (a.0 as f32 - b.0 as f32, a.1 as f32 - b.1 as f32);
    let v = (c.0 as f32 - b.0 as f32, c.1 as f32 - b.1 as f32);
    let n = (u.0 * u.0 + u.1 * u.1).sqrt() as f64;
    let m = (v.0 * v.0 + v.1 * v.1).sqrt() as f64;
    if n < 1e-6 || m < 1e-6 {
        return 180.;
    }
    (((u.0 * v.0 + u.1 * v.1) as f64 / (n * m)).clamp(-1., 1.))
        .acos()
        .to_degrees()
}

#[pyfunction]
fn vector_remove_acute(mut points: Vec<Point>, min_angle: f64) -> Vec<Point> {
    let limit = min_angle.clamp(0., 180.);
    if limit <= 0. {
        return points;
    }
    while points.len() > 3 {
        let n = points.len();
        if let Some(i) = (0..n).find(|&i| {
            vector_vertex_angle(points[(i + n - 1) % n], points[i], points[(i + 1) % n]) < limit
        }) {
            points.remove(i);
        } else {
            break;
        }
    }
    points
}

#[pyfunction]
fn vector_localize(rings: Vec<Vec<Point>>, shape: (i64, i64), padding: i64) -> LocalizedRings {
    let mut coords = rings.iter().flatten();
    let Some(first) = coords.next() else {
        return (rings, shape, (0, 0));
    };
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (first.0, first.1, first.0, first.1);
    for &(x, y) in coords {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let x0 = 0.max(min_x.floor() as i64 - padding);
    let y0 = 0.max(min_y.floor() as i64 - padding);
    let x1 = (shape.1 - 1).min(max_x.ceil() as i64 + padding);
    let y1 = (shape.0 - 1).min(max_y.ceil() as i64 + padding);
    let local = rings
        .into_iter()
        .map(|r| {
            r.into_iter()
                .map(|(x, y)| (x - x0 as f64, y - y0 as f64))
                .collect()
        })
        .collect();
    (local, (y1 - y0 + 1, x1 - x0 + 1), (x0, y0))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    topology::register(m)?;
    clipboard::register(m)?;
    helpers::register(m)?;
    masks::register(m)?;
    brush::register(m)?;
    brush_ops::register(m)?;
    antialias::register(m)?;
    postprocess::register(m)?;
    m.add_function(wrap_pyfunction!(debug::vector_debug, m)?)?;
    m.add_function(wrap_pyfunction!(width::vector_width, m)?)?;
    finalize::register(m)?;
    matching::register(m)?;
    m.add_function(wrap_pyfunction!(vector_corners, m)?)?;
    m.add_function(wrap_pyfunction!(vector_adaptive, m)?)?;
    m.add_function(wrap_pyfunction!(vector_collinear, m)?)?;
    m.add_function(wrap_pyfunction!(vector_remove_collinear, m)?)?;
    m.add_function(wrap_pyfunction!(vector_dedupe, m)?)?;
    m.add_function(wrap_pyfunction!(vector_compress_axes, m)?)?;
    m.add_function(wrap_pyfunction!(vector_vertex_angle, m)?)?;
    m.add_function(wrap_pyfunction!(vector_remove_acute, m)?)?;
    m.add_function(wrap_pyfunction!(vector_localize, m)?)?;
    m.add_function(wrap_pyfunction!(extraction::vector_extract, m)?)?;
    m.add_function(wrap_pyfunction!(extraction::vector_extract_instances, m)?)?;
    Ok(())
}
