use pyo3::prelude::*;
use std::collections::{BTreeSet, HashSet};
type Rect = (f64, f64, f64, f64);
#[pyfunction]
fn frame_neighbors(
    current: i64,
    count: i64,
    radius: i64,
    matrix: bool,
    columns: i64,
    row_radius: i64,
) -> Vec<i64> {
    if current < 0 || current >= count {
        return Vec::new();
    }
    let mut out = vec![current];
    let mut seen = HashSet::from([current]);
    let mut add = |i: i64| {
        if i >= 0 && i < count && seen.insert(i) {
            out.push(i);
        }
    };
    for offset in 1..=radius.max(0) {
        add(current - offset);
        add(current + offset);
    }
    if matrix && columns > 0 {
        for offset in 1..=row_radius.max(0) {
            add(current - offset * columns);
            add(current + offset * columns);
        }
    }
    out
}
#[pyfunction]
fn frame_radial_order(mut indices: Vec<i64>, center: i64, columns: i64) -> Vec<i64> {
    let columns = columns.max(1);
    let (r, c) = (center.div_euclid(columns), center.rem_euclid(columns));
    indices.sort_by_key(|&i| {
        (
            (i.div_euclid(columns) - r)
                .abs()
                .max((i.rem_euclid(columns) - c).abs()),
            i,
        )
    });
    indices
}
#[pyfunction]
fn frame_intersections(
    count: i64,
    columns: i64,
    step: (i64, i64),
    rect: Rect,
    buffer: i64,
) -> Vec<i64> {
    if count <= 0 || rect.2 <= 0. || rect.3 <= 0. {
        return Vec::new();
    }
    let first_col = ((rect.0 / step.0 as f64).floor() as i64 - buffer).max(0);
    let last_col = (((rect.0 + rect.2) / step.0 as f64).floor() as i64 + buffer).min(columns - 1);
    let first_row = ((rect.1 / step.1 as f64).floor() as i64 - buffer).max(0);
    let last_row = (((rect.1 + rect.3) / step.1 as f64).floor() as i64 + buffer)
        .max(first_row)
        .min((count - 1) / columns);
    let mut out = Vec::new();
    for row in first_row..=last_row {
        for col in first_col..=last_col {
            let i = row * columns + col;
            if i < count {
                out.push(i);
            }
        }
    }
    out
}
#[pyfunction]
fn frame_at_point(
    point: (f64, f64),
    step: (i64, i64),
    size: (i64, i64),
    layout: (i64, i64),
) -> Option<i64> {
    let (x, y) = point;
    let (count, columns) = layout;
    if step.0 <= 0 || step.1 <= 0 || x < 0. || y < 0. {
        return None;
    }
    let col = (x / step.0 as f64).floor() as i64;
    let row = (y / step.1 as f64).floor() as i64;
    let i = row * columns + col;
    if col >= columns || i >= count {
        return None;
    }
    let dx = x - (col * step.0) as f64;
    let dy = y - (row * step.1) as f64;
    if dx <= size.0 as f64 && dy <= size.1 as f64 {
        Some(i)
    } else {
        None
    }
}
#[pyfunction]
fn frame_follow(
    rects: Vec<Rect>,
    viewport: Rect,
    current: Option<usize>,
    thresholds: (f64, f64),
) -> Option<usize> {
    if viewport.2 <= 0. || viewport.3 <= 0. {
        return None;
    }
    let (ratio, epsilon) = thresholds;
    let (vx, vy, vw, vh) = viewport;
    let mut current_area = 0.;
    let mut best = None;
    let mut best_area = 0.;
    let mut best_distance = f64::INFINITY;
    for (i, (x, y, w, h)) in rects.into_iter().enumerate() {
        let left = vx.max(x.min(x + w));
        let top = vy.max(y.min(y + h));
        let right = (vx + vw).min(x.max(x + w));
        let bottom = (vy + vh).min(y.max(y + h));
        let area = (right - left).max(0.) * (bottom - top).max(0.);
        if Some(i) == current {
            current_area = area;
            continue;
        }
        if area <= 0. {
            continue;
        }
        let distance = ((left + right) * 0.5 - (vx + vw * 0.5)).powi(2)
            + ((top + bottom) * 0.5 - (vy + vh * 0.5)).powi(2);
        if area > best_area + epsilon
            || ((area - best_area).abs() <= epsilon && distance < best_distance)
        {
            best = Some(i);
            best_area = area;
            best_distance = distance;
        }
    }
    if best_area > current_area * ratio + epsilon {
        best
    } else {
        None
    }
}
#[pyfunction]
fn frame_visible_indexes(
    count: i64,
    columns: i64,
    rows: (i64, i64),
    center: Option<i64>,
) -> Vec<i64> {
    let columns = columns.max(1);
    let mut indices = BTreeSet::new();
    let mut add_rows = |first: i64, last: i64| {
        for row in first..=last.min(count.div_euclid(columns)) {
            for i in row * columns..(row * columns + columns).min(count) {
                if i >= 0 {
                    indices.insert(i);
                }
            }
        }
    };
    add_rows(rows.0, rows.1);
    if let Some(center) = center {
        let row = center.div_euclid(columns);
        add_rows((row - 2).max(0), row + 2);
    }
    indices.into_iter().collect()
}
#[pyfunction]
fn frame_thumbnail_size(size: (i64, i64), maximum: i64) -> (i64, i64) {
    let (w, h) = size;
    let longest = w.max(h);
    let maximum = maximum.max(1);
    if longest <= maximum {
        return size;
    }
    let scale = maximum as f64 / longest as f64;
    (
        ((w as f64 * scale).round_ties_even() as i64).max(1),
        ((h as f64 * scale).round_ties_even() as i64).max(1),
    )
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(frame_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(frame_radial_order, m)?)?;
    m.add_function(wrap_pyfunction!(frame_intersections, m)?)?;
    m.add_function(wrap_pyfunction!(frame_at_point, m)?)?;
    m.add_function(wrap_pyfunction!(frame_follow, m)?)?;
    m.add_function(wrap_pyfunction!(frame_visible_indexes, m)?)?;
    m.add_function(wrap_pyfunction!(frame_thumbnail_size, m)?)?;
    Ok(())
}
