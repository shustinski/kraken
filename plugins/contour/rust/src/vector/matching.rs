use pyo3::prelude::*;
use pyo3::types::PyList;

#[pyfunction]
pub fn vector_match_dense(
    py: Python<'_>,
    simple: &Bound<'_, PyAny>,
    index: usize,
    dense: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let area = |c: &Bound<'_, PyAny>| -> PyResult<f64> {
        Ok(cv
            .getattr("contourArea")?
            .call1((c,))?
            .extract::<f64>()?
            .abs())
    };
    let a0 = area(simple)?;
    if a0 < 1e-9 || dense.len()? == 0 {
        return Ok(simple.clone().unbind());
    }
    if index < dense.len()? {
        let c = dense.get_item(index)?;
        if !c.is_none() && c.len()? >= 3 {
            let a1 = area(&c)?;
            if a1 > 1e-9 && (a0 - a1).abs() / a0.max(a1) <= 0.02 {
                return Ok(c.unbind());
            }
        }
    }
    let m0 = cv.getattr("moments")?.call1((simple,))?;
    let m00 = m0.get_item("m00")?.extract::<f64>()?;
    if m00 < 1e-9 {
        return Ok(simple.clone().unbind());
    }
    let x0 = m0.get_item("m10")?.extract::<f64>()? / m00;
    let y0 = m0.get_item("m01")?.extract::<f64>()? / m00;
    let mut best = simple.clone();
    let mut score = f64::INFINITY;
    for c in dense.try_iter()? {
        let c = c?;
        if c.is_none() || c.len()? < 3 {
            continue;
        }
        let a1 = area(&c)?;
        if a1 < 1e-9 || (a0 - a1).abs() / a0.max(a1) > 0.05 {
            continue;
        }
        let m = cv.getattr("moments")?.call1((&c,))?;
        let m00 = m.get_item("m00")?.extract::<f64>()?;
        if m00 < 1e-9 {
            continue;
        }
        let x = m.get_item("m10")?.extract::<f64>()? / m00;
        let y = m.get_item("m01")?.extract::<f64>()? / m00;
        let s = (x0 - x).powi(2) + (y0 - y).powi(2);
        if s < score {
            score = s;
            best = c;
        }
    }
    Ok(best.unbind())
}

#[pyfunction]
pub fn vector_suppress_vias(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let mut sorted = Vec::new();
    for polygon in polygons.try_iter()? {
        let polygon = polygon?;
        let bbox = polygon.getattr("bbox")?.extract::<(i64, i64, i64, i64)>()?;
        let area = polygon.getattr("area")?.extract::<f64>()?;
        let perimeter = polygon.getattr("perimeter")?.extract::<f64>()?;
        sorted.push(((area, perimeter, bbox.0, bbox.1), bbox, polygon));
    }
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut boxes = Vec::<(i64, i64, i64, i64)>::new();
    let result = PyList::empty(py);
    for (_, a, polygon) in sorted {
        if boxes
            .iter()
            .any(|b| a.0 < b.0 + b.2 && a.0 + a.2 > b.0 && a.1 < b.1 + b.3 && a.1 + a.3 > b.1)
        {
            continue;
        }
        boxes.push(a);
        let clone = polygon.call_method0("clone")?;
        clone.setattr("id", boxes.len())?;
        clone.setattr("parent_id", py.None())?;
        result.append(clone)?;
    }
    Ok(result.into_any().unbind())
}

#[pyfunction]
pub fn vector_fixed_via(
    bbox: (i64, i64, i64, i64),
    widths: Vec<i64>,
    heights: Vec<i64>,
) -> Option<(i64, i64, i64, i64)> {
    if widths.is_empty() || heights.is_empty() {
        return if widths.is_empty() && heights.is_empty() {
            Some(bbox)
        } else {
            None
        };
    }
    let mut best = None;
    let mut best_score = f64::INFINITY;
    for (w, h) in widths.into_iter().zip(heights) {
        let actual = bbox.2 as f64 / bbox.3.max(1) as f64;
        let target = w as f64 / h.max(1) as f64;
        if (bbox.2 - w).abs() > 2.max((w as f64 * 0.25).round_ties_even() as i64)
            || (bbox.3 - h).abs() > 2.max((h as f64 * 0.25).round_ties_even() as i64)
            || (actual - target).abs() / target.max(1e-6) > 0.15
        {
            continue;
        }
        let score = (bbox.2 - w).abs() as f64 / w.max(1) as f64
            + (bbox.3 - h).abs() as f64 / h.max(1) as f64;
        if score < best_score {
            best_score = score;
            best = Some((w, h));
        }
    }
    best.map(|(w, h)| {
        (
            (bbox.0 as f64 + bbox.2 as f64 / 2. - w as f64 / 2.).round_ties_even() as i64,
            (bbox.1 as f64 + bbox.3 as f64 / 2. - h as f64 / 2.).round_ties_even() as i64,
            w.max(1),
            h.max(1),
        )
    })
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_match_dense, m)?)?;
    m.add_function(wrap_pyfunction!(vector_suppress_vias, m)?)?;
    m.add_function(wrap_pyfunction!(vector_fixed_via, m)?)?;
    Ok(())
}
