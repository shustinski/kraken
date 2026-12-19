use pyo3::{prelude::*, types::PyDict};
fn number(o: &Bound<'_, PyAny>, key: &str) -> PyResult<f64> {
    o.getattr(key)?.extract()
}
fn optional(o: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    let v = o.getattr(key)?;
    if v.is_none() {
        Ok(default)
    } else {
        v.extract()
    }
}
#[pyfunction]
pub fn via_size_limits(s: &Bound<'_, PyAny>, span: f64) -> PyResult<(f64, f64, f64, f64)> {
    if !span.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Via expected span must be finite",
        ));
    }
    let widths: Vec<f64> = s.getattr("fixed_via_widths")?.extract()?;
    let heights: Vec<f64> = s.getattr("fixed_via_heights")?.extract()?;
    if widths.iter().chain(&heights).any(|v| !v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Via sizes must be finite",
        ));
    }
    if s.getattr("via_size_mode")?.extract::<String>()? == "fixed"
        && !widths.is_empty()
        && !heights.is_empty()
    {
        let widths: Vec<f64> = widths.into_iter().filter(|v| v.trunc() > 0.).collect();
        let heights: Vec<f64> = heights.into_iter().filter(|v| v.trunc() > 0.).collect();
        if widths.is_empty() || heights.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min() iterable argument is empty",
            ));
        }
        return Ok((
            (widths.iter().copied().fold(f64::INFINITY, f64::min) * 0.45).max(1.),
            widths.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 1.65,
            (heights.iter().copied().fold(f64::INFINITY, f64::min) * 0.45).max(1.),
            heights.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 1.65,
        ));
    }
    let minw = number(s, "min_via_width")?;
    let minh = number(s, "min_via_height")?;
    Ok((
        if minw > 0. {
            minw
        } else {
            (span * 0.35).max(2.)
        },
        optional(s, "max_via_width", (span * 3.5).max(12.))?,
        if minh > 0. {
            minh
        } else {
            (span * 0.35).max(2.)
        },
        optional(s, "max_via_height", (span * 3.5).max(12.))?,
    ))
}
#[pyfunction]
fn via_candidate_radii(s: &Bound<'_, PyAny>, span: f64) -> PyResult<Vec<i64>> {
    if !span.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Via expected span must be finite",
        ));
    }
    let widths: Vec<f64> = s.getattr("fixed_via_widths")?.extract()?;
    let heights: Vec<f64> = s.getattr("fixed_via_heights")?.extract()?;
    if widths.iter().chain(&heights).any(|v| !v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Via sizes must be finite",
        ));
    }
    let mut diameters: Vec<f64> = widths
        .into_iter()
        .zip(heights)
        .filter(|(w, h)| w.trunc() > 0. && h.trunc() > 0.)
        .map(|(w, h)| (w + h) / 2.)
        .collect();
    if diameters.is_empty() {
        let (a, b, c, d) = via_size_limits(s, span)?;
        let lo = a.min(c).min(span * 0.75).max(3.);
        let hi = b.min(d).min(span * 1.55).max(lo);
        if hi - lo < 2. {
            diameters.push(span);
        } else {
            let step = (span * 0.18).max(1.);
            let mut v = lo;
            while v <= hi + 0.5 {
                diameters.push(v);
                let next = v + step;
                if next <= v {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Invalid via radius range",
                    ));
                }
                v = next;
            }
        }
    }
    let mut radii: Vec<i64> = diameters
        .into_iter()
        .map(|d| (d / 2.).round_ties_even().max(2.) as i64)
        .collect();
    if radii.is_empty() {
        radii.push((span / 2.).round_ties_even().max(2.) as i64);
    }
    radii.sort_unstable();
    radii.dedup();
    Ok(radii)
}
#[pyfunction]
fn via_rejection_reason(
    w: f64,
    h: f64,
    roundness: f64,
    s: &Bound<'_, PyAny>,
    span: f64,
) -> PyResult<&'static str> {
    if w <= 0. || h <= 0. {
        return Ok("empty_geometry");
    }
    let (a, b, c, d) = via_size_limits(s, span)?;
    if w < a {
        return Ok("min_via_width");
    }
    if w > b {
        return Ok("max_via_width");
    }
    if h < c {
        return Ok("min_via_height");
    }
    if h > d {
        return Ok("max_via_height");
    }
    let aspect = w / h.max(1.);
    let min = number(s, "min_aspect_ratio")?;
    let min = if min > 0. { min } else { 0.25 };
    let max = optional(s, "max_aspect_ratio", 4.)?;
    Ok(if aspect < min {
        "min_aspect_ratio"
    } else if aspect > max {
        "max_aspect_ratio"
    } else if roundness < number(s, "via_min_roundness")? {
        "roundness"
    } else {
        ""
    })
}
#[pyfunction]
fn via_filter_candidate<'py>(
    py: Python<'py>,
    candidate: &Bound<'py, PyAny>,
    s: &Bound<'py, PyAny>,
    span: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let w = number(candidate, "width")?.max(1.);
    let h = number(candidate, "height")?.max(1.);
    let round = number(candidate, "roundness")?;
    let mut reason = via_rejection_reason(w, h, round, s, span)?;
    if reason.is_empty() {
        let mincontrast = number(s, "via_min_contrast")?.max(0.);
        let minedge = number(s, "via_min_edge_coverage")?.min(1.).clamp(0., 1.);
        let coverage = (round / 100.).min(1.).clamp(0., 1.);
        if mincontrast > 0. && number(candidate, "contrast")? < mincontrast {
            reason = "low_contrast";
        } else if minedge > 0. && coverage < minedge {
            reason = "low_edge_coverage";
        } else if number(candidate, "score")? < number(s, "via_min_score")? {
            reason = "low_score";
        }
    }
    let kw = PyDict::new(py);
    for key in [
        "center_x",
        "center_y",
        "score",
        "roundness",
        "contrast",
        "edge_strength",
    ] {
        kw.set_item(key, number(candidate, key)?)?;
    }
    kw.set_item("source", candidate.getattr("source")?)?;
    kw.set_item("width", w)?;
    kw.set_item("height", h)?;
    kw.set_item("reason", reason)?;
    py.import("contour.application.use_cases.processing._core_parts.build_via_vectorization_mask")?
        .getattr("_ViaCandidate")?
        .call((), Some(&kw))
}
#[pyfunction]
fn via_rendered_size(candidate: &Bound<'_, PyAny>, s: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let widths: Vec<f64> = s.getattr("fixed_via_widths")?.extract()?;
    let heights: Vec<f64> = s.getattr("fixed_via_heights")?.extract()?;
    if widths.iter().chain(&heights).any(|v| !v.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Via sizes must be finite",
        ));
    }
    let w = number(candidate, "width")?;
    let h = number(candidate, "height")?;
    if s.getattr("via_size_mode")?.extract::<String>()? == "fixed"
        && !widths.is_empty()
        && !heights.is_empty()
    {
        let mut best = None;
        let mut error = f64::INFINITY;
        for (a, b) in widths.into_iter().zip(heights) {
            let e = (a - w).abs() / a.max(1.) + (b - h).abs() / b.max(1.);
            if best.is_none() || e < error {
                best = Some((a, b));
                error = e;
            }
        }
        return Ok(best.unwrap());
    }
    Ok((w.max(2.), h.max(2.)))
}
#[pyfunction]
fn via_render_candidates<'py>(
    py: Python<'py>,
    shape: Vec<usize>,
    candidates: &Bound<'py, pyo3::types::PyList>,
    s: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if shape.len() < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected image shape",
        ));
    }
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let mask = np.call_method("zeros", ((shape[0], shape[1]),), Some(&kw))?;
    for c in candidates.iter() {
        let (w, h) = via_rendered_size(&c, s)?;
        let center = (
            number(&c, "center_x")?.round_ties_even() as i64,
            number(&c, "center_y")?.round_ties_even() as i64,
        );
        let axes = (
            (w / 2.).round_ties_even().max(1.) as i64,
            (h / 2.).round_ties_even().max(1.) as i64,
        );
        let kw = PyDict::new(py);
        kw.set_item("thickness", -1)?;
        kw.set_item("lineType", cv.getattr("LINE_8")?)?;
        cv.call_method(
            "ellipse",
            (&mask, center, axes, 0., 0., 360., 255),
            Some(&kw),
        )?;
    }
    Ok(mask)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_size_limits, m)?)?;
    m.add_function(wrap_pyfunction!(via_candidate_radii, m)?)?;
    m.add_function(wrap_pyfunction!(via_rejection_reason, m)?)?;
    m.add_function(wrap_pyfunction!(via_filter_candidate, m)?)?;
    m.add_function(wrap_pyfunction!(via_rendered_size, m)?)?;
    m.add_function(wrap_pyfunction!(via_render_candidates, m)?)?;
    Ok(())
}
