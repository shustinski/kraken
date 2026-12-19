pub(super) type ViaScoreOneAcceptance = (Vec<i64>, bool);
pub(super) type ViaScoreOneGeometry = (isize, isize, i64, (i64, i64));
pub(super) type ViaScoreOneGradients<'py> =
    (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
use pyo3::{prelude::*, types::PyDict};
#[pyfunction]
pub(super) fn via_score_one<'py>(
    py: Python<'py>,
    patch: &Bound<'py, PyAny>,
    geometry: ViaScoreOneGeometry,
    hyp: &str,
    config: &Bound<'py, PyAny>,
    gradients: ViaScoreOneGradients<'_>,
    acceptance: ViaScoreOneAcceptance,
) -> PyResult<Py<PyAny>> {
    let (allowed, enforce) = acceptance;
    let (pcx, pcy, d, offset) = geometry;
    let (gx, gy, magnitude) = gradients;
    let gx = &gx;
    let gy = &gy;
    let magnitude = &magnitude;
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let shape = patch.getattr("shape")?;
    let h = shape.get_item(0)?.extract::<usize>()?;
    let w = shape.get_item(1)?.extract::<usize>()?;
    if pcx < 0 || pcy < 0 || pcx as usize >= w || pcy as usize >= h {
        return Ok(py.None());
    }
    let (segment, rejection) = super::structure::via_segment_candidate(
        py,
        patch,
        (pcx as usize, pcy as usize),
        (d, offset),
        hyp,
        config,
        enforce,
    )?;
    if !rejection.is_none(py) {
        return Ok(rejection);
    }
    if segment.is_none(py) {
        return Ok(py.None());
    }
    let segment = segment.bind(py);
    let value = |key: &str| -> PyResult<f64> { segment.getattr(key)?.extract() };
    let setting = |key: &str| -> PyResult<f64> { config.getattr(key)?.extract() };
    let median = value("median")?;
    let contrast = value("contrast")?;
    let prominence = value("prominence")?;
    let area = value("area")?;
    let contour = segment.getattr("contour")?;
    let detection = py
        .import("contour.vision.via_detection.result")?
        .getattr("ViaDetection")?;
    let make = |x: f64,
                y: f64,
                compact: f64,
                aspect: f64,
                reason: Option<String>,
                score: f64,
                features: Option<&Bound<'py, PyDict>>,
                size: i64|
     -> PyResult<Py<PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("x", x + offset.0 as f64)?;
        kw.set_item("y", y + offset.1 as f64)?;
        kw.set_item(
            "bbox",
            (
                ((x + offset.0 as f64) - size as f64 * 0.5).round_ties_even() as i64,
                ((y + offset.1 as f64) - size as f64 * 0.5).round_ties_even() as i64,
                size,
                size,
            ),
        )?;
        kw.set_item("score", score)?;
        kw.set_item("diameter_estimate", d as f64)?;
        kw.set_item("contrast", contrast)?;
        kw.set_item("prominence", prominence)?;
        kw.set_item("compactness", compact)?;
        kw.set_item("aspect", aspect)?;
        kw.set_item("polarity_hypothesis", hyp)?;
        kw.set_item("reject_reason", reason)?;
        if let Some(f) = features {
            kw.set_item("features", f)?;
        }
        Ok(detection.call((), Some(&kw))?.unbind())
    };
    let eq = if hyp == "ring_light_ring" || hyp == "ring_dark_ring" {
        2. * cv
            .call_method1("minEnclosingCircle", (&contour,))?
            .get_item(1)?
            .extract::<f64>()?
    } else {
        2. * (area.max(1.) / std::f64::consts::PI).sqrt()
    };
    let tolerance = config
        .call_method0("effective_size_tolerance")?
        .extract::<f64>()?;
    let re = (d as f64).max(1.);
    if enforce && (eq - d as f64).abs() / re > tolerance {
        return make(
            pcx as f64,
            pcy as f64,
            0.,
            0.,
            Some(format!("hard:size_mismatch(eq={eq:.1},d={d})")),
            0.,
            None,
            d.max(1),
        );
    }
    let weighted = super::structure::via_refine_center(
        py,
        patch,
        &segment.getattr("component_mask")?,
        pcx as f64,
        pcy as f64,
        median,
        hyp,
    )?;
    let stats = segment.getattr("component_stats")?;
    let rect = cv.call_method1("minAreaRect", (&contour,))?;
    let center = component_center(&cv, &contour, &rect, &stats, weighted)?;
    let (fcx, fcy) = center;
    let drift = (fcx - pcx as f64).hypot(fcy - pcy as f64);
    let maxdrift = setting("max_center_drift_ratio")? * re;
    if enforce && drift > maxdrift {
        return make(
            fcx,
            fcy,
            0.,
            0.,
            Some(format!("hard:center_drift({drift:.1}>{maxdrift:.1})")),
            0.,
            None,
            d.max(1),
        );
    }
    let (wr, hr) = rect.get_item(1)?.extract::<(f64, f64)>()?;
    let aspect = if wr < 1e-3 || hr < 1e-3 {
        1.
    } else {
        wr.max(hr) / (wr.min(hr) + 1e-6)
    };
    let perimeter = cv
        .call_method1("arcLength", (&contour, true))?
        .extract::<f64>()?
        + 1e-3;
    let circularity = if perimeter > 0. {
        (4. * std::f64::consts::PI * area.max(1.) / (perimeter * perimeter))
            .max(0.)
            .clamp(0., 1.)
    } else {
        0.
    };
    let fill = if wr * hr > 1e-6 {
        4. * area / (wr * hr + 1e-6)
    } else {
        0.
    };
    let compact = 0.5 * fill.min(1.)
        + 0.5 * (area / (std::f64::consts::PI * (d as f64 * 0.5).powi(2) + 1e-3)).min(1.);
    let reject = if enforce && compact < setting("min_compactness")? {
        Some("hard:compact")
    } else if enforce && circularity < setting("min_circularity")? {
        Some("hard:circularity")
    } else if enforce && aspect > setting("max_elongation")? {
        Some("hard:elongation")
    } else {
        None
    };
    if let Some(reason) = reject {
        return make(
            fcx,
            fcy,
            compact,
            aspect,
            Some(reason.to_owned()),
            0.,
            None,
            d.max(1),
        );
    }
    let (coherence, snr, sharpness) = super::structure::via_local_structure(
        py,
        (gx.clone(), gy.clone(), magnitude.clone()),
        (fcx, fcy),
        d as f64,
        contrast,
    )?;
    if enforce && coherence > setting("max_line_coherence")? {
        return make(
            fcx,
            fcy,
            compact,
            aspect,
            Some(format!("hard:line_coherence({coherence:.2})")),
            0.,
            None,
            d.max(1),
        );
    }
    if enforce && sharpness < setting("min_edge_sharpness")? {
        return make(
            fcx,
            fcy,
            compact,
            aspect,
            Some(format!("hard:diffuse_spot({sharpness:.2})")),
            0.,
            None,
            d.max(1),
        );
    }
    let ix = (fcx.round_ties_even() as isize).clamp(0, w as isize - 1) as usize;
    let iy = (fcy.round_ties_even() as isize).clamp(0, h as isize - 1) as usize;
    let radius = (d.div_euclid(3)).max(1) as usize;
    let ys = iy.saturating_sub(radius);
    let ye = (h - 1).min(iy + radius);
    let xs = ix.saturating_sub(radius);
    let xe = (w - 1).min(ix + radius);
    use pyo3::types::PySlice;
    let center_value = patch.get_item((iy, ix))?.extract::<f64>()?;
    let mean = |v: Bound<'py, PyAny>| -> PyResult<f64> { np.call_method1("mean", (v,))?.extract() };
    let left = if ix > xs {
        mean(patch.get_item((iy, PySlice::new(py, xs as isize, ix as isize, 1)))?)?
    } else {
        center_value
    };
    let right = if ix < xe {
        mean(patch.get_item((iy, PySlice::new(py, ix as isize, (xe + 1) as isize, 1)))?)?
    } else {
        center_value
    };
    let up = if iy > ys {
        mean(patch.get_item((PySlice::new(py, ys as isize, iy as isize, 1), ix))?)?
    } else {
        center_value
    };
    let down = if iy < ye {
        mean(patch.get_item((PySlice::new(py, iy as isize, ye as isize, 1), ix))?)?
    } else {
        center_value
    };
    let border = ((left - right).abs() + (up - down).abs()) / 255.;
    if setting("max_elongation")? + 0.1 == 0.0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "float division by zero",
        ));
    }
    let line = ((aspect - 1.).max(0.) / (setting("max_elongation")? + 0.1))
        .min(1.)
        .max(super::scale(coherence, 0.30, 0.80));
    let features = PyDict::new(py);
    for (k, v) in [
        ("center_brightness", center_value),
        ("contrast", contrast),
        ("prominence", prominence),
        ("diameter", d as f64),
        ("equivalent_diameter", eq),
        ("center_drift", drift),
        ("compactness", compact),
        ("circularity", circularity),
        ("aspect", aspect),
        ("line_coherence", coherence),
        ("edge_snr", snr),
        ("edge_sharpness", sharpness),
        ("border_imbalance", border),
        ("line_likeness", line),
        ("binarization_threshold", value("binarization_threshold")?),
    ] {
        features.set_item(k, v)?;
    }
    let obj = py
        .import("types")?
        .getattr("SimpleNamespace")?
        .call((), Some(&features))?;
    let metrics = super::via_candidate_score(py, &obj, config, allowed, line)?;
    let score = metrics.get_item("final_score")?.unwrap().extract::<f64>()?;
    features.update(metrics.as_mapping())?;
    make(fcx, fcy, compact, aspect, None, score, Some(&features), d)
}
fn component_center(
    cv: &Bound<'_, PyModule>,
    contour: &Bound<'_, PyAny>,
    rect: &Bound<'_, PyAny>,
    stats: &Bound<'_, PyAny>,
    weighted: (f64, f64),
) -> PyResult<(f64, f64)> {
    let left = stats.get_item(0)?.extract::<f64>()?;
    let top = stats.get_item(1)?.extract::<f64>()?;
    let width = stats.get_item(2)?.extract::<f64>()?;
    let height = stats.get_item(3)?.extract::<f64>()?;
    let rectcenter = rect.get_item(0)?.extract::<(f64, f64)>()?;
    let circle = cv
        .call_method1("minEnclosingCircle", (contour,))?
        .get_item(0)?
        .extract::<(f64, f64)>()?;
    let mut xs = [left + 0.5 * (width - 1.).max(0.), rectcenter.0, circle.0];
    let mut ys = [top + 0.5 * (height - 1.).max(0.), rectcenter.1, circle.1];
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    let center = if (xs[1] - weighted.0).hypot(ys[1] - weighted.1) < 0.5 {
        weighted
    } else {
        (
            0.70 * xs[1] + 0.30 * weighted.0,
            0.70 * ys[1] + 0.30 * weighted.1,
        )
    };
    Ok(center)
}

#[pyfunction]
fn via_component_center(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    stats: &Bound<'_, PyAny>,
    weighted: (f64, f64),
) -> PyResult<(f64, f64)> {
    let cv = py.import("cv2")?;
    let rect = cv.call_method1("minAreaRect", (contour,))?;
    component_center(&cv, contour, &rect, stats, weighted)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_component_center, m)?)?;
    m.add_function(wrap_pyfunction!(via_score_one, m)?)?;
    Ok(())
}
