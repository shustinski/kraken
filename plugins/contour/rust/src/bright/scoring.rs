pub(super) type BrightScoreOneScoring = (String, BrightScoreOneDimensions);
pub(super) type BrightScoreOneImages<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
pub(super) type BrightScoreOneDimensions = (f64, f64, f64, f64);
pub(super) type BrightCompositeBrightness = (f64, f64, f64);
pub(super) type BrightCompositeGeometry = (f64, f64, f64, f64, f64);
pub(super) type BrightCompositeStructure = (f64, f64, f64, f64, f64, f64);
pub(super) type BrightCompositeContext = (f64, String, f64, f64, f64);
use super::candidates::*;
use super::filters::*;
use super::numeric::*;
use super::*;
use pyo3::types::PyDict;

#[pyfunction]
pub fn bright_composite(
    brightness: BrightCompositeBrightness,
    geometry: BrightCompositeGeometry,
    structure: BrightCompositeStructure,
    context: BrightCompositeContext,
) -> f64 {
    let (center_mean, local_contrast, local_peak) = brightness;
    let (area, min_area, max_area, circularity, min_circularity) = geometry;
    let (radial, edge, line, max_asym, max_edge, max_line) = structure;
    let (metal, mode, distance, annular, isolation) = context;
    let bright = bright_clip(center_mean / 255.);
    let contrast = bright_clip(local_contrast / 40.);
    let peak = bright_clip(local_peak / 255.);
    let mid = 0.5 * (min_area + max_area);
    let span = (max_area - min_area).max(1.);
    let area_norm = bright_clip(1. - ((area - mid).abs() / (span * 0.5 + 1e-6)).min(1.));
    let circ = bright_clip(circularity / min_circularity.max(0.01));
    let symmetry = bright_clip(1. - radial / max_asym.max(1e-3));
    let annular = bright_clip(annular / 40.);
    let isolated = bright_clip(isolation);
    let bonus = match mode.as_str() {
        "soft" => 5. * bright_clip(metal),
        "strict" => 3. * bright_clip(metal),
        _ => 0.,
    };
    let distance_bonus = (distance * 0.25).clamp(0., 5.);
    let edge_penalty = 30. * (edge / max_edge.max(1e-3) - 1.).max(0.);
    let line_penalty = 5. * (line / max_line.max(1e-3) - 1.).max(0.);
    let proximity = 5. * (1. - distance).max(0.);
    let core = 10. * bright
        + 8. * contrast
        + 15. * peak
        + 5. * area_norm
        + 12. * circ
        + 15. * symmetry
        + 20. * annular
        + 25. * isolated;
    (core + bonus + distance_bonus - edge_penalty - line_penalty - proximity).clamp(0., 100.)
}
#[pyfunction]
pub fn bright_hard(
    py: Python<'_>,
    center: Point,
    bbox: Bbox,
    area: f64,
    circularity: f64,
    aspect: f64,
    reason: &str,
) -> PyResult<Py<PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("center", center)?;
    kwargs.set_item("bbox", bbox)?;
    kwargs.set_item("area", area)?;
    kwargs.set_item("circularity", circularity)?;
    kwargs.set_item("aspect", aspect)?;
    for name in [
        "brightness_score",
        "local_peak_score",
        "tophat_response",
        "dog_response",
        "metal_fraction",
        "final_score",
    ] {
        kwargs.set_item(name, 0.)?;
    }
    kwargs.set_item("status", "hard_reject")?;
    kwargs.set_item("hard_reason", reason)?;
    Ok(kind(py, "BrightViaDetection")?
        .call((), Some(&kwargs))?
        .unbind())
}
fn format_value(py: Python<'_>, value: f64, spec: &str) -> PyResult<String> {
    py.import("builtins")?
        .getattr("format")?
        .call1((value, spec))?
        .extract()
}
#[pyfunction]
pub fn bright_paint(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    center: Point,
    radius: f64,
    value: f64,
    maximum: f64,
) -> PyResult<()> {
    if size(image)? == 0 {
        return Ok(());
    }
    let ratio = value * 255. / maximum.max(1.);
    let encoded = if ratio <= 0. {
        0
    } else if ratio >= 255. {
        255
    } else {
        ratio.round_ties_even() as i64
    };
    py.import("cv2")?.getattr("circle")?.call1((
        image,
        (
            center.0.round_ties_even() as i64,
            center.1.round_ties_even() as i64,
        ),
        radius.round_ties_even().max(1.) as i64,
        encoded,
        -1,
    ))?;
    Ok(())
}
#[pyfunction]
pub fn bright_score_one(
    py: Python<'_>,
    raw: &Bound<'_, PyAny>,
    images: BrightScoreOneImages<'_>,
    cfg: &Bound<'_, PyAny>,
    scoring: BrightScoreOneScoring,
    isolation: &Bound<'_, PyAny>,
    debug: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let (mode, dimensions) = scoring;
    let mode = mode.as_str();
    let (
        _gray,
        grayf,
        processed,
        processedf,
        radialf,
        _tophat,
        tophatf,
        _dog,
        dogf,
        metal_mask,
        edge_distance,
    ) = images;
    let _gray = &_gray;
    let grayf = &grayf;
    let processed = &processed;
    let processedf = &processedf;
    let radialf = &radialf;
    let _tophat = &_tophat;
    let tophatf = &tophatf;
    let _dog = &_dog;
    let dogf = &dogf;
    let metal_mask = &metal_mask;
    let edge_distance = &edge_distance;
    let (diameter, radius, min_area, max_area) = dimensions;
    let bbox = raw.getattr("bbox")?.extract::<Bbox>()?;
    let (_, _, w, h) = bbox;
    let contour = raw.getattr("contour")?;
    let center = if !contour.is_none() {
        bright_geometry_center(py, raw)?
    } else {
        bright_refine(py, grayf, raw.getattr("center")?.extract()?, diameter)?
    };
    let area = number(raw, "area")?;
    let aspect = if h > 0 {
        w as f64 / h.max(1) as f64
    } else {
        999.
    };
    let circularity = if !contour.is_none() {
        let perimeter = py
            .import("cv2")?
            .getattr("arcLength")?
            .call1((contour, true))?
            .extract::<f64>()?;
        4. * std::f64::consts::PI * area / (perimeter * perimeter + 1e-6)
    } else {
        1.
    };
    let hard = |reason: &str| bright_hard(py, center, bbox, area, circularity, aspect, reason);
    if area < min_area * 0.99 || area > max_area * 1.01 {
        return hard("size");
    }
    if aspect < number(cfg, "min_aspect")? * 0.999 || aspect > number(cfg, "max_aspect")? * 1.001 {
        return hard("aspect");
    }
    let effective = diameter.max(
        py.import("numpy")?
            .getattr("sqrt")?
            .call1((area.max(1.) * 4. / std::f64::consts::PI,))?
            .extract::<f64>()?,
    );
    let effective_radius = (effective * 0.5).max(1.);
    let center_mean = bright_mean_f32(py, grayf, center, effective)?;
    let annular = bright_center_f32(py, processedf, center, effective)?;
    if annular < number(cfg, "min_annular_contrast")? * 0.999 {
        return hard(&format!(
            "low_annular (raw={} min={})",
            format_value(py, annular, ".1f")?,
            cfg.getattr("min_annular_contrast")?.str()?.to_str()?
        ));
    }
    let max_annular = number(cfg, "max_annular_contrast")?;
    if max_annular > 0. && annular > max_annular * 1.001 {
        return hard(&format!(
            "high_annular (raw={} max={})",
            format_value(py, annular, ".1f")?,
            max_annular.into_pyobject(py)?.str()?.to_str()?
        ));
    }
    if !bright_gate(center_mean, cfg)? {
        return hard(&bright_gate_reason(py, center_mean, cfg)?);
    }
    let radial = bright_radial_f32(py, radialf, center.0, center.1, effective_radius)?;
    let edge = bright_edge_f32(
        py,
        processedf,
        center.0,
        center.1,
        radius.max(effective_radius),
    )?;
    let line = bright_line_f32(
        py,
        processedf,
        center.0,
        center.1,
        radius.max(effective_radius),
    )?;
    let distance = bright_bilinear(edge_distance, center.0, center.1)?;
    for (flag, maximum, value, prefix) in [
        (
            "hard_reject_on_asymmetry",
            "max_radial_asymmetry",
            radial,
            "asymmetry",
        ),
        ("hard_reject_on_edge", "max_edge_likeness", edge, "edge"),
        ("hard_reject_on_line", "max_line_likeness", line, "line"),
    ] {
        if cfg.getattr(flag)?.is_truthy()?
            && number(cfg, maximum)? > 0.
            && value > number(cfg, maximum)?
        {
            return hard(&format!(
                "{prefix}>{}",
                cfg.getattr(maximum)?.str()?.to_str()?
            ));
        }
    }
    let isolation_score = bright_isolation_score(
        py,
        isolation,
        center.0.round_ties_even() as i64,
        center.1.round_ties_even() as i64,
        radius.max(effective_radius).round_ties_even() as i64,
    )?;
    if isolation_score < number(cfg, "min_isolation_score")? - 1e-4 {
        return hard(&format!(
            "low_isolation (iso={})",
            format_value(py, isolation_score, ".2f")?
        ));
    }
    let metal = if mode != "disabled" {
        bright_mask_fraction(
            py,
            metal_mask,
            bright_expanded(
                center,
                diameter * 1.8,
                processed.getattr("shape")?.extract()?,
            ),
        )?
    } else {
        1.
    };
    if mode == "strict" && metal < number(cfg, "metal_fraction_min")? - 1e-4 {
        return hard(&format!(
            "metal<{}",
            cfg.getattr("metal_fraction_min")?.str()?.to_str()?
        ));
    }
    if !debug.is_none() {
        bright_paint(
            py,
            &debug.getattr("radial_symmetry")?,
            center,
            effective_radius.max(2.),
            radial,
            60.,
        )?;
        bright_paint(
            py,
            &debug.getattr("edge_likeness")?,
            center,
            effective_radius.max(2.),
            edge,
            80.,
        )?;
        bright_paint(
            py,
            &debug.getattr("line_likeness")?,
            center,
            effective_radius.max(2.),
            line,
            100.,
        )?;
    }
    let top = bright_disk_f32(py, tophatf, center, (diameter * 0.35).max(1.))?;
    let dog = bright_disk_f32(py, dogf, center, (diameter * 0.35).max(1.))?;
    let peak = 0.5 * (top + dog);
    let final_score = bright_composite(
        (center_mean, annular, peak),
        (
            area,
            min_area,
            max_area,
            circularity,
            number(cfg, "min_circularity")?,
        ),
        (
            radial,
            edge,
            line,
            number(cfg, "max_radial_asymmetry")?,
            number(cfg, "max_edge_likeness")?,
            number(cfg, "max_line_likeness")?,
        ),
        (metal, mode.to_owned(), distance, annular, isolation_score),
    );
    let minimum = number(cfg, "diameter_min")?;
    let maximum = number(cfg, "diameter_max")?;
    let out_diameter = if (maximum - minimum).abs() < 1e-6 {
        minimum
    } else {
        effective.max(minimum).min(maximum)
    };
    let bbox = bright_fixed_bbox(center, out_diameter, processed.getattr("shape")?.extract()?);
    let kwargs = PyDict::new(py);
    kwargs.set_item("center", center)?;
    kwargs.set_item("bbox", bbox)?;
    for (name, value) in [
        ("area", area),
        ("circularity", circularity),
        ("aspect", if aspect < 1000. { aspect } else { 1. }),
        ("brightness_score", center_mean),
        ("local_peak_score", peak),
        ("tophat_response", top),
        ("dog_response", dog),
        ("metal_fraction", metal),
        ("final_score", final_score),
        ("radial_asymmetry", radial),
        ("edge_likeness", edge),
        ("line_likeness", line),
        ("distance_to_edge", distance),
        ("annular_contrast", annular),
        ("isolation_score", isolation_score),
    ] {
        kwargs.set_item(name, value)?;
    }
    kwargs.set_item(
        "status",
        if final_score >= number(cfg, "min_final_score")? {
            "accepted"
        } else {
            "soft_reject"
        },
    )?;
    kwargs.set_item("hard_reason", "")?;
    Ok(kind(py, "BrightViaDetection")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bright_debug_arrays(
    py: Python<'_>,
    shape: Vec<usize>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let np = py.import("numpy")?;
    let zeros = np.getattr("zeros")?;
    let dtype = np.getattr("uint8")?;
    Ok((
        zeros.call1((&shape, &dtype))?.unbind(),
        zeros.call1((&shape, &dtype))?.unbind(),
        zeros.call1((shape, dtype))?.unbind(),
    ))
}
#[pyfunction]
pub fn bright_overlay(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    candidates: &Bound<'_, PyAny>,
    cfg: &Bound<'_, PyAny>,
    show: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let base = cv
        .getattr("cvtColor")?
        .call1((gray(py, image)?, cv.getattr("COLOR_GRAY2BGR")?))?;
    let display = if let Some(show) = show {
        show
    } else {
        cfg.getattr("show_rejected_candidates")?.is_truthy()?
    };
    for det in candidates.try_iter()? {
        let det = det?;
        let status = det.getattr("status")?.extract::<String>()?;
        if !display && status != "accepted" {
            continue;
        }
        let color = match status.as_str() {
            "soft_reject" => (0, 220, 255),
            "hard_reject" => (0, 0, 255),
            _ => (0, 220, 0),
        };
        let (x, y, w, h) = det.getattr("bbox")?.extract::<Bbox>()?;
        cv.getattr("rectangle")?
            .call1((&base, (x, y), (x + w, y + h), color, 1))?;
        let (cx, cy) = det.getattr("center")?.extract::<Point>()?;
        cv.getattr("circle")?.call1((
            &base,
            (cx.round_ties_even() as i64, cy.round_ties_even() as i64),
            (0.5 * w.max(h) as f64).round_ties_even().max(2.) as i64,
            color,
            1,
        ))?;
        let reason = det.getattr("hard_reason")?;
        if status != "accepted" && reason.is_truthy()? {
            let text = reason.str()?.to_str()?.chars().take(28).collect::<String>();
            cv.getattr("putText")?.call1((
                &base,
                text,
                (x, (y - 2).max(10)),
                cv.getattr("FONT_HERSHEY_SIMPLEX")?,
                0.35,
                color,
                1,
                cv.getattr("LINE_AA")?,
            ))?;
        }
    }
    Ok(base.unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bright_composite, m)?)?;
    m.add_function(wrap_pyfunction!(bright_hard, m)?)?;
    m.add_function(wrap_pyfunction!(bright_paint, m)?)?;
    m.add_function(wrap_pyfunction!(bright_score_one, m)?)?;
    m.add_function(wrap_pyfunction!(bright_debug_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(bright_overlay, m)?)?;
    Ok(())
}
