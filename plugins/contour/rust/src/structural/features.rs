use super::{cast, structural_map, zeros};
use pyo3::{prelude::*, types::PyDict};
#[pyfunction]
fn structural_tensor<'py>(
    py: Python<'py>,
    gx: &Bound<'py, PyAny>,
    gy: &Bound<'py, PyAny>,
    sigma: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let xx = cv.call_method1(
        "GaussianBlur",
        (np.call_method1("multiply", (gx, gx))?, (0, 0), sigma),
    )?;
    let yy = cv.call_method1(
        "GaussianBlur",
        (np.call_method1("multiply", (gy, gy))?, (0, 0), sigma),
    )?;
    let xy = cv.call_method1(
        "GaussianBlur",
        (np.call_method1("multiply", (gx, gy))?, (0, 0), sigma),
    )?;
    let trace = np.call_method1("add", (&xx, &yy))?;
    let diff = np.call_method1("subtract", (&xx, &yy))?;
    let twice = np.call_method1("multiply", (2., &xy))?;
    let delta = cv.call_method1("magnitude", (&diff, &twice))?;
    let max = np.call_method1("multiply", (0.5, np.call_method1("add", (&trace, &delta))?))?;
    let coherence = cast(
        &np,
        &np.call_method1(
            "divide",
            (delta, np.call_method1("maximum", (trace, 1e-6))?),
        )?,
        "float32",
    )?;
    let coherence = np.call_method1("clip", (coherence, 0., 1.))?;
    let angle = np.call_method1(
        "multiply",
        (
            0.5,
            cast(&np, &np.call_method1("arctan2", (twice, diff))?, "float32")?,
        ),
    )?;
    let angle = cast(
        &np,
        &np.call_method1(
            "where",
            (np.call_method1("less_equal", (max, 1e-6))?, 0., angle),
        )?,
        "float32",
    )?;
    Ok((angle, coherence))
}
#[pyfunction]
fn structural_scales(c: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let step = if c.getattr("variant")?.extract::<String>()? == "s4" {
        1.35
    } else {
        1.6
    };
    let mut scale = c.getattr("ridge_scale_min")?.extract::<f64>()?;
    let min = scale;
    let limit = c.getattr("ridge_scale_max")?.extract::<f64>()?;
    if !scale.is_finite() || !limit.is_finite() || scale <= 0. {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Ridge scales must be finite and positive",
        ));
    }
    let mut out = Vec::new();
    while scale <= limit + 1e-6 {
        out.push(scale);
        let next = scale * step;
        if next <= scale {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Ridge scale does not advance",
            ));
        }
        scale = next;
    }
    if out.is_empty() {
        out.push(min);
    }
    if *out.last().unwrap() < limit - 1e-3 {
        out.push(limit);
    }
    Ok(out)
}
#[pyfunction]
fn structural_hessian<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    sigma: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let b = cv.call_method1("GaussianBlur", (source, (0, 0), sigma.max(0.4)))?;
    let kw = PyDict::new(py);
    kw.set_item("ksize", 3)?;
    let derivative = |a: &Bound<'py, PyAny>, x: i32, y: i32| {
        cv.call_method("Sobel", (a, cv.getattr("CV_32F")?, x, y), Some(&kw))
    };
    let x = derivative(&b, 1, 0)?;
    let y = derivative(&b, 0, 1)?;
    let xx = np.call_method1("multiply", (derivative(&x, 1, 0)?, sigma * sigma))?;
    let xy = np.call_method1("multiply", (derivative(&x, 0, 1)?, sigma * sigma))?;
    let yy = np.call_method1("multiply", (derivative(&y, 0, 1)?, sigma * sigma))?;
    let delta = cv.call_method1(
        "magnitude",
        (
            np.call_method1("subtract", (&xx, &yy))?,
            np.call_method1("multiply", (2., &xy))?,
        ),
    )?;
    let trace = np.call_method1("add", (&xx, &yy))?;
    let pos = np.call_method1("multiply", (0.5, np.call_method1("add", (&trace, &delta))?))?;
    let neg = np.call_method1(
        "multiply",
        (0.5, np.call_method1("subtract", (&trace, &delta))?),
    )?;
    let pick = np.call_method1(
        "greater_equal",
        (
            np.call_method1("abs", (&pos,))?,
            np.call_method1("abs", (&neg,))?,
        ),
    )?;
    let across = np.call_method1("where", (&pick, &pos, &neg))?;
    let along = np.call_method1("where", (&pick, &neg, &pos))?;
    let astr = np.call_method1("abs", (&across,))?;
    let lstr = np.call_method1("abs", (&along,))?;
    let rb = np.call_method1(
        "divide",
        (&lstr, np.call_method1("maximum", (&astr, 1e-6))?),
    )?;
    let norm = cv.call_method1("magnitude", (&across, &along))?;
    let c = np
        .call_method1("percentile", (&norm, 90.))?
        .extract::<f64>()?
        .max(1e-3);
    let first = np.call_method1(
        "exp",
        (np.call_method1(
            "divide",
            (
                np.call_method1("negative", (np.call_method1("multiply", (&rb, &rb))?,))?,
                0.5 * 0.5,
            ),
        )?,),
    )?;
    let second = np.call_method1(
        "subtract",
        (
            1.,
            np.call_method1(
                "exp",
                (np.call_method1(
                    "divide",
                    (
                        np.call_method1(
                            "negative",
                            (np.call_method1("multiply", (&norm, &norm))?,),
                        )?,
                        c * c,
                    ),
                )?,),
            )?,
        ),
    )?;
    let response = np.call_method1("multiply", (first, second))?;
    let valid = np.call_method1(
        "logical_and",
        (
            np.call_method1("less", (&across, 0.))?,
            np.call_method1("greater", (astr, lstr))?,
        ),
    )?;
    let response = cast(
        &np,
        &np.call_method1("where", (valid, response, 0.))?,
        "float32",
    )?;
    let ay = np.call_method1("subtract", (across, xx))?;
    let fallback = np.call_method1(
        "less",
        (
            np.call_method1(
                "add",
                (
                    np.call_method1("abs", (&xy,))?,
                    np.call_method1("abs", (&ay,))?,
                ),
            )?,
            1e-6,
        ),
    )?;
    let ax = np.call_method1("where", (&fallback, 1., xy))?;
    let ay = np.call_method1("where", (fallback, 0., ay))?;
    let orientation = cast(
        &np,
        &np.call_method1("arctan2", (ax, np.call_method1("negative", (ay,))?))?,
        "float32",
    )?;
    Ok((response, orientation))
}
#[pyfunction]
fn structural_ridges<'py>(
    py: Python<'py>,
    denoised: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let np = py.import("numpy")?;
    let source = cast(&np, denoised, "float32")?;
    let mut response = zeros(py, &source, "float32")?;
    let mut orientation = zeros(py, &source, "float32")?;
    for sigma in structural_scales(c)? {
        let (r, o) = structural_hessian(py, &source, sigma)?;
        let stronger = np.call_method1("greater", (&r, &response))?;
        response = cast(
            &np,
            &np.call_method1("where", (&stronger, r, response))?,
            "float32",
        )?;
        orientation = cast(
            &np,
            &np.call_method1("where", (stronger, o, orientation))?,
            "float32",
        )?;
    }
    let peak = if response.getattr("size")?.extract::<usize>()? > 0 {
        np.call_method1("percentile", (&response, 99.5))?
            .extract::<f64>()?
    } else {
        0.
    };
    let confidence = cast(
        &np,
        &np.call_method1(
            "clip",
            (
                np.call_method1("divide", (&response, peak.max(1e-6)))?,
                0.,
                1.,
            ),
        )?,
        "float32",
    )?;
    Ok((response, orientation, confidence))
}
#[pyfunction]
fn structural_rim<'py>(
    py: Python<'py>,
    denoised: &Bound<'py, PyAny>,
    magnitude: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let f = cast(&np, denoised, "float32")?;
    let bg = cv.call_method1("GaussianBlur", (&f, (0, 0), 6.))?;
    let relief = np.call_method1("maximum", (np.call_method1("subtract", (f, bg))?, 0.))?;
    cast(
        &np,
        &np.call_method1(
            "multiply",
            (
                relief,
                structural_map(py, magnitude, "unit_range", &PyDict::new(py))?,
            ),
        )?,
        "float32",
    )
}
#[pyfunction]
pub(super) fn structural_extract<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let sigma = c.getattr("smoothing_sigma")?.extract::<f64>()?.max(0.1);
    let os = c.getattr("orientation_smoothing_scale")?.extract::<f64>()?;
    let denoised = cv.call_method1("GaussianBlur", (gray, (0, 0), sigma))?;
    let gx = cv.call_method1("Scharr", (&denoised, cv.getattr("CV_32F")?, 1, 0))?;
    let gy = cv.call_method1("Scharr", (&denoised, cv.getattr("CV_32F")?, 0, 1))?;
    let magnitude = cv.call_method1("magnitude", (&gx, &gy))?;
    let (o, coherence) = structural_tensor(py, &gx, &gy, os)?;
    let (r, ro, rc) = structural_ridges(py, &denoised, c)?;
    let oriented = np.call_method1(
        "abs",
        (np.call_method1(
            "add",
            (
                np.call_method1("multiply", (&gx, np.call_method1("cos", (&o,))?))?,
                np.call_method1("multiply", (&gy, np.call_method1("sin", (&o,))?))?,
            ),
        )?,),
    )?;
    let rim = structural_rim(py, &denoised, &magnitude)?;
    let persistent = cv.call_method1("GaussianBlur", (&oriented, (0, 0), (os * 0.5).max(1.)))?;
    let kw = PyDict::new(py);
    for (k, v) in [
        ("denoised", denoised),
        ("gradient_x", gx),
        ("gradient_y", gy),
        ("magnitude", magnitude),
        ("structure_orientation", o),
        ("coherence", coherence),
        ("ridge_response", r),
        ("ridge_orientation", ro),
        ("ridge_confidence", rc),
        ("oriented_gradient", oriented),
        ("rim_response", rim),
        ("persistent_edge", persistent),
    ] {
        kw.set_item(k, v)?;
    }
    py.import(
        "contour.vision.metal_recovery.structural_watershed_parts.extract_structural_features",
    )?
    .getattr("_StructuralFeatures")?
    .call((), Some(&kw))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_build_features, m)?)?;
    m.add_function(wrap_pyfunction!(structural_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(structural_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(structural_scales, m)?)?;
    m.add_function(wrap_pyfunction!(structural_ridges, m)?)?;
    m.add_function(wrap_pyfunction!(structural_rim, m)?)?;
    m.add_function(wrap_pyfunction!(structural_extract, m)?)?;
    Ok(())
}
#[pyfunction]
fn structural_build_features<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    smooth: f64,
    orientation_smooth: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let module = py.import("contour.vision.metal_recovery.features")?;
    let source = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (gray,))?;
    let smooth = if smooth.is_nan() {
        8.
    } else {
        smooth.clamp(0.1, 8.)
    };
    let os = if orientation_smooth.is_nan() {
        16.
    } else {
        orientation_smooth.clamp(0.1, 16.)
    };
    let key = (module.call_method1("_signature", (&source,))?, smooth, os);
    let cache = module.getattr("_FEATURE_CACHE")?.cast_into::<PyDict>()?;
    if let Some(hit) = cache.get_item(&key)? {
        return Ok(hit);
    }
    let start = std::time::Instant::now();
    let kw = PyDict::new(py);
    kw.set_item("smoothing_sigma", smooth)?;
    kw.set_item("orientation_smoothing_scale", os)?;
    let config=py.import("contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config")?.call_method("clamped_structural_watershed_config",(),Some(&kw))?;
    let structural = structural_extract(py, &source, &config)?;
    let normalized = |name: &str| {
        structural_map(
            py,
            &structural.getattr(name)?,
            "normalized",
            &PyDict::new(py),
        )
    };
    let magnitude = normalized("magnitude")?;
    let oriented = normalized("oriented_gradient")?;
    let persistent = normalized("persistent_edge")?;
    let rim = normalized("rim_response")?;
    let boundary = np.call_method1(
        "add",
        (
            np.call_method1(
                "add",
                (
                    np.call_method1(
                        "add",
                        (
                            np.call_method1("multiply", (0.35, &magnitude))?,
                            np.call_method1("multiply", (0.35, &oriented))?,
                        ),
                    )?,
                    np.call_method1("multiply", (0.2, &persistent))?,
                ),
            )?,
            np.call_method1("multiply", (0.1, &rim))?,
        ),
    )?;
    let boundary = cast(
        &np,
        &np.call_method1("clip", (boundary, 0., 1.))?,
        "float32",
    )?;
    let denoised = structural.getattr("denoised")?;
    let background = cv.call_method1("GaussianBlur", (&denoised, (0, 0), (6. * smooth).max(3.)))?;
    let contrast = structural_map(
        py,
        &cv.call_method1("absdiff", (&denoised, background))?,
        "normalized",
        &PyDict::new(py),
    )?;
    let watershed = py.import("contour.vision.metal_recovery.gradient_watershed")?;
    let kw = PyDict::new(py);
    kw.set_item("smoothing_sigma", smooth)?;
    let config = watershed
        .getattr("GradientWatershedConfig")?
        .call((), Some(&kw))?;
    let kw = PyDict::new(py);
    kw.set_item("check_presence", false)?;
    let seeds = watershed.call_method("build_conductor_seeds", (&source, config), Some(&kw))?;
    let (core, substrate) = if seeds.is_none() {
        (
            zeros(py, &source, "float32")?,
            zeros(py, &source, "float32")?,
        )
    } else {
        let blur = |name: &str| -> PyResult<Bound<'py, PyAny>> {
            let m = cast(
                &np,
                &np.call_method1("greater", (seeds.getattr(name)?, 0))?,
                "float32",
            )?;
            np.call_method1(
                "clip",
                (cv.call_method1("GaussianBlur", (m, (0, 0), 1.5))?, 0., 1.),
            )
        };
        (blur("core_seeds")?, blur("groove_seeds")?)
    };
    let coherence = structural.getattr("coherence")?;
    let persistence = cast(
        &np,
        &np.call_method1(
            "clip",
            (
                np.call_method1("multiply", (persistent, &coherence))?,
                0.,
                1.,
            ),
        )?,
        "float32",
    )?;
    let kw = PyDict::new(py);
    for (k, v) in [
        ("gray", source),
        ("denoised", denoised),
        ("gradient_x", structural.getattr("gradient_x")?),
        ("gradient_y", structural.getattr("gradient_y")?),
        ("gradient_magnitude", magnitude),
        ("boundary_strength", boundary),
        ("orientation", structural.getattr("structure_orientation")?),
        ("orientation_coherence", cast(&np, &coherence, "float32")?),
        ("orientation_persistence", persistence),
        ("local_contrast", contrast),
        ("core_evidence", cast(&np, &core, "float32")?),
        ("substrate_evidence", cast(&np, &substrate, "float32")?),
        ("rim_evidence", rim),
    ] {
        kw.set_item(k, v)?;
    }
    kw.set_item("build_time_ms", start.elapsed().as_secs_f64() * 1000.)?;
    let result = module
        .getattr("MetalStructuralFeatures")?
        .call((), Some(&kw))?;
    let limit = module.getattr("_FEATURE_CACHE_ITEMS")?.extract::<usize>()?;
    if limit == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Feature cache capacity must be positive",
        ));
    }
    while cache.len() >= limit {
        cache.del_item(cache.keys().get_item(0)?)?;
    }
    cache.set_item(key, &result)?;
    Ok(result)
}
