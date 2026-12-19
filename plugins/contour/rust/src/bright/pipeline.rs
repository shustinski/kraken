use super::candidates::*;
use super::filters::*;
use super::numeric::*;
use super::scoring::*;
use super::*;
use pyo3::types::{PyDict, PyList};

#[pyfunction]
pub fn bright_prepare(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cfg = config.call_method0("validated")?;
    let gray = bright_normalize(py, &gray(py, image)?)?.into_bound(py);
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    if size(&gray)? == 0 {
        let kwargs = PyDict::new(py);
        for name in [
            "gray",
            "processed",
            "tophat",
            "dog",
            "tophat_mask",
            "dog_mask",
            "via_mask",
            "candidate_mask",
            "metal_mask",
        ] {
            kwargs.set_item(name, &gray)?;
        }
        kwargs.set_item(
            "edge_distance",
            gray.call_method1("astype", (np.getattr("float32")?,))?,
        )?;
        kwargs.set_item("raw_candidates", PyList::empty(py))?;
        for name in ["min_area", "max_area", "nominal_diameter", "nominal_radius"] {
            kwargs.set_item(name, 0.)?;
        }
        kwargs.set_item("metal_mode", "disabled")?;
        kwargs.set_item("isolation", py.None())?;
        return Ok(kind(py, "BrightViaPreparedCandidates")?
            .call((), Some(&kwargs))?
            .unbind());
    }
    cancel(py)?;
    let processed = bright_preprocess(py, &gray, &cfg)?.into_bound(py);
    cancel(py)?;
    let tophat = bright_tophat(
        py,
        &processed,
        cfg.getattr("tophat_kernel_size")?.extract()?,
    )?
    .into_bound(py);
    cancel(py)?;
    let dog = bright_dog(
        py,
        &processed,
        number(&cfg, "dog_sigma_small")?,
        number(&cfg, "dog_sigma_large")?,
    )?
    .into_bound(py);
    cancel(py)?;
    let diameter = (number(&cfg, "diameter_min")? + number(&cfg, "diameter_max")?) * 0.5;
    let matched = bright_matched(py, &processed, diameter)?.into_bound(py);
    let matched = bright_response(py, &matched)?.into_bound(py);
    let tophat = bright_response(py, &tophat)?.into_bound(py);
    let dog = bright_response(py, &dog)?.into_bound(py);
    let percentile = number(&cfg, "threshold_percentile")?;
    let tophat_mask = bright_percentile(py, &tophat, percentile)?.into_bound(py);
    let dog_mask = bright_percentile(py, &dog, percentile)?.into_bound(py);
    let matched_mask = bright_percentile(py, &matched, (percentile - 0.5).max(95.))?.into_bound(py);
    let peaks = bright_peak_mask(
        py,
        &gray,
        cfg.getattr("tiled_threshold_size")?.extract()?,
        percentile,
    )?
    .into_bound(py);
    let mode = cfg
        .getattr("mask_combine_mode")?
        .extract::<String>()?
        .to_uppercase();
    let mut via_mask = cv
        .getattr(if mode == "AND" {
            "bitwise_and"
        } else {
            "bitwise_or"
        })?
        .call1((&tophat_mask, &dog_mask))?;
    if cv
        .getattr("countNonZero")?
        .call1((&matched_mask,))?
        .extract::<i64>()?
        > 0
    {
        via_mask = cv.getattr("bitwise_or")?.call1((via_mask, &matched_mask))?;
    }
    if cv
        .getattr("countNonZero")?
        .call1((&peaks,))?
        .extract::<i64>()?
        > 0
    {
        via_mask = cv.getattr("bitwise_or")?.call1((via_mask, peaks))?;
    }
    cancel(py)?;
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_ELLIPSE")?, (3, 3)))?;
    via_mask = cv
        .getattr("morphologyEx")?
        .call1((via_mask, cv.getattr("MORPH_OPEN")?, kernel))?;
    let soup = cv.getattr("bitwise_or")?.call1((
        &via_mask,
        cv.getattr("bitwise_or")?.call1((&tophat_mask, &dog_mask))?,
    ))?;
    let metal_mode = if !cfg.getattr("use_metal_mask")?.is_truthy()? {
        "disabled"
    } else {
        bright_mode(&cfg.getattr("metal_constraint_mode")?)?
    };
    let metal = if metal_mode != "disabled" {
        bright_metal(py, &processed)?.into_bound(py)
    } else {
        np.getattr("zeros_like")?
            .call1((&gray, np.getattr("uint8")?))?
    };
    let distance = bright_edge_distance(py, &processed)?.into_bound(py);
    let min_area = std::f64::consts::PI
        * (number(&cfg, "diameter_min")? * 0.5).powi(2)
        * number(&cfg, "min_area_factor")?;
    let max_area = std::f64::consts::PI
        * (number(&cfg, "diameter_max")? * 0.5).powi(2)
        * number(&cfg, "max_area_factor")?;
    let radius = (diameter * 0.5).max(1.);
    let isolation =
        bright_isolation(py, &processed, diameter.round_ties_even() as i64)?.into_bound(py);
    cancel(py)?;
    let raws = bright_stage1(
        py,
        (gray.clone(), tophat.clone(), dog.clone(), matched.clone()),
        (
            tophat_mask.clone(),
            dog_mask.clone(),
            matched_mask.clone(),
            via_mask.clone(),
        ),
        &cfg,
        (min_area, max_area),
    )?
    .into_bound(py);
    cancel(py)?;
    let raws = bright_raw_nms(py, &raws, number(&cfg, "nms_distance")?)?.into_bound(py);
    let kwargs = PyDict::new(py);
    for (name, value) in [
        ("gray", gray),
        ("processed", processed),
        ("tophat", tophat),
        ("dog", dog),
        ("tophat_mask", tophat_mask),
        ("dog_mask", dog_mask),
        ("via_mask", via_mask),
        ("candidate_mask", soup),
        ("metal_mask", metal),
        ("edge_distance", distance),
        ("raw_candidates", raws),
        ("isolation", isolation),
    ] {
        kwargs.set_item(name, value)?;
    }
    kwargs.set_item("min_area", min_area)?;
    kwargs.set_item("max_area", max_area)?;
    kwargs.set_item("nominal_diameter", diameter)?;
    kwargs.set_item("nominal_radius", radius)?;
    kwargs.set_item("metal_mode", metal_mode)?;
    Ok(kind(py, "BrightViaPreparedCandidates")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bright_score(
    py: Python<'_>,
    prepared: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cfg = config.call_method0("validated")?;
    let gray = prepared.getattr("gray")?;
    if size(&gray)? == 0 {
        return Ok(kind(py, "BrightViaDetectionResult")?.call0()?.unbind());
    }
    let (h, w) = hw(&gray)?;
    let (radial_debug, edge_debug, line_debug) =
        bright_debug_arrays(py, vec![h as usize, w as usize])?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("radial_symmetry", radial_debug.bind(py))?;
    kwargs.set_item("edge_likeness", edge_debug.bind(py))?;
    kwargs.set_item("line_likeness", line_debug.bind(py))?;
    let debug = kind(py, "_CandidateDebugMaps")?.call((), Some(&kwargs))?;
    let np = py.import("numpy")?;
    let dtype = np.getattr("float32")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("copy", false)?;
    let grayf = gray.call_method("astype", (&dtype,), Some(&kwargs))?;
    let processed = prepared.getattr("processed")?;
    let processedf = processed.call_method("astype", (&dtype,), Some(&kwargs))?;
    let radialf = py
        .import("cv2")?
        .getattr("GaussianBlur")?
        .call1((&processedf, (0, 0), 1.))?;
    let tophat = prepared.getattr("tophat")?;
    let tophatf = tophat.call_method("astype", (&dtype,), Some(&kwargs))?;
    let dog = prepared.getattr("dog")?;
    let dogf = dog.call_method("astype", (&dtype,), Some(&kwargs))?;
    let metal = prepared.getattr("metal_mask")?;
    let distance = prepared.getattr("edge_distance")?;
    let mode = prepared.getattr("metal_mode")?.extract::<String>()?;
    let diameter = number(prepared, "nominal_diameter")?;
    let radius = number(prepared, "nominal_radius")?;
    let min_area = number(prepared, "min_area")?;
    let max_area = number(prepared, "max_area")?;
    let isolation = prepared.getattr("isolation")?;
    cancel(py)?;
    let scored = PyList::empty(py);
    for (index, raw) in prepared.getattr("raw_candidates")?.try_iter()?.enumerate() {
        if index & 31 == 0 {
            cancel(py)?;
        }
        let det = bright_score_one(
            py,
            &raw?,
            (
                gray.clone(),
                grayf.clone(),
                processed.clone(),
                processedf.clone(),
                radialf.clone(),
                tophat.clone(),
                tophatf.clone(),
                dog.clone(),
                dogf.clone(),
                metal.clone(),
                distance.clone(),
            ),
            &cfg,
            (mode.clone(), (diameter, radius, min_area, max_area)),
            &isolation,
            &debug,
        )?
        .into_bound(py);
        if !det.is_none() {
            scored.append(det)?;
        }
    }
    cancel(py)?;
    let scored = bright_suppress(py, scored.as_any(), cfg.getattr("nms_distance")?.extract()?)?
        .into_bound(py);
    let accepted = PyList::empty(py);
    let mut rejected = Vec::new();
    for candidate in scored.try_iter()? {
        let c = candidate?;
        if c.getattr("status")?.eq("accepted")? {
            accepted.append(c)?;
        } else {
            rejected.push(c);
        }
    }
    let compact = PyList::new(py, accepted.iter())?;
    for c in rejected {
        compact.append(c)?;
    }
    let show = cfg.getattr("show_rejected_candidates")?.is_truthy()? && h * w < 1_800_000;
    let overlay = bright_overlay(py, &gray, compact.as_any(), &cfg, Some(show))?.into_bound(py);
    let images = PyDict::new(py);
    images.set_item("raw_gray", &gray)?;
    for name in [
        "processed",
        "tophat",
        "dog",
        "tophat_mask",
        "dog_mask",
        "via_mask",
        "candidate_mask",
        "metal_mask",
    ] {
        images.set_item(name, prepared.getattr(name)?)?;
    }
    images.set_item("radial_symmetry", radial_debug.into_bound(py))?;
    images.set_item("edge_likeness", edge_debug.into_bound(py))?;
    images.set_item("line_likeness", line_debug.into_bound(py))?;
    images.set_item(
        "distance_to_edge",
        bright_response(py, &distance)?.into_bound(py),
    )?;
    images.set_item("final_overlay", overlay)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("detections", accepted)?;
    kwargs.set_item("candidates", compact)?;
    kwargs.set_item("debug_images", images)?;
    Ok(kind(py, "BrightViaDetectionResult")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bright_binary(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    cfg: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let kwargs = PyDict::new(py);
    for name in [
        "diameter_min",
        "diameter_max",
        "min_area_factor",
        "max_area_factor",
        "min_aspect",
        "max_aspect",
        "nms_distance",
    ] {
        kwargs.set_item(name, cfg.getattr(name)?)?;
    }
    let result = py
        .import("contour.vision.via_detection.binary_mask")?
        .getattr("detect_binary_components")?
        .call((gray,), Some(&kwargs))?;
    let foreground = result.get_item(0)?;
    let components = result.get_item(1)?;
    let np = py.import("numpy")?;
    let grayf = gray.call_method1("astype", (np.getattr("float32")?,))?;
    let detections = PyList::empty(py);
    for component in components.try_iter()? {
        let component = component?;
        let center = component.getattr("center")?.extract::<Point>()?;
        let bbox = component.getattr("bbox")?.extract::<Bbox>()?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("center", center)?;
        kwargs.set_item("bbox", bbox)?;
        for name in ["area", "circularity", "aspect"] {
            kwargs.set_item(name, component.getattr(name)?)?;
        }
        kwargs.set_item(
            "brightness_score",
            bright_mean_f32(py, &grayf, center, bbox.2.min(bbox.3) as f64)?,
        )?;
        for name in [
            "local_peak_score",
            "tophat_response",
            "dog_response",
            "annular_contrast",
        ] {
            kwargs.set_item(name, 255.)?;
        }
        kwargs.set_item("metal_fraction", 1.)?;
        kwargs.set_item("final_score", 100.)?;
        kwargs.set_item("isolation_score", 1.)?;
        kwargs.set_item("status", "accepted")?;
        detections.append(kind(py, "BrightViaDetection")?.call((), Some(&kwargs))?)?;
    }
    let overlay = bright_overlay(py, gray, detections.as_any(), cfg, Some(false))?.into_bound(py);
    let empty = np
        .getattr("zeros_like")?
        .call1((gray, np.getattr("uint8")?))?;
    let images = PyDict::new(py);
    images.set_item("raw_gray", gray)?;
    images.set_item("processed", gray)?;
    images.set_item("via_mask", &foreground)?;
    images.set_item("candidate_mask", foreground)?;
    for name in [
        "tophat",
        "dog",
        "tophat_mask",
        "dog_mask",
        "metal_mask",
        "radial_symmetry",
        "edge_likeness",
        "line_likeness",
        "distance_to_edge",
    ] {
        images.set_item(name, &empty)?;
    }
    images.set_item("final_overlay", overlay)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("candidates", PyList::new(py, detections.iter())?)?;
    kwargs.set_item("detections", detections)?;
    kwargs.set_item("debug_images", images)?;
    Ok(kind(py, "BrightViaDetectionResult")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bright_detect(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cfg = config
        .call_method0("validated")?
        .call_method0("with_diameter_scaled_kernels")?;
    let gray = gray(py, image)?;
    if py
        .import("contour.vision.via_detection.binary_mask")?
        .getattr("looks_like_binary_mask")?
        .call1((&gray,))?
        .is_truthy()?
    {
        return bright_binary(py, &gray, &cfg);
    }
    let prepared = bright_prepare(py, image, &cfg)?.into_bound(py);
    bright_score(py, &prepared, &cfg)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bright_prepare, m)?)?;
    m.add_function(wrap_pyfunction!(bright_score, m)?)?;
    m.add_function(wrap_pyfunction!(bright_binary, m)?)?;
    m.add_function(wrap_pyfunction!(bright_detect, m)?)?;
    Ok(())
}
