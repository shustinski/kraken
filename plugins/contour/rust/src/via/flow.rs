type SeedMask<'py> = (Vec<(i64, i64)>, Bound<'py, PyAny>);
pub(super) type ViaIntensitySeedsIntensityLimits = (f64, f64);
pub(super) type ViaIntensitySeedsDiameterLimits = (i64, i64);
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PySlice},
};
fn number(c: &Bound<'_, PyAny>, key: &str) -> PyResult<f64> {
    c.getattr(key)?.extract()
}
fn flag(c: &Bound<'_, PyAny>, key: &str) -> PyResult<bool> {
    c.getattr(key)?.is_truthy()
}
fn polar(c: &Bound<'_, PyAny>) -> PyResult<String> {
    let p = c.getattr("polarity")?;
    if !p.is_truthy()? {
        Ok("auto".to_owned())
    } else {
        Ok(p.str()?.to_str()?.to_lowercase())
    }
}
#[pyfunction]
pub(super) fn via_gray<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let ndim = image.getattr("ndim")?.extract::<usize>()?;
    let out = if ndim == 2 {
        image.clone()
    } else if image.getattr("shape")?.get_item(2)?.extract::<usize>()? >= 3 {
        return cv.call_method1("cvtColor", (image, cv.getattr("COLOR_BGR2GRAY")?));
    } else {
        image.get_item((
            PySlice::new(py, 0, isize::MAX, 1),
            PySlice::new(py, 0, isize::MAX, 1),
            0,
        ))?
    };
    let kw = PyDict::new(py);
    kw.set_item("copy", false)?;
    out.call_method("astype", (np.getattr("uint8")?,), Some(&kw))
}
#[pyfunction]
fn via_denoise<'py>(
    py: Python<'py>,
    g: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    if flag(c, "use_bilateral")? {
        cv.call_method1(
            "bilateralFilter",
            (
                g,
                number(c, "bilateral_d")? as i64,
                number(c, "bilateral_sigma_color")?,
                number(c, "bilateral_sigma_space")?,
            ),
        )
    } else {
        cv.call_method1("medianBlur", (g, 3))
    }
}
#[pyfunction]
fn via_normalize<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let a = a.call_method1("astype", (np.getattr("float32")?,))?;
    let lo = np.call_method1("min", (&a,))?.extract::<f64>()?;
    let hi = np.call_method1("max", (&a,))?.extract::<f64>()?;
    let out = if hi <= lo + 1e-6 {
        np.call_method1("add", (np.call_method1("zeros_like", (&a,))?, 128.))?
    } else {
        let u = np.call_method1("subtract", (&a, lo))?;
        let u = np.call_method1("divide", (u, hi - lo))?;
        let u = np.call_method1("multiply", (u, 255.))?;
        np.call_method1("clip", (u, 0, 255))?
    };
    out.call_method1("astype", (np.getattr("uint8")?,))
}
#[pyfunction]
fn via_prepare_frame<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let gray = via_gray(py, gray)?;
    let denoised = via_denoise(py, &gray, c)?;
    let bg = cv.call_method1(
        "GaussianBlur",
        (&denoised, (0, 0), number(c, "background_sigma")?),
    )?;
    let f = denoised.call_method1("astype", (np.getattr("float32")?,))?;
    let bg = bg.call_method1("astype", (np.getattr("float32")?,))?;
    let corrected = via_normalize(py, &np.call_method1("subtract", (&f, bg))?)?;
    let kw = PyDict::new(py);
    kw.set_item("ksize", 3)?;
    let gx = cv.call_method("Sobel", (&f, cv.getattr("CV_32F")?, 1, 0), Some(&kw))?;
    let gy = cv.call_method("Sobel", (&f, cv.getattr("CV_32F")?, 0, 1), Some(&kw))?;
    let mag = cv.call_method1("magnitude", (&gx, &gy))?;
    py.import("contour.vision.via_detection.heuristic_detector_parts.candidate_features")?
        .getattr("PreparedHeuristicFrame")?
        .call1((denoised, f, corrected, gx, gy, mag))
}
#[pyfunction]
fn via_hypotheses(c: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let p = polar(c)?;
    if p != "auto" {
        return Ok(vec![p]);
    }
    let mut out = Vec::new();
    if flag(c, "bright_range_enabled")? {
        out.push("bright".to_owned());
    }
    if flag(c, "dark_range_enabled")? {
        out.push("dark".to_owned());
    }
    if out.is_empty() {
        out.push("bright".to_owned());
    }
    Ok(out)
}
#[pyfunction]
fn via_score_seed<'py>(
    py: Python<'py>,
    frame: &Bound<'py, PyAny>,
    seed: (i64, i64),
    allowed: Vec<i64>,
    hypotheses: Vec<String>,
    c: &Bound<'py, PyAny>,
    enforce: bool,
) -> PyResult<Py<PyAny>> {
    let gray = frame.getattr("gray")?;
    let h = gray.getattr("shape")?.get_item(0)?.extract::<i64>()?;
    let w = gray.getattr("shape")?.get_item(1)?.extract::<i64>()?;
    let scale = number(c, "analysis_window_scale")?.max(1.);
    let minsize = number(c, "min_analyze_size")? as i64;
    let mut best: Option<Py<PyAny>> = None;
    for &diameter in &allowed {
        let patchsize = (scale * diameter as f64)
            .round_ties_even()
            .max(minsize as f64) as i64;
        let half = patchsize.div_euclid(2);
        let y0 = (seed.0 - half).max(0);
        let y1 = h.min(seed.0 + half + 1);
        let x0 = (seed.1 - half).max(0);
        let x1 = w.min(seed.1 + half + 1);
        let slices = (
            PySlice::new(py, y0 as isize, y1 as isize, 1),
            PySlice::new(py, x0 as isize, x1 as isize, 1),
        );
        let patch = gray.get_item(&slices)?;
        if patch.getattr("size")?.extract::<usize>()? == 0 {
            continue;
        }
        let gx = frame.getattr("gradient_x")?.get_item(&slices)?;
        let gy = frame.getattr("gradient_y")?.get_item(&slices)?;
        let mag = frame.getattr("gradient_magnitude")?.get_item(&slices)?;
        for hyp in &hypotheses {
            if hyp == "auto" {
                continue;
            }
            let detection = super::score::via_score_one(
                py,
                &patch,
                (
                    (seed.1 - x0) as isize,
                    (seed.0 - y0) as isize,
                    diameter,
                    (x0, y0),
                ),
                hyp,
                c,
                (gx.clone(), gy.clone(), mag.clone()),
                (allowed.clone(), enforce),
            )?;
            if detection.is_none(py) {
                continue;
            }
            let better = if let Some(current) = &best {
                let old = current.bind(py);
                let new = detection.bind(py);
                let hard = |o: &Bound<'_, PyAny>| -> PyResult<bool> {
                    let r = o.getattr("reject_reason")?;
                    Ok(r.is_truthy()? && r.str()?.to_str()?.starts_with("hard:"))
                };
                let oh = hard(old)?;
                let nh = hard(new)?;
                if oh && !nh {
                    true
                } else if nh && !oh {
                    false
                } else {
                    number(new, "score")? > number(old, "score")?
                }
            } else {
                true
            };
            if better {
                best = Some(detection);
            }
        }
    }
    Ok(best.unwrap_or_else(|| py.None()))
}
#[pyfunction]
fn via_analyze_centers<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    centers: Vec<(f64, f64)>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    c.call_method0("validate")?;
    let image = py.import("numpy")?.call_method1("asarray", (image,))?;
    let gray = via_gray(py, &image)?;
    let h = gray.getattr("shape")?.get_item(0)?.extract::<i64>()?;
    let w = gray.getattr("shape")?.get_item(1)?.extract::<i64>()?;
    let allowed: Vec<i64> = c.call_method0("allowed_diameters")?.extract()?;
    let out = PyList::empty(py);
    if h < 3 || w < 3 || allowed.is_empty() {
        for _ in centers {
            out.append(py.None())?;
        }
        return Ok(out);
    }
    let frame = via_prepare_frame(py, &gray, c)?;
    let hyp = via_hypotheses(c)?;
    for (x, y) in centers {
        let x = (x.round_ties_even() as i64).clamp(0, w - 1);
        let y = (y.round_ties_even() as i64).clamp(0, h - 1);
        out.append(via_score_seed(
            py,
            &frame,
            (y, x),
            allowed.clone(),
            hyp.clone(),
            c,
            false,
        )?)?;
    }
    Ok(out)
}

#[pyfunction]
fn via_local_extrema<'py>(
    py: Python<'py>,
    response: &Bound<'py, PyAny>,
    kernel: &Bound<'py, PyAny>,
    percent: f64,
    min_peak: f64,
) -> PyResult<SeedMask<'py>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let dil = cv.call_method1("dilate", (response, kernel))?;
    let maxima = np.call_method1("equal", (response, dil))?;
    let positive = np.call_method1("greater", (response, 0))?;
    let th = min_peak.max(
        np.call_method1("percentile", (response, percent))?
            .extract::<f64>()?,
    );
    let above = np.call_method1("greater_equal", (response, th))?;
    let mask = np
        .call_method1(
            "logical_and",
            (np.call_method1("logical_and", (maxima, positive))?, above),
        )?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let points = if cv
        .call_method1("countNonZero", (&mask,))?
        .extract::<i64>()?
        > 0
    {
        let kw = PyDict::new(py);
        kw.set_item("connectivity", 8)?;
        let result = cv.call_method("connectedComponentsWithStats", (&mask,), Some(&kw))?;
        super::via_component_seeds(
            py,
            response,
            &result.get_item(1)?,
            &result.get_item(2)?,
            &result.get_item(3)?,
        )?
    } else {
        Vec::new()
    };
    Ok((points, np.call_method1("multiply", (mask, 255))?))
}
#[pyfunction]
fn via_intensity_seeds<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    kernel: &Bound<'py, PyAny>,
    intensity_limits: ViaIntensitySeedsIntensityLimits,
    diameter_limits: ViaIntensitySeedsDiameterLimits,
    bright: bool,
) -> PyResult<SeedMask<'py>> {
    let (lo, hi) = intensity_limits;
    let (dmin, dmax) = diameter_limits;
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let f = gray.call_method1("astype", (np.getattr("float32")?,))?;
    let range = np.call_method1(
        "logical_and",
        (
            np.call_method1("greater_equal", (&f, lo.min(hi)))?,
            np.call_method1("less_equal", (&f, lo.max(hi)))?,
        ),
    )?;
    let extreme = np.call_method1(
        "equal",
        (
            gray,
            cv.call_method1(if bright { "dilate" } else { "erode" }, (gray, kernel))?,
        ),
    )?;
    let support = np
        .call_method1("logical_and", (range, extreme))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let result = cv.call_method("connectedComponentsWithStats", (support,), Some(&kw))?;
    let (points, accepted) = super::via_intensity_components(
        py,
        &result.get_item(2)?,
        &result.get_item(3)?,
        dmin,
        dmax,
    )?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let lut = np.call_method("asarray", (accepted,), Some(&kw))?;
    Ok((points, lut.get_item(result.get_item(1)?)?))
}
#[pyfunction]
fn via_detect_heuristic<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let started = std::time::Instant::now();
    c.call_method0("validate")?;
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let cls = py.import("contour.vision.via_detection.result")?;
    let result_type = cls.getattr("DetectionResult")?;
    let g = via_gray(py, image)?;
    let h = g.getattr("shape")?.get_item(0)?.extract::<i64>()?;
    let w = g.getattr("shape")?.get_item(1)?.extract::<i64>()?;
    let snapshot = c.call_method0("snapshot")?.cast_into::<PyDict>()?;
    let allowed: Vec<i64> = c.call_method0("allowed_diameters")?.extract()?;
    let kw = PyDict::new(py);
    kw.set_item("method", "heuristic")?;
    kw.set_item("accepted", PyList::empty(py))?;
    kw.set_item("parameters_snapshot", &snapshot)?;
    if h < 3 || w < 3 || allowed.is_empty() {
        return result_type.call((), Some(&kw));
    }
    let dmin = *allowed.iter().min().unwrap();
    let dmax = *allowed.iter().max().unwrap();
    if super::binary::via_looks_binary(py, &g)? {
        let elongation = number(c, "max_elongation")?.max(1.);
        let (mask, parts) = super::binary::via_binary_components(
            py,
            &g,
            (dmin as f64, dmax as f64),
            (0.35, 2.),
            (1. / elongation, elongation),
            number(c, "nms_distance")?,
        )?;
        let accepted = PyList::empty(py);
        for item in parts.iter() {
            let (x, y) = item.getattr("center")?.extract::<(f64, f64)>()?;
            let bbox = item.getattr("bbox")?;
            let (_, _, width, height) = bbox.extract::<(i64, i64, i64, i64)>()?;
            accepted.append(cls.getattr("ViaDetection")?.call1((
                x,
                y,
                bbox,
                100.,
                (width + height) as f64 * 0.5,
                255.,
                255.,
                number(&item, "circularity")?,
                number(&item, "aspect")?,
                "binary",
            ))?)?;
        }
        snapshot.set_item("binary_mask", true)?;
        snapshot.set_item("accepted_count", accepted.len())?;
        let debug = PyDict::new(py);
        debug.set_item("binary_mask", mask)?;
        kw.set_item("method", "heuristic_binary")?;
        kw.set_item("accepted", accepted)?;
        kw.set_item("debug_images", debug)?;
        return result_type.call((), Some(&kw));
    }
    let prepare = std::time::Instant::now();
    let frame = via_prepare_frame(py, &g, c)?;
    let prepare_seconds = prepare.elapsed().as_secs_f64();
    let gpre = frame.getattr("gray")?;
    let corr = frame.getattr("corrected_u8")?;
    let dark = np.call_method1("subtract", (255, &corr))?;
    let ksize = (2. * (0.5 * dmax as f64).round_ties_even() + 1.).max(3.) as i64;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (ksize, ksize)),
    )?;
    let percentile = number(c, "seed_percentile")?;
    let (mut bright_seeds, mut bright_mask) =
        via_local_extrema(py, &corr, &kernel, percentile, number(c, "min_peak_grey")?)?;
    let (mut dark_seeds, mut dark_mask) =
        via_local_extrema(py, &dark, &kernel, percentile, number(c, "min_peak_grey")?)?;
    if flag(c, "bright_range_enabled")?
        && (number(c, "bright_range_min")? >= 128. || flag(c, "use_intensity_range_seeds")?)
    {
        let (seeds, mask) = via_intensity_seeds(
            py,
            &gpre,
            &kernel,
            (
                number(c, "bright_range_min")?,
                number(c, "bright_range_max")?,
            ),
            (dmin, dmax),
            true,
        )?;
        bright_seeds.extend(seeds);
        bright_mask = cv.call_method1("bitwise_or", (bright_mask, mask))?;
    }
    if flag(c, "dark_range_enabled")?
        && (number(c, "dark_range_max")? <= 127. || flag(c, "use_intensity_range_seeds")?)
    {
        let (seeds, mask) = via_intensity_seeds(
            py,
            &gpre,
            &kernel,
            (number(c, "dark_range_min")?, number(c, "dark_range_max")?),
            (dmin, dmax),
            false,
        )?;
        dark_seeds.extend(seeds);
        dark_mask = cv.call_method1("bitwise_or", (dark_mask, mask))?;
    }
    let sep = number(c, "min_distance_between_peaks")? as i64;
    let sep = if sep != 0 {
        sep
    } else {
        2.max(dmin.div_euclid(2))
    };
    let polarity = polar(c)?;
    let points = if polarity == "bright" {
        bright_seeds
    } else if polarity == "dark" {
        dark_seeds
    } else {
        bright_seeds.extend(dark_seeds);
        bright_seeds
    };
    let seeds = super::via_grid_points(points, sep, h, w);
    let hypotheses = via_hypotheses(c)?;
    let score_started = std::time::Instant::now();
    let mut detections = Vec::new();
    let mut scored = 0usize;
    for seed in &seeds {
        let det = via_score_seed(
            py,
            &frame,
            *seed,
            allowed.clone(),
            hypotheses.clone(),
            c,
            true,
        )?;
        if det.is_none(py) {
            continue;
        }
        scored += 1;
        let reason = det.bind(py).getattr("reject_reason")?;
        if reason.is_none() || (reason.is_truthy()? && reason.str()?.to_str()?.contains("hard")) {
            detections.push(det);
        }
    }
    let rows = |dets: &[Py<PyAny>]| -> PyResult<Vec<(f64, f64, f64, bool)>> {
        dets.iter()
            .map(|d| {
                let d = d.bind(py);
                let r = d.getattr("reject_reason")?;
                Ok((
                    number(d, "x")?,
                    number(d, "y")?,
                    number(d, "score")?,
                    r.is_truthy()? && r.str()?.to_str()?.contains("hard"),
                ))
            })
            .collect()
    };
    let indices = super::via_detection_nms(rows(&detections)?, 1., false);
    let mut deduped: Vec<Py<PyAny>> = indices
        .into_iter()
        .map(|i| detections[i].clone_ref(py))
        .collect();
    let mut with_scores: Vec<(f64, Py<PyAny>)> = deduped
        .drain(..)
        .map(|d| Ok((number(d.bind(py), "score")?, d)))
        .collect::<PyResult<_>>()?;
    with_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    deduped = with_scores.into_iter().map(|(_, d)| d).collect();
    let dedupe_count = deduped.len();
    let nms = 0
        .max(number(c, "nms_distance")? as i64)
        .max((0.6 * dmax as f64).round_ties_even() as i64);
    let indices = super::via_detection_nms(rows(&deduped)?, nms as f64, true);
    let nms_count = indices.len();
    let accepted = PyList::empty(py);
    let below = PyList::empty(py);
    let hard = PyList::empty(py);
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for i in indices {
        let d = deduped[i].bind(py);
        let reason = d.getattr("reject_reason")?;
        let score = number(d, "score")?;
        if reason.is_none() {
            if score >= number(c, "min_final_score")? {
                accepted.append(d)?;
            } else if score > 0. {
                below.append(d)?;
            }
        } else if reason.is_truthy()? && reason.str()?.to_str()?.contains("hard") {
            hard.append(d)?;
            let text = reason.str()?.to_str()?.to_owned();
            let code = text
                .split('(')
                .next()
                .unwrap_or("")
                .strip_prefix("hard:")
                .unwrap_or(text.split('(').next().unwrap_or(""));
            *counts.entry(code.to_owned()).or_default() += 1;
        }
    }
    let score_seconds = score_started.elapsed().as_secs_f64();
    let debug = via_debug_maps(
        py,
        &gpre,
        &corr,
        (bright_mask, dark_mask),
        (accepted.clone(), below.clone(), hard.clone()),
        dmax,
    )?;
    for (k, v) in [
        ("raw_seed_count", seeds.len()),
        ("scored_candidate_count", scored),
        ("candidate_count_after_dedupe", dedupe_count),
        ("candidate_count_after_nms", nms_count),
        ("accepted_count", accepted.len()),
        ("below_threshold_count", below.len()),
        ("hard_rejected_count", hard.len()),
    ] {
        snapshot.set_item(k, v)?;
    }
    snapshot.set_item("effective_nms_distance", nms)?;
    snapshot.set_item("reject_counts", counts)?;
    let threshold = PyDict::new(py);
    threshold.set_item("percentile", percentile)?;
    snapshot.set_item("seed_threshold", threshold)?;
    let timings = PyDict::new(py);
    timings.set_item("prepare", prepare_seconds)?;
    timings.set_item("score", score_seconds)?;
    timings.set_item("total", started.elapsed().as_secs_f64())?;
    snapshot.set_item("timings_seconds", timings)?;
    snapshot.set_item("scoring_workers", 1)?;
    kw.set_item("accepted", accepted)?;
    kw.set_item("rejected", hard)?;
    kw.set_item("below_threshold", below)?;
    kw.set_item("debug_images", debug)?;
    result_type.call((), Some(&kw))
}

type Masks<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);
type Group<'py> = Bound<'py, PyList>;

#[pyfunction]
fn via_debug_maps<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    corrected: &Bound<'py, PyAny>,
    masks: Masks<'py>,
    groups: (Group<'py>, Group<'py>, Group<'py>),
    diameter: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (h, w) = gray.getattr("shape")?.extract::<(usize, usize)>()?;
    let canvas = np.call_method1("zeros", ((h, w, 3), np.getattr("uint8")?))?;
    let bgr =
        |im: &Bound<'py, PyAny>| cv.call_method1("cvtColor", (im, cv.getattr("COLOR_GRAY2BGR")?));
    let base = bgr(gray)?;
    for (items, marker, color) in [
        (groups.0, "MARKER_CROSS", (0, 200, 0)),
        (groups.1, "MARKER_SQUARE", (0, 220, 255)),
        (groups.2, "MARKER_TILTED_CROSS", (0, 0, 255)),
    ] {
        let kind = cv.getattr(marker)?;
        for item in items.iter() {
            if marker == "MARKER_TILTED_CROSS" {
                let reason = item.getattr("reject_reason")?;
                if !reason.is_truthy()? || reason.str()?.to_str()?.contains("low_contrast") {
                    continue;
                }
            }
            let size = if marker == "MARKER_CROSS" {
                (number(&item, "diameter_estimate")? + 1.) as i64
            } else {
                diameter
            };
            let center = (
                number(&item, "x")?.round_ties_even() as i64,
                number(&item, "y")?.round_ties_even() as i64,
            );
            cv.call_method1(
                "drawMarker",
                (&canvas, center, color, &kind, size.max(5), 1),
            )?;
        }
    }
    let result = PyDict::new(py);
    result.set_item("source_gray", &base)?;
    result.set_item("background_corrected", bgr(corrected)?)?;
    for (key, mask) in [("local_max_bright", masks.0), ("local_max_dark", masks.1)] {
        result.set_item(
            key,
            if mask.is_none() {
                base.clone()
            } else {
                bgr(&mask)?
            },
        )?;
    }
    result.set_item(
        "overlay",
        if h > 0 && w > 0 {
            cv.call_method1("addWeighted", (&base, 0.55, canvas, 0.7, 0))?
        } else {
            base
        },
    )?;
    Ok(result)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_debug_maps, m)?)?;
    m.add_function(wrap_pyfunction!(via_percentile, m)?)?;
    m.add_function(wrap_pyfunction!(via_gray, m)?)?;
    m.add_function(wrap_pyfunction!(via_denoise, m)?)?;
    m.add_function(wrap_pyfunction!(via_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(via_prepare_frame, m)?)?;
    m.add_function(wrap_pyfunction!(via_hypotheses, m)?)?;
    m.add_function(wrap_pyfunction!(via_score_seed, m)?)?;
    m.add_function(wrap_pyfunction!(via_analyze_centers, m)?)?;
    m.add_function(wrap_pyfunction!(via_local_extrema, m)?)?;
    m.add_function(wrap_pyfunction!(via_intensity_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(via_detect_heuristic, m)?)?;
    Ok(())
}

#[pyfunction]
fn via_percentile(py: Python<'_>, values: &Bound<'_, PyAny>, percent: f64) -> PyResult<f64> {
    let flat = values.call_method1("reshape", (-1,))?;
    let n = flat.getattr("size")?.extract::<usize>()?;
    if n == 0 {
        return Ok(0.);
    }
    let rank = (n - 1) as f64 * percent.min(100.).clamp(0., 100.) / 100.;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let np = py.import("numpy")?;
    let selected = np.call_method1("partition", (&flat, (lo, hi)))?;
    let a = selected.get_item(lo)?.extract::<f64>()?;
    if lo == hi {
        return Ok(a);
    }
    let result = a + (selected.get_item(hi)?.extract::<f64>()? - a) * (rank - lo as f64);
    let dtype = flat.getattr("dtype")?;
    if np
        .call_method1("issubdtype", (&dtype, np.getattr("floating")?))?
        .is_truthy()?
    {
        dtype.getattr("type")?.call1((result,))?.extract()
    } else {
        Ok(result)
    }
}
