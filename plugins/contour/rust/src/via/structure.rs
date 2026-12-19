pub(super) type ViaSegmentCandidateExtent = (i64, (i64, i64));
pub(super) type ViaSegmentCandidateCenter = (usize, usize);
pub(super) type ViaSegmentBinaryIntensities = (f64, f64, f64);
pub(super) type ViaLocalStructureGradients<'py> =
    (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
pub(super) type ViaLocalStructureCenter = (f64, f64);
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyByteArray, PyDict},
};
fn percentile(values: &mut [f32], percent: f64) -> f64 {
    if values.is_empty() {
        return 0.;
    }
    let rank = (values.len() - 1) as f64 * percent.min(100.).clamp(0., 100.) / 100.;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    values.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let a = values[lo] as f64;
    if lo == hi {
        return a;
    }
    values.select_nth_unstable_by(hi, |a, b| a.total_cmp(b));
    (a + (values[hi] as f64 - a) * (rank - lo as f64)) as f32 as f64
}
#[pyfunction]
pub(super) fn via_local_structure(
    py: Python<'_>,
    gradients: ViaLocalStructureGradients<'_>,
    center: ViaLocalStructureCenter,
    d: f64,
    contrast: f64,
) -> PyResult<(f64, f64, f64)> {
    let (gx, gy, magnitude) = gradients;
    let gx = &gx;
    let gy = &gy;
    let magnitude = &magnitude;
    let (cx, cy) = center;
    let np = py.import("numpy")?;
    let gx = np.call_method1("ascontiguousarray", (gx,))?;
    let gy = np.call_method1("ascontiguousarray", (gy,))?;
    let magnitude = np.call_method1("ascontiguousarray", (magnitude,))?;
    let xb = PyBuffer::<f32>::get(&gx)?;
    let yb = PyBuffer::<f32>::get(&gy)?;
    let mb = PyBuffer::<f32>::get(&magnitude)?;
    let error = || pyo3::exceptions::PyValueError::new_err("Expected contiguous float32 gradients");
    let x = xb.as_slice(py).ok_or_else(error)?;
    let y = yb.as_slice(py).ok_or_else(error)?;
    let m = mb.as_slice(py).ok_or_else(error)?;
    let width = magnitude
        .getattr("shape")?
        .get_item(1)?
        .extract::<usize>()?;
    if x.len() != m.len()
        || y.len() != m.len()
        || gx.getattr("shape")?.extract::<Vec<usize>>()?
            != magnitude.getattr("shape")?.extract::<Vec<usize>>()?
        || gy.getattr("shape")?.extract::<Vec<usize>>()?
            != magnitude.getattr("shape")?.extract::<Vec<usize>>()?
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Gradient shapes must match",
        ));
    }
    let radius = (d * 0.5).max(1.);
    let mut xx = Vec::new();
    let mut xy = Vec::new();
    let mut yy = Vec::new();
    let mut edge = Vec::new();
    let mut far = Vec::new();
    for i in 0..m.len() {
        let dx = (i % width) as f32 - cx as f32;
        let dy = (i / width) as f32 - cy as f32;
        let distance = (dx * dx + dy * dy).sqrt();
        if distance >= (0.70 * radius) as f32 && distance <= (2.20 * radius) as f32 {
            xx.push(x[i].get() * x[i].get());
            xy.push(x[i].get() * y[i].get());
            yy.push(y[i].get() * y[i].get());
        }
        if distance >= (0.65 * radius) as f32 && distance <= (1.35 * radius) as f32 {
            edge.push(m[i].get());
        }
        if distance >= (1.60 * radius) as f32 && distance <= (2.80 * radius) as f32 {
            far.push(m[i].get());
        }
    }
    let sum = |v: Vec<f32>| -> PyResult<f64> {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("float32")?)?;
        np.call_method("asarray", (v,), Some(&kw))?
            .call_method0("sum")?
            .extract()
    };
    let coherence = if xx.is_empty() {
        0.
    } else {
        let a = sum(xx)?;
        let b = sum(xy)?;
        let c = sum(yy)?;
        ((a - c).powi(2) + 4. * b * b).max(0.).sqrt() / (a + c + 1e-6)
    };
    let edge_level = percentile(&mut edge, 60.);
    let noise = percentile(&mut far, 50.);
    Ok((
        coherence,
        edge_level / (noise + 2.),
        (edge_level / 4.) / contrast.abs().max(1.),
    ))
}
#[pyfunction]
fn via_segment_binary<'py>(
    py: Python<'py>,
    patch: &Bound<'py, PyAny>,
    intensities: ViaSegmentBinaryIntensities,
    hypothesis: &str,
    config: &Bound<'py, PyAny>,
    enforce: bool,
) -> PyResult<(Bound<'py, PyAny>, f64)> {
    let (center, median, contrast) = intensities;
    let np = py.import("numpy")?;
    let contiguous = np.call_method1("ascontiguousarray", (patch,))?;
    let buffer = PyBuffer::<u8>::get(&contiguous)?;
    let pixels = buffer
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected uint8 patch"))?;
    let c = |key: &str| -> PyResult<f64> { config.getattr(key)?.extract() };
    let flag = |key: &str| -> PyResult<bool> { config.getattr(key)?.is_truthy() };
    let mut histogram = [0usize; 256];
    for p in pixels {
        histogram[p.get() as usize] += 1;
    }
    let quantile = |percent: f64| -> f64 {
        if pixels.is_empty() {
            return 0.;
        }
        let rank = (pixels.len() - 1) as f64 * percent.min(100.).clamp(0., 100.) / 100.;
        let lo = rank.floor() as usize;
        let hi = rank.ceil() as usize;
        let mut count = 0;
        let mut a = None;
        for (value, &n) in histogram.iter().enumerate() {
            count += n;
            if a.is_none() && count > lo {
                a = Some(value as f64);
            }
            if count > hi {
                let a = a.unwrap();
                return a + (value as f64 - a) * (rank - lo as f64);
            }
        }
        0.
    };
    let floor = if enforce || contrast >= c("min_center_contrast")? {
        c("min_center_contrast")?
    } else {
        0.
    };
    let delta = floor.max(contrast.abs() * 0.30).max(2.);
    let dark = hypothesis == "dark" || hypothesis == "ring_dark_ring";
    let ring = hypothesis == "ring_light_ring" || hypothesis == "ring_dark_ring";
    let clamp_dark =
        enforce && (flag("use_intensity_range_seeds")? || c("dark_range_max")? <= 127.);
    let clamp_bright =
        enforce && (flag("use_intensity_range_seeds")? || c("bright_range_min")? >= 128.);
    let mut threshold;
    let mut lower = f64::NEG_INFINITY;
    let mut upper = f64::INFINITY;
    if dark {
        threshold = quantile((100. - c("local_binarize_percentile")?).max(1.)).min(median - delta);
        if flag("dark_range_enabled")? && clamp_dark {
            threshold = threshold.min(c("dark_range_max")?);
            lower = c("dark_range_min")?;
        }
        if !ring && clamp_dark {
            threshold = threshold.max(center);
            if center < threshold {
                threshold = center.max(threshold.ceil() - 1.);
            }
        }
        upper = threshold;
    } else {
        threshold = quantile(c("local_binarize_percentile")?).max(median + delta);
        if hypothesis == "bright" && flag("bright_range_enabled")? && clamp_bright {
            threshold = threshold.max(c("bright_range_min")?);
            upper = c("bright_range_max")?;
        }
        if !ring && clamp_bright {
            threshold = threshold.min(center);
            if center > threshold {
                threshold = center.min(threshold.floor() + 1.);
            }
        }
        lower = threshold;
    }
    let binary: Vec<u8> = pixels
        .iter()
        .map(|p| {
            let v = p.get() as f64;
            if v >= lower && v <= upper {
                255
            } else {
                0
            }
        })
        .collect();
    let array = np
        .call_method1(
            "frombuffer",
            (PyByteArray::new(py, &binary), np.getattr("uint8")?),
        )?
        .call_method1("reshape", (patch.getattr("shape")?,))?;
    Ok((array, threshold))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_segment_candidate, m)?)?;
    m.add_function(wrap_pyfunction!(via_refine_center, m)?)?;
    m.add_function(wrap_pyfunction!(via_annulus_masks, m)?)?;
    m.add_function(wrap_pyfunction!(via_background_masks, m)?)?;
    m.add_function(wrap_pyfunction!(via_local_structure, m)?)?;
    m.add_function(wrap_pyfunction!(via_segment_binary, m)?)?;
    Ok(())
}

#[pyfunction]
pub(super) fn via_refine_center(
    py: Python<'_>,
    patch: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
    seed_x: f64,
    seed_y: f64,
    median: f64,
    hypothesis: &str,
) -> PyResult<(f64, f64)> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("float32")?)?;
    let g = np.call_method("ascontiguousarray", (patch,), Some(&kw))?;
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let mask = np.call_method("ascontiguousarray", (mask,), Some(&kw))?;
    let gb = PyBuffer::<f32>::get(&g)?;
    let mb = PyBuffer::<u8>::get(&mask)?;
    let error = || pyo3::exceptions::PyValueError::new_err("Expected contiguous center arrays");
    let g = gb.as_slice(py).ok_or_else(error)?;
    let m = mb.as_slice(py).ok_or_else(error)?;
    if g.len() != m.len()
        || patch.getattr("shape")?.extract::<Vec<usize>>()?
            != mask.getattr("shape")?.extract::<Vec<usize>>()?
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Patch and mask shapes must match",
        ));
    }
    let width = patch.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    let mut weights = Vec::with_capacity(g.len());
    let mut wx = Vec::with_capacity(g.len());
    let mut wy = Vec::with_capacity(g.len());
    let (mut count, mut sx, mut sy) = (0usize, 0usize, 0usize);
    for (i, pixel) in g.iter().enumerate() {
        let difference = if hypothesis == "dark" {
            median as f32 - pixel.get()
        } else if hypothesis == "bright" {
            pixel.get() - median as f32
        } else {
            (pixel.get() - median as f32).abs()
        };
        let weight = (difference * m[i].get() as f32).max(0.);
        weights.push(weight);
        wx.push((i % width) as f32 * weight);
        wy.push((i / width) as f32 * weight);
        if m[i].get() != 0 {
            count += 1;
            sx += i % width;
            sy += i / width;
        }
    }
    let sum = |v: Vec<f32>| -> PyResult<f32> {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("float32")?)?;
        np.call_method("asarray", (v,), Some(&kw))?
            .call_method0("sum")?
            .extract()
    };
    let total = sum(weights)?;
    if total as f64 > 1e-2 {
        return Ok(((sum(wx)? / total) as f64, (sum(wy)? / total) as f64));
    }
    if count > 0 {
        Ok((sx as f64 / count as f64, sy as f64 / count as f64))
    } else {
        Ok((seed_x, seed_y))
    }
}
fn bool_array<'py>(
    py: Python<'py>,
    values: &[u8],
    shape: (usize, usize),
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    np.call_method1(
        "frombuffer",
        (PyByteArray::new(py, values), np.getattr("bool_")?),
    )?
    .call_method1("reshape", (shape,))
}
#[pyfunction]
fn via_annulus_masks(
    py: Python<'_>,
    shape: (usize, usize),
    cx: i64,
    cy: i64,
    d: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let (h, w) = shape;
    let radius = d * 0.5;
    let (mut center, mut inner, mut outer) = (
        Vec::with_capacity(h * w),
        Vec::with_capacity(h * w),
        Vec::with_capacity(h * w),
    );
    for y in 0..h {
        for x in 0..w {
            let distance = (((x as i64 - cx).pow(2) + (y as i64 - cy).pow(2)) as f64).sqrt();
            center.push((distance <= 0.32 * radius) as u8);
            inner.push((distance > 0.34 * radius && distance <= 0.64 * radius) as u8);
            outer.push((distance > 0.66 * radius && distance <= 1.08 * radius) as u8);
        }
    }
    Ok((
        bool_array(py, &center, shape)?.unbind(),
        bool_array(py, &inner, shape)?.unbind(),
        bool_array(py, &outer, shape)?.unbind(),
    ))
}
#[pyfunction]
fn via_background_masks(
    py: Python<'_>,
    shape: (usize, usize),
    cx: i64,
    cy: i64,
    d: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (h, w) = shape;
    let radius = (d * 0.5).max(1.);
    let (mut core, mut background) = (Vec::with_capacity(h * w), Vec::with_capacity(h * w));
    for y in 0..h {
        for x in 0..w {
            let distance = ((x as f64 - cx as f64).powi(2) + (y as f64 - cy as f64).powi(2)).sqrt();
            core.push((distance <= 0.45 * radius) as u8);
            background.push((distance >= 1.25 * radius && distance <= 1.85 * radius) as u8);
        }
    }
    Ok((
        bool_array(py, &core, shape)?.unbind(),
        bool_array(py, &background, shape)?.unbind(),
    ))
}

#[pyfunction]
pub(super) fn via_segment_candidate<'py>(
    py: Python<'py>,
    patch: &Bound<'py, PyAny>,
    center: ViaSegmentCandidateCenter,
    extent: ViaSegmentCandidateExtent,
    hypothesis: &str,
    config: &Bound<'py, PyAny>,
    enforce: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (diameter, offset) = extent;
    let (pcx, pcy) = center;
    use pyo3::types::PyTuple;
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let shape = patch.getattr("shape")?;
    let h = shape.get_item(0)?.extract::<usize>()?;
    let w = shape.get_item(1)?.extract::<usize>()?;
    let array = np.call_method1("ascontiguousarray", (patch,))?;
    let buffer = PyBuffer::<u8>::get(&array)?;
    let pixels = buffer
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected uint8 patch"))?;
    if pcx >= w || pcy >= h {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "candidate center outside patch",
        ));
    }
    let center = pixels[pcy * w + pcx].get() as f64;
    let c = |key: &str| -> PyResult<f64> { config.getattr(key)?.extract() };
    let flag = |key: &str| -> PyResult<bool> { config.getattr(key)?.is_truthy() };
    let rejected =
        |code: &str, contrast: f64, prominence: f64| -> PyResult<(Py<PyAny>, Py<PyAny>)> {
            let x = (offset.0 + pcx as i64) as f64;
            let y = (offset.1 + pcy as i64) as f64;
            let size = diameter.max(1);
            let bbox = (
                (x - size as f64 * 0.5).round_ties_even() as i64,
                (y - size as f64 * 0.5).round_ties_even() as i64,
                size,
                size,
            );
            let args = PyTuple::new(
                py,
                [
                    x.into_pyobject(py)?.into_any(),
                    y.into_pyobject(py)?.into_any(),
                    bbox.into_pyobject(py)?.into_any(),
                    0f64.into_pyobject(py)?.into_any(),
                    (diameter as f64).into_pyobject(py)?.into_any(),
                    contrast.into_pyobject(py)?.into_any(),
                    prominence.into_pyobject(py)?.into_any(),
                    0f64.into_pyobject(py)?.into_any(),
                    0f64.into_pyobject(py)?.into_any(),
                    hypothesis.into_pyobject(py)?.into_any(),
                    format!("hard:{code}").into_pyobject(py)?.into_any(),
                ],
            )?;
            Ok((
                py.None(),
                py.import("contour.vision.via_detection.result")?
                    .getattr("ViaDetection")?
                    .call1(args)?
                    .unbind(),
            ))
        };
    let is_bright = hypothesis == "bright" || hypothesis == "ring_dark_ring";
    let is_dark = hypothesis == "dark" || hypothesis == "ring_light_ring";
    if enforce
        && ((is_bright
            && flag("bright_range_enabled")?
            && !(c("bright_range_min")? <= center && center <= c("bright_range_max")?))
            || (is_dark
                && flag("dark_range_enabled")?
                && !(c("dark_range_min")? <= center && center <= c("dark_range_max")?)))
    {
        return rejected("brightness_range", 0., 0.);
    }
    if enforce && center < c("min_center_brightness")? {
        return rejected("low_center_brightness", 0., 0.);
    }
    let (cm, im, om) = via_annulus_masks(py, (h, w), pcx as i64, pcy as i64, diameter as f64)?;
    let mean = |mask: &Bound<'py, PyAny>| -> PyResult<f64> {
        let mask = mask.call_method1("view", (np.getattr("uint8")?,))?;
        if cv
            .call_method1("countNonZero", (&mask,))?
            .extract::<i64>()?
            == 0
        {
            return np.call_method1("mean", (patch,))?.extract();
        }
        let kw = PyDict::new(py);
        kw.set_item("mask", mask)?;
        cv.call_method("mean", (patch,), Some(&kw))?
            .get_item(0)?
            .extract()
    };
    let cmv = mean(cm.bind(py))?;
    let imv = mean(im.bind(py))?;
    let omv = mean(om.bind(py))?;
    let annular = match hypothesis {
        "bright" => cmv - omv,
        "dark" => omv - cmv,
        "ring_light_ring" => ((imv - cmv) + (imv - omv)).max(0.),
        "ring_dark_ring" => ((cmv - imv) + (omv - imv)).max(0.),
        _ => 0.,
    };
    let (core, bg) = via_background_masks(py, (h, w), pcx as i64, pcy as i64, diameter as f64)?;
    let core_mean = mean(core.bind(py))?;
    let bg_mean = mean(bg.bind(py))?;
    let background = match hypothesis {
        "bright" => core_mean - bg_mean,
        "dark" => bg_mean - core_mean,
        _ => 0.,
    };
    let contrast = annular.max(background);
    if enforce && contrast < c("min_center_contrast")? {
        return rejected("low_contrast", contrast, 0.);
    }
    let mut hist = [0usize; 256];
    for p in pixels {
        hist[p.get() as usize] += 1;
    }
    let lo = (pixels.len() - 1) / 2;
    let hi = pixels.len() / 2;
    let mut sum = 0;
    let mut first = None;
    let mut median = 0.;
    for (value, &count) in hist.iter().enumerate() {
        sum += count;
        if first.is_none() && sum > lo {
            first = Some(value as f64);
        }
        if sum > hi {
            median = (first.unwrap() + value as f64) / 2.;
            break;
        }
    }
    let radius = (h.max(w) / 6).clamp(1, 4);
    let mut prominence = 0f64;
    for y in pcy.saturating_sub(radius)..h.min(pcy + radius + 1) {
        for x in pcx.saturating_sub(radius)..w.min(pcx + radius + 1) {
            prominence = prominence.max((pixels[y * w + x].get() as f64 - median).abs());
        }
    }
    if enforce && prominence < c("min_peak_prominence")? {
        return rejected("low_prominence", contrast, prominence);
    }
    let (binary, threshold) = via_segment_binary(
        py,
        patch,
        (center, median, contrast),
        hypothesis,
        config,
        enforce,
    )?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let components = cv.call_method("connectedComponentsWithStats", (binary,), Some(&kw))?;
    let count = components.get_item(0)?.extract::<usize>()?;
    let labels = components.get_item(1)?;
    let stats = components.get_item(2)?;
    let label = if hypothesis == "ring_light_ring" || hypothesis == "ring_dark_ring" {
        let lb = PyBuffer::<i32>::get(&labels)?;
        let l = lb
            .as_slice(py)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected contiguous labels"))?;
        let mask = im.bind(py).call_method1("view", (np.getattr("uint8")?,))?;
        let mb = PyBuffer::<u8>::get(&mask)?;
        let m = mb.as_slice(py).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Expected contiguous ring mask")
        })?;
        let mut counts = vec![0usize; count];
        for (i, label) in l.iter().enumerate() {
            if m[i].get() != 0 && label.get() > 0 {
                counts[label.get() as usize] += 1;
            }
        }
        let mut best = 0;
        for i in 1..count {
            if counts[i] > counts[best] {
                best = i;
            }
        }
        best
    } else {
        labels.get_item((pcy, pcx))?.extract::<usize>()?
    };
    if label == 0 {
        return rejected("no_component", contrast, prominence);
    }
    let area = stats.get_item((label, 4))?.extract::<f64>()?;
    if area < 1. {
        return Ok((py.None(), py.None()));
    }
    let component = np.call_method1("equal", (&labels, label))?;
    let component_u8 = component.call_method1("astype", (np.getattr("uint8")?,))?;
    let mask = np.call_method1("multiply", (component_u8, 255))?;
    let contours = cv
        .call_method1(
            "findContours",
            (
                mask,
                cv.getattr("RETR_EXTERNAL")?,
                cv.getattr("CHAIN_APPROX_SIMPLE")?,
            ),
        )?
        .get_item(0)?;
    let mut best = None;
    let mut best_area = f64::NEG_INFINITY;
    for contour in contours.try_iter()? {
        let contour = contour?;
        let area = cv
            .call_method1("contourArea", (&contour,))?
            .extract::<f64>()?;
        if area > best_area {
            best_area = area;
            best = Some(contour);
        }
    }
    let Some(contour) = best else {
        return Ok((py.None(), py.None()));
    };
    let result = py
        .import("contour.vision.via_detection.heuristic_detector_parts.candidate_features")?
        .getattr("SegmentedCandidate")?
        .call1((
            patch,
            median,
            contrast,
            prominence,
            area,
            component,
            contour,
            stats.get_item(label)?,
            threshold,
        ))?;
    Ok((result.unbind(), py.None()))
}
