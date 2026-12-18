use super::{array, data};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};
fn positive(v: f32) -> f32 {
    if v.is_nan() {
        v
    } else {
        v.max(0.)
    }
}
fn maximum(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}
fn minimum(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}
type RecoveredRibbons<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, usize, f64, f64);
#[pyfunction]
pub fn paired_rim_core<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let module = py.import("contour.vision.metal_recovery.graph_multi_separator")?;
    let step: usize = module.getattr("_PAIRED_RIM_SAMPLE_STEP")?.extract()?;
    if step == 0 {
        return Err(PyValueError::new_err("slice step cannot be zero"));
    }
    let (h, w): (usize, usize) = features.getattr("denoised")?.getattr("shape")?.extract()?;
    let slices = (
        PySlice::new(py, 0, h as isize, step as isize),
        PySlice::new(py, 0, w as isize, step as isize),
    );
    let intensity = features
        .getattr("denoised")?
        .get_item(slices.clone())?
        .call_method1("astype", ("float32",))?;
    let orientation = features.getattr("orientation")?.get_item(slices.clone())?;
    let (h, w): (usize, usize) = intensity.getattr("shape")?.extract()?;
    let np = py.import("numpy")?;
    let across_x = np
        .getattr("cos")?
        .call1((&orientation,))?
        .call_method1("astype", ("float32",))?;
    let across_y = np
        .getattr("sin")?
        .call1((orientation,))?
        .call_method1("astype", ("float32",))?;
    let gx = data::<f32>(
        py,
        &features.getattr("gradient_x")?.get_item(slices.clone())?,
        "float32",
    )?;
    let gy = data::<f32>(
        py,
        &features.getattr("gradient_y")?.get_item(slices)?,
        "float32",
    )?;
    let ax = data::<f32>(py, &across_x, "float32")?;
    let ay = data::<f32>(py, &across_y, "float32")?;
    if [gx.len(), gy.len(), ax.len(), ay.len()]
        .iter()
        .any(|n| *n != h * w)
    {
        return Err(PyValueError::new_err(
            "Paired-rim feature dimensions differ",
        ));
    }
    let directional: Vec<f32> = (0..h * w).map(|i| gx[i] * ax[i] + gy[i] * ay[i]).collect();
    let gradient_scale = np
        .getattr("percentile")?
        .call1((
            array(
                py,
                &directional.iter().map(|v| v.abs()).collect::<Vec<_>>(),
                vec![h, w],
                "float32",
            )?,
            99.,
        ))?
        .extract::<f64>()?
        .max(1e-6) as f32;
    let noise: f64 = py
        .import("contour.vision.metal_recovery.gradient_watershed")?
        .getattr("_estimate_noise_sigma")?
        .call1((features.getattr("denoised")?,))?
        .extract()?;
    let contrast_scale = (5. * noise).max(16.) as f32;
    let directional = array(py, &directional, vec![h, w], "float32")?;
    let grid_x = array(
        py,
        &(0..h * w).map(|i| (i % w) as f32).collect::<Vec<_>>(),
        vec![h, w],
        "float32",
    )?;
    let grid_y = array(
        py,
        &(0..h * w).map(|i| (i / w) as f32).collect::<Vec<_>>(),
        vec![h, w],
        "float32",
    )?;
    let structural = py.import("contour.vision.metal_recovery.structural_watershed")?;
    let remap = structural.getattr("_remap_offset")?;
    let intensity_values = data::<f32>(py, &intensity, "float32")?;
    let mut best = vec![0f32; h * w];
    for full_width in structural.getattr("_RIBBON_HALF_WIDTHS")?.try_iter()? {
        let full_width: f64 = full_width?.extract()?;
        let half = (full_width / step as f64) as f32;
        let outside = ((full_width + 3.) / step as f64) as f32;
        let offset_x: Vec<f32> = ax.iter().map(|v| v * half).collect();
        let offset_y: Vec<f32> = ay.iter().map(|v| v * half).collect();
        let call = |values: &Bound<'py, PyAny>, dx: Vec<f32>, dy: Vec<f32>| -> PyResult<Vec<f32>> {
            data(
                py,
                &remap.call1((
                    values,
                    &grid_x,
                    &grid_y,
                    array(py, &dx, vec![h, w], "float32")?,
                    array(py, &dy, vec![h, w], "float32")?,
                ))?,
                "float32",
            )
        };
        let positive_gradient = call(&directional, offset_x.clone(), offset_y.clone())?;
        let negative_gradient = call(
            &directional,
            offset_x.iter().map(|v| -v).collect(),
            offset_y.iter().map(|v| -v).collect(),
        )?;
        let outer_positive = call(
            &intensity,
            ax.iter().map(|v| v * outside).collect(),
            ay.iter().map(|v| v * outside).collect(),
        )?;
        let outer_negative = call(
            &intensity,
            ax.iter().map(|v| -v * outside).collect(),
            ay.iter().map(|v| -v * outside).collect(),
        )?;
        for i in 0..best.len() {
            let polarity = minimum(
                positive(-positive_gradient[i] / gradient_scale),
                positive(negative_gradient[i] / gradient_scale),
            );
            let fill = (minimum(
                intensity_values[i] - outer_positive[i],
                intensity_values[i] - outer_negative[i],
            ) / contrast_scale)
                .clamp(0., 1.);
            best[i] = maximum(best[i], polarity * fill);
        }
    }
    for v in &mut best {
        *v = v.clamp(0., 1.);
    }
    array(py, &best, vec![h, w], "float32")
}
fn parameter(p: &Bound<'_, PyAny>, name: &str, default: f64) -> PyResult<f64> {
    p.py()
        .import("builtins")?
        .getattr("float")?
        .call1((p.call_method1("get", (name, default))?,))?
        .extract()
}
#[pyfunction]
pub fn recover_ribbons<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    mask: Bound<'py, PyAny>,
    evidence: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<RecoveredRibbons<'py>> {
    let (h, w): (usize, usize) = mask.getattr("shape")?.extract()?;
    let mut recovered = vec![0u8; h * w];
    if !parameters
        .call_method1("get", ("paired_rim_recovery_enabled", true))?
        .is_truthy()?
    {
        return Ok((
            mask,
            array(py, &recovered, vec![h, w], "uint8")?.call_method1("astype", ("bool",))?,
            0,
            0.,
            0.,
        ));
    }
    if !image.getattr("shape")?.eq(mask.getattr("shape")?)?
        || !evidence.getattr("shape")?.eq(mask.getattr("shape")?)?
    {
        return Err(PyValueError::new_err(
            "Ribbon image, mask and evidence dimensions differ",
        ));
    }
    let sensitivity = parameter(&parameters, "gradient_field_sensitivity", 1.)?.clamp(0.25, 4.);
    let evidence_limit = (0.05 / sensitivity).clamp(0.02, 0.2);
    let noise: f64 = py
        .import("contour.vision.metal_recovery.gradient_watershed")?
        .getattr("_estimate_noise_sigma")?
        .call1((&image,))?
        .extract()?;
    let contrast_limit = (6. * noise).max(24.) / sensitivity;
    let mask_values = data::<f64>(py, &mask, "float64")?;
    let evidence = data::<f32>(py, &evidence, "float32")?;
    let candidates: Vec<u8> = (0..h * w)
        .map(|i| u8::from(evidence[i] >= evidence_limit as f32 && mask_values[i] == 0.))
        .collect();
    let cv = py.import("cv2")?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let components = cv
        .getattr("connectedComponentsWithStats")?
        .call((array(py, &candidates, vec![h, w], "uint8")?,), Some(&kw))?;
    let count: usize = components.get_item(0)?.extract()?;
    let labels = data::<i32>(py, &components.get_item(1)?, "int32")?;
    let stats = data::<i32>(py, &components.get_item(2)?, "int32")?;
    let module = py.import("contour.vision.metal_recovery.graph_multi_separator")?;
    let min_area: i32 = module.getattr("_RIBBON_RECOVERY_MIN_AREA")?.extract()?;
    let max_width: f64 = module.getattr("_RIBBON_RECOVERY_MAX_WIDTH")?.extract()?;
    let min_length: f64 = module.getattr("_RIBBON_RECOVERY_MIN_LENGTH")?.extract()?;
    let min_aspect: f64 = module
        .getattr("_RIBBON_RECOVERY_MIN_ASPECT_RATIO")?
        .extract()?;
    let kernel = array(py, &[1u8; 81], vec![9, 9], "uint8")?;
    let median = py.import("numpy")?.getattr("median")?;
    let mut accepted = 0;
    for id in 1..count {
        let x = stats[5 * id] as usize;
        let y = stats[5 * id + 1] as usize;
        let cw = stats[5 * id + 2] as usize;
        let ch = stats[5 * id + 3] as usize;
        if stats[5 * id + 4] < min_area {
            continue;
        }
        let mut points = vec![];
        for yy in 0..ch {
            for xx in 0..cw {
                if labels[(y + yy) * w + x + xx] == id as i32 {
                    points.extend([xx as f32, yy as f32]);
                }
            }
        }
        let rect = cv.getattr("minAreaRect")?.call1((array(
            py,
            &points,
            vec![points.len() / 2, 2],
            "float32",
        )?,))?;
        let (a, b): (f64, f64) = rect.get_item(1)?.extract()?;
        let width = a.min(b);
        let length = a.max(b);
        if width > max_width || length < min_length || length / width.max(1.) < min_aspect {
            continue;
        }
        let x0 = x.saturating_sub(4);
        let y0 = y.saturating_sub(4);
        let x1 = w.min(x + cw + 4);
        let y1 = h.min(y + ch + 4);
        let (lh, lw) = (y1 - y0, x1 - x0);
        let mut component = vec![0u8; lh * lw];
        for yy in 0..lh {
            for xx in 0..lw {
                component[yy * lw + xx] = u8::from(labels[(y0 + yy) * w + x0 + xx] == id as i32);
            }
        }
        let dilated = cv
            .getattr("dilate")?
            .call1((array(py, &component, vec![lh, lw], "uint8")?, &kernel))?;
        let dilated = data::<u8>(py, &dilated, "uint8")?;
        let ring: Vec<u8> = dilated
            .iter()
            .zip(&component)
            .map(|(a, b)| u8::from(*a > 0 && *b == 0))
            .collect();
        if !ring.iter().any(|v| *v > 0) {
            continue;
        }
        let local = image.get_item((
            PySlice::new(py, y0 as isize, y1 as isize, 1),
            PySlice::new(py, x0 as isize, x1 as isize, 1),
        ))?;
        let cm = array(py, &component, vec![lh, lw], "uint8")?.call_method1("astype", ("bool",))?;
        let rm = array(py, &ring, vec![lh, lw], "uint8")?.call_method1("astype", ("bool",))?;
        let contrast = median
            .call1((local.get_item(cm)?,))?
            .call_method1("__sub__", (median.call1((local.get_item(rm)?,))?,))?
            .extract::<f64>()?;
        if contrast < contrast_limit {
            continue;
        }
        for yy in 0..lh {
            for xx in 0..lw {
                if component[yy * lw + xx] != 0 {
                    recovered[(y0 + yy) * w + x0 + xx] = 1;
                }
            }
        }
        accepted += 1;
    }
    let result: Vec<u8> = (0..h * w)
        .map(|i| {
            if mask_values[i] > 0. || recovered[i] != 0 {
                255
            } else {
                0
            }
        })
        .collect();
    Ok((
        array(py, &result, vec![h, w], "uint8")?,
        array(py, &recovered, vec![h, w], "uint8")?.call_method1("astype", ("bool",))?,
        accepted,
        evidence_limit,
        contrast_limit,
    ))
}

#[pyfunction]
pub fn rim_fallback_diagnostic<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, f64, f64, bool)> {
    let paired = paired_rim_core(py, features.clone())?;
    let (h, w): (usize, usize) = features
        .getattr("core_evidence")?
        .getattr("shape")?
        .extract()?;
    let step: usize = py
        .import("contour.vision.metal_recovery.graph_multi_separator")?
        .getattr("_PAIRED_RIM_SAMPLE_STEP")?
        .extract()?;
    let core = features.getattr("core_evidence")?.get_item((
        PySlice::new(py, 0, h as isize, step as isize),
        PySlice::new(py, 0, w as isize, step as isize),
    ))?;
    let core = data::<f32>(py, &core, "float32")?;
    let values = data::<f32>(py, &paired, "float32")?;
    let threshold = parameter(&parameters, "paired_rim_evidence_threshold", 0.25)? as f32;
    let supported = core.iter().filter(|v| **v >= threshold).count();
    let missing = values
        .iter()
        .zip(&core)
        .filter(|(a, b)| **a >= threshold && **b < threshold)
        .count();
    let core_fraction = supported as f64 / core.len() as f64;
    let missing_fraction = missing as f64 / core.len() as f64;
    let min_core = parameter(&parameters, "paired_rim_fallback_min_core_fraction", 0.1)?;
    let min_missing = parameter(&parameters, "paired_rim_fallback_fraction", 0.04)?;
    let fallback = !(core_fraction < min_core || missing_fraction < min_missing);
    Ok((paired, core_fraction, missing_fraction, fallback))
}

#[pyfunction]
pub fn guarded_otsu_fallback<'py>(
    py: Python<'py>,
    image: Bound<'py, PyAny>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if !parameters
        .call_method1("get", ("paired_rim_fallback_enabled", true))?
        .is_truthy()?
    {
        return Ok(None);
    }
    let clock = py.import("time")?.getattr("perf_counter")?;
    let analysis_started: f64 = clock.call0()?.extract()?;
    let (paired, core_fraction, missing_fraction, use_fallback) =
        rim_fallback_diagnostic(py, features, parameters.clone())?;
    let analysis_ms = (clock.call0()?.extract::<f64>()? - analysis_started) * 1000.;
    if !use_fallback {
        return Ok(None);
    }
    let fallback_started: f64 = clock.call0()?.extract()?;
    let kw = PyDict::new(py);
    kw.set_item("otsu_offset", 0.)?;
    kw.set_item("dark_foreground", false)?;
    let mask = py
        .import("contour.vision.metal_recovery.segmentation")?
        .getattr("otsu_segmentation_mask")?
        .call((&image,), Some(&kw))?;
    let (h, w): (usize, usize) = image.getattr("shape")?.extract()?;
    let cv = py.import("cv2")?;
    let kw = PyDict::new(py);
    kw.set_item("interpolation", cv.getattr("INTER_LINEAR")?)?;
    let preview = cv.getattr("resize")?.call((paired, (w, h)), Some(&kw))?;
    let (mask, recovered, count, evidence_limit, contrast_limit) =
        recover_ribbons(py, image, mask, preview.clone(), parameters)?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let labels = cv
        .getattr("connectedComponents")?
        .call(
            (mask
                .call_method1("__gt__", (0,))?
                .call_method1("astype", ("uint8",))?,),
            Some(&kw),
        )?
        .get_item(1)?;
    let fallback_ms = (clock.call0()?.extract::<f64>()? - fallback_started) * 1000.;
    let result = PyDict::new(py);
    result.set_item(
        "confidence_map",
        mask.call_method1("astype", ("float32",))?
            .call_method1("__truediv__", (255.,))?,
    )?;
    result.set_item("mask", mask)?;
    result.set_item("labels", labels.call_method1("astype", ("int32",))?)?;
    result.set_item("paired_preview", preview)?;
    result.set_item("recovered_ribbons", recovered)?;
    result.set_item("recovered_count", count)?;
    result.set_item("evidence_limit", evidence_limit)?;
    result.set_item("contrast_limit", contrast_limit)?;
    result.set_item("core_fraction", core_fraction)?;
    result.set_item("missing_fraction", missing_fraction)?;
    result.set_item("analysis_ms", analysis_ms)?;
    result.set_item("fallback_ms", fallback_ms)?;
    Ok(Some(result))
}
