use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
#[pyfunction]
fn adaptive_segmentation_mask<'py>(
    py: Python<'py>,
    gray: Bound<'py, PyAny>,
    dark: bool,
    window: i64,
    c: f64,
    method: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let mode = cv.getattr(if dark {
        "THRESH_BINARY_INV"
    } else {
        "THRESH_BINARY"
    })?;
    let adaptive = cv.getattr(if method == "mean" {
        "ADAPTIVE_THRESH_MEAN_C"
    } else {
        "ADAPTIVE_THRESH_GAUSSIAN_C"
    })?;
    let mask = cv
        .getattr("adaptiveThreshold")?
        .call1((gray, 255, adaptive, mode, window, c))?;
    py.import("contour.utils")?
        .getattr("ensure_binary_mask")?
        .call1((mask,))
}
#[pyfunction]
fn stage_border_touch(points: Vec<(f64, f64)>, width: i64, height: i64, margin: i64) -> bool {
    let x = width.saturating_sub(1).max(0);
    let y = height.saturating_sub(1).max(0);
    let margin = margin.max(0);
    points.iter().any(|p| {
        p.0 <= margin as f64
            || p.1 <= margin as f64
            || p.0 >= (x - margin) as f64
            || p.1 >= (y - margin) as f64
    })
}
fn dimensions(polygon: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let bbox = polygon.getattr("bbox")?;
    Ok((bbox.get_item(2)?.extract()?, bbox.get_item(3)?.extract()?))
}
#[pyfunction]
fn stage_trace_length(polygon: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (w, h) = dimensions(polygon)?;
    Ok(if h > w { h } else { w })
}
#[pyfunction]
fn stage_trace_width(polygon: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (w, h) = dimensions(polygon)?;
    Ok(if h < w { h } else { w })
}
#[pyfunction]
fn stage_passes_trace(polygon: &Bound<'_, PyAny>, config: &Bound<'_, PyAny>) -> PyResult<bool> {
    if polygon.getattr("is_hole")?.is_truthy()? {
        return Ok(true);
    }
    let minimum: f64 = config.getattr("min_length_px")?.extract()?;
    if minimum > 0. && stage_trace_length(polygon)? < minimum {
        return Ok(false);
    }
    let maximum = config.getattr("max_width_px")?;
    if maximum.is_none() {
        return Ok(true);
    }
    let maximum: f64 = maximum.extract()?;
    if maximum <= 0. {
        return Ok(true);
    }
    Ok(stage_trace_width(polygon)? <= maximum)
}
#[pyfunction]
fn stage_non_hole_count(result: &Bound<'_, PyAny>) -> PyResult<usize> {
    let mut count = 0;
    for polygon in result.getattr("accepted")?.try_iter()? {
        if !polygon?.getattr("is_hole")?.is_truthy()? {
            count += 1;
        }
    }
    Ok(count)
}
#[pyfunction]
fn stage_mask_iou(
    py: Python<'_>,
    first: Option<Bound<'_, PyAny>>,
    second: Option<Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let (Some(first), Some(second)) = (first, second) else {
        return Ok(0.);
    };
    if first.is_none() || second.is_none() {
        return Ok(0.);
    }
    let a: Vec<usize> = first.getattr("shape")?.extract()?;
    let b: Vec<usize> = second.getattr("shape")?.extract()?;
    if a[..a.len().min(2)] != b[..b.len().min(2)] {
        return Ok(0.);
    }
    let binary = py.import("contour.utils")?.getattr("ensure_binary_mask")?;
    let first = binary.call1((first,))?;
    let second = binary.call1((second,))?;
    let a = PyBuffer::<u8>::get(&first)?.to_vec(py)?;
    let b = PyBuffer::<u8>::get(&second)?.to_vec(py)?;
    if a.len() != b.len() {
        return Err(PyValueError::new_err("Binary mask dimensions differ"));
    }
    let mut union = 0usize;
    let mut common = 0usize;
    for (a, b) in a.iter().zip(b) {
        if *a > 0 || b > 0 {
            union += 1;
        }
        if *a > 0 && b > 0 {
            common += 1;
        }
    }
    Ok(if union == 0 {
        0.
    } else {
        common as f64 / union as f64
    })
}
#[pyfunction]
fn stage_prefer_refined(
    py: Python<'_>,
    legacy: &Bound<'_, PyAny>,
    refined: &Bound<'_, PyAny>,
    watershed: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let old = stage_non_hole_count(legacy)?;
    let better = stage_non_hole_count(refined)?;
    let separated = stage_non_hole_count(watershed)?;
    if old == 0 || (separated as f64) < 1.15 * old as f64 {
        return Ok(false);
    }
    if better < old || (better as f64) > 1.05 * old as f64 {
        return Ok(false);
    }
    let mask = watershed
        .getattr("debug_images")?
        .call_method1("get", ("metal_filtered_mask",))?;
    let legacy_mask = legacy
        .getattr("debug_images")?
        .call_method1("get", ("metal_filtered_mask",))?;
    let refined_mask = refined
        .getattr("debug_images")?
        .call_method1("get", ("metal_filtered_mask",))?;
    let previous = stage_mask_iou(py, Some(legacy_mask), Some(mask.clone()))?;
    let refined = stage_mask_iou(py, Some(refined_mask), Some(mask))?;
    Ok(refined > previous)
}
#[pyfunction]
fn stage_extended_separator<'py>(
    py: Python<'py>,
    gray: Bound<'py, PyAny>,
    watershed: Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let seeds = py
        .import("contour.vision.metal_recovery.gradient_watershed")?
        .getattr("build_conductor_seeds")?
        .call1((gray, &watershed))?;
    if seeds.is_none() {
        return Ok(None);
    }
    let grooves = seeds.getattr("groove_seeds")?;
    if !py
        .import("numpy")?
        .getattr("any")?
        .call1((&grooves,))?
        .is_truthy()?
    {
        return Ok(None);
    }
    let span: i64 = watershed.getattr("valley_span_px")?.extract()?;
    let extension = span
        .checked_mul(4)
        .and_then(|v| v.checked_sub(3))
        .ok_or_else(|| PyValueError::new_err("Separator extension exceeds supported dimensions"))?
        .max(5)
        | 1;
    let cv = py.import("cv2")?;
    let horizontal = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_RECT")?, (extension, 3)))?;
    let vertical = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_RECT")?, (3, extension)))?;
    let h =
        cv.getattr("morphologyEx")?
            .call1((&grooves, cv.getattr("MORPH_OPEN")?, &horizontal))?;
    let v = cv
        .getattr("morphologyEx")?
        .call1((&grooves, cv.getattr("MORPH_OPEN")?, &vertical))?;
    let hc: i64 = cv.getattr("countNonZero")?.call1((h,))?.extract()?;
    let vc: i64 = cv.getattr("countNonZero")?.call1((v,))?.extract()?;
    let kernel = if hc >= vc { horizontal } else { vertical };
    Ok(Some(cv.getattr("morphologyEx")?.call1((
        grooves,
        cv.getattr("MORPH_CLOSE")?,
        kernel,
    ))?))
}
#[pyfunction]
fn stage_refine_local<'py>(
    py: Python<'py>,
    gray: Bound<'py, PyAny>,
    config: Bound<'py, PyAny>,
    source_image: Option<Bound<'py, PyAny>>,
    candidate: Bound<'py, PyAny>,
    reference: Bound<'py, PyAny>,
    defer_debug: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let count = stage_non_hole_count(&candidate)?;
    let Some(source_image) = source_image else {
        return Ok(candidate);
    };
    if count == 0 {
        return Ok(candidate);
    }
    if gray.getattr("size")?.extract::<f64>()? / (count as f64) < 10000. {
        return Ok(candidate);
    }
    let candidate_mask = candidate
        .getattr("debug_images")?
        .call_method1("get", ("metal_filtered_mask",))?;
    let reference_mask = reference
        .getattr("debug_images")?
        .call_method1("get", ("metal_filtered_mask",))?;
    if candidate_mask.is_none() || reference_mask.is_none() {
        return Ok(candidate);
    }
    let ensure = py.import("contour.utils")?.getattr("ensure_uint8")?;
    let cv = py.import("cv2")?;
    let source_gray = if source_image.getattr("ndim")?.extract::<usize>()? == 3 {
        cv.getattr("cvtColor")?.call1((
            ensure.call1((&source_image,))?,
            cv.getattr("COLOR_BGR2GRAY")?,
        ))?
    } else {
        ensure.call1((&source_image,))?
    };
    let mut refined = candidate_mask.call_method0("copy")?;
    let np = py.import("numpy")?;
    let gray_f32 = gray.call_method1("astype", ("float32",))?;
    let gx = np.getattr("abs")?.call1((cv.getattr("Sobel")?.call1((
        &gray_f32,
        cv.getattr("CV_32F")?,
        1,
        0,
    ))?,))?;
    let gy = np.getattr("abs")?.call1((cv.getattr("Sobel")?.call1((
        &gray_f32,
        cv.getattr("CV_32F")?,
        0,
        1,
    ))?,))?;
    let x: f64 = np
        .getattr("mean")?
        .call1((np.getattr("minimum")?.call1((gx, 255.))?,))?
        .extract()?;
    let y: f64 = np
        .getattr("mean")?
        .call1((np.getattr("minimum")?.call1((gy, 255.))?,))?
        .extract()?;
    if y >= 1.5 * x.max(0.1) {
        let kw = PyDict::new(py);
        kw.set_item(
            "bridge_px",
            config.getattr("auto_directional_gap_bridge_px")?,
        )?;
        kw.set_item(
            "min_source_intensity",
            config.getattr("auto_directional_gap_min_source_intensity")?,
        )?;
        refined = py
            .import("contour.vision.metal_recovery.detector_parts.directionally_bridge_mask")?
            .getattr("_directionally_bridge_mask")?
            .call((refined, source_gray), Some(&kw))?;
    }
    refined = py
        .import("contour._native.backend")?
        .getattr("restore_reference")?
        .call1((refined, ensure.call1((reference_mask,))?))?;
    let kw = PyDict::new(py);
    kw.set_item("source_image", source_image)?;
    kw.set_item("mask_override", refined)?;
    kw.set_item("include_axis_debug", false)?;
    kw.set_item("defer_debug", defer_debug)?;
    py.import("contour.vision.metal_recovery.detector_parts.detect_metalization_explicit")?
        .getattr("_detect_metalization_explicit")?
        .call((gray, config), Some(&kw))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stage_renumber, m)?)?;
    m.add_function(wrap_pyfunction!(adaptive_segmentation_mask, m)?)?;
    m.add_function(wrap_pyfunction!(stage_border_touch, m)?)?;
    m.add_function(wrap_pyfunction!(stage_trace_length, m)?)?;
    m.add_function(wrap_pyfunction!(stage_trace_width, m)?)?;
    m.add_function(wrap_pyfunction!(stage_passes_trace, m)?)?;
    m.add_function(wrap_pyfunction!(stage_non_hole_count, m)?)?;
    m.add_function(wrap_pyfunction!(stage_mask_iou, m)?)?;
    m.add_function(wrap_pyfunction!(stage_prefer_refined, m)?)?;
    m.add_function(wrap_pyfunction!(stage_extended_separator, m)?)?;
    m.add_function(wrap_pyfunction!(stage_refine_local, m)?)?;
    Ok(())
}

#[pyfunction]
fn stage_renumber(py: Python<'_>, polygons: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
    let integer = py.import("builtins")?.getattr("int")?;
    let mapping = PyDict::new(py);
    for (index, polygon) in polygons.iter().enumerate() {
        mapping.set_item(integer.call1((polygon.getattr("id")?,))?, index + 1)?;
    }
    for polygon in &polygons {
        let key = integer.call1((polygon.getattr("id")?,))?;
        polygon.setattr("id", mapping.as_any().get_item(key)?)?;
    }
    for polygon in &polygons {
        let parent = polygon.getattr("parent_id")?;
        if !parent.is_none() {
            let key = integer.call1((&parent,))?;
            polygon.setattr("parent_id", mapping.get_item(key)?.unwrap_or(parent))?;
        }
    }
    Ok(())
}
