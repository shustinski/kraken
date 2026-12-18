//! Preserve automatic recognition's candidate order, ties and provenance.
//! Only the previous local candidate must remain alive during the stability
//! search. The count history is retained in the settings snapshot.
use pyo3::{prelude::*, types::PyDict};

fn count(result: &Bound<'_, PyAny>) -> PyResult<usize> {
    let mut n = 0;
    for p in result.getattr("accepted")?.try_iter()? {
        n += usize::from(!p?.getattr("is_hole")?.is_truthy()?);
    }
    Ok(n)
}
fn filtered<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.getattr("debug_images")?
        .call_method1("get", ("metal_filtered_mask",))
}
fn variant<'py>(config: &Bound<'py, PyAny>, strategy: &str) -> PyResult<Bound<'py, PyAny>> {
    let py = config.py();
    let opts = PyDict::new(py);
    opts.set_item("segmentation_strategy", strategy)?;
    opts.set_item(
        "use_wide_conductor_gradient",
        strategy == "gradient_watershed",
    )?;
    py.import("dataclasses")?
        .call_method("replace", (config,), Some(&opts))
}

type LocalResult<'py> = (Option<Bound<'py, PyAny>>, Option<f64>, Vec<usize>);

#[pyfunction]
#[pyo3(signature=(gray,config,source,reference,defer))]
fn stable_local<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    source: &Bound<'py, PyAny>,
    reference: &Bound<'py, PyAny>,
    defer: bool,
) -> PyResult<LocalResult<'py>> {
    let total = count(reference)?;
    let step = config
        .getattr("auto_source_contrast_step")?
        .extract::<f64>()?
        .max(0.);
    let mut history = Vec::new();
    if total < 100 || step <= 0. || gray.getattr("size")?.extract::<f64>()? / total as f64 >= 50000.
    {
        return Ok((None, None, history));
    }
    let facade = py.import("contour.vision.metal_recovery.detector")?;
    let detect = facade.getattr("_detect_metalization_explicit")?;
    let base = variant(config, "local_adaptive")?;
    let initial = config
        .getattr("min_object_source_contrast")?
        .extract::<f64>()?;
    let mut last = None;
    let args = PyDict::new(py);
    args.set_item("source_image", source)?;
    args.set_item("include_axis_debug", false)?;
    args.set_item("defer_debug", defer)?;
    let fields = PyDict::new(py);
    let replace = py.import("dataclasses")?.getattr("replace")?;
    for i in 0..6 {
        let level = (initial + i as f64 * step).min(255.);
        fields.set_item("min_object_source_contrast", level)?;
        let settings = replace.call((&base,), Some(&fields))?;
        let candidate = detect.call((gray, settings), Some(&args))?;
        let n = count(&candidate)?;
        history.push(n);
        if let Some((prev, prev_level, prior)) = last.take() {
            let tolerance = (0.01 * n.max(prior) as f64).round_ties_even().max(1.) as usize;
            if i >= 2 && n.abs_diff(prior) <= tolerance {
                let drop = (0.01 * history[0].max(1) as f64).ceil().max(1.) as usize;
                if history[0].saturating_sub(prior) >= drop
                    && prior.abs_diff(total) as f64 <= 0.10 * prior.max(total) as f64
                {
                    let agreement = facade
                        .call_method1("_mask_iou", (filtered(&prev)?, filtered(reference)?))?
                        .extract::<f64>()?;
                    if agreement >= 0.9
                        || (agreement >= 0.8
                            && prior > total
                            && prior as f64 <= 1.05 * total as f64)
                    {
                        return Ok((Some(prev), Some(prev_level), history));
                    }
                }
                break;
            }
        }
        last = Some((candidate, level, n));
    }
    Ok((None, None, history))
}

#[pyfunction]
#[pyo3(signature=(gray,config,source,defer))]
fn auto_metal<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    source: &Bound<'py, PyAny>,
    defer: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let facade = py.import("contour.vision.metal_recovery.detector_parts.detect_metalization")?;
    let detect = facade.getattr("_detect_metalization_explicit")?;
    let replace = py.import("dataclasses")?.getattr("replace")?;
    let args = PyDict::new(py);
    args.set_item("source_image", source)?;
    args.set_item("defer_debug", true)?;
    let legacy_config = variant(config, "legacy_otsu")?;
    let watershed_config = variant(config, "gradient_watershed")?;
    let legacy = detect.call((gray, &legacy_config), Some(&args))?;
    let watershed = detect.call((gray, &watershed_config), Some(&args))?;
    let n = count(&legacy)?;
    let w = count(&watershed)?;
    let sigma = PyDict::new(py);
    sigma.set_item(
        "smoothing_sigma",
        config.getattr("watershed_smoothing_sigma")?,
    )?;
    let presence = facade.call_method("analyze_metal_presence", (gray,), Some(&sigma))?;
    let coherence = presence
        .getattr("coherent_contrast_fraction")?
        .extract::<f64>()?;
    let mut selected = legacy.clone();
    let mut strategy = "legacy_otsu";
    let mut contrast = config.getattr("min_contrast")?.extract::<f64>()?;
    let mut refined_count = None;
    let dense = gray.getattr("size")?.extract::<f64>()? / (n.max(1) as f64) < 10000.;
    let close = n.abs_diff(w) as f64 <= 0.05 * n.max(w) as f64;
    if !presence.getattr("has_metal")?.is_truthy()?
        || (w > 0
            && (coherence < 0.30 || n == 0 || w as f64 <= 0.80 * n as f64 || (dense && close)))
    {
        selected = watershed.clone();
        strategy = "gradient_watershed";
    } else if w > 0 && dense && n as f64 <= 0.9 * w as f64 {
        let separators = facade.call_method1("_extended_separator_mask", (gray, config))?;
        let binary = legacy
            .getattr("debug_images")?
            .call_method1("get", ("metal_binary_mask",))?;
        if !separators.is_none() && !binary.is_none() {
            let cv = py.import("cv2")?;
            let mask = cv.call_method1(
                "bitwise_and",
                (binary, cv.call_method1("bitwise_not", (separators,))?),
            )?;
            let opts = args.copy()?;
            opts.set_item("mask_override", mask)?;
            let hybrid = detect.call((gray, &legacy_config), Some(&opts))?;
            let h = count(&hybrid)?;
            if n < h && h as f64 <= (1.05 * w as f64).round_ties_even() {
                selected = hybrid;
                strategy = "legacy_otsu_extended_separators";
            }
        }
    }
    if selected.is(&legacy) && w as f64 >= 1.15 * n as f64 {
        let next = (contrast
            + config
                .getattr("auto_contrast_step")?
                .extract::<f64>()?
                .max(0.))
        .min(255.);
        if next > contrast {
            let opts = PyDict::new(py);
            opts.set_item("min_contrast", next)?;
            let cfg = replace.call((&legacy_config,), Some(&opts))?;
            let refined = detect.call((gray, cfg), Some(&args))?;
            refined_count = Some(count(&refined)?);
            let compare = PyDict::new(py);
            compare.set_item("legacy", &legacy)?;
            compare.set_item("refined", &refined)?;
            compare.set_item("watershed", &watershed)?;
            if facade
                .call_method("_prefer_contrast_refined_legacy", (), Some(&compare))?
                .is_truthy()?
            {
                selected = refined;
                strategy = "legacy_otsu_contrast_refined";
                contrast = next;
            }
        }
    }
    let (local, level, counts) = stable_local(py, gray, config, source, &selected, true)?;
    if let Some(candidate) = local {
        let opts = PyDict::new(py);
        opts.set_item("min_object_source_contrast", level)?;
        let cfg = replace.call((variant(config, "local_adaptive")?,), Some(&opts))?;
        let refine = args.copy()?;
        refine.set_item("candidate", candidate)?;
        refine.set_item("reference", &selected)?;
        selected = facade.call_method("_refine_local_candidate", (gray, cfg), Some(&refine))?;
        strategy = "local_adaptive_source_refined";
    }
    if !defer {
        facade.call_method1("materialize_debug_images", (&selected,))?;
        if level.is_some() {
            let axes = facade.call_method1("axis_gradient_debug_images", (gray,))?;
            selected
                .getattr("debug_images")?
                .call_method1("update", (axes,))?;
        }
    }
    let snapshot = config.call_method0("to_snapshot")?;
    snapshot.set_item("auto_selected_strategy", strategy)?;
    snapshot.set_item("auto_selected_min_contrast", contrast)?;
    snapshot.set_item("auto_legacy_objects", n)?;
    snapshot.set_item("auto_watershed_objects", w)?;
    snapshot.set_item("auto_contrast_refined_objects", refined_count)?;
    snapshot.set_item("auto_local_source_contrast", level)?;
    snapshot.set_item("auto_local_objects", counts)?;
    selected.setattr("params_snapshot", snapshot)?;
    Ok(selected)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_metal, m)?)?;
    m.add_function(wrap_pyfunction!(stable_local, m)?)
}
