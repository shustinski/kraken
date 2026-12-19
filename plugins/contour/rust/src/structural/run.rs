use super::{cast, zeros};
use pyo3::{
    prelude::*,
    types::{PyDict, PySlice},
};
#[pyfunction]
fn structural_run<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    watershed: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
    check_presence: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let utils = py.import("contour.utils")?;
    let source = utils.call_method1("ensure_uint8", (gray,))?;
    let shape = source
        .getattr("shape")?
        .get_item(PySlice::new(py, 0, 2, 1))?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let empty = np.call_method("zeros", (&shape,), Some(&kw))?;
    let types=py.import("contour.vision.metal_recovery.structural_watershed_parts.structural_watershed_config_object")?;
    let debug_module =
        py.import("contour.vision.metal_recovery.structural_watershed_parts.debug_images")?;
    let empty_result = || -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("mask", &empty)?;
        kw.set_item("instance_labels", zeros(py, &empty, "int32")?)?;
        kw.set_item(
            "debug_images",
            debug_module.call_method1("_empty_debug", (&empty,))?,
        )?;
        types
            .getattr("StructuralWatershedResult")?
            .call((), Some(&kw))
    };
    if source.getattr("ndim")?.extract::<usize>()? != 2
        || source.getattr("size")?.extract::<usize>()? == 0
    {
        return empty_result();
    }
    let gradient = py.import("contour.vision.metal_recovery.gradient_watershed")?;
    let ws = match watershed {
        Some(w) if w.is_truthy()? => w.clone(),
        _ => gradient.getattr("GradientWatershedConfig")?.call0()?,
    };
    let st = match config {
        Some(c) if c.is_truthy()? => c.clone(),
        _ => {
            let kw = PyDict::new(py);
            kw.set_item(
                "smoothing_sigma",
                ws.getattr("smoothing_sigma")?.extract::<f64>()?,
            )?;
            py.import("contour.vision.metal_recovery.structural_watershed_parts.clamped_structural_watershed_config")?.call_method("clamped_structural_watershed_config",(),Some(&kw))?
        }
    };
    if check_presence {
        let kw = PyDict::new(py);
        kw.set_item(
            "smoothing_sigma",
            st.getattr("smoothing_sigma")?.extract::<f64>()?,
        )?;
        let presence = gradient.call_method("analyze_metal_presence", (&source,), Some(&kw))?;
        if !presence.getattr("has_metal")?.is_truthy()? {
            return empty_result();
        }
    }
    let features = super::features::structural_extract(py, &source, &st)?;
    let kw = PyDict::new(py);
    kw.set_item("check_presence", false)?;
    let seeds = gradient.call_method("build_conductor_seeds", (&source, &ws), Some(&kw))?;
    let (core, groove, limit) = if seeds.is_none() {
        (empty.clone(), empty.clone(), 0.)
    } else {
        (
            seeds.getattr("core_seeds")?,
            seeds.getattr("groove_seeds")?,
            seeds.getattr("metal_limit")?.extract::<f64>()?,
        )
    };
    let variant = st.getattr("variant")?.extract::<String>()?;
    let keep_instances = [
        "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
    ]
    .contains(&variant.as_str());
    let geodesic =
        ["s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14"].contains(&variant.as_str());
    let link_ridge = ["s8", "s10", "s12", "s14"].contains(&variant.as_str());
    let link_wide = ["s9", "s10", "s11", "s14"].contains(&variant.as_str());
    let bands = ["s13", "s14"].contains(&variant.as_str());
    let aware = ["s12", "s14"].contains(&variant.as_str());
    let separator = ["s11", "s14"].contains(&variant.as_str());
    let defs = py.import("contour.vision.metal_recovery.marker_consolidation_parts.ridge_link")?;
    let mut consolidation = defs.getattr("MarkerConsolidationStats")?.call0()?;
    let mut ridge_raw = empty.clone();
    let extra = PyDict::new(py);
    let (mask, markers, cost, fg, bg, ridge, wide, instances) = if variant == "s1" {
        let r = super::competition::structural_existing(py, &features, &core, &groove, limit)?;
        let mask = r.get_item(0)?;
        let instances = super::competition::structural_binary_labels(py, &mask)?;
        (
            mask,
            r.get_item(1)?,
            r.get_item(2)?,
            r.get_item(3)?,
            r.get_item(4)?,
            r.get_item(5)?,
            r.get_item(6)?,
            instances,
        )
    } else {
        let (raw, ridge) = super::markers::structural_ridge_markers(py, &features, &st)?;
        ridge_raw = raw;
        let wide = super::wide::structural_wide_markers(py, &features, &core, &st)?;
        let mut logical = None;
        let fg = if link_ridge || link_wide || bands || separator {
            let kw = PyDict::new(py);
            for (k, name) in [
                ("intensity", "denoised"),
                ("ridge_confidence", "ridge_confidence"),
                ("ridge_orientation", "ridge_orientation"),
                ("structure_orientation", "structure_orientation"),
                ("coherence", "coherence"),
                ("persistent_edge", "persistent_edge"),
                ("magnitude", "magnitude"),
                ("rim_response", "rim_response"),
                ("gradient_x", "gradient_x"),
                ("gradient_y", "gradient_y"),
            ] {
                kw.set_item(k, features.getattr(name)?)?;
            }
            let evidence = defs.getattr("ConsolidationEvidence")?.call((), Some(&kw))?;
            let result = super::orchestration::structural_consolidate(
                py,
                &ridge,
                &wide,
                &evidence,
                (
                    link_ridge,
                    link_wide,
                    bands,
                    aware,
                    separator,
                    st.getattr("min_marker_area")?.extract()?,
                    st.getattr("wide_interior_radius")?.extract()?,
                ),
            )?;
            let labels = result.getattr("combined_labels")?;
            consolidation = result.getattr("stats")?;
            extra.update(
                result
                    .getattr("debug_images")?
                    .cast::<PyDict>()?
                    .as_mapping(),
            )?;
            extra.set_item(
                "metal_structural_logical_markers_i32",
                cast(&np, &labels, "int32")?,
            )?;
            let fg = cast(
                &np,
                &np.call_method1("where", (np.call_method1("greater", (&labels, 0))?, 255, 0))?,
                "uint8",
            )?;
            logical = Some(labels);
            fg
        } else {
            super::wide::structural_combine_foreground(py, &ridge, &wide)?
        };
        let bg = if keep_instances {
            super::wide::structural_substrate(py, &features, &fg)?
        } else {
            super::wide::structural_background(py, &features, &ridge, &fg, &st)?
        };
        let cost = super::competition::structural_boundary_cost(py, &features, &st)?;
        let (mask, markers, instances) = if geodesic {
            let markers =
                super::competition::structural_geodesic(py, &fg, &bg, &cost, logical.as_ref())?;
            let instances = super::structural_finalize_labels(py, &markers)?;
            let mask = cast(
                &np,
                &np.call_method1(
                    "where",
                    (np.call_method1("greater", (&instances, 0))?, 255, 0),
                )?,
                "uint8",
            )?;
            (mask, markers, instances)
        } else {
            let (mut mask, markers) =
                super::competition::structural_instance(py, &fg, &bg, &cost, keep_instances)?;
            let instances = super::structural_finalize_labels(py, &markers)?;
            if keep_instances {
                mask = cast(
                    &np,
                    &np.call_method1(
                        "where",
                        (np.call_method1("greater", (&instances, 0))?, 255, 0),
                    )?,
                    "uint8",
                )?;
                mask = super::competition::structural_restore_binary(py, &mask)?;
            }
            (mask, markers, instances)
        };
        (mask, markers, cost, fg, bg, ridge, wide, instances)
    };
    let (instance_count, fragment_count) =
        super::competition::structural_instance_stats(py, &instances)?;
    let kw = PyDict::new(py);
    for (k, v) in [
        ("ridge_raw", &ridge_raw),
        ("ridge_markers", &ridge),
        ("wide_markers", &wide),
        ("fg_markers", &fg),
        ("bg_markers", &bg),
        ("cost", &cost),
        ("watershed_labels", &markers),
        ("instance_labels", &instances),
        ("mask", &mask),
    ] {
        kw.set_item(k, v)?;
    }
    let debug = debug_module.call_method("_debug_images", (&features,), Some(&kw))?;
    debug.call_method1("update", (extra,))?;
    let kw = PyDict::new(py);
    kw.set_item("mask", utils.call_method1("ensure_binary_mask", (mask,))?)?;
    kw.set_item("instance_labels", cast(&np, &instances, "int32")?)?;
    kw.set_item("debug_images", debug)?;
    kw.set_item("instance_count", instance_count)?;
    kw.set_item("label_fragment_count", fragment_count)?;
    kw.set_item("consolidation", consolidation)?;
    types
        .getattr("StructuralWatershedResult")?
        .call((), Some(&kw))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_run, m)?)?;
    Ok(())
}
