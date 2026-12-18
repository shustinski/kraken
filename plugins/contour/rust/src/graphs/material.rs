use super::{array, data};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
fn parameter(p: &Bound<'_, PyAny>, name: &str, default: f64) -> PyResult<f64> {
    p.py()
        .import("builtins")?
        .getattr("float")?
        .call1((p.call_method1("get", (name, default))?,))?
        .extract()
}
fn mean(values: &[f64], labels: &[i32], areas: &[usize]) -> Vec<f64> {
    let mut sums = vec![0.; areas.len()];
    for (i, v) in values.iter().enumerate() {
        sums[labels[i] as usize] += v;
    }
    for (i, v) in sums.iter_mut().enumerate() {
        *v /= areas[i].max(1) as f64;
    }
    sums
}
#[pyfunction]
pub fn graph_classify_material<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = labels.getattr("shape")?.extract()?;
    let mut labels = data::<i32>(py, &labels, "int32")?;
    for v in &mut labels {
        *v = (*v).max(0);
    }
    let count = labels.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut areas = vec![0usize; count];
    for label in &labels {
        areas[*label as usize] += 1;
    }
    let core_values = data::<f64>(py, &features.getattr("core_evidence")?, "float64")?;
    let substrate_values = data::<f64>(py, &features.getattr("substrate_evidence")?, "float64")?;
    let contrast_values = data::<f64>(py, &features.getattr("local_contrast")?, "float64")?;
    let mut gray = data::<f32>(py, &features.getattr("denoised")?, "float32")?;
    if [
        core_values.len(),
        substrate_values.len(),
        contrast_values.len(),
        gray.len(),
    ]
    .iter()
    .any(|n| *n != labels.len())
    {
        return Err(PyValueError::new_err(
            "Material feature dimensions differ from the partition",
        ));
    }
    for v in &mut gray {
        *v /= 255f32;
    }
    let gray_array = array(py, &gray, shape.clone(), "float32")?;
    let median = if gray.is_empty() {
        0.5
    } else {
        py.import("numpy")?
            .getattr("median")?
            .call1((gray_array,))?
            .extract::<f64>()?
    };
    let core = mean(&core_values, &labels, &areas);
    let substrate = mean(&substrate_values, &labels, &areas);
    let contrast = mean(&contrast_values, &labels, &areas);
    let intensity = mean(
        &gray.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        &labels,
        &areas,
    );
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "uint8")?;
    let kernel = np.getattr("ones")?.call(((3, 3),), Some(&kw))?;
    let float_labels: Vec<f32> = labels.iter().map(|v| *v as f32).collect();
    let boundary = cv.getattr("morphologyEx")?.call1((
        array(py, &float_labels, shape.clone(), "float32")?,
        cv.getattr("MORPH_GRADIENT")?,
        kernel,
    ))?;
    let boundaries = data::<f32>(py, &boundary, "float32")?;
    let boundary_mask: Vec<f64> = boundaries
        .iter()
        .map(|v| if *v != 0. { 1. } else { 0. })
        .collect();
    let boundary_side_values: Vec<f64> = contrast_values
        .iter()
        .zip(&boundary_mask)
        .map(|(a, b)| a * b)
        .collect();
    let mut boundary_side = mean(&boundary_side_values, &labels, &areas);
    let fraction = mean(&boundary_mask, &labels, &areas);
    for i in 0..count {
        boundary_side[i] /= fraction[i].max(1e-3);
    }
    let core_weight = parameter(&parameters, "core_evidence_weight", 1.)?;
    let intensity_weight = parameter(&parameters, "intensity_evidence_weight", 0.45)?;
    let contrast_weight = parameter(&parameters, "local_contrast_evidence_weight", 0.8)?;
    let boundary_weight = parameter(&parameters, "boundary_side_evidence_weight", 0.6)?;
    let substrate_weight = parameter(&parameters, "substrate_evidence_weight", 1.)?;
    let metal_threshold = parameter(&parameters, "minimum_metal_confidence", 0.52)?;
    let background_threshold = metal_threshold.min(parameter(
        &parameters,
        "minimum_background_confidence",
        0.48,
    )?);
    let policy = parameters
        .call_method1("get", ("ambiguous_region_policy", "background"))?
        .str()?
        .to_str()?
        .to_string();
    let mut confidence = vec![0f64; count];
    let mut selected = vec![false; count];
    for i in 0..count {
        let seed = core[i] + substrate[i];
        let core_signal = if seed >= 1e-3 {
            core[i] / seed.max(1e-6)
        } else {
            0.
        };
        let substrate_signal = if seed >= 1e-3 {
            substrate[i] / seed.max(1e-6)
        } else {
            0.
        };
        let distance = ((intensity[i] - median).abs() * 2.).clamp(0., 1.);
        let positive = core_weight * core_signal
            + intensity_weight * distance
            + contrast_weight * contrast[i]
            + boundary_weight * boundary_side[i];
        let negative = substrate_weight * substrate_signal;
        let mut value = positive / (positive + negative).max(1e-6);
        value *= 1. - 0.85 * substrate_signal * (1. - core_signal);
        value = value.max(0.8 * core_signal * (1. - substrate_signal));
        if positive + negative <= 1e-6 || i == 0 {
            value = 0.;
        }
        confidence[i] = value;
        let mut metal = value >= metal_threshold;
        let ambiguous = value > background_threshold && !metal;
        if policy == "metal" || (policy == "preserve" && core_signal >= 0.5) {
            metal |= ambiguous;
        }
        selected[i] = metal && i > 0 && areas[i] > 0;
    }
    let mut remap = vec![0i32; count];
    let mut next = 1;
    for i in 1..count {
        if selected[i] {
            remap[i] = next;
            next += 1;
        }
    }
    let instances: Vec<i32> = labels.iter().map(|v| remap[*v as usize]).collect();
    let mask: Vec<u8> = instances
        .iter()
        .map(|v| if *v > 0 { 255 } else { 0 })
        .collect();
    let map: Vec<f32> = labels
        .iter()
        .map(|v| confidence[*v as usize] as f32)
        .collect();
    let map = array(py, &map, shape.clone(), "float32")?;
    let region: Vec<f32> = confidence.iter().map(|v| *v as f32).collect();
    let debug = PyDict::new(py);
    let to_u8 = py
        .import("contour.vision.metal_recovery.features")?
        .getattr("float_map_to_u8")?;
    debug.set_item("metal_material_confidence", to_u8.call1((&map,))?)?;
    debug.set_item(
        "metal_material_core_evidence",
        to_u8.call1((features.getattr("core_evidence")?,))?,
    )?;
    debug.set_item(
        "metal_material_substrate_evidence",
        to_u8.call1((features.getattr("substrate_evidence")?,))?,
    )?;
    py.import("contour.vision.metal_recovery.material_classifier")?
        .getattr("MaterialClassificationResult")?
        .call1((
            array(py, &mask, shape.clone(), "uint8")?,
            array(py, &instances, shape, "int32")?,
            map,
            array(py, &region, vec![count], "float32")?,
            debug,
        ))
}
