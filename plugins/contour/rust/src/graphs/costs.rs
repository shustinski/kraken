use super::{array, data};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};
fn number(p: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    p.py()
        .import("builtins")?
        .getattr("float")?
        .call1((p.call_method1("get", (key, default))?,))?
        .extract()
}
fn integer(p: &Bound<'_, PyAny>, key: &str, default: i64) -> PyResult<i64> {
    p.py()
        .import("builtins")?
        .getattr("int")?
        .call1((p.call_method1("get", (key, default))?,))?
        .extract()
}
#[pyfunction]
pub fn directional_support<'py>(
    py: Python<'py>,
    evidence: Bound<'py, PyAny>,
    orientation: Bound<'py, PyAny>,
    radius: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let radius = radius.max(1);
    let size = radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| PyValueError::new_err("Kernel dimensions exceed addressable memory"))?;
    let (h, w): (usize, usize) = evidence.getattr("shape")?.extract()?;
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let pi = std::f64::consts::PI;
    let mut channels = vec![];
    for angle in [0., pi / 4., pi / 2., 3. * pi / 4.] {
        let mut kernel = super::watershed::kernel_storage(size)?;
        let co: f64 = np.getattr("cos")?.call1((angle,))?.extract()?;
        let si: f64 = np.getattr("sin")?.call1((angle,))?.extract()?;
        for offset in -radius..=radius {
            let x = (radius as f64 + co * offset as f64).round_ties_even() as usize;
            let y = (radius as f64 + si * offset as f64).round_ties_even() as usize;
            kernel[y * size + x] = 1.;
        }
        let sum = kernel.iter().sum::<f32>().max(1.);
        for value in &mut kernel {
            *value /= sum;
        }
        let kw = PyDict::new(py);
        kw.set_item("borderType", cv.getattr("BORDER_REFLECT")?)?;
        let result = cv.getattr("filter2D")?.call(
            (
                &evidence,
                cv.getattr("CV_32F")?,
                array(py, &kernel, vec![size, size], "float32")?,
            ),
            Some(&kw),
        )?;
        channels.push(data::<f32>(py, &result, "float32")?);
    }
    let angles = data::<f32>(py, &orientation, "float32")?;
    if angles.len() != h * w {
        return Err(PyValueError::new_err(
            "Orientation dimensions differ from evidence",
        ));
    }
    let out: Vec<f32> = angles
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let tangent = (*a + (0.5 * pi) as f32).rem_euclid(pi as f32);
            let index =
                ((tangent / (pi / 4.) as f32).round_ties_even() as i32).rem_euclid(4) as usize;
            channels[index][i]
        })
        .collect();
    array(py, &out, vec![h, w], "float32")
}
#[pyfunction]
pub fn separator_probability<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = features
        .getattr("boundary_strength")?
        .getattr("shape")?
        .extract()?;
    let boundary = data::<f32>(py, &features.getattr("boundary_strength")?, "float32")?;
    let coherence = data::<f32>(py, &features.getattr("orientation_coherence")?, "float32")?;
    let persistence = data::<f32>(py, &features.getattr("orientation_persistence")?, "float32")?;
    let gradient = data::<f32>(py, &features.getattr("gradient_magnitude")?, "float32")?;
    let core = data::<f32>(py, &features.getattr("core_evidence")?, "float32")?;
    let substrate = data::<f32>(py, &features.getattr("substrate_evidence")?, "float32")?;
    let contrast = data::<f32>(py, &features.getattr("local_contrast")?, "float32")?;
    let n = boundary.len();
    if [
        coherence.len(),
        persistence.len(),
        gradient.len(),
        core.len(),
        substrate.len(),
        contrast.len(),
    ]
    .iter()
    .any(|size| *size != n)
    {
        return Err(PyValueError::new_err("Separator feature dimensions differ"));
    }
    let input: Vec<f32> = (0..n)
        .map(|i| boundary[i] * (0.4f32 + 0.6f32 * coherence[i]))
        .collect();
    let radius = (integer(&parameters, "long_range_radius", 7)? / 2).max(1);
    let continuity = data::<f32>(
        py,
        &directional_support(
            py,
            array(py, &input, shape.clone(), "float32")?,
            features.getattr("orientation")?,
            radius,
        )?,
        "float32",
    )?;
    let suppress = py
        .import("contour.vision.metal_recovery.structural_watershed")?
        .getattr("_non_maximum_suppress")?;
    let ridge = data::<f32>(
        py,
        &suppress.call1((
            features.getattr("gradient_magnitude")?,
            features.getattr("orientation")?,
        ))?,
        "float32",
    )?;
    let keys = [
        ("separator_unary_weight", 1.),
        ("boundary_separator_weight", 1.2),
        ("gradient_repulsion_weight", 0.9),
        ("orientation_consistency_weight", 0.7),
        ("separator_continuity_weight", 0.8),
        ("region_unary_weight", 0.55),
        ("intensity_affinity_weight", 0.6),
    ];
    let weights: Vec<f64> = keys
        .iter()
        .map(|(key, value)| number(&parameters, key, *value))
        .collect::<PyResult<_>>()?;
    let sum = weights.iter().sum::<f64>().max(1e-6) as f32;
    let weights: Vec<f32> = weights.into_iter().map(|v| v as f32).collect();
    let mut probability = vec![0f32; n];
    for i in 0..n {
        let positive = weights[0] * boundary[i]
            + weights[1] * persistence[i]
            + weights[2] * gradient[i] * if ridge[i] > 0. { 1. } else { 0.35 }
            + weights[3] * coherence[i] * boundary[i]
            + weights[4] * continuity[i];
        let region = weights[5] * (core[i] + substrate[i]) + weights[6] * (1. - contrast[i]);
        probability[i] = (0.5 + (positive - region) / sum).clamp(1e-5, (1f64 - 1e-5) as f32);
    }
    let output = array(py, &probability, shape.clone(), "float32")?;
    let ridge = data::<f32>(
        py,
        &suppress.call1((&output, features.getattr("orientation")?))?,
        "float32",
    )?;
    for i in 0..n {
        if (ridge[i].is_nan() || ridge[i] <= 0.) && probability[i] > 0.5 {
            probability[i] = 0.5 * (probability[i] + 0.5);
        }
    }
    array(py, &probability, shape, "float32")
}
#[pyfunction]
pub fn interaction_offsets<'py>(
    py: Python<'py>,
    parameters: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let mut offsets = vec![(1i32, 0i32), (0, 1)];
    let mut long = vec![0u8, 0];
    if parameters
        .call_method1("get", ("connectivity", "8"))?
        .str()?
        .to_str()?
        == "8"
    {
        offsets.extend([(1, 1), (1, -1)]);
        long.extend([0, 0]);
    }
    if parameters
        .call_method1("get", ("long_range_enabled", true))?
        .is_truthy()?
    {
        let radius = integer(parameters, "long_range_radius", 7)?.min(integer(
            parameters,
            "maximum_interaction_distance",
            12,
        )?);
        if radius > 1 {
            for offset in [
                (radius as i32, 0),
                (0, radius as i32),
                (radius as i32, radius as i32),
                (radius as i32, -(radius as i32)),
            ] {
                if !offsets.contains(&offset) {
                    offsets.push(offset);
                    long.push(1);
                }
            }
        }
    }
    let flat: Vec<i32> = offsets.iter().flat_map(|v| [v.0, v.1]).collect();
    Ok((
        array(py, &flat, vec![offsets.len(), 2], "int32")?,
        array(py, &long, vec![long.len()], "uint8")?.call_method1("astype", ("bool",))?,
    ))
}
#[pyfunction]
pub fn shift_for_start<'py>(
    py: Python<'py>,
    values: Bound<'py, PyAny>,
    dy: isize,
    dx: isize,
    fill: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w): (isize, isize) = values.getattr("shape")?.extract()?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "float64")?;
    let shifted = py
        .import("numpy")?
        .getattr("full")?
        .call((values.getattr("shape")?, fill), Some(&kw))?;
    let destination = (
        PySlice::new(py, 0.max(-dy), h.min(h - dy), 1),
        PySlice::new(py, 0.max(-dx), w.min(w - dx), 1),
    );
    let source = (
        PySlice::new(py, 0.max(dy), h.min(h + dy), 1),
        PySlice::new(py, 0.max(dx), w.min(w + dx), 1),
    );
    shifted.set_item(destination, values.get_item(source)?)?;
    Ok(shifted)
}
#[pyfunction]
pub fn line_minimum<'py>(
    py: Python<'py>,
    values: Bound<'py, PyAny>,
    offset: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let dy: isize = offset.get_item(0)?.extract()?;
    let dx: isize = offset.get_item(1)?.extract()?;
    let length = dy.abs().max(dx.abs());
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "float64")?;
    let mut result = np
        .getattr("full")?
        .call((values.getattr("shape")?, f64::INFINITY), Some(&kw))?;
    for step in 0..=length {
        let y = (step as f64 * dy as f64 / length.max(1) as f64).round_ties_even() as isize;
        let x = (step as f64 * dx as f64 / length.max(1) as f64).round_ties_even() as isize;
        let shifted = shift_for_start(py, values.clone(), y, x, f64::INFINITY)?;
        result = np.getattr("minimum")?.call1((result, shifted))?;
    }
    let invalid = np
        .getattr("logical_not")?
        .call1((np.getattr("isfinite")?.call1((&result,))?,))?;
    result.set_item(invalid, 0.)?;
    Ok(result)
}
#[pyfunction]
pub fn native_costs<'py>(
    py: Python<'py>,
    probability: Bound<'py, PyAny>,
    support: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let np = py.import("numpy")?;
    let threshold = np.getattr("clip")?.call1((
        number(&parameters, "minimum_separator_confidence", 0.56)?,
        1e-5,
        1. - 1e-5,
    ))?;
    let numerator = np.getattr("subtract")?.call1((1., &probability))?;
    let vertex = np
        .getattr("log")?
        .call1((np.getattr("divide")?.call1((numerator, &probability))?,))?;
    let bias = np.getattr("log")?.call1((np
        .getattr("divide")?
        .call1((np.getattr("subtract")?.call1((1., &threshold))?, threshold))?,))?;
    vertex.call_method1("__isub__", (bias,))?;
    let (offsets, long) = interaction_offsets(py, &parameters)?;
    let count: usize = offsets.len()?;
    let shape: Vec<usize> = probability.getattr("shape")?.extract()?;
    let mut all = vec![];
    for index in 0..count {
        let offset = offsets.get_item(index)?;
        let line = line_minimum(py, vertex.clone(), offset.clone())?;
        if long.get_item(index)?.is_truthy()? {
            line.call_method1(
                "__imul__",
                (number(&parameters, "long_range_repulsion_weight", 0.65)?,),
            )?;
            let contribution = line_minimum(py, support.clone(), offset)?.call_method1(
                "__rmul__",
                (number(&parameters, "long_range_attraction_weight", 0.35)?,),
            )?;
            line.call_method1("__iadd__", (contribution,))?;
        } else {
            line.call_method1(
                "__imul__",
                (number(&parameters, "separator_continuity_weight", 0.8)?,),
            )?;
        }
        all.extend(data::<f64>(py, &line, "float64")?);
    }
    let mut dimensions = vec![count];
    dimensions.extend(shape);
    Ok((
        vertex.call_method1("astype", ("float64",))?,
        offsets,
        array(py, &all, dimensions, "float64")?,
    ))
}

#[pyfunction]
pub fn multicut_costs<'py>(
    py: Python<'py>,
    attraction: Bound<'py, PyAny>,
    repulsion: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = attraction.getattr("shape")?.extract()?;
    let a = data::<f32>(py, &attraction, "float32")?;
    let r = data::<f32>(py, &repulsion, "float32")?;
    if a.len() != r.len() {
        return Err(PyValueError::new_err(
            "Attraction and repulsion dimensions differ",
        ));
    }
    let wa = number(&parameters, "attraction_cost_scale", 1.)? as f32;
    let wr = number(&parameters, "repulsion_cost_scale", 1.)? as f32;
    let bias = number(&parameters, "affinity_bias", 0.5)?;
    if parameters
        .call_method1("get", ("cost_transform", "log_odds"))?
        .str()?
        .to_str()?
        == "signed_linear"
    {
        let values: Vec<f32> = a
            .iter()
            .zip(r)
            .map(|(a, r)| wa * a - wr * r - (bias - 0.5) as f32)
            .collect();
        return array(py, &values, shape, "float32");
    }
    let epsilon = 1e-5f32;
    let ratio: Vec<f32> = a
        .iter()
        .zip(r)
        .map(|(a, r)| {
            let p = ((wa * a + epsilon) / (wa * a + wr * r + 2. * epsilon))
                .clamp(epsilon, (1f64 - 1e-5) as f32);
            p / (1. - p)
        })
        .collect();
    let np = py.import("numpy")?;
    let bias_logit: f64 = np
        .getattr("log")?
        .call1((bias / (1. - bias).max(1e-5),))?
        .extract()?;
    let log = np
        .getattr("log")?
        .call1((array(py, &ratio, shape.clone(), "float32")?,))?;
    let log = data::<f32>(py, &log, "float32")?;
    let values: Vec<f32> = log
        .iter()
        .map(|v| (*v as f64 - bias_logit) as f32)
        .collect();
    array(py, &values, shape, "float32")
}

#[pyfunction]
pub fn separator_region_support<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = features
        .getattr("core_evidence")?
        .getattr("shape")?
        .extract()?;
    let core = data::<f32>(py, &features.getattr("core_evidence")?, "float32")?;
    let substrate = data::<f32>(py, &features.getattr("substrate_evidence")?, "float32")?;
    let contrast = data::<f32>(py, &features.getattr("local_contrast")?, "float32")?;
    if core.len() != substrate.len() || core.len() != contrast.len() {
        return Err(PyValueError::new_err(
            "Separator region features have different dimensions",
        ));
    }
    let values: Vec<f32> = core
        .iter()
        .zip(substrate)
        .zip(contrast)
        .map(|((a, b), c)| (0.5 * (a + b) + 0.5 * (1. - c)).clamp(0., 1.))
        .collect();
    array(py, &values, shape, "float32")
}
