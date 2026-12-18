use super::{array, data};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
pub(super) fn kernel_storage(size: usize) -> PyResult<Vec<f32>> {
    let count = size
        .checked_mul(size)
        .ok_or_else(|| PyValueError::new_err("Kernel dimensions exceed addressable memory"))?;
    let mut storage = Vec::new();
    storage
        .try_reserve_exact(count)
        .map_err(|error| PyMemoryError::new_err(format!("Cannot allocate kernel: {error}")))?;
    storage.resize(count, 0.0);
    Ok(storage)
}
#[pyfunction]
pub fn graph_line_kernel<'py>(
    py: Python<'py>,
    angle: f64,
    sigma: f64,
) -> PyResult<Bound<'py, PyAny>> {
    if !angle.is_finite() {
        return Err(PyValueError::new_err(
            "cannot convert non-finite angle to integer",
        ));
    }
    if !sigma.is_finite() {
        return Err(PyValueError::new_err(
            "cannot convert non-finite sigma to integer",
        ));
    }
    let raw_radius = (2.5 * sigma).round_ties_even().max(1.);
    if raw_radius > (isize::MAX as f64 - 1.) / 2. {
        return Err(PyValueError::new_err(
            "Kernel dimensions exceed addressable memory",
        ));
    }
    let radius = raw_radius as i64;
    let size = (2 * radius + 1) as usize;
    let mut kernel = kernel_storage(size)?;
    let np = py.import("numpy")?;
    let co: f64 = np.getattr("cos")?.call1((angle,))?.extract()?;
    let si: f64 = np.getattr("sin")?.call1((angle,))?.extract()?;
    for offset in -radius..=radius {
        let x = (radius as f64 + co * offset as f64).round_ties_even() as i64;
        let y = (radius as f64 + si * offset as f64).round_ties_even() as i64;
        if x >= 0 && x < size as i64 && y >= 0 && y < size as i64 {
            let weight: f64 = np
                .getattr("exp")?
                .call1((-0.5 * (offset as f64 / sigma.max(0.1)).powi(2),))?
                .extract()?;
            let index = y as usize * size + x as usize;
            kernel[index] = (kernel[index] as f64 + weight) as f32;
        }
    }
    let result = array(py, &kernel, vec![size, size], "float32")?;
    let total = result.call_method0("sum")?.extract::<f64>()?.max(1e-6);
    result.call_method1("__truediv__", (total,))
}
fn components<'py>(
    py: Python<'py>,
    input: &Bound<'py, PyAny>,
) -> PyResult<(usize, Bound<'py, PyAny>, Vec<i32>)> {
    let cv = py.import("cv2")?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let result = cv
        .getattr("connectedComponentsWithStats")?
        .call((input.call_method1("astype", ("uint8",))?,), Some(&kw))?;
    Ok((
        result.get_item(0)?.extract()?,
        result.get_item(1)?,
        data::<i32>(py, &result.get_item(2)?, "int32")?,
    ))
}
#[pyfunction]
pub fn graph_filter_markers<'py>(
    py: Python<'py>,
    markers: Bound<'py, PyAny>,
    minimum: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = markers.getattr("shape")?.extract()?;
    let (count, labels, stats) = components(py, &markers)?;
    let mut remap = vec![0i32; count];
    let mut next = 1;
    for id in 1..count {
        if stats[5 * id + 4] as i64 >= minimum.max(1) {
            remap[id] = next;
            next += 1;
        }
    }
    let labels = data::<i32>(py, &labels, "int32")?;
    let out: Vec<i32> = labels.into_iter().map(|v| remap[v as usize]).collect();
    array(py, &out, shape, "int32")
}
#[pyfunction]
pub fn separator_filter_short<'py>(
    py: Python<'py>,
    separator: Bound<'py, PyAny>,
    minimum: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = separator.getattr("shape")?.extract()?;
    let (count, labels, stats) = components(py, &separator)?;
    let mut keep = vec![0u8; count];
    for id in 1..count {
        keep[id] = u8::from((stats[5 * id + 2].max(stats[5 * id + 3]) as i64) >= minimum.max(1));
    }
    let labels = data::<i32>(py, &labels, "int32")?;
    let out: Vec<u8> = labels.into_iter().map(|v| keep[v as usize]).collect();
    array(py, &out, shape, "uint8")?.call_method1("astype", ("bool",))
}

fn float_parameter(parameters: &Bound<'_, PyAny>, name: &str, default: f64) -> PyResult<f64> {
    parameters
        .py()
        .import("builtins")?
        .getattr("float")?
        .call1((parameters.call_method1("get", (name, default))?,))?
        .extract()
}
#[pyfunction]
pub fn oriented_channels<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let sigma = float_parameter(&parameters, "orientation_smoothing_sigma", 2.)?;
    let source = parameters
        .call_method1("get", ("contour_source", "combined"))?
        .str()?
        .to_str()?
        .to_string();
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let pi = std::f64::consts::PI;
    let orientation = features.getattr("orientation")?;
    let normal = np
        .getattr("mod")?
        .call1((orientation, pi))?
        .call_method1("astype", ("float32",))?;
    let normal = data::<f32>(py, &normal, "float32")?;
    let shape: Vec<usize> = features
        .getattr("gradient_magnitude")?
        .getattr("shape")?
        .extract()?;
    let mut base = data::<f32>(py, &features.getattr("gradient_magnitude")?, "float32")?;
    if source == "structural_gradient" {
        base = data(py, &features.getattr("boundary_strength")?, "float32")?;
    } else if source == "combined" {
        let boundary = data::<f32>(py, &features.getattr("boundary_strength")?, "float32")?;
        if boundary.len() != base.len() {
            return Err(PyValueError::new_err(
                "Oriented-channel feature dimensions differ",
            ));
        }
        for i in 0..base.len() {
            base[i] = (0.5 * base[i] + 0.5 * boundary[i]).clamp(0., 1.);
        }
    }
    let coherence = data::<f32>(py, &features.getattr("orientation_coherence")?, "float32")?;
    let persistence = data::<f32>(py, &features.getattr("orientation_persistence")?, "float32")?;
    let n = base.len();
    if [normal.len(), coherence.len(), persistence.len()]
        .iter()
        .any(|m| *m != n)
    {
        return Err(PyValueError::new_err(
            "Oriented-channel feature dimensions differ",
        ));
    }
    let mut channels = Vec::with_capacity(8 * n);
    for bin in 0..8 {
        let tangent = pi * bin as f64 / 8.;
        let expected = np.getattr("mod")?.call1((tangent - 0.5 * pi, pi))?;
        let expected: f64 = expected.extract()?;
        let angles: Vec<f64> = normal.iter().map(|v| 2. * (*v as f64 - expected)).collect();
        let angular = np
            .getattr("cos")?
            .call1((array(py, &angles, shape.clone(), "float64")?,))?;
        let angular = data::<f64>(py, &angular, "float64")?;
        let channel: Vec<f32> = (0..n)
            .map(|i| base[i] * (angular[i].max(0.) as f32) * (0.35 + 0.65 * coherence[i]))
            .collect();
        let kw = PyDict::new(py);
        kw.set_item("borderType", cv.getattr("BORDER_REFLECT")?)?;
        let filtered = cv.getattr("filter2D")?.call(
            (
                array(py, &channel, shape.clone(), "float32")?,
                cv.getattr("CV_32F")?,
                graph_line_kernel(py, tangent, sigma)?,
            ),
            Some(&kw),
        )?;
        channels.extend(data::<f32>(py, &filtered, "float32")?);
    }
    let weight = float_parameter(&parameters, "contour_continuity_weight", 0.65)? as f32;
    for bin in 0..8 {
        for i in 0..n {
            channels[bin * n + i] *= 1. + weight * persistence[i];
        }
    }
    let mut dimensions = vec![8];
    dimensions.extend(&shape);
    let raw = array(py, &channels, dimensions.clone(), "float32")?;
    let peak = if channels.is_empty() {
        0.
    } else {
        np.getattr("percentile")?
            .call1((raw, 99.5))?
            .extract::<f64>()?
    };
    if peak > 1e-6 {
        for v in &mut channels {
            *v = (*v / peak as f32).clamp(0., 1.);
        }
    }
    let mut dominant = vec![0u8; n];
    let mut strength = channels[..n].to_vec();
    for i in 0..n {
        for bin in 1..8 {
            let value = channels[bin * n + i];
            if (!strength[i].is_nan() && value.is_nan()) || value > strength[i] {
                strength[i] = value;
                dominant[i] = bin as u8;
            }
        }
    }
    Ok((
        array(py, &channels, dimensions, "float32")?,
        array(py, &strength, shape.clone(), "float32")?,
        array(py, &dominant, shape, "uint8")?,
    ))
}
#[pyfunction]
pub fn oriented_partition<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (channels, strength, dominant) = oriented_channels(py, features, parameters.clone())?;
    let cv = py.import("cv2")?;
    let sigma = float_parameter(&parameters, "contour_smoothing_sigma", 1.)?.max(0.1);
    let blurred = cv
        .getattr("GaussianBlur")?
        .call1((&strength, (0, 0), sigma))?;
    let shape: Vec<usize> = blurred.getattr("shape")?.extract()?;
    let mut surface = data::<f32>(py, &blurred, "float32")?;
    let minimum = float_parameter(&parameters, "minimum_contour_strength", 0.12)? as f32;
    for v in &mut surface {
        if v.is_nan() || minimum.is_nan() || *v < minimum {
            *v = 0.;
        }
    }
    let surface = array(py, &surface, shape.clone(), "float32")?;
    let suppression = float_parameter(&parameters, "watershed_minima_suppression", 0.06)?;
    let minima =
        cv.getattr("GaussianBlur")?
            .call1((&surface, (0, 0), (0.5 + 4. * suppression).max(0.1)))?;
    let kernel = array(py, &[1u8; 9], vec![3, 3], "uint8")?;
    let eroded = cv.getattr("erode")?.call1((&minima, &kernel))?;
    let m = data::<f32>(py, &minima, "float32")?;
    let e = data::<f32>(py, &eroded, "float32")?;
    let minima: Vec<u8> = m
        .iter()
        .zip(e)
        .map(|(a, b)| u8::from(*a <= b + 1e-6f32))
        .collect();
    let minima = cv
        .getattr("erode")?
        .call1((array(py, &minima, shape.clone(), "uint8")?, &kernel))?;
    let area = py
        .import("builtins")?
        .getattr("int")?
        .call1((parameters.call_method1("get", ("minimum_initial_basin_area", 6))?,))?
        .extract::<i64>()?;
    let mut markers = graph_filter_markers(py, minima, area)?;
    if markers.call_method0("max")?.extract::<i64>()? < 2 {
        let spacing = (py
            .import("numpy")?
            .getattr("sqrt")?
            .call1((area as f64,))?
            .extract::<f64>()?
            * 3.)
            .round_ties_even()
            .max(3.) as usize;
        let (h, w) = (shape[0], shape[1]);
        let mut points = vec![0u8; h * w];
        for y in (spacing / 2..h).step_by(spacing) {
            for x in (spacing / 2..w).step_by(spacing) {
                points[y * w + x] = 1;
            }
        }
        let kw = PyDict::new(py);
        kw.set_item("connectivity", 8)?;
        markers = cv
            .getattr("connectedComponents")?
            .call((array(py, &points, shape.clone(), "uint8")?,), Some(&kw))?
            .get_item(1)?
            .call_method1("astype", ("int32",))?;
    }
    let watershed = markers.call_method0("copy")?;
    let to_u8 = py
        .import("contour.vision.metal_recovery.features")?
        .getattr("float_map_to_u8")?;
    let image = cv
        .getattr("cvtColor")?
        .call1((to_u8.call1((&surface,))?, cv.getattr("COLOR_GRAY2BGR")?))?;
    cv.getattr("watershed")?.call1((image, &watershed))?;
    let mut labels = data::<i32>(py, &watershed, "int32")?;
    for v in &mut labels {
        *v = (*v).max(0);
    }
    for _ in 0..2 {
        if !labels.contains(&0) {
            break;
        }
        let floated: Vec<f32> = labels.iter().map(|v| *v as f32).collect();
        let grown = cv
            .getattr("dilate")?
            .call1((array(py, &floated, shape.clone(), "float32")?, &kernel))?;
        let grown = data::<f32>(py, &grown, "float32")?;
        for i in 0..labels.len() {
            if labels[i] == 0 {
                labels[i] = grown[i] as i32;
            }
        }
    }
    let channel_strength = data::<u8>(py, &to_u8.call1((&strength,))?, "uint8")?;
    let bins = data::<u8>(py, &dominant, "uint8")?;
    let mut hsv = Vec::with_capacity(bins.len() * 3);
    for i in 0..bins.len() {
        hsv.extend([
            ((bins[i] as f32 * 179.) / 8.).round_ties_even() as u8,
            if channel_strength[i] > 0 { 255 } else { 0 },
            channel_strength[i],
        ]);
    }
    let mut hsv_shape = shape.clone();
    hsv_shape.push(3);
    let preview = cv.getattr("cvtColor")?.call1((
        array(py, &hsv, hsv_shape, "uint8")?,
        cv.getattr("COLOR_HSV2BGR")?,
    ))?;
    py.import("contour.vision.metal_recovery.owt_ucm")?
        .getattr("OrientedWatershedPartition")?
        .call1((
            array(py, &labels, shape, "int32")?,
            surface,
            dominant,
            channels,
            preview,
        ))
}
