use crate::graphs::{array, data};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn metal_label_preview<'py>(labels: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = labels.py();
    let values = data::<u64>(py, labels, "uint64")?;
    let result: Vec<u8> = values
        .iter()
        .map(|v| (v.wrapping_mul(37) % 251) as u8)
        .collect();
    array(py, &result, labels.getattr("shape")?.extract()?, "uint8")
}

#[pyfunction]
fn metal_label_overlay<'py>(
    labels: &Bound<'py, PyAny>,
    boundaries: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = labels.py();
    let values = data::<i32>(py, labels, "int32")?;
    let foreground = data::<u8>(py, &labels.call_method1("__gt__", (0,))?, "uint8")?;
    let negative = data::<u8>(py, &labels.call_method1("__lt__", (0,))?, "uint8")?;
    let positive = foreground.iter().any(|v| *v != 0);
    let mut hsv = Vec::with_capacity(values.len() * 3);
    for (index, v) in values.into_iter().enumerate() {
        let pixel = if !positive {
            [0, 0, 0]
        } else if boundaries && negative[index] != 0 {
            [0, 0, 255]
        } else {
            [
                v.wrapping_mul(37).rem_euclid(180) as u8,
                255,
                if foreground[index] != 0 { 220 } else { 0 },
            ]
        };
        hsv.extend_from_slice(&pixel);
    }
    let mut shape: Vec<usize> = labels.getattr("shape")?.extract()?;
    shape.push(3);
    let hsv = array(py, &hsv, shape, "uint8")?;
    if !positive {
        return Ok(hsv);
    }
    let cv = py.import("cv2")?;
    cv.call_method1("cvtColor", (hsv, cv.getattr("COLOR_HSV2BGR")?))
}

#[pyfunction]
fn metal_draw_links<'py>(
    base: &Bound<'py, PyAny>,
    links: &Bound<'py, PyAny>,
    color: (i32, i32, i32),
    reason: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = base.py();
    let cv = py.import("cv2")?;
    let base = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (base,))?;
    let shape: Vec<usize> = base.getattr("shape")?.extract()?;
    let values = data::<u8>(py, &base, "uint8")?;
    let dimmed: Vec<u8> = values.iter().map(|v| (*v as f32 * 0.55) as u8).collect();
    let canvas = cv.call_method1(
        "cvtColor",
        (
            array(py, &dimmed, shape, "uint8")?,
            cv.getattr("COLOR_GRAY2BGR")?,
        ),
    )?;
    let kw = PyDict::new(py);
    kw.set_item("lineType", cv.getattr("LINE_AA")?)?;
    for link in links.try_iter()? {
        let link = link?;
        if let Some(reason) = reason {
            if link.getattr("reason")?.extract::<String>()? != reason {
                continue;
            }
        }
        let a = link.getattr("point_a")?;
        let b = link.getattr("point_b")?;
        cv.call_method("line", (&canvas, &a, &b, color, 1), Some(&kw))?;
        cv.call_method1("circle", (&canvas, &a, 1, color, -1))?;
        cv.call_method1("circle", (&canvas, &b, 1, color, -1))?;
    }
    Ok(canvas)
}

#[pyfunction]
fn metal_gradient_field<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    let (h, w): (usize, usize) = x.getattr("shape")?.extract()?;
    if h == 0 || w == 0 {
        return array::<u8>(py, &[], vec![0, 0, 3], "uint8");
    }
    let cv = py.import("cv2")?;
    let magnitude = cv.call_method1("magnitude", (x, y))?;
    let kw = PyDict::new(py);
    kw.set_item("angleInDegrees", true)?;
    let angle = cv.call_method("phase", (x, y), Some(&kw))?;
    let single = magnitude.getattr("dtype")?.str()?.to_str()? == "float32";
    let magnitude = data::<f64>(py, &magnitude, "float64")?;
    let angle = data::<f64>(py, &angle, "float64")?;
    let peak = if magnitude.iter().any(|v| v.is_nan()) {
        f64::NAN
    } else {
        magnitude.iter().copied().fold(0f64, f64::max)
    };
    let scale = 255. / peak;
    let mut hsv = Vec::with_capacity(h * w * 3);
    for (angle, magnitude) in angle.iter().zip(&magnitude) {
        let value = if single {
            (*magnitude as f32 * scale as f32) as f64
        } else {
            magnitude * scale
        };
        hsv.extend_from_slice(&[
            (angle * 0.5).clamp(0., 179.) as u8,
            255,
            if peak <= 1e-6 {
                0
            } else {
                value.clamp(0., 255.) as u8
            },
        ]);
    }
    cv.call_method1(
        "cvtColor",
        (
            array(py, &hsv, vec![h, w, 3], "uint8")?,
            cv.getattr("COLOR_HSV2BGR")?,
        ),
    )
}
#[pyfunction]
fn metal_axis_debug<'py>(gray: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = gray.py();
    let cv = py.import("cv2")?;
    let source = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (gray,))?;
    let shape: Vec<usize> = source.getattr("shape")?.extract()?;
    let out = PyDict::new(py);
    if shape.len() != 2 || source.getattr("size")?.extract::<usize>()? == 0 {
        let (h, w) = if shape.len() >= 2 {
            (shape[0], shape[1])
        } else {
            (0, 0)
        };
        let empty = array(py, &vec![0u8; h * w], vec![h, w], "uint8")?;
        let float = array(py, &vec![0f32; h * w], vec![h, w], "float32")?;
        out.set_item("metal_gradient_x", &empty)?;
        out.set_item("metal_gradient_y", &empty)?;
        out.set_item("metal_gradient_x_f32", &float)?;
        out.set_item("metal_gradient_y_f32", &float)?;
        out.set_item(
            "metal_gradient_field",
            array(py, &vec![0u8; h * w * 3], vec![h, w, 3], "uint8")?,
        )?;
    } else {
        let kw = PyDict::new(py);
        kw.set_item("ksize", 3)?;
        let x = cv.call_method("Sobel", (&source, cv.getattr("CV_32F")?, 1, 0), Some(&kw))?;
        let y = cv.call_method("Sobel", (&source, cv.getattr("CV_32F")?, 0, 1), Some(&kw))?;
        out.set_item(
            "metal_gradient_x",
            cv.call_method1("convertScaleAbs", (&x,))?,
        )?;
        out.set_item(
            "metal_gradient_y",
            cv.call_method1("convertScaleAbs", (&y,))?,
        )?;
        out.set_item("metal_gradient_x_f32", &x)?;
        out.set_item("metal_gradient_y_f32", &y)?;
        out.set_item("metal_gradient_field", metal_gradient_field(&x, &y)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn metal_orientation_overlay<'py>(
    orientation: &Bound<'py, PyAny>,
    coherence: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = orientation.py();
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let angle = np.call_method1("mod", (orientation, std::f64::consts::PI))?;
    let hue = np.call_method1(
        "clip",
        (
            angle.call_method1("__mul__", (179. / std::f64::consts::PI,))?,
            0,
            179,
        ),
    )?;
    let value = np.call_method1(
        "clip",
        (coherence.call_method1("__mul__", (255.,))?, 0, 255),
    )?;
    let hue = data::<u8>(py, &hue, "uint8")?;
    let value = data::<u8>(py, &value, "uint8")?;
    if hue.len() != value.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Orientation and coherence shapes differ",
        ));
    }
    let mut hsv = Vec::with_capacity(hue.len() * 3);
    for (h, v) in hue.iter().zip(value) {
        hsv.extend_from_slice(&[*h, 255, v]);
    }
    let mut shape: Vec<usize> = orientation.getattr("shape")?.extract()?;
    shape.push(3);
    cv.call_method1(
        "cvtColor",
        (
            array(py, &hsv, shape, "uint8")?,
            cv.getattr("COLOR_HSV2BGR")?,
        ),
    )
}
#[pyfunction]
fn metal_seed_classes(core: &Bound<'_, PyAny>, groove: &Bound<'_, PyAny>) -> PyResult<bool> {
    let np = core.py().import("numpy")?;
    Ok(np.call_method1("any", (core,))?.is_truthy()?
        && np.call_method1("any", (groove,))?.is_truthy()?)
}
#[pyfunction]
fn metal_seed_fallback<'py>(
    smoothed: &Bound<'py, PyAny>,
    limit: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let mask = smoothed.call_method1("__ge__", (limit,))?;
    smoothed
        .py()
        .import("contour.utils")?
        .call_method1("ensure_binary_mask", (mask,))
}
#[pyfunction]
fn metal_pixel_partition<'py>(gray: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = gray.py();
    let count: usize = gray.getattr("size")?.extract()?;
    let labels: Vec<i32> = (1..=count).map(|x| x as i32).collect();
    array(py, &labels, gray.getattr("shape")?.extract()?, "int32")
}

#[pyfunction]
fn metal_source_gray<'py>(image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = image.py();
    let source = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (image,))?;
    if source.getattr("ndim")?.extract::<usize>()? == 3 {
        let cv = py.import("cv2")?;
        cv.call_method1("cvtColor", (source, cv.getattr("COLOR_BGR2GRAY")?))
    } else {
        Ok(source)
    }
}
#[pyfunction]
fn metal_contour_debug<'py>(
    gray: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    accepted: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let py = gray.py();
    let cv = py.import("cv2")?;
    let mask = py
        .import("contour.utils")?
        .call_method1("ensure_binary_mask", (mask,))?;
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
    let canvas = cv.call_method1("cvtColor", (gray, cv.getattr("COLOR_GRAY2BGR")?))?;
    if contours.len()? > 0 {
        cv.call_method1("drawContours", (&canvas, contours, -1, (0, 255, 0), 1))?;
    }
    Ok((
        canvas,
        cv.call_method1("cvtColor", (accepted, cv.getattr("COLOR_GRAY2BGR")?))?,
    ))
}
#[pyfunction]
fn metal_abs_gradient<'py>(values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    values
        .py()
        .import("cv2")?
        .call_method1("convertScaleAbs", (values,))
}

#[pyfunction]
fn metal_separator_summary<'py>(
    separator: &Bound<'py, PyAny>,
    projected: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = separator.py();
    let shape: Vec<usize> = separator.getattr("shape")?.extract()?;
    if projected.getattr("shape")?.extract::<Vec<usize>>()? != shape {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Separator shapes differ",
        ));
    }
    let selected = data::<u8>(py, separator, "uint8")?;
    let projected = data::<u8>(py, projected, "uint8")?;
    let remaining: Vec<u8> = selected
        .iter()
        .zip(&projected)
        .map(|(s, p)| u8::from(*s != 0 && *p == 0))
        .collect();
    let out = PyDict::new(py);
    for (name, values) in [
        ("selected", selected),
        ("projected", projected),
        ("remaining", remaining),
    ] {
        out.set_item(
            format!("{name}_pixels"),
            values.iter().filter(|v| **v != 0).count(),
        )?;
        let values: Vec<u8> = values
            .iter()
            .map(|v| if *v != 0 { 255 } else { 0 })
            .collect();
        out.set_item(name, array(py, &values, shape.clone(), "uint8")?)?;
    }
    Ok(out)
}

#[pyfunction]
fn metal_max_label(labels: &Bound<'_, PyAny>) -> PyResult<i64> {
    data::<i64>(labels.py(), labels, "int64")?
        .into_iter()
        .max()
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "zero-size array to reduction operation maximum which has no identity",
            )
        })
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(metal_orientation_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(metal_seed_classes, m)?)?;
    m.add_function(wrap_pyfunction!(metal_seed_fallback, m)?)?;
    m.add_function(wrap_pyfunction!(metal_pixel_partition, m)?)?;
    m.add_function(wrap_pyfunction!(metal_source_gray, m)?)?;
    m.add_function(wrap_pyfunction!(metal_contour_debug, m)?)?;
    m.add_function(wrap_pyfunction!(metal_abs_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(metal_separator_summary, m)?)?;
    m.add_function(wrap_pyfunction!(metal_max_label, m)?)?;
    m.add_function(wrap_pyfunction!(metal_gradient_field, m)?)?;
    m.add_function(wrap_pyfunction!(metal_axis_debug, m)?)?;
    m.add_function(wrap_pyfunction!(metal_label_preview, m)?)?;
    m.add_function(wrap_pyfunction!(metal_label_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(metal_draw_links, m)?)?;
    Ok(())
}
