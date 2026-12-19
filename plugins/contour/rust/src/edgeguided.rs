use pyo3::{
    prelude::*,
    types::{PyByteArray, PyDict},
};
fn number(py: Python<'_>, p: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    if let Some(v) = p.get_item(key)? {
        py.import("builtins")?
            .getattr("float")?
            .call1((v,))?
            .extract()
    } else {
        Ok(default)
    }
}
fn integer(py: Python<'_>, p: &Bound<'_, PyDict>, key: &str, default: i64) -> PyResult<i64> {
    if let Some(v) = p.get_item(key)? {
        py.import("builtins")?
            .getattr("int")?
            .call1((v,))?
            .extract()
    } else {
        Ok(default)
    }
}
fn text(p: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    if let Some(v) = p.get_item(key)? {
        Ok(v.str()?.to_str()?.to_owned())
    } else {
        Ok(default.to_owned())
    }
}
fn boolean(p: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    p.get_item(key)?
        .map(|v| v.is_truthy())
        .unwrap_or(Ok(default))
}
fn odd(n: i64, min: i64) -> i64 {
    let n = n.max(min);
    if n % 2 == 0 {
        n + 1
    } else {
        n
    }
}
fn cast<'py>(
    np: &Bound<'py, PyModule>,
    v: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    v.call_method1("astype", (np.getattr(name)?,))
}
fn gray<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let data = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (image,))?;
    if data.getattr("ndim")?.extract::<usize>()? == 3 {
        let code = if data.getattr("shape")?.get_item(2)?.extract::<usize>()? == 4 {
            "COLOR_BGRA2GRAY"
        } else {
            "COLOR_BGR2GRAY"
        };
        cv.call_method1("cvtColor", (data, cv.getattr(code)?))
    } else {
        Ok(data)
    }
}
fn zeros<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr(dtype)?)?;
    np.call_method("zeros_like", (image,), Some(&kw))
}
fn base_threshold<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let mode = text(p, "threshold_mode", "otsu")?;
    let threshold_type = cv
        .getattr(if text(p, "threshold_type", "binary")? == "binary_inv" {
            "THRESH_BINARY_INV"
        } else {
            "THRESH_BINARY"
        })?
        .extract::<i32>()?;
    let max = number(py, p, "max_value", 255.)?;
    if mode == "adaptive" {
        let adaptive = cv.getattr(if text(p, "adaptive_method", "gaussian")? == "gaussian" {
            "ADAPTIVE_THRESH_GAUSSIAN_C"
        } else {
            "ADAPTIVE_THRESH_MEAN_C"
        })?;
        return cv.call_method1(
            "adaptiveThreshold",
            (
                image,
                max,
                adaptive,
                threshold_type,
                odd(integer(py, p, "block_size", 11)?, 3),
                number(py, p, "c_value", 2.)?,
            ),
        );
    }
    let (t, kind) = if mode == "manual" {
        (number(py, p, "threshold", 127.)?, threshold_type)
    } else {
        (
            0.,
            threshold_type | cv.getattr("THRESH_OTSU")?.extract::<i32>()?,
        )
    };
    cv.call_method1("threshold", (image, t, max, kind))?
        .get_item(1)
}
fn canny<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let aperture = odd(integer(py, p, "aperture_size", 3)?, 3).clamp(3, 7);
    let kw = PyDict::new(py);
    kw.set_item("apertureSize", aperture)?;
    kw.set_item("L2gradient", boolean(p, "l2gradient", false)?)?;
    cv.call_method(
        "Canny",
        (
            image,
            number(py, p, "threshold1", 50.)?,
            number(py, p, "threshold2", 150.)?,
        ),
        Some(&kw),
    )
}
fn elevation<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let b = cv.call_method1("GaussianBlur", (image, (3, 3), 0))?;
    if text(p, "edge_detector", "canny")? == "canny" {
        let edges = canny(py, &b, p)?;
        let kernel = cv.call_method1(
            "getStructuringElement",
            (cv.getattr("MORPH_ELLIPSE")?, (3, 3)),
        )?;
        return cv.call_method1(
            "GaussianBlur",
            (cv.call_method1("dilate", (edges, kernel))?, (3, 3), 0),
        );
    }
    let kw = PyDict::new(py);
    kw.set_item(
        "ksize",
        odd(integer(py, p, "aperture_size", 3)?, 3).clamp(3, 7),
    )?;
    let x = cv.call_method("Sobel", (&b, cv.getattr("CV_32F")?, 1, 0), Some(&kw))?;
    let y = cv.call_method("Sobel", (&b, cv.getattr("CV_32F")?, 0, 1), Some(&kw))?;
    let m = cv.call_method1("magnitude", (x, y))?;
    if m.call_method0("max")?.extract::<f64>()? <= 0. {
        return zeros(py, image, "uint8");
    }
    cast(
        &np,
        &cv.call_method1(
            "normalize",
            (
                &m,
                np.call_method1("empty_like", (&m,))?,
                0,
                255,
                cv.getattr("NORM_MINMAX")?,
            ),
        )?,
        "uint8",
    )
}
fn edge_mask<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    if text(p, "edge_detector", "canny")? == "canny" {
        return canny(py, &cv.call_method1("GaussianBlur", (image, (3, 3), 0))?, p);
    }
    let e = elevation(py, image, p)?;
    if cv.call_method1("countNonZero", (&e,))?.extract::<i64>()? == 0 {
        return zeros(py, image, "uint8");
    }
    let nonzero = e.get_item(np.call_method1("greater", (&e, 0))?)?;
    let raw = number(py, p, "edge_percentile", 80.)?;
    let percentile = if raw.is_nan() {
        99.
    } else {
        raw.clamp(1., 99.)
    };
    let threshold = if nonzero.getattr("size")?.extract::<usize>()? > 0 {
        np.call_method1("percentile", (nonzero, percentile))?
            .extract::<f64>()?
    } else {
        255.
    };
    cast(
        &np,
        &np.call_method1(
            "where",
            (np.call_method1("greater_equal", (e, threshold))?, 255, 0),
        )?,
        "uint8",
    )
}
#[pyfunction]
fn pipeline_refine_contours<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    base: &Bound<'py, PyAny>,
    band: &Bound<'py, PyAny>,
    radius: i64,
    p: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let edges = edge_mask(py, image, p)?;
    if cv
        .call_method1("countNonZero", (&edges,))?
        .extract::<i64>()?
        == 0
    {
        return Ok(None);
    }
    let size = radius.max(1) * 2 + 1;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (size, size)),
    )?;
    let closed = cv.call_method1("morphologyEx", (edges, cv.getattr("MORPH_CLOSE")?, kernel))?;
    let contours = cv
        .call_method1(
            "findContours",
            (
                closed,
                cv.getattr("RETR_EXTERNAL")?,
                cv.getattr("CHAIN_APPROX_SIMPLE")?,
            ),
        )?
        .get_item(0)?;
    if contours.len()? == 0 {
        return Ok(None);
    }
    let mut regions = np.call_method1("zeros_like", (base,))?;
    let minoverlap = (cv.call_method1("countNonZero", (base,))?.extract::<f64>()? * 0.02).max(1.);
    for contour in contours.try_iter()? {
        let contour = contour?;
        if contour.is_none() || contour.len()? < 3 {
            continue;
        }
        let candidate = np.call_method1("zeros_like", (base,))?;
        cv.call_method1("fillPoly", (&candidate, vec![contour], 255))?;
        let overlap = cv
            .call_method1(
                "countNonZero",
                (cv.call_method1("bitwise_and", (&candidate, base))?,),
            )?
            .extract::<f64>()?;
        if overlap < minoverlap {
            continue;
        }
        regions = cv.call_method1("bitwise_or", (regions, candidate))?;
    }
    if cv
        .call_method1("countNonZero", (&regions,))?
        .extract::<i64>()?
        == 0
    {
        return Ok(None);
    }
    let result = base.call_method0("copy")?;
    let positive = np.call_method1("greater", (band, 0))?;
    result.set_item(&positive, regions.get_item(&positive)?)?;
    if cv
        .call_method1("countNonZero", (&result,))?
        .extract::<i64>()?
        == 0
    {
        Ok(None)
    } else {
        Ok(Some(result))
    }
}
fn guided<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let g = gray(py, image)?;
    let base = py
        .import("contour.utils")?
        .call_method1("ensure_binary_mask", (base_threshold(py, &g, p)?,))?;
    let radius = integer(py, p, "correction_radius", 2)?.max(0);
    if radius == 0
        || cv
            .call_method1("countNonZero", (&base,))?
            .extract::<i64>()?
            == 0
    {
        return Ok(base);
    }
    let kernel = cv.call_method1(
        "getStructuringElement",
        (
            cv.getattr("MORPH_ELLIPSE")?,
            (2 * radius + 1, 2 * radius + 1),
        ),
    )?;
    let fg = cv.call_method1("erode", (&base, &kernel))?;
    let bg = cv.call_method1(
        "erode",
        (cv.call_method1("bitwise_not", (&base,))?, &kernel),
    )?;
    if cv.call_method1("countNonZero", (&fg,))?.extract::<i64>()? == 0
        || cv.call_method1("countNonZero", (&bg,))?.extract::<i64>()? == 0
    {
        return Ok(base);
    }
    let markers = zeros(py, &g, "int32")?;
    markers.set_item(np.call_method1("greater", (bg, 0))?, 1)?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let labels = cv
        .call_method(
            "connectedComponents",
            (cast(&np, &np.call_method1("greater", (fg, 0))?, "uint8")?,),
            Some(&kw),
        )?
        .get_item(1)?;
    let positive = np.call_method1("greater", (&labels, 0))?;
    markers.set_item(
        &positive,
        np.call_method1("add", (labels.get_item(&positive)?, 1))?,
    )?;
    let e = elevation(py, &g, p)?;
    let watershed = cv.call_method1(
        "watershed",
        (
            cv.call_method1("cvtColor", (e, cv.getattr("COLOR_GRAY2BGR")?))?,
            markers,
        ),
    )?;
    let refined = cast(
        &np,
        &np.call_method1(
            "where",
            (np.call_method1("greater", (watershed, 1))?, 255, 0),
        )?,
        "uint8",
    )?;
    let band = cv.call_method1(
        "bitwise_xor",
        (
            cv.call_method1("dilate", (&base, &kernel))?,
            cv.call_method1("erode", (&base, &kernel))?,
        ),
    )?;
    let result = if let Some(contour) = pipeline_refine_contours(py, &g, &base, &band, radius, p)? {
        contour
    } else {
        let result = base.call_method0("copy")?;
        let positive = np.call_method1("greater", (&band, 0))?;
        result.set_item(&positive, refined.get_item(&positive)?)?;
        result
    };
    if boolean(p, "fill_holes", true)? {
        py.import("contour._native.backend")?.call_method1(
            "fill_voids",
            (py.import("contour.utils")?
                .call_method1("ensure_binary_mask", (&result,))?,),
        )
    } else {
        Ok(result)
    }
}
#[pyfunction]
fn pipeline_edge_operation<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    op: &str,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    match op {
        "gray" => gray(py, image),
        "bgr" => {
            let data = py
                .import("contour.utils")?
                .call_method1("ensure_uint8", (image,))?;
            let ndim = data.getattr("ndim")?.extract::<usize>()?;
            if ndim == 2 {
                cv.call_method1("cvtColor", (data, cv.getattr("COLOR_GRAY2BGR")?))
            } else if ndim == 3 && data.getattr("shape")?.get_item(2)?.extract::<usize>()? == 4 {
                cv.call_method1("cvtColor", (data, cv.getattr("COLOR_BGRA2BGR")?))
            } else {
                Ok(data)
            }
        }
        "base_threshold" => base_threshold(py, image, p),
        "edge_elevation" => elevation(py, image, p),
        "edge_mask" => edge_mask(py, image, p),
        "edge_guided_threshold" => guided(py, image, p),
        "gamma" => {
            let gamma = number(py, p, "gamma", 1.)?.max(0.01);
            let power = py.import("builtins")?.getattr("pow")?;
            let mut table = Vec::with_capacity(256);
            for value in 0..256 {
                let corrected = power
                    .call1((value as f64 / 255., 1. / gamma))?
                    .extract::<f64>()?
                    * 255.;
                table.push(corrected as u8);
            }
            let lut = np.call_method1(
                "frombuffer",
                (PyByteArray::new(py, &table), np.getattr("uint8")?),
            )?;
            cv.call_method1("LUT", (image, lut))
        }
        "kernel" => {
            let size = odd(integer(py, p, "kernel_size", 3)?, 1);
            let shape = cv.getattr(match text(p, "shape", "rect")?.as_str() {
                "ellipse" => "MORPH_ELLIPSE",
                "cross" => "MORPH_CROSS",
                _ => "MORPH_RECT",
            })?;
            cv.call_method1("getStructuringElement", (shape, (size, size)))
        }
        "morph" => {
            let kernel = pipeline_edge_operation(py, image, "kernel", p)?;
            let kw = PyDict::new(py);
            kw.set_item("iterations", integer(py, p, "iterations", 1)?.max(1))?;
            cv.call_method(
                "morphologyEx",
                (image, integer(py, p, "op_code", 0)?, kernel),
                Some(&kw),
            )
        }
        "scharr" | "auto_canny" | "log" | "ridge" | "structured" | "phase_congruency"
        | "combined" | "dispatch" => {
            let params = PyDict::new(py);
            let mut method = op.to_owned();
            match op {
                "auto_canny" => {
                    params.set_item("sigma", number(py, p, "sigma", 0.33)?)?;
                    params.set_item(
                        "aperture_size",
                        odd(integer(py, p, "aperture_size", 3)?, 3).clamp(3, 7),
                    )?;
                    params.set_item("l2gradient", boolean(p, "l2gradient", true)?)?;
                }
                "log" => {
                    let a = number(py, p, "sigma_small", 1.)?.max(0.4);
                    let b = number(py, p, "sigma_mid", 2.)?.max(a + 0.1);
                    let c = number(py, p, "sigma_large", 3.5)?.max(b + 0.1);
                    params.set_item("sigmas", vec![a, b, c])?;
                }
                "ridge" => {
                    params.set_item("sigma", number(py, p, "sigma", 1.5)?.max(0.5))?;
                }
                "phase_congruency" => {
                    params.set_item("num_scales", integer(py, p, "num_scales", 4)?.max(1))?;
                    params.set_item(
                        "num_orientations",
                        integer(py, p, "num_orientations", 6)?.max(1),
                    )?;
                    params.set_item(
                        "min_wavelength",
                        number(py, p, "min_wavelength", 3.)?.max(1.5),
                    )?;
                    params
                        .set_item("scale_factor", number(py, p, "scale_factor", 2.1)?.max(1.2))?;
                }
                "combined" => {
                    let preset = if let Some(v) = p.get_item("preset")? {
                        if v.is_truthy()? {
                            v.str()?.to_str()?.to_owned()
                        } else {
                            "default".to_owned()
                        }
                    } else {
                        "default".to_owned()
                    };
                    let presets = py
                        .import("contour.pipeline_parts.module_state")?
                        .getattr("_COMBINED_PRESETS")?;
                    let methods =
                        presets.call_method1("get", (preset, presets.get_item("default")?))?;
                    params.set_item("methods", methods)?;
                }
                "dispatch" => {
                    method = if let Some(v) = p.get_item("method")? {
                        if v.is_truthy()? {
                            v.str()?.to_str()?.to_owned()
                        } else {
                            "sobel".to_owned()
                        }
                    } else {
                        "sobel".to_owned()
                    };
                }
                _ => {}
            }
            let input = if op == "structured" {
                image.clone()
            } else {
                gray(py, image)?
            };
            crate::via::edges::edge_map(py, &input, &method, &params)
        }
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown edge pipeline operation: {op}"
        ))),
    }
}
#[pyfunction]
fn pipeline_color_entries<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    use pyo3::types::{PyList, PyTuple};
    let result = PyList::empty(py);
    let Some(entries) = p.get_item("selected_colors")? else {
        return Ok(result);
    };
    let Ok(entries) = entries.cast::<PyList>() else {
        return Ok(result);
    };
    for entry in entries.iter() {
        let Ok(entry) = entry.cast::<PyDict>() else {
            continue;
        };
        let Some(rgb) = entry.get_item("rgb")? else {
            continue;
        };
        if !(rgb.is_instance_of::<PyList>() || rgb.is_instance_of::<PyTuple>()) || rgb.len()? != 3 {
            continue;
        }
        let mut channels = Vec::new();
        let mut valid = true;
        for channel in rgb.try_iter()? {
            match py.import("builtins")?.getattr("int")?.call1((channel?,)) {
                Ok(v) => {
                    let bounded = v.call_method1("__lt__", (0,))?.is_truthy()?;
                    if bounded {
                        channels.push(0);
                    } else if v.call_method1("__gt__", (255,))?.is_truthy()? {
                        channels.push(255);
                    } else {
                        channels.push(v.extract::<i64>()?);
                    }
                }
                Err(error) => {
                    if error.is_instance_of::<pyo3::exceptions::PyTypeError>(py)
                        || error.is_instance_of::<pyo3::exceptions::PyValueError>(py)
                    {
                        valid = false;
                        break;
                    }
                    return Err(error);
                }
            }
        }
        if valid {
            let item = PyDict::new(py);
            item.set_item("rgb", channels)?;
            item.set_item(
                "enabled",
                entry
                    .get_item("enabled")?
                    .map(|v| v.is_truthy())
                    .unwrap_or(Ok(true))?,
            )?;
            result.append(item)?;
        }
    }
    Ok(result)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pipeline_refine_contours, m)?)?;
    m.add_function(wrap_pyfunction!(pipeline_edge_operation, m)?)?;
    m.add_function(wrap_pyfunction!(pipeline_color_entries, m)?)?;
    Ok(())
}
