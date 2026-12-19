//! Image kernels reuse the OpenCV build already loaded by Kraken. No second
//! OpenCV runtime, image serialization, or separate thread pool is needed.
pub(crate) mod masks;
mod preview;
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PySlice},
};

pub(crate) fn gray<'py>(
    cv: &Bound<'py, PyModule>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if image.getattr("ndim")?.extract::<usize>()? != 3 {
        return Ok(image.clone());
    }
    let channels = image.getattr("shape")?.get_item(2)?.extract::<usize>()?;
    let mode = if channels == 4 {
        "COLOR_BGRA2GRAY"
    } else {
        "COLOR_BGR2GRAY"
    };
    cv.call_method1("cvtColor", (image, cv.getattr(mode)?))
}

#[pyfunction]
pub(crate) fn binary_mask<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let image = gray(&cv, image)?;
    let size = image.getattr("size")?.extract::<usize>()?;
    let dims = image.getattr("ndim")?.extract::<usize>()?;
    if size == 0 || dims != 2 {
        if size == 0
            || np
                .call_method1("unique", (&image,))?
                .getattr("size")?
                .extract::<usize>()?
                <= 2
        {
            return np
                .call_method1("where", (np.call_method1("greater", (&image, 0))?, 255, 0))?
                .call_method1("astype", (np.getattr("uint8")?,));
        }
    } else {
        // A normalized mask is common at successive processing stages.
        // Check in blocks to vectorize byte comparisons and exit early
        // on grayscale data. The public result must own its storage.
        if let Ok(buf) = PyBuffer::<u8>::get(&image) {
            if let Some(data) = buf.as_slice(py) {
                if data.chunks(4096).all(|chunk| {
                    chunk
                        .iter()
                        .fold(0u8, |bits, p| bits | u8::from(!matches!(p.get(), 0 | 255)))
                        == 0
                }) {
                    return image.call_method0("copy");
                }
            }
        }
        // Two nonzero grey levels both belong to the foreground. Otsu
        // alone would discard the smaller one.
        let hist = cv.call_method1(
            "calcHist",
            (vec![&image], vec![0], py.None(), vec![256], vec![0, 256]),
        )?;
        if np
            .call_method1("count_nonzero", (hist,))?
            .extract::<usize>()?
            <= 2
        {
            return cv.call_method1("compare", (image, 0, cv.getattr("CMP_GT")?));
        }
    }
    cv.call_method1("threshold", (image, 0, 255, cv.getattr("THRESH_OTSU")?))?
        .get_item(1)
}

#[pyfunction]
pub(crate) fn component_area<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    minimum: f64,
    maximum: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let pair = cv.call_method1("connectedComponents", (mask,))?;
    let count: usize = pair.get_item(0)?.extract()?;
    let labels = pair.get_item(1)?;
    let buffer = PyBuffer::<i32>::get(&labels)?;
    let pixels = buffer
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous component labels"))?;
    let mut areas = vec![0usize; count];
    for label in pixels {
        areas[label.get() as usize] += 1;
    }
    let keep: Vec<u8> = areas
        .into_iter()
        .enumerate()
        .map(|(i, area)| {
            if i > 0 && area as f64 >= minimum && (maximum <= 0.0 || area as f64 <= maximum) {
                255
            } else {
                0
            }
        })
        .collect();
    label_mask(&np, &labels, &keep)
}

/// Apply a byte lookup table to OpenCV component IDs directly. NumPy's
/// advanced indexing would convert the table and widen the indices.
pub(crate) fn label_mask<'py>(
    np: &Bound<'py, PyModule>,
    labels: &Bound<'py, PyAny>,
    table: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let py = np.py();
    let ids = PyBuffer::<i32>::get(labels)?;
    let ids = ids
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous component labels"))?;
    let out = np.call_method1("empty", (labels.getattr("shape")?, np.getattr("uint8")?))?;
    let dst = PyBuffer::<u8>::get(&out)?;
    let dst = dst
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected writable mask"))?;
    if ids.len() != dst.len() {
        return Err(PyValueError::new_err("Component mask size mismatch"));
    }
    for (cell, id) in dst.iter().zip(ids) {
        let value = table
            .get(id.get() as usize)
            .ok_or_else(|| PyValueError::new_err("Invalid component label"))?;
        cell.set(*value);
    }
    Ok(out)
}

#[pyfunction]
pub(crate) fn image_operation<'py>(
    py: Python<'py>,
    op: &str,
    image: &Bound<'py, PyAny>,
    params: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let number = |name: &str, default: f64| -> PyResult<f64> {
        match params.get_item(name)? {
            Some(value) => py
                .import("builtins")?
                .getattr("float")?
                .call1((value,))?
                .extract(),
            None => Ok(default),
        }
    };
    let integer = |name: &str, default: i64| -> PyResult<i64> {
        match params.get_item(name)? {
            Some(value) => py
                .import("builtins")?
                .getattr("int")?
                .call1((value,))?
                .extract(),
            None => Ok(default),
        }
    };
    let text = |name: &str, default: &str| -> PyResult<String> {
        match params.get_item(name)? {
            Some(value) => Ok(value.str()?.to_str()?.to_owned()),
            None => Ok(default.into()),
        }
    };
    let odd = |n: i64, min: i64| n.max(min) | 1;
    let enabled = |name: &str, default: bool| -> PyResult<bool> {
        params
            .get_item(name)?
            .map_or(Ok(default), |v| v.is_truthy())
    };
    match op {
        "crop" | "resize" | "scale_resize" => {
            let shape = image.getattr("shape")?;
            let w = shape.get_item(1)?.extract::<i64>()?;
            let h = shape.get_item(0)?.extract::<i64>()?;
            if op == "crop" {
                let x = integer("x", 0)?.max(0);
                let y = integer("y", 0)?.max(0);
                let right = x.saturating_add(integer("width", w - x)?.max(1)).min(w);
                let bottom = y.saturating_add(integer("height", h - y)?.max(1)).min(h);
                return image
                    .get_item((
                        PySlice::new(py, y as isize, bottom as isize, 1),
                        PySlice::new(py, x as isize, right as isize, 1),
                    ))?
                    .call_method0("copy");
            }
            let mut width;
            let mut height;
            if op == "scale_resize" {
                let scale = number("scale", 1.)?.max(0.05);
                width = (w as f64 * scale).round_ties_even().max(1.) as i64;
                height = (h as f64 * scale).round_ties_even().max(1.) as i64;
            } else {
                width = integer("width", w)?;
                height = integer("height", h)?;
                if enabled("keep_aspect", true)? {
                    if width <= 0 && height > 0 && h > 0 {
                        width = (w as f64 * (height as f64 / h as f64))
                            .round_ties_even()
                            .max(1.) as i64;
                    } else if height <= 0 && width > 0 && w > 0 {
                        height = (h as f64 * (width as f64 / w as f64))
                            .round_ties_even()
                            .max(1.) as i64;
                    }
                }
                if width <= 0 {
                    width = w.max(1);
                }
                if height <= 0 {
                    height = h.max(1);
                }
            }
            let mode = cv.getattr(match text("interpolation", "linear")?.as_str() {
                "nearest" => "INTER_NEAREST",
                "area" => "INTER_AREA",
                "cubic" => "INTER_CUBIC",
                "lanczos" => "INTER_LANCZOS4",
                _ => "INTER_LINEAR",
            })?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("interpolation", mode)?;
            cv.call_method("resize", (image, (width, height)), Some(&kwargs))
        }
        "canny" => {
            let kwargs = PyDict::new(py);
            kwargs.set_item("apertureSize", odd(integer("aperture_size", 3)?, 3).min(7))?;
            kwargs.set_item("L2gradient", enabled("l2gradient", false)?)?;
            cv.call_method(
                "Canny",
                (
                    gray(&cv, image)?,
                    number("threshold1", 50.)?,
                    number("threshold2", 150.)?,
                ),
                Some(&kwargs),
            )
        }
        "sharpen" => {
            let amount = number("amount", 1.5)?;
            let blurred = cv.call_method1(
                "GaussianBlur",
                (image, (0, 0), number("sigma", 1.)?.max(0.)),
            )?;
            cv.call_method1("addWeighted", (image, 1. + amount, blurred, -amount, 0.))
        }
        "denoise" => {
            let strength = number("h", 10.)?.max(1.);
            let template = odd(integer("template_window_size", 7)?, 3);
            let search = odd(integer("search_window_size", 21)?, 3);
            let shape = image.getattr("shape")?;
            if shape.len()? == 3 && shape.get_item(2)?.extract::<usize>()? == 3 {
                let np = py.import("numpy")?;
                let channel = |i: i32| image.get_item((py.Ellipsis(), i));
                let first = channel(0)?;
                if np
                    .call_method1("array_equal", (&first, channel(1)?))?
                    .is_truthy()?
                    && np
                        .call_method1("array_equal", (&first, channel(2)?))?
                        .is_truthy()?
                {
                    let data = np.call_method1("ascontiguousarray", (first,))?;
                    let denoised = cv.call_method1(
                        "fastNlMeansDenoising",
                        (data, py.None(), strength, template, search),
                    )?;
                    return cv.call_method1("merge", ((&denoised, &denoised, &denoised),));
                }
                return cv.call_method1(
                    "fastNlMeansDenoisingColored",
                    (image, py.None(), strength, strength, template, search),
                );
            }
            cv.call_method1(
                "fastNlMeansDenoising",
                (image, py.None(), strength, template, search),
            )
        }

        "gaussian_blur" => {
            let k = odd(integer("kernel_size", 5)?, 1);
            cv.call_method1("GaussianBlur", (image, (k, k), number("sigma_x", 0.0)?))
        }
        "median_blur" => cv.call_method1("medianBlur", (image, odd(integer("kernel_size", 5)?, 3))),
        "bilateral" => cv.call_method1(
            "bilateralFilter",
            (
                image,
                integer("diameter", 9)?.max(1),
                number("sigma_color", 75.)?,
                number("sigma_space", 75.)?,
            ),
        ),
        "histogram_equalization" => cv.call_method1("equalizeHist", (gray(&cv, image)?,)),
        "invert" => cv.call_method1("bitwise_not", (image,)),
        "clahe" => {
            let grid = integer("tile_grid_size", 8)?.max(1);
            cv.call_method1(
                "createCLAHE",
                (number("clip_limit", 2.)?.max(0.1), (grid, grid)),
            )?
            .call_method1("apply", (gray(&cv, image)?,))
        }
        "brightness" | "contrast" | "brightness_contrast" => {
            let (alpha, beta) = match op {
                "brightness" => (1., number("brightness", 0.)?),
                "contrast" => (number("contrast", 1.)?, 0.),
                _ => (number("alpha", 1.)?, number("beta", 0.)?),
            };
            cv.call_method1("convertScaleAbs", (image, py.None(), alpha, beta))
        }
        "threshold" | "adaptive_threshold" | "otsu_threshold" => {
            let image = gray(&cv, image)?;
            let mode: i32 = cv
                .getattr(match text("threshold_type", "binary")?.as_str() {
                    "binary_inv" => "THRESH_BINARY_INV",
                    "trunc" => "THRESH_TRUNC",
                    "tozero" => "THRESH_TOZERO",
                    "tozero_inv" => "THRESH_TOZERO_INV",
                    _ => "THRESH_BINARY",
                })?
                .extract()?;
            if op == "adaptive_threshold" {
                let method = if text("adaptive_method", "gaussian")? == "gaussian" {
                    "ADAPTIVE_THRESH_GAUSSIAN_C"
                } else {
                    "ADAPTIVE_THRESH_MEAN_C"
                };
                return cv.call_method1(
                    "adaptiveThreshold",
                    (
                        image,
                        number("max_value", 255.)?,
                        cv.getattr(method)?,
                        mode,
                        odd(integer("block_size", 11)?, 3),
                        number("c_value", 2.)?,
                    ),
                );
            }
            let (t, max, mode) = if op == "otsu_threshold" {
                (
                    0.,
                    255.,
                    mode | cv.getattr("THRESH_OTSU")?.extract::<i32>()?,
                )
            } else {
                (number("threshold", 127.)?, number("max_value", 255.)?, mode)
            };
            cv.call_method1("threshold", (image, t, max, mode))?
                .get_item(1)
        }
        "erode" | "dilate" | "morph_open" | "morph_close" | "gradient" | "tophat" | "blackhat" => {
            let k = odd(integer("kernel_size", 3)?, 1);
            let shape = cv.getattr(match text("shape", "rect")?.as_str() {
                "ellipse" => "MORPH_ELLIPSE",
                "cross" => "MORPH_CROSS",
                _ => "MORPH_RECT",
            })?;
            let kernel = cv.call_method1("getStructuringElement", (shape, (k, k)))?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("iterations", integer("iterations", 1)?.max(1))?;
            if op == "erode" || op == "dilate" {
                return cv.call_method(op, (image, kernel), Some(&kwargs));
            }
            let mode = cv.getattr(match op {
                "morph_open" => "MORPH_OPEN",
                "morph_close" => "MORPH_CLOSE",
                "gradient" => "MORPH_GRADIENT",
                "tophat" => "MORPH_TOPHAT",
                _ => "MORPH_BLACKHAT",
            })?;
            cv.call_method("morphologyEx", (image, mode, kernel), Some(&kwargs))
        }
        _ => Err(PyValueError::new_err(format!(
            "Unknown image operation: {op}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    masks::register(m)?;
    preview::register(m)?;
    m.add_function(wrap_pyfunction!(binary_mask, m)?)?;
    m.add_function(wrap_pyfunction!(component_area, m)?)?;
    m.add_function(wrap_pyfunction!(image_operation, m)?)
}
