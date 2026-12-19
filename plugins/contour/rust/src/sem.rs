//! SEM preprocessing, mask alternatives and hierarchical extraction.
mod selection;
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

fn as_float<'py>(
    np: &Bound<'py, PyModule>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    values.call_method1("astype", (np.getattr("float32")?,))
}
fn as_mask<'py>(
    np: &Bound<'py, PyModule>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    values
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))
}
#[pyfunction]
fn sem_kernel(shape: (usize, usize), fraction: f64) -> i32 {
    ((shape.0.min(shape.1) as f64 * fraction)
        .round_ties_even()
        .clamp(15., 201.) as i32)
        | 1
}
#[pyfunction]
fn sem_flatten<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    fraction: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (h, w) = gray.getattr("shape")?.extract::<(usize, usize)>()?;
    let size = sem_kernel((h, w), fraction);
    let bg = cv.call_method1("GaussianBlur", (gray, (size, size), 0))?;
    let bg = np.call_method1("clip", (as_float(&np, &bg)?, 1., 255.))?;
    let scaled = as_float(&np, gray)?
        .call_method1("__mul__", (bg.call_method1("__rtruediv__", (128.,))?,))?;
    np.call_method1("clip", (scaled, 0, 255))?
        .call_method1("astype", (np.getattr("uint8")?,))
}
#[pyfunction]
fn sem_denoise<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    level: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let (h, w) = gray.getattr("shape")?.extract::<(usize, usize)>()?;
    if level == "low" || h.min(w) < 8 {
        let k = if level == "low" || level == "medium" {
            3
        } else {
            5
        };
        return cv.call_method1("GaussianBlur", (gray, (k, k), 0));
    }
    let (strength, window) = if level == "medium" { (6, 15) } else { (9, 21) };
    cv.call_method1(
        "fastNlMeansDenoising",
        (gray, py.None(), strength, 7, window),
    )
}
#[pyfunction]
fn sem_clahe<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    clip: f64,
    grid: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let tile = grid.max(2);
    py.import("cv2")?
        .call_method1("createCLAHE", (clip, (tile, tile)))?
        .call_method1("apply", (gray,))
}
#[pyfunction]
fn sem_adaptive<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    method: i32,
    block: i32,
    c: i32,
    invert: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let raw = cv.call_method1(
        "adaptiveThreshold",
        (
            image,
            255,
            method,
            cv.getattr("THRESH_BINARY")?,
            (block | 1).max(3),
            c,
        ),
    )?;
    if invert {
        cv.call_method1("bitwise_not", (raw,))
    } else {
        Ok(raw)
    }
}

#[pyfunction]
fn sem_preprocess<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let g = if config.getattr("subtract_background")?.is_truthy()? {
        sem_flatten(
            py,
            gray,
            config.getattr("background_sigma_fraction")?.extract()?,
        )?
    } else {
        gray.clone()
    };
    let corrected = sem_clahe(
        py,
        &g,
        config.getattr("clahe_clip")?.extract()?,
        config.getattr("clahe_grid")?.extract()?,
    )?;
    sem_denoise(py, &corrected, config.getattr("denoise")?.str()?.to_str()?)
}
#[pyfunction]
fn sem_dark(py: Python<'_>, gray: &Bound<'_, PyAny>) -> PyResult<bool> {
    let np = py.import("numpy")?;
    let values = as_float(&np, gray)?;
    let high = np
        .call_method1("percentile", (&values, 95))?
        .extract::<f64>()?;
    let low = np
        .call_method1("percentile", (&values, 5))?
        .extract::<f64>()?;
    Ok(high - low < 12. || values.call_method0("mean")?.extract::<f64>()? >= 120.)
}

#[pyfunction]
fn sem_sauvola<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    window: i32,
    k: f32,
    dark: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let g = as_float(&np, gray)?.call_method1("__truediv__", (255.,))?;
    let w = (window | 1).max(3);
    let opts = PyDict::new(py);
    opts.set_item("borderType", cv.getattr("BORDER_REPLICATE")?)?;
    let mean = cv.call_method("blur", (&g, (w, w)), Some(&opts))?;
    let square = cv.call_method(
        "blur",
        (np.call_method1("square", (&g,))?, (w, w)),
        Some(&opts),
    )?;
    let g_buf = PyBuffer::<f32>::get(&g)?;
    let m_buf = PyBuffer::<f32>::get(&mean)?;
    let s_buf = PyBuffer::<f32>::get(&square)?;
    let shape = gray.getattr("shape")?;
    let result = np.call_method1("empty", (shape, np.getattr("uint8")?))?;
    let out = PyBuffer::<u8>::get(&result)?;
    let invalid = || PyValueError::new_err("Expected contiguous SEM buffer");
    let dst = out.as_mut_slice(py).ok_or_else(invalid)?;
    let pixels = g_buf.as_slice(py).ok_or_else(invalid)?;
    let m = m_buf.as_slice(py).ok_or_else(invalid)?;
    let s = s_buf.as_slice(py).ok_or_else(invalid)?;
    for (i, v) in dst.iter().enumerate() {
        let mu = m[i].get();
        let sigma = (s[i].get() - mu * mu).max(0.).sqrt();
        let threshold = mu * (1. + k * (sigma / 0.500001 - 1.));
        let pixel = pixels[i].get();
        let active = if dark {
            pixel < threshold
        } else {
            pixel > threshold
        };
        v.set(if active { 255 } else { 0 });
    }
    Ok(result)
}

#[pyfunction]
fn sem_canny<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    dark: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let blur = cv.call_method1("GaussianBlur", (gray, (0, 0), 1.2))?;
    let edges = cv.call_method1("Canny", (blur, 18, 55))?;
    let k = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (3, 3)),
    )?;
    let dilated = cv.call_method1("dilate", (edges, &k))?;
    let opts = PyDict::new(py);
    opts.set_item("iterations", 2)?;
    let closed = cv.call_method(
        "morphologyEx",
        (dilated, cv.getattr("MORPH_CLOSE")?, k),
        Some(&opts),
    )?;
    let (h, w) = closed.getattr("shape")?.extract::<(usize, usize)>()?;
    let inverted = cv.call_method1("bitwise_not", (closed,))?;
    let border = np.call_method1("zeros", ((h + 2, w + 2), np.getattr("uint8")?))?;
    let flood = inverted.call_method0("copy")?;
    cv.call_method1("floodFill", (&flood, border, (0, 0), 0))?;
    cv.call_method1(
        "compare",
        (
            inverted,
            flood,
            cv.getattr(if dark { "CMP_NE" } else { "CMP_EQ" })?,
        ),
    )
}

#[pyfunction]
fn sem_score(py: Python<'_>, gray: &Bound<'_, PyAny>, mask: &Bound<'_, PyAny>) -> PyResult<f64> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let m = as_float(&np, &np.call_method1("greater", (mask, 0))?)?;
    let sum = |x: &Bound<'_, PyAny>| x.call_method0("sum")?.extract::<f64>();
    if sum(&m)? < 1. {
        return Ok(0.);
    }
    let dx = cv.call_method1("Sobel", (gray, cv.getattr("CV_32F")?, 1, 0))?;
    let dy = cv.call_method1("Sobel", (gray, cv.getattr("CV_32F")?, 0, 1))?;

    let mag = np.call_method1(
        "sqrt",
        (np.call_method1(
            "add",
            (
                np.call_method1("square", (dx,))?,
                np.call_method1("square", (dy,))?,
            ),
        )?,),
    )?;
    let local = cv.call_method1("blur", (&m, (5, 5)))?;
    let delta = np.call_method1("absolute", (np.call_method1("subtract", (&m, local))?,))?;
    let boundary = as_float(&np, &np.call_method1("greater", (delta, 0.15))?)?;
    let mean = |x: &Bound<'_, PyAny>, weights: &Bound<'_, PyAny>| -> PyResult<f64> {
        let numerator = np
            .call_method1("multiply", (x, weights))?
            .call_method0("sum")?;
        numerator
            .call_method1("__truediv__", (sum(weights)? + 1e-6,))?
            .extract()
    };
    let edge = mean(&mag, if sum(&boundary)? < 1. { &m } else { &boundary })?;
    let source = as_float(&np, gray)?;
    let diff = mean(&source, &m)? - mean(&source, &m.call_method1("__rsub__", (1.,))?)?;
    Ok(edge * 0.55 + diff.abs() / 255. * 0.45)
}

type MaskAlternatives<'py> = (Bound<'py, PyAny>, Vec<(String, f64)>);
#[pyfunction]
fn sem_masks<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    dark: bool,
) -> PyResult<MaskAlternatives<'py>> {
    let cv = py.import("cv2")?;
    let block = (config.getattr("block_size")?.extract::<i32>()? | 1).max(3);
    let c = config.getattr("c_adaptive")?.extract::<i32>()?;
    let close = config.getattr("close_radius")?.extract::<i64>()?;
    let holes = config.getattr("max_hole_fill_area")?.extract::<i64>()?;
    let min_area = config.getattr("min_component_area")?.extract::<f64>()?;
    let mut alternatives = Vec::new();
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    for name in [
        "adaptive_mean",
        "adaptive_gauss",
        "sauvola_like",
        "cedge_fill",
    ] {
        let raw = match name {
            "cedge_fill" => sem_canny(py, gray, dark)?,
            "sauvola_like" => sem_sauvola(
                py,
                gray,
                config.getattr("sauvola_window")?.extract()?,
                config.getattr("sauvola_k")?.extract()?,
                dark,
            )?,
            _ => {
                let method = if name == "adaptive_mean" {
                    "ADAPTIVE_THRESH_MEAN_C"
                } else {
                    "ADAPTIVE_THRESH_GAUSSIAN_C"
                };
                sem_adaptive(py, gray, cv.getattr(method)?.extract()?, block, c, !dark)?
            }
        };
        let fixed = crate::metal::repair_mask(py, &raw, close, holes, 0)?;
        let mask = crate::image::component_area(py, &fixed, min_area, 0.)?;
        let score = sem_score(py, gray, &mask)?;
        alternatives.push((name.to_string(), score));
        if score > best_score {
            best = Some(mask);
            best_score = score;
        }
    }
    alternatives.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok((
        best.ok_or_else(|| PyValueError::new_err("Invalid SEM mask scores"))?,
        alternatives,
    ))
}

#[pyfunction]
fn sem_hierarchy<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    epsilon: f64,
    component: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let binary = as_mask(&np, &np.call_method1("greater", (mask, 0))?)?;
    let found = cv.call_method1(
        "findContours",
        (
            binary,
            cv.getattr("RETR_TREE")?,
            cv.getattr("CHAIN_APPROX_SIMPLE")?,
        ),
    )?;
    let contours = found.get_item(0)?;
    let hierarchy = found.get_item(1)?;
    let items = PyList::empty(py);
    if hierarchy.is_none() || contours.is_empty()? {
        return Ok((
            np.call_method1(
                "array",
                (PyList::empty(py), py.import("builtins")?.getattr("object")?),
            )?,
            items,
        ));
    }
    let tree = hierarchy.get_item(0)?;
    let mut depths = Vec::<usize>::new();
    for (i, contour) in contours.try_iter()?.enumerate() {
        let parent = tree.get_item(i)?.get_item(3)?.extract::<i32>()?;
        let depth = if parent < 0 {
            0
        } else {
            *depths
                .get(parent as usize)
                .ok_or_else(|| PyValueError::new_err("Invalid contour parent"))?
                + 1
        };
        depths.push(depth);
        let contour = contour?;
        if contour.len()? < 3 {
            continue;
        }
        let c = if epsilon > 0. {
            cv.call_method1("approxPolyDP", (contour, epsilon, true))?
        } else {
            contour
        };
        if c.len()? < 3 {
            continue;
        }
        let coords = PyBuffer::<i32>::get(&c)?;
        let points: Vec<_> = coords
            .as_slice(py)
            .ok_or_else(|| PyValueError::new_err("Non-contiguous contour"))?
            .chunks_exact(2)
            .map(|v| (v[0].get(), v[1].get()))
            .collect();
        let area = cv
            .call_method1("contourArea", (&c,))?
            .extract::<f64>()?
            .abs();
        let bbox = cv.call_method1("boundingRect", (&c,))?;
        items.append(component.call1((
            i + 1,
            i,
            (parent >= 0).then_some(parent + 1),
            depth,
            depth % 2 == 1,
            points,
            area,
            bbox,
        ))?)?;
    }
    Ok((contours, items))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sem_adaptive, m)?)?;
    m.add_function(wrap_pyfunction!(sem_clahe, m)?)?;
    selection::register(m)?;
    m.add_function(wrap_pyfunction!(sem_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(sem_flatten, m)?)?;
    m.add_function(wrap_pyfunction!(sem_denoise, m)?)?;
    m.add_function(wrap_pyfunction!(sem_preprocess, m)?)?;
    m.add_function(wrap_pyfunction!(sem_dark, m)?)?;
    m.add_function(wrap_pyfunction!(sem_sauvola, m)?)?;
    m.add_function(wrap_pyfunction!(sem_canny, m)?)?;
    m.add_function(wrap_pyfunction!(sem_score, m)?)?;
    m.add_function(wrap_pyfunction!(sem_masks, m)?)?;
    m.add_function(wrap_pyfunction!(sem_hierarchy, m)?)
}
