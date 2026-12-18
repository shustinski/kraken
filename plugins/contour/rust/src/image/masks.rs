use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PySlice},
};

#[pyfunction]
pub(crate) fn normalize_u8<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let dtype = image.getattr("dtype")?;
    let u8type = np.getattr("uint8")?;
    if dtype.eq(&u8type)? {
        return Ok(image.clone());
    }
    if dtype.eq(np.getattr("bool_")?)? {
        return image
            .call_method1("astype", (u8type,))?
            .call_method1("__mul__", (255,));
    }
    let data = image.call_method1("astype", (np.getattr("float32")?,))?;
    let clean = np.call_method1("nan_to_num", (data, false))?;
    if !clean.getattr("size")?.is_truthy()? {
        return clean.call_method1("astype", (u8type,));
    }
    let low = clean.call_method0("min")?.extract::<f64>()?;
    let high = clean.call_method0("max")?.extract::<f64>()?;
    if high <= low {
        return np.call_method1("zeros_like", (clean, u8type));
    }
    np.call_method1("subtract", (&clean, low, &clean))?;
    np.call_method1("divide", (&clean, high - low, &clean))?;
    np.call_method1("multiply", (&clean, 255., &clean))?;
    np.call_method1("clip", (&clean, 0, 255, &clean))?;
    clean.call_method1("astype", (u8type,))
}

/// Trace the labelled bounding rectangle only. A full-image comparison for
/// every component is quadratic on noisy, mostly disconnected masks.
#[pyfunction]
pub(super) fn component_perimeter<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    minimum: f64,
    maximum: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (labels, areas, perimeters) = measure_components(py, mask)?;
    let mut keep = Vec::with_capacity(areas.len() + 1);
    keep.push(0u8);
    for perimeter in perimeters {
        keep.push(
            if perimeter >= minimum && (maximum <= 0. || perimeter <= maximum) {
                255
            } else {
                0
            },
        );
    }
    let np = py.import("numpy")?;
    let table = np.call_method1(
        "frombuffer",
        (PyBytes::new(py, &keep), np.getattr("uint8")?),
    )?;
    table.get_item(labels)
}

#[pyfunction]
pub(crate) fn component_stats(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
) -> PyResult<(usize, Vec<f64>, Vec<f64>)> {
    let (_, areas, perimeters) = measure_components(py, mask)?;
    Ok((areas.len(), areas, perimeters))
}

fn measure_components<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Vec<f64>, Vec<f64>)> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let parts = cv.call_method1("connectedComponentsWithStats", (mask,))?;
    let labels = parts.get_item(1)?;
    let stats = PyBuffer::<i32>::get(&parts.get_item(2)?)?;
    let stats = stats
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid component statistics"))?;
    let mut areas = Vec::new();
    let mut perimeters = Vec::new();
    for (id, bounds) in stats.chunks_exact(5).enumerate().skip(1) {
        let x = bounds[0].get() as isize;
        let y = bounds[1].get() as isize;
        let roi = labels.get_item((
            PySlice::new(py, y, y + bounds[3].get() as isize, 1),
            PySlice::new(py, x, x + bounds[2].get() as isize, 1),
        ))?;
        let binary = np
            .call_method1("equal", (roi, id))?
            .call_method1("astype", (np.getattr("uint8")?,))?;
        let contours = cv
            .call_method1(
                "findContours",
                (
                    binary,
                    cv.getattr("RETR_EXTERNAL")?,
                    cv.getattr("CHAIN_APPROX_SIMPLE")?,
                ),
            )?
            .get_item(0)?;
        let mut perimeter = 0.;
        for contour in contours.try_iter()? {
            perimeter += cv
                .call_method1("arcLength", (contour?, true))?
                .extract::<f64>()?;
        }
        areas.push(bounds[4].get() as f64);
        perimeters.push(perimeter);
    }
    Ok((labels, areas, perimeters))
}

#[pyfunction]
pub(super) fn fill_voids<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (h, w) = mask.getattr("shape")?.extract::<(usize, usize)>()?;
    let dest = mask.call_method0("copy")?;
    let border = np.call_method1("zeros", ((h + 2, w + 2), np.getattr("uint8")?))?;
    cv.call_method1("floodFill", (&dest, border, (0, 0), 255))?;
    cv.call_method1(
        "bitwise_or",
        (mask, cv.call_method1("bitwise_not", (dest,))?),
    )
}

#[pyfunction]
fn color_ranges<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    colors: Vec<[i32; 3]>,
    delta: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let shape = image.getattr("shape")?;
    let dims = (shape.get_item(0)?, shape.get_item(1)?);
    let mask = np.call_method1("zeros", (dims, np.getattr("uint8")?))?;
    let tolerance = delta.clamp(0, 255);
    for [r, g, b] in colors {
        let low = |c: i32| c.clamp(0, 255).saturating_sub(tolerance).max(0);
        let high = |c: i32| (c.clamp(0, 255) + tolerance).min(255);
        let within = cv.call_method1(
            "inRange",
            (image, (low(b), low(g), low(r)), (high(b), high(g), high(r))),
        )?;
        cv.call_method1("bitwise_or", (&mask, within, &mask))?;
    }
    Ok(mask)
}

#[pyfunction]
fn watershed_split<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    ratio: f64,
    min_area: i32,
    kernel: &Bound<'py, PyAny>,
    iterations: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    if !cv.call_method1("countNonZero", (mask,))?.is_truthy()? {
        return Ok(mask.clone());
    }
    let distance = cv.call_method1("distanceTransform", (mask, cv.getattr("DIST_L2")?, 5))?;
    let peak = distance.call_method0("max")?.extract::<f64>()?;
    if peak <= 0. {
        return Ok(mask.clone());
    }
    let center = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (3, 3)),
    )?;
    let dilated = cv.call_method1("dilate", (&distance, center))?;
    let local = np.call_method1(
        "greater_equal",
        (&distance, dilated.call_method1("__sub__", (1e-6,))?),
    )?;
    let high = np.call_method1("greater_equal", (&distance, peak * ratio.clamp(0.05, 0.95)))?;
    let mut fg = np
        .call_method1("logical_and", (local, high))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))?;
    if min_area > 0 {
        fg = super::component_area(py, &fg, min_area as f64, 0.)?;
    }
    let parts = cv.call_method1("connectedComponents", (&fg,))?;
    if parts.get_item(0)?.extract::<i32>()? <= 2 {
        return Ok(mask.clone());
    }
    let opts = PyDict::new(py);
    opts.set_item("iterations", iterations.max(1))?;
    let bg = cv.call_method("dilate", (mask, kernel), Some(&opts))?;
    let unknown = cv.call_method1("subtract", (bg, fg))?;
    let markers = parts.get_item(1)?.call_method1("__add__", (1,))?;
    markers.set_item(np.call_method1("greater", (unknown, 0))?, 0)?;
    let bgr = cv.call_method1("cvtColor", (mask, cv.getattr("COLOR_GRAY2BGR")?))?;
    let labels = cv.call_method1("watershed", (bgr, markers))?;
    cv.call_method1("compare", (labels, 1, cv.getattr("CMP_GT")?))
}

#[pyfunction]
pub(crate) fn gray_u8<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let array = py.import("numpy")?.call_method1("asarray", (image,))?;
    let image = normalize_u8(py, &array)?;
    match image.getattr("shape")?.extract::<Vec<usize>>()?.as_slice() {
        [_, _] => Ok(image),
        [_, _, 1 | 2] => image.get_item((pyo3::types::PyEllipsis::get(py), 0)),
        [_, _, _] => super::gray(&py.import("cv2")?, &image),
        _ => Err(PyValueError::new_err("Expected a grayscale or color frame")),
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(normalize_u8, m)?)?;
    m.add_function(wrap_pyfunction!(gray_u8, m)?)?;
    m.add_function(wrap_pyfunction!(component_stats, m)?)?;
    m.add_function(wrap_pyfunction!(component_perimeter, m)?)?;
    m.add_function(wrap_pyfunction!(fill_voids, m)?)?;
    m.add_function(wrap_pyfunction!(color_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(watershed_split, m)?)
}
