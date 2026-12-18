use super::{cast, structural_map, zeros};
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyDict, PySlice},
};
#[pyfunction]
pub(super) fn structural_shift<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: isize,
    dy: isize,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let out = np.call_method1("zeros_like", (values,))?;
    let h = values.getattr("shape")?.get_item(0)?.extract::<isize>()?;
    let w = values.getattr("shape")?.get_item(1)?.extract::<isize>()?;
    let (sy0, sy1, sx0, sx1) = (0.max(-dy), h - 0.max(dy), 0.max(-dx), w - 0.max(dx));
    if sy1 <= sy0 || sx1 <= sx0 {
        return Ok(out);
    }
    let dst = (
        PySlice::new(py, 0.max(dy), h - 0.max(-dy), 1),
        PySlice::new(py, 0.max(dx), w - 0.max(-dx), 1),
    );
    let src = (PySlice::new(py, sy0, sy1, 1), PySlice::new(py, sx0, sx1, 1));
    out.set_item(dst, values.get_item(src)?)?;
    Ok(out)
}
#[pyfunction]
pub(super) fn structural_ridge_nms<'py>(
    py: Python<'py>,
    response: &Bound<'py, PyAny>,
    orientation: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let across = np.call_method1("add", (orientation, std::f64::consts::PI * 0.5))?;
    let discrete = np.call_method1(
        "mod",
        (
            cast(
                &np,
                &np.call_method1(
                    "round",
                    (np.call_method1("divide", (across, std::f64::consts::PI / 4.))?,),
                )?,
                "int32",
            )?,
            4,
        ),
    )?;
    let out = zeros(py, response, "uint8")?;
    for (index, (dx, dy)) in [(1, 0), (1, 1), (0, 1), (-1, 1)].into_iter().enumerate() {
        let direction = np.call_method1("equal", (&discrete, index))?;
        if !np.call_method1("any", (&direction,))?.is_truthy()? {
            continue;
        }
        let a = structural_shift(py, response, dx, dy)?;
        let b = structural_shift(py, response, -dx, -dy)?;
        let local = np.call_method1(
            "logical_and",
            (
                np.call_method1(
                    "logical_and",
                    (
                        np.call_method1("greater_equal", (response, a))?,
                        np.call_method1("greater_equal", (response, b))?,
                    ),
                )?,
                np.call_method1("greater", (response, 0))?,
            ),
        )?;
        out.set_item(np.call_method1("logical_and", (direction, local))?, 255)?;
    }
    Ok(out)
}
#[pyfunction]
fn structural_line_kernel<'py>(
    py: Python<'py>,
    size: i64,
    angle: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let length = (size | 1).max(3);
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let kernel = np.call_method("zeros", ((length, length),), Some(&kw))?;
    let center = length / 2;
    let dx = np.call_method1("cos", (angle,))?.extract::<f64>()?;
    let dy = np.call_method1("sin", (angle,))?.extract::<f64>()?;
    for offset in -center..=center {
        let x = (center as f64 + offset as f64 * dx).round_ties_even() as i64;
        let y = (center as f64 + offset as f64 * dy).round_ties_even() as i64;
        if x >= 0 && y >= 0 && x < length && y < length {
            kernel.set_item((y, x), 1)?;
        }
    }
    kernel.set_item((center, center), 1)?;
    Ok(kernel)
}
#[pyfunction]
fn structural_link_orientation<'py>(
    py: Python<'py>,
    binary: &Bound<'py, PyAny>,
    orientation: &Bound<'py, PyAny>,
    length: i64,
    block: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    if length <= 0 || !np.call_method1("any", (binary,))?.is_truthy()? {
        return Ok(binary.clone());
    }
    let mut linked = binary.call_method0("copy")?;
    let blocked = block.map(|b| cast(&np, b, "bool_")).transpose()?;
    for i in 0..8 {
        let angle = std::f64::consts::PI * i as f64 / 8.;
        let selected = binary.call_method0("copy")?;
        let delta = np.call_method1(
            "abs",
            (np.call_method1(
                "subtract",
                (
                    np.call_method1(
                        "mod",
                        (
                            np.call_method1(
                                "add",
                                (
                                    np.call_method1("subtract", (orientation, angle))?,
                                    std::f64::consts::PI * 0.5,
                                ),
                            )?,
                            std::f64::consts::PI,
                        ),
                    )?,
                    std::f64::consts::PI * 0.5,
                ),
            )?,),
        )?;
        selected.set_item(
            np.call_method1("greater", (delta, std::f64::consts::PI / 8.))?,
            0,
        )?;
        if !np.call_method1("any", (&selected,))?.is_truthy()? {
            continue;
        }
        let kernel = structural_line_kernel(py, 2 * length + 1, angle)?;
        let closed = cv.call_method1(
            "morphologyEx",
            (selected, cv.getattr("MORPH_CLOSE")?, kernel),
        )?;
        if let Some(block) = &blocked {
            let grown = np.call_method1(
                "logical_and",
                (
                    np.call_method1("greater", (&closed, 0))?,
                    np.call_method1("equal", (binary, 0))?,
                ),
            )?;
            closed.set_item(np.call_method1("logical_and", (grown, block))?, 0)?;
        }
        linked = cv.call_method1("bitwise_or", (linked, closed))?;
    }
    Ok(linked)
}
#[pyfunction]
pub(super) fn structural_filter_components<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    min_area: i64,
    min_length: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let binary = cast(&np, &np.call_method1("greater", (mask, 0))?, "uint8")?;
    if !np.call_method1("any", (&binary,))?.is_truthy()? {
        return zeros(py, mask, "uint8");
    }
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let result = cv.call_method("connectedComponentsWithStats", (binary,), Some(&kw))?;
    let labels = result.get_item(1)?;
    let stats = result.get_item(2)?;
    let b = PyBuffer::<i32>::get(&stats)?;
    let s = b
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected component stats"))?;
    let mut keep = vec![0i32; s.len() / 5];
    for i in 1..keep.len() {
        if s[i * 5 + 4].get() as i64 >= min_area
            && s[i * 5 + 2].get().max(s[i * 5 + 3].get()) as i64 >= min_length
        {
            keep[i] = 255;
        }
    }
    let lut = cast(&np, &super::i32_array(py, &keep, None)?, "uint8")?;
    lut.get_item(labels)
}
#[pyfunction]
pub(super) fn structural_fill_holes<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    max_area: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let binary = py
        .import("contour.utils")?
        .call_method1("ensure_binary_mask", (mask,))?;
    if !np.call_method1("any", (&binary,))?.is_truthy()? {
        return Ok(binary);
    }
    let inverted = cast(
        &np,
        &np.call_method1("where", (np.call_method1("greater", (&binary, 0))?, 0, 255))?,
        "uint8",
    )?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 4)?;
    let result = cv.call_method("connectedComponentsWithStats", (inverted,), Some(&kw))?;
    let labels = result.get_item(1)?;
    let stats = result.get_item(2)?;
    let b = PyBuffer::<i32>::get(&stats)?;
    let s = b
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected component stats"))?;
    let h = binary.getattr("shape")?.get_item(0)?.extract::<i32>()?;
    let w = binary.getattr("shape")?.get_item(1)?.extract::<i32>()?;
    let filled = binary.call_method0("copy")?;
    for i in 1..s.len() / 5 {
        let (x, y, width, height, area) = (
            s[i * 5].get(),
            s[i * 5 + 1].get(),
            s[i * 5 + 2].get(),
            s[i * 5 + 3].get(),
            s[i * 5 + 4].get(),
        );
        if x > 0 && y > 0 && x + width < w && y + height < h && area as i64 <= max_area {
            filled.set_item(np.call_method1("equal", (&labels, i))?, 255)?;
        }
    }
    Ok(filled)
}
#[pyfunction]
fn structural_remap_offset<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    gx: &Bound<'py, PyAny>,
    gy: &Bound<'py, PyAny>,
    dx: &Bound<'py, PyAny>,
    dy: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let kw = PyDict::new(py);
    kw.set_item("interpolation", cv.getattr("INTER_LINEAR")?)?;
    kw.set_item("borderMode", cv.getattr("BORDER_REPLICATE")?)?;
    cv.call_method(
        "remap",
        (
            cast(&np, values, "float32")?,
            np.call_method1("add", (gx, dx))?,
            np.call_method1("add", (gy, dy))?,
        ),
        Some(&kw),
    )
}
#[pyfunction]
fn structural_ribbon<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let orientation = features.getattr("structure_orientation")?;
    let ax = cast(&np, &np.call_method1("cos", (&orientation,))?, "float32")?;
    let ay = cast(&np, &np.call_method1("sin", (&orientation,))?, "float32")?;
    let rim = structural_map(
        py,
        &features.getattr("rim_response")?,
        "unit_range",
        &PyDict::new(py),
    )?;
    let intensity = cast(&np, &features.getattr("denoised")?, "float32")?;
    let h = intensity.getattr("shape")?.get_item(0)?;
    let w = intensity.getattr("shape")?.get_item(1)?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("float32")?)?;
    let grid = np.call_method1(
        "meshgrid",
        (
            np.call_method("arange", (w,), Some(&kw))?,
            np.call_method("arange", (h,), Some(&kw))?,
        ),
    )?;
    let gx = grid.get_item(0)?;
    let gy = grid.get_item(1)?;
    let mut best = zeros(py, &intensity, "float32")?;
    for half in [2., 3., 4., 5., 7., 10., 14.] {
        let dx = np.call_method1("multiply", (&ax, half))?;
        let dy = np.call_method1("multiply", (&ay, half))?;
        let left = structural_remap_offset(py, &rim, &gx, &gy, &dx, &dy)?;
        let right = structural_remap_offset(
            py,
            &rim,
            &gx,
            &gy,
            &np.call_method1("multiply", (np.call_method1("negative", (&ax,))?, half))?,
            &np.call_method1("multiply", (np.call_method1("negative", (&ay,))?, half))?,
        )?;
        let dx = np.call_method1("multiply", (&ax, half + 3.))?;
        let dy = np.call_method1("multiply", (&ay, half + 3.))?;
        let ol = structural_remap_offset(py, &intensity, &gx, &gy, &dx, &dy)?;
        let or = structural_remap_offset(
            py,
            &intensity,
            &gx,
            &gy,
            &np.call_method1(
                "multiply",
                (np.call_method1("negative", (&ax,))?, half + 3.),
            )?,
            &np.call_method1(
                "multiply",
                (np.call_method1("negative", (&ay,))?, half + 3.),
            )?,
        )?;
        let pair = np.call_method1("minimum", (left, right))?;
        let brighter = np.call_method1(
            "minimum",
            (
                np.call_method1("subtract", (&intensity, ol))?,
                np.call_method1("subtract", (&intensity, or))?,
            ),
        )?;
        let score = np.call_method1(
            "multiply",
            (
                np.call_method1(
                    "multiply",
                    (pair, np.call_method1("maximum", (brighter, 0.))?),
                )?,
                np.call_method1("subtract", (1., &rim))?,
            ),
        )?;
        best = np.call_method1("maximum", (best, score))?;
    }
    cast(&np, &best, "float32")
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_angles, m)?)?;
    m.add_function(wrap_pyfunction!(structural_ridge_markers, m)?)?;

    m.add_function(wrap_pyfunction!(structural_shift, m)?)?;
    m.add_function(wrap_pyfunction!(structural_ridge_nms, m)?)?;
    m.add_function(wrap_pyfunction!(structural_line_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(structural_link_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(structural_filter_components, m)?)?;
    m.add_function(wrap_pyfunction!(structural_fill_holes, m)?)?;
    m.add_function(wrap_pyfunction!(structural_remap_offset, m)?)?;
    m.add_function(wrap_pyfunction!(structural_ribbon, m)?)?;
    Ok(())
}
#[pyfunction]
fn structural_angles<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    limit: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let delta = np.call_method1(
        "abs",
        (np.call_method1(
            "subtract",
            (
                np.call_method1(
                    "mod",
                    (
                        np.call_method1(
                            "add",
                            (
                                np.call_method1("subtract", (a, b))?,
                                std::f64::consts::PI * 0.5,
                            ),
                        )?,
                        std::f64::consts::PI,
                    ),
                )?,
                std::f64::consts::PI * 0.5,
            ),
        )?,),
    )?;
    np.call_method1("less_equal", (delta, limit))
}
#[pyfunction]
pub(super) fn structural_ridge_markers<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let ribbon = structural_ribbon(py, features)?;
    let along = np.call_method1(
        "add",
        (
            features.getattr("structure_orientation")?,
            std::f64::consts::PI * 0.5,
        ),
    )?;
    let rnms = structural_ridge_nms(py, &ribbon, &along)?;
    let peak = if ribbon.getattr("size")?.extract::<usize>()? > 0 {
        np.call_method1("percentile", (&ribbon, 99.5))?
            .extract::<f64>()?
    } else {
        0.
    };
    let coherent = np.call_method1(
        "greater_equal",
        (
            features.getattr("coherence")?,
            c.getattr("min_orientation_coherence")?.extract::<f64>()?,
        ),
    )?;
    let confidence = c.getattr("min_ridge_confidence")?.extract::<f64>()?;
    let rseed = np.call_method1(
        "logical_and",
        (
            np.call_method1(
                "logical_and",
                (
                    np.call_method1("greater", (rnms, 0))?,
                    np.call_method1("greater_equal", (&ribbon, confidence * peak.max(1e-6)))?,
                ),
            )?,
            &coherent,
        ),
    )?;
    let rseed = cast(&np, &np.call_method1("where", (rseed, 255, 0))?, "uint8")?;
    let hresponse = features.getattr("ridge_response")?;
    let horientation = features.getattr("ridge_orientation")?;
    let hnms = structural_ridge_nms(py, &hresponse, &horientation)?;
    let aligned = structural_angles(py, &horientation, &along, std::f64::consts::PI / 5.)?;
    let thin = np.call_method1("less", (&ribbon, 0.25 * peak.max(1e-6)))?;
    let mut hseed = np.call_method1("greater", (hnms, 0))?;
    for condition in [
        np.call_method1(
            "greater_equal",
            (features.getattr("ridge_confidence")?, confidence),
        )?,
        coherent,
        aligned,
        thin,
    ] {
        hseed = np.call_method1("logical_and", (hseed, condition))?;
    }
    let hseed = cast(&np, &np.call_method1("where", (hseed, 255, 0))?, "uint8")?;
    let raw = cv.call_method1("bitwise_or", (rseed, hseed))?;
    let edge = features.getattr("persistent_edge")?;
    let block = np.call_method1(
        "greater_equal",
        (
            &edge,
            np.call_method1("percentile", (&edge, 75.))?
                .extract::<f64>()?,
        ),
    )?;
    let linked = structural_link_orientation(
        py,
        &raw,
        &along,
        c.getattr("gap_link_px")?.extract()?,
        Some(&block),
    )?;
    let filtered = structural_filter_components(
        py,
        &linked,
        c.getattr("min_marker_area")?.extract()?,
        c.getattr("min_marker_length")?.extract()?,
    )?;
    Ok((raw, filtered))
}
