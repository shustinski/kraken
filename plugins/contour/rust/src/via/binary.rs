type BinaryComponent = (f64, f64, (i32, i32, i32, i32), f64, f64, f64);
pub(super) type ViaBinaryComponentsDiameterLimits = (f64, f64);
pub(super) type ViaBinaryComponentsAreaLimits = (f64, f64);
pub(super) type ViaBinaryComponentsAspectLimits = (f64, f64);
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyDict, PyList},
};
fn normalized_gray<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.vision.io_normalize")?
        .call_method1("to_gray_u8", (image,))
}
#[pyfunction]
pub(super) fn via_looks_binary(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<bool> {
    let gray = normalized_gray(py, image)?;
    let gray = py
        .import("numpy")?
        .call_method1("ascontiguousarray", (gray,))?;
    let buffer = PyBuffer::<u8>::get(&gray)?;
    let p = buffer
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected uint8 image"))?;
    if p.is_empty() {
        return Ok(false);
    }
    let (mut extremes, mut dark, mut bright) = (0usize, 0usize, 0usize);
    for pixel in p {
        let v = pixel.get();
        extremes += (v <= 12 || v >= 243) as usize;
        dark += (v <= 32) as usize;
        bright += (v >= 223) as usize;
    }
    let n = p.len() as f64;
    Ok(extremes as f64 / n >= 0.97 && dark as f64 / n > 1e-6 && bright as f64 / n > 1e-6)
}
#[pyfunction]
pub(super) fn via_binary_components<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    diameter_limits: ViaBinaryComponentsDiameterLimits,
    area_limits: ViaBinaryComponentsAreaLimits,
    aspect_limits: ViaBinaryComponentsAspectLimits,
    distance: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let (dmin, dmax) = diameter_limits;
    let (minarea, maxarea) = area_limits;
    let (minaspect, maxaspect) = aspect_limits;
    let gray = normalized_gray(py, image)?;
    let cv = py.import("cv2")?;
    let mut foreground = cv
        .call_method1("threshold", (gray, 0, 255, cv.getattr("THRESH_OTSU")?))?
        .get_item(1)?;
    let size = foreground.getattr("size")?.extract::<f64>()?;
    if size == 0. {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Cannot extract components from empty image",
        ));
    }
    if cv
        .call_method1("countNonZero", (&foreground,))?
        .extract::<f64>()?
        / size
        > 0.5
    {
        foreground = cv.call_method1("bitwise_not", (foreground,))?;
    }
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let result = cv.call_method("connectedComponentsWithStats", (&foreground,), Some(&kw))?;
    let stats = result.get_item(2)?;
    let centers = result.get_item(3)?;
    let sb = PyBuffer::<i32>::get(&stats)?;
    let cb = PyBuffer::<f64>::get(&centers)?;
    let error = || pyo3::exceptions::PyValueError::new_err("Expected contiguous components");
    let s = sb.as_slice(py).ok_or_else(error)?;
    let c = cb.as_slice(py).ok_or_else(error)?;
    let minspan = (dmin * 0.65).max(1.);
    let maxspan = (dmax * 1.5).max(minspan);
    let mina = std::f64::consts::PI * (dmin * 0.5).powi(2) * minarea;
    let maxa = std::f64::consts::PI * (dmax * 0.5).powi(2) * maxarea;
    let mut ranked = Vec::new();
    for i in 1..s.len() / 5 {
        let (x, y, w, h, a) = (
            s[i * 5].get(),
            s[i * 5 + 1].get(),
            s[i * 5 + 2].get(),
            s[i * 5 + 3].get(),
            s[i * 5 + 4].get() as f64,
        );
        let aspect = w as f64 / h.max(1) as f64;
        if !(minspan <= w as f64
            && w as f64 <= maxspan
            && minspan <= h as f64
            && h as f64 <= maxspan
            && mina * 0.65 <= a
            && a <= maxa * 1.35
            && minaspect <= aspect
            && aspect <= maxaspect)
        {
            continue;
        }
        let perimeter = (2 * (w + h)) as f64;
        ranked.push((
            c[i * 2].get(),
            c[i * 2 + 1].get(),
            (x, y, w, h),
            a,
            4. * std::f64::consts::PI * a / (perimeter * perimeter).max(1e-6),
            aspect,
        ));
    }
    ranked.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut kept: Vec<BinaryComponent> = Vec::new();
    let d2 = distance.max(0.).powi(2);
    for row in ranked {
        if d2 > 0.
            && kept
                .iter()
                .any(|r| (row.0 - r.0).powi(2) + (row.1 - r.1).powi(2) < d2)
        {
            continue;
        }
        kept.push(row);
    }
    kept.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
    let cls = py
        .import("contour.vision.via_detection.binary_mask")?
        .getattr("BinaryViaComponent")?;
    let out = PyList::empty(py);
    for (x, y, bbox, area, circ, aspect) in kept {
        out.append(cls.call1(((x, y), bbox, area, circ, aspect))?)?;
    }
    Ok((foreground, out))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_looks_binary, m)?)?;
    m.add_function(wrap_pyfunction!(via_binary_components, m)?)?;
    Ok(())
}
