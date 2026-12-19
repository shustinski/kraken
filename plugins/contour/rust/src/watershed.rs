//! Component reductions are linear in the number of pixels, with one small
//! accumulator per OpenCV label instead of full-frame per-pixel temporaries.
mod boundary;
mod components;
mod overlap;
mod seeds;
mod solvers;
use pyo3::{
    buffer::{Element, PyBuffer, ReadOnlyCell},
    exceptions::PyValueError,
    prelude::*,
    types::PyModule,
};

fn contiguous<'py>(
    np: &Bound<'py, PyModule>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    np.call_method1("ascontiguousarray", (image,))
}
fn pixels<'a, T: Element>(py: Python<'a>, buf: &'a PyBuffer<T>) -> PyResult<&'a [ReadOnlyCell<T>]> {
    buf.as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected a contiguous image buffer"))
}
fn output<'py>(np: &Bound<'py, PyModule>, shape: (usize, usize)) -> PyResult<Bound<'py, PyAny>> {
    np.call_method1("zeros", (shape, np.getattr("uint8")?))
}

#[pyfunction]
#[pyo3(signature=(seams,smoothed,span,delta,support=None))]
fn valley_support<'py>(
    py: Python<'py>,
    seams: &Bound<'py, PyAny>,
    smoothed: &Bound<'py, PyAny>,
    span: isize,
    delta: f64,
    support: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let (rows, cols) = seams.getattr("shape")?.extract::<(usize, usize)>()?;
    if (rows, cols) != smoothed.getattr("shape")?.extract::<(usize, usize)>()? {
        return Err(PyValueError::new_err("Seams and source dimensions differ"));
    }
    let result = output(&np, (rows, cols))?;
    if span <= 0 || delta <= 0. || rows == 0 || cols == 0 {
        return Ok(result);
    }
    let span = span as usize;
    let margin = if support.is_some() {
        span.saturating_mul(2)
    } else {
        span
    };
    let src_buf = PyBuffer::<u8>::get(&contiguous(&np, smoothed)?)?;
    let mask_buf = PyBuffer::<u8>::get(&contiguous(&np, seams)?)?;
    let out_buf = PyBuffer::<u8>::get(&result)?;
    let src = pixels(py, &src_buf)?;
    let mask = pixels(py, &mask_buf)?;
    let out = out_buf
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Mask is not writable"))?;
    let delta = delta.max(1.) as i16;
    for (i, cell) in mask.iter().enumerate() {
        if cell.get() == 0 {
            continue;
        }
        let level = (src[i].get() as i16).wrapping_add(delta);
        let supported = |pos: usize, extent: usize, stride: usize| {
            if pos < margin || extent - pos <= margin {
                return false;
            }
            let step = span * stride;
            src[i - step].get() as i16 >= level
                && src[i + step].get() as i16 >= level
                && support.is_none_or(|s| {
                    src[i - 2 * step].get() as i16 >= s.max(0.) as i16
                        && src[i + 2 * step].get() as i16 >= s.max(0.) as i16
                })
        };
        if supported(i % cols, cols, 1) || supported(i / cols, rows, cols) {
            out[i].set(255);
        }
    }
    Ok(result)
}

#[derive(Default)]
struct Component {
    area: f64,
    sum: f64,
    squared: f64,
    ring_sum: f64,
    ring_count: usize,
    keep: bool,
}

#[pyfunction]
fn weak_core<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    level: f64,
    contrast: f64,
    max_std: f64,
    probe: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let shape = image.getattr("shape")?.extract::<(usize, usize)>()?;
    let weak = np
        .call_method1("greater_equal", (image, level))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let parts = cv.call_method1("connectedComponentsWithStats", (weak,))?;
    let count: usize = parts.get_item(0)?.extract()?;
    if count <= 1 {
        return output(&np, shape);
    }
    let labels = parts.get_item(1)?;
    let stats = PyBuffer::<i32>::get(&parts.get_item(2)?)?;
    let side = probe
        .checked_mul(2)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| PyValueError::new_err("Invalid probe size"))?;
    let n = shape.0 * shape.1;
    let mut components: Vec<Component> = pixels(py, &stats)?
        .chunks_exact(5)
        .enumerate()
        .map(|(id, row)| {
            let area = row[4].get() as f64;
            let keep = id != 0
                && area >= (side as f64).powi(2)
                && area <= 0.25 * n as f64
                && row[2].get() >= side
                && row[3].get() >= side;
            Component {
                area,
                keep,
                ..Default::default()
            }
        })
        .collect();
    if !components.iter().any(|c| c.keep) {
        return output(&np, shape);
    }
    let label_buf = PyBuffer::<i32>::get(&labels)?;
    let ids = pixels(py, &label_buf)?;
    let source = PyBuffer::<u8>::get(&contiguous(&np, image)?)?;
    let gray = pixels(py, &source)?;
    for (label, value) in ids.iter().zip(gray) {
        let c = &mut components[label.get() as usize];
        if c.keep {
            let v = value.get() as f64;
            c.sum += v;
            c.squared += v * v;
        }
    }
    for c in components.iter_mut().filter(|c| c.keep) {
        let mean = c.sum / c.area;
        c.keep = (c.squared / c.area - mean * mean).max(0.).sqrt() <= max_std;
    }
    if !components.iter().any(|c| c.keep) {
        return output(&np, shape);
    }
    // All labels must compete for border pixels, including rejected regions.
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (side + 1, side + 1)),
    )?;
    let grown = cv.call_method1(
        "dilate",
        (
            labels.call_method1("astype", (np.getattr("float32")?,))?,
            kernel,
        ),
    )?;
    let rings = PyBuffer::<f32>::get(&grown)?;
    for ((label, ring), value) in ids.iter().zip(pixels(py, &rings)?).zip(gray) {
        if label.get() == 0 && ring.get() > 0. {
            let c = &mut components[ring.get() as usize];
            c.ring_count += 1;
            c.ring_sum += value.get() as f64;
        }
    }
    let keep: Vec<u8> = components
        .iter()
        .map(|c| {
            if c.keep
                && c.ring_count > 0
                && c.sum / c.area >= c.ring_sum / c.ring_count as f64 + contrast
            {
                255
            } else {
                0
            }
        })
        .collect();
    crate::image::label_mask(&np, &labels, &keep)
}

#[pyfunction]
fn watershed_from_seeds<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    core: &Bound<'py, PyAny>,
    groove: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let shape = source.getattr("shape")?;
    if !shape.eq(core.getattr("shape")?)? || !shape.eq(groove.getattr("shape")?)? {
        return Err(PyValueError::new_err("Watershed marker dimensions differ"));
    }
    let markers = np.call_method1("empty", (shape, np.getattr("int32")?))?;
    // Write every marker exactly once. Groove labels take precedence
    // over core labels where masks overlap.
    if let (Ok(a), Ok(b)) = (
        PyBuffer::<u8>::get(&contiguous(&np, core)?),
        PyBuffer::<u8>::get(&contiguous(&np, groove)?),
    ) {
        let out = PyBuffer::<i32>::get(&markers)?;
        let dst = out
            .as_mut_slice(py)
            .ok_or_else(|| PyValueError::new_err("Expected writable markers"))?;
        for ((v, c), g) in dst.iter().zip(pixels(py, &a)?).zip(pixels(py, &b)?) {
            v.set(if g.get() != 0 {
                1
            } else {
                2 * i32::from(c.get() != 0)
            });
        }
    } else {
        markers.call_method1("fill", (0,))?;
        markers.set_item(np.call_method1("greater", (core, 0))?, 2)?;
        markers.set_item(np.call_method1("greater", (groove, 0))?, 1)?;
    }
    let bgr = cv.call_method1("cvtColor", (source, cv.getattr("COLOR_GRAY2BGR")?))?;
    cv.call_method1("watershed", (bgr, &markers))?;
    cv.call_method1("compare", (markers, 2, cv.getattr("CMP_EQ")?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    components::register(m)?;
    solvers::register(m)?;
    seeds::register(m)?;
    boundary::register(m)?;
    m.add_function(wrap_pyfunction!(valley_support, m)?)?;
    m.add_function(wrap_pyfunction!(weak_core, m)?)?;
    m.add_function(wrap_pyfunction!(watershed_from_seeds, m)?)
}
