//! Reference statistics for the existing Auto Tune dialog. NumPy reductions
//! keep its float32 and percentile conventions. OpenCV owns k-means and RNG.
use super::topology;
use crate::image::{gray, masks::component_stats};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};
type Array<'py> = Bound<'py, PyAny>;
type Colors<'py> = (Bound<'py, PyList>, Vec<i32>, f64);

fn sample<'py>(np: &Bound<'py, PyModule>, pixels: Array<'py>) -> PyResult<Array<'py>> {
    let n = pixels.len()?;
    let values = if n > 4096 {
        let indices = np
            .call_method1("linspace", (0, n - 1, 4096))?
            .call_method1("astype", (np.getattr("int64")?,))?;
        pixels.get_item(indices)?
    } else {
        pixels
    };
    values.call_method1("astype", (np.getattr("float32")?,))
}

fn colors<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    inside: &Array<'py>,
    outside: &Array<'py>,
) -> PyResult<Colors<'py>> {
    let selected = PyList::empty(py);
    if image.getattr("ndim")?.extract::<usize>()? != 3 {
        return Ok((selected, vec![], 0.));
    }
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let code = if image.getattr("shape")?.get_item(2)?.extract::<usize>()? == 4 {
        "COLOR_BGRA2RGB"
    } else {
        "COLOR_BGR2RGB"
    };
    let rgb = cv.call_method1("cvtColor", (image, cv.getattr(code)?))?;
    let fg = sample(&np, rgb.get_item(inside)?)?;
    let mut back = rgb.get_item(outside)?;
    if back.is_empty()? {
        back = rgb.call_method1("reshape", (-1, 3))?;
    }
    let bg = sample(&np, back)?;
    let mean = np.call_method1("mean", (&fg, 0))?;
    let diff = np.call_method1("subtract", (&mean, np.call_method1("mean", (bg, 0))?))?;
    let distance = np
        .getattr("linalg")?
        .call_method1("norm", (diff,))?
        .extract::<f64>()?;
    let std = np
        .call_method1("mean", (np.call_method1("std", (&fg, 0))?,))?
        .extract::<f64>()?;
    let k = if std < 10. || fg.len()? < 32 {
        1
    } else if std < 22. {
        2
    } else {
        3
    };
    let (centers, mut order) = if k == 1 {
        (mean.call_method1("reshape", (1, 3))?, vec![0usize])
    } else {
        let criteria = cv.getattr("TERM_CRITERIA_EPS")?.extract::<i32>()?
            + cv.getattr("TERM_CRITERIA_MAX_ITER")?.extract::<i32>()?;
        let groups = cv.call_method1(
            "kmeans",
            (
                &fg,
                k,
                py.None(),
                (criteria, 12, 1.),
                4,
                cv.getattr("KMEANS_PP_CENTERS")?,
            ),
        )?;
        let labels = groups.get_item(1)?.call_method1("reshape", (-1,))?;
        let counts = np.call_method1("bincount", (labels,))?;
        let mut order = np
            .call_method1("argsort", (counts,))?
            .call_method0("tolist")?
            .extract::<Vec<usize>>()?;
        order.reverse();
        (groups.get_item(2)?, order)
    };
    let centers = np
        .call_method1("round", (centers,))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method0("tolist")?
        .extract::<Vec<[u8; 3]>>()?;
    for index in order.drain(..) {
        let item = PyDict::new(py);
        item.set_item("rgb", PyList::new(py, centers[index])?)?;
        item.set_item("enabled", true)?;
        selected.append(item)?;
    }
    let pixels = pyo3::buffer::PyBuffer::<f32>::get(&fg)?;
    let values = pixels
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid RGB samples"))?;
    let mut distances = Vec::with_capacity(fg.len()?);
    for pixel in values.chunks_exact(3) {
        let min = centers
            .iter()
            .map(|color| {
                pixel
                    .iter()
                    .zip(color)
                    .map(|(x, y)| (x.get() - *y as f32).powi(2))
                    .sum::<f32>()
            })
            .fold(f32::INFINITY, f32::min);
        distances.push(min.sqrt() as f64);
    }
    let delta = np
        .call_method1("percentile", (distances, 75))?
        .extract::<f64>()?
        .round_ties_even()
        .clamp(8., 48.) as i32;
    Ok((selected, vec![delta, delta + 8, delta + 16], distance))
}

#[pyfunction]
fn reference_stats<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    mask: &Array<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let np = py.import("numpy")?;
    let mono = gray(&py.import("cv2")?, image)?;
    let inside = np.call_method1("greater", (mask, 0))?;
    let outside = np.call_method1("equal", (mask, 0))?;
    let fg = mono.get_item(&inside)?;
    let mut bg = mono.get_item(&outside)?;
    if fg.is_empty()? {
        return Err(PyValueError::new_err("Reference mask is empty."));
    }
    if bg.is_empty()? {
        bg = mono.call_method1("reshape", (-1,))?;
    }
    let a = fg.call_method0("mean")?.extract::<f64>()?;
    let b = bg.call_method0("mean")?.extract::<f64>()?;
    let percentiles = |x: &Array<'py>| {
        np.call_method1("percentile", (x, vec![25, 35, 65, 75]))?
            .call_method0("tolist")?
            .extract::<[f64; 4]>()
    };
    let f = percentiles(&fg)?;
    let g = percentiles(&bg)?;
    let mut levels: Vec<u8> = [
        (a + b) * 0.5,
        f[1],
        f[2],
        g[1],
        g[2],
        (f[0] + g[3]) * 0.5,
        (f[3] + g[0]) * 0.5,
    ]
    .into_iter()
    .map(|v| v.round_ties_even() as u8)
    .collect();
    levels.sort_unstable();
    levels.dedup();
    if levels.len() > 3 {
        let last = levels.len() - 1;
        levels = vec![levels[0], levels[last / 2], levels[last]];
    }
    let (count, areas, perimeters) = component_stats(py, mask)?;
    let (_, holes) = topology(py, mask)?;
    let (palette, deltas, distance) = colors(py, image, &inside, &outside)?;
    let result = PyDict::new(py);
    result.set_item("object_is_brighter", a >= b)?;
    result.set_item("threshold_values", PyList::new(py, levels)?)?;
    result.set_item("component_count", count)?;
    result.set_item("component_areas", areas)?;
    result.set_item("component_perimeters", perimeters)?;
    result.set_item("has_holes", holes > 0)?;
    result.set_item("selected_colors", palette)?;
    result.set_item("color_deltas", deltas)?;
    result.set_item("color_distance", distance)?;
    Ok(result)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reference_stats, m)?)
}
