use super::{contiguous, output, pixels};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

use crate::image::label_mask;

#[pyfunction]
pub(super) fn seeded_components<'py>(
    py: Python<'py>,
    candidate: &Bound<'py, PyAny>,
    seeds: &Bound<'py, PyAny>,
    minimum: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    if !candidate.getattr("shape")?.eq(seeds.getattr("shape")?)? {
        return Err(PyValueError::new_err(
            "Seed dimensions differ from candidate",
        ));
    }
    let components = py
        .import("cv2")?
        .call_method1("connectedComponents", (candidate,))?;
    let count: usize = components.get_item(0)?.extract()?;
    if count <= 1 {
        return Ok(candidate.clone());
    }
    let labels = components.get_item(1)?;
    let label_buf = PyBuffer::<i32>::get(&labels)?;
    let seed_buf = PyBuffer::<u8>::get(&contiguous(&np, seeds)?)?;
    let mut hits = vec![0usize; count];
    for (id, seed) in pixels(py, &label_buf)?.iter().zip(pixels(py, &seed_buf)?) {
        if seed.get() != 0 {
            hits[id.get() as usize] += 1;
        }
    }
    hits[0] = 0;
    let table: Vec<u8> = hits
        .iter()
        .map(|&n| if n >= minimum.max(1) { 255 } else { 0 })
        .collect();
    label_mask(&np, &labels, &table)
}

#[pyfunction]
pub(super) fn thin_components<'py>(
    py: Python<'py>,
    seams: &Bound<'py, PyAny>,
    radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    if radius <= 0. || !np.call_method1("any", (seams,))?.is_truthy()? {
        return output(&np, seams.getattr("shape")?.extract()?);
    }
    let dist = cv.call_method1("distanceTransform", (seams, cv.getattr("DIST_L2")?, 3))?;
    let components = cv.call_method1("connectedComponents", (seams,))?;
    let count: usize = components.get_item(0)?.extract()?;
    if count <= 1 {
        return Ok(seams.clone());
    }
    let labels = components.get_item(1)?;
    let label_buf = PyBuffer::<i32>::get(&labels)?;
    let dist_buf = PyBuffer::<f32>::get(&dist)?;
    let mut keep = vec![255u8; count];
    keep[0] = 0;
    for (id, d) in pixels(py, &label_buf)?.iter().zip(pixels(py, &dist_buf)?) {
        if d.get() > radius as f32 {
            keep[id.get() as usize] = 0;
        }
    }
    label_mask(&np, &labels, &keep)
}

#[derive(Default)]
struct Rim {
    border: bool,
    intensity: u8,
    radius: f32,
}

#[pyfunction]
pub(super) fn rim_seeds<'py>(
    py: Python<'py>,
    seeds: &Bound<'py, PyAny>,
    smoothed: &Bound<'py, PyAny>,
    level: f64,
    probe: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (rows, cols) = seeds.getattr("shape")?.extract::<(usize, usize)>()?;
    if smoothed.getattr("shape")?.extract::<(usize, usize)>()? != (rows, cols) {
        return Err(PyValueError::new_err("Rim and source dimensions differ"));
    }
    let components = cv.call_method1("connectedComponentsWithStats", (seeds,))?;
    let count: usize = components.get_item(0)?.extract()?;
    if count <= 1 {
        return Ok(seeds.clone());
    }
    let labels = components.get_item(1)?;
    let d = 2 * i64::from(probe) + 1;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (d, d)),
    )?;
    let grown = cv.call_method1(
        "dilate",
        (
            labels.call_method1("astype", (np.getattr("float32")?,))?,
            kernel,
        ),
    )?;
    let label_buf = PyBuffer::<i32>::get(&labels)?;
    let ring_buf = PyBuffer::<f32>::get(&grown)?;
    let gray_buf = PyBuffer::<u8>::get(&contiguous(&np, smoothed)?)?;
    let ids = pixels(py, &label_buf)?;
    let gray = pixels(py, &gray_buf)?;
    let mut rims: Vec<Rim> = (0..count).map(|_| Rim::default()).collect();
    let mut found = false;
    for (i, (id, near)) in ids.iter().zip(pixels(py, &ring_buf)?).enumerate() {
        if id.get() == 0 && near.get() > 0. {
            found = true;
            let rim = rims
                .get_mut(near.get() as usize)
                .ok_or_else(|| PyValueError::new_err("Out-of-range rim label"))?;
            rim.intensity = rim.intensity.max(gray[i].get());
        }
    }
    if !found {
        return Ok(seeds.clone());
    }
    // The radius exception is only used for border components without
    // a bright rim. OpenCV already returned their exact bounding boxes.
    let stats = PyBuffer::<i32>::get(&components.get_item(2)?)?;
    for (rim, row) in rims
        .iter_mut()
        .zip(pixels(py, &stats)?.chunks_exact(5))
        .skip(1)
    {
        rim.border = row[0].get() == 0
            || row[1].get() == 0
            || (row[0].get() + row[2].get()) as usize == cols
            || (row[1].get() + row[3].get()) as usize == rows;
    }
    if rims
        .iter()
        .any(|rim| rim.border && (rim.intensity as f64) < level)
    {
        let distances = cv.call_method1("distanceTransform", (seeds, cv.getattr("DIST_L2")?, 3))?;
        let dist_buf = PyBuffer::<f32>::get(&distances)?;
        for (id, dist) in ids.iter().zip(pixels(py, &dist_buf)?) {
            let rim = &mut rims[id.get() as usize];
            if rim.border {
                rim.radius = rim.radius.max(dist.get());
            }
        }
    }
    let mut keep: Vec<u8> = rims
        .iter()
        .map(|r| {
            if r.intensity as f64 >= level || (r.border && r.radius <= 3. * probe as f32) {
                255
            } else {
                0
            }
        })
        .collect();
    keep[0] = 0;
    label_mask(&np, &labels, &keep)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(seeded_components, m)?)?;
    m.add_function(wrap_pyfunction!(thin_components, m)?)?;
    m.add_function(wrap_pyfunction!(rim_seeds, m)?)
}
