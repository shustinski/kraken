use super::Shape;
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};
use std::collections::HashMap;

fn checked_shape(image: &Bound<'_, PyAny>, mask: &Bound<'_, PyAny>) -> PyResult<Shape> {
    let shape = mask.getattr("shape")?.extract::<Shape>()?;
    if shape != image.getattr("shape")?.extract::<Shape>()? {
        return Err(PyValueError::new_err("Mask and source dimensions differ"));
    }
    Ok(shape)
}

#[pyfunction]
fn restore_reference<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    reference: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    checked_shape(reference, mask)?;
    let result = mask.call_method1("copy", ("C",))?;
    let parts = py
        .import("cv2")?
        .call_method1("connectedComponents", (reference,))?;
    let mut counts = vec![(0usize, 0usize); parts.get_item(0)?.extract()?];
    let labels = PyBuffer::<i32>::get(&parts.get_item(1)?)?;
    let ids = labels
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid labels"))?;
    let buf = PyBuffer::<u8>::get(&result)?;
    let pixels = buf
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid mask"))?;
    for (id, pixel) in ids.iter().zip(pixels) {
        let stats = &mut counts[id.get() as usize];
        stats.0 += 1;
        stats.1 += usize::from(pixel.get() > 0);
    }
    for (id, pixel) in ids.iter().zip(pixels) {
        let (area, hits) = counts[id.get() as usize];
        if id.get() > 0 && hits * 10 < area {
            pixel.set(255);
        }
    }
    Ok(result)
}

#[derive(Default)]
struct Bridge {
    first: i32,
    multiple: bool,
    gaps: Vec<usize>,
}

#[pyfunction]
fn directional_bridge<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    gray: &Bound<'py, PyAny>,
    radius: i32,
    required: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = checked_shape(gray, mask)?;
    let result = mask.call_method1("copy", ("C",))?;
    if radius <= 0 || rows == 0 || cols == 0 {
        return Ok(result);
    }
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_RECT")?, (2 * i64::from(radius) + 1, 1)),
    )?;
    let closed = cv.call_method1("morphologyEx", (mask, cv.getattr("MORPH_CLOSE")?, kernel))?;
    let base = PyBuffer::<i32>::get(
        &cv.call_method1("connectedComponents", (mask,))?
            .get_item(1)?,
    )?;
    let groups = PyBuffer::<i32>::get(
        &cv.call_method1("connectedComponents", (closed,))?
            .get_item(1)?,
    )?;
    let source = PyBuffer::<u8>::get(&np.call_method1("ascontiguousarray", (gray,))?)?;
    let target = PyBuffer::<u8>::get(&result)?;
    let base = base
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid labels"))?;
    let ids = groups
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid group labels"))?;
    let source = source
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid grayscale image"))?;
    let pixels = target
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid mask"))?;
    // Only gaps bracketed by original material in the same row qualify.
    // Track the last occupied column of each closed component in that row.
    let mut bridges = HashMap::<i32, Bridge>::new();
    let mut last = HashMap::new();
    for y in 0..rows {
        last.clear();
        for i in y * cols..(y + 1) * cols {
            let group = ids[i].get();
            let id = base[i].get();
            if id == 0 || group == 0 {
                continue;
            }
            let entry = bridges.entry(group).or_default();
            if entry.first == 0 {
                entry.first = id;
            }
            entry.multiple |= entry.first != id;
            if let Some(prev) = last.insert(group, i) {
                for j in prev + 1..i {
                    if ids[j].get() == group && base[j].get() == 0 {
                        entry.gaps.push(j);
                    }
                }
            }
        }
    }
    for bridge in bridges
        .values_mut()
        .filter(|b| b.multiple && !b.gaps.is_empty())
    {
        let mid = bridge.gaps.len() / 2;
        let even = bridge.gaps.len() % 2 == 0;
        let (lower, center, _) = bridge
            .gaps
            .select_nth_unstable_by_key(mid, |&i| source[i].get());
        let high = source[*center].get() as f64;
        let median = if even {
            let low = lower
                .iter()
                .map(|&i| source[i].get())
                .max()
                .unwrap_or_default();
            (low as f64 + high) * 0.5
        } else {
            high
        };
        if median >= required.max(0.) {
            for &i in &bridge.gaps {
                pixels[i].set(255);
            }
        }
    }
    Ok(result)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(directional_bridge, m)?)?;
    m.add_function(wrap_pyfunction!(restore_reference, m)?)
}
