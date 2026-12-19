// BSR hierarchy adaptation derived from contours2ucm.m and ucm_mean_pb.cpp,
// Pablo Arbelaez and contributors (2009-2010), AGPL-3.0-or-later.
// See plugins/contour/THIRD_PARTY_NOTICES.md.
use super::{array, data};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice};
#[pyfunction]
pub fn bsr_normalize<'py>(
    py: Python<'py>,
    values: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let exponent = values
        .call_method1("__rmul__", (11.1189,))?
        .call_method1("__radd__", (-2.7487,))?
        .call_method0("__neg__")?;
    let calibrated = np
        .getattr("exp")?
        .call1((exponent,))?
        .call_method1("__radd__", (1.,))?
        .call_method1("__rtruediv__", (1.,))?;
    let calibrated = calibrated
        .call_method1("__sub__", (0.0602,))?
        .call_method1("__truediv__", (1. - 0.0602,))?;
    np.getattr("clip")?
        .call1((calibrated, 0., 1.))?
        .call_method1("astype", ("float32",))
}
#[pyfunction]
pub fn bsr_tangent_bins<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    bins: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    let labels = data::<i32>(py, &labels, "int32")?;
    let mut boundary = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x + 1 < w && labels[i] != labels[i + 1] {
                boundary[i] = 1.;
                boundary[i + 1] = 1.;
            }
            if y + 1 < h && labels[i] != labels[i + w] {
                boundary[i] = 1.;
                boundary[i + w] = 1.;
            }
        }
    }
    let cv = py.import("cv2")?;
    let smooth = cv.getattr("GaussianBlur")?.call1((
        array(py, &boundary, vec![h, w], "float32")?,
        (0, 0),
        1.,
    ))?;
    let gradient_x = cv
        .getattr("Sobel")?
        .call1((&smooth, cv.getattr("CV_32F")?, 1, 0))?;
    let gradient_y = cv
        .getattr("Sobel")?
        .call1((&smooth, cv.getattr("CV_32F")?, 0, 1))?;
    let xx = cv.getattr("GaussianBlur")?.call1((
        gradient_x.call_method1("__mul__", (&gradient_x,))?,
        (0, 0),
        1.,
    ))?;
    let xy = cv.getattr("GaussianBlur")?.call1((
        gradient_x.call_method1("__mul__", (&gradient_y,))?,
        (0, 0),
        1.,
    ))?;
    let yy = cv.getattr("GaussianBlur")?.call1((
        gradient_y.call_method1("__mul__", (&gradient_y,))?,
        (0, 0),
        1.,
    ))?;
    let np = py.import("numpy")?;
    let normal = np
        .getattr("arctan2")?
        .call1((
            xy.call_method1("__rmul__", (2.,))?,
            xx.call_method1("__sub__", (yy,))?,
        ))?
        .call_method1("__rmul__", (0.5,))?;
    let tangent = np.getattr("mod")?.call1((
        normal.call_method1("__add__", (0.5 * std::f64::consts::PI,))?,
        std::f64::consts::PI,
    ))?;
    let mut best = vec![f32::NEG_INFINITY; h * w];
    let mut best_bin = vec![0i32; h * w];
    for bin in 0..bins {
        let center = std::f64::consts::PI * bin as f64 / bins as f64;
        let score = np.getattr("cos")?.call1((tangent
            .call_method1("__sub__", (center,))?
            .call_method1("__rmul__", (2.,))?,))?;
        let score = data::<f32>(py, &score, "float32")?;
        for i in 0..best.len() {
            if score[i] > best[i] {
                best[i] = score[i];
                best_bin[i] = bin as i32;
            }
        }
    }
    array(py, &best_bin, vec![h, w], "int32")
}
#[derive(Clone)]
struct Record {
    a: i64,
    b: i64,
    strength: f64,
    first: i64,
    second: i64,
}
#[pyfunction]
pub fn bsr_boundary_records<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    channels: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let (bins, h, w): (usize, usize, usize) = channels.getattr("shape")?.extract()?;
    let label_shape: (usize, usize) = labels.getattr("shape")?.extract()?;
    if label_shape != (h, w) {
        return Err(PyValueError::new_err(
            "oriented_channels must have shape (orientation, height, width)",
        ));
    }
    let tangent = data::<i32>(
        py,
        &bsr_tangent_bins(py, labels.clone(), bins as i64)?,
        "int32",
    )?;
    let labels = data::<i32>(py, &labels, "int32")?;
    let channels = data::<f32>(py, &channels, "float32")?;
    let mut records = vec![];
    for direction in 0..2 {
        let height = if direction == 0 {
            h
        } else {
            h.saturating_sub(1)
        };
        let width = if direction == 0 {
            w.saturating_sub(1)
        } else {
            w
        };
        for y in 0..height {
            for x in 0..width {
                let i = y * w + x;
                let j = if direction == 0 { i + 1 } else { i + w };
                let (a, b) = (labels[i], labels[j]);
                if a <= 0 || b <= 0 || a == b {
                    continue;
                }
                let channel = tangent[i] as usize;
                if channel >= bins {
                    return Err(PyValueError::new_err("No orientation channels supplied"));
                }
                let (a_strength, b_strength) =
                    (channels[channel * h * w + i], channels[channel * h * w + j]);
                let strength = if a_strength.is_nan() || b_strength.is_nan() {
                    f32::NAN
                } else {
                    a_strength.max(b_strength)
                };
                records.push(Record {
                    a: a.min(b) as i64,
                    b: a.max(b) as i64,
                    strength: strength as f64,
                    first: i as i64,
                    second: j as i64,
                });
            }
        }
    }
    if records.is_empty() {
        return Ok((
            array(py, &[] as &[i64], vec![0, 2], "int64")?,
            array(py, &[] as &[f64], vec![0], "float64")?,
            PyList::empty(py),
        ));
    }
    records.sort_by_key(|r| (r.a, r.b));
    let mut starts = vec![0i64];
    for i in 1..records.len() {
        if (records[i].a, records[i].b) != (records[i - 1].a, records[i - 1].b) {
            starts.push(i as i64);
        }
    }
    let unique: Vec<i64> = starts
        .iter()
        .flat_map(|i| [records[*i as usize].a, records[*i as usize].b])
        .collect();
    let strengths: Vec<f64> = records.iter().map(|r| r.strength).collect();
    let totals = py
        .import("numpy")?
        .getattr("add")?
        .getattr("reduceat")?
        .call1((
            array(py, &strengths, vec![strengths.len()], "float64")?,
            array(py, &starts, vec![starts.len()], "int64")?,
        ))?;
    let totals = data::<f64>(py, &totals, "float64")?;
    let pixels: Vec<i64> = records.iter().flat_map(|r| [r.first, r.second]).collect();
    let pixels = array(py, &pixels, vec![records.len(), 2], "int64")?;
    let groups = PyList::empty(py);
    let mut stats = vec![];
    for i in 0..starts.len() {
        let start = starts[i] as usize;
        let end = if i + 1 < starts.len() {
            starts[i + 1] as usize
        } else {
            records.len()
        };
        stats.extend([totals[i], (end - start) as f64]);
        groups.append(
            pixels
                .get_item(PySlice::new(py, start as isize, end as isize, 1))?
                .call_method1("reshape", (-1,))?,
        )?;
    }
    Ok((
        array(py, &unique, vec![starts.len(), 2], "int64")?,
        array(py, &stats, vec![starts.len(), 2], "float64")?,
        groups,
    ))
}

#[pyfunction]
pub fn bsr_paint_levels<'py>(
    py: Python<'py>,
    shape: Vec<usize>,
    levels: Bound<'py, PyAny>,
    pixel_groups: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let size = shape
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or_else(|| PyValueError::new_err("UCM dimensions exceed addressable memory"))?;
    let levels = data::<f32>(py, &levels, "float32")?;
    let groups: Vec<Bound<'py, PyAny>> = pixel_groups.try_iter()?.collect::<PyResult<_>>()?;
    if levels.len() != groups.len() {
        return Err(PyValueError::new_err(
            "Boundary levels and pixel groups have different lengths",
        ));
    }
    let mut values = vec![0f32; size];
    for (level, group) in levels.iter().zip(groups) {
        let pixels = data::<i64>(py, &group, "int64")?;
        for index in pixels {
            if index < 0 || index as usize >= size {
                return Err(PyValueError::new_err(
                    "Boundary pixel index outside the image",
                ));
            }
            let current = &mut values[index as usize];
            *current = if current.is_nan() || level.is_nan() {
                f32::NAN
            } else {
                current.max(*level)
            };
        }
    }
    array(py, &values, shape, "float32")
}

#[pyfunction]
pub fn bsr_build<'py>(
    labels: &Bound<'py, PyAny>,
    channels: &Bound<'py, PyAny>,
) -> PyResult<super::AgglomeratedBoundaries<'py>> {
    let py = labels.py();
    let np = py.import("numpy")?;
    let kw = pyo3::types::PyDict::new(py);
    kw.set_item("dtype", "int32")?;
    let labels = np.call_method("asarray", (labels,), Some(&kw))?;
    kw.set_item("dtype", "float32")?;
    let channels = np.call_method("asarray", (channels,), Some(&kw))?;
    let shape: Vec<usize> = labels.getattr("shape")?.extract()?;
    let channel_shape: Vec<usize> = channels.getattr("shape")?.extract()?;
    if channel_shape.len() != 3 || channel_shape[1..] != shape {
        return Err(PyValueError::new_err(
            "oriented_channels must have shape (orientation, height, width)",
        ));
    }
    let (pairs, stats, groups) = bsr_boundary_records(py, labels.clone(), channels)?;
    if pairs.getattr("size")?.extract::<usize>()? == 0 {
        return Ok((
            array(py, &vec![0f32; shape.iter().product()], shape, "float32")?,
            vec![],
        ));
    }
    let values = data::<i32>(py, &labels, "int32")?;
    let maximum = values.iter().copied().max().unwrap_or(0);
    let mut areas = vec![0i64; maximum.max(0) as usize + 1];
    for value in values {
        if value < 0 {
            return Err(PyValueError::new_err(
                "'list' argument must have no negative elements",
            ));
        }
        areas[value as usize] += 1;
    }
    let areas = array(py, &areas, vec![areas.len()], "int64")?;
    let (levels, mut hierarchy) = super::bsr_agglomerate(py, pairs, stats, areas)?;
    let levels = bsr_normalize(py, levels)?;
    let ucm = bsr_paint_levels(py, shape, levels, groups.into_any())?;
    let saliencies: Vec<f64> = hierarchy.iter().map(|item| item.3).collect();
    let normalized = bsr_normalize(
        py,
        array(py, &saliencies, vec![saliencies.len()], "float64")?,
    )?;
    let normalized = data::<f64>(py, &normalized, "float64")?;
    for (item, value) in hierarchy.iter_mut().zip(normalized) {
        item.3 = value;
    }
    Ok((ucm, hierarchy))
}
