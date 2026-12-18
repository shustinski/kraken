use super::*;
use pyo3::types::{PyDict, PySlice};

#[pyfunction]
pub fn bands_unit(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let (low, high) = if values.getattr("size")?.extract::<usize>()? > 0 {
        let pair = np.getattr("percentile")?.call1((values, (5., 95.)))?;
        (
            pair.get_item(0)?.extract::<f64>()?,
            pair.get_item(1)?.extract::<f64>()?,
        )
    } else {
        (0., 1.)
    };
    let span = high - low;
    let result = if span <= 1e-6 {
        np.getattr("zeros")?
            .call1((values.getattr("shape")?, np.getattr("float32")?))?
    } else {
        np.getattr("clip")?
            .call1((
                values
                    .call_method1("__sub__", (low,))?
                    .call_method1("__truediv__", (span,))?,
                0.,
                1.,
            ))?
            .call_method1("astype", (np.getattr("float32")?,))?
    };
    Ok(result.unbind())
}
#[pyfunction]
pub fn bands_pack(py: Python<'_>, evidence: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let mut arrays = Vec::new();
    for name in [
        "intensity",
        "magnitude",
        "ridge_confidence",
        "rim_response",
        "persistent_edge",
        "coherence",
        "gradient_x",
        "gradient_y",
    ] {
        let value = evidence.getattr(name)?;
        arrays.push(if name == "intensity" {
            value.call_method1("astype", (np.getattr("float32")?,))?
        } else {
            value
        });
    }
    Ok(np.getattr("stack")?.call1((arrays, -1))?.unbind())
}
#[pyfunction]
pub fn bands_remap(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    rows: &Bound<'_, PyAny>,
    cols: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let shape = values.getattr("shape")?.extract::<Vec<usize>>()?;
    let (height, width) = (shape[0], shape[1]);
    let channels = if shape.len() == 2 { 1 } else { shape[2] };
    let rows = floats(py, rows)?;
    let cols = floats(py, cols)?;
    let samples = if rows.len() == cols.len() {
        rows.len()
    } else if rows.len() == 1 {
        cols.len()
    } else if cols.len() == 1 {
        rows.len()
    } else {
        return Err(PyValueError::new_err(
            "row and column coordinates cannot be broadcast",
        ));
    };
    if samples > 0 && (height == 0 || width == 0) {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "cannot sample an empty image",
        ));
    }
    let np = py.import("numpy")?;
    let dtype = np
        .getattr("result_type")?
        .call1((values, np.getattr("float32")?))?;
    let wide = dtype.getattr("itemsize")?.extract::<usize>()? > 4;
    let mut result = Vec::with_capacity(samples * channels);
    if wide {
        let source = buffer::<f64>(py, values, "float64")?;
        let source = source.as_slice(py).unwrap();
        for index in 0..samples {
            let row = rows[if rows.len() == 1 { 0 } else { index }];
            let col = cols[if cols.len() == 1 { 0 } else { index }];
            let row = row.clamp(0., (height - 1) as f32);
            let col = col.clamp(0., (width - 1) as f32);
            let r0 = row.floor() as usize;
            let c0 = col.floor() as usize;
            let r1 = (r0 + 1).min(height - 1);
            let c1 = (c0 + 1).min(width - 1);
            let wr = row - r0 as f32;
            let wc = col - c0 as f32;
            for c in 0..channels {
                let at = |r: usize, col: usize| source[(r * width + col) * channels + c].get();
                let top = at(r0, c0) * (1_f32 - wc) as f64 + at(r0, c1) * wc as f64;
                let bottom = at(r1, c0) * (1_f32 - wc) as f64 + at(r1, c1) * wc as f64;
                result.push((top * (1_f32 - wr) as f64 + bottom * wr as f64) as f32);
            }
        }
    } else {
        let source = buffer::<f32>(py, values, "float32")?;
        let source = source.as_slice(py).unwrap();
        for index in 0..samples {
            let row = rows[if rows.len() == 1 { 0 } else { index }];
            let col = cols[if cols.len() == 1 { 0 } else { index }];
            let row = row.clamp(0., (height - 1) as f32);
            let col = col.clamp(0., (width - 1) as f32);
            let r0 = row.floor() as usize;
            let c0 = col.floor() as usize;
            let r1 = (r0 + 1).min(height - 1);
            let c1 = (c0 + 1).min(width - 1);
            let wr = row - r0 as f32;
            let wc = col - c0 as f32;
            for c in 0..channels {
                let at = |r: usize, col: usize| source[(r * width + col) * channels + c].get();
                let top = at(r0, c0) * (1. - wc) + at(r0, c1) * wc;
                let bottom = at(r1, c0) * (1. - wc) + at(r1, c1) * wc;
                result.push(top * (1. - wr) + bottom * wr);
            }
        }
    }
    Ok(output(
        py,
        &result,
        if shape.len() == 2 {
            vec![samples]
        } else {
            vec![samples, channels]
        },
        "float32",
    )?
    .unbind())
}
#[pyfunction]
pub fn bands_sample(
    py: Python<'_>,
    evidence: &Bound<'_, PyAny>,
    row: f64,
    col: f64,
    tx: f64,
    ty: f64,
    half: f64,
    packed: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let norm = np
        .getattr("hypot")?
        .call1((tx, ty))?
        .extract::<f64>()?
        .max(1e-6);
    let tx = tx / norm;
    let ty = ty / norm;
    let nx = -ty;
    let ny = tx;
    let offsets = np
        .getattr("linspace")?
        .call1((-half, half, 37))?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let source = if packed.is_none() {
        bands_pack(py, evidence)?.into_bound(py)
    } else {
        packed.clone()
    };
    let mut lines = Vec::new();
    for along in [-4., -2., 0., 2., 4.] {
        let xs = offsets
            .call_method1("__mul__", (nx,))?
            .call_method1("__radd__", (col + along * tx,))?;
        let ys = offsets
            .call_method1("__mul__", (ny,))?
            .call_method1("__radd__", (row + along * ty,))?;
        lines.push(bands_remap(py, &source, &ys, &xs)?.into_bound(py));
    }
    let median = np
        .getattr("median")?
        .call1((np.getattr("stack")?.call1((lines, 0))?, 0))?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let all = PySlice::full(py);
    let gx = median.get_item((&all, 6))?;
    let gy = median.get_item((&all, 7))?;
    let crossing = np
        .getattr("abs")?
        .call1((gx
            .call_method1("__mul__", (tx,))?
            .call_method1("__add__", (gy.call_method1("__mul__", (ty,))?,))?,))?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("offsets", offsets)?;
    for (name, column) in [
        ("intensity", 0),
        ("magnitude", 1),
        ("ridge", 2),
        ("rim", 3),
        ("boundary", 4),
        ("coherence", 5),
    ] {
        kwargs.set_item(name, median.get_item((&all, column))?)?;
    }
    kwargs.set_item("crossing", crossing)?;
    for (name, value) in [
        ("origin_row", row),
        ("origin_col", col),
        ("tangent_x", tx),
        ("tangent_y", ty),
        ("normal_x", nx),
        ("normal_y", ny),
    ] {
        kwargs.set_item(name, value)?;
    }
    Ok(py
        .import("contour.vision.metal_recovery.conductor_bands")?
        .getattr("TransverseProfile")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bands_score(py: Python<'_>, profile: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let boundary = bands_unit(py, &profile.getattr("boundary")?)?.into_bound(py);
    let rim = bands_unit(py, &profile.getattr("rim")?)?.into_bound(py);
    let mag = bands_unit(py, &profile.getattr("magnitude")?)?.into_bound(py);
    let score = boundary
        .call_method1("__mul__", (0.45,))?
        .call_method1("__add__", (rim.call_method1("__mul__", (0.35,))?,))?
        .call_method1("__add__", (mag.call_method1("__mul__", (0.20,))?,))?;
    let factor = profile
        .getattr("coherence")?
        .call_method1("__rmul__", (0.5,))?
        .call_method1("__radd__", (0.5,))?;
    Ok(score
        .call_method1("__mul__", (factor,))?
        .call_method1("astype", (py.import("numpy")?.getattr("float32")?,))?
        .unbind())
}
#[pyfunction]
pub fn bands_score_peaks(py: Python<'_>, score: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let values = buffer::<f64>(py, score, "float64")?;
    let values = values.as_slice(py).unwrap();
    if values.len() < 3 {
        return Ok(vec![]);
    }
    let np = py.import("numpy")?;
    let threshold = (np.getattr("median")?.call1((score,))?.extract::<f64>()?
        + 0.55 * np.getattr("std")?.call1((score,))?.extract::<f64>()?)
    .max(0.28);
    Ok((1..values.len() - 1)
        .filter(|&i| {
            values[i].get() >= values[i - 1].get()
                && values[i].get() >= values[i + 1].get()
                && values[i].get() >= threshold
        })
        .collect())
}
#[pyfunction]
pub fn bands_outer_peak(
    py: Python<'_>,
    score: &Bound<'_, PyAny>,
    start: usize,
    end: usize,
    left: bool,
) -> PyResult<Option<(usize, f64)>> {
    if end.saturating_sub(start) < 3 {
        return Ok(None);
    }
    let window = score.get_item(PySlice::new(py, start as isize, end as isize, 1))?;
    let values = buffer::<f64>(py, &window, "float64")?;
    let values = values.as_slice(py).unwrap();
    let np = py.import("numpy")?;
    let threshold = (np.getattr("median")?.call1((&window,))?.extract::<f64>()?
        + 0.45 * np.getattr("std")?.call1((&window,))?.extract::<f64>()?)
    .max(0.28);
    let peaks = (1..values.len().saturating_sub(1))
        .filter(|&i| {
            values[i].get() >= values[i - 1].get()
                && values[i].get() >= values[i + 1].get()
                && values[i].get() >= threshold
        })
        .collect::<Vec<_>>();
    Ok(if peaks.is_empty() {
        None
    } else {
        let i = if left {
            peaks[0]
        } else {
            peaks[peaks.len() - 1]
        };
        Some((start + i, values[i].get()))
    })
}
#[pyfunction]
pub fn bands_separator(
    py: Python<'_>,
    profile: &Bound<'_, PyAny>,
    left: f64,
    right: f64,
    score: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if right - left <= 2.5 {
        return Ok(false);
    }
    let offsets = floats(py, &profile.getattr("offsets")?)?;
    let intensity = floats(py, &profile.getattr("intensity")?)?;
    let ridge = floats(py, &profile.getattr("ridge")?)?;
    let inner = offsets
        .iter()
        .map(|&v| v > (left + 1.) as f32 && v < (right - 1.) as f32)
        .collect::<Vec<_>>();
    if inner.iter().filter(|&&v| v).count() < 3 {
        return Ok(false);
    }
    let ridge_peak = statistic(py, "max", &ridge)?.max(1e-3);
    let high = inner
        .iter()
        .zip(&ridge)
        .map(|(&on, &v)| on && v >= (0.28 * ridge_peak) as f32)
        .collect::<Vec<_>>();
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    for i in 0..high.len() {
        if high[i] && (i == 0 || !high[i - 1]) {
            starts.push(i);
        }
        if high[i] && (i + 1 == high.len() || !high[i + 1]) {
            ends.push(i + 1);
        }
    }
    let score = if score.is_none() {
        bands_score(py, profile)?.into_bound(py)
    } else {
        score.clone()
    };
    let score = floats(py, &score)?;
    let unit = floats(
        py,
        &bands_unit(py, &profile.getattr("ridge")?)?.into_bound(py),
    )?;
    let wall = score
        .iter()
        .zip(unit)
        .map(|(&s, r)| s * (1_f32 - r))
        .collect::<Vec<_>>();
    if starts.len() >= 2 {
        for i in 0..starts.len() - 1 {
            let start = starts[i];
            let end = ends[i];
            let next = starts[i + 1];
            let width = next - end;
            if width < 4 {
                continue;
            }
            let trim = (width / 3).max(1);
            let lo = end + trim;
            let hi = next - trim;
            if hi - lo < 2 {
                continue;
            }
            if statistic(py, "max", &wall[lo..hi])? < 0.28 {
                continue;
            }
            let gap = statistic(py, "min", &intensity[lo..hi])?;
            let std = statistic(py, "std", &intensity[lo..hi])?.max(4.);
            if (0.5 * (intensity[start] as f64 + intensity[next.min(intensity.len() - 1)] as f64)
                - gap)
                >= 0.35 * std + 8.
            {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if right - left <= 8.5 {
        return Ok(false);
    }
    let walls = wall
        .iter()
        .zip(&inner)
        .filter_map(|(&w, &on)| if on { Some(w) } else { None })
        .collect::<Vec<_>>();
    if statistic(py, "max", &walls)? < 0.28 {
        return Ok(false);
    }
    let nearest = |target: f64| {
        let mut best = 0;
        let mut distance = f32::INFINITY;
        for (i, &v) in offsets.iter().enumerate() {
            let d = (v - target as f32).abs();
            if d < distance {
                distance = d;
                best = i;
            }
        }
        best
    };
    let flank = 0.5 * (intensity[nearest(left)] as f64 + intensity[nearest(right)] as f64);
    let selected = intensity
        .iter()
        .zip(inner)
        .filter_map(|(&v, on)| if on { Some(v) } else { None })
        .collect::<Vec<_>>();
    let gap = statistic(py, "min", &selected)?;
    let std = statistic(py, "std", &selected)?.max(4.);
    Ok(flank - gap >= 0.35 * std + 8.)
}
#[pyfunction]
pub fn bands_confidence(
    py: Python<'_>,
    profile: &Bound<'_, PyAny>,
    pair: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let offsets = floats(py, &profile.getattr("offsets")?)?;
    let left = scalar(pair, "left_offset")?;
    let right = scalar(pair, "right_offset")?;
    let mut indices = offsets
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            if v >= left as f32 && v <= right as f32 {
                Some(i)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if indices.len() < 2 {
        indices = (0..offsets.len()).collect();
    }
    let intensity = floats(py, &profile.getattr("intensity")?)?;
    let ridge = floats(py, &profile.getattr("ridge")?)?;
    let coherence = floats(py, &profile.getattr("coherence")?)?;
    let selected = indices.iter().map(|&i| intensity[i]).collect::<Vec<_>>();
    let ridge_peak = statistic(py, "max", &ridge)?.max(1e-3);
    let selected_ridge = indices.iter().map(|&i| ridge[i]).collect::<Vec<_>>();
    let selected_coherence = indices.iter().map(|&i| coherence[i]).collect::<Vec<_>>();
    let consistency = (1_f32
        - statistic(py, "std", &selected)? as f32
            / statistic(py, "mean", &selected)?.max(8.) as f32)
        .clamp(0., 1.) as f64;
    let support =
        (statistic(py, "max", &selected_ridge)? as f32 / ridge_peak as f32).clamp(0., 1.) as f64;
    let kwargs = PyDict::new(py);
    for name in [
        "left_offset",
        "right_offset",
        "left_score",
        "right_score",
        "width",
        "confidence",
    ] {
        kwargs.set_item(name, pair.getattr(name)?)?;
    }
    kwargs.set_item("boundary_pair_confidence", pair.getattr("confidence")?)?;
    kwargs.set_item("interior_consistency", consistency)?;
    kwargs.set_item("ridge_support", support)?;
    kwargs.set_item(
        "orientation_coherence",
        statistic(py, "mean", &selected_coherence)?,
    )?;
    kwargs.set_item("longitudinal_persistence", 1.)?;
    kwargs.set_item(
        "separator_absence",
        if bands_separator(py, profile, left, right, &py.None().into_bound(py))? {
            0.
        } else {
            1.
        },
    )?;
    Ok(py
        .import("contour.vision.metal_recovery.conductor_bands")?
        .getattr("BoundaryPair")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bands_detect(py: Python<'_>, profile: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let score = bands_score(py, profile)?.into_bound(py);
    let values = floats(py, &score)?;
    let offsets = floats(py, &profile.getattr("offsets")?)?;
    let center = offsets.len() / 2;
    let peaks = bands_score_peaks(py, &score)?;
    let mut left = peaks
        .iter()
        .copied()
        .filter(|&i| i < center)
        .collect::<Vec<_>>();
    let mut right = peaks
        .into_iter()
        .filter(|&i| i > center)
        .collect::<Vec<_>>();
    if left.is_empty() || right.is_empty() {
        let a = bands_outer_peak(py, &score, 0, center, true)?;
        let b = bands_outer_peak(py, &score, center + 1, values.len(), false)?;
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(py.None());
        };
        left = vec![a.0];
        right = vec![b.0];
    }
    let mut ranked = left
        .iter()
        .flat_map(|&l| right.iter().map(move |&r| (l, r)))
        .collect::<Vec<_>>();
    ranked.sort_by(|&(a, b), &(c, d)| {
        (offsets[d] - offsets[c]).total_cmp(&(offsets[b] - offsets[a]))
    });
    let mut chosen = None;
    for (l, r) in ranked {
        let a = offsets[l] as f64;
        let b = offsets[r] as f64;
        if b - a < 2.5 || bands_separator(py, profile, a, b, &score)? {
            continue;
        }
        chosen = Some((l, r));
        break;
    }
    let (l, r) = if let Some(pair) = chosen {
        pair
    } else {
        let l = left[0];
        let r = right[right.len() - 1];
        if ((offsets[r] - offsets[l]) as f64) < 2.5 {
            return Ok(py.None());
        }
        (l, r)
    };
    let a = values[l] as f64;
    let b = values[r] as f64;
    if a.min(b) < 0.28 {
        return Ok(py.None());
    }
    let kwargs = PyDict::new(py);
    for (name, value) in [
        ("left_offset", offsets[l] as f64),
        ("right_offset", offsets[r] as f64),
        ("left_score", a),
        ("right_score", b),
        ("width", (offsets[r] - offsets[l]) as f64),
        ("confidence", (0.5 * (a + b)).clamp(0., 1.)),
    ] {
        kwargs.set_item(name, value)?;
    }
    let pair = py
        .import("contour.vision.metal_recovery.conductor_bands")?
        .getattr("BoundaryPair")?
        .call((), Some(&kwargs))?;
    bands_confidence(py, profile, &pair)
}
#[pyfunction]
pub fn bands_tangent(
    py: Python<'_>,
    evidence: &Bound<'_, PyAny>,
    row: f64,
    col: f64,
) -> PyResult<(f64, f64)> {
    let orientation = evidence.getattr("structure_orientation")?;
    let (h, w) = orientation.getattr("shape")?.extract::<(i64, i64)>()?;
    let y = (row.round_ties_even() as i64).clamp(0, h - 1);
    let x = (col.round_ties_even() as i64).clamp(0, w - 1);
    let along = orientation.get_item((y, x))?.extract::<f64>()? + 0.5 * std::f64::consts::PI;
    let np = py.import("numpy")?;
    Ok((
        np.getattr("cos")?.call1((along,))?.extract()?,
        np.getattr("sin")?.call1((along,))?.extract()?,
    ))
}
#[pyfunction]
pub fn bands_infer(
    py: Python<'_>,
    evidence: &Bound<'_, PyAny>,
    row: f64,
    col: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (tx, ty) = bands_tangent(py, evidence, row, col)?;
    let profile = bands_sample(
        py,
        evidence,
        row,
        col,
        tx,
        ty,
        18.,
        &py.None().into_bound(py),
    )?
    .into_bound(py);
    let pair = bands_detect(py, &profile)?;
    Ok((profile.unbind(), pair))
}
#[pyfunction]
pub fn bands_acute(first: f64, second: f64) -> f64 {
    let pi = std::f64::consts::PI;
    ((first - second + 0.5 * pi).rem_euclid(pi) - 0.5 * pi).abs()
}
#[pyfunction]
pub fn bands_same(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    pair_a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    pair_b: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let np = py.import("numpy")?;
    let angle = |p: &Bound<'_, PyAny>| -> PyResult<f64> {
        np.getattr("arctan2")?
            .call1((scalar(p, "tangent_y")?, scalar(p, "tangent_x")?))?
            .extract()
    };
    if bands_acute(angle(a)?, angle(b)?) > 25_f64.to_radians() {
        return Ok(false);
    }
    let dx = scalar(b, "origin_col")? - scalar(a, "origin_col")?;
    let dy = scalar(b, "origin_row")? - scalar(a, "origin_row")?;
    let mut across = dx * scalar(a, "normal_x")? + dy * scalar(a, "normal_y")?;
    let mut along = dx * scalar(a, "tangent_x")? + dy * scalar(a, "tangent_y")?;
    let spatial = np.getattr("hypot")?.call1((dx, dy))?.extract::<f64>()?;
    if spatial >= 2. && across.abs() < 1.2 && along.abs() >= 2. {
        std::mem::swap(&mut across, &mut along);
    }
    if along.abs() > 12. || across.abs() < 1. {
        return Ok(false);
    }
    let mut limit = 14.;
    if !pair_a.is_none() {
        limit = (scalar(pair_a, "width")? * 0.95).max(10.);
    }
    if !pair_b.is_none() {
        limit = limit.max(scalar(pair_b, "width")? * 0.95);
    }
    if across.abs() > limit {
        return Ok(false);
    }
    if !pair_a.is_none()
        && scalar(pair_a, "left_offset")? - 1. <= across
        && across <= scalar(pair_a, "right_offset")? + 1.
    {
    } else if !pair_b.is_none() {
        let across_b = -dx * scalar(b, "normal_x")? + -dy * scalar(b, "normal_y")?;
        if !(scalar(pair_b, "left_offset")? - 1. <= across_b
            && across_b <= scalar(pair_b, "right_offset")? + 1.)
            && across.abs() > 10.
        {
            return Ok(false);
        }
    } else if across.abs() > 10. {
        return Ok(false);
    }
    Ok(!bands_separator(
        py,
        a,
        across.min(0.),
        across.max(0.),
        &py.None().into_bound(py),
    )?)
}
#[pyfunction]
pub fn bands_near(
    a: &Bound<'_, PyAny>,
    pair: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let dx = scalar(b, "origin_col")? - scalar(a, "origin_col")?;
    let dy = scalar(b, "origin_row")? - scalar(a, "origin_row")?;
    let across = dx * scalar(a, "normal_x")? + dy * scalar(a, "normal_y")?;
    let along = dx * scalar(a, "tangent_x")? + dy * scalar(a, "tangent_y")?;
    let width = if pair.is_none() {
        14.
    } else {
        scalar(pair, "width")?
    };
    Ok(along.abs() <= width.max(14.) && across.abs() >= 1. && across.abs() <= width + 4.)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bands_unit, m)?)?;
    m.add_function(wrap_pyfunction!(bands_pack, m)?)?;
    m.add_function(wrap_pyfunction!(bands_remap, m)?)?;
    m.add_function(wrap_pyfunction!(bands_sample, m)?)?;
    m.add_function(wrap_pyfunction!(bands_score, m)?)?;
    m.add_function(wrap_pyfunction!(bands_score_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(bands_outer_peak, m)?)?;
    m.add_function(wrap_pyfunction!(bands_separator, m)?)?;
    m.add_function(wrap_pyfunction!(bands_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(bands_detect, m)?)?;
    m.add_function(wrap_pyfunction!(bands_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(bands_infer, m)?)?;
    m.add_function(wrap_pyfunction!(bands_acute, m)?)?;
    m.add_function(wrap_pyfunction!(bands_same, m)?)?;
    m.add_function(wrap_pyfunction!(bands_near, m)?)?;
    Ok(())
}
