use super::profiles::*;
use super::*;
use pyo3::types::{PyDict, PySlice};
use std::collections::{BTreeMap, HashMap, HashSet};

#[pyfunction]
pub fn bands_evidence(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    for name in [
        "intensity",
        "ridge_confidence",
        "ridge_orientation",
        "structure_orientation",
        "coherence",
        "persistent_edge",
        "magnitude",
        "rim_response",
        "gradient_x",
        "gradient_y",
    ] {
        kwargs.set_item(
            name,
            np.getattr("asarray")?.call1((source.getattr(name)?,))?,
        )?;
    }
    Ok(py
        .import("contour.vision.metal_recovery.conductor_bands")?
        .getattr("BandEvidence")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn bands_internal_separator(
    py: Python<'_>,
    region: &Bound<'_, PyAny>,
    evidence: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let binary = py
        .import("contour.utils")?
        .getattr("ensure_binary_mask")?
        .call1((region,))?;
    if !np.getattr("any")?.call1((&binary,))?.is_truthy()? {
        return Ok(false);
    }
    let eroded = cv.getattr("erode")?.call1((
        &binary,
        np.getattr("ones")?.call1(((5, 5), np.getattr("uint8")?))?,
    ))?;
    if !np.getattr("any")?.call1((&eroded,))?.is_truthy()? {
        return Ok(false);
    }
    let positive = eroded.call_method1("__gt__", (0,))?;
    let interior = evidence.getattr("persistent_edge")?.get_item(&positive)?;
    let local = np
        .getattr("median")?
        .call1((&interior,))?
        .extract::<f64>()?;
    let spread = (np
        .getattr("percentile")?
        .call1((&interior, 80.))?
        .extract::<f64>()?
        - local)
        .max(1e-3);
    let walls = np
        .getattr("zeros")?
        .call1((binary.getattr("shape")?, np.getattr("uint8")?))?;
    let values = np
        .getattr("where")?
        .call1((
            interior.call_method1("__ge__", (local + 1.8 * spread,))?,
            255,
            0,
        ))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    walls.set_item(&positive, values)?;
    if !np.getattr("any")?.call1((&walls,))?.is_truthy()? {
        return Ok(false);
    }
    let walls = cv.getattr("dilate")?.call1((
        walls,
        np.getattr("ones")?.call1(((3, 3), np.getattr("uint8")?))?,
    ))?;
    let open = np
        .getattr("where")?
        .call1((
            positive.call_method1("__and__", (walls.call_method1("__eq__", (0,))?,))?,
            255,
            0,
        ))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("connectivity", 4)?;
    let found = cv
        .getattr("connectedComponentsWithStats")?
        .call((open,), Some(&kwargs))?;
    if found.get_item(0)?.extract::<i64>()? <= 2 {
        return Ok(false);
    }
    let areas = found.get_item(2)?.get_item((
        PySlice::new(py, 1, isize::MAX, 1),
        cv.getattr("CC_STAT_AREA")?,
    ))?;
    let eroded_area = np
        .getattr("count_nonzero")?
        .call1((eroded,))?
        .extract::<i64>()?
        .max(1);
    let large = np
        .getattr("count_nonzero")?
        .call1((areas.call_method1("__ge__", ((0.12 * eroded_area as f64).max(48.),))?,))?
        .extract::<i64>()?;
    Ok(large >= 2)
}
#[pyfunction]
pub fn bands_corridor(
    py: Python<'_>,
    evidence: &Bound<'_, PyAny>,
    ra: i64,
    ca: i64,
    rb: i64,
    cb: i64,
    veto: f64,
) -> PyResult<bool> {
    let np = py.import("numpy")?;
    let length = (np
        .getattr("hypot")?
        .call1((cb - ca, rb - ra))?
        .extract::<f64>()?
        .round_ties_even() as i64)
        .max(1);
    if length <= 3 {
        return Ok(false);
    }
    let rows = np.getattr("linspace")?.call1((ra, rb, length + 1))?;
    let cols = np.getattr("linspace")?.call1((ca, cb, length + 1))?;
    let dx = (cb - ca) as f64;
    let dy = (rb - ra) as f64;
    let norm = np
        .getattr("hypot")?
        .call1((dx, dy))?
        .extract::<f64>()?
        .max(1e-6);
    let dirx = dx / norm;
    let diry = dy / norm;
    let (h, w) = evidence
        .getattr("intensity")?
        .getattr("shape")?
        .extract::<(i64, i64)>()?;
    let trim = (0.15 * (length + 1) as f64).round_ties_even() as isize;
    let trim = trim.max(1);
    let slice = PySlice::new(py, trim, -trim, 1);
    let ys = np
        .getattr("clip")?
        .call1((
            np.getattr("round")?
                .call1((rows,))?
                .call_method1("astype", (np.getattr("int32")?,))?,
            0,
            h - 1,
        ))?
        .get_item(&slice)?;
    let xs = np
        .getattr("clip")?
        .call1((
            np.getattr("round")?
                .call1((cols,))?
                .call_method1("astype", (np.getattr("int32")?,))?,
            0,
            w - 1,
        ))?
        .get_item(slice)?;
    if ys.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(false);
    }
    let gx = evidence.getattr("gradient_x")?.get_item((&ys, &xs))?;
    let gy = evidence.getattr("gradient_y")?.get_item((&ys, &xs))?;
    let mag = np
        .getattr("maximum")?
        .call1((evidence.getattr("magnitude")?.get_item((&ys, &xs))?, 1e-3))?;
    let crossing = np
        .getattr("abs")?
        .call1((gx
            .call_method1("__mul__", (dirx,))?
            .call_method1("__add__", (gy.call_method1("__mul__", (diry,))?,))?,))?
        .call_method1("__truediv__", (&mag,))?;
    let parallel = np
        .getattr("abs")?
        .call1((gx
            .call_method1("__mul__", (-diry,))?
            .call_method1("__add__", (gy.call_method1("__mul__", (dirx,))?,))?,))?
        .call_method1("__truediv__", (mag,))?;
    let edge = evidence
        .getattr("persistent_edge")?
        .get_item((&ys, &xs))?
        .call_method1("__mul__", (&crossing,))?;
    let peak = np.getattr("max")?.call1((crossing,))?.extract::<f64>()?;
    Ok(np.getattr("max")?.call1((edge,))?.extract::<f64>()? >= veto
        && peak >= 0.55
        && peak >= np.getattr("median")?.call1((parallel,))?.extract::<f64>()? + 0.12)
}
#[pyfunction]
pub fn bands_find(parent: &Bound<'_, PyAny>, mut item: usize) -> PyResult<usize> {
    let mut root = item;
    loop {
        let next = parent.get_item(root)?.extract::<usize>()?;
        if next == root {
            break;
        }
        root = next;
    }
    loop {
        let next = parent.get_item(item)?.extract::<usize>()?;
        if next == item {
            break;
        }
        parent.set_item(item, root)?;
        item = next;
    }
    Ok(root)
}
#[pyfunction]
pub fn bands_union(parent: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
    let a = bands_find(parent, a)?;
    let b = bands_find(parent, b)?;
    if a != b {
        parent.set_item(b, a)?;
    }
    Ok(())
}
#[pyfunction]
pub fn bands_remap_parents(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    parent: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut roots = (0..parent.getattr("size")?.extract::<usize>()?)
        .map(|i| i as i32)
        .collect::<Vec<_>>();
    for (i, root) in roots.iter_mut().enumerate().skip(1) {
        *root = bands_find(parent, i)? as i32;
    }
    let labels_buf = buffer::<i32>(py, labels, "int32")?;
    let labels_view = labels_buf.as_slice(py).unwrap();
    let mut remapped = Vec::with_capacity(labels_view.len());
    let mut ids = std::collections::BTreeSet::new();
    for label in labels_view {
        let id = label.get();
        let mapped = if id > 0 {
            *roots.get(id as usize).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err("label exceeds parent array")
            })?
        } else {
            0
        };
        if mapped > 0 {
            ids.insert(mapped);
        }
        remapped.push(mapped);
    }
    let lookup = ids
        .into_iter()
        .enumerate()
        .map(|(i, id)| (id, i as i32 + 1))
        .collect::<HashMap<_, _>>();
    for value in &mut remapped {
        if *value > 0 {
            *value = lookup[value];
        }
    }
    Ok(output(py, &remapped, labels_buf.shape().to_vec(), "int32")?.unbind())
}
#[pyfunction]
pub fn bands_positive_count(py: Python<'_>, labels: &Bound<'_, PyAny>) -> PyResult<usize> {
    let labels = buffer::<i32>(py, labels, "int32")?;
    Ok(labels
        .as_slice(py)
        .unwrap()
        .iter()
        .map(|v| v.get())
        .filter(|&v| v > 0)
        .collect::<HashSet<_>>()
        .len())
}
#[pyfunction]
pub fn bands_empty_debug(py: Python<'_>, mut shape: Vec<usize>) -> PyResult<Py<PyDict>> {
    shape.push(3);
    let np = py.import("numpy")?;
    let empty = np.getattr("zeros")?.call1((shape, np.getattr("uint8")?))?;
    let out = PyDict::new(py);
    for name in [
        "metal_structural_conductor_bands",
        "metal_structural_transverse_samples",
        "metal_structural_band_groups_accepted",
        "metal_structural_band_groups_rejected",
    ] {
        out.set_item(name, &empty)?;
    }
    Ok(out.unbind())
}
fn line(
    py: Python<'_>,
    overlay: &Bound<'_, PyAny>,
    a: (i64, i64),
    b: (i64, i64),
    color: (i64, i64, i64),
) -> PyResult<()> {
    let cv = py.import("cv2")?;
    cv.getattr("line")?
        .call1((overlay, a, b, color, 1, cv.getattr("LINE_AA")?))?;
    Ok(())
}
fn at(profile: &Bound<'_, PyAny>, offset: f64) -> PyResult<(i64, i64)> {
    Ok((
        (scalar(profile, "origin_col")? + offset * scalar(profile, "normal_x")?).round_ties_even()
            as i64,
        (scalar(profile, "origin_row")? + offset * scalar(profile, "normal_y")?).round_ties_even()
            as i64,
    ))
}
#[pyfunction]
pub fn bands_tick(
    py: Python<'_>,
    overlay: &Bound<'_, PyAny>,
    profile: &Bound<'_, PyAny>,
    pair: &Bound<'_, PyAny>,
    color: (i64, i64, i64),
) -> PyResult<()> {
    let a = at(profile, scalar(pair, "left_offset")?)?;
    let b = at(profile, scalar(pair, "right_offset")?)?;
    line(py, overlay, a, b, color)?;
    let cv = py.import("cv2")?;
    for p in [a, b] {
        cv.getattr("circle")?
            .call1((overlay, p, 2, color, -1, cv.getattr("LINE_AA")?))?;
    }
    Ok(())
}
#[pyfunction]
pub fn bands_sample_line(
    py: Python<'_>,
    overlay: &Bound<'_, PyAny>,
    profile: &Bound<'_, PyAny>,
    color: (i64, i64, i64),
) -> PyResult<()> {
    let offsets = profile.getattr("offsets")?;
    line(
        py,
        overlay,
        at(profile, offsets.get_item(0)?.extract()?)?,
        at(profile, offsets.get_item(-1)?.extract()?)?,
        color,
    )
}
#[pyfunction]
pub fn bands_group_line(
    py: Python<'_>,
    overlay: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    color: (i64, i64, i64),
) -> PyResult<()> {
    let point = |p: &Bound<'_, PyAny>| -> PyResult<(i64, i64)> {
        Ok((
            p.get_item(0)?.extract::<f64>()?.round_ties_even() as i64,
            p.get_item(1)?.extract::<f64>()?.round_ties_even() as i64,
        ))
    };
    line(py, overlay, point(a)?, point(b)?, color)
}
#[pyfunction]
pub fn bands_group(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    evidence: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyDict>)> {
    let module = py.import("contour.vision.metal_recovery.conductor_bands")?;
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let label_buf = buffer::<i32>(py, labels, "int32")?;
    let shape = label_buf.shape();
    let width = shape[1];
    let mut positions: BTreeMap<i32, (f64, f64, usize)> = BTreeMap::new();
    for (i, value) in label_buf.as_slice(py).unwrap().iter().enumerate() {
        let id = value.get();
        if id > 0 {
            let p = positions.entry(id).or_insert((0., 0., 0));
            p.0 += (i % width) as f64;
            p.1 += (i / width) as f64;
            p.2 += 1;
        }
    }
    if positions.is_empty() {
        return Ok((
            np.getattr("zeros")?
                .call1((shape.to_vec(), np.getattr("int32")?))?
                .unbind(),
            module.getattr("BandInferenceStats")?.call0()?.unbind(),
            bands_empty_debug(py, shape.to_vec())?,
        ));
    }
    let largest = *positions.last_key_value().unwrap().0 as usize;
    let parent = np
        .getattr("arange")?
        .call1((largest + 1,))?
        .call_method1("astype", (np.getattr("int32")?,))?;
    let packed = bands_pack(py, evidence)?.into_bound(py);
    let base = cv.getattr("cvtColor")?.call1((
        np.getattr("clip")?
            .call1((evidence.getattr("intensity")?, 0, 255))?
            .call_method1("astype", (np.getattr("uint8")?,))?,
        cv.getattr("COLOR_GRAY2BGR")?,
    ))?;
    let dimmed = base
        .call_method1("astype", (np.getattr("float32")?,))?
        .call_method1("__mul__", (0.45,))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let overlay = dimmed.call_method0("copy")?;
    let samples = dimmed.call_method0("copy")?;
    let accepted_view = dimmed.call_method0("copy")?;
    let rejected_view = dimmed.call_method0("copy")?;
    let mut bands = Vec::new();
    for (&id, &(sx, sy, count)) in &positions {
        let col = sx / count as f64;
        let row = sy / count as f64;
        let (tx, ty) = bands_tangent(py, evidence, row, col)?;
        let profile = bands_sample(evidence, row, col, tx, ty, 18., &packed)?.into_bound(py);
        let pair = bands_detect(py, &profile)?.into_bound(py);
        if id % 8 == 0 {
            bands_sample_line(py, &samples, &profile, (180, 180, 40))?;
        }
        if !pair.is_none() {
            bands_tick(py, &overlay, &profile, &pair, (0, 180, 255))?;
            bands_tick(py, &samples, &profile, &pair, (0, 180, 255))?;
        }
        bands.push((id as usize, pair, profile, col, row));
    }
    let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, (_, _, _, x, y)) in bands.iter().enumerate() {
        buckets
            .entry(((x / 8.).floor() as i64, (y / 8.).floor() as i64))
            .or_default()
            .push(i);
    }
    let mut accepted = 0;
    let mut rejected = 0;
    for (i, (id, pair, profile, x, y)) in bands.iter().enumerate() {
        let col = (x / 8.).floor() as i64;
        let row = (y / 8.).floor() as i64;
        for dy in [-1, 0, 1] {
            for dx in [-1, 0, 1] {
                if let Some(indices) = buckets.get(&(col + dx, row + dy)) {
                    for &j in indices {
                        if j <= i {
                            continue;
                        }
                        let (other, other_pair, other_profile, ox, oy) = &bands[j];
                        let a = (x.round_ties_even() as i64, y.round_ties_even() as i64);
                        let b = (ox.round_ties_even() as i64, oy.round_ties_even() as i64);
                        if bands_same(py, profile, pair, other_profile, other_pair)? {
                            if bands_find(&parent, *id)? != bands_find(&parent, *other)? {
                                bands_union(&parent, *id, *other)?;
                                accepted += 1;
                                line(py, &overlay, a, b, (0, 220, 0))?;
                                line(py, &accepted_view, a, b, (0, 220, 0))?;
                            }
                        } else if bands_near(profile, pair, other_profile)? {
                            rejected += 1;
                            line(py, &overlay, a, b, (0, 0, 220))?;
                            line(py, &rejected_view, a, b, (0, 0, 220))?;
                        }
                    }
                }
            }
        }
    }
    let grouped = bands_remap_parents(py, labels, &parent)?.into_bound(py);
    let kwargs = PyDict::new(py);
    kwargs.set_item("raw_ridge_count", positions.len())?;
    kwargs.set_item(
        "band_count",
        bands
            .iter()
            .filter(|(_, pair, _, _, _)| !pair.is_none())
            .count(),
    )?;
    kwargs.set_item("grouped_ridge_count", bands_positive_count(py, &grouped)?)?;
    kwargs.set_item("accepted_band_groups", accepted)?;
    kwargs.set_item("rejected_band_groups", rejected)?;
    let stats = module
        .getattr("BandInferenceStats")?
        .call((), Some(&kwargs))?;
    let debug = PyDict::new(py);
    for (name, value) in [
        ("metal_structural_conductor_bands", overlay),
        ("metal_structural_transverse_samples", samples),
        ("metal_structural_band_groups_accepted", accepted_view),
        ("metal_structural_band_groups_rejected", rejected_view),
    ] {
        debug.set_item(name, value)?;
    }
    Ok((grouped.unbind(), stats.unbind(), debug.unbind()))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bands_evidence, m)?)?;
    m.add_function(wrap_pyfunction!(bands_internal_separator, m)?)?;
    m.add_function(wrap_pyfunction!(bands_corridor, m)?)?;
    m.add_function(wrap_pyfunction!(bands_find, m)?)?;
    m.add_function(wrap_pyfunction!(bands_union, m)?)?;
    m.add_function(wrap_pyfunction!(bands_remap_parents, m)?)?;
    m.add_function(wrap_pyfunction!(bands_positive_count, m)?)?;
    m.add_function(wrap_pyfunction!(bands_empty_debug, m)?)?;
    m.add_function(wrap_pyfunction!(bands_tick, m)?)?;
    m.add_function(wrap_pyfunction!(bands_sample_line, m)?)?;
    m.add_function(wrap_pyfunction!(bands_group_line, m)?)?;
    m.add_function(wrap_pyfunction!(bands_group, m)?)?;
    Ok(())
}
