use super::super::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{BTreeMap, HashMap};

#[pyfunction]
pub fn boundary_scores(
    region: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<(i64, i64)> {
    let core = scalar(region, "core_pixels")?;
    let mut metal = 0;
    let mut background = 0;
    if core >= scalar(config, "core_anchor_pixels")?.trunc()
        || scalar(region, "core_fraction")? >= scalar(config, "core_anchor_fraction")?
    {
        metal += 3;
    }
    if scalar(region, "core_fraction_vs_neighbors")? > 0.005 && core >= 8. {
        metal += 1;
    }
    if scalar(region, "local_contrast_median")? > 6. && core >= 8. {
        metal += 1;
    }
    if scalar(region, "substrate_fraction")? >= scalar(config, "substrate_bg_fraction")?
        && core < 8.
    {
        background += 3;
    }
    if core == 0.
        && scalar(region, "substrate_fraction")? >= 0.04
        && scalar(region, "local_contrast_median")? < 4.
    {
        background += 1;
    }
    Ok((metal, background))
}
#[pyfunction]
pub fn boundary_neighbors(py: Python<'_>, edges: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    for edge in edges.try_iter()? {
        let edge = edge?;
        let a = edge.getattr("region_a")?.extract::<i64>()?;
        let b = edge.getattr("region_b")?.extract::<i64>()?;
        for (src, dst) in [(a, b), (b, a)] {
            out.call_method1("setdefault", (src, PyList::empty(py)))?
                .call_method1("append", ((dst, &edge),))?;
        }
    }
    Ok(out.unbind())
}
#[pyfunction]
pub fn boundary_labels(
    py: Python<'_>,
    regions: &Bound<'_, PyAny>,
    edges: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let regions = regions.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if regions.is_empty() {
        return Ok(output(py, &Vec::<i32>::new(), vec![0], "int32")?.unbind());
    }
    let mut maximum = 0;
    let mut scores = HashMap::new();
    for region in &regions {
        let id = region.getattr("region_id")?.extract::<usize>()?;
        maximum = maximum.max(id);
        scores.insert(id, boundary_scores(region, config)?);
    }
    let mut labels = vec![3_i32; maximum + 1];
    labels[0] = 0;
    for region in &regions {
        let id = region.getattr("region_id")?.extract::<usize>()?;
        let (metal, bg) = scores[&id];
        labels[id] = if metal as f64 >= scalar(config, "metal_score_needed")?.trunc() && metal > bg
        {
            1
        } else if bg as f64 >= scalar(config, "background_score_needed")?.trunc() && bg > metal {
            2
        } else {
            3
        };
    }
    let neighbors = boundary_neighbors(py, edges)?.into_bound(py);
    let mut updated = labels.clone();
    for region in &regions {
        let id = region.getattr("region_id")?.extract::<usize>()?;
        if labels[id] != 3 {
            continue;
        }
        let mut metal_neighbors = 0;
        let mut bg_neighbors = 0;
        if let Some(neighbors) = neighbors.get_item(id)? {
            for pair in neighbors.try_iter()? {
                let pair = pair?;
                let other = pair.get_item(0)?.extract::<usize>()?;
                let edge = pair.get_item(1)?;
                if scalar(&edge, "length_px")? < 8. || scalar(&edge, "profile_confidence")? < 0.25 {
                    continue;
                }
                match labels.get(other).ok_or_else(|| {
                    pyo3::exceptions::PyIndexError::new_err("neighbor region outside label array")
                })? {
                    1 => metal_neighbors += 1,
                    2 => bg_neighbors += 1,
                    _ => {}
                }
            }
        }
        let (metal, bg) = scores[&id];
        if metal_neighbors > bg_neighbors && bg >= 1 && metal == 0 {
            updated[id] = 2;
        } else if bg_neighbors > metal_neighbors && metal >= 1 {
            updated[id] = 1;
        }
    }
    Ok(output(py, &updated, vec![updated.len()], "int32")?.unbind())
}
#[pyfunction]
pub fn boundary_percentiles(
    py: Python<'_>,
    ids: &Bound<'_, PyAny>,
    intensity: &Bound<'_, PyAny>,
    requested: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let label_buf = buffer::<i32>(py, ids, "int32")?;
    let flat = intensity.call_method0("ravel")?;
    let mut groups: BTreeMap<i32, Vec<i64>> = BTreeMap::new();
    for (index, id) in label_buf.as_slice(py).unwrap().iter().enumerate() {
        let id = id.get();
        if id > 0 {
            groups.entry(id).or_default().push(index as i64);
        }
    }
    let np = py.import("numpy")?;
    let out = PyDict::new(py);
    for (id, indices) in groups {
        let indices = output(py, &indices, vec![indices.len()], "int64")?;
        let group = flat.get_item(indices)?;
        out.set_item(
            id,
            (
                np.getattr("percentile")?
                    .call1((&group, 10.))?
                    .extract::<f64>()?,
                np.getattr("median")?.call1((&group,))?.extract::<f64>()?,
                np.getattr("percentile")?
                    .call1((group, 90.))?
                    .extract::<f64>()?,
            ),
        )?;
    }
    for id in requested.try_iter()? {
        let id = id?;
        if !out.contains(&id)? {
            out.set_item(id, (0., 0., 0.))?;
        }
    }
    Ok(out.unbind())
}
#[pyfunction]
pub fn boundary_orient(
    ids: &Bound<'_, PyAny>,
    row: i64,
    col: i64,
    nx: f64,
    ny: f64,
    a: i64,
    b: i64,
) -> PyResult<Option<(f64, f64)>> {
    let (h, w) = ids.getattr("shape")?.extract::<(i64, i64)>()?;
    let ya = (row as f64 - ny * 2.).round_ties_even() as i64;
    let xa = (col as f64 - nx * 2.).round_ties_even() as i64;
    let yb = (row as f64 + ny * 2.).round_ties_even() as i64;
    let xb = (col as f64 + nx * 2.).round_ties_even() as i64;
    if ya < 0 || ya >= h || xa < 0 || xa >= w || yb < 0 || yb >= h || xb < 0 || xb >= w {
        return Ok(None);
    }
    let left = ids.get_item((ya, xa))?.extract::<i64>()?;
    let right = ids.get_item((yb, xb))?.extract::<i64>()?;
    Ok(Some(if left == b && right == a {
        (-nx, -ny)
    } else {
        (nx, ny)
    }))
}
#[pyfunction]
pub fn boundary_signed(
    intensity: &Bound<'_, PyAny>,
    ids: &Bound<'_, PyAny>,
    rows: &Bound<'_, PyAny>,
    cols: &Bound<'_, PyAny>,
    across: &Bound<'_, PyAny>,
    a: i64,
    b: i64,
) -> PyResult<(f64, f64, f64, f64)> {
    let py = intensity.py();
    let (h, w) = intensity.getattr("shape")?.extract::<(i64, i64)>()?;
    let np = py.import("numpy")?;
    let mut samples_a = Vec::new();
    let mut samples_b = Vec::new();
    for (row, col) in rows.try_iter()?.zip(cols.try_iter()?) {
        let row = row?.extract::<i64>()?;
        let col = col?.extract::<i64>()?;
        let angle = across.get_item((row, col))?;
        let nx = np.getattr("cos")?.call1((&angle,))?.extract::<f64>()?;
        let ny = np.getattr("sin")?.call1((angle,))?.extract::<f64>()?;
        let Some((nx, ny)) = boundary_orient(ids, row, col, nx, ny, a, b)? else {
            continue;
        };
        let mut va = Vec::new();
        let mut vb = Vec::new();
        for distance in [2., 3.5, 5.] {
            let ya = row as f64 - ny * distance;
            let xa = col as f64 - nx * distance;
            let yb = row as f64 + ny * distance;
            let xb = col as f64 + nx * distance;
            if ya.min(xa).min(yb).min(xb) < 0.
                || ya >= (h - 1) as f64
                || yb >= (h - 1) as f64
                || xa >= (w - 1) as f64
                || xb >= (w - 1) as f64
            {
                continue;
            }
            va.push(super::boundary_sample(py, intensity, ya, xa)?);
            vb.push(super::boundary_sample(py, intensity, yb, xb)?);
        }
        if va.is_empty() || vb.is_empty() {
            continue;
        }
        samples_a.push(np.getattr("median")?.call1((va,))?.extract::<f64>()?);
        samples_b.push(np.getattr("median")?.call1((vb,))?.extract::<f64>()?);
    }
    if samples_a.is_empty() {
        return Ok((0., 0., 0., 0.));
    }
    let used = samples_a.len();
    let side_a = np
        .getattr("median")?
        .call1((&samples_a,))?
        .extract::<f64>()?;
    let side_b = np
        .getattr("median")?
        .call1((&samples_b,))?
        .extract::<f64>()?;
    let spread = np
        .getattr("median")?
        .call1((samples_a
            .iter()
            .zip(&samples_b)
            .map(|(a, b)| (a - b).abs())
            .collect::<Vec<_>>(),))?
        .extract::<f64>()?;
    let confidence =
        (used as f64 / (0.25 * rows.getattr("size")?.extract::<usize>()? as f64).max(8.)).min(1.)
            * (spread / 8.).min(1.);
    Ok((side_a, side_b, side_b - side_a, confidence))
}
#[pyfunction]
pub fn boundary_adjacencies(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    ids: &Bound<'_, PyAny>,
    barrier: &Bound<'_, PyAny>,
    intensity: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let ids_buf = buffer::<i32>(py, ids, "int32")?;
    let wall = buffer::<u8>(py, &barrier.call_method1("__gt__", (0,))?, "uint8")?;
    let (h, w) = (ids_buf.shape()[0], ids_buf.shape()[1]);
    let labels = ids_buf.as_slice(py).unwrap();
    let mut pairs = Vec::new();
    let mut buckets: HashMap<(i32, i32), Vec<(i64, i64)>> = HashMap::new();
    for (index, wall) in wall.as_slice(py).unwrap().iter().enumerate() {
        if wall.get() == 0 {
            continue;
        }
        let row = index / w;
        let col = index % w;
        let mut seen = Vec::new();
        for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let ny = row as i64 + dy;
            let nx = col as i64 + dx;
            if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
                continue;
            }
            let id = labels[ny as usize * w + nx as usize].get();
            if id > 0 && !seen.contains(&id) {
                seen.push(id);
            }
        }
        for i in 0..seen.len() {
            for j in i + 1..seen.len() {
                let pair = if seen[i] < seen[j] {
                    (seen[i], seen[j])
                } else {
                    (seen[j], seen[i])
                };
                if !buckets.contains_key(&pair) {
                    pairs.push(pair);
                }
                buckets
                    .entry(pair)
                    .or_default()
                    .push((row as i64, col as i64));
            }
        }
    }
    let np = py.import("numpy")?;
    let across = features
        .getattr("structure_orientation")?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let mag = features
        .getattr("magnitude")?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let output = PyList::empty(py);
    let record = py
        .import("contour.vision.metal_recovery.boundary_regions")?
        .getattr("AdjacencyRecord")?;
    for (a, b) in pairs {
        let positions = &buckets[&(a, b)];
        let rows = positions.iter().map(|p| p.0).collect::<Vec<_>>();
        let cols = positions.iter().map(|p| p.1).collect::<Vec<_>>();
        let responses = mag.get_item((&rows, &cols))?;
        let angles = across.get_item((&rows, &cols))?;
        let doubled = angles.call_method1("__rmul__", (2.,))?;
        let mean_cos = np
            .getattr("mean")?
            .call1((np.getattr("cos")?.call1((&doubled,))?,))?
            .extract::<f64>()?;
        let mean_sin = np
            .getattr("mean")?
            .call1((np.getattr("sin")?.call1((doubled,))?,))?
            .extract::<f64>()?;
        let coherence = np
            .getattr("hypot")?
            .call1((mean_cos, mean_sin))?
            .extract::<f64>()?;
        let circular = 0.5
            * np.getattr("arctan2")?
                .call1((mean_sin, mean_cos))?
                .extract::<f64>()?;
        let chosen = if positions.len() > 48 {
            positions
                .iter()
                .step_by((positions.len() / 48).max(1))
                .take(48)
                .copied()
                .collect::<Vec<_>>()
        } else {
            positions.clone()
        };
        let sr = chosen.iter().map(|p| p.0).collect::<Vec<_>>();
        let sc = chosen.iter().map(|p| p.1).collect::<Vec<_>>();
        let sr = output_array_i64(py, &sr)?;
        let sc = output_array_i64(py, &sc)?;
        let (sa, sb, signed, confidence) =
            boundary_signed(intensity, ids, &sr, &sc, &across, a as i64, b as i64)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("region_a", a)?;
        kwargs.set_item("region_b", b)?;
        kwargs.set_item("length_px", positions.len())?;
        for (name, value) in [
            (
                "median_boundary_response",
                np.getattr("median")?
                    .call1((&responses,))?
                    .extract::<f64>()?,
            ),
            (
                "max_boundary_response",
                np.getattr("max")?.call1((responses,))?.extract::<f64>()?,
            ),
            ("orientation_circular_mean", circular),
            ("orientation_coherence", coherence),
            ("side_a_intensity", sa),
            ("side_b_intensity", sb),
            ("signed_transition", signed),
            ("profile_confidence", confidence),
        ] {
            kwargs.set_item(name, value)?;
        }
        output.append(record.call((), Some(&kwargs))?)?;
    }
    Ok(output.into_any().unbind())
}
fn output_array_i64<'py>(py: Python<'py>, values: &[i64]) -> PyResult<Bound<'py, PyAny>> {
    output(py, values, vec![values.len()], "int64")
}
#[pyfunction]
pub fn boundary_neighbor_stats(
    py: Python<'_>,
    edges: &Bound<'_, PyAny>,
    area: &Bound<'_, PyAny>,
    intensity: &Bound<'_, PyAny>,
    core: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyDict>, Py<PyDict>)> {
    let mut intensities: HashMap<i64, Vec<f64>> = HashMap::new();
    let mut cores: HashMap<i64, Vec<f64>> = HashMap::new();
    let mut order = Vec::new();
    for edge in edges.try_iter()? {
        let edge = edge?;
        let a = edge.getattr("region_a")?.extract::<i64>()?;
        let b = edge.getattr("region_b")?.extract::<i64>()?;
        for (src, dst) in [(a, b), (b, a)] {
            let pixels = area.get_item(dst)?.extract::<i64>()?;
            if pixels <= 0 {
                continue;
            }
            if !intensities.contains_key(&src) {
                order.push(src);
            }
            intensities
                .entry(src)
                .or_default()
                .push(intensity.get_item(dst)?.extract::<f64>()? / pixels as f64);
            cores
                .entry(src)
                .or_default()
                .push(core.get_item(dst)?.extract::<f64>()? / pixels as f64);
        }
    }
    let np = py.import("numpy")?;
    let a = PyDict::new(py);
    let b = PyDict::new(py);
    for id in order {
        a.set_item(
            id,
            np.getattr("median")?
                .call1((&intensities[&id],))?
                .extract::<f64>()?,
        )?;
        b.set_item(
            id,
            np.getattr("median")?
                .call1((&cores[&id],))?
                .extract::<f64>()?,
        )?;
    }
    Ok((a.unbind(), b.unbind()))
}
#[pyfunction]
pub fn boundary_graph(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    ids: &Bound<'_, PyAny>,
    barrier: &Bound<'_, PyAny>,
    cores: &Bound<'_, PyAny>,
    substrate: &Bound<'_, PyAny>,
    contrast: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let np = py.import("numpy")?;
    let intensity = features
        .getattr("denoised")?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let ridge = features
        .getattr("ridge_response")?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let labels = buffer::<i32>(py, ids, "int32")?;
    let label_values = labels.as_slice(py).unwrap();
    let maximum = label_values.iter().map(|v| v.get()).max().unwrap_or(0);
    if maximum <= 0 {
        return Ok((
            PyList::empty(py).into_any().unbind(),
            PyList::empty(py).into_any().unbind(),
        ));
    }
    if label_values.iter().any(|v| v.get() < 0) {
        return Err(PyValueError::new_err(
            "'list' argument must have no negative elements",
        ));
    }
    let intens = buffer::<f32>(py, &intensity, "float32")?;
    let ridge = buffer::<f32>(py, &ridge, "float32")?;
    let cores = buffer::<u8>(py, &cores.call_method1("__gt__", (0,))?, "uint8")?;
    let sub = buffer::<u8>(py, &substrate.call_method1("__gt__", (0,))?, "uint8")?;
    let contrast = buffer::<f64>(py, contrast, "float64")?;
    let mut area = vec![0_i32; maximum as usize + 1];
    let mut core_count = vec![0_f64; area.len()];
    let mut sub_count = core_count.clone();
    let mut ridge_sum = core_count.clone();
    let mut intensity_sum = core_count.clone();
    let mut intensity_sq = core_count.clone();
    let mut contrast_sum = core_count.clone();
    let iv = intens.as_slice(py).unwrap();
    let rv = ridge.as_slice(py).unwrap();
    let cv = cores.as_slice(py).unwrap();
    let sv = sub.as_slice(py).unwrap();
    let lv = contrast.as_slice(py).unwrap();
    if [iv.len(), rv.len(), cv.len(), sv.len(), lv.len()]
        .iter()
        .any(|&n| n != label_values.len())
    {
        return Err(PyValueError::new_err(
            "region feature arrays must match labels",
        ));
    }
    for (i, id) in label_values.iter().enumerate() {
        let id = id.get() as usize;
        let intensity = iv[i].get() as f64;
        area[id] += 1;
        core_count[id] += cv[i].get() as f64;
        sub_count[id] += sv[i].get() as f64;
        ridge_sum[id] += rv[i].get() as f64;
        intensity_sum[id] += intensity;
        intensity_sq[id] += intensity * intensity;
        contrast_sum[id] += lv[i].get();
    }
    let active = (1..area.len())
        .filter(|&id| area[id] > 0)
        .map(|id| id as i64)
        .collect::<Vec<_>>();
    let active_array = output_array_i64(py, &active)?;
    let percentiles = boundary_percentiles(py, ids, &intensity, &active_array)?.into_bound(py);
    let edges = boundary_adjacencies(py, features, ids, barrier, &intensity)?.into_bound(py);
    let area_array = output(py, &area, vec![area.len()], "int32")?;
    let intensity_array = output(py, &intensity_sum, vec![area.len()], "float64")?;
    let core_array = output(py, &core_count, vec![area.len()], "float64")?;
    let (neighbor_i, neighbor_c) =
        boundary_neighbor_stats(py, &edges, &area_array, &intensity_array, &core_array)?;
    let neighbor_i = neighbor_i.into_bound(py);
    let neighbor_c = neighbor_c.into_bound(py);
    let records = PyList::empty(py);
    let record_type = py
        .import("contour.vision.metal_recovery.boundary_regions")?
        .getattr("RegionRecord")?;
    for id in active {
        let i = id as usize;
        let pixels = area[i] as f64;
        let mean = intensity_sum[i] / pixels;
        let variance = (intensity_sq[i] / pixels - mean * mean).max(0.);
        let (p10, median, p90) = percentiles
            .get_item(id)?
            .unwrap()
            .extract::<(f64, f64, f64)>()?;
        let neighbor = neighbor_i
            .get_item(id)?
            .map(|v| v.extract::<f64>())
            .transpose()?
            .unwrap_or(median);
        let neighbor_core = neighbor_c
            .get_item(id)?
            .map(|v| v.extract::<f64>())
            .transpose()?
            .unwrap_or(0.);
        let core_fraction = core_count[i] / pixels;
        let kwargs = PyDict::new(py);
        kwargs.set_item("region_id", id)?;
        kwargs.set_item("area", area[i])?;
        kwargs.set_item("core_pixels", core_count[i] as i64)?;
        kwargs.set_item("substrate_pixels", sub_count[i] as i64)?;
        for (name, value) in [
            ("median_intensity", median),
            ("p10_intensity", p10),
            ("p90_intensity", p90),
            (
                "intensity_std",
                np.getattr("sqrt")?.call1((variance,))?.extract::<f64>()?,
            ),
            ("local_contrast_median", contrast_sum[i] / pixels),
            ("core_fraction", core_fraction),
            ("substrate_fraction", sub_count[i] / pixels),
            ("ridge_response_mean", ridge_sum[i] / pixels),
            ("neighbor_median_intensity", neighbor),
            ("intensity_vs_neighbors", median - neighbor),
            ("core_fraction_vs_neighbors", core_fraction - neighbor_core),
        ] {
            kwargs.set_item(name, value)?;
        }
        records.append(record_type.call((), Some(&kwargs))?)?;
    }
    Ok((records.into_any().unbind(), edges.unbind()))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boundary_scores, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_labels, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_percentiles, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_orient, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_signed, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_adjacencies, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_neighbor_stats, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_graph, m)?)?;
    Ok(())
}
