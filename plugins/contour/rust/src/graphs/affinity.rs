use super::{array, data};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
type AffinitySamples<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
#[pyfunction]
pub fn graph_region_mean<'py>(
    py: Python<'py>,
    values: Bound<'py, PyAny>,
    labels: Bound<'py, PyAny>,
    count: i64,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if count < 0 {
        return Err(PyValueError::new_err("minlength must be non-negative"));
    }
    let values = data::<f64>(py, &values, "float64")?;
    let labels = data::<i64>(py, &labels, "int64")?;
    if values.len() != labels.len() {
        return Err(PyValueError::new_err(
            "The weights and list don't have the same length.",
        ));
    }
    if labels.iter().any(|v| *v < 0) {
        return Err(PyValueError::new_err(
            "'list' argument must have no negative elements",
        ));
    }
    let count = (count as usize).max(labels.iter().max().map_or(0, |v| *v as usize + 1));
    let mut areas = vec![0usize; count];
    let mut sums = vec![0f64; count];
    for (i, label) in labels.iter().enumerate() {
        areas[*label as usize] += 1;
        sums[*label as usize] += values[i];
    }
    for i in 0..count {
        sums[i] /= areas[i].max(1) as f64;
    }
    if dtype == "float32" {
        array(
            py,
            &sums.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            vec![count],
            "float32",
        )
    } else {
        array(py, &sums, vec![count], "float64")
    }
}
fn maximum(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}
#[derive(Clone)]
struct Sample {
    a: i64,
    b: i64,
    boundary: f32,
    rim: f32,
    persistence: f32,
    diagonal: u8,
}
#[pyfunction]
pub fn graph_edge_samples<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    features: Bound<'py, PyAny>,
    connectivity: i64,
) -> PyResult<AffinitySamples<'py>> {
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    for name in [
        "boundary_strength",
        "rim_evidence",
        "orientation_persistence",
    ] {
        if !features
            .getattr(name)?
            .getattr("shape")?
            .eq(labels.getattr("shape")?)?
        {
            return Err(PyValueError::new_err(
                "Affinity feature dimensions differ from labels",
            ));
        }
    }
    let labels = data::<i32>(py, &labels, "int32")?;
    let boundary = data::<f32>(py, &features.getattr("boundary_strength")?, "float32")?;
    let rim = data::<f32>(py, &features.getattr("rim_evidence")?, "float32")?;
    let persistence = data::<f32>(py, &features.getattr("orientation_persistence")?, "float32")?;
    if [boundary.len(), rim.len(), persistence.len()]
        .iter()
        .any(|n| *n != labels.len())
    {
        return Err(PyValueError::new_err(
            "Affinity feature dimensions differ from labels",
        ));
    }
    let mut records = vec![];
    for direction in 0..if connectivity == 8 { 4 } else { 2 } {
        let height = if direction == 0 {
            h
        } else {
            h.saturating_sub(1)
        };
        let width = if direction == 1 {
            w
        } else {
            w.saturating_sub(1)
        };
        for y in 0..height {
            for x in 0..width {
                let (a, b) = match direction {
                    0 => (y * w + x, y * w + x + 1),
                    1 => (y * w + x, (y + 1) * w + x),
                    2 => (y * w + x, (y + 1) * w + x + 1),
                    _ => (y * w + x + 1, (y + 1) * w + x),
                };
                if labels[a] <= 0 || labels[b] <= 0 || labels[a] == labels[b] {
                    continue;
                }
                records.push(Sample {
                    a: labels[a].min(labels[b]) as i64,
                    b: labels[a].max(labels[b]) as i64,
                    boundary: maximum(boundary[a], boundary[b]),
                    rim: maximum(rim[a], rim[b]),
                    persistence: maximum(persistence[a], persistence[b]),
                    diagonal: u8::from(direction >= 2),
                });
            }
        }
    }
    records.sort_by_key(|r| (r.a, r.b));
    let n = records.len();
    let pairs: Vec<i64> = records.iter().flat_map(|r| [r.a, r.b]).collect();
    let boundary: Vec<f32> = records.iter().map(|r| r.boundary).collect();
    let rim: Vec<f32> = records.iter().map(|r| r.rim).collect();
    let persistence: Vec<f32> = records.iter().map(|r| r.persistence).collect();
    let diagonal: Vec<u8> = records.iter().map(|r| r.diagonal).collect();
    Ok((
        array(py, &pairs, vec![n, 2], "int64")?,
        array(py, &boundary, vec![n], "float32")?,
        array(py, &rim, vec![n], "float32")?,
        array(py, &persistence, vec![n], "float32")?,
        array(py, &diagonal, vec![n], "uint8")?.call_method1("astype", ("bool",))?,
    ))
}
#[pyfunction]
pub fn graph_edge_debug<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    edges: Bound<'py, PyAny>,
    values: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    let labels = data::<i32>(py, &labels, "int32")?;
    let pairs = data::<i64>(py, &edges, "int64")?;
    let values = data::<f32>(py, &values, "float32")?;
    if pairs.len() != 2 * values.len() {
        return Err(PyValueError::new_err(
            "Debug edge and value dimensions differ",
        ));
    }
    let edges: Vec<(i64, i64)> = pairs.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    let mut result = vec![0f32; h * w];
    for direction in 0..2 {
        for y in 0..if direction == 0 {
            h
        } else {
            h.saturating_sub(1)
        } {
            for x in 0..if direction == 0 {
                w.saturating_sub(1)
            } else {
                w
            } {
                let i = y * w + x;
                let j = if direction == 0 { i + 1 } else { i + w };
                if labels[i] <= 0 || labels[j] <= 0 || labels[i] == labels[j] {
                    continue;
                }
                let key = (
                    labels[i].min(labels[j]) as i64,
                    labels[i].max(labels[j]) as i64,
                );
                let pos = edges.partition_point(|p| *p < key);
                if pos < edges.len() && edges[pos] == key {
                    result[i] = maximum(result[i], values[pos]);
                }
            }
        }
    }
    array(py, &result, vec![h, w], "float32")
}

fn parameter(p: &Bound<'_, PyAny>, name: &str, default: f64) -> PyResult<f64> {
    p.py()
        .import("builtins")?
        .getattr("float")?
        .call1((p.call_method1("get", (name, default))?,))?
        .extract()
}
#[pyfunction]
pub fn graph_atomic_partition<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w): (usize, usize) = features.getattr("gray")?.getattr("shape")?.extract()?;
    let scale = py
        .import("builtins")?
        .getattr("int")?
        .call1((parameters.call_method1("get", ("atomic_region_scale", 10))?,))?
        .extract::<i64>()?
        .max(2) as usize;
    let columns = w.div_ceil(scale);
    let mut grid = vec![0i32; h * w];
    for y in 0..h {
        for x in 0..w {
            grid[y * w + x] = (y / scale * columns + x / scale + 1) as i32;
        }
    }
    let method = parameters
        .call_method1("get", ("atomic_segmentation_method", "oriented_watershed"))?
        .str()?
        .to_str()?
        .to_string();
    let labels = if method == "regular_grid" {
        array(py, &grid, vec![h, w], "int32")?
    } else {
        let boundary = data::<f32>(py, &features.getattr("boundary_strength")?, "float32")?;
        let coherence = data::<f32>(py, &features.getattr("orientation_coherence")?, "float32")?;
        let persistence =
            data::<f32>(py, &features.getattr("orientation_persistence")?, "float32")?;
        if [boundary.len(), coherence.len(), persistence.len()]
            .iter()
            .any(|n| *n != h * w)
        {
            return Err(PyValueError::new_err(
                "Atomic partition feature dimensions differ",
            ));
        }
        let surface: Vec<u8> = (0..h * w)
            .map(|i| {
                ((boundary[i] * (0.5 + 0.5 * coherence[i]) * (0.6 + 0.4 * persistence[i]))
                    .clamp(0., 1.)
                    * 255.)
                    .clamp(0., 255.) as u8
            })
            .collect();
        let mut markers = vec![0i32; h * w];
        for y in (scale / 2..h).step_by(scale) {
            for x in (scale / 2..w).step_by(scale) {
                markers[y * w + x] = grid[y * w + x];
            }
        }
        let cv = py.import("cv2")?;
        let markers = array(py, &markers, vec![h, w], "int32")?;
        let image = cv.getattr("cvtColor")?.call1((
            array(py, &surface, vec![h, w], "uint8")?,
            cv.getattr("COLOR_GRAY2BGR")?,
        ))?;
        cv.getattr("watershed")?.call1((image, &markers))?;
        let mut values = data::<i32>(py, &markers, "int32")?;
        for v in &mut values {
            *v = (*v).max(0);
        }
        let kernel = array(py, &[1u8; 9], vec![3, 3], "uint8")?;
        for _ in 0..2 {
            if !values.contains(&0) {
                break;
            }
            let floats: Vec<f32> = values.iter().map(|v| *v as f32).collect();
            let grown = cv
                .getattr("dilate")?
                .call1((array(py, &floats, vec![h, w], "float32")?, &kernel))?;
            let grown = data::<f32>(py, &grown, "float32")?;
            for i in 0..values.len() {
                if values[i] == 0 {
                    values[i] = grown[i] as i32;
                }
            }
        }
        let mut unique = values
            .iter()
            .copied()
            .filter(|v| *v > 0)
            .collect::<Vec<_>>();
        unique.sort_unstable();
        unique.dedup();
        let mut remap = vec![0i32; values.iter().copied().max().unwrap_or(0) as usize + 1];
        for (i, label) in unique.iter().enumerate() {
            remap[*label as usize] = i as i32 + 1;
        }
        for value in &mut values {
            *value = remap[*value as usize];
        }
        array(py, &values, vec![h, w], "int32")?
    };
    let minimum = py
        .import("builtins")?
        .getattr("int")?
        .call1((parameters.call_method1("get", ("minimum_atomic_region_area", 6))?,))?
        .extract()?;
    super::graph_absorb_regions(py, labels, minimum)
}
#[pyfunction]
pub fn graph_aggregate<'py>(
    py: Python<'py>,
    pairs: Bound<'py, PyAny>,
    boundary: Bound<'py, PyAny>,
    rim: Bound<'py, PyAny>,
    persistence: Bound<'py, PyAny>,
    diagonal: Bound<'py, PyAny>,
) -> PyResult<AffinitySamples<'py>> {
    let values = data::<i64>(py, &pairs, "int64")?;
    if values.is_empty() {
        return Ok((pairs, boundary, rim, persistence, diagonal));
    }
    if values.len() % 2 != 0 {
        return Err(PyValueError::new_err("Affinity pairs need two columns"));
    }
    let n = values.len() / 2;
    let mut starts = vec![0i64];
    for i in 1..n {
        if values[2 * i] != values[2 * i - 2] || values[2 * i + 1] != values[2 * i - 1] {
            starts.push(i as i64);
        }
    }
    let mut counts = vec![];
    for i in 0..starts.len() {
        counts.push(
            (if i + 1 < starts.len() {
                starts[i + 1] as usize
            } else {
                n
            } - starts[i] as usize) as f32,
        );
    }
    let np = py.import("numpy")?;
    let start = array(py, &starts, vec![starts.len()], "int64")?;
    let counts = array(py, &counts, vec![counts.len()], "float32")?;
    let reduce = np.getattr("add")?.getattr("reduceat")?;
    let b = reduce
        .call1((boundary, &start))?
        .call_method1("__truediv__", (&counts,))?;
    let r = reduce
        .call1((rim, &start))?
        .call_method1("__truediv__", (&counts,))?;
    let p = reduce
        .call1((persistence, &start))?
        .call_method1("__truediv__", (&counts,))?;
    let d = np
        .getattr("minimum")?
        .getattr("reduceat")?
        .call1((diagonal.call_method1("astype", ("uint8",))?, &start))?
        .call_method1("astype", ("bool",))?;
    Ok((pairs.get_item(start)?, b, r, p, d))
}
#[pyfunction]
pub fn graph_build_affinity<'py>(
    py: Python<'py>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let timer = py.import("time")?.getattr("perf_counter")?;
    let started: f64 = timer.call0()?.extract()?;
    let domain = parameters
        .call_method1("get", ("graph_domain", "atomic_regions"))?
        .str()?
        .to_str()?
        .to_string();
    let module = py.import("contour.vision.metal_recovery.signed_graph")?;
    let labels = if domain == "pixels" {
        module.getattr("_pixel_partition")?.call1((&features,))?
    } else {
        graph_atomic_partition(py, features.clone(), parameters.clone())?
    };
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    let label_values = data::<i32>(py, &labels, "int32")?;
    let count = label_values
        .iter()
        .max()
        .ok_or_else(|| {
            PyValueError::new_err(
                "zero-size array to reduction operation maximum which has no identity",
            )
        })?
        .max(&0)
        .to_owned() as usize
        + 1;
    let mut areas = vec![0i64; count];
    for label in &label_values {
        areas[*label as usize] += 1;
    }
    let gray = features
        .getattr("denoised")?
        .call_method1("astype", ("float32",))?
        .call_method1("__truediv__", (255.,))?;
    let mean =
        |v: Bound<'py, PyAny>| graph_region_mean(py, v, labels.clone(), count as i64, "float32");
    let intensity = mean(gray)?;
    let contrast = mean(features.getattr("local_contrast")?)?;
    let coherence = mean(features.getattr("orientation_coherence")?)?;
    let core = mean(features.getattr("core_evidence")?)?;
    let substrate = mean(features.getattr("substrate_evidence")?)?;
    let np = py.import("numpy")?;
    let angles = features
        .getattr("orientation")?
        .call_method1("__rmul__", (2.,))?;
    let cosine = mean(np.getattr("cos")?.call1((&angles,))?)?;
    let sine = mean(np.getattr("sin")?.call1((angles,))?)?;
    let orientation = np
        .getattr("arctan2")?
        .call1((sine, cosine))?
        .call_method1("astype", ("float32",))?
        .call_method1("__rmul__", (0.5,))?;
    let x: Vec<f32> = (0..h * w).map(|i| (i % w) as f32).collect();
    let y: Vec<f32> = (0..h * w).map(|i| (i / w) as f32).collect();
    let mx = mean(array(py, &x, vec![h, w], "float32")?)?;
    let my = mean(array(py, &y, vec![h, w], "float32")?)?;
    let mx = data::<f32>(py, &mx, "float32")?;
    let my = data::<f32>(py, &my, "float32")?;
    let centroids: Vec<f32> = mx.iter().zip(my).flat_map(|(a, b)| [*a, b]).collect();
    let connectivity = if parameters
        .call_method1("get", ("connectivity", "4"))?
        .str()?
        .to_str()?
        == "8"
    {
        8
    } else {
        4
    };
    let (pairs, boundary, rim, persistence, diagonal) =
        graph_edge_samples(py, labels.clone(), features.clone(), connectivity)?;
    let (pairs, boundary, rim, persistence, diagonal) =
        graph_aggregate(py, pairs, boundary, rim, persistence, diagonal)?;
    let pairs_values = data::<i64>(py, &pairs, "int64")?;
    let edge_count = pairs_values.len() / 2;
    let eu: Vec<i32> = pairs_values.chunks_exact(2).map(|v| v[0] as i32).collect();
    let ev: Vec<i32> = pairs_values.chunks_exact(2).map(|v| v[1] as i32).collect();
    let intens = data::<f32>(py, &intensity, "float32")?;
    let contr = data::<f32>(py, &contrast, "float32")?;
    let ori = data::<f32>(py, &orientation, "float32")?;
    let coh = data::<f32>(py, &coherence, "float32")?;
    let cores = data::<f32>(py, &core, "float32")?;
    let subs = data::<f32>(py, &substrate, "float32")?;
    let boundary = data::<f32>(py, &boundary, "float32")?;
    let rims = data::<f32>(py, &rim, "float32")?;
    let pers = data::<f32>(py, &persistence, "float32")?;
    let temperature = parameter(&parameters, "affinity_temperature", 1.)?.max(0.05);
    let mut ai = vec![];
    let mut ac = vec![];
    let mut ao = vec![];
    for i in 0..edge_count {
        let (a, b) = (eu[i] as usize, ev[i] as usize);
        ai.push(-(intens[a] - intens[b]).abs() / (0.12 * temperature) as f32);
        ac.push(-(contr[a] - contr[b]).abs() / (0.15 * temperature) as f32);
        ao.push(2. * (ori[a] - ori[b]));
    }
    let ai = data::<f32>(
        py,
        &np.getattr("exp")?
            .call1((array(py, &ai, vec![edge_count], "float32")?,))?,
        "float32",
    )?;
    let ac = data::<f32>(
        py,
        &np.getattr("exp")?
            .call1((array(py, &ac, vec![edge_count], "float32")?,))?,
        "float32",
    )?;
    let ao = data::<f32>(
        py,
        &np.getattr("cos")?
            .call1((array(py, &ao, vec![edge_count], "float32")?,))?,
        "float32",
    )?;
    let attraction_weights = [
        parameter(&parameters, "intensity_attraction_weight", 1.)?,
        parameter(&parameters, "local_contrast_attraction_weight", 0.55)?,
        parameter(&parameters, "orientation_attraction_weight", 0.5)?,
        parameter(&parameters, "core_attraction_weight", 0.8)?,
    ];
    let repulsion_weights = [
        parameter(&parameters, "boundary_repulsion_weight", 1.25)?,
        parameter(&parameters, "rim_repulsion_weight", 0.8)?,
        parameter(&parameters, "oriented_boundary_repulsion_weight", 0.7)?,
    ];
    let mut at = vec![0f32; 4 * edge_count];
    let mut rt = vec![0f32; 3 * edge_count];
    for i in 0..edge_count {
        let (a, b) = (eu[i] as usize, ev[i] as usize);
        let orient = (0.5 + 0.5 * ao[i]) * coh[a].min(coh[b]);
        let continuity = cores[a].max(cores[b]) * (1. - (cores[a] - cores[b]).abs());
        let conflict = (((cores[a] - subs[a]) - (cores[b] - subs[b])).abs() * 0.5).clamp(0., 1.);
        at[i] = attraction_weights[0] as f32 * ai[i];
        at[edge_count + i] = attraction_weights[1] as f32 * ac[i];
        at[2 * edge_count + i] = attraction_weights[2] as f32 * orient;
        at[3 * edge_count + i] = attraction_weights[3] as f32 * continuity;
        rt[i] = repulsion_weights[0] as f32 * boundary[i].max(conflict);
        rt[edge_count + i] = repulsion_weights[1] as f32 * rims[i];
        rt[2 * edge_count + i] = repulsion_weights[2] as f32 * pers[i];
    }
    let kw = pyo3::types::PyDict::new(py);
    kw.set_item("axis", 0)?;
    let attraction =
        array(py, &at, vec![4, edge_count], "float32")?.call_method("sum", (), Some(&kw))?;
    let repulsion =
        array(py, &rt, vec![3, edge_count], "float32")?.call_method("sum", (), Some(&kw))?;
    let mut a = data::<f32>(py, &attraction, "float32")?;
    let mut r = data::<f32>(py, &repulsion, "float32")?;
    if parameters
        .call_method1("get", ("affinity_normalization", "weighted_mean"))?
        .str()?
        .to_str()?
        == "weighted_sum"
    {
        let mut joined = a.clone();
        joined.extend(&r);
        let scale = np
            .getattr("percentile")?
            .call1((array(py, &joined, vec![joined.len()], "float32")?, 99.))?
            .extract::<f64>()?
            .max(1e-6) as f32;
        for v in &mut a {
            *v = (*v / scale).clamp(0., 1.);
        }
        for v in &mut r {
            *v = (*v / scale).clamp(0., 1.);
        }
    } else {
        let wa = attraction_weights.iter().sum::<f64>().max(1e-6) as f32;
        let wr = repulsion_weights.iter().sum::<f64>().max(1e-6) as f32;
        for v in &mut a {
            *v /= wa;
        }
        for v in &mut r {
            *v /= wr;
        }
    }
    let min_a = parameter(&parameters, "minimum_attractive_confidence", 0.52)? as f32;
    let min_r = parameter(&parameters, "minimum_repulsive_confidence", 0.52)? as f32;
    for v in &mut a {
        if v.is_nan() || min_a.is_nan() || *v < min_a {
            *v = 0.;
        }
    }
    for v in &mut r {
        if v.is_nan() || min_r.is_nan() || *v < min_r {
            *v = 0.;
        }
    }
    let attraction = array(py, &a, vec![edge_count], "float32")?;
    let repulsion = array(py, &r, vec![edge_count], "float32")?;
    let attraction_map = graph_edge_debug(py, labels.clone(), pairs.clone(), attraction.clone())?;
    let repulsion_map = graph_edge_debug(py, labels.clone(), pairs, repulsion.clone())?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("pixel_labels", labels)?;
    kwargs.set_item("edge_u", array(py, &eu, vec![edge_count], "int32")?)?;
    kwargs.set_item("edge_v", array(py, &ev, vec![edge_count], "int32")?)?;
    kwargs.set_item("edge_diagonal_only", diagonal)?;
    kwargs.set_item("attraction", attraction)?;
    kwargs.set_item("repulsion", repulsion)?;
    kwargs.set_item("node_area", array(py, &areas, vec![count], "int64")?)?;
    for (name, value) in [
        ("node_intensity", intensity),
        ("node_contrast", contrast),
        ("node_orientation", orientation),
        ("node_coherence", coherence),
        ("node_core", core),
        ("node_substrate", substrate),
    ] {
        kwargs.set_item(name, value)?;
    }
    kwargs.set_item(
        "node_centroids",
        array(py, &centroids, vec![count, 2], "float32")?,
    )?;
    kwargs.set_item("attraction_map", attraction_map)?;
    kwargs.set_item("repulsion_map", repulsion_map)?;
    kwargs.set_item(
        "build_time_ms",
        (timer.call0()?.extract::<f64>()? - started) * 1000.,
    )?;
    module
        .getattr("SignedAffinityGraph")?
        .call((), Some(&kwargs))
}
