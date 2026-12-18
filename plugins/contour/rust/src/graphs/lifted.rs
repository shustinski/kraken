use super::{array, data};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;
fn int(p: &Bound<'_, PyAny>, key: &str, default: i64) -> PyResult<i64> {
    p.py()
        .import("builtins")?
        .getattr("int")?
        .call1((p.call_method1("get", (key, default))?,))?
        .extract()
}
fn float(p: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    p.py()
        .import("builtins")?
        .getattr("float")?
        .call1((p.call_method1("get", (key, default))?,))?
        .extract()
}
type LiftedRelations<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
#[pyfunction]
pub fn graph_lifted<'py>(
    py: Python<'py>,
    graph: Bound<'py, PyAny>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
    mutex_only: bool,
) -> PyResult<LiftedRelations<'py>> {
    let count: usize = graph.getattr("node_count")?.extract()?;
    let shape: Vec<usize> = features.getattr("gray")?.getattr("shape")?.extract()?;
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "float32")?;
    let debug = np.getattr("zeros")?.call((shape,), Some(&kw))?;
    let empty = || -> PyResult<_> {
        let i = array(py, &[] as &[i32], vec![0], "int32")?;
        let f = array(py, &[] as &[f32], vec![0], "float32")?;
        Ok((i.clone(), i, f.clone(), f, debug.clone()))
    };
    if count <= 1 {
        return empty();
    }
    let minimum = int(
        &parameters,
        "minimum_lifted_distance",
        if mutex_only { 2 } else { 4 },
    )?;
    let maximum = if mutex_only {
        int(&parameters, "long_range_mutex_distance", 8)?
    } else {
        int(&parameters, "maximum_lifted_distance", 24)?
    };
    let step = int(&parameters, "lifted_distance_step", minimum.max(1))?.max(1);
    let threshold = if mutex_only {
        float(&parameters, "minimum_mutex_confidence", 0.55)?
    } else {
        float(&parameters, "lifted_confidence_threshold", 0.6)?
    };
    let max_edges = if mutex_only {
        200000usize.min(count * 8) as i64
    } else {
        int(&parameters, "maximum_lifted_edges", 200000)?
    };
    let aligned = parameters
        .call_method1("get", ("orientation_aligned_lifted_edges", true))?
        .is_truthy()?
        || mutex_only;
    let labels_obj = graph.getattr("pixel_labels")?;
    let (h, w): (usize, usize) = labels_obj.getattr("shape")?.extract()?;
    let labels = data::<i32>(py, &labels_obj, "int32")?;
    let centroids = data::<f32>(py, &graph.getattr("node_centroids")?, "float32")?;
    if centroids.len() < 2 * (count + 1) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Graph centroids omit graph nodes",
        ));
    }
    let orientations = graph.getattr("node_orientation")?;
    let intensity = graph.getattr("node_intensity")?;
    let boundary = features.getattr("boundary_strength")?;
    let persistence = features.getattr("orientation_persistence")?;
    let same_trace = parameters
        .call_method1("get", ("same_trace_lifted_attraction", true))?
        .is_truthy()?;
    let cross_boundary = parameters
        .call_method1("get", ("cross_boundary_lifted_repulsion", true))?
        .is_truthy()?;
    let mut pairs: BTreeMap<(i32, i32), (f64, f64)> = BTreeMap::new();
    let pi = std::f64::consts::PI;
    for node in 1..=count {
        let (x, y) = (centroids[2 * node] as f64, centroids[2 * node + 1] as f64);
        let angle = orientations.get_item(node)?.extract::<f64>()? + 0.5 * pi;
        let directions = if aligned {
            vec![angle, angle + pi]
        } else {
            vec![0., pi / 2., pi, 3. * pi / 2.]
        };
        let mut distance = minimum;
        while distance <= maximum {
            for direction in &directions {
                let co: f64 = np.getattr("cos")?.call1((*direction,))?.extract()?;
                let si: f64 = np.getattr("sin")?.call1((*direction,))?.extract()?;
                let tx = (x + co * distance as f64).round_ties_even() as i64;
                let ty = (y + si * distance as f64).round_ties_even() as i64;
                if tx < 0 || tx >= w as i64 || ty < 0 || ty >= h as i64 {
                    continue;
                }
                let other = labels[ty as usize * w + tx as usize];
                if other <= 0 || other as usize == node {
                    continue;
                }
                let pair = ((node as i32).min(other), (node as i32).max(other));
                let difference = orientations
                    .get_item(node)?
                    .call_method1("__sub__", (orientations.get_item(other as usize)?,))?;
                let orientation = np
                    .getattr("cos")?
                    .call1((difference.call_method1("__rmul__", (2.0,))?,))?
                    .call_method1("__rmul__", (0.5,))?
                    .call_method1("__radd__", (0.5,))?
                    .extract::<f64>()?;
                let intensity_delta: f64 = intensity
                    .get_item(node)?
                    .call_method1("__sub__", (intensity.get_item(other as usize)?,))?
                    .extract()?;
                let intensity_similarity: f64 = np
                    .getattr("exp")?
                    .call1((-intensity_delta.abs() / 0.12,))?
                    .extract()?;
                let mx = ((x + tx as f64) * 0.5)
                    .round_ties_even()
                    .clamp(0., w as f64 - 1.) as usize;
                let my = ((y + ty as f64) * 0.5)
                    .round_ties_even()
                    .clamp(0., h as f64 - 1.) as usize;
                let crossed: f64 = boundary.get_item((my, mx))?.extract()?;
                let mut attractive = orientation * intensity_similarity * (1. - crossed);
                let mut repulsive: f64 = persistence
                    .get_item((my, mx))?
                    .call_method1("__rmul__", (0.5,))?
                    .call_method1("__radd__", (0.5,))?
                    .call_method1("__rmul__", (crossed,))?
                    .extract()?;
                if mutex_only || !same_trace {
                    attractive = 0.;
                }
                if !mutex_only && !cross_boundary {
                    repulsive = 0.;
                }
                if attractive.max(repulsive) < threshold {
                    continue;
                }
                pairs
                    .entry(pair)
                    .and_modify(|v| {
                        v.0 = v.0.max(attractive);
                        v.1 = v.1.max(repulsive);
                    })
                    .or_insert((attractive, repulsive));
                if pairs.len() as i64 >= max_edges {
                    break;
                }
            }
            if pairs.len() as i64 >= max_edges {
                break;
            }
            distance += step;
        }
        if pairs.len() as i64 >= max_edges {
            break;
        }
    }
    if pairs.is_empty() {
        return empty();
    }
    let mut u = vec![];
    let mut v = vec![];
    let mut attractive = vec![];
    let mut repulsive = vec![];
    for ((a, b), (wa, wr)) in pairs {
        u.push(a);
        v.push(b);
        attractive.push(wa as f32);
        repulsive.push(wr as f32);
    }
    let cv = py.import("cv2")?;
    for i in 0..u.len().min(10000) {
        let a = u[i] as usize;
        let b = v[i] as usize;
        let first = (
            (centroids[2 * a] as f64).round_ties_even() as i64,
            (centroids[2 * a + 1] as f64).round_ties_even() as i64,
        );
        let second = (
            (centroids[2 * b] as f64).round_ties_even() as i64,
            (centroids[2 * b + 1] as f64).round_ties_even() as i64,
        );
        cv.getattr("line")?.call1((
            &debug,
            first,
            second,
            attractive[i].max(repulsive[i]) as f64,
            1,
            cv.getattr("LINE_AA")?,
        ))?;
    }
    Ok((
        array(py, &u, vec![u.len()], "int32")?,
        array(py, &v, vec![v.len()], "int32")?,
        array(py, &attractive, vec![attractive.len()], "float32")?,
        array(py, &repulsive, vec![repulsive.len()], "float32")?,
        debug,
    ))
}
