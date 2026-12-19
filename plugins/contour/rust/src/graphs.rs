type AgglomerationOptions = (String, f64, Option<f64>, i64, Option<f64>);
type GraphEdges<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
mod affinity;
mod bsr;
mod costs;
mod lifted;
mod material;
mod rims;
mod separator;
mod solver;
mod watershed;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
pub fn data<T: Element + Copy>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    dtype: &str,
) -> PyResult<Vec<T>> {
    let kw = PyDict::new(py);
    kw.set_item("dtype", dtype)?;
    let a = py
        .import("numpy")?
        .getattr("asarray")?
        .call((value,), Some(&kw))?;
    PyBuffer::<T>::get(&a)?.to_vec(py)
}
pub fn array<'py, T: Element + Copy>(
    py: Python<'py>,
    values: &[T],
    shape: Vec<usize>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    kw.set_item("dtype", dtype)?;
    let out = py
        .import("numpy")?
        .getattr("empty")?
        .call((shape,), Some(&kw))?;
    let buffer = PyBuffer::<T>::get(&out)?;
    let cells = buffer
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected a contiguous writable array"))?;
    if cells.len() != values.len() {
        return Err(PyValueError::new_err("Array shape differs from its values"));
    }
    for (cell, value) in cells.iter().zip(values) {
        cell.set(*value);
    }
    drop(buffer);
    Ok(out)
}
fn cancel(py: Python<'_>) -> PyResult<()> {
    py.import("contour.application.preview_cancellation")?
        .getattr("raise_if_preview_cancelled")?
        .call0()?;
    Ok(())
}
#[derive(Clone, Copy)]
struct Queue(f64, usize, usize);
impl PartialEq for Queue {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0 && self.1 == o.1 && self.2 == o.2
    }
}
impl Eq for Queue {}
impl PartialOrd for Queue {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Queue {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0)
            .then_with(|| o.1.cmp(&self.1))
            .then_with(|| o.2.cmp(&self.2))
    }
}
struct Dsu {
    parent: Vec<usize>,
    size: Vec<usize>,
}
impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }
    fn find(&mut self, mut v: usize) -> usize {
        let mut root = v;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[v] != v {
            let old = self.parent[v];
            self.parent[v] = root;
            v = old;
        }
        root
    }
    fn union(&mut self, a: usize, b: usize) -> (usize, usize) {
        let (mut a, mut b) = (self.find(a), self.find(b));
        if a == b {
            return (a, b);
        }
        if self.size[a] < self.size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        self.size[a] += self.size[b];
        (a, b)
    }
}
#[derive(Clone, Copy)]
struct Stats {
    attractive: f64,
    repulsive: f64,
    count: usize,
    max_a: f64,
    max_r: f64,
}
impl Stats {
    fn combine(self, b: Self) -> Self {
        Self {
            attractive: self.attractive + b.attractive,
            repulsive: self.repulsive + b.repulsive,
            count: self.count + b.count,
            max_a: self.max_a.max(b.max_a),
            max_r: self.max_r.max(b.max_r),
        }
    }
    fn score(self, criterion: &str) -> f64 {
        match criterion {
            "sum" => self.attractive - self.repulsive,
            "mutex_abs_max" => {
                if self.max_a >= self.max_r {
                    self.max_a
                } else {
                    -self.max_r
                }
            }
            _ => (self.attractive - self.repulsive) / self.count.max(1) as f64,
        }
    }
}
type BsrMerge = (usize, usize, usize, f64, i64);
type AgglomeratedBoundaries<'py> = (Bound<'py, PyAny>, Vec<BsrMerge>);
type MaterialPartition<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
#[pyfunction]
fn graph_agglomerate<'py>(
    py: Python<'py>,
    node_count: usize,
    edges: GraphEdges<'py>,
    options: AgglomerationOptions,
    initial_partition: Option<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, usize, bool)> {
    let (edge_u, edge_v, attraction, repulsion) = edges;
    let (
        criterion,
        minimum_score,
        maximum_repulsive_conflict,
        maximum_operations,
        time_limit_seconds,
    ) = options;
    let u = data::<i64>(py, &edge_u, "int64")?;
    let v = data::<i64>(py, &edge_v, "int64")?;
    let a = data::<f64>(py, &attraction, "float64")?;
    let r = data::<f64>(py, &repulsion, "float64")?;
    if u.len() != v.len() || u.len() != a.len() || u.len() != r.len() {
        return Err(PyValueError::new_err(
            "Graph edge arrays must have equal lengths",
        ));
    }
    let mut dsu = Dsu::new(node_count + 1);
    if let Some(initial) = initial_partition {
        let labels = data::<i64>(py, &initial, "int64")?;
        if node_count > 0 && labels.len() <= node_count {
            return Err(PyValueError::new_err("Initial partition omits graph nodes"));
        }
        let mut reps = HashMap::new();
        for (node, label) in labels.iter().enumerate().take(node_count + 1).skip(1) {
            let rep = *reps.entry(*label).or_insert(node);
            dsu.union(rep, node);
        }
    }
    let mut adjacency: Vec<HashMap<usize, Stats>> = vec![HashMap::new(); node_count + 1];
    let mut heap = BinaryHeap::new();
    for i in 0..u.len() {
        if u[i] < 1 || v[i] < 1 || u[i] as usize > node_count || v[i] as usize > node_count {
            return Err(PyValueError::new_err(
                "Graph edge endpoint is outside the node range",
            ));
        }
        let (left, right) = (dsu.find(u[i] as usize), dsu.find(v[i] as usize));
        if left == right {
            continue;
        }
        let stats = Stats {
            attractive: a[i],
            repulsive: r[i],
            count: 1,
            max_a: a[i],
            max_r: r[i],
        };
        let stats = adjacency[left]
            .get(&right)
            .map_or(stats, |old| old.combine(stats));
        adjacency[left].insert(right, stats);
        adjacency[right].insert(left, stats);
        heap.push(Queue(-stats.score(&criterion), left, right));
    }
    let started = std::time::Instant::now();
    let mut operations = 0usize;
    let mut stopped = false;
    while !heap.is_empty() && (operations as i64) < maximum_operations {
        if operations.is_multiple_of(512) {
            cancel(py)?;
        }
        if time_limit_seconds.is_some_and(|limit| started.elapsed().as_secs_f64() >= limit) {
            stopped = true;
            break;
        }
        let Queue(negative, first, second) = heap.pop().unwrap();
        let (left, right) = (dsu.find(first), dsu.find(second));
        if left == right {
            continue;
        }
        let Some(stats) = adjacency[left].get(&right).copied() else {
            continue;
        };
        let score = stats.score(&criterion);
        if (score + negative).abs() > 1e-7 {
            heap.push(Queue(-score, left, right));
            continue;
        }
        if score <= minimum_score {
            break;
        }
        let conflict = stats.repulsive / stats.count.max(1) as f64;
        if maximum_repulsive_conflict.is_some_and(|limit| conflict > limit) {
            adjacency[left].remove(&right);
            adjacency[right].remove(&left);
            continue;
        }
        let (root, absorbed) = dsu.union(left, right);
        let absorbed_edges = std::mem::take(&mut adjacency[absorbed]);
        adjacency[root].remove(&absorbed);
        for (neighbor, stats) in absorbed_edges {
            let other = dsu.find(neighbor);
            if other == root || other == absorbed {
                continue;
            }
            adjacency[other].remove(&absorbed);
            let combined = adjacency[root]
                .get(&other)
                .map_or(stats, |old| old.combine(stats));
            adjacency[root].insert(other, combined);
            adjacency[other].insert(root, combined);
            heap.push(Queue(-combined.score(&criterion), root, other));
        }
        operations += 1;
    }
    let mut roots = vec![0i32; node_count + 1];
    let mut mapping = HashMap::new();
    for (node, value) in roots.iter_mut().enumerate().skip(1) {
        let root = dsu.find(node);
        let next = mapping.len() as i32 + 1;
        *value = *mapping.entry(root).or_insert(next);
    }
    Ok((
        array(py, &roots, vec![roots.len()], "int32")?,
        operations,
        stopped,
    ))
}
#[pyfunction]
fn separator_thin<'py>(
    py: Python<'py>,
    separator: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w): (usize, usize) = separator.getattr("shape")?.extract()?;
    let values = data::<u8>(py, &separator.call_method1("__gt__", (0,))?, "uint8")?;
    let stride = w + 2;
    let mut image = vec![0u8; (h + 2) * stride];
    for y in 0..h {
        for x in 0..w {
            image[(y + 1) * stride + x + 1] = u8::from(values[y * w + x] > 0);
        }
    }
    for _ in 0..8.max(2 * (h + w)) {
        let mut changed = false;
        for step in [1, 2] {
            let mut remove = vec![];
            for y in 1..=h {
                for x in 1..=w {
                    let i = y * stride + x;
                    if image[i] != 1 {
                        continue;
                    }
                    let p = [
                        image[i - stride],
                        image[i - stride + 1],
                        image[i + 1],
                        image[i + stride + 1],
                        image[i + stride],
                        image[i + stride - 1],
                        image[i - 1],
                        image[i - stride - 1],
                    ];
                    let count: u8 = p.iter().sum();
                    let transitions = (0..8)
                        .filter(|j| p[*j] == 0 && p[(*j + 1) % 8] == 1)
                        .count();
                    let extra = if step == 1 {
                        p[0] * p[2] * p[4] == 0 && p[2] * p[4] * p[6] == 0
                    } else {
                        p[0] * p[2] * p[6] == 0 && p[0] * p[4] * p[6] == 0
                    };
                    if (2..=6).contains(&count) && transitions == 1 && extra {
                        remove.push(i);
                    }
                }
            }
            if !remove.is_empty() {
                changed = true;
                for i in remove {
                    image[i] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = vec![0u8; h * w];
    for y in 0..h {
        out[y * w..(y + 1) * w]
            .copy_from_slice(&image[(y + 1) * stride + 1..(y + 1) * stride + 1 + w]);
    }
    array(py, &out, vec![h, w], "uint8")?.call_method1("astype", ("bool",))
}

#[pyfunction]
fn graph_join_lifted<'py>(
    py: Python<'py>,
    local: GraphEdges<'py>,
    lifted: GraphEdges<'py>,
    weights: (f64, f64),
) -> PyResult<GraphEdges<'py>> {
    let np = py.import("numpy")?;
    let (u, v, a, r) = local;
    let (lu, lv, la, lr) = lifted;
    let join =
        |x: Bound<'py, PyAny>, y: Bound<'py, PyAny>| np.call_method1("concatenate", ((x, y),));
    Ok((
        join(u, lu)?,
        join(v, lv)?,
        join(a, la.call_method1("__mul__", (weights.0,))?)?,
        join(r, lr.call_method1("__mul__", (weights.1,))?)?,
    ))
}
#[pyfunction]
fn graph_split_costs<'py>(
    costs: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let np = costs.py().import("numpy")?;
    Ok((
        np.call_method1("maximum", (costs, 0.))?,
        np.call_method1("maximum", (costs.call_method0("__neg__")?, 0.))?,
    ))
}

#[pyfunction]
fn graph_partition_labels<'py>(
    graph: &Bound<'py, PyAny>,
    partition: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    partition
        .get_item(graph.getattr("pixel_labels")?)?
        .call_method1("astype", ("int32",))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rims::guarded_otsu_fallback, m)?)?;
    m.add_function(wrap_pyfunction!(solver::solve_native, m)?)?;
    m.add_function(wrap_pyfunction!(solver::solve_native_tiles, m)?)?;
    m.add_function(wrap_pyfunction!(graph_mutex_partition, m)?)?;
    m.add_function(wrap_pyfunction!(costs::separator_region_support, m)?)?;
    m.add_function(wrap_pyfunction!(rims::rim_fallback_diagnostic, m)?)?;
    m.add_function(wrap_pyfunction!(bsr::bsr_paint_levels, m)?)?;
    m.add_function(wrap_pyfunction!(graph_run_solver, m)?)?;
    m.add_function(wrap_pyfunction!(graph_positive_partition, m)?)?;
    m.add_function(wrap_pyfunction!(graph_finalize_partition, m)?)?;
    m.add_function(wrap_pyfunction!(costs::multicut_costs, m)?)?;
    m.add_function(wrap_pyfunction!(rims::paired_rim_core, m)?)?;
    m.add_function(wrap_pyfunction!(rims::recover_ribbons, m)?)?;
    m.add_function(wrap_pyfunction!(affinity::graph_atomic_partition, m)?)?;
    m.add_function(wrap_pyfunction!(affinity::graph_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(affinity::graph_build_affinity, m)?)?;
    m.add_function(wrap_pyfunction!(graph_partition_labels, m)?)?;
    m.add_function(wrap_pyfunction!(graph_join_lifted, m)?)?;
    m.add_function(wrap_pyfunction!(graph_split_costs, m)?)?;
    m.add_function(wrap_pyfunction!(bsr::bsr_build, m)?)?;
    m.add_function(wrap_pyfunction!(bsr::bsr_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(bsr::bsr_tangent_bins, m)?)?;
    m.add_function(wrap_pyfunction!(bsr::bsr_boundary_records, m)?)?;
    m.add_function(wrap_pyfunction!(watershed::oriented_channels, m)?)?;
    m.add_function(wrap_pyfunction!(watershed::oriented_partition, m)?)?;
    m.add_function(wrap_pyfunction!(costs::directional_support, m)?)?;
    m.add_function(wrap_pyfunction!(costs::separator_probability, m)?)?;
    m.add_function(wrap_pyfunction!(costs::interaction_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(costs::shift_for_start, m)?)?;
    m.add_function(wrap_pyfunction!(costs::line_minimum, m)?)?;
    m.add_function(wrap_pyfunction!(costs::native_costs, m)?)?;
    m.add_function(wrap_pyfunction!(watershed::graph_line_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(watershed::graph_filter_markers, m)?)?;
    m.add_function(wrap_pyfunction!(watershed::separator_filter_short, m)?)?;
    m.add_function(wrap_pyfunction!(affinity::graph_region_mean, m)?)?;
    m.add_function(wrap_pyfunction!(affinity::graph_edge_samples, m)?)?;
    m.add_function(wrap_pyfunction!(affinity::graph_edge_debug, m)?)?;
    m.add_function(wrap_pyfunction!(lifted::graph_lifted, m)?)?;
    m.add_function(wrap_pyfunction!(separator::separator_project, m)?)?;
    m.add_function(wrap_pyfunction!(material::graph_classify_material, m)?)?;
    m.add_function(wrap_pyfunction!(graph_mutex, m)?)?;
    m.add_function(wrap_pyfunction!(separator_assign, m)?)?;
    m.add_function(wrap_pyfunction!(graph_absorb_regions, m)?)?;
    m.add_function(wrap_pyfunction!(bsr_agglomerate, m)?)?;
    m.add_function(wrap_pyfunction!(bsr_cut, m)?)?;
    m.add_function(wrap_pyfunction!(graph_agglomerate, m)?)?;
    m.add_function(wrap_pyfunction!(separator_thin, m)?)?;
    m.add_function(wrap_pyfunction!(separator_partition, m)?)?;
    Ok(())
}

// BSR hierarchy adaptation derived from contours2ucm.m and ucm_mean_pb.cpp,
// Pablo Arbelaez and contributors (2009-2010), AGPL-3.0-or-later.
// See plugins/contour/THIRD_PARTY_NOTICES.md.
#[derive(Clone)]
struct Boundary {
    total: f64,
    length: f64,
    edges: Vec<usize>,
}
#[pyfunction]
fn bsr_agglomerate<'py>(
    py: Python<'py>,
    pairs: Bound<'py, PyAny>,
    totals_lengths: Bound<'py, PyAny>,
    areas: Bound<'py, PyAny>,
) -> PyResult<AgglomeratedBoundaries<'py>> {
    let pairs = data::<i64>(py, &pairs, "int64")?;
    let records = data::<f64>(py, &totals_lengths, "float64")?;
    let mut areas = data::<i64>(py, &areas, "int64")?;
    if pairs.len() % 2 != 0 || pairs.len() != records.len() {
        return Err(PyValueError::new_err(
            "Boundary pairs and records have incompatible shapes",
        ));
    }
    let mut active = vec![true; areas.len()];
    if !active.is_empty() {
        active[0] = false;
    }
    let mut neighbors: Vec<HashMap<usize, Boundary>> = vec![HashMap::new(); areas.len()];
    let mut queue = BinaryHeap::new();
    for edge in 0..pairs.len() / 2 {
        let a = pairs[2 * edge];
        let b = pairs[2 * edge + 1];
        if a < 1 || b < 1 || a as usize >= areas.len() || b as usize >= areas.len() {
            return Err(PyValueError::new_err(
                "Boundary label is outside the region range",
            ));
        }
        let (a, b) = (a as usize, b as usize);
        let (total, length) = (records[2 * edge], records[2 * edge + 1]);
        let record = Boundary {
            total,
            length,
            edges: vec![edge],
        };
        neighbors[a].insert(b, record.clone());
        neighbors[b].insert(a, record);
        queue.push(Queue(total / length, a, b));
    }
    let mut levels = vec![0f64; pairs.len() / 2];
    let mut hierarchy = vec![];
    let mut current = 0f64;
    while let Some(Queue(queued, first, second)) = queue.pop() {
        if hierarchy.len() % 1024 == 0 {
            cancel(py)?;
        }
        if !active[first] || !active[second] {
            continue;
        }
        let Some(record) = neighbors[first].get(&second).cloned() else {
            continue;
        };
        let energy = record.total / record.length.max(1.);
        if !(queued == energy || (queued - energy).abs() <= 1e-12) {
            continue;
        }
        current = current.max(energy);
        let father = first.max(second);
        let son = first.min(second);
        for edge in record.edges {
            levels[edge] = current;
        }
        hierarchy.push((first, second, father, current, areas[first] + areas[second]));
        neighbors[father].remove(&son);
        neighbors[son].remove(&father);
        let son_edges = std::mem::take(&mut neighbors[son]);
        for (other, record) in son_edges {
            neighbors[other].remove(&son);
            if !active[other] || other == father {
                continue;
            }
            let merged = if let Some(old) = neighbors[father].get(&other) {
                let mut edges = old.edges.clone();
                edges.extend(record.edges);
                Boundary {
                    total: old.total + record.total,
                    length: old.length + record.length,
                    edges,
                }
            } else {
                record
            };
            let energy = merged.total / merged.length.max(1.);
            neighbors[father].insert(other, merged.clone());
            neighbors[other].insert(father, merged);
            queue.push(Queue(energy, father.min(other), father.max(other)));
        }
        active[son] = false;
        areas[father] += areas[son];
    }
    Ok((
        array(py, &levels, vec![levels.len()], "float64")?,
        hierarchy,
    ))
}
#[pyfunction]
fn bsr_cut<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    hierarchy: Bound<'py, PyAny>,
    level: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = labels.getattr("shape")?.extract()?;
    let labels = data::<i32>(py, &labels, "int32")?;
    let maximum = *labels.iter().max().ok_or_else(|| {
        PyValueError::new_err(
            "zero-size array to reduction operation maximum which has no identity",
        )
    })?;
    if maximum < 0 {
        return Err(PyValueError::new_err("negative dimensions are not allowed"));
    }
    let mut dsu = Dsu::new(maximum as usize + 1);
    for merge in hierarchy.try_iter()? {
        let merge = merge?;
        if merge.get_item("saliency")?.extract::<f64>()? > level {
            break;
        }
        let a: usize = merge.get_item("left")?.extract()?;
        let b: usize = merge.get_item("right")?.extract()?;
        if a >= dsu.parent.len() || b >= dsu.parent.len() {
            return Err(PyValueError::new_err(
                "Hierarchy label outside the partition",
            ));
        }
        let (a, b) = (dsu.find(a), dsu.find(b));
        if a != b {
            dsu.parent[a.min(b)] = a.max(b);
        }
    }
    let mut roots = vec![0usize; maximum as usize + 1];
    for (label, root) in roots.iter_mut().enumerate().skip(1) {
        *root = dsu.find(label);
    }
    let mut unique = roots[1..].to_vec();
    unique.sort_unstable();
    unique.dedup();
    let mut remap = vec![0i32; roots.len()];
    for (i, root) in unique.into_iter().enumerate() {
        remap[root] = i as i32 + 1;
    }
    let out: Vec<i32> = labels
        .into_iter()
        .map(|v| remap[roots[v.max(0) as usize]])
        .collect();
    array(py, &out, shape, "int32")
}

#[pyfunction]
fn graph_mutex<'py>(
    node_count: usize,
    first: Bound<'py, PyAny>,
    second: Bound<'py, PyAny>,
    kinds: Bound<'py, PyAny>,
    weights: Bound<'py, PyAny>,
    order: Bound<'py, PyAny>,
    minimum_mutex: f64,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = first.py();
    use std::collections::HashSet;
    let first = data::<i64>(py, &first, "int64")?;
    let second = data::<i64>(py, &second, "int64")?;
    let kinds = data::<u8>(py, &kinds, "uint8")?;
    let weights = data::<f64>(py, &weights, "float64")?;
    let order = data::<i64>(py, &order, "int64")?;
    if first.len() != second.len() || first.len() != kinds.len() || first.len() != weights.len() {
        return Err(PyValueError::new_err(
            "Mutex edge arrays must have equal lengths",
        ));
    }
    let mut dsu = Dsu::new(node_count + 1);
    let mut mutex = vec![HashSet::new(); node_count + 1];
    let mut processed = 0usize;
    for i in order {
        if processed.is_multiple_of(1024) {
            cancel(py)?;
        }
        if i < 0 || i as usize >= first.len() {
            return Err(PyValueError::new_err(
                "Mutex edge ordering index is outside the graph",
            ));
        }
        let i = i as usize;
        if first[i] < 1
            || second[i] < 1
            || first[i] as usize > node_count
            || second[i] as usize > node_count
        {
            return Err(PyValueError::new_err("Mutex endpoint outside the graph"));
        }
        let (left, right) = (dsu.find(first[i] as usize), dsu.find(second[i] as usize));
        if left == right {
            continue;
        }
        if kinds[i] == 1 {
            if weights[i] < minimum_mutex {
                continue;
            }
            mutex[left].insert(right);
            mutex[right].insert(left);
            processed += 1;
            continue;
        }
        if mutex[left].contains(&right) || mutex[right].contains(&left) {
            continue;
        }
        let (root, absorbed) = dsu.union(left, right);
        let combined: HashSet<usize> = mutex[root].union(&mutex[absorbed]).copied().collect();
        let mut merged = HashSet::new();
        for item in combined {
            let item = dsu.find(item);
            if item != root && item != absorbed {
                merged.insert(item);
            }
        }
        mutex[root] = merged.clone();
        mutex[absorbed].clear();
        for other in merged {
            let other = dsu.find(other);
            mutex[other].remove(&absorbed);
            mutex[other].remove(&left);
            mutex[other].remove(&right);
            mutex[other].insert(root);
        }
        processed += 1;
    }
    let mut roots = vec![0i32; node_count + 1];
    let mut mapping = HashMap::new();
    for (node, value) in roots.iter_mut().enumerate().skip(1) {
        if node.is_multiple_of(128) {
            cancel(py)?;
        }
        let root = dsu.find(node);
        let next = mapping.len() as i32 + 1;
        *value = *mapping.entry(root).or_insert(next);
    }
    Ok((array(py, &roots, vec![roots.len()], "int32")?, processed))
}
#[pyfunction]
fn separator_assign<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    native: Bound<'py, PyAny>,
    thin: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    if !native.getattr("shape")?.eq(labels.getattr("shape")?)?
        || !thin.getattr("shape")?.eq(labels.getattr("shape")?)?
    {
        return Err(PyValueError::new_err("Separator and label shapes differ"));
    }
    let mut owners = data::<i32>(py, &labels, "int32")?;
    let native = data::<u8>(py, &native, "uint8")?;
    let thin = data::<u8>(py, &thin, "uint8")?;
    if owners.len() != native.len() || owners.len() != thin.len() {
        return Err(PyValueError::new_err("Separator and label shapes differ"));
    }
    for i in 0..owners.len() {
        if thin[i] != 0 {
            owners[i] = 0;
        }
    }
    for _ in 0..(h + w).max(1) {
        let mut updates = vec![];
        for i in 0..owners.len() {
            if native[i] == 0 || thin[i] != 0 || owners[i] != 0 {
                continue;
            }
            let (y, x) = (i / w, i % w);
            let mut best = 0;
            for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let (yy, xx) = (y as isize + dy, x as isize + dx);
                if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                    let value = owners[yy as usize * w + xx as usize];
                    if value > 0 && (best == 0 || value < best) {
                        best = value;
                    }
                }
            }
            if best > 0 {
                updates.push((i, best));
            }
        }
        if updates.is_empty() {
            break;
        }
        for (i, v) in updates {
            owners[i] = v;
        }
    }
    array(py, &owners, vec![h, w], "int32")
}
#[pyfunction]
fn separator_partition<'py>(
    py: Python<'py>,
    raw: Bound<'py, PyAny>,
    length: i64,
    area: i64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let native = watershed::separator_filter_short(py, raw, length)?;
    let thin = separator_thin(py, native.clone())?;
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let options = PyDict::new(py);
    options.set_item("connectivity", 4)?;
    let background = np
        .call_method1("logical_not", (&native,))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let labels = cv
        .call_method("connectedComponents", (background,), Some(&options))?
        .get_item(1)?;
    let assigned = separator_assign(py, labels, native, thin.clone())?;
    Ok((graph_absorb_regions(py, assigned, area)?, thin))
}

#[pyfunction]
fn graph_absorb_regions<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    minimum_area: i64,
) -> PyResult<Bound<'py, PyAny>> {
    use std::collections::HashSet;
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    let mut result = data::<i32>(py, &labels, "int32")?;
    if minimum_area <= 1 {
        return array(py, &result, vec![h, w], "int32");
    }
    if result.is_empty() {
        return Err(PyValueError::new_err(
            "zero-size array to reduction operation maximum which has no identity",
        ));
    }
    if result.iter().any(|v| *v < 0) {
        return Err(PyValueError::new_err(
            "'list' argument must have no negative elements",
        ));
    }
    // Compact sparse external IDs before allocating tables. Preserve the
    // original numeric order, which also breaks ties between neighbours.
    let mut maximum = result.iter().copied().max().unwrap_or(0) as usize;
    if maximum > result.len() {
        let mut ids: Vec<_> = result.iter().copied().filter(|v| *v > 0).collect();
        ids.sort_unstable();
        ids.dedup();
        maximum = ids.len();
        for v in result.iter_mut().filter(|v| **v > 0) {
            *v = ids.partition_point(|id| id < v) as i32 + 1;
        }
    }
    let mut areas = vec![0usize; maximum + 1];
    for &v in &result {
        areas[v as usize] += 1;
    }
    // Avoid scanning the entire frame for each small region. A later
    // region may already have absorbed pixels when its turn arrives.
    let mut small = std::collections::BTreeMap::<i32, Vec<usize>>::new();
    for (index, &v) in result.iter().enumerate() {
        if v > 0 && (areas[v as usize] as i64) < minimum_area {
            small.entry(v).or_default().push(index);
        }
    }
    while let Some((label, region)) = small.pop_first() {
        let mut neighbors = HashSet::new();
        for i in &region {
            let (y, x) = (i / w, i % w);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (yy, xx) = (y as isize + dy, x as isize + dx);
                    if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                        let j = yy as usize * w + xx as usize;
                        if result[j] > 0 && result[j] != label {
                            neighbors.insert(j);
                        }
                    }
                }
            }
        }
        let mut counts = HashMap::new();
        for i in neighbors {
            *counts.entry(result[i]).or_insert(0usize) += 1;
        }
        let best = counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        if let Some((value, _)) = best {
            for &i in &region {
                result[i] = value;
            }
            if let Some(next) = small.get_mut(&value) {
                next.extend(region);
            }
        }
    }
    areas.fill(0);
    for &v in &result {
        areas[v as usize] += 1;
    }
    let mut next = 1;
    for area in areas.iter_mut().skip(1) {
        if *area > 0 {
            *area = next;
            next += 1;
        }
    }
    areas[0] = 0;
    for v in &mut result {
        *v = areas[*v as usize] as i32;
    }
    array(py, &result, vec![h, w], "int32")
}

#[pyfunction]
fn graph_positive_partition<'py>(
    py: Python<'py>,
    node_count: usize,
    edge_u: Bound<'py, PyAny>,
    edge_v: Bound<'py, PyAny>,
    costs: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let u = data::<i64>(py, &edge_u, "int64")?;
    let v = data::<i64>(py, &edge_v, "int64")?;
    let c = data::<f64>(py, &costs, "float64")?;
    if u.len() != v.len() || u.len() != c.len() {
        return Err(PyValueError::new_err(
            "Positive-component edge arrays must have equal lengths",
        ));
    }
    let mut dsu = Dsu::new(node_count + 1);
    for i in 0..u.len() {
        if c[i] > 0. {
            if u[i] < 0 || v[i] < 0 || u[i] as usize > node_count || v[i] as usize > node_count {
                return Err(PyValueError::new_err(
                    "Positive-component endpoint outside graph",
                ));
            }
            dsu.union(u[i] as usize, v[i] as usize);
        }
    }
    let roots: Vec<i32> = (0..=node_count).map(|n| dsu.find(n) as i32).collect();
    array(py, &roots, vec![roots.len()], "int32")
}
#[pyfunction]
fn graph_finalize_partition<'py>(
    py: Python<'py>,
    graph: Bound<'py, PyAny>,
    partition: Bound<'py, PyAny>,
    features: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<MaterialPartition<'py>> {
    let labels = partition
        .get_item(graph.getattr("pixel_labels")?)?
        .call_method1("astype", ("int32",))?;
    let material =
        material::graph_classify_material(py, labels.clone(), features, parameters.clone())?;
    let source = material.getattr("mask")?;
    let shape: Vec<usize> = source.getattr("shape")?.extract()?;
    let mut mask = data::<u8>(py, &source, "uint8")?;
    let repulsion = data::<f32>(py, &graph.getattr("repulsion_map")?, "float32")?;
    if mask.len() != repulsion.len() {
        return Err(PyValueError::new_err(
            "Repulsion map dimensions differ from partition",
        ));
    }
    let threshold = py
        .import("builtins")?
        .getattr("float")?
        .call1((parameters.call_method1("get", ("minimum_repulsive_confidence", 0.52))?,))?
        .extract::<f64>()? as f32;
    for i in 0..mask.len() {
        if repulsion[i] >= threshold {
            mask[i] = 0;
        }
    }
    let binary: Vec<u8> = mask.iter().map(|v| u8::from(*v > 0)).collect();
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
    let kw = PyDict::new(py);
    kw.set_item("connectivity", connectivity)?;
    let consolidated = py
        .import("cv2")?
        .getattr("connectedComponents")?
        .call((array(py, &binary, shape.clone(), "uint8")?,), Some(&kw))?
        .get_item(1)?
        .call_method1("astype", ("int32",))?;
    Ok((
        labels,
        material,
        array(py, &mask, shape, "uint8")?,
        consolidated,
    ))
}

#[pyfunction]
fn graph_run_solver(solver: Bound<'_, PyAny>, maximum_iterations: i64) -> PyResult<i64> {
    let chunk = 4096;
    loop {
        cancel(solver.py())?;
        let previous: i64 = solver.call_method0("num_iter")?.extract()?;
        let remaining = if maximum_iterations <= 0 {
            chunk
        } else {
            chunk.min(maximum_iterations - previous)
        };
        if remaining <= 0 {
            return Ok(previous);
        }
        solver.call_method1("run", (remaining,))?;
        let current: i64 = solver.call_method0("num_iter")?.extract()?;
        if current - previous < remaining {
            return Ok(current);
        }
    }
}

#[pyfunction]
fn graph_mutex_partition<'py>(
    py: Python<'py>,
    graph: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
    lifted: Option<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let count: usize = graph.getattr("node_count")?.extract()?;
    let mut u = data::<i32>(py, &graph.getattr("edge_u")?, "int32")?;
    let mut v = data::<i32>(py, &graph.getattr("edge_v")?, "int32")?;
    let mut attraction = data::<f32>(py, &graph.getattr("attraction")?, "float32")?;
    let mut repulsion = data::<f32>(py, &graph.getattr("repulsion")?, "float32")?;
    let diagonal = data::<u8>(py, &graph.getattr("edge_diagonal_only")?, "uint8")?;
    let number = |key: &str, default: f64| -> PyResult<f64> {
        py.import("builtins")?
            .getattr("float")?
            .call1((parameters.call_method1("get", (key, default))?,))?
            .extract()
    };
    let wa = number("attractive_weight_scale", 1.)? as f32;
    let wr = number("mutex_weight_scale", 1.)? as f32;
    if [v.len(), attraction.len(), repulsion.len(), diagonal.len()]
        .iter()
        .any(|n| *n != u.len())
    {
        return Err(PyValueError::new_err(
            "Signed affinity edge arrays have different lengths",
        ));
    }
    let local = parameters
        .call_method1("get", ("attractive_neighborhood_offsets", "local"))?
        .str()?
        .to_str()?
        == "local";
    let margin = parameters
        .call_method1("get", ("edge_ordering", "descending_confidence"))?
        .str()?
        .to_str()?
        == "signed_margin";
    for i in 0..u.len() {
        attraction[i] *= wa;
        repulsion[i] *= wr;
        if local && diagonal[i] != 0 {
            attraction[i] = 0.;
        }
        if margin {
            let value = attraction[i] - repulsion[i];
            attraction[i] = if value.is_nan() { value } else { value.max(0.) };
            repulsion[i] = if value.is_nan() {
                value
            } else {
                (-value).max(0.)
            };
        }
    }
    if let Some(lifted) = lifted {
        let lu = data::<i32>(py, &lifted.get_item(0)?, "int32")?;
        let lv = data::<i32>(py, &lifted.get_item(1)?, "int32")?;
        let weights = data::<f32>(py, &lifted.get_item(2)?, "float32")?;
        if lu.len() != lv.len() || lu.len() != weights.len() {
            return Err(PyValueError::new_err(
                "Lifted mutex arrays have different lengths",
            ));
        }
        u.extend(lu);
        v.extend(lv);
        attraction.extend(std::iter::repeat_n(0., weights.len()));
        repulsion.extend(weights.iter().map(|v| v * wr));
    }
    let mut kinds = vec![];
    let mut weights = vec![];
    let mut first = vec![];
    let mut second = vec![];
    for kind in [0u8, 1u8] {
        let values = if kind == 0 { &attraction } else { &repulsion };
        for i in 0..u.len() {
            if values[i] > 0. {
                kinds.push(kind);
                weights.push(values[i]);
                first.push(u[i]);
                second.push(v[i]);
            }
        }
    }
    let n = weights.len();
    let kinds = array(py, &kinds, vec![n], "uint8")?;
    let weights = array(py, &weights, vec![n], "float32")?;
    let np = py.import("numpy")?;
    let order = np.getattr("lexsort")?.call1(((
        kinds.call_method0("__neg__")?,
        weights.call_method0("__neg__")?,
    ),))?;
    graph_mutex(
        count,
        array(py, &first, vec![n], "int32")?,
        array(py, &second, vec![n], "int32")?,
        kinds,
        weights,
        order,
        number("minimum_mutex_confidence", 0.55)?,
    )
}
