use super::{cancel, costs, graph_run_solver};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};
type SolveResult<'py> = (Bound<'py, PyAny>, i64, Option<f64>, String);
type TileResult<'py> = (Bound<'py, PyAny>, i64, Option<f64>, String, f64, f64);
type TiledResult<'py> = (
    Bound<'py, PyAny>,
    i64,
    Option<f64>,
    String,
    usize,
    f64,
    f64,
    f64,
);
type Tile = (isize, isize, isize, isize, isize, isize, isize, isize);
fn integer(parameters: &Bound<'_, PyAny>, key: &str, default: i64) -> PyResult<i64> {
    parameters
        .py()
        .import("builtins")?
        .getattr("int")?
        .call1((parameters.call_method1("get", (key, default))?,))?
        .extract()
}
fn now(py: Python<'_>) -> PyResult<f64> {
    py.import("time")?
        .getattr("perf_counter")?
        .call0()?
        .extract()
}
#[pyfunction]
pub fn solve_native<'py>(
    py: Python<'py>,
    vertex: Bound<'py, PyAny>,
    offsets: Bound<'py, PyAny>,
    interactions: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<SolveResult<'py>> {
    let native = py
        .import("contour.vision.metal_recovery.graph_multi_separator")?
        .getattr("_native_backend")?
        .call0()?;
    let name = parameters
        .call_method1("get", ("solver", "greedy_separator_growing"))?
        .str()?
        .to_str()?
        .to_string();
    let maximum = integer(&parameters, "maximum_iterations", 0)?;
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "uintp")?;
    let shape = np
        .getattr("asarray")?
        .call((vertex.getattr("shape")?,), Some(&kw))?;
    let dtype = PyDict::new(py);
    dtype.set_item("dtype", "int32")?;
    if name == "greedy_separator_growing" {
        let (h, w): (usize, usize) = vertex.getattr("shape")?.extract()?;
        let stacked = np
            .getattr("concatenate")?
            .call1(((vertex.call_method1("reshape", ((1, h, w),))?, interactions),))?;
        let order = PyDict::new(py);
        order.set_item("order", "F")?;
        let costs = np
            .getattr("asfortranarray")?
            .call1((stacked,))?
            .call_method("ravel", (), Some(&order))?;
        let solver = native
            .getattr("GreedySeparatorGrowing2D")?
            .call1((shape, offsets, costs))?;
        let iterations = graph_run_solver(solver.clone(), maximum)?;
        let labels = np
            .getattr("asarray")?
            .call((solver.call_method0("vertex_labels")?,), Some(&dtype))?
            .call_method("reshape", (vertex.getattr("shape")?,), Some(&order))?;
        return Ok((labels, iterations, None, name));
    }
    let solver = native.getattr("GreedySeparatorShrinking")?.call0()?;
    solver.call_method1(
        "setup_grid",
        (
            shape,
            offsets.call_method0("ravel")?,
            np.getattr("ascontiguousarray")?
                .call1((&vertex,))?
                .call_method0("ravel")?,
            np.getattr("ascontiguousarray")?
                .call1((interactions,))?
                .call_method0("ravel")?,
        ),
    )?;
    let iterations = graph_run_solver(solver.clone(), maximum)?;
    let labels = np
        .getattr("asarray")?
        .call((solver.call_method0("vertex_labels")?,), Some(&dtype))?
        .call_method1("reshape", (vertex.getattr("shape")?,))?;
    Ok((
        labels,
        iterations,
        Some(solver.call_method0("objective")?.extract()?),
        name,
    ))
}
#[pyclass]
struct TileSolver {
    probability: Py<PyAny>,
    support: Py<PyAny>,
    parameters: Py<PyAny>,
}
#[pymethods]
impl TileSolver {
    fn __call__<'py>(&self, py: Python<'py>, tile: Tile) -> PyResult<TileResult<'py>> {
        cancel(py)?;
        let slices = (
            PySlice::new(py, tile.4, tile.5, 1),
            PySlice::new(py, tile.6, tile.7, 1),
        );
        let probability = self.probability.bind(py).get_item(slices.clone())?;
        let support = self.support.bind(py).get_item(slices)?;
        let started = now(py)?;
        let (vertex, offsets, interactions) =
            costs::native_costs(py, probability, support, self.parameters.bind(py).clone())?;
        let graph_ms = (now(py)? - started) * 1000.;
        let started = now(py)?;
        let (labels, iterations, objective, name) = solve_native(
            py,
            vertex,
            offsets,
            interactions,
            self.parameters.bind(py).clone(),
        )?;
        let solver_ms = (now(py)? - started) * 1000.;
        Ok((labels, iterations, objective, name, graph_ms, solver_ms))
    }
}
#[pyfunction]
pub fn solve_native_tiles<'py>(
    py: Python<'py>,
    probability: Bound<'py, PyAny>,
    support: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<TiledResult<'py>> {
    let (h, w): (isize, isize) = probability.getattr("shape")?.extract()?;
    let size = integer(&parameters, "solver_tile_size", 384)? as isize;
    let overlap = integer(&parameters, "solver_tile_overlap", 16)? as isize;
    if size <= 0 || (h <= size && w <= size) {
        let start = now(py)?;
        let (vertex, offsets, interactions) =
            costs::native_costs(py, probability, support, parameters.clone())?;
        let graph_ms = (now(py)? - start) * 1000.;
        let start = now(py)?;
        let (labels, iterations, objective, name) =
            solve_native(py, vertex, offsets, interactions, parameters)?;
        let solver_ms = (now(py)? - start) * 1000.;
        return Ok((
            labels.call_method1("__eq__", (0,))?,
            iterations,
            objective,
            name,
            1,
            graph_ms,
            solver_ms,
            graph_ms + solver_ms,
        ));
    }
    let overlap = overlap.min((size / 3).max(0));
    if overlap < 0 {
        return Err(PyValueError::new_err(
            "Solver tile overlap must be nonnegative",
        ));
    }
    let kw = PyDict::new(py);
    kw.set_item("dtype", "bool")?;
    let separator = py
        .import("numpy")?
        .getattr("zeros")?
        .call(((h, w),), Some(&kw))?;
    let mut tiles = vec![];
    for y0 in (0..h).step_by(size as usize) {
        let y1 = h.min(y0 + size);
        let ey0 = (y0 - overlap).max(0);
        let ey1 = h.min(y1 + overlap);
        for x0 in (0..w).step_by(size as usize) {
            let x1 = w.min(x0 + size);
            tiles.push((
                y0,
                y1,
                x0,
                x1,
                ey0,
                ey1,
                (x0 - overlap).max(0),
                w.min(x1 + overlap),
            ));
        }
    }
    let phase_start = now(py)?;
    let workers = (integer(&parameters, "solver_workers", 1)?.max(1) as usize).min(tiles.len());
    let solver = Py::new(
        py,
        TileSolver {
            probability: probability.unbind(),
            support: support.unbind(),
            parameters: parameters.clone().unbind(),
        },
    )?;
    let results: Vec<Bound<'py, PyAny>> = if workers == 1 {
        let mut results = vec![];
        for tile in &tiles {
            results.push(solver.bind(py).call1((*tile,))?);
        }
        results
    } else {
        let kw = PyDict::new(py);
        kw.set_item("max_workers", workers)?;
        kw.set_item("thread_name_prefix", "contour-msp")?;
        let executor = py
            .import("concurrent.futures")?
            .getattr("ThreadPoolExecutor")?
            .call((), Some(&kw))?;
        let result =
            (|| -> PyResult<Vec<Bound<'py, PyAny>>> {
                let copy_context = py.import("contextvars")?.getattr("copy_context")?;
                let mut futures = vec![];
                for tile in &tiles {
                    let context = copy_context.call0()?;
                    futures.push(executor.call_method1(
                        "submit",
                        (context.getattr("run")?, solver.bind(py), *tile),
                    )?);
                }
                futures
                    .into_iter()
                    .map(|future| future.call_method0("result"))
                    .collect()
            })();
        let shutdown = executor.call_method1("shutdown", (true,));
        match (result, shutdown) {
            (Ok(values), Ok(_)) => values,
            (Err(error), Ok(_)) => return Err(error),
            (Ok(_), Err(error)) => return Err(error),
            (Err(original), Err(error)) => {
                error.set_cause(py, Some(original));
                return Err(error);
            }
        }
    };
    let phase_ms = (now(py)? - phase_start) * 1000.;
    let mut iterations = 0i64;
    let mut objective = 0f64;
    let mut has_objective = true;
    let mut graph_ms = 0.;
    let mut solver_ms = 0.;
    let mut name = parameters
        .call_method1("get", ("solver", "greedy_separator_growing"))?
        .str()?
        .to_str()?
        .to_string();
    for (tile, result) in tiles.iter().zip(results) {
        let labels = result.get_item(0)?;
        let core = (
            PySlice::new(py, tile.0 - tile.4, tile.0 - tile.4 + tile.1 - tile.0, 1),
            PySlice::new(py, tile.2 - tile.6, tile.2 - tile.6 + tile.3 - tile.2, 1),
        );
        separator.set_item(
            (
                PySlice::new(py, tile.0, tile.1, 1),
                PySlice::new(py, tile.2, tile.3, 1),
            ),
            labels.get_item(core)?.call_method1("__eq__", (0,))?,
        )?;
        iterations += result.get_item(1)?.extract::<i64>()?;
        let value = result.get_item(2)?;
        if value.is_none() {
            has_objective = false;
        } else {
            objective += value.extract::<f64>()?;
        }
        name = result.get_item(3)?.extract()?;
        graph_ms += result.get_item(4)?.extract::<f64>()?;
        solver_ms += result.get_item(5)?.extract::<f64>()?;
    }
    Ok((
        separator,
        iterations,
        if has_objective { Some(objective) } else { None },
        name,
        tiles.len(),
        graph_ms,
        solver_ms,
        phase_ms,
    ))
}
