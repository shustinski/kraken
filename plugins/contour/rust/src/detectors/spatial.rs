//! Spatial lookups retain GEOS' STRtree order and the source layer's stable keys.
use super::XY;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};

#[pyclass(frozen, module = "contour._native.backend")]
pub(super) struct TopologyLayer {
    #[pyo3(get)]
    ids: Py<PyTuple>,
    #[pyo3(get)]
    shapes: Py<PyTuple>,
    #[pyo3(get)]
    tree: Py<PyAny>,
}

#[pymethods]
impl TopologyLayer {
    #[new]
    pub(super) fn new(shapes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = shapes.py();
        let ids = py
            .get_type::<PyTuple>()
            .call1((shapes,))?
            .cast_into::<PyTuple>()?;
        let shapes = py
            .get_type::<PyTuple>()
            .call1((shapes.call_method0("values")?,))?
            .cast_into::<PyTuple>()?;
        let tree = py
            .import("shapely")?
            .getattr("STRtree")?
            .call1((&shapes,))?;
        Ok(Self {
            ids: ids.unbind(),
            shapes: shapes.unbind(),
            tree: tree.unbind(),
        })
    }
    #[pyo3(signature=(footprint,distance=0.0))]
    fn nearby<'py>(
        &self,
        py: Python<'py>,
        footprint: &Bound<'py, PyAny>,
        distance: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let out = PyList::empty(py);
        for i in self.indices(py, footprint, distance)? {
            out.append((
                self.ids.bind(py).get_item(i)?,
                self.shapes.bind(py).get_item(i)?,
            ))?;
        }
        out.call_method0("__iter__")
    }
    #[pyo3(signature=(footprint,distance=0.0))]
    fn local_metal<'py>(
        &self,
        py: Python<'py>,
        footprint: &Bound<'py, PyAny>,
        distance: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let shapes = self.shapes.bind(py);
        let nearby = self
            .indices(py, footprint, distance)?
            .into_iter()
            .map(|i| shapes.get_item(i))
            .collect::<PyResult<Vec<_>>>()?;
        py.import("shapely")?.call_method1("union_all", (nearby,))
    }
}

impl TopologyLayer {
    fn indices(
        &self,
        py: Python<'_>,
        footprint: &Bound<'_, PyAny>,
        distance: f64,
    ) -> PyResult<Vec<usize>> {
        let kw = PyDict::new(py);
        kw.set_item("predicate", "dwithin")?;
        kw.set_item("distance", distance)?;
        self.tree
            .bind(py)
            .call_method("query", (footprint,), Some(&kw))?
            .extract()
    }
}

#[pyfunction]
fn evidence_indices<'py>(
    py: Python<'py>,
    layers: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let ids = PyDict::new(py);
    let trees = PyDict::new(py);
    for row in layers.call_method0("items")?.try_iter()? {
        let row = row?;
        let key = row.get_item(0)?;
        let index = TopologyLayer::new(&row.get_item(1)?)?;
        ids.set_item(&key, index.ids)?;
        trees.set_item(key, index.tree)?;
    }
    Ok((ids, trees))
}

#[pyfunction]
fn cell_tree<'py>(py: Python<'py>, cells: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let shapes = cells
        .try_iter()?
        .map(|c| c?.getattr("bounds"))
        .collect::<PyResult<Vec<_>>>()?;
    py.import("shapely")?.getattr("STRtree")?.call1((shapes,))
}

#[pyfunction]
fn representative_xy(patch: &Bound<'_, PyAny>) -> PyResult<XY> {
    let p = patch.call_method0("representative_point")?;
    Ok((p.getattr("x")?.extract()?, p.getattr("y")?.extract()?))
}

struct Basis {
    start: XY,
    tangent: XY,
    normal: XY,
}
impl Basis {
    fn read(edge: &Bound<'_, PyAny>) -> PyResult<Self> {
        let get = |key: &str| edge.getattr(key)?.extract::<f64>();
        Ok(Self {
            start: edge.getattr("start")?.extract()?,
            tangent: (get("ux")?, get("uy")?),
            normal: (get("nx")?, get("ny")?),
        })
    }
}
#[pyfunction]
pub(super) fn edge_point(edge: &Bound<'_, PyAny>, along: f64, outward: f64) -> PyResult<XY> {
    let Basis {
        start,
        tangent,
        normal,
    } = Basis::read(edge)?;
    Ok((
        start.0 + tangent.0 * along + normal.0 * outward,
        start.1 + tangent.1 * along + normal.1 * outward,
    ))
}
#[pyfunction]
pub(super) fn edge_project(edge: &Bound<'_, PyAny>, point: XY) -> PyResult<XY> {
    let Basis {
        start,
        tangent,
        normal,
    } = Basis::read(edge)?;
    let (x, y) = (point.0 - start.0, point.1 - start.1);
    Ok((x * tangent.0 + y * tangent.1, x * normal.0 + y * normal.1))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TopologyLayer>()?;
    m.add_function(wrap_pyfunction!(edge_point, m)?)?;
    m.add_function(wrap_pyfunction!(edge_project, m)?)?;
    m.add_function(wrap_pyfunction!(cell_tree, m)?)?;
    m.add_function(wrap_pyfunction!(representative_xy, m)?)?;
    m.add_function(wrap_pyfunction!(evidence_indices, m)?)
}
