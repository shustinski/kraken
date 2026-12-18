use super::*;
mod graph;
mod network;

#[pyfunction]
pub fn boundary_planar(py: Python<'_>, barrier: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, i64)> {
    let np = py.import("numpy")?;
    let binary = py
        .import("contour.utils")?
        .getattr("ensure_binary_mask")?
        .call1((barrier,))?;
    let space = np
        .getattr("where")?
        .call1((binary.call_method1("__eq__", (0,))?, 255, 0))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("connectivity", 4)?;
    let found = py
        .import("cv2")?
        .getattr("connectedComponents")?
        .call((space,), Some(&kwargs))?;
    Ok((
        found
            .get_item(1)?
            .call_method1("astype", (np.getattr("int32")?,))?
            .unbind(),
        (found.get_item(0)?.extract::<i64>()? - 1).max(0),
    ))
}
#[pyfunction]
pub fn boundary_sample(
    _py: Python<'_>,
    values: &Bound<'_, PyAny>,
    row: f64,
    col: f64,
) -> PyResult<f64> {
    let shape = values.getattr("shape")?.extract::<(usize, usize)>()?;
    let y0 = row.floor() as i64;
    let x0 = col.floor() as i64;
    let wy = row - y0 as f64;
    let wx = col - x0 as f64;
    let y1 = (y0 + 1).min(shape.0 as i64 - 1);
    let x1 = (x0 + 1).min(shape.1 as i64 - 1);
    let y0 = y0.max(0);
    let x0 = x0.max(0);
    let a = values
        .get_item((y0, x0))?
        .call_method1("__mul__", (1. - wx,))?;
    let b = values.get_item((y0, x1))?.call_method1("__mul__", (wx,))?;
    let c = values
        .get_item((y1, x0))?
        .call_method1("__mul__", (1. - wx,))?;
    let d = values.get_item((y1, x1))?.call_method1("__mul__", (wx,))?;
    a.call_method1("__add__", (b,))?
        .call_method1("__mul__", (1. - wy,))?
        .call_method1(
            "__add__",
            (c.call_method1("__add__", (d,))?
                .call_method1("__mul__", (wy,))?,),
        )?
        .extract()
}
#[pyfunction]
pub fn boundary_run(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    structural_config: &Bound<'_, PyAny>,
    watershed_config: &Bound<'_, PyAny>,
    barrier_config: &Bound<'_, PyAny>,
    label_config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    use pyo3::types::PyDict;
    let module = py.import("contour.vision.metal_recovery.boundary_regions")?;
    let structural = py.import("contour.vision.metal_recovery.structural_watershed")?;
    let watershed = py.import("contour.vision.metal_recovery.gradient_watershed")?;
    let utils = py.import("contour.utils")?;
    let np = py.import("numpy")?;
    let source = utils.getattr("ensure_uint8")?.call1((gray,))?;
    let structural_config = if structural_config.is_truthy()? {
        structural_config.clone()
    } else {
        let kwargs = PyDict::new(py);
        kwargs.set_item("variant", "s7")?;
        structural
            .getattr("clamped_structural_watershed_config")?
            .call((), Some(&kwargs))?
    };
    let watershed_config = if watershed_config.is_truthy()? {
        watershed_config.clone()
    } else {
        watershed.getattr("GradientWatershedConfig")?.call0()?
    };
    let barrier_config = if barrier_config.is_truthy()? {
        barrier_config.clone()
    } else {
        module.getattr("BarrierNetworkConfig")?.call0()?
    };
    let label_config = if label_config.is_truthy()? {
        label_config.clone()
    } else {
        module.getattr("RegionLabelConfig")?.call0()?
    };
    let features = structural
        .getattr("_extract_structural_features")?
        .call1((&source, structural_config))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("check_presence", false)?;
    let seeds = watershed
        .getattr("build_conductor_seeds")?
        .call((&source, watershed_config), Some(&kwargs))?;
    let cores = if seeds.is_none() {
        let shape = source.getattr("shape")?;
        np.getattr("zeros")?.call1((
            (shape.get_item(0)?, shape.get_item(1)?),
            np.getattr("uint8")?,
        ))?
    } else {
        utils
            .getattr("ensure_binary_mask")?
            .call1((seeds.getattr("core_seeds")?,))?
    };
    let network = network::boundary_network(py, &features, &barrier_config)?.into_bound(py);
    let (ids, count) = boundary_planar(py, &network.getattr("barrier")?)?;
    let ids = ids.into_bound(py);
    let contrast =
        network::boundary_local_contrast(py, &features.getattr("denoised")?)?.into_bound(py);
    let substrate = network::boundary_substrate(py, &features, &cores)?.into_bound(py);
    let (regions, edges) = graph::boundary_graph(
        py,
        &features,
        &ids,
        &network.getattr("barrier")?,
        &cores,
        &substrate,
        &contrast,
    )?;
    let regions = regions.into_bound(py);
    let edges = edges.into_bound(py);
    let labels = graph::boundary_labels(py, &regions, &edges, &label_config)?.into_bound(py);
    let metal = network::boundary_rasterize(py, &ids, &labels)?.into_bound(py);
    let debug = network::boundary_debug(
        py, &features, &network, &ids, &labels, &metal, &cores, &substrate,
    )?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("barrier_network", network)?;
    kwargs.set_item("region_ids", ids)?;
    kwargs.set_item("region_count", count)?;
    kwargs.set_item("regions", regions)?;
    kwargs.set_item("adjacencies", edges)?;
    kwargs.set_item("region_labels", labels)?;
    kwargs.set_item("metal_mask", metal)?;
    kwargs.set_item("core_seeds", cores)?;
    kwargs.set_item("substrate_seeds", substrate)?;
    kwargs.set_item("debug_images", debug.into_bound(py))?;
    Ok(module
        .getattr("BoundaryRegionResult")?
        .call((), Some(&kwargs))?
        .unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    network::register(m)?;
    graph::register(m)?;
    m.add_function(wrap_pyfunction!(boundary_planar, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_sample, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_run, m)?)?;
    Ok(())
}
