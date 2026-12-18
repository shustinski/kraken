use super::{cast, structural_map, zeros};
use pyo3::{
    prelude::*,
    types::{PyDict, PySlice, PyTuple},
};
fn binary<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.utils")?
        .call_method1("ensure_binary_mask", (a,))
}
#[pyfunction]
fn structural_seed_labels<'py>(
    py: Python<'py>,
    foreground: &Bound<'py, PyAny>,
    background: &Bound<'py, PyAny>,
    labeled: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let out = zeros(py, foreground, "int32")?;
    if np.call_method1("any", (background,))?.is_truthy()? {
        out.set_item(np.call_method1("greater", (background, 0))?, 1)?;
    }
    let positive = np.call_method1("greater", (foreground, 0))?;
    if np.call_method1("any", (&positive,))?.is_truthy()? {
        let labels = if labeled {
            foreground.clone()
        } else {
            let kw = PyDict::new(py);
            kw.set_item("connectivity", 8)?;
            cv.call_method(
                "connectedComponents",
                (cast(&np, &positive, "uint8")?,),
                Some(&kw),
            )?
            .get_item(1)?
        };
        out.set_item(
            &positive,
            np.call_method1("add", (labels.get_item(&positive)?, 1))?,
        )?;
    }
    Ok(out)
}
#[pyfunction]
pub(super) fn structural_restore_binary<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let out = binary(py, mask)?;
    let all = PySlice::new(py, 0, isize::MAX, 1);
    for (dst, src) in [(0, 1), (-1, -2)] {
        out.set_item(
            (dst, &all),
            np.call_method1(
                "maximum",
                (out.get_item((dst, &all))?, out.get_item((src, &all))?),
            )?,
        )?;
    }
    for (dst, src) in [(0, 1), (-1, -2)] {
        out.set_item(
            (&all, dst),
            np.call_method1(
                "maximum",
                (out.get_item((&all, dst))?, out.get_item((&all, src))?),
            )?,
        )?;
    }
    Ok(out)
}
#[pyfunction]
pub(super) fn structural_instance<'py>(
    py: Python<'py>,
    foreground: &Bound<'py, PyAny>,
    background: &Bound<'py, PyAny>,
    cost: &Bound<'py, PyAny>,
    grow: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let fg = binary(py, foreground)?;
    let bg = cv.call_method1(
        "bitwise_and",
        (
            binary(py, background)?,
            cv.call_method1("bitwise_not", (&fg,))?,
        ),
    )?;
    let markers = structural_seed_labels(py, &fg, &bg, false)?;
    if !np.call_method1("any", (&fg,))?.is_truthy()? {
        return Ok((zeros(py, &fg, "uint8")?, markers));
    }
    if !grow && !np.call_method1("any", (&bg,))?.is_truthy()? {
        return Ok((fg, markers));
    }
    let terrain = structural_map(py, cost, "terrain", &PyDict::new(py))?;
    cv.call_method1(
        "watershed",
        (
            cv.call_method1("cvtColor", (terrain, cv.getattr("COLOR_GRAY2BGR")?))?,
            &markers,
        ),
    )?;
    let mask = binary(
        py,
        &np.call_method1(
            "multiply",
            (
                cast(&np, &np.call_method1("greater", (&markers, 1))?, "uint8")?,
                255,
            ),
        )?,
    )?;
    Ok((structural_restore_binary(py, &mask)?, markers))
}
#[pyfunction]
pub(super) fn structural_geodesic<'py>(
    py: Python<'py>,
    foreground: &Bound<'py, PyAny>,
    background: &Bound<'py, PyAny>,
    cost: &Bound<'py, PyAny>,
    labels: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let fg = binary(py, foreground)?;
    let bg = cv.call_method1(
        "bitwise_and",
        (
            binary(py, background)?,
            cv.call_method1("bitwise_not", (&fg,))?,
        ),
    )?;
    let (markers, dsource) = if let Some(labels) = labels {
        let positive = np.call_method1("greater", (labels, 0))?;
        if np.call_method1("any", (&positive,))?.is_truthy()? {
            (
                structural_seed_labels(py, labels, &bg, true)?,
                cast(&np, &np.call_method1("where", (positive, 255, 0))?, "uint8")?,
            )
        } else {
            (structural_seed_labels(py, &fg, &bg, false)?, fg)
        }
    } else {
        (structural_seed_labels(py, &fg, &bg, false)?, fg)
    };
    if !np.call_method1("any", (&dsource,))?.is_truthy()? {
        return Ok(markers);
    }
    let distance = cast(
        &np,
        &cv.call_method1(
            "distanceTransform",
            (
                cv.call_method1("bitwise_not", (dsource,))?,
                cv.getattr("DIST_L2")?,
                3,
            ),
        )?,
        "float32",
    )?;
    let safe = np.call_method1("clip", (cast(&np, cost, "float32")?, 0., 1.))?;
    let kw = PyDict::new(py);
    kw.set_item("nan", 0.)?;
    let safe = np.call_method("nan_to_num", (safe,), Some(&kw))?;
    let terrain = np.call_method1(
        "multiply",
        (
            distance,
            np.call_method1("add", (1., np.call_method1("multiply", (2., safe))?))?,
        ),
    )?;
    let terrain = structural_map(
        py,
        &structural_map(py, &terrain, "unit_range", &PyDict::new(py))?,
        "terrain",
        &PyDict::new(py),
    )?;
    cv.call_method1(
        "watershed",
        (
            cv.call_method1("cvtColor", (terrain, cv.getattr("COLOR_GRAY2BGR")?))?,
            &markers,
        ),
    )?;
    Ok(markers)
}
#[pyfunction]
pub(super) fn structural_boundary_cost<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let unit =
        |key: &str| structural_map(py, &features.getattr(key)?, "unit_range", &PyDict::new(py));
    let gradient = unit("magnitude")?;
    let variant = c.getattr("variant")?.extract::<String>()?;
    if [
        "s1", "s2", "s5", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
    ]
    .contains(&variant.as_str())
    {
        return Ok(gradient);
    }
    let n = |k: &str| -> PyResult<f64> { c.getattr(k)?.extract() };
    let cost = np.call_method1(
        "add",
        (
            np.call_method1(
                "add",
                (
                    np.call_method1(
                        "add",
                        (
                            np.call_method1(
                                "multiply",
                                (n("boundary_gradient_weight")?, gradient),
                            )?,
                            np.call_method1(
                                "multiply",
                                (n("boundary_continuity_weight")?, unit("persistent_edge")?),
                            )?,
                        ),
                    )?,
                    np.call_method1(
                        "multiply",
                        (n("boundary_rim_weight")?, unit("rim_response")?),
                    )?,
                ),
            )?,
            np.call_method1(
                "multiply",
                (
                    np.call_method1(
                        "multiply",
                        (
                            n("boundary_orientation_weight")?,
                            features.getattr("coherence")?,
                        ),
                    )?,
                    unit("oriented_gradient")?,
                ),
            )?,
        ),
    )?;
    structural_map(py, &cost, "unit_range", &PyDict::new(py))
}
#[pyfunction]
pub(super) fn structural_existing<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    core: &Bound<'py, PyAny>,
    groove: &Bound<'py, PyAny>,
    limit: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let denoised = features.getattr("denoised")?;
    let empty = zeros(py, &denoised, "uint8")?;
    let cost = structural_map(
        py,
        &features.getattr("magnitude")?,
        "unit_range",
        &PyDict::new(py),
    )?;
    let core = binary(py, core)?;
    let groove = cv.call_method1(
        "bitwise_and",
        (
            binary(py, groove)?,
            cv.call_method1("bitwise_not", (&core,))?,
        ),
    )?;
    let markers = zeros(py, &denoised, "int32")?;
    if !np.call_method1("any", (&core,))?.is_truthy()?
        || !np.call_method1("any", (&groove,))?.is_truthy()?
    {
        let mask = cast(
            &np,
            &np.call_method1(
                "where",
                (
                    np.call_method1("greater_equal", (&denoised, limit.max(1.)))?,
                    255,
                    0,
                ),
            )?,
            "uint8",
        )?;
        return PyTuple::new(
            py,
            [mask, markers, cost, core, groove, empty.clone(), empty],
        );
    }
    markers.set_item(np.call_method1("greater", (&core, 0))?, 2)?;
    markers.set_item(np.call_method1("greater", (&groove, 0))?, 1)?;
    let terrain = structural_map(py, &cost, "terrain", &PyDict::new(py))?;
    cv.call_method1(
        "watershed",
        (
            cv.call_method1("cvtColor", (terrain, cv.getattr("COLOR_GRAY2BGR")?))?,
            &markers,
        ),
    )?;
    let mask = binary(
        py,
        &np.call_method1(
            "multiply",
            (
                cast(&np, &np.call_method1("equal", (&markers, 2))?, "uint8")?,
                255,
            ),
        )?,
    )?;
    PyTuple::new(
        py,
        [
            structural_restore_binary(py, &mask)?,
            markers,
            cost,
            core,
            groove,
            empty.clone(),
            empty,
        ],
    )
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_binary_labels, m)?)?;
    m.add_function(wrap_pyfunction!(structural_instance_stats, m)?)?;
    m.add_function(wrap_pyfunction!(structural_boundaries, m)?)?;
    m.add_function(wrap_pyfunction!(structural_restore_instances, m)?)?;

    m.add_function(wrap_pyfunction!(structural_seed_labels, m)?)?;
    m.add_function(wrap_pyfunction!(structural_restore_binary, m)?)?;
    m.add_function(wrap_pyfunction!(structural_instance, m)?)?;
    m.add_function(wrap_pyfunction!(structural_geodesic, m)?)?;
    m.add_function(wrap_pyfunction!(structural_boundary_cost, m)?)?;
    m.add_function(wrap_pyfunction!(structural_existing, m)?)?;
    Ok(())
}
#[pyfunction]
pub(super) fn structural_binary_labels<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    cast(
        &np,
        &cv.call_method(
            "connectedComponents",
            (cast(&np, &np.call_method1("greater", (mask, 0))?, "uint8")?,),
            Some(&kw),
        )?
        .get_item(1)?,
        "int32",
    )
}
#[pyfunction]
pub(super) fn structural_instance_stats(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize)> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let positive = np.call_method1("greater", (labels, 0))?;
    if !np.call_method1("any", (&positive,))?.is_truthy()? {
        return Ok((0, 0));
    }
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let r = cv.call_method(
        "connectedComponents",
        (cast(&np, &positive, "uint8")?,),
        Some(&kw),
    )?;
    let count = r.get_item(0)?.extract::<i64>()?;
    let comps = r.get_item(1)?;
    let encoded = np.call_method1(
        "add",
        (
            np.call_method1("multiply", (cast(&np, labels, "int64")?, count + 1))?,
            cast(&np, &comps, "int64")?,
        ),
    )?;
    let pairs = np.call_method1("unique", (encoded.get_item(&positive)?,))?;
    let ids = cast(
        &np,
        &np.call_method1("floor_divide", (pairs, count + 1))?,
        "int32",
    )?;
    let counts = np.call_method1("bincount", (ids,))?;
    let instances = np
        .call_method1("unique", (labels.get_item(&positive)?,))?
        .getattr("size")?
        .extract()?;
    let fragmented = np
        .call_method1("count_nonzero", (np.call_method1("greater", (counts, 1))?,))?
        .extract()?;
    Ok((instances, fragmented))
}
#[pyfunction]
fn structural_boundaries<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let fg = np.call_method1("maximum", (labels, 0))?;
    let mut result = zeros(py, &fg, "bool_")?;
    for (dx, dy) in [(1, 0), (0, 1)] {
        let shifted = super::markers::structural_shift(py, &fg, dx, dy)?;
        let positive = np.call_method1(
            "logical_and",
            (
                np.call_method1("greater", (&fg, 0))?,
                np.call_method1("greater", (&shifted, 0))?,
            ),
        )?;
        let boundary = np.call_method1(
            "logical_and",
            (positive, np.call_method1("not_equal", (&fg, shifted))?),
        )?;
        result = np.call_method1("logical_or", (result, boundary))?;
    }
    cast(&np, &np.call_method1("where", (result, 255, 0))?, "uint8")
}
#[pyfunction]
fn structural_restore_instances<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let restored = labels.call_method0("copy")?;
    let all = PySlice::new(py, 0, isize::MAX, 1);
    let inward = [
        restored.get_item((1, &all))?,
        restored.get_item((-2, &all))?,
        restored.get_item((&all, 1))?,
        restored.get_item((&all, -2))?,
    ];
    for (i, (dst, axis)) in [(0i32, 0i32), (-1, 0), (0, 1), (-1, 1)]
        .into_iter()
        .enumerate()
    {
        let index = if axis == 0 {
            (dst.into_pyobject(py)?.into_any(), all.clone().into_any())
        } else {
            (all.clone().into_any(), dst.into_pyobject(py)?.into_any())
        };
        let old = restored.get_item(&index)?;
        restored.set_item(
            &index,
            np.call_method1(
                "where",
                (np.call_method1("less_equal", (&old, 0))?, &inward[i], old),
            )?,
        )?;
    }
    Ok(restored)
}
