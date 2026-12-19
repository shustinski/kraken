//! Frame-pyramid conversion. Display arrays clip out-of-range integers;
//! detector input instead uses min/max normalization.
mod export;
mod frames;
mod overlays;
use pyo3::{
    prelude::*,
    types::{PyDict, PyEllipsis},
};
type Array<'py> = Bound<'py, PyAny>;

#[pyfunction]
fn display_array<'py>(py: Python<'py>, source: &Array<'py>) -> PyResult<Array<'py>> {
    let np = py.import("numpy")?;
    let mut image = np.call_method1("asarray", (source,))?;
    let shape = image.getattr("shape")?.extract::<Vec<usize>>()?;
    match shape.as_slice() {
        [_, _] => (),
        [_, _, 1 | 3 | 4] => {
            if shape[2] == 1 {
                image = image.get_item((PyEllipsis::get(py), 0))?;
            }
        }
        [1 | 3 | 4, _, _] => {
            image = np.call_method1("moveaxis", (image, 0, -1))?;
            if shape[0] == 1 {
                image = image.get_item((PyEllipsis::get(py), 0))?;
            }
        }
        _ => {
            image = np.call_method1("squeeze", (image,))?;
            let dims = image.getattr("shape")?.extract::<Vec<usize>>()?;
            if dims.len() > 3 {
                image = image.call_method1(
                    "reshape",
                    ((
                        dims[dims.len() - 3],
                        dims[dims.len() - 2],
                        dims[dims.len() - 1],
                    ),),
                )?;
            }
        }
    }
    let dtype = image.getattr("dtype")?;
    if !dtype.eq(np.getattr("uint8")?)? {
        if np
            .call_method1("issubdtype", (dtype, np.getattr("floating")?))?
            .is_truthy()?
        {
            let finite = image.get_item(np.call_method1("isfinite", (&image,))?)?;
            if !finite.is_empty()?
                && finite.call_method0("max")?.extract::<f64>()? <= 1.
                && finite.call_method0("min")?.extract::<f64>()? >= 0.
            {
                image = image.call_method1("__mul__", (255.,))?;
            }
            image = np.call_method1("nan_to_num", (image, true, 0., 255., 0.))?;
        }
        image = np.call_method1("clip", (image, 0, 255))?;
    }
    np.call_method1("ascontiguousarray", (image, np.getattr("uint8")?))
}

#[pyfunction]
fn display_rgb<'py>(py: Python<'py>, image: &Array<'py>) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let shape = image.getattr("shape")?.extract::<Vec<usize>>()?;
    let mode = match shape.as_slice() {
        [_, _] => "COLOR_GRAY2RGB",
        [_, _, 4] => "COLOR_BGRA2RGB",
        [_, _, _] => "COLOR_BGR2RGB",
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Unsupported frame dimensions",
            ))
        }
    };
    display_array(
        py,
        &cv.call_method1("cvtColor", (image, cv.getattr(mode)?))?,
    )
}

#[pyfunction]
fn pyramid_resize<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    size: (i32, i32),
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("interpolation", cv.getattr("INTER_AREA")?)?;
    cv.call_method("resize", (image, size), Some(&kwargs))
}

#[pyfunction]
fn pyramid_sizes(width: i64, height: i64, levels: i32, minimum: i64) -> Vec<(i64, i64)> {
    let (mut w, mut h) = (width.max(1), height.max(1));
    let mut sizes = Vec::new();
    loop {
        sizes.push((w, h));
        if sizes.len() >= levels.max(1) as usize || (sizes.len() >= 2 && w.max(h) <= minimum) {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    sizes
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    export::register(m)?;
    frames::register(m)?;
    overlays::register(m)?;
    m.add_function(wrap_pyfunction!(display_array, m)?)?;
    m.add_function(wrap_pyfunction!(display_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(pyramid_resize, m)?)?;
    m.add_function(wrap_pyfunction!(pyramid_sizes, m)?)
}
