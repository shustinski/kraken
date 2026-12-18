use crate::image::image_operation;
use pyo3::{
    exceptions::{PyException, PyRuntimeError},
    prelude::*,
    types::PyDict,
};
use std::time::Instant;

/// The registry can contain user handlers as well as native operations.
/// Keep the dispatch decision on the registered handler, not the operation
/// name, so overriding a builtin continues to work.
#[pyclass(frozen, module = "contour._native.backend")]
struct ImageOperation {
    name: String,
}
#[pymethods]
impl ImageOperation {
    #[new]
    fn new(name: String) -> Self {
        Self { name }
    }
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        parameters: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyAny>> {
        image_operation(py, &self.name, image, parameters)
    }
}

fn run_step<'py>(
    py: Python<'py>,
    handler: &Bound<'py, PyAny>,
    image: &Bound<'py, PyAny>,
    params: &Bound<'py, PyDict>,
    normalize: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(operation) = handler.cast::<ImageOperation>() {
        return operation.get().__call__(py, image, params);
    }
    let result = handler.call1((image, params.copy()?))?;
    normalize.call1((result,))
}

#[pyfunction]
#[pyo3(signature=(image,steps,callback=None,check_cancelled=None))]
fn apply_pipeline<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    steps: &Bound<'py, PyAny>,
    callback: Option<&Bound<'py, PyAny>>,
    check_cancelled: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let module = py.import("contour.pipeline_parts.preprocessing_pipeline")?;
    let normalize = module.getattr("ensure_uint8")?;
    let lookup = module.getattr("get_operation_descriptor")?;
    let mut result = normalize.call1((image,))?;
    let mut times = [0.; 3];
    for (index, step) in steps.try_iter()?.enumerate() {
        let step = step?;
        if !step.getattr("enabled")?.is_truthy()? {
            continue;
        }
        let op = step.getattr("operation")?;
        let desc = lookup.call1((&op,))?;
        let name = desc.getattr("type_name")?;
        let bucket = match op.extract::<String>()?.as_str() {
            "threshold"
            | "adaptive_threshold"
            | "otsu_threshold"
            | "edge_guided_threshold"
            | "color_binarize" => 0,
            "morph_open" | "morph_close" | "erode" | "dilate" | "gradient" | "tophat"
            | "blackhat" => 1,
            _ => 2,
        };
        let started = Instant::now();
        let params = step.getattr("parameters")?;
        result = match run_step(
            py,
            &desc.getattr("handler")?,
            &result,
            params.cast::<PyDict>()?,
            &normalize,
        ) {
            Ok(image) => image,
            Err(err) if err.is_instance_of::<PyException>(py) => {
                let message = module
                    .getattr("_step_failure")?
                    .call1((index + 1, name, step.getattr("name")?, err.value(py)))?
                    .extract::<String>()?;
                let wrapped = PyRuntimeError::new_err(message);
                wrapped.set_cause(py, Some(err));
                return Err(wrapped);
            }
            Err(err) => return Err(err),
        };
        let elapsed = started.elapsed().as_secs_f64() * 1000.;
        times[bucket] += elapsed;
        if let Some(cb) = callback {
            cb.call1((index, name, elapsed))?;
        }
        if let Some(check) = check_cancelled {
            check.call0()?;
        }
    }
    let timings = PyDict::new(py);
    for (key, value) in ["threshold_ms", "morphology_ms", "postprocessing_ms"]
        .into_iter()
        .zip(times)
    {
        timings.set_item(key, value)?;
    }
    Ok((result, timings))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ImageOperation>()?;
    m.add_function(wrap_pyfunction!(apply_pipeline, m)?)
}
