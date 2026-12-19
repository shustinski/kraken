//! Native preview helpers for detector output and pipeline help cards.
use pyo3::prelude::*;
type Image<'py> = Bound<'py, PyAny>;

#[pyfunction]
fn derivative_smooth<'py>(
    py: Python<'py>,
    image: &Image<'py>,
    smooth: bool,
) -> PyResult<Image<'py>> {
    if !smooth || !image.getattr("size")?.is_truthy()? {
        return Ok(image.clone());
    }
    py.import("cv2")?
        .call_method1("GaussianBlur", (image, (3, 3), 0))
}

#[pyfunction]
fn pseudocolor<'py>(py: Python<'py>, image: &Image<'py>, map: i32) -> PyResult<Image<'py>> {
    py.import("cv2")?
        .call_method1("applyColorMap", (image, map))
}

#[pyfunction]
fn pipeline_sample(py: Python<'_>) -> PyResult<Image<'_>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let u8_type = np.getattr("uint8")?;
    let i16_type = np.getattr("int16")?;
    let frame = np.call_method1("full", ((180, 260), 38, &u8_type))?;
    cv.call_method1("rectangle", (&frame, (18, 18), (110, 90), 190, -1))?;
    for (r, value) in [(26, 230), (10, 70)] {
        cv.call_method1("circle", (&frame, (176, 60), r, value, -1))?;
    }
    cv.call_method1("line", (&frame, (20, 136), (236, 120), 160, 6))?;
    cv.call_method1("line", (&frame, (22, 154), (236, 154), 210, 4))?;
    cv.call_method1(
        "putText",
        (
            &frame,
            "A1",
            (126, 138),
            cv.getattr("FONT_HERSHEY_SIMPLEX")?,
            0.8,
            240,
            2,
            cv.getattr("LINE_AA")?,
        ),
    )?;
    let noise = np
        .getattr("random")?
        .call_method1("default_rng", (42,))?
        .call_method1("normal", (0, 12, frame.getattr("shape")?))?
        .call_method1("astype", (&i16_type,))?;
    let combined = frame
        .call_method1("astype", (i16_type,))?
        .call_method1("__add__", (noise,))?;
    np.call_method1("clip", (combined, 0, 255))?
        .call_method1("astype", (u8_type,))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(derivative_smooth, m)?)?;
    m.add_function(wrap_pyfunction!(pseudocolor, m)?)?;
    m.add_function(wrap_pyfunction!(pipeline_sample, m)?)
}
