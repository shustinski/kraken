//! At most one auxiliary OpenCV call per process. Each pair is joined
//! before the next stage starts. Neither task writes the other's inputs.
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::atomic::{AtomicBool, Ordering};

static IN_USE: AtomicBool = AtomicBool::new(false);

pub(super) struct Permit;

impl Permit {
    pub fn acquire(image: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        // Small frames do not amortize dispatch. For very large images
        // keep the working sets of the two branches disjoint in time.
        let n = image.getattr("size")?.extract::<usize>()?;
        if !(1_000_000..=8_000_000).contains(&n)
            || std::env::var_os("KRAKEN_COMPUTE_WORKERS").is_some()
            || std::thread::available_parallelism().map_or(true, |n| n.get() < 4)
            || image
                .py()
                .import("cv2")?
                .call_method0("getNumThreads")?
                .extract::<i32>()?
                != 1
        {
            return Ok(None);
        }
        Ok(IN_USE
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self))
    }

    pub fn pair<'py, T>(
        &self,
        py: Python<'py>,
        work: impl FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send + 'static,
        local: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<(Bound<'py, PyAny>, T)> {
        let handle = std::thread::Builder::new()
            .name("contour-gradient".into())
            .spawn(move || Python::attach(work))?;
        let local_result = local();
        // A Python error on either side must never strand the other
        // task. In particular, joining with the GIL held would deadlock.
        let result = py
            .detach(move || handle.join())
            .map_err(|_| PyRuntimeError::new_err("Gradient worker panicked"))??;
        Ok((result.into_bound(py), local_result?))
    }
}
impl Drop for Permit {
    fn drop(&mut self) {
        IN_USE.store(false, Ordering::Release);
    }
}
