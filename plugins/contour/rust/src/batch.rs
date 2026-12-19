use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
fn chunk_ranges(count: usize, workers: usize, size: usize) -> PyResult<Vec<(usize, usize)>> {
    if workers == 0 || size == 0 {
        return Err(PyValueError::new_err(
            "workers and chunk size must be positive",
        ));
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    let tail = workers.saturating_mul(size);
    while start < count {
        let end = start + if count - start <= tail { 1 } else { size };
        ranges.push((start, end));
        start = end;
    }
    Ok(ranges)
}

/// Each spawned worker holds only the current frame. The callback returns
/// small publication metadata and releases its image and polygon buffers.
#[pyfunction]
#[pyo3(signature = (paths, process, on_error, cancel, progress))]
fn run_chunk(
    py: Python<'_>,
    paths: &Bound<'_, PyAny>,
    process: &Bound<'_, PyAny>,
    on_error: &Bound<'_, PyAny>,
    cancel: Option<&Bound<'_, PyAny>>,
    progress: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Py<PyAny>>, f64)> {
    let mut rows = Vec::new();
    let mut busy_ms = 0.0;
    for path in paths.try_iter()? {
        let path = path?;
        if let Some(event) = cancel {
            if event.call_method0("is_set")?.is_truthy()? {
                break;
            }
        }
        let started = std::time::Instant::now();
        let item = match process.call1((&path,)) {
            Ok(row) => row,
            Err(err) if err.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                on_error.call1((
                    path,
                    err.value(py).str()?,
                    started.elapsed().as_secs_f64() * 1000.0,
                ))?
            }
            Err(err) => return Err(err),
        };
        rows.push(item.unbind());
        busy_ms += started.elapsed().as_secs_f64() * 1000.0;
        progress.call0()?;
    }
    Ok((rows, busy_ms))
}

/// Coordinate a bounded window of work on the application's spawn pool.
/// The caller owns process creation and Qt delivery. A future retains no
/// reference to a frame buffer once the worker has published its metadata.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn schedule(
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
    workers: usize,
    submit: &Bound<'_, PyAny>,
    consume: &Bound<'_, PyAny>,
    cancelled: &Bound<'_, PyAny>,
    pulse: &Bound<'_, PyAny>,
    terminate: &Bound<'_, PyAny>,
    grace_seconds: f64,
) -> PyResult<()> {
    if workers == 0 || !grace_seconds.is_finite() || grace_seconds < 0. {
        return Err(PyValueError::new_err(
            "Invalid worker count or cancellation grace period",
        ));
    }
    let concurrent = py.import("concurrent.futures")?;
    let wait = concurrent.getattr("wait")?;
    let first = concurrent.getattr("FIRST_COMPLETED")?;
    let active = pyo3::types::PyDict::new(py);
    let mut pending = items.try_iter()?;
    let mut remaining = items.len()?;
    let mut stopping = None;
    loop {
        if stopping.is_none() && cancelled.call0()?.is_truthy()? {
            stopping = Some(std::time::Instant::now());
            remaining = 0;
            for future in active.keys().iter() {
                future.call_method0("cancel")?;
            }
        }
        while remaining > 0 && active.len() < workers {
            let item = pending
                .next()
                .ok_or_else(|| PyValueError::new_err("Batch input changed during execution"))??;
            let future = submit.call1((&item,))?;
            active.set_item(future, item)?;
            remaining -= 1;
        }
        if active.is_empty() {
            break;
        }
        let done = wait.call1((active.keys(), 0.05, &first))?.get_item(0)?;
        if done.is_empty()? {
            if stopping.is_some_and(|start| start.elapsed().as_secs_f64() >= grace_seconds) {
                terminate.call1((active.len(),))?;
                break;
            }
            pulse.call1((active.len(), remaining))?;
            continue;
        }
        for future in done.try_iter()? {
            let future = future?;
            let item = active.call_method1("pop", (&future,))?;
            if !future.call_method0("cancelled")?.is_truthy()? {
                consume.call1((item, future))?;
            }
        }
    }
    Ok(())
}

/// Headless Agent jobs publish in manifest order and fail at the first
/// input error. Keep only one immutable input binding per available worker.
#[pyfunction]
#[pyo3(signature=(frames, workers, process, executor))]
fn process_inputs<'py>(
    frames: &Bound<'py, PyAny>,
    workers: usize,
    process: &Bound<'py, PyAny>,
    executor: Option<&Bound<'py, PyAny>>,
) -> PyResult<()> {
    if workers == 0 {
        return Err(PyValueError::new_err("Expected a positive worker count"));
    }
    let mut pending = std::collections::VecDeque::new();
    for frame in frames.try_iter()? {
        let frame = frame?;
        if let Some(pool) = executor {
            pending.push_back(pool.call_method1("submit", (process, frame))?);
            if pending.len() >= workers {
                if let Some(first) = pending.pop_front() {
                    first.call_method0("result")?;
                }
            }
        } else {
            process.call1((frame,))?;
        }
    }
    for task in pending {
        task.call_method0("result")?;
    }
    Ok(())
}

#[pyfunction]
fn worker_limit(requested: i128, available: Option<i128>, per_worker: i128, reserve: i128) -> i128 {
    let requested = requested.max(1);
    let Some(free) = available else {
        return requested;
    };
    let budget = free.saturating_sub(reserve).max(0);
    (budget / per_worker.max(1)).clamp(1, requested)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(worker_limit, m)?)?;
    m.add_function(wrap_pyfunction!(process_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(schedule, m)?)?;
    m.add_function(wrap_pyfunction!(run_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_ranges, m)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_keeps_the_last_worker_even_with_no_budget() {
        assert_eq!(worker_limit(32, Some(16 * 1024), 1536, 2048), 9);
        assert_eq!(worker_limit(32, Some(16), 1536, 2048), 1);
        assert_eq!(worker_limit(32, None, 0, 0), 32);
    }
    #[test]
    fn chunks_cover_every_frame_once_in_order() {
        for count in 0..100 {
            for workers in [1, 4, 16] {
                for size in [1, 3, 10] {
                    let ranges = chunk_ranges(count, workers, size).unwrap();
                    let indices: Vec<_> = ranges.iter().flat_map(|&(i, j)| i..j).collect();
                    assert_eq!(indices, (0..count).collect::<Vec<_>>());
                    assert!(ranges.iter().all(|&(i, j)| j > i && j - i <= size));
                    assert!(ranges
                        .iter()
                        .filter(|&&(i, _)| count - i <= workers * size)
                        .all(|&(i, j)| j - i == 1));
                }
            }
        }
    }
}
