//! Incremental traversal keeps the candidate iterator in place on pause.
//! GEOS supplies the exact predicates through the existing Shapely runtime.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyIterator};
use std::collections::{HashSet, VecDeque};

type Key = (String, String, i64);

#[pyclass(module = "contour._native.backend")]
struct TraceCursor {
    index: Py<PyAny>,
    pending: Option<Py<PyAny>>,
    current: Option<Py<PyAny>>,
    candidates: Option<Py<PyIterator>>,
    queue: VecDeque<Py<PyAny>>,
    seen: HashSet<Key>,
    complete: bool,
}

#[pymethods]
impl TraceCursor {
    #[new]
    fn new(index: Py<PyAny>, seed: Py<PyAny>) -> Self {
        Self {
            index,
            pending: Some(seed),
            current: None,
            candidates: None,
            queue: VecDeque::new(),
            seen: HashSet::new(),
            complete: false,
        }
    }

    #[pyo3(signature=(limit=None,cancelled=None))]
    fn advance(
        &mut self,
        py: Python<'_>,
        limit: Option<i64>,
        cancelled: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(HashSet<Key>, bool, bool)> {
        let target = limit.unwrap_or(self.seen.len() as i64 + 1000);
        if target <= 0 {
            return Err(PyValueError::new_err("Trace limit must be positive"));
        }
        let index = self.index.bind(py);
        let vias = index.getattr("via_layers")?;
        while !self.complete {
            if let Some(stop) = cancelled {
                if stop.call0()?.is_truthy()? {
                    return Ok((self.seen.clone(), false, true));
                }
            }
            if let Some(obj) = &self.pending {
                if self.seen.len() >= target as usize {
                    break;
                }
                self.seen.insert(obj.bind(py).getattr("key")?.extract()?);
                self.queue.push_back(self.pending.take().unwrap());
            }
            let next = self
                .candidates
                .as_ref()
                .and_then(|it| it.bind(py).clone().next())
                .transpose()?;
            let Some(candidate) = next else {
                let Some(current) = self.queue.pop_front() else {
                    self.complete = true;
                    break;
                };
                self.candidates = Some(
                    index
                        .call_method1("_adjacent_candidates", (current.bind(py),))?
                        .try_iter()?
                        .unbind(),
                );
                self.current = Some(current);
                continue;
            };
            let key: Key = candidate.getattr("key")?.extract()?;
            if self.seen.contains(&key)
                || (candidate.getattr("is_via")?.is_truthy()? && !vias.contains(&key.0)?)
            {
                continue;
            }
            let current = self
                .current
                .as_ref()
                .expect("candidate iterator has a source")
                .bind(py);
            let a = candidate.getattr("geometry")?;
            let b = current.getattr("geometry")?;
            let connected = if current.getattr("key")?.get_item(0)?.eq(&key.0)? {
                a.call_method1("intersects", (b,))?
            } else {
                // A via must overlap the metal interior, not just touch an edge.
                a.call_method1("relate_pattern", (b, "T********"))?
            };
            if connected.is_truthy()? {
                self.pending = Some(candidate.unbind());
            }
        }
        Ok((self.seen.clone(), self.complete, false))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TraceCursor>()
}
