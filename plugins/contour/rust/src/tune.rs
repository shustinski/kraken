//! The settings dialog supplies candidate records. Keep only the best
//! twelve masks during the search, preserving the original stable ordering.
use crate::image::binary_mask;
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyDict, PyList},
};
mod planning;
mod reference;
type Shape = (usize, usize);
type Counts = (usize, usize);

fn topology(py: Python<'_>, mask: &Bound<'_, PyAny>) -> PyResult<Counts> {
    let cv = py.import("cv2")?;
    let found = cv.call_method1(
        "findContours",
        (
            mask,
            cv.getattr("RETR_CCOMP")?,
            cv.getattr("CHAIN_APPROX_SIMPLE")?,
        ),
    )?;
    let contours = found.get_item(0)?;
    let tree = found.get_item(1)?;
    let mut counts = (0, 0);
    for (i, c) in contours.try_iter()?.enumerate() {
        let c = c?;
        if c.len()? < 3
            || cv
                .call_method1("contourArea", (c,))?
                .extract::<f64>()?
                .abs()
                <= 0.
        {
            continue;
        }
        if tree.is_none()
            || tree
                .get_item(0)?
                .get_item(i)?
                .get_item(3)?
                .extract::<i64>()?
                == -1
        {
            counts.0 += 1;
        } else {
            counts.1 += 1;
        }
    }
    Ok(counts)
}

#[pyfunction]
fn mask_topology<'py>(py: Python<'py>, mask: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let (components, holes) = topology(py, mask)?;
    let result = PyDict::new(py);
    result.set_item("components", components)?;
    result.set_item("holes", holes)?;
    Ok(result)
}

fn boundary<'py>(
    cv: &Bound<'py, PyModule>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (3, 3)),
    )?;
    cv.call_method1(
        "morphologyEx",
        (mask, cv.getattr("MORPH_GRADIENT")?, kernel),
    )
}

fn nonzero(cv: &Bound<'_, PyModule>, image: &Bound<'_, PyAny>) -> PyResult<f64> {
    cv.call_method1("countNonZero", (image,))?.extract()
}

fn overlap(cv: &Bound<'_, PyModule>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f64> {
    nonzero(cv, &cv.call_method1("bitwise_and", (a, b))?)
}

struct Reference<'py> {
    cv: Bound<'py, PyModule>,
    mask: Bound<'py, PyAny>,
    contours: Bound<'py, PyAny>,
    expanded: Bound<'py, PyAny>,
    kernel: Bound<'py, PyAny>,
    count: f64,
    topology: Counts,
}

impl<'py> Reference<'py> {
    fn new(py: Python<'py>, mask: &Bound<'py, PyAny>, tolerance: i32) -> PyResult<Self> {
        let cv = py.import("cv2")?;
        let contours = boundary(&cv, mask)?;
        let d = i64::from(tolerance.max(0)) * 2 + 1;
        let kernel = cv.call_method1(
            "getStructuringElement",
            (cv.getattr("MORPH_ELLIPSE")?, (d, d)),
        )?;
        let expanded = cv.call_method1("dilate", (&contours, &kernel))?;
        let count = nonzero(&cv, &contours)?;
        Ok(Self {
            cv,
            mask: mask.clone(),
            contours,
            expanded,
            kernel,
            count,
            topology: topology(py, mask)?,
        })
    }
    fn f1(&self, mask: &Bound<'py, PyAny>) -> PyResult<f64> {
        let contours = boundary(&self.cv, mask)?;
        let count = nonzero(&self.cv, &contours)?;
        if self.count == 0. || count == 0. {
            return Ok(if self.count == count { 1. } else { 0. });
        }
        let expanded = self.cv.call_method1("dilate", (&contours, &self.kernel))?;
        let precision = overlap(&self.cv, &contours, &self.expanded)? / count;
        let recall = overlap(&self.cv, &self.contours, &expanded)? / self.count;
        if precision + recall == 0. {
            return Ok(0.);
        }
        Ok(2. * precision * recall / (precision + recall))
    }
    fn score(&self, mask: &Bound<'py, PyAny>) -> PyResult<f64> {
        let union = nonzero(
            &self.cv,
            &self.cv.call_method1("bitwise_or", (&self.mask, mask))?,
        )?;
        let iou = if union == 0. {
            1.
        } else {
            overlap(&self.cv, &self.mask, mask)? / union
        };
        let predicted = topology(mask.py(), mask)?;
        let components = self.topology.0.abs_diff(predicted.0) as f64;
        let holes = self.topology.1.abs_diff(predicted.1) as f64;
        let relation = 1. / (1. + components * 0.6 + holes * 0.8);
        Ok(iou * 0.55 + self.f1(mask)? * 0.30 + relation * 0.15)
    }
}
#[pyfunction]
fn boundary_f1(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    tolerance: i32,
) -> PyResult<f64> {
    Reference::new(py, a, tolerance)?.f1(b)
}
#[pyfunction]
fn rank_masks<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    candidates: &Bound<'py, PyList>,
    pipeline: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyList>, usize)> {
    let reference = Reference::new(py, target, 2)?;
    let check = py
        .import("contour.application.preview_cancellation")?
        .getattr("raise_if_preview_cancelled")?;
    let mut best: Vec<(f64, Bound<'py, PyDict>)> = Vec::with_capacity(13);
    let (h, w) = target.getattr("shape")?.extract::<Shape>()?;
    let color = image.getattr("ndim")?.extract::<usize>()? == 3;
    for cfg in candidates.iter() {
        check.call0()?;
        let prep = pipeline.call_method1("from_dict", (&cfg,))?;
        let mut mask = binary_mask(py, &prep.call_method1("apply", (image,))?)?;
        if mask.getattr("shape")?.extract::<Shape>()? != (h, w) {
            let opts = PyDict::new(py);
            opts.set_item("interpolation", reference.cv.getattr("INTER_NEAREST")?)?;
            mask = reference
                .cv
                .call_method("resize", (mask, (w, h)), Some(&opts))?;
        }
        let mut score = reference.score(&mask)?;
        let mut color_step = false;
        let mut split = false;
        for step in prep.getattr("steps")?.try_iter()? {
            let op = step?.getattr("operation")?;
            color_step |= op.eq("color_binarize")?;
            split |= op.eq("watershed_split")?;
        }
        if color && color_step {
            score += 0.02;
        }
        if reference.topology.0 > 1 && split {
            score += 0.02;
        }
        let pos = best.partition_point(|(v, _)| *v >= score);
        if pos < 12 {
            let row = PyDict::new(py);
            row.set_item("mask", mask)?;
            row.set_item("score", score)?;
            row.set_item("config", cfg)?;
            best.insert(pos, (score, row));
            best.truncate(12);
        }
    }
    Ok((
        PyList::new(py, best.into_iter().map(|(_, row)| row))?,
        candidates.len(),
    ))
}

#[pyfunction]
fn tune_render<'py>(
    py: Python<'py>,
    shape: Shape,
    polys: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let result = np.call_method1("zeros", (shape, np.getattr("uint8")?))?;
    for hole in [false, true] {
        for obj in polys.try_iter()? {
            let obj = obj?;
            if obj.getattr("is_hole")?.is_truthy()? != hole {
                continue;
            }
            let points = obj.getattr("points")?;
            if points.len()? < 3 {
                continue;
            }
            let coords = np
                .call_method1("rint", (points,))?
                .call_method1("astype", (np.getattr("int32")?,))?;
            cv.call_method1(
                "fillPoly",
                (&result, vec![coords], if hole { 0 } else { 255 }),
            )?;
        }
    }
    Ok(result)
}

type BestFit<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, f64, f64, usize);
#[pyfunction]
fn tune_contours<'py>(
    py: Python<'py>,
    target: &Bound<'py, PyAny>,
    masks: &Bound<'py, PyList>,
    settings: &Bound<'py, PyList>,
    objects: usize,
) -> PyResult<BestFit<'py>> {
    let reference = Reference::new(py, target, 2)?;
    let check = py
        .import("contour.application.preview_cancellation")?
        .getattr("raise_if_preview_cancelled")?;
    let shape = target.getattr("shape")?.extract::<Shape>()?;
    let mut best = None;
    let mut highest = f64::NEG_INFINITY;
    for row in masks.iter() {
        let mask = row.get_item("mask")?;
        let prior = row.get_item("score")?.extract::<f64>()?;
        for config in settings.iter() {
            check.call0()?;
            let polygons =
                crate::vector::extraction::vector_extract(py, &mask, &config)?.into_bound(py);
            let painted = tune_render(py, shape, &polygons)?;
            let mut n = 0usize;
            for p in polygons.try_iter()? {
                n += usize::from(!p?.getattr("is_hole")?.is_truthy()?);
            }
            let penalty = 1. / (1. + n.max(1).abs_diff(objects.max(1)) as f64 * 0.25);
            let score = (reference.score(&painted)? * 0.85 + prior * 0.15) * penalty;
            if score > highest {
                highest = score;
                best = Some((
                    row.get_item("config")?,
                    config,
                    score,
                    prior,
                    masks.len() * settings.len(),
                ));
            }
        }
    }
    best.ok_or_else(|| {
        PyRuntimeError::new_err("Auto tune could not find a matching configuration.")
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    reference::register(m)?;
    planning::register(m)?;
    m.add_function(wrap_pyfunction!(tune_render, m)?)?;
    m.add_function(wrap_pyfunction!(tune_contours, m)?)?;
    m.add_function(wrap_pyfunction!(rank_masks, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_f1, m)?)?;
    m.add_function(wrap_pyfunction!(mask_topology, m)?)
}
