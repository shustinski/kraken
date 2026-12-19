use super::topology::{vector_filled_iou, vector_repair};
use super::{
    vector_adaptive, vector_compress_axes, vector_dedupe, vector_remove_acute, vector_vertex_angle,
    Point,
};
use pyo3::prelude::*;

pub(super) fn integer_points(_py: Python<'_>, points: Vec<Point>) -> PyResult<Vec<Point>> {
    crate::geometry::normalize_ring(points)
}
pub(super) fn valid(py: Python<'_>, points: &[Point]) -> PyResult<bool> {
    if points.len() >= 16 {
        crate::geometry::valid_geos(py, points)
    } else {
        Ok(crate::geometry::ring_valid_small(points.to_vec()))
    }
}
#[pyfunction]
pub fn vector_meets_angle(points: Vec<Point>, min_angle: f64) -> bool {
    if min_angle <= 0. || points.len() < 3 {
        return true;
    }
    let limit = min_angle.clamp(0., 180.);
    let n = points.len();
    (0..n).all(|i| {
        vector_vertex_angle(points[(i + n - 1) % n], points[i], points[(i + 1) % n]) >= limit - 1e-3
    })
}
fn clean(points: Vec<Point>, angle: f64) -> Vec<Point> {
    vector_dedupe(
        vector_remove_acute(vector_dedupe(points, 0.35), angle),
        0.35,
    )
}
#[pyfunction]
pub fn vector_repair_invalid(
    py: Python<'_>,
    points: Vec<Point>,
    raw: &Bound<'_, PyAny>,
    shape: (i64, i64),
    config: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Point>>> {
    let repaired = vector_repair(py, shape, None, raw, false, None)?;
    let repaired = if repaired.is_some() {
        repaired
    } else {
        vector_repair(
            py,
            shape,
            Some(points.clone()),
            &py.None().into_bound(py),
            false,
            Some(points),
        )?
    };
    let Some(mut repaired) = repaired else {
        return Ok(None);
    };
    let validated = repaired.clone();
    let epsilon = config.getattr("epsilon")?.extract::<f64>()?;
    let angle = config.getattr("min_polygon_angle")?.extract::<f64>()?;
    if epsilon > 0. {
        let arr = crate::geometry::point_array(py, &repaired, "float32", |v| v as f32)?
            .call_method1("reshape", (-1, 1, 2))?;
        let epsilon = if config.getattr("epsilon_relative")?.is_truthy()? {
            epsilon
                * py.import("cv2")?
                    .getattr("arcLength")?
                    .call1((&arr, true))?
                    .extract::<f64>()?
        } else {
            epsilon
        };
        if epsilon > 0. {
            let approx = vector_adaptive(
                py,
                &arr,
                epsilon,
                config.getattr("preserve_corners")?.extract()?,
            )?
            .into_bound(py);
            if !approx.is_none() && approx.len()? >= 3 {
                let simple = super::contour_points(py, &approx)?;
                let simple = clean(integer_points(py, simple)?, angle);
                if simple.len() >= 3
                    && vector_filled_iou(py, repaired.clone(), simple.clone(), shape)? >= 0.98
                    && vector_meets_angle(simple.clone(), angle)
                {
                    repaired = simple;
                }
            }
        }
    }
    let candidate = clean(integer_points(py, repaired)?, angle);
    if candidate.len() < 3
        || (candidate != validated && !valid(py, &candidate)?)
        || !vector_meets_angle(candidate.clone(), angle)
    {
        return Ok(None);
    }
    Ok(Some(candidate))
}
pub(super) struct Finalization {
    pub via: bool,
    compress_axes: bool,
    angle: f64,
}
impl Finalization {
    pub fn read(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let object = config.getattr("object_type")?;
        let boxed = config.getattr("output_mode")?.eq("box")?;
        Ok(Self {
            via: object.eq("via")? || boxed,
            compress_axes: object.eq("conductor")? && !boxed,
            angle: config.getattr("min_polygon_angle")?.extract()?,
        })
    }
    pub fn apply(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        raw: &Bound<'_, PyAny>,
        shape: (i64, i64),
        config: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Vec<Point>>> {
        let mut points = clean(integer_points(py, points)?, self.angle);
        if self.compress_axes {
            points = vector_dedupe(vector_compress_axes(points, 0.5), 0.35);
        }
        if points.len() < 3 {
            return Ok(None);
        }
        if self.via || valid(py, &points)? {
            return Ok(Some(points));
        }
        vector_repair_invalid(py, points, raw, shape, config)
    }
}
#[pyfunction]
pub fn vector_finalize(
    py: Python<'_>,
    points: Vec<Point>,
    raw: &Bound<'_, PyAny>,
    shape: (i64, i64),
    config: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Point>>> {
    Finalization::read(config)?.apply(py, points, raw, shape, config)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_meets_angle, m)?)?;
    m.add_function(wrap_pyfunction!(vector_repair_invalid, m)?)?;
    m.add_function(wrap_pyfunction!(vector_finalize, m)?)?;
    Ok(())
}
