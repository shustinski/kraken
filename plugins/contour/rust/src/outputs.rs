//! Convert whole ordered result sets to editor records at the UI boundary.
mod hybrid;
use crate::geometry::{integer_points, polygon_metrics};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
type Point = (f64, f64);

struct Hit<'py> {
    item: Bound<'py, PyAny>,
    x: f64,
    y: f64,
    distance: f64,
    score: f64,
}

#[pyfunction]
fn merge_hits<'py>(py: Python<'py>, items: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    merge_candidates(py, items, |item| {
        let width = item.getattr("width")?.extract::<f64>()?;
        let height = item.getattr("height")?.extract::<f64>()?;
        Ok((
            item.getattr("center_x")?.extract()?,
            item.getattr("center_y")?.extract()?,
            (width.max(height) + 2.).abs(),
        ))
    })
}

#[pyfunction]
fn merge_detections<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    merge_candidates(py, items, |item| {
        let bbox = item.getattr("bbox")?;
        let width = bbox.get_item(2)?.extract::<f64>()?;
        let height = bbox.get_item(3)?.extract::<f64>()?;
        Ok((
            item.getattr("x")?.extract()?,
            item.getattr("y")?.extract()?,
            width.max(height) + 2.,
        ))
    })
}

fn merge_candidates<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
    geometry: impl Fn(&Bound<'py, PyAny>) -> PyResult<(f64, f64, f64)>,
) -> PyResult<Bound<'py, PyList>> {
    let mut hits = Vec::with_capacity(items.len()?);
    for item in items.try_iter()? {
        let item = item?;
        let (x, y, distance) = geometry(&item)?;
        hits.push(Hit {
            x,
            y,
            distance,
            score: item.getattr("score")?.extract()?,
            item,
        });
    }
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let data: Vec<_> = hits.iter().map(|h| (h.x, h.y, h.distance)).collect();
    let kept = PyList::empty(py);
    for i in crate::via::suppress_overlaps(&data) {
        kept.append(&hits[i].item)?;
    }
    Ok(kept)
}

fn ellipse_basis(py: Python<'_>) -> PyResult<Vec<Point>> {
    // Preserve NumPy trigonometry at rounding boundaries, once per output.
    let np = py.import("numpy")?;
    (0..20)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / 20.;
            Ok((
                np.call_method1("cos", (a,))?.extract()?,
                np.call_method1("sin", (a,))?.extract()?,
            ))
        })
        .collect()
}

fn via_points(hit: &Bound<'_, PyAny>, basis: &[Point]) -> PyResult<Vec<Point>> {
    let x = hit.getattr("center_x")?.extract::<f64>()?;
    let y = hit.getattr("center_y")?.extract::<f64>()?;
    let w = hit.getattr("width")?.extract::<f64>()?;
    let h = hit.getattr("height")?.extract::<f64>()?;
    if !basis.is_empty() {
        return Ok(basis
            .iter()
            .map(|(u, v)| (x + u * (w * 0.5), y + v * (h * 0.5)))
            .collect());
    }
    let l = (x - w * 0.5).round_ties_even();
    let t = (y - h * 0.5).round_ties_even();
    let r = l + w.round_ties_even().max(1.);
    let b = t + h.round_ties_even().max(1.);
    Ok(vec![(l, t), (r, t), (r, b), (l, b)])
}

#[pyfunction]
#[pyo3(signature=(items,shape,category))]
fn output_polygons<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
    shape: &str,
    category: Option<&str>,
) -> PyResult<Bound<'py, PyList>> {
    let polygon = py.import("contour.domain")?.getattr("PolygonData")?;
    let result = PyList::empty(py);
    let options = PyDict::new(py);
    options.set_item("_points_normalized", true)?;
    let basis = if category.is_none() && shape == "polygon" && !items.is_empty()? {
        ellipse_basis(py)?
    } else {
        Vec::new()
    };
    for (i, item) in items.try_iter()?.enumerate() {
        let item = item?;
        let (raw, hole, parent, score) = if category.is_some() {
            (
                item.getattr("points")?,
                item.getattr("is_hole")?.is_truthy()?,
                item.getattr("parent_id")?.extract::<Option<i64>>()?,
                None,
            )
        } else {
            (
                PyList::new(py, via_points(&item, &basis)?)?.into_any(),
                false,
                None,
                Some(item.getattr("score")?.extract::<f64>()?.clamp(0., 100.)),
            )
        };
        let points = integer_points(py, &raw)?;
        let (area, perimeter, bbox) = polygon_metrics(points.extract()?)?;
        result.append(polygon.call(
            (
                i + 1,
                points,
                hole,
                parent,
                category.unwrap_or("via"),
                shape,
                area,
                perimeter,
                bbox,
                score,
            ),
            Some(&options),
        )?)?;
    }
    Ok(result)
}

#[pyfunction]
fn raster_detections<'py>(
    py: Python<'py>,
    shape: (usize, usize),
    items: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let mask = np.call_method1("zeros", (shape, np.getattr("uint8")?))?;
    let ellipse = cv.getattr("ellipse")?;
    let line = cv.getattr("LINE_8")?;
    for item in items.try_iter()? {
        let item = item?;
        let coordinate = |name: &str| -> PyResult<i64> {
            Ok(item.getattr(name)?.extract::<f64>()?.round_ties_even() as i64)
        };
        let center = (coordinate("x")?, coordinate("y")?);
        let radius = if item.hasattr("diameter_estimate")? {
            item.getattr("diameter_estimate")?
                .extract::<Option<f64>>()?
                .unwrap_or(0.)
                * 0.5
        } else {
            0.
        };
        let axes = if radius > 0. {
            let r = radius.round_ties_even().max(1.) as i64;
            (r, r)
        } else {
            let bbox = item.getattr("bbox")?;
            let axis = |i: usize| -> PyResult<i64> {
                Ok(((bbox.get_item(i)?.extract::<f64>()? * 0.5) as i64).max(1))
            };
            (axis(2)?, axis(3)?)
        };
        ellipse.call1((&mask, center, axes, 0., 0., 360., 255, -1, &line))?;
    }
    Ok(mask)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    hybrid::register(m)?;
    m.add_function(wrap_pyfunction!(raster_detections, m)?)?;
    m.add_function(wrap_pyfunction!(merge_detections, m)?)?;
    m.add_function(wrap_pyfunction!(merge_hits, m)?)?;
    m.add_function(wrap_pyfunction!(output_polygons, m)?)
}
