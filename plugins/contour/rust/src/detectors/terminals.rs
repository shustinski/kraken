use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
struct End {
    width: f64,
    ux: f64,
    uy: f64,
    nx: f64,
    ny: f64,
    x: f64,
    y: f64,
}
impl End {
    fn read(e: &Bound<'_, PyAny>) -> PyResult<Self> {
        let width = e.getattr("length")?.extract()?;
        let (x, y): (f64, f64) = super::spatial::edge_point(e, width / 2., 0.)?;
        Ok(Self {
            width,
            ux: e.getattr("ux")?.extract()?,
            uy: e.getattr("uy")?.extract()?,
            nx: e.getattr("nx")?.extract()?,
            ny: e.getattr("ny")?.extract()?,
            x,
            y,
        })
    }
    fn point(&self, t: f64, n: f64) -> (f64, f64) {
        (
            self.x + self.width * (t * self.ux + n * self.nx),
            self.y + self.width * (t * self.uy + n * self.ny),
        )
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        poly: &Bound<'py, PyAny>,
        sign: f64,
        world: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let w = self.width;
        let affine = if world {
            (
                w * sign * self.ux,
                w * self.nx,
                w * sign * self.uy,
                w * self.ny,
                self.x,
                self.y,
            )
        } else {
            let (ux, uy, nx, ny) = (
                sign * self.ux / w,
                sign * self.uy / w,
                self.nx / w,
                self.ny / w,
            );
            (
                ux,
                uy,
                nx,
                ny,
                -(self.x * ux + self.y * uy),
                -(self.x * nx + self.y * ny),
            )
        };
        py.import("shapely.affinity")?
            .getattr("affine_transform")?
            .call1((poly, affine))
    }
    fn window<'py>(
        &self,
        py: Python<'py>,
        e: &Bound<'py, PyAny>,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut points = vec![];
        for (t, n) in [(a, b), (c, b), (c, d), (a, d)] {
            points.push(super::spatial::edge_point(
                e,
                (t + 0.5) * self.width,
                n * self.width,
            )?);
        }
        py.import("shapely")?.getattr("Polygon")?.call1((points,))
    }
}
struct Landing<'py> {
    end: End,
    sign: f64,
    donor: Option<i64>,
    footprint: Option<Bound<'py, PyAny>>,
    occupied: bool,
}
fn mask(
    layer: &Bound<'_, PyAny>,
    window: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<bool>>> {
    let mut result = vec![vec![false; 9]; 8];
    let intersect = layer.py().import("shapely")?.getattr("intersects_xy")?;
    for pair in layer.call_method1("nearby", (window,))?.try_iter()? {
        let polygon = pair?.get_item(1)?;
        let rows: Vec<Vec<bool>> = intersect
            .call1((polygon, x, y))?
            .call_method0("tolist")?
            .extract()?;
        for (i, row) in rows.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                result[i][j] |= value;
            }
        }
    }
    Ok(result)
}
#[pyfunction]
pub fn terminal_predictions<'py>(
    py: Python<'py>,
    tips: Vec<Bound<'py, PyAny>>,
    tracks: Bound<'py, PyAny>,
    pads: Bound<'py, PyAny>,
    vias: Bound<'py, PyAny>,
    coverage: Bound<'py, PyAny>,
    check_cancel: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let t = [-1.24, -0.93, -0.63, -0.28, -0.0, 0.28, 0.63, 0.93, 1.24];
    let n = [-1.32, -0.88, -0.47, -0.11, 0.16, 0.43, 0.83, 1.21];
    let array = py.import("numpy")?.getattr("asarray")?;
    let mut groups: Vec<Vec<Landing<'py>>> = vec![];
    let mut keys: HashMap<(i64, Vec<u8>), usize> = HashMap::new();
    for edge in tips {
        check_cancel.call0()?;
        let e = End::read(&edge)?;
        let context = e.window(py, &edge, -1.3, -1.4, 1.3, 1.3)?;
        let mut xs = vec![];
        let mut ys = vec![];
        for nn in n {
            let points: Vec<_> = t.iter().map(|tt| e.point(*tt, nn)).collect();
            xs.push(points.iter().map(|p| p.0).collect::<Vec<_>>());
            ys.push(points.iter().map(|p| p.1).collect::<Vec<_>>());
        }
        let x = array.call1((xs,))?;
        let y = array.call1((ys,))?;
        let pad = mask(&pads, &context, &x, &y)?;
        if !pad[3][4] || pad.iter().flatten().all(|v| *v) {
            continue;
        }
        let metal = mask(&tracks, &context, &x, &y)?;
        if !metal[3][4] || metal[4][4] {
            continue;
        }
        let mut forward = vec![];
        let mut reflected = vec![];
        for matrix in [&metal, &pad] {
            for row in matrix {
                forward.extend(row.iter().map(|v| u8::from(*v)));
                reflected.extend(row.iter().rev().map(|v| u8::from(*v)));
            }
        }
        let sign = if forward <= reflected { 1. } else { -1. };
        let zone = e.window(py, &edge, -0.51, -1.26, 0.51, 0.01)?;
        let hits: Vec<_> = vias
            .call_method1("nearby", (&zone,))?
            .try_iter()?
            .collect::<PyResult<_>>()?;
        let mut landing = Landing {
            end: e,
            sign,
            donor: None,
            footprint: None,
            occupied: !hits.is_empty(),
        };
        if hits.len() == 1 {
            let key = hits[0].get_item(0)?.extract()?;
            let via = hits[0].get_item(1)?;
            if zone.call_method1("covers", (&via,))?.is_truthy()?
                && coverage.call1((&via,))?.extract::<f64>()? >= 1. - 1e-7
            {
                let donor = landing.end.transform(py, &via, sign, false)?;
                let kw = PyDict::new(py);
                kw.set_item("origin", (0, 0))?;
                let mirror = py
                    .import("shapely.affinity")?
                    .getattr("scale")?
                    .call((&donor, -1, 1), Some(&kw))?;
                let difference: f64 = donor
                    .call_method1("symmetric_difference", (mirror,))?
                    .getattr("area")?
                    .extract()?;
                if forward != reflected
                    || difference <= 0.15 * donor.getattr("area")?.extract::<f64>()?
                {
                    landing.donor = Some(key);
                    landing.footprint = Some(donor);
                }
            }
        }
        let log: f64 = py
            .import("math")?
            .getattr("log")?
            .call1((landing.end.width,))?
            .extract()?;
        let signature = ((log / 0.1).round_ties_even() as i64, forward.min(reflected));
        let index = if let Some(i) = keys.get(&signature) {
            *i
        } else {
            let i = groups.len();
            keys.insert(signature, i);
            groups.push(vec![]);
            i
        };
        groups[index].push(landing);
    }
    let result = PyList::empty(py);
    for landings in groups {
        check_cancel.call0()?;
        let mut donors: Vec<(i64, Bound<'py, PyAny>)> = vec![];
        for v in &landings {
            if let (Some(id), Some(p)) = (v.donor, &v.footprint) {
                if let Some(existing) = donors.iter_mut().find(|item| item.0 == id) {
                    existing.1 = p.clone();
                } else {
                    donors.push((id, p.clone()));
                }
            }
        }
        if donors.len() < 3 || (donors.len() as f64) < 0.75 * landings.len() as f64 {
            continue;
        }
        let template = &donors[0].1;
        let mut good = true;
        for (_, p) in &donors {
            let intersect: f64 = template
                .call_method1("intersection", (p,))?
                .getattr("area")?
                .extract()?;
            let union: f64 = template
                .call_method1("union", (p,))?
                .getattr("area")?
                .extract()?;
            if intersect < 0.70 * union {
                good = false;
                break;
            }
        }
        if !good {
            continue;
        }
        for landing in &landings {
            if landing.occupied {
                continue;
            }
            check_cancel.call0()?;
            let patch = landing.end.transform(py, template, landing.sign, true)?;
            if coverage.call1((&patch,))?.extract::<f64>()? >= 1. - 1e-7 {
                result.append((patch, donors.len(), landings.len(), landing.end.width))?;
            }
        }
    }
    Ok(result)
}

#[pyfunction]
pub fn terminal_transform<'py>(
    py: Python<'py>,
    edge: &Bound<'py, PyAny>,
    sign: f64,
    polygon: Bound<'py, PyAny>,
    to_world: bool,
) -> PyResult<Bound<'py, PyAny>> {
    End::read(edge)?.transform(py, &polygon, sign, to_world)
}
#[pyfunction]
pub fn terminal_mask<'py>(
    py: Python<'py>,
    layer: &Bound<'py, PyAny>,
    window: Bound<'py, PyAny>,
    x: Bound<'py, PyAny>,
    y: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("bool_")?)?;
    let result = np
        .getattr("zeros")?
        .call((x.getattr("shape")?,), Some(&kw))?;
    let intersects = py.import("shapely")?.getattr("intersects_xy")?;
    for pair in layer.call_method1("nearby", (window,))?.try_iter()? {
        result.call_method1(
            "__ior__",
            (intersects.call1((pair?.get_item(1)?, &x, &y))?,),
        )?;
    }
    Ok(result)
}
