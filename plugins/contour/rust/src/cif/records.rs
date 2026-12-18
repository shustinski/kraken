//! Decode the legacy line-based format and both native primitive readers
//! into the same image-space editor records. CIF uses a bottom-left origin.
use crate::geometry::polygon_metrics;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};
type Size = (i64, i64);
type Decoded<'py> = (Option<String>, Option<Size>, Bound<'py, PyList>);
type BoxData = (i64, i64, i64, i64, i64, i64);

fn number(py: Python<'_>, token: &str) -> PyResult<i64> {
    let s = token.trim_end_matches(';');
    match s.parse() {
        Ok(v) => Ok(v),
        Err(_) => py.import("builtins")?.call_method1("int", (s,))?.extract(),
    }
}

struct Records<'py> {
    constructor: Bound<'py, PyAny>,
    options: Bound<'py, PyDict>,
    name: Option<String>,
    size: Option<Size>,
    rows: Bound<'py, PyList>,
}

impl<'py> Records<'py> {
    fn new(constructor: &Bound<'py, PyAny>) -> PyResult<Self> {
        let py = constructor.py();
        let options = PyDict::new(py);
        options.set_item("_points_normalized", true)?;
        Ok(Self {
            constructor: constructor.clone(),
            options,
            name: None,
            size: None,
            rows: PyList::empty(py),
        })
    }
    fn finish(self) -> Decoded<'py> {
        (self.name, self.size, self.rows)
    }
    fn header(&mut self, line: &str) -> PyResult<()> {
        let (Some(a), Some(b)) = (line.find('('), line.rfind(')')) else {
            return Ok(());
        };
        if b <= a {
            return Ok(());
        }
        let content = line[a + 1..b].replace(';', " ");
        let mut fields = content.split_whitespace();
        match (fields.next(), fields.next(), fields.next()) {
            (Some("R"), Some(name), _) => self.name = Some(name.to_string()),
            (Some("S"), Some(w), Some(h)) => {
                let py = self.rows.py();
                self.size = Some((number(py, w)?, number(py, h)?));
            }
            _ => (),
        }
        Ok(())
    }
    fn height(&self, error: &str) -> PyResult<i64> {
        self.size
            .map(|(_, h)| h)
            .ok_or_else(|| PyValueError::new_err(error.to_owned()))
    }
    fn append(&self, points: Vec<(i64, i64)>, via: bool) -> PyResult<()> {
        let coords: Vec<_> = points.iter().map(|&(x, y)| (x as f64, y as f64)).collect();
        let data = if via {
            PyList::new(self.rows.py(), coords.iter().copied())?
        } else {
            PyList::new(self.rows.py(), points)?
        };
        let (area, length, bbox) = polygon_metrics(coords)?;
        let (category, hint) = if via {
            ("via", "box")
        } else {
            ("conductor", "polygon")
        };
        let item = self.constructor.call(
            (
                self.rows.len() + 1,
                data,
                false,
                self.rows.py().None(),
                category,
                hint,
                area,
                length,
                bbox,
            ),
            Some(&self.options),
        )?;
        self.rows.append(item)
    }
    fn polygon(&self, mut points: Vec<(i64, i64)>, height: i64) -> PyResult<()> {
        if points.len() >= 2 && points.first() == points.last() {
            points.pop();
        }
        if points.len() < 3 {
            return Ok(());
        }
        for p in &mut points {
            p.1 = minus(height, p.1)?;
        }
        self.append(points, false)
    }
    fn via(&self, (w, h, x, y, rx, ry): BoxData, height: i64) -> PyResult<()> {
        let points = if rx >= 0 && ry == 0 {
            let (w, h) = (w.max(1), h.max(1));
            let left = minus(x, w / 2)?;
            let top = minus(minus(height, y)?, h / 2)?;
            let right = minus(left, -w)?;
            let bottom = minus(top, -h)?;
            vec![(left, top), (right, top), (right, bottom), (left, bottom)]
        } else {
            let mut points = super::cif_rotated_box(
                w as f64, h as f64, x as f64, y as f64, rx as f64, ry as f64,
            )?;
            for p in &mut points {
                p.1 = minus(height, p.1)?;
            }
            points
        };
        self.append(points, true)
    }
}

fn minus(x: i64, y: i64) -> PyResult<i64> {
    x.checked_sub(y)
        .ok_or_else(|| PyValueError::new_err("CIF coordinate out of range"))
}

#[pyfunction]
fn cif_simple_records<'py>(
    py: Python<'py>,
    text: &str,
    constructor: &Bound<'py, PyAny>,
    missing_size: &str,
) -> PyResult<Decoded<'py>> {
    let mut records = Records::new(constructor)?;
    for (index, line) in text
        .split([
            '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}',
            '\u{2029}',
        ])
        .enumerate()
    {
        if index % 1024 == 0 {
            py.detach(std::thread::yield_now);
            py.check_signals()?;
        }
        let line = line.trim();
        if line.starts_with("( R ") || line.starts_with("( S ") {
            records.header(line)?;
            continue;
        }
        if !line.starts_with("P ") && !line.starts_with("B ") {
            continue;
        }
        let height = records.height(missing_size)?;
        let fields: Vec<_> = line[2..].trim_end_matches(';').split_whitespace().collect();
        if line.starts_with("B ") {
            if let [w, h, x, y] = fields[..] {
                records.via(
                    (
                        number(py, w)?,
                        number(py, h)?,
                        number(py, x)?,
                        number(py, y)?,
                        1,
                        0,
                    ),
                    height,
                )?;
            }
        } else if fields.len() >= 6 && fields.len() % 2 == 0 {
            let points = fields
                .chunks_exact(2)
                .map(|p| Ok((number(py, p[0])?, number(py, p[1])?)))
                .collect::<PyResult<_>>()?;
            records.polygon(points, height)?;
        }
    }
    Ok(records.finish())
}

#[pyfunction]
fn cif_records<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    constructor: &Bound<'py, PyAny>,
    missing_size: &str,
) -> PyResult<Decoded<'py>> {
    let classes = py.import("contour.infrastructure.cif_primitives")?;
    let comment = classes.getattr("CifComment")?;
    let rect = classes.getattr("CifBox")?;
    let polygon = classes.getattr("CifPolygon")?;
    let mut records = Records::new(constructor)?;
    for (i, item) in source.try_iter()?.enumerate() {
        if i % 1024 == 0 {
            py.detach(std::thread::yield_now);
            py.check_signals()?;
        }
        let item = item?;
        if item.is_instance(&comment)? {
            records.header(&item.getattr("content")?.extract::<String>()?)?;
        } else if item.is_instance(&rect)? {
            let get = |name: &str| item.getattr(name)?.extract::<i64>();
            records.via(
                (
                    get("width")?,
                    get("height")?,
                    get("center_x")?,
                    get("center_y")?,
                    get("rotation_x")?,
                    get("rotation_y")?,
                ),
                records.height(missing_size)?,
            )?;
        } else if item.is_instance(&polygon)? {
            records.polygon(
                item.getattr("points")?.extract()?,
                records.height(missing_size)?,
            )?;
        }
    }
    Ok(records.finish())
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cif_simple_records, m)?)?;
    m.add_function(wrap_pyfunction!(cif_records, m)?)
}
