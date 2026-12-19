use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyByteArray, PyDict},
};
fn number(p: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    p.get_item(key)?.map(|v| v.extract()).unwrap_or(Ok(default))
}
fn boolean(p: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    p.get_item(key)?
        .map(|v| v.is_truthy())
        .unwrap_or(Ok(default))
}
fn dtype<'py>(
    np: &Bound<'py, PyModule>,
    a: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    a.call_method1("astype", (np.getattr(name)?,))
}
fn zero<'py>(py: Python<'py>, a: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr(name)?)?;
    np.call_method("zeros_like", (a,), Some(&kw))
}
fn gray<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let data = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (image,))?;
    if data.getattr("ndim")?.extract::<usize>()? == 3 {
        let cv = py.import("cv2")?;
        let code = if data.getattr("shape")?.get_item(2)?.extract::<usize>()? == 4 {
            "COLOR_BGRA2GRAY"
        } else {
            "COLOR_BGR2GRAY"
        };
        return cv.call_method1("cvtColor", (data, cv.getattr(code)?));
    }
    Ok(data)
}
fn normalize<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    if a.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, a, "uint8");
    }
    let kw = PyDict::new(py);
    kw.set_item("copy", false)?;
    let a = np.call_method("nan_to_num", (a,), Some(&kw))?;
    let max = np
        .call_method1("max", (np.call_method1("abs", (&a,))?,))?
        .extract::<f64>()?;
    if max <= 1e-6 {
        return zero(py, &a, "uint8");
    }
    let scaled = np.call_method1("divide", (&a, max))?;
    let clipped = np.call_method1("clip", (scaled, 0., 1.))?;
    dtype(&np, &np.call_method1("multiply", (clipped, 255.))?, "uint8")
}
fn smooth<'py>(
    cv: &Bound<'py, PyModule>,
    a: &Bound<'py, PyAny>,
    enabled: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if enabled {
        cv.call_method1("GaussianBlur", (a, (3, 3), 0))
    } else {
        Ok(a.clone())
    }
}
fn method(name: &str) -> &str {
    match name.trim().to_lowercase().as_str() {
        "scharr" => "scharr",
        "laplacian" => "laplacian",
        "log" => "log",
        "auto_canny" | "canny" | "canny_auto" => "auto_canny",
        "structured" | "hed" | "ml" => "structured",
        "ridge" => "ridge",
        "phase_congruency" | "phase" | "phasecongruency" | "pc" => "phase_congruency",
        "combined" => "combined",
        _ => "sobel",
    }
}
fn derivative<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    op: &str,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let g = gray(py, image)?;
    if g.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, &g, "uint8");
    }
    let g = smooth(&cv, &g, boolean(p, "smooth", true)?)?;
    let mut k = number(p, "ksize", 3.)?.max(1.) as i64;
    if k % 2 == 0 {
        k += 1;
    }
    let kw = PyDict::new(py);
    kw.set_item("ksize", k)?;
    if op == "laplacian" {
        let l = cv.call_method("Laplacian", (&g, cv.getattr("CV_32F")?), Some(&kw))?;
        return normalize(py, &np.call_method1("abs", (l,))?);
    }
    let (x, y) = if op == "scharr" {
        (
            cv.call_method1("Scharr", (&g, cv.getattr("CV_32F")?, 1, 0))?,
            cv.call_method1("Scharr", (&g, cv.getattr("CV_32F")?, 0, 1))?,
        )
    } else {
        (
            cv.call_method("Sobel", (&g, cv.getattr("CV_32F")?, 1, 0), Some(&kw))?,
            cv.call_method("Sobel", (&g, cv.getattr("CV_32F")?, 0, 1), Some(&kw))?,
        )
    };
    normalize(py, &cv.call_method1("magnitude", (x, y))?)
}
fn log_map<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    sigmas: Vec<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let g = gray(py, image)?;
    if g.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, &g, "uint8");
    }
    let g = dtype(&np, &g, "float32")?;
    let mut acc = zero(py, &g, "float32")?;
    for sigma in sigmas {
        let sigma = sigma.max(0.4);
        let b = cv.call_method1("GaussianBlur", (&g, (0, 0), sigma))?;
        let kw = PyDict::new(py);
        kw.set_item("ksize", 3)?;
        let l = cv.call_method("Laplacian", (b, cv.getattr("CV_32F")?), Some(&kw))?;
        let local = np.call_method1("multiply", (np.call_method1("abs", (l,))?, sigma * sigma))?;
        acc = np.call_method1("maximum", (acc, local))?;
    }
    normalize(py, &acc)
}
fn thin<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let g = gray(py, image)?;
    if g.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, &g, "uint8");
    }
    let b = smooth(&cv, &g, true)?;
    let x = cv.call_method1("Scharr", (&b, cv.getattr("CV_32F")?, 1, 0))?;
    let y = cv.call_method1("Scharr", (&b, cv.getattr("CV_32F")?, 0, 1))?;
    let normalized = normalize(py, &cv.call_method1("magnitude", (&x, &y))?)?;
    let angle = np.call_method1("degrees", (np.call_method1("arctan2", (&y, &x))?,))?;
    let negative = np.call_method1("less", (&angle, 0))?;
    angle.set_item(
        &negative,
        np.call_method1("add", (angle.get_item(&negative)?, 180))?,
    )?;
    let nb = PyBuffer::<u8>::get(&normalized)?;
    let ab = PyBuffer::<f32>::get(&angle)?;
    let err = || pyo3::exceptions::PyValueError::new_err("Expected contiguous thinning maps");
    let n = nb.as_slice(py).ok_or_else(err)?;
    let a = ab.as_slice(py).ok_or_else(err)?;
    let h = normalized
        .getattr("shape")?
        .get_item(0)?
        .extract::<usize>()?;
    let w = normalized
        .getattr("shape")?
        .get_item(1)?
        .extract::<usize>()?;
    let mut out = vec![0u8; n.len()];
    if h > 2 && w > 2 {
        for row in 1..h - 1 {
            for col in 1..w - 1 {
                let i = row * w + col;
                let ang = a[i].get();
                let (u, v) = if ((0. ..22.5).contains(&ang)) || ang >= 157.5 {
                    (i - 1, i + 1)
                } else if (22.5..67.5).contains(&ang) {
                    (i + w - 1, i - w + 1)
                } else if (67.5..112.5).contains(&ang) {
                    (i - w, i + w)
                } else {
                    (i + w + 1, i - w - 1)
                };
                if n[i].get() >= n[u].get() && n[i].get() >= n[v].get() {
                    out[i] = n[i].get();
                }
            }
        }
    }
    np.call_method1(
        "frombuffer",
        (PyByteArray::new(py, &out), np.getattr("uint8")?),
    )?
    .call_method1("reshape", ((h, w),))
}
fn ridge<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    sigma: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let g = gray(py, image)?;
    if g.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, &g, "uint8");
    }
    if let Ok(x) = cv.getattr("ximgproc") {
        if x.hasattr("RidgeDetectionFilter_create")? {
            let result = (|| -> PyResult<Bound<'py, PyAny>> {
                let d = x.call_method0("RidgeDetectionFilter_create")?;
                let r = d.call_method1("getRidgeFilteredImage", (&g,))?;
                normalize(py, &np.call_method1("abs", (dtype(&np, &r, "float32")?,))?)
            })();
            match result {
                Ok(r) => return Ok(r),
                Err(e) => {
                    if !e.matches(py, &cv.getattr("error")?)? {
                        return Err(e);
                    }
                }
            }
        }
    }
    let b = cv.call_method1(
        "GaussianBlur",
        (dtype(&np, &g, "float32")?, (0, 0), sigma.max(0.5)),
    )?;
    let kw = PyDict::new(py);
    kw.set_item("ksize", 3)?;
    let x = cv.call_method("Sobel", (&b, cv.getattr("CV_32F")?, 2, 0), Some(&kw))?;
    let y = cv.call_method("Sobel", (&b, cv.getattr("CV_32F")?, 0, 2), Some(&kw))?;
    let xy = cv.call_method("Sobel", (&b, cv.getattr("CV_32F")?, 1, 1), Some(&kw))?;
    let trace = np.call_method1("add", (&x, &y))?;
    let diff = np.call_method1("subtract", (&x, &y))?;
    let delta = np.call_method1(
        "add",
        (
            np.call_method1("power", (diff, 2))?,
            np.call_method1("multiply", (np.call_method1("multiply", (4., &xy))?, &xy))?,
        ),
    )?;
    let sqrt = np.call_method1("sqrt", (np.call_method1("maximum", (0., delta))?,))?;
    let max = np.call_method1("multiply", (0.5, np.call_method1("add", (&trace, &sqrt))?))?;
    let min = np.call_method1(
        "multiply",
        (0.5, np.call_method1("subtract", (&trace, &sqrt))?),
    )?;
    normalize(
        py,
        &np.call_method1(
            "maximum",
            (
                np.call_method1("abs", (max,))?,
                np.call_method1("abs", (min,))?,
            ),
        )?,
    )
}
fn phase<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let g = gray(py, image)?;
    if g.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, &g, "uint8");
    }
    let g = dtype(&np, &g, "float32")?;
    let h = g.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    let w = g.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    let scaled = h.max(w) > 768;
    let mut work = g.clone();
    if scaled {
        let scale = 768. / h.max(w) as f64;
        let kw = PyDict::new(py);
        kw.set_item("interpolation", cv.getattr("INTER_AREA")?)?;
        work = cv.call_method(
            "resize",
            (
                &g,
                (
                    (w as f64 * scale).round_ties_even() as i64,
                    (h as f64 * scale).round_ties_even() as i64,
                ),
            ),
            Some(&kw),
        )?;
    }
    let wh = work.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    let ww = work.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    let mean = np.call_method1("mean", (&work,))?.extract::<f64>()?;
    work = np.call_method1("subtract", (work, mean))?;
    let fftmod = np.getattr("fft")?;
    let fft = fftmod.call_method1("fftshift", (fftmod.call_method1("fft2", (&work,))?,))?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("float32")?)?;
    let y = np.call_method("linspace", (-0.5, 0.5, wh), Some(&kw))?;
    let x = np.call_method("linspace", (-0.5, 0.5, ww), Some(&kw))?;
    let kw = PyDict::new(py);
    kw.set_item("indexing", "ij")?;
    let grid = np.call_method("meshgrid", (y, x), Some(&kw))?;
    let y = grid.get_item(0)?;
    let x = grid.get_item(1)?;
    let radius = np.call_method1(
        "sqrt",
        (np.call_method1(
            "add",
            (
                np.call_method1("multiply", (&x, &x))?,
                np.call_method1("multiply", (&y, &y))?,
            ),
        )?,),
    )?;
    radius.set_item((wh / 2, ww / 2), 1.)?;
    let theta = np.call_method1("arctan2", (np.call_method1("negative", (&y,))?, &x))?;
    let low = np.call_method1(
        "divide",
        (
            1.,
            np.call_method1(
                "add",
                (
                    1.,
                    np.call_method1("power", (np.call_method1("divide", (&radius, 0.45))?, 30))?,
                ),
            )?,
        ),
    )?;
    let scales = number(p, "num_scales", 4.)?.max(1.) as i64;
    let orientations = number(p, "num_orientations", 6.)?.max(1.) as i64;
    let wavelength_min = number(p, "min_wavelength", 3.)?;
    let factor = number(p, "scale_factor", 2.1)?;
    let energy = zero(py, &work, "float32")?;
    let amplitude_total = zero(py, &work, "float32")?;
    let in_place = |target: &Bound<'py, PyAny>, value: &Bound<'py, PyAny>| -> PyResult<()> {
        let kw = PyDict::new(py);
        kw.set_item("out", target)?;
        np.call_method("add", (target, value), Some(&kw))?;
        Ok(())
    };
    for oi in 0..orientations {
        let angle = oi as f64 * std::f64::consts::PI / orientations as f64;
        let cos = np.call_method1("cos", (angle,))?;
        let sin = np.call_method1("sin", (angle,))?;
        let st = np.call_method1("sin", (&theta,))?;
        let ct = np.call_method1("cos", (&theta,))?;
        let ds = np.call_method1(
            "subtract",
            (
                np.call_method1("multiply", (&st, &cos))?,
                np.call_method1("multiply", (&ct, &sin))?,
            ),
        )?;
        let dc = np.call_method1(
            "add",
            (
                np.call_method1("multiply", (&ct, &cos))?,
                np.call_method1("multiply", (&st, &sin))?,
            ),
        )?;
        let angular = np.call_method1("abs", (np.call_method1("arctan2", (ds, dc))?,))?;
        let spread = (std::f64::consts::PI / orientations as f64 * 1.6).max(0.1);
        let af = np.call_method1(
            "exp",
            (np.call_method1(
                "divide",
                (
                    np.call_method1("negative", (np.call_method1("power", (angular, 2))?,))?,
                    2. * spread * spread,
                ),
            )?,),
        )?;
        let even_sum = zero(py, &work, "float32")?;
        let odd_sum = zero(py, &work, "float32")?;
        let amplitude_sum = zero(py, &work, "float32")?;
        for si in 0..scales {
            let wavelength = wavelength_min * factor.powi(si as i32);
            if wavelength == 0. {
                return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                    "float division by zero",
                ));
            }
            let fzero = 1. / wavelength;
            let logarithm =
                np.call_method1("log", (np.call_method1("divide", (&radius, fzero))?,))?;
            let denominator = np.call_method1(
                "multiply",
                (
                    2.,
                    np.call_method1("power", (np.call_method1("log", (0.55,))?, 2))?,
                ),
            )?;
            let lg = np.call_method1(
                "exp",
                (np.call_method1(
                    "divide",
                    (
                        np.call_method1("negative", (np.call_method1("power", (logarithm, 2))?,))?,
                        denominator,
                    ),
                )?,),
            )?;
            lg.set_item((wh / 2, ww / 2), 0.)?;
            let lg =
                np.call_method1("multiply", (np.call_method1("multiply", (lg, &low))?, &af))?;
            let filtered =
                fftmod.call_method1(
                    "ifft2",
                    (fftmod
                        .call_method1("ifftshift", (np.call_method1("multiply", (&fft, lg))?,))?,),
                )?;
            let even = dtype(&np, &filtered.getattr("real")?, "float32")?;
            let odd = dtype(&np, &filtered.getattr("imag")?, "float32")?;
            let amplitude = np.call_method1(
                "sqrt",
                (np.call_method1(
                    "add",
                    (
                        np.call_method1("multiply", (&even, &even))?,
                        np.call_method1("multiply", (&odd, &odd))?,
                    ),
                )?,),
            )?;
            in_place(&even_sum, &even)?;
            in_place(&odd_sum, &odd)?;
            in_place(&amplitude_sum, &amplitude)?;
        }
        let oe = np.call_method1(
            "sqrt",
            (np.call_method1(
                "add",
                (
                    np.call_method1("multiply", (&even_sum, &even_sum))?,
                    np.call_method1("multiply", (&odd_sum, &odd_sum))?,
                ),
            )?,),
        )?;
        let noise = np
            .call_method1("median", (&amplitude_sum,))?
            .extract::<f64>()?
            / (-np.call_method1("log", (0.5,))?.extract::<f64>()?);
        let term = np.call_method1(
            "multiply",
            (
                np.call_method1(
                    "multiply",
                    (noise, np.call_method1("sqrt", (scales as f64,))?),
                )?,
                2.,
            ),
        )?;
        let oe = np.call_method1("maximum", (np.call_method1("subtract", (oe, term))?, 0.))?;
        in_place(&energy, &oe)?;
        in_place(&amplitude_total, &amplitude_sum)?;
    }
    let map = np.call_method1(
        "divide",
        (energy, np.call_method1("add", (amplitude_total, 1e-4))?),
    )?;
    let mut map = np.call_method1("clip", (map, 0., 1.))?;
    if scaled {
        let kw = PyDict::new(py);
        kw.set_item("interpolation", cv.getattr("INTER_LINEAR")?)?;
        map = cv.call_method("resize", (map, (w, h)), Some(&kw))?;
    }
    dtype(&np, &np.call_method1("multiply", (map, 255.))?, "uint8")
}
#[pyfunction]
pub(crate) fn edge_map<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    name: &str,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    if name == "normalize" {
        return normalize(py, image);
    }
    if name == "gray" {
        return gray(py, image);
    }
    if name == "thin" {
        return thin(py, image);
    }
    let name = method(name);
    if ["sobel", "scharr", "laplacian"].contains(&name) {
        return derivative(py, image, name, p);
    }
    if name == "log" {
        let sigmas = p
            .get_item("sigmas")?
            .map(|v| v.extract())
            .unwrap_or(Ok(vec![1., 2., 3.5]))?;
        return log_map(py, image, sigmas);
    }
    let g = gray(py, image)?;
    if g.getattr("size")?.extract::<usize>()? == 0 {
        return zero(py, &g, "uint8");
    }
    match name {
        "auto_canny" => {
            let b = smooth(&cv, &g, true)?;
            let median = np.call_method1("median", (&b,))?.extract::<f64>()?;
            let sigma = number(p, "sigma", 0.33)?.min(1.).clamp(0., 1.);
            let lo = ((1. - sigma) * median).max(0.) as i64;
            let mut hi = ((1. + sigma) * median).min(255.) as i64;
            if hi <= lo {
                hi = (lo + 1).max(hi);
            }
            let aperture = ((number(p, "aperture_size", 3.)? as i64) | 1).clamp(3, 7);
            let kw = PyDict::new(py);
            kw.set_item("apertureSize", aperture)?;
            kw.set_item("L2gradient", boolean(p, "l2gradient", true)?)?;
            cv.call_method("Canny", (b, lo, hi), Some(&kw))
        }
        "ridge" => ridge(py, image, number(p, "sigma", 1.5)?),
        "phase_congruency" => phase(py, image, p),
        "structured" => {
            let model = py
                .import("contour.edge_detection")?
                .call_method0("_structured_edge_model_path")?;
            if let Ok(x) = cv.getattr("ximgproc") {
                if !model.is_none() && x.hasattr("createStructuredEdgeDetection")? {
                    let result = (|| -> PyResult<Bound<'py, PyAny>> {
                        let detector =
                            x.call_method1("createStructuredEdgeDetection", (model.str()?,))?;
                        let bgr = py
                            .import("contour.edge_detection")?
                            .call_method1("_to_bgr", (image,))?;
                        let rgb =
                            cv.call_method1("cvtColor", (bgr, cv.getattr("COLOR_BGR2RGB")?))?;
                        let rgb =
                            np.call_method1("divide", (dtype(&np, &rgb, "float32")?, 255.))?;
                        normalize(py, &detector.call_method1("detectEdges", (rgb,))?)
                    })();
                    match result {
                        Ok(v) => return Ok(v),
                        Err(e) => {
                            if !e.matches(py, &cv.getattr("error")?)? {
                                return Err(e);
                            }
                        }
                    }
                }
            }
            thin(py, image)
        }
        "combined" => {
            let defaults = vec![
                "scharr".to_owned(),
                "log".to_owned(),
                "phase_congruency".to_owned(),
            ];
            let mut methods: Vec<String> = p
                .get_item("methods")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .unwrap_or(Ok(defaults.clone()))?;
            if methods.is_empty() {
                methods = defaults.clone();
            }
            let methods: Vec<String> = methods
                .into_iter()
                .map(|v| method(&v).to_owned())
                .filter(|v| v != "combined")
                .collect();
            let methods = if methods.is_empty() {
                defaults
            } else {
                methods
            };
            let mut acc = None;
            for name in methods {
                let e = edge_map(py, image, &name, &PyDict::new(py))?;
                acc = Some(if let Some(a) = acc {
                    np.call_method1("maximum", (a, e))?
                } else {
                    e
                });
            }
            Ok(acc.unwrap())
        }
        _ => derivative(py, image, "sobel", p),
    }
}
fn odd(value: f64, minimum: i64) -> i64 {
    let mut n = (value.round_ties_even() as i64).max(minimum);
    if n % 2 == 0 {
        n += 1;
    }
    n
}
#[pyfunction]
fn conductor_helper<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    op: &str,
    p: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let utils = py.import("contour.utils")?;
    let data = if op == "range" {
        image.clone()
    } else if op == "refine" {
        utils.call_method1("ensure_binary_mask", (image,))?
    } else {
        utils.call_method1("ensure_uint8", (image,))?
    };
    match op {
        "normalize_columns" => {
            if data.getattr("size")?.extract::<usize>()? == 0
                || data.getattr("ndim")?.extract::<usize>()? != 2
            {
                return Ok(data);
            }
            let columns = dtype(&np, &data, "float32")?;
            let kw = PyDict::new(py);
            kw.set_item("axis", 0)?;
            kw.set_item("keepdims", true)?;
            let min = columns.call_method("min", (), Some(&kw))?;
            let max = columns.call_method("max", (), Some(&kw))?;
            let span = np.call_method1("subtract", (max, &min))?;
            let safe = np.call_method1("greater", (&span, 1e-6))?;
            let normalized = if np.call_method1("any", (&safe,))?.is_truthy()? {
                let denominator = np.call_method1("where", (&safe, span, 1.))?;
                let scale = np.call_method1(
                    "where",
                    (&safe, np.call_method1("divide", (255., denominator))?, 0.),
                )?;
                np.call_method1(
                    "multiply",
                    (np.call_method1("subtract", (columns, min))?, scale),
                )?
            } else {
                columns
            };
            dtype(
                &np,
                &np.call_method1("clip", (normalized, 0., 255.))?,
                "uint8",
            )
        }
        "range" => {
            let mask = np.call_method1(
                "logical_and",
                (
                    np.call_method1("greater_equal", (&data, number(p, "low", 0.)?))?,
                    np.call_method1("less_equal", (&data, number(p, "high", 255.)?))?,
                ),
            )?;
            dtype(&np, &np.call_method1("where", (mask, 255, 0))?, "uint8")
        }
        "clahe" => {
            let h = data.getattr("shape")?.get_item(0)?.extract::<f64>()?;
            let w = data.getattr("shape")?.get_item(1)?.extract::<f64>()?;
            let tile = odd(h.min(w) / 8., 5).clamp(4, 16);
            let kw = PyDict::new(py);
            kw.set_item("clipLimit", 2.)?;
            kw.set_item("tileGridSize", (tile, tile))?;
            cv.call_method("createCLAHE", (), Some(&kw))?
                .call_method1("apply", (data,))
        }
        "gradient" => {
            let s = p
                .get_item("settings")?
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Missing settings"))?;
            let g = gray(py, &data)?;
            let preferred = s.getattr("conductor_gradient_edge_method")?;
            let preferred = if preferred.is_truthy()? {
                preferred
            } else {
                s.getattr("edge_method")?
            };
            let elevation = edge_map(py, &g, preferred.str()?.to_str()?, &PyDict::new(py))?;
            if elevation.getattr("size")?.extract::<usize>()? == 0
                || elevation.call_method0("max")?.extract::<i64>()? <= 0
            {
                return zero(py, &g, "uint8");
            }
            let min = s
                .getattr("conductor_gradient_min_strength")?
                .extract::<f64>()?
                .max(0.);
            if min <= 0. {
                return Ok(elevation);
            }
            let elevation = elevation.call_method0("copy")?;
            let weak = np.call_method1("less", (&elevation, min))?;
            let local = dtype(&np, &elevation.get_item(&weak)?, "float32")?;
            let local = np.call_method1(
                "clip",
                (np.call_method1("multiply", (local, 0.25))?, 0., 255.),
            )?;
            elevation.set_item(weak, dtype(&np, &local, "uint8")?)?;
            Ok(elevation)
        }
        "refine" => {
            let s = p
                .get_item("settings")?
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Missing settings"))?;
            let source = p
                .get_item("source")?
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Missing source image"))?;
            let radius = s
                .getattr("conductor_gradient_band_radius")?
                .extract::<i64>()?
                .max(0);
            if radius == 0
                || cv
                    .call_method1("countNonZero", (&data,))?
                    .extract::<i64>()?
                    == 0
            {
                return Ok(data);
            }
            let elevation = conductor_helper(py, &gray(py, &source)?, "gradient", p)?;
            if cv
                .call_method1("countNonZero", (&elevation,))?
                .extract::<i64>()?
                == 0
            {
                return Ok(data);
            }
            let cancel = py
                .import("contour.application.preview_cancellation")?
                .getattr("raise_if_preview_cancelled")?;
            cancel.call0()?;
            let kernel = cv.call_method1(
                "getStructuringElement",
                (
                    cv.getattr("MORPH_ELLIPSE")?,
                    (radius * 2 + 1, radius * 2 + 1),
                ),
            )?;
            let dilated = cv.call_method1("dilate", (&data, &kernel))?;
            let eroded = cv.call_method1("erode", (&data, &kernel))?;
            let band = cv.call_method1("bitwise_xor", (dilated, eroded))?;
            if cv
                .call_method1(
                    "countNonZero",
                    (cv.call_method1("bitwise_and", (&elevation, &band))?,),
                )?
                .extract::<i64>()?
                == 0
            {
                return Ok(data);
            }
            let foreground = cv.call_method1("erode", (&data, &kernel))?;
            let background = cv.call_method1(
                "erode",
                (cv.call_method1("bitwise_not", (&data,))?, &kernel),
            )?;
            if cv
                .call_method1("countNonZero", (&foreground,))?
                .extract::<i64>()?
                == 0
                || cv
                    .call_method1("countNonZero", (&background,))?
                    .extract::<i64>()?
                    == 0
            {
                return Ok(data);
            }
            let markers = zero(py, &data, "int32")?;
            markers.set_item(np.call_method1("greater", (background, 0))?, 1)?;
            let foreground = dtype(&np, &np.call_method1("greater", (foreground, 0))?, "uint8")?;
            let kw = PyDict::new(py);
            kw.set_item("connectivity", 8)?;
            let labels = cv
                .call_method("connectedComponents", (foreground,), Some(&kw))?
                .get_item(1)?;
            let positive = np.call_method1("greater", (&labels, 0))?;
            markers.set_item(
                &positive,
                np.call_method1("add", (labels.get_item(&positive)?, 1))?,
            )?;
            let color = cv.call_method1("cvtColor", (elevation, cv.getattr("COLOR_GRAY2BGR")?))?;
            cancel.call0()?;
            let markers = cv.call_method1("watershed", (color, markers))?;
            cancel.call0()?;
            let refined = dtype(
                &np,
                &np.call_method1("where", (np.call_method1("greater", (markers, 1))?, 255, 0))?,
                "uint8",
            )?;
            let result = data.call_method0("copy")?;
            let band = np.call_method1("greater", (band, 0))?;
            result.set_item(&band, refined.get_item(&band)?)?;
            utils.call_method1("ensure_binary_mask", (result,))
        }
        "intensity_gate" => {
            if cv
                .call_method1("countNonZero", (&data,))?
                .extract::<i64>()?
                == 0
            {
                let kw = PyDict::new(py);
                kw.set_item("dtype", np.getattr("uint8")?)?;
                return np.call_method("full_like", (&data, 255), Some(&kw));
            }
            let span = number(p, "expected_span", 7.)?;
            let n = odd((span * 0.35).max(3.), 3);
            let kernel = cv.call_method1(
                "getStructuringElement",
                (cv.getattr("MORPH_ELLIPSE")?, (n, n)),
            )?;
            let mut cleaned =
                cv.call_method1("morphologyEx", (&data, cv.getattr("MORPH_OPEN")?, kernel))?;
            if cv
                .call_method1("countNonZero", (&cleaned,))?
                .extract::<i64>()?
                == 0
            {
                cleaned = data;
            }
            let n = odd((span * 0.6).max(3.), 3);
            let kernel = cv.call_method1(
                "getStructuringElement",
                (cv.getattr("MORPH_ELLIPSE")?, (n, n)),
            )?;
            cv.call_method1("dilate", (cleaned, kernel))
        }
        "multiscale_blob" => {
            if data.getattr("size")?.extract::<usize>()? == 0 {
                return zero(py, &data, "uint8");
            }
            let span = number(p, "expected_span", 7.)?;
            let bright = boolean(p, "bright", true)?;
            let suppression = number(p, "line_suppression", 0.)?;
            let smoothed = smooth(&cv, &data, true)?;
            let operation = cv.getattr(if bright {
                "MORPH_TOPHAT"
            } else {
                "MORPH_BLACKHAT"
            })?;
            let mut response = zero(py, &data, "uint8")?;
            for scale in [1.6, 2.4, 3.2] {
                let n = odd(span * scale, 5);
                let k = cv.call_method1(
                    "getStructuringElement",
                    (cv.getattr("MORPH_ELLIPSE")?, (n, n)),
                )?;
                response = cv.call_method1(
                    "max",
                    (
                        response,
                        cv.call_method1("morphologyEx", (&smoothed, &operation, k))?,
                    ),
                )?;
            }
            let f = dtype(&np, &smoothed, "float32")?;
            let mut log = zero(py, &f, "float32")?;
            for sigma in [
                (span * 0.20).max(0.65),
                (span * 0.34).max(0.85),
                (span * 0.50).max(1.10),
            ] {
                let b = cv.call_method1("GaussianBlur", (&f, (0, 0), sigma))?;
                let kw = PyDict::new(py);
                kw.set_item("ksize", 3)?;
                let l = cv.call_method("Laplacian", (b, cv.getattr("CV_32F")?), Some(&kw))?;
                let l = if bright {
                    np.call_method1("negative", (l,))?
                } else {
                    l
                };
                let local = np.call_method1(
                    "maximum",
                    (np.call_method1("multiply", (l, sigma * sigma))?, 0.),
                )?;
                let values = local.get_item(np.call_method1("greater", (&local, 0.))?)?;
                if values.getattr("size")?.extract::<usize>()? == 0 {
                    continue;
                }
                let scale = np
                    .call_method1("percentile", (values, 99.5))?
                    .extract::<f64>()?
                    .max(40.);
                log = np.call_method1(
                    "maximum",
                    (
                        log,
                        np.call_method1(
                            "clip",
                            (
                                np.call_method1("multiply", (local, 255. / scale))?,
                                0.,
                                255.,
                            ),
                        )?,
                    ),
                )?;
            }
            response = cv.call_method1("max", (response, dtype(&np, &log, "uint8")?))?;
            if suppression > 0. {
                let length = odd((span * 4.).max(9.), 9);
                let width = odd((span * 0.45).max(3.), 3);
                let hk = cv.call_method1(
                    "getStructuringElement",
                    (cv.getattr("MORPH_RECT")?, (length, width)),
                )?;
                let vk = cv.call_method1(
                    "getStructuringElement",
                    (cv.getattr("MORPH_RECT")?, (width, length)),
                )?;
                let horizontal =
                    cv.call_method1("morphologyEx", (&response, cv.getattr("MORPH_OPEN")?, hk))?;
                let vertical =
                    cv.call_method1("morphologyEx", (&response, cv.getattr("MORPH_OPEN")?, vk))?;
                let line = cv.call_method1("max", (horizontal, vertical))?;
                let kw = PyDict::new(py);
                kw.set_item("alpha", suppression)?;
                response = cv.call_method1(
                    "subtract",
                    (
                        response,
                        cv.call_method("convertScaleAbs", (line,), Some(&kw))?,
                    ),
                )?;
            }
            utils.call_method1("ensure_uint8", (response,))
        }
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "Unknown conductor operation",
        )),
    }
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(conductor_expected_span, m)?)?;
    m.add_function(wrap_pyfunction!(conductor_polarity_scans, m)?)?;
    m.add_function(wrap_pyfunction!(conductor_intensity_mask, m)?)?;
    m.add_function(wrap_pyfunction!(edge_map, m)?)?;
    m.add_function(wrap_pyfunction!(conductor_helper, m)?)?;
    Ok(())
}

#[pyfunction]
fn conductor_expected_span(py: Python<'_>, s: &Bound<'_, PyAny>) -> PyResult<i64> {
    let mut sizes = Vec::new();
    let integer = py.import("builtins")?.getattr("int")?;
    for key in ["fixed_via_widths", "fixed_via_heights"] {
        for value in s.getattr(key)?.try_iter()? {
            let value = integer.call1((value?,))?.extract::<i64>()?;
            if value > 0 {
                sizes.push(value);
            }
        }
    }
    for key in [
        "min_via_width",
        "min_via_height",
        "max_via_width",
        "max_via_height",
    ] {
        let v = s.getattr(key)?;
        if v.is_none() {
            continue;
        }
        let v = integer.call1((v,))?.extract::<i64>()?;
        if v > 0 {
            sizes.push(v);
        }
    }
    if sizes.is_empty() {
        return Ok(7);
    }
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("float32")?)?;
    let array = np.call_method("asarray", (sizes,), Some(&kw))?;
    Ok(np
        .call_method1("median", (array,))?
        .extract::<f64>()?
        .round_ties_even()
        .max(3.) as i64)
}
#[pyfunction]
fn conductor_polarity_scans(s: &Bound<'_, PyAny>) -> PyResult<Vec<(i64, i64, bool)>> {
    let mut scans = Vec::new();
    for (color, bright) in [("white", true), ("black", false)] {
        if s.getattr(format!("via_{color}_range_enabled"))?
            .is_truthy()?
        {
            let a = s
                .getattr(format!("via_{color}_range_min"))?
                .extract::<i64>()?
                .clamp(0, 255);
            let b = s
                .getattr(format!("via_{color}_range_max"))?
                .extract::<i64>()?
                .clamp(0, 255);
            scans.push((a.min(b), a.max(b), bright));
        }
    }
    if scans.is_empty() {
        scans.extend([(0, 255, true), (0, 255, false)]);
    }
    Ok(scans)
}
#[pyfunction]
fn conductor_intensity_mask<'py>(
    py: Python<'py>,
    images: &Bound<'py, pyo3::types::PyList>,
    low: i64,
    high: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    if images.is_empty() {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("uint8")?)?;
        return np.call_method("zeros", ((1, 1),), Some(&kw));
    }
    let mut mask = zero(py, &images.get_item(0)?, "uint8")?;
    let p = PyDict::new(py);
    p.set_item("low", low)?;
    p.set_item("high", high)?;
    for image in images.iter() {
        mask = cv.call_method1(
            "bitwise_or",
            (mask, conductor_helper(py, &image, "range", &p)?),
        )?;
    }
    Ok(mask)
}
