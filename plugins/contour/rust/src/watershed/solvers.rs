use super::{contiguous, pixels};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*, types::PyByteArray};

struct FreePixel {
    index: usize,
    weights: [f32; 4],
    denominator: f32,
}

struct Jacobi {
    free: Vec<FreePixel>,
    current: Vec<f32>,
    next: Vec<f32>,
    width: usize,
}

impl Jacobi {
    /// The addition order is left, right, up, down as in the original
    /// vectorized update. Every free pixel reads the same prior iteration.
    fn advance(&mut self, steps: usize) -> bool {
        for _ in 0..steps {
            let mut change = 0f32;
            for p in &self.free {
                let i = p.index;
                let [left, right, up, down] = p.weights;
                let mut numerator = 0f32;
                if left != 0. {
                    numerator += left * self.current[i - 1];
                }
                if right != 0. {
                    numerator += right * self.current[i + 1];
                }
                if up != 0. {
                    numerator += up * self.current[i - self.width];
                }
                if down != 0. {
                    numerator += down * self.current[i + self.width];
                }
                let next = numerator / p.denominator;
                change = change.max((next - self.current[i]).abs());
                self.next[i] = next;
            }
            std::mem::swap(&mut self.current, &mut self.next);
            if change < 1e-4 {
                return true;
            }
        }
        false
    }
}

#[pyfunction]
fn random_walker<'py>(
    py: Python<'py>,
    gray: &Bound<'py, PyAny>,
    core: &Bound<'py, PyAny>,
    groove: &Bound<'py, PyAny>,
    beta: f64,
    iterations: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = gray.getattr("shape")?;
    let (height, width) = shape.extract::<(usize, usize)>()?;
    if !shape.eq(core.getattr("shape")?)? || !shape.eq(groove.getattr("shape")?)? {
        return Err(PyValueError::new_err("Image and seed dimensions differ"));
    }
    let np = py.import("numpy")?;
    let img_buf = PyBuffer::<u8>::get(&contiguous(&np, gray)?)?;
    let core_buf = PyBuffer::<u8>::get(&contiguous(&np, core)?)?;
    let groove_buf = PyBuffer::<u8>::get(&contiguous(&np, groove)?)?;
    let image = pixels(py, &img_buf)?;
    let fg = pixels(py, &core_buf)?;
    let bg = pixels(py, &groove_buf)?;
    // uint8 images have only 256 distinct absolute edge differences.
    // Use the same float32 exp implementation for the lookup table.
    let exponent: Vec<f32> = (0..256)
        .map(|d| {
            let d = d as f32;
            -(beta.max(1.) as f32) * d * d * (1. / 1024.)
        })
        .collect();
    let values = np.call_method1("asarray", (exponent, np.getattr("float32")?))?;
    let weights = PyBuffer::<f32>::get(&np.call_method1("exp", (values,))?)?;
    let weights = pixels(py, &weights)?;
    let mut current = Vec::with_capacity(image.len());
    let mut free = Vec::new();
    for (i, cell) in image.iter().enumerate() {
        if fg[i].get() > 0 {
            current.push(1.);
            continue;
        }
        if bg[i].get() > 0 {
            current.push(0.);
            continue;
        }
        current.push(0.5);
        let edge = |j: usize| weights[cell.get().abs_diff(image[j].get()) as usize].get();
        let mut w = [0f32; 4];
        if i % width > 0 {
            w[0] = edge(i - 1);
        }
        if i % width + 1 < width {
            w[1] = edge(i + 1);
        }
        if i >= width {
            w[2] = edge(i - width);
        }
        if i + width < image.len() {
            w[3] = edge(i + width);
        }
        free.push(FreePixel {
            index: i,
            weights: w,
            denominator: w.iter().sum::<f32>().max(1e-8),
        });
    }
    let mut state = Jacobi {
        free,
        next: current.clone(),
        current,
        width,
    };
    let check = py
        .import("contour.application.preview_cancellation")?
        .getattr("raise_if_preview_cancelled")?;
    let mut left = iterations.max(1) as usize;
    while left > 0 {
        check.call0()?;
        let steps = left.min(8);
        if py.detach(|| state.advance(steps)) {
            break;
        }
        left -= steps;
    }
    let bytes = PyByteArray::new_with(py, state.current.len(), |dest| {
        for (out, value) in dest.iter_mut().zip(state.current) {
            *out = if value >= 0.5 { 255 } else { 0 };
        }
        Ok(())
    })?;
    np.call_method1("frombuffer", (bytes, np.getattr("uint8")?))?
        .call_method1("reshape", (height, width))
}

#[pyfunction]
fn separate<'py>(
    py: Python<'py>,
    core: &Bound<'py, PyAny>,
    groove: &Bound<'py, PyAny>,
    radius: i32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let cv = py.import("cv2")?;
    let exclude = |a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>| {
        cv.call_method1("bitwise_and", (a, cv.call_method1("bitwise_not", (b,))?))
    };
    let groove = exclude(groove, core)?;
    let nonempty = |v: &Bound<'py, PyAny>| cv.call_method1("countNonZero", (v,))?.is_truthy();
    if radius > 0 && nonempty(core)? && nonempty(&groove)? {
        for r in (1..=radius).rev() {
            let d = 2 * i64::from(r) + 1;
            let kernel = cv.call_method1(
                "getStructuringElement",
                (cv.getattr("MORPH_ELLIPSE")?, (d, d)),
            )?;
            let fg = cv.call_method1("erode", (core, &kernel))?;
            let bg = exclude(&cv.call_method1("erode", (&groove, &kernel))?, &fg)?;
            if nonempty(&fg)? && nonempty(&bg)? {
                return Ok((fg, bg));
            }
        }
    }
    Ok((core.clone(), groove))
}

#[pyfunction]
fn reconstruct<'py>(
    py: Python<'py>,
    core: &Bound<'py, PyAny>,
    groove: &Bound<'py, PyAny>,
    erode: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let mut cores = core.clone();
    if erode > 0 {
        let d = 2 * i64::from(erode) + 1;
        let kernel = cv.call_method1(
            "getStructuringElement",
            (cv.getattr("MORPH_ELLIPSE")?, (d, d)),
        )?;
        let shrunk = cv.call_method1("erode", (core, kernel))?;
        if cv.call_method1("countNonZero", (&shrunk,))?.is_truthy()? {
            cores = shrunk;
        }
    }
    let allowed = cv.call_method1("compare", (groove, 0, cv.getattr("CMP_LE")?))?;
    if !cv.call_method1("countNonZero", (&allowed,))?.is_truthy()? {
        return Ok(cores);
    }
    super::components::seeded_components(py, &allowed, &cores, 1)
}

#[pyfunction]
fn graph_cut<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    core: &Bound<'py, PyAny>,
    groove: &Bound<'py, PyAny>,
    iterations: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let grown = reconstruct(py, core, groove, 0)?;
    let kernel = np.call_method1("ones", ((3, 3), np.getattr("uint8")?))?;
    let band = cv.call_method1(
        "morphologyEx",
        (&grown, cv.getattr("MORPH_GRADIENT")?, kernel),
    )?;
    let (h, w) = image.getattr("shape")?.extract::<(usize, usize)>()?;
    let mask = np.call_method1(
        "full",
        ((h, w), cv.getattr("GC_PR_BGD")?, np.getattr("uint8")?),
    )?;
    let positive = |v: &Bound<'py, PyAny>| np.call_method1("greater", (v, 0));
    let fg = positive(core)?;
    let bg = positive(groove)?;
    mask.set_item(positive(&grown)?, cv.getattr("GC_FGD")?)?;
    mask.set_item(positive(&band)?, cv.getattr("GC_PR_FGD")?)?;
    mask.set_item(&bg, cv.getattr("GC_BGD")?)?;
    mask.set_item(&fg, cv.getattr("GC_FGD")?)?;
    let model = || np.call_method1("zeros", ((1, 65), np.getattr("float64")?));
    let bgr = cv.call_method1("cvtColor", (image, cv.getattr("COLOR_GRAY2BGR")?))?;
    if let Err(error) = cv.call_method1(
        "grabCut",
        (
            bgr,
            &mask,
            (0, 0, w, h),
            model()?,
            model()?,
            if iterations <= 0 { 5 } else { iterations },
            cv.getattr("GC_INIT_WITH_MASK")?,
        ),
    ) {
        if error.matches(py, cv.getattr("error")?)? {
            return Ok(grown);
        }
        return Err(error);
    }
    let result = cv.call_method1("bitwise_and", (&mask, 1))?;
    result.call_method1("__imul__", (255,))?;
    result.set_item(fg, 255)?;
    result.set_item(bg, 0)?;
    Ok(result)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(random_walker, m)?)?;
    m.add_function(wrap_pyfunction!(separate, m)?)?;
    m.add_function(wrap_pyfunction!(reconstruct, m)?)?;
    m.add_function(wrap_pyfunction!(graph_cut, m)?)
}
