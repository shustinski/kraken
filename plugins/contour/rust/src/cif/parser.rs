use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
fn digit(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    Python::attach(|py| {
        c.to_string()
            .into_pyobject(py)
            .map(|s| {
                s.call_method0("isdigit")
                    .and_then(|v| v.is_truthy())
                    .unwrap_or(false)
            })
            .unwrap_or(false)
    })
}
// Most engineering CIFs use machine-sized integers. Keep them in Rust until
// a complete group of primitives is ready for the Python data model.
enum Number {
    Small(i64),
    Extended(Py<PyAny>),
}

impl Number {
    fn object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Small(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
            Self::Extended(value) => Ok(value),
        }
    }

    fn zero(self) -> PyResult<bool> {
        match self {
            Self::Small(value) => Ok(value == 0),
            Self::Extended(value) => Python::attach(|py| value.bind(py).is_truthy().map(|v| !v)),
        }
    }
}

enum Command {
    Comment(String),
    Box([Number; 6]),
    Polygon(Vec<(Number, Number)>, Option<Py<PyList>>),
}

fn append_points(
    py: Python<'_>,
    list: &Bound<'_, PyList>,
    points: &mut Vec<(Number, Number)>,
) -> PyResult<()> {
    for (x, y) in points.drain(..) {
        list.append((x.object(py)?, y.object(py)?))?;
    }
    Ok(())
}

fn checkpoint(py: Python<'_>, check: Option<&Py<PyAny>>) -> PyResult<()> {
    py.check_signals()?;
    if let Some(callback) = check {
        callback.call0(py)?;
    }
    Ok(())
}

fn publish(
    result: &Py<PyList>,
    commands: &mut Vec<Command>,
    check: Option<&Py<PyAny>>,
    emit: Option<&Py<PyAny>>,
) -> PyResult<()> {
    Python::attach(|py| {
        checkpoint(py, check)?;
        let out = if emit.is_some() {
            PyList::empty(py)
        } else {
            result.bind(py).clone()
        };
        for command in commands.drain(..) {
            match command {
                Command::Comment(comment) => out.append(("comment", comment))?,
                Command::Box([w, h, x, y, rx, ry]) => out.append((
                    "box",
                    (
                        w.object(py)?,
                        h.object(py)?,
                        x.object(py)?,
                        y.object(py)?,
                        rx.object(py)?,
                        ry.object(py)?,
                    ),
                ))?,
                Command::Polygon(mut points, partial) => {
                    let list = partial
                        .map(|v| v.into_bound(py))
                        .unwrap_or_else(|| PyList::empty(py));
                    append_points(py, &list, &mut points)?;
                    out.append(("polygon", list))?;
                }
            }
        }
        if let Some(emit) = emit {
            if !out.is_empty() {
                emit.call1(py, (out,))?;
            }
        }
        Ok(())
    })
}

struct Stream {
    chars: Vec<char>,
    pos: usize,
}
impl Stream {
    fn peek(&self) -> char {
        self.chars.get(self.pos).copied().unwrap_or('\0')
    }
    fn get(&mut self) -> PyResult<char> {
        let c = self.peek();
        if c == '\0' {
            return Err(PyValueError::new_err("Unexpected end of file"));
        }
        self.pos += 1;
        Ok(c)
    }
    fn skip(&mut self, blanks: bool) {
        while self.pos < self.chars.len() {
            let c = self.peek();
            if (blanks && c.is_uppercase()) || digit(c) || "-();".contains(c) {
                break;
            }
            self.pos += 1;
        }
    }
    fn integer(&mut self, signed: bool) -> PyResult<Number> {
        self.skip(false);
        let negative = signed && self.peek() == '-';
        if negative {
            self.pos += 1;
        }
        let start = self.pos;
        while digit(self.peek()) {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(PyValueError::new_err("Digit expected"));
        }
        let chars = &self.chars[start..self.pos];
        let mut parsed = Some(0i64);
        for c in chars {
            if !c.is_ascii_digit() {
                parsed = None;
                break;
            }
            let digit = (*c as i64) - 48;
            parsed = parsed
                .and_then(|n| n.checked_mul(10))
                .and_then(|n| n.checked_add(if negative { -digit } else { digit }));
            if parsed.is_none() {
                break;
            }
        }
        if let Some(value) = parsed {
            return Ok(Number::Small(value));
        }
        Python::attach(|py| {
            if chars.iter().all(char::is_ascii_digit) {
                let mut text: String = chars.iter().collect();
                if negative {
                    text.insert(0, '-');
                }
                return Ok(Number::Extended(
                    py.import("builtins")?
                        .getattr("int")?
                        .call1((text,))?
                        .unbind(),
                ));
            }
            let mut value = 0i64.into_pyobject(py)?.into_any();
            for c in chars {
                value = value
                    .call_method1("__mul__", (10,))?
                    .call_method1("__add__", ((*c as i64) - 48,))?;
            }
            if negative {
                value = value.call_method0("__neg__")?;
            }
            Ok(Number::Extended(value.unbind()))
        })
    }

    fn semi(&mut self) -> bool {
        self.skip(true);
        self.peek() == ';'
    }
    fn expect(&mut self) -> PyResult<()> {
        if !self.semi() {
            return Err(PyValueError::new_err("Expected ';' command terminator"));
        }
        self.pos += 1;
        Ok(())
    }
    fn skip_command(&mut self) {
        while self.pos < self.chars.len() {
            let c = self.peek();
            self.pos += 1;
            if c == ';' {
                break;
            }
        }
    }
    fn comment(&mut self) -> String {
        let start = self.pos - 1;
        let mut nesting = 1;
        while self.pos < self.chars.len() && nesting > 0 {
            match self.peek() {
                '(' => nesting += 1,
                ')' => nesting -= 1,
                _ => (),
            };
            self.pos += 1;
        }
        while self.pos < self.chars.len() && self.peek() != ';' {
            self.pos += 1;
        }
        self.chars[start..self.pos].iter().collect()
    }
    fn name(&mut self) -> String {
        self.skip(true);
        let start = self.pos;
        while self.peek().is_ascii_alphanumeric() || self.peek() == '_' {
            self.pos += 1;
        }
        self.chars[start..self.pos].iter().collect()
    }
    fn string(&mut self) {
        self.skip(false);
        let quote = self.peek();
        if quote == '\'' || quote == '"' {
            self.pos += 1;
            while self.pos < self.chars.len() {
                let c = self.peek();
                self.pos += 1;
                if c == quote {
                    break;
                }
                if c == '\\' && self.pos < self.chars.len() {
                    self.pos += 1;
                }
            }
        } else {
            while self.pos < self.chars.len() && !self.peek().is_whitespace() && self.peek() != ';'
            {
                self.pos += 1;
            }
        }
    }
}
#[pyfunction]
#[pyo3(signature=(text,check=None,emit=None))]
pub fn cif_parse(
    py: Python<'_>,
    text: &str,
    check: Option<Py<PyAny>>,
    emit: Option<Py<PyAny>>,
) -> PyResult<(Py<PyList>, Vec<String>)> {
    let result = PyList::empty(py).unbind();
    py.detach(move || parse(text, result, check.as_ref(), emit.as_ref()))
}

fn parse(
    text: &str,
    result: Py<PyList>,
    check: Option<&Py<PyAny>>,
    emit: Option<&Py<PyAny>>,
) -> PyResult<(Py<PyList>, Vec<String>)> {
    let mut s = Stream {
        chars: text.chars().collect(),
        pos: 0,
    };
    let mut commands = Vec::new();
    let mut next = 32768;
    let mut warnings = Vec::new();
    let mut layers = vec![false];
    loop {
        if s.pos >= next || commands.len() >= 1024 {
            publish(&result, &mut commands, check, emit)?;
            next = s.pos.saturating_add(32768);
        }
        s.skip(true);
        let c = s.get()?;
        match c {
            ';' => (),
            '(' => {
                commands.push(Command::Comment(s.comment()));
            }
            'E' => {
                if layers.len() > 1 {
                    return Err(PyValueError::new_err(
                        "'E' command must be outside a cell specification",
                    ));
                }
                break;
            }
            'D' => {
                s.skip(true);
                match s.get()? {
                    'S' => {
                        s.integer(false)?;
                        if !s.semi() {
                            s.integer(false)?;
                            if s.integer(false)?.zero()? {
                                return Err(PyValueError::new_err(
                                    "'DS' command: divider cannot be zero",
                                ));
                            }
                        }
                        s.expect()?;
                        layers.push(false);
                    }
                    'F' => {
                        if layers.len() == 1 {
                            return Err(PyValueError::new_err(
                                "'DF' command must be inside a cell specification",
                            ));
                        }
                        s.skip_command();
                        layers.pop();
                    }
                    'D' => {
                        s.integer(false)?;
                        warnings.push("'DD' command ignored".into());
                        s.skip_command();
                    }
                    _ => return Err(PyValueError::new_err("Invalid 'D' sub-command")),
                }
            }
            'L' => {
                if s.name().is_empty() {
                    return Err(PyValueError::new_err("Missing layer name in 'L' command"));
                }
                *layers.last_mut().unwrap() = true;
                s.expect()?;
            }
            'B' | 'P' => {
                if !layers.last().unwrap() {
                    warnings.push(format!(
                        "'{}' command ignored since no layer was selected",
                        c
                    ));
                    s.skip_command();
                    continue;
                }
                if c == 'B' {
                    let w = s.integer(false)?;
                    let h = s.integer(false)?;
                    let x = s.integer(true)?;
                    let y = s.integer(true)?;
                    let (rx, ry) = if !s.semi() {
                        (s.integer(true)?, s.integer(true)?)
                    } else {
                        (Number::Small(1), Number::Small(0))
                    };
                    commands.push(Command::Box([w, h, x, y, rx, ry]));
                } else {
                    let mut points = Vec::new();
                    let mut partial: Option<Py<PyList>> = None;
                    while !s.semi() {
                        points.push((s.integer(true)?, s.integer(true)?));
                        if points.len() >= 4096 {
                            Python::attach(|py| {
                                checkpoint(py, check)?;
                                let list =
                                    partial.get_or_insert_with(|| PyList::empty(py).unbind());
                                append_points(py, list.bind(py), &mut points)
                            })?;
                        }
                    }
                    commands.push(Command::Polygon(points, partial));
                }
                s.expect()?;
            }
            'C' => {
                s.integer(false)?;
                while !s.semi() {
                    s.skip(true);
                    match s.get()? {
                        'T' | 'R' => {
                            s.integer(true)?;
                            s.integer(true)?;
                        }
                        'M' => {
                            s.skip(true);
                            if !matches!(s.get()?, 'X' | 'Y') {
                                return Err(PyValueError::new_err(
                                    "Invalid 'M' transformation specification",
                                ));
                            }
                        }
                        _ => {
                            return Err(PyValueError::new_err(
                                "Invalid transformation specification",
                            ))
                        }
                    }
                }
                s.expect()?;
            }
            'R' | 'W' => s.skip_command(),
            c if digit(c) => {
                if c == '9' {
                    match s.peek() {
                        '3' | '4' => {
                            let n = if s.get()? == '3' { 4 } else { 2 };
                            for _ in 0..n {
                                s.integer(true)?;
                            }
                        }
                        '5' => {
                            s.get()?;
                            s.integer(false)?;
                        }
                        '1' => {
                            s.get()?;
                            s.string();
                        }
                        _ => (),
                    }
                }
                s.skip_command();
            }
            _ => {
                warnings.push("Unknown command ignored".into());
                s.skip_command();
            }
        }
    }
    s.skip(true);
    if s.pos < s.chars.len() {
        warnings.push("E command is followed by more text".into());
    }
    publish(&result, &mut commands, check, emit)?;
    Ok((result, warnings))
}

#[pyclass]
pub struct CifTextStream {
    inner: Stream,
}
#[pymethods]
impl CifTextStream {
    #[new]
    fn new(text: &str) -> Self {
        Self {
            inner: Stream {
                chars: text.chars().collect(),
                pos: 0,
            },
        }
    }
    fn read_sinteger(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.integer(true)?.object(py)
    }
    fn read_integer(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.integer(false)?.object(py)
    }
    fn test_semi(&mut self) -> bool {
        self.inner.semi()
    }
    fn expect_semi(&mut self) -> PyResult<()> {
        self.inner.expect()
    }
    fn skip_to_semicolon(&mut self) {
        self.inner.skip_command()
    }
    fn skip_blanks(&mut self) {
        self.inner.skip(true)
    }
    fn skip_sep(&mut self) {
        self.inner.skip(false)
    }
    fn read_name(&mut self) -> String {
        self.inner.name()
    }
    fn read_comment_from_open_paren(&mut self) -> String {
        self.inner.comment()
    }
    fn peek_char(&self) -> String {
        let c = self.inner.peek();
        if c == '\0' {
            String::new()
        } else {
            c.to_string()
        }
    }
    fn get_char(&mut self) -> PyResult<String> {
        Ok(self.inner.get()?.to_string())
    }
    fn at_end(&self) -> bool {
        self.inner.pos >= self.inner.chars.len()
    }
}
