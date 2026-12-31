//! Python's format specs, the `.2f` in `f"{x:.2f}"`. The compiler checks a
//! spec against its value's kind, and the host formats with it. The host also
//! makes a value's `repr`.

#[cfg(not(target_family = "wasm"))]
use wasmtime::{Caller, Linker, Memory};

use crate::Result;
use crate::decimal::{Decimal, with_places};
use crate::text::float_repr;
#[cfg(not(target_family = "wasm"))]
use crate::value::{Guest, repr};
#[cfg(not(target_family = "wasm"))]
use crate::{Error, State};

/// The most a width or precision can be.
const MAX: usize = 1000;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    Int,
    Float,
    Str,
    Decimal,
}

pub(crate) struct Spec {
    fill: char,
    align: Option<char>,
    /// A `0` before the width, which pads numbers after their sign.
    zero: bool,
    sign: Option<char>,
    width: usize,
    group: Option<char>,
    precision: Option<usize>,
    ty: Option<char>,
}

fn number(text: &mut &str) -> std::result::Result<Option<usize>, String> {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let (digits, rest) = text.split_at(end);
    *text = rest;
    if digits.is_empty() {
        return Ok(None);
    }
    match digits.parse() {
        Ok(n) if n <= MAX => Ok(Some(n)),
        _ => Err(format!("a format width or precision is over {MAX}")),
    }
}

impl Spec {
    pub fn parse(spec: &str) -> std::result::Result<Self, String> {
        let mut rest = spec;
        let take = |rest: &mut &str, set: &str| {
            // every set is ASCII
            let c = rest.bytes().next().filter(|c| set.as_bytes().contains(c))?;
            *rest = &rest[1..];
            Some(c as char)
        };
        let mut chars = rest.chars();
        let (first, second) = (chars.next(), chars.next());
        let filled = second.is_some_and(|c| "<>=^".contains(c));
        let mut fill = None;
        if filled {
            fill = first;
            rest = &rest[first.map_or(0, char::len_utf8)..];
        }
        let align = take(&mut rest, "<>=^");
        let sign = take(&mut rest, "+- ");
        let zero = take(&mut rest, "0").is_some();
        let width = number(&mut rest)?.unwrap_or(0);
        let group = take(&mut rest, ",_");
        let precision = match take(&mut rest, ".") {
            Some(_) => Some(number(&mut rest)?.ok_or("a format spec needs a precision")?),
            None => None,
        };
        let ty = take(&mut rest, "sdxXbofFeE%");
        if !rest.is_empty() {
            return Err(format!("the format spec `{spec}` is not supported"));
        }
        Ok(Spec {
            fill: fill.unwrap_or(if zero { '0' } else { ' ' }),
            align,
            zero,
            sign,
            width,
            group,
            precision,
            ty,
        })
    }

    /// Whether the spec formats an int as a float, as `.2f` does.
    pub fn wants_float(&self) -> bool {
        self.ty.is_some_and(|t| "fFeE%".contains(t))
    }

    pub fn check(&self, kind: Kind) -> std::result::Result<(), String> {
        let ty = self.ty;
        let wrong = match kind {
            Kind::Int if self.precision.is_some() => Some("a precision"),
            Kind::Int if self.group == Some(',') && ty.is_some_and(|t| "xXbo".contains(t)) => {
                Some("`,` in that base")
            }
            Kind::Float if ty.is_none() && self.precision.is_some() => {
                Some("a precision without a type such as `f`")
            }
            // which CPython refuses too
            Kind::Decimal if self.zero && self.align.is_some() => Some("an alignment with `0`"),
            Kind::Str if self.align == Some('=') => Some("`=`"),
            Kind::Str if self.sign.is_some() => Some("a sign"),
            Kind::Str if self.group.is_some() => Some("a thousands separator"),
            _ => None,
        };
        if let Some(wrong) = wrong {
            return Err(format!("{kind:?} formats don't support {wrong}").to_lowercase());
        }
        let allowed = match kind {
            Kind::Int => "dxXbo",
            Kind::Float | Kind::Decimal => "fFeE%",
            Kind::Str => "s",
        };
        match ty {
            Some(t) if !allowed.contains(t) => {
                Err(format!("format type `{t}` doesn't suit the value's type"))
            }
            _ => Ok(()),
        }
    }

    pub fn int(&self, i: i64) -> String {
        let n = i.unsigned_abs();
        let digits = match self.ty {
            Some('x') => format!("{n:x}"),
            Some('X') => format!("{n:X}"),
            Some('b') => format!("{n:b}"),
            Some('o') => format!("{n:o}"),
            _ => n.to_string(),
        };
        self.number(i < 0, &digits, "", self.fill == '0')
    }

    pub fn float(&self, x: f64) -> String {
        let negative = x.is_sign_negative() && !x.is_nan();
        let x = if self.ty == Some('%') {
            x.abs() * 100.0
        } else {
            x.abs()
        };
        let precision = self.precision.unwrap_or(6);
        let mut text = match self.ty {
            _ if !x.is_finite() => float_repr(x),
            None => float_repr(x),
            Some('e' | 'E') => {
                let text = format!("{x:.precision$e}");
                let (mantissa, exp) = text.split_once('e').expect("an exponent");
                let exp: i32 = exp.parse().expect("an integer exponent");
                let sign = if exp < 0 { '-' } else { '+' };
                format!("{mantissa}e{sign}{:02}", exp.abs())
            }
            Some(_) => format!("{x:.precision$}"),
        };
        if self.ty == Some('%') {
            text.push('%');
        }
        if matches!(self.ty, Some('E' | 'F')) {
            text.make_ascii_uppercase();
        }
        let whole = text
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len());
        self.number(negative, &text[..whole], &text[whole..], self.fill == '0')
    }

    /// Formats the `Decimal` that `data` starts with.
    pub fn decimal(&self, data: &[u8]) -> Result<String> {
        let d = Decimal::decode(data)?;
        if let Some(places) = self.precision
            && let Some('f' | 'F' | '%') = self.ty
            && let Some(text) = with_places(d, places, self.ty == Some('%'), |sign, a, b| {
                self.number(sign, a, b, self.zero)
            })
        {
            return Ok(text);
        }
        let (negative, whole, rest) = d.format(self.ty, self.precision);
        Ok(self.number(negative, &whole, &rest, self.zero))
    }

    /// Adds the sign, separators and padding to a number's whole digits and
    /// what follows them. `zeros` is whether padding is grouped as digits are,
    /// which for a `Decimal` takes a `0` before the width.
    fn number(&self, negative: bool, digits: &str, rest: &str, zeros: bool) -> String {
        let sign = match self.sign {
            _ if negative => "-",
            Some('+') => "+",
            Some(' ') => " ",
            _ => "",
        };
        let align = self.align.unwrap_or(if self.zero { '=' } else { '>' });
        let Some(separator) = self.group.filter(|_| !digits.is_empty()) else {
            return self.pad(sign, digits, rest, align);
        };
        let every = if self.ty.is_some_and(|t| "xXbo".contains(t)) {
            4
        } else {
            3
        };
        let grouped = |n: usize| n + (n - 1) / every;
        let mut n = digits.len();
        if zeros && align == '=' {
            // the padding is grouped too
            while grouped(n) + sign.len() + rest.len() < self.width {
                n += 1;
            }
        }
        if n <= every {
            return self.pad(sign, digits, rest, align);
        }
        let mut body = String::with_capacity(grouped(n));
        let zeros = std::iter::repeat_n('0', n - digits.len());
        for (i, c) in zeros.chain(digits.chars()).enumerate() {
            if i > 0 && (n - i).is_multiple_of(every) {
                body.push(separator);
            }
            body.push(c);
        }
        self.pad(sign, &body, rest, align)
    }

    pub fn str(&self, s: &str) -> String {
        let end = self
            .precision
            .and_then(|p| s.char_indices().nth(p))
            .map_or(s.len(), |(i, _)| i);
        self.pad("", &s[..end], "", self.align.unwrap_or('<'))
    }

    /// The sign, `body` and `rest` with the padding where `align` has it.
    fn pad(&self, sign: &str, body: &str, rest: &str, align: char) -> String {
        if self.width == 0 {
            return [sign, body, rest].concat();
        }
        let length = sign.len() + body.chars().count() + rest.len();
        let pad = self.width.saturating_sub(length);
        let (before, inside) = match align {
            '<' => (0, 0),
            '^' => (pad / 2, 0),
            '=' => (0, pad),
            _ => (pad, 0),
        };
        let size = sign.len() + body.len() + rest.len() + pad * self.fill.len_utf8();
        let mut out = String::with_capacity(size);
        let fill = |out: &mut String, n| out.extend(std::iter::repeat_n(self.fill, n));
        fill(&mut out, before);
        out.push_str(sign);
        fill(&mut out, inside);
        out.push_str(body);
        out.push_str(rest);
        fill(&mut out, pad - before - inside);
        out
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn memory(caller: &Caller<'_, State>) -> Result<Memory> {
    Ok(crate::heap::handles(caller.data())?.memory)
}

/// Makes a str in the program's memory.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn new_str(caller: &mut Caller<'_, State>, text: &str) -> Result<i32> {
    Guest::of_caller(caller)?.new_str(text)
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn read_str<'a>(
    memory: &Memory,
    caller: &'a Caller<'_, State>,
    at: i32,
) -> Result<&'a str> {
    let data = memory.data(caller);
    let at = caller.data().shared.units.address(at);
    let bytes = data.get(at..).and_then(|d| {
        let (len, rest) = d.split_first_chunk::<4>()?;
        rest.get(..u32::from_le_bytes(*len) as usize)
    });
    let bytes = bytes.ok_or_else(|| Error::msg("a str is out of bounds"))?;
    Ok(std::str::from_utf8(bytes)?)
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn add_to_linker(linker: &mut Linker<State>) -> Result<()> {
    // format(kind, value, spec) -> str: an int, a float's bits or a str's
    // or `Decimal`'s pointer, by `Kind`'s order
    linker.func_wrap(
        "torva",
        "format",
        |mut caller: Caller<'_, State>, kind: i32, value: i64, spec: i32| -> Result<i32> {
            let memory = memory(&caller)?;
            let spec = Spec::parse(read_str(&memory, &caller, spec)?).map_err(Error::msg)?;
            let text = match kind {
                0 => spec.int(value),
                1 => spec.float(f64::from_bits(value as u64)),
                3 => {
                    let at = caller.data().shared.units.address(value as i32);
                    spec.decimal(memory.data(&caller).get(at..).unwrap_or_default())?
                }
                _ => spec.str(read_str(&memory, &caller, value as i32)?),
            };
            new_str(&mut caller, &text)
        },
    )?;
    // repr(type, value) -> str: the value as i64 bits
    linker.func_wrap(
        "torva",
        "repr",
        |mut caller: Caller<'_, State>, ty: i32, value: i64| -> Result<i32> {
            let memory = memory(&caller)?;
            let ty = read_str(&memory, &caller, ty)?;
            let text = repr(memory.data(&caller), &caller.data().shared, ty, value)?;
            new_str(&mut caller, &text)
        },
    )?;
    Ok(())
}
