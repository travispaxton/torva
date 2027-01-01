//! Python's `decimal.Decimal`, with its default context: 28 digits, rounding
//! half to even. A program adds, multiplies and compares short ones itself, and
//! the host does the rest, following CPython's `_pydecimal`.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

#[cfg(not(target_family = "wasm"))]
use wasmtime::{Caller, Linker};

#[cfg(not(target_family = "wasm"))]
use crate::State;
use crate::constants::{INVALID_OPERATION, OVERFLOW, ZERO_DIVISION};
#[cfg(not(target_family = "wasm"))]
use crate::format::{memory, new_str, read_str};
#[cfg(not(target_family = "wasm"))]
use crate::value::Guest;
use crate::{Error, Result};

/// The digits arithmetic keeps.
const PRECISION: i64 = 28;
/// The exponents a number's first digit can have are from `-EMAX` to this.
const EMAX: i64 = 999_999;
const ETINY: i64 = -EMAX - PRECISION + 1;
/// The most digits a number has, as a u128 holds any with so many.
const MAX_DIGITS: usize = 38;

/// A finite `decimal.Decimal`: `coefficient * 10**exponent`, so 1.0 and 1.00
/// differ here, though programs compare them as equal. It has up to 38 digits,
/// read from and written as Python's text for one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Decimal {
    negative: bool,
    coefficient: u128,
    exponent: i64,
}

/// What an operation raises, as a number of `EXCEPTIONS`.
type Raises<T> = std::result::Result<T, i32>;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Rounding {
    HalfEven,
    HalfUp,
    HalfDown,
    Up,
    Down,
    Floor,
    Ceiling,
}

/// `decimal`'s names for the ways to round.
pub(crate) const ROUNDINGS: [(&str, Rounding); 7] = [
    ("ROUND_HALF_EVEN", Rounding::HalfEven),
    ("ROUND_HALF_UP", Rounding::HalfUp),
    ("ROUND_HALF_DOWN", Rounding::HalfDown),
    ("ROUND_UP", Rounding::Up),
    ("ROUND_DOWN", Rounding::Down),
    ("ROUND_FLOOR", Rounding::Floor),
    ("ROUND_CEILING", Rounding::Ceiling),
];

/// The powers of ten that a u128 holds.
static POWERS: [u128; 39] = {
    let mut powers = [1; 39];
    let mut i = 1;
    while i < powers.len() {
        powers[i] = 10 * powers[i - 1];
        i += 1;
    }
    powers
};

/// `10**n`, if a u128 holds it.
fn power(n: i64) -> Option<u128> {
    POWERS.get(usize::try_from(n).ok()?).copied()
}

fn digits(n: u128) -> i64 {
    // log10(2) is just over 1233 / 4096, so this is right or 1 too few
    let digits = ((128 - n.leading_zeros() as usize) * 1233) >> 12;
    let more = POWERS.get(digits).is_some_and(|power| n >= *power);
    (digits + more as usize).max(1) as i64
}

/// An int of up to 77 digits, as 64-bit words from the lowest, for what's
/// between two numbers and their rounded result.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Wide([u64; 4]);

impl Wide {
    fn new(n: u128) -> Self {
        Wide([n as u64, (n >> 64) as u64, 0, 0])
    }

    fn times(mut self, by: u64) -> Self {
        let mut carry = 0;
        for word in &mut self.0 {
            let n = *word as u128 * by as u128 + carry;
            (*word, carry) = (n as u64, n >> 64);
        }
        self
    }

    /// `self * 10**n`.
    fn shifted(mut self, mut n: i64) -> Self {
        while n > 0 && self != Wide([0; 4]) {
            let step = n.min(19);
            self = self.times(POWERS[step as usize] as u64);
            n -= step;
        }
        self
    }

    fn product(a: u128, b: u128) -> Self {
        let [low, middle, high, _] = Self::new(a).times((b >> 64) as u64).0;
        Self::new(a)
            .times(b as u64)
            .plus(Wide([0, low, middle, high]))
    }

    fn plus(mut self, other: Self) -> Self {
        let mut carry = false;
        for (a, b) in self.0.iter_mut().zip(other.0) {
            (*a, carry) = a.carrying_add(b, carry);
        }
        self
    }

    /// `self - other`, which mustn't be more.
    fn minus(mut self, other: Self) -> Self {
        let mut borrow = false;
        for (a, b) in self.0.iter_mut().zip(other.0) {
            (*a, borrow) = a.borrowing_sub(b, borrow);
        }
        self
    }

    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn small(&self) -> Option<u128> {
        let [low, high, 0, 0] = self.0 else {
            return None;
        };
        Some((high as u128) << 64 | low as u128)
    }

    /// Divides this, giving what's left.
    fn divide(&mut self, by: u64) -> u64 {
        let mut rest = 0;
        for word in self.0.iter_mut().rev() {
            let n = (rest as u128) << 64 | *word as u128;
            (*word, rest) = ((n / by as u128) as u64, (n % by as u128) as u64);
        }
        rest
    }

    /// The quotient and rest for a divisor of up to 38 digits.
    fn div_rem(self, by: u128) -> (Self, u128) {
        let (mut quotient, mut rest) = (Wide([0; 4]), 0);
        for i in (0..256).rev() {
            rest = rest << 1 | (self.0[i / 64] >> (i % 64) & 1) as u128;
            if rest >= by {
                rest -= by;
                quotient.0[i / 64] |= 1 << (i % 64);
            }
        }
        (quotient, rest)
    }
}

/// Whether a number whose last kept digit is `odd` rounds away from zero, when
/// what's dropped compares with half of that digit as `half`.
fn rounds_up(negative: bool, odd: bool, half: Ordering, rounding: Rounding) -> bool {
    match rounding {
        Rounding::HalfEven => half.is_gt() || half.is_eq() && odd,
        Rounding::HalfUp => half.is_ge(),
        Rounding::HalfDown => half.is_gt(),
        Rounding::Up => true,
        Rounding::Down => false,
        Rounding::Floor => negative,
        Rounding::Ceiling => !negative,
    }
}

/// Writes `digits` digits of `n` at the end of `text`, or all for 0, giving
/// where they start.
fn write_digits(mut n: u128, digits: usize, text: &mut [u8]) -> usize {
    let mut at = text.len();
    let mut digit = |n: u64| {
        at -= 1;
        text[at] = b'0' + (n % 10) as u8;
        text.len() - at
    };
    while n > u64::MAX as u128 {
        digit((n % 10) as u64);
        n /= 10;
    }
    let mut n = n as u64;
    while digit(n) < digits || n >= 10 {
        n /= 10;
    }
    at
}

/// What `Decimal::format` gives for `f` or `%` and so many places, passed to
/// `with`, if 38 digits are enough.
pub(crate) fn with_places<T>(
    mut d: Decimal,
    places: usize,
    percent: bool,
    with: impl FnOnce(bool, &str, &str) -> T,
) -> Option<T> {
    d.exponent += if percent { 2 } else { 0 };
    let unit = power(places as i64)?;
    let more = d.exponent + places as i64;
    let n = if more > 0 && d.coefficient > 0 {
        d.coefficient.checked_mul(power(more)?)?
    } else {
        d.rescale(-(places as i64), Rounding::HalfEven).coefficient
    };
    // the whole digits, then a dot, the places and a percent sign
    let mut text = [0; 2 * POWERS.len() + 2];
    let end = text.len() - 1;
    text[end] = b'%';
    let mut dot = end;
    if places > 0 {
        dot = write_digits(n % unit, places, &mut text[..end]) - 1;
        text[dot] = b'.';
    }
    let start = write_digits(n / unit, 0, &mut text[..dot]);
    let part = |bytes| std::str::from_utf8(bytes).expect("only ASCII");
    let rest = &text[dot..end + percent as usize];
    Some(with(d.negative, part(&text[start..dot]), part(rest)))
}

/// The way to round that's in a `QUANTIZE`.
fn rounding(op: i32) -> Option<Rounding> {
    let (_, rounding) = ROUNDINGS.get(usize::try_from(op.checked_sub(QUANTIZE)?).ok()?)?;
    Some(*rounding)
}

/// Why some text isn't a `Decimal`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseDecimalError;

impl fmt::Display for ParseDecimalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("not a finite decimal number of up to 38 digits, or out of range")
    }
}

impl std::error::Error for ParseDecimalError {}

impl FromStr for Decimal {
    type Err = ParseDecimalError;

    /// Reads what Python's `Decimal(text)` does, apart from NaN and infinity.
    fn from_str(text: &str) -> std::result::Result<Self, ParseDecimalError> {
        let mut text = Cow::from(text.trim());
        if text.contains('_') {
            text = text.replace('_', "").into();
        }
        let (negative, rest) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text.strip_prefix('+').unwrap_or(&text)),
        };
        let (number, exponent) = match rest.split_once(['e', 'E']) {
            Some((number, exponent)) => {
                let digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ParseDecimalError);
                }
                (number, exponent.parse().map_err(|_| ParseDecimalError)?)
            }
            None => (rest, 0i64),
        };
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        let all = || whole.bytes().chain(fraction.bytes());
        let length = whole.len() + fraction.len();
        if length == 0 || !all().all(|b| b.is_ascii_digit()) {
            return Err(ParseDecimalError);
        }
        if length > MAX_DIGITS && all().skip_while(|b| *b == b'0').count() > MAX_DIGITS {
            return Err(ParseDecimalError);
        }
        let coefficient = all().fold(0, |n, b| 10 * n + (b - b'0') as u128);
        let number = Decimal {
            negative,
            coefficient,
            exponent: exponent
                .checked_sub(fraction.len() as i64)
                .ok_or(ParseDecimalError)?,
        };
        if !number.in_range() {
            return Err(ParseDecimalError);
        }
        Ok(number)
    }
}

impl fmt::Display for Decimal {
    /// Writes what Python's `str` does.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.negative { "-" } else { "" };
        if self.exponent == 0 {
            return write!(f, "{sign}{}", self.coefficient);
        }
        // what `text` gives, for a number with digits on both sides of its dot
        if let Ok(n) = u64::try_from(self.coefficient)
            && let Some(unit) = power(-self.exponent)
            && n as u128 >= unit
        {
            let (unit, places) = (unit as u64, -self.exponent as usize);
            return write!(f, "{sign}{}.{:0places$}", n / unit, n % unit);
        }
        let (whole, rest) = self.text(None, None);
        write!(f, "{sign}{whole}{rest}")
    }
}

impl From<i64> for Decimal {
    fn from(n: i64) -> Self {
        Decimal {
            negative: n < 0,
            coefficient: n.unsigned_abs().into(),
            exponent: 0,
        }
    }
}

impl Decimal {
    fn new(negative: bool, coefficient: u128, exponent: i64) -> Self {
        Decimal {
            negative,
            coefficient,
            exponent,
        }
    }

    /// `coefficient * 10**exponent`, or its negative, unless it's out of range.
    pub fn from_parts(negative: bool, coefficient: u128, exponent: i64) -> Option<Self> {
        let number = Self::new(negative, coefficient, exponent);
        (digits(coefficient) <= MAX_DIGITS as i64 && number.in_range()).then_some(number)
    }

    /// Whether it's negative, its coefficient and its exponent.
    pub fn parts(&self) -> (bool, u128, i64) {
        (self.negative, self.coefficient, self.exponent)
    }

    /// Whether the exponent is so far from the ends of its range that nothing
    /// done here leaves that.
    fn is_ordinary(&self) -> bool {
        self.exponent.unsigned_abs() < 900_000
    }

    fn in_range(&self) -> bool {
        self.is_ordinary() || self.exponent >= ETINY - MAX_DIGITS as i64 && self.adjusted() <= EMAX
    }

    /// How a program's memory holds the number, as `compile` describes, and how
    /// many of the bytes that takes.
    pub(crate) fn encode(&self) -> ([u8; SIZE], usize) {
        let words = if self.coefficient >> 64 == 0 { 1 } else { 2 };
        let mut bytes = [0; SIZE];
        bytes[..4].copy_from_slice(&(self.exponent as i32).to_le_bytes());
        bytes[4..8].copy_from_slice(&(2 * words as u32 + self.negative as u32).to_le_bytes());
        bytes[8..].copy_from_slice(&self.coefficient.to_le_bytes());
        (bytes, 8 + 8 * words)
    }

    /// The number that `data` starts with.
    pub(crate) fn decode(data: &[u8]) -> Result<Self> {
        let number = || {
            let (exponent, rest) = data.split_first_chunk::<4>()?;
            let (tag, rest) = rest.split_first_chunk::<4>()?;
            let tag = u32::from_le_bytes(*tag);
            let coefficient = match tag / 2 {
                1 => u64::from_le_bytes(*rest.first_chunk()?) as u128,
                2 => u128::from_le_bytes(*rest.first_chunk()?),
                _ => return None,
            };
            let exponent = i32::from_le_bytes(*exponent) as i64;
            let number = Self::new(tag % 2 == 1, coefficient, exponent);
            (coefficient < POWERS[MAX_DIGITS] && number.in_range()).then_some(number)
        };
        number().ok_or_else(|| Error::msg("a Decimal is out of bounds or range"))
    }

    fn is_zero(&self) -> bool {
        self.coefficient == 0
    }

    /// The exponent of the first digit.
    fn adjusted(&self) -> i64 {
        self.exponent + digits(self.coefficient) - 1
    }

    /// The number with another exponent, rounded if it's higher. Only gives a
    /// lower one where 38 digits are enough.
    fn rescale(&self, exponent: i64, rounding: Rounding) -> Self {
        let drop = exponent - self.exponent;
        let coefficient = if self.is_zero() || drop == 0 {
            self.coefficient
        } else if drop < 0 {
            self.coefficient * power(-drop).expect("room for its digits")
        } else {
            let (kept, half, exact) = match power(drop) {
                Some(unit) => {
                    let kept = self.coefficient / unit;
                    let rest = self.coefficient - kept * unit;
                    // half of a power of ten is whole
                    (kept, rest.cmp(&(unit / 2)), rest == 0)
                }
                // under a tenth of the last digit kept
                None => (0, Ordering::Less, false),
            };
            let up = !exact && rounds_up(self.negative, kept % 2 == 1, half, rounding);
            kept + up as u128
        };
        Self::new(self.negative, coefficient, exponent)
    }

    /// Rounds a result to the context's precision and range.
    fn fix(self) -> Raises<Self> {
        if self.is_ordinary() && self.coefficient < POWERS[PRECISION as usize] {
            return Ok(self);
        }
        if self.is_zero() {
            let exponent = self.exponent.clamp(ETINY, EMAX);
            return Ok(Self::new(self.negative, 0, exponent));
        }
        let lowest = (self.adjusted() + 1 - PRECISION).max(ETINY);
        let mut fixed = self;
        if fixed.exponent < lowest {
            fixed = fixed.rescale(lowest, Rounding::HalfEven);
            if fixed.coefficient == POWERS[PRECISION as usize] {
                // 99..9 became 100..0
                fixed.coefficient /= 10;
                fixed.exponent += 1;
            }
        }
        if !fixed.is_ordinary() && !fixed.is_zero() && fixed.adjusted() > EMAX {
            return Err(OVERFLOW);
        }
        Ok(fixed)
    }

    /// `fix`, of a longer number.
    fn fix_wide(negative: bool, mut n: Wide, mut exponent: i64) -> Raises<Self> {
        let mut inexact = false;
        loop {
            if let Some(mut n) = n.small() {
                // so that it doesn't look like a half, or exact; there are
                // digits to spare
                n += (inexact && n % 5 == 0) as u128;
                return Self::new(negative, n, exponent).fix();
            }
            // at least 30 digits are left, as a u128 holds 38
            inexact |= n.divide(1_000_000_000) != 0;
            exponent += 9;
        }
    }

    fn negated(&self) -> Self {
        Self::new(!self.negative, self.coefficient, self.exponent)
    }

    /// `-self`, which like Python's rounds, and has no negative zero.
    fn neg(&self) -> Raises<Self> {
        let mut result = self.negated();
        result.negative &= !self.is_zero();
        result.fix()
    }

    fn add(&self, other: &Self) -> Raises<Self> {
        let exponent = self.exponent.min(other.exponent);
        if self.is_zero() && other.is_zero() {
            let negative = self.negative && other.negative;
            return Self::new(negative, 0, exponent).fix();
        }
        for (zero, other) in [(self, other), (other, self)] {
            if zero.is_zero() {
                let exponent = exponent.max(other.exponent - PRECISION - 1);
                let n = Wide::new(other.coefficient).shifted(other.exponent - exponent);
                return Self::fix_wide(other.negative, n, exponent);
            }
        }
        let (high, mut low) = if self.exponent < other.exponent {
            (other, *self)
        } else {
            (self, *other)
        };
        // a number too small to matter but for rounding becomes a tiny one
        let length = digits(high.coefficient);
        let least = high.exponent + (length - PRECISION - 2).min(-1);
        if low.adjusted() < least {
            low = Self::new(low.negative, 1, least);
        }
        let shift = high.exponent - low.exponent;
        let same = high.negative == low.negative;
        let aligned = power(shift).and_then(|unit| high.coefficient.checked_mul(unit));
        if let Some(a) = aligned
            && let Some(sum) = if same {
                a.checked_add(low.coefficient)
            } else {
                Some(a.abs_diff(low.coefficient))
            }
        {
            let sign = if a > low.coefficient { high } else { &low };
            // two that cancel out give 0, which is positive
            let negative = sum > 0 && sign.negative;
            return Self::new(negative, sum, low.exponent).fix();
        }
        let a = Wide::new(high.coefficient).shifted(shift);
        let b = Wide::new(low.coefficient);
        let (negative, sum) = if same {
            (high.negative, a.plus(b))
        } else if a.compare(&b).is_lt() {
            (low.negative, b.minus(a))
        } else {
            (high.negative, a.minus(b))
        };
        Self::fix_wide(negative, sum, low.exponent)
    }

    fn mul(&self, other: &Self) -> Raises<Self> {
        let negative = self.negative != other.negative;
        let exponent = self.exponent + other.exponent;
        match self.coefficient.checked_mul(other.coefficient) {
            Some(n) => Self::new(negative, n, exponent).fix(),
            None => {
                let n = Wide::product(self.coefficient, other.coefficient);
                Self::fix_wide(negative, n, exponent)
            }
        }
    }

    fn div(&self, other: &Self) -> Raises<Self> {
        let negative = self.negative != other.negative;
        let ideal = self.exponent - other.exponent;
        if other.is_zero() {
            // as Python does for 0 / 0
            return Err(if self.is_zero() {
                INVALID_OPERATION
            } else {
                ZERO_DIVISION
            });
        }
        if self.is_zero() {
            return Self::new(negative, 0, ideal).fix();
        }
        let (a, b) = (self.coefficient, other.coefficient);
        // a quotient of 29 or 30 digits
        let shift = (digits(b) - digits(a) + PRECISION + 1).max(0);
        let mut exponent = ideal - shift;
        // long division, with as many digits at a time as a u128 has room for
        let room = |n| MAX_DIGITS as i64 - digits(n);
        let (mut quotient, rest) = if room(b) > 0 {
            let step = shift.min(room(a));
            let a = a * POWERS[step as usize];
            let (mut left, mut quotient) = (shift - step, a / b);
            let mut rest = a - quotient * b;
            while left > 0 {
                let step = left.min(room(b));
                let unit = POWERS[step as usize];
                let a = rest * unit;
                let next = a / b;
                quotient = quotient * unit + next;
                rest = a - next * b;
                left -= step;
            }
            (quotient, rest)
        } else {
            let (quotient, rest) = Wide::new(a).shifted(shift).div_rem(b);
            (quotient.small().expect("30 digits"), rest)
        };
        if rest > 0 {
            // so that it doesn't look like a half, or exact
            quotient += (quotient % 5 == 0) as u128;
        } else {
            for zeros in [16, 8, 4, 2, 1] {
                let unit = POWERS[zeros as usize];
                if exponent + zeros <= ideal && quotient % unit == 0 {
                    quotient /= unit;
                    exponent += zeros;
                }
            }
        }
        Self::new(negative, quotient, exponent).fix()
    }

    /// `self // other`, which rounds towards zero, and `self % other`, which
    /// has `self`'s sign.
    fn div_rem(&self, other: &Self) -> Raises<(Self, Self)> {
        let negative = self.negative != other.negative;
        let exponent = self.exponent.min(other.exponent);
        let apart = self.adjusted() - other.adjusted();
        if apart > PRECISION && !self.is_zero() {
            return Err(INVALID_OPERATION);
        }
        let a = Wide::new(self.coefficient).shifted(self.exponent - exponent);
        let (quotient, rest) = if self.is_zero() || apart < 0 {
            (Some(0), a)
        } else {
            let b = other.rescale(exponent, Rounding::HalfEven).coefficient;
            let (quotient, rest) = a.div_rem(b);
            (quotient.small(), Wide::new(rest))
        };
        match quotient {
            Some(quotient) if digits(quotient) <= PRECISION => Ok((
                Self::new(negative, quotient, 0),
                Self::fix_wide(self.negative, rest, exponent)?,
            )),
            _ => Err(INVALID_OPERATION),
        }
    }

    fn quantize(&self, to: &Self, rounding: Rounding) -> Raises<Self> {
        let exponent = to.exponent;
        let fits = (ETINY..=EMAX).contains(&exponent)
            && (self.is_zero() || self.adjusted() - exponent < PRECISION);
        if !fits {
            return Err(INVALID_OPERATION);
        }
        let result = self.rescale(exponent, rounding);
        if digits(result.coefficient) > PRECISION || result.adjusted() > EMAX {
            return Err(INVALID_OPERATION);
        }
        result.fix()
    }

    /// Compares by value, so 1.0 equals 1.00.
    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        let sign = |d: &Self| match (d.is_zero(), d.negative) {
            (true, _) => 0,
            (_, true) => -1,
            _ => 1,
        };
        let by_sign = sign(self).cmp(&sign(other));
        if by_sign.is_ne() || self.is_zero() {
            return by_sign;
        }
        let size = self.adjusted().cmp(&other.adjusted()).then_with(|| {
            let exponent = self.exponent.min(other.exponent);
            let digits = |d: &Self| d.rescale(exponent, Rounding::HalfEven).coefficient;
            digits(self).cmp(&digits(other))
        });
        if self.negative { size.reverse() } else { size }
    }

    /// `int(self)`, if an int can hold it.
    pub(crate) fn to_int(self) -> Option<i64> {
        if !self.is_zero() && self.adjusted() > 19 {
            return None;
        }
        let whole = self.rescale(0, Rounding::Down).coefficient as i128;
        i64::try_from(if self.negative { -whole } else { whole }).ok()
    }

    /// Its text without an exponent, as Python's `format(self, "f")` gives.
    #[cfg(target_family = "wasm")]
    pub(crate) fn plain(&self) -> String {
        let sign = if self.negative { "-" } else { "" };
        let (whole, rest) = self.text(Some('f'), None);
        format!("{sign}{whole}{rest}")
    }

    /// A number's whole digits and what follows them, without its sign, in the
    /// format type `ty`, or as `str` gives them for none. In `e` a zero has
    /// `precision` places.
    fn text(&self, ty: Option<char>, precision: Option<i64>) -> (String, String) {
        let all = self.coefficient.to_string();
        let left = self.exponent + all.len() as i64;
        let scientific = ty.is_some_and(|t| "eE".contains(t));
        let dot = match ty {
            _ if scientific && self.is_zero() => 1 - precision.unwrap_or(0),
            _ if scientific => 1,
            Some(_) => left,
            None if self.exponent <= 0 && left > -6 => left,
            None => 1,
        };
        let zeros = |n: i64| "0".repeat(n as usize);
        let (whole, mut rest) = if dot <= 0 {
            ("0".into(), zeros(-dot) + &all)
        } else if dot >= all.len() as i64 {
            (all.clone() + &zeros(dot - all.len() as i64), String::new())
        } else {
            let (whole, rest) = all.split_at(dot as usize);
            (whole.into(), rest.into())
        };
        if !rest.is_empty() {
            rest.insert(0, '.');
        }
        let exponent = left - dot;
        if scientific || exponent != 0 {
            let e = if ty == Some('e') { 'e' } else { 'E' };
            rest.push_str(&format!("{e}{exponent:+}"));
        }
        if ty == Some('%') {
            rest.push('%');
        }
        (whole, rest)
    }

    /// Whether the number is written with a `-`, its whole digits, and what
    /// follows them, in a format type and precision.
    pub(crate) fn format(
        &self,
        ty: Option<char>,
        precision: Option<usize>,
    ) -> (bool, String, String) {
        let mut d = *self;
        if ty == Some('%') {
            d.exponent += 2;
        }
        let keep = |d: &Self, digits_kept: i64| {
            let exponent = d.exponent + digits(d.coefficient) - digits_kept;
            let mut kept = d.rescale(exponent, Rounding::HalfEven);
            if digits(kept.coefficient) > digits_kept {
                kept.coefficient /= 10;
                kept.exponent += 1;
            }
            kept
        };
        // places a number has too few digits for, which can be very many
        let mut places = 0;
        let precision = precision.map(|p| p as i64);
        if let Some(precision) = precision {
            d = match ty {
                Some('e' | 'E') if d.is_zero() => d,
                Some('e' | 'E') if digits(d.coefficient) <= precision => {
                    places = precision + 1 - digits(d.coefficient);
                    d
                }
                Some('e' | 'E') => keep(&d, precision + 1),
                Some(_) if d.exponent >= -precision => {
                    places = precision + d.exponent.min(0);
                    d
                }
                Some(_) => d.rescale(-precision, Rounding::HalfEven),
                None if digits(d.coefficient) > precision.max(1) => keep(&d, precision.max(1)),
                None => d,
            };
        }
        if d.is_zero() && d.exponent > 0 && matches!(ty, Some('f' | 'F' | '%')) {
            d.exponent = 0;
        }
        let (whole, mut rest) = d.text(ty, precision);
        if places > 0 {
            let end = rest.find(['e', 'E', '%']).unwrap_or(rest.len());
            let dot = if end == 0 { "." } else { "" };
            rest.insert_str(end, &(dot.to_string() + &"0".repeat(places as usize)));
        }
        (d.negative, whole, rest)
    }
}

/// The most bytes one takes in a program's memory.
pub(crate) const SIZE: usize = 24;

// `torva.decimal`'s operations. Most write a `Decimal` where they're told to
// and give its address, or below `FAILED` the kind of error to raise.
pub(crate) const ADD: i32 = 0;
pub(crate) const SUB: i32 = 1;
pub(crate) const MUL: i32 = 2;
pub(crate) const DIV: i32 = 3;
pub(crate) const FLOOR_DIV: i32 = 4;
pub(crate) const MOD: i32 = 5;
/// Of the first number; the second is ignored.
pub(crate) const NEG: i32 = 6;
/// Gives -1, 0 or 1.
pub(crate) const COMPARE: i32 = 7;
/// Gives the first number's `str`.
pub(crate) const TO_STR: i32 = 8;
/// Plus a number of `ROUNDINGS`.
pub(crate) const QUANTIZE: i32 = 16;

/// No value is held at an address this low.
pub(crate) const FAILED: i32 = 16;

// what `torva.decimal_to` gives
/// Whether `TO_INT` is in range.
pub(crate) const INT_FITS: i32 = 0;
pub(crate) const TO_INT: i32 = 1;
/// A float's bits.
pub(crate) const TO_FLOAT: i32 = 2;

/// What an operation that makes a `Decimal` of two gives, or the kind of error
/// it raises. There may be no such operation.
pub(crate) fn operate(a: &Decimal, b: &Decimal, op: i32) -> Option<Raises<Decimal>> {
    Some(match op {
        ADD => a.add(b),
        SUB => a.add(&b.negated()),
        MUL => a.mul(b),
        DIV => a.div(b),
        FLOOR_DIV if b.is_zero() => a.div(b),
        FLOOR_DIV => a.div_rem(b).map(|(quotient, _)| quotient),
        MOD if b.is_zero() => Err(INVALID_OPERATION),
        MOD => a.div_rem(b).map(|(_, rest)| rest),
        NEG => a.neg(),
        _ => a.quantize(b, rounding(op)?),
    })
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn read(caller: &Caller<'_, State>, at: i32) -> Result<Decimal> {
    let at = caller.data().shared.units.address(at);
    Decimal::decode(memory(caller)?.data(caller).get(at..).unwrap_or_default())
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn add_to_linker(linker: &mut Linker<State>) -> Result<()> {
    linker.func_wrap(
        "torva",
        "decimal",
        |mut caller: Caller<'_, State>, a: i32, b: i32, op: i32, to: i32| -> Result<i32> {
            let memory = memory(&caller)?;
            let units = caller.data().shared.units;
            let a = read(&caller, a)?;
            if op == TO_STR {
                return new_str(&mut caller, &a.to_string());
            }
            let b = read(&caller, b)?;
            if op == COMPARE {
                return Ok(a.compare(&b) as i32);
            }
            let unknown = || Error::msg("the program used an unknown decimal operation");
            match operate(&a, &b, op).ok_or_else(unknown)? {
                Ok(d) => {
                    let (bytes, length) = d.encode();
                    memory.write(&mut caller, units.address(to), &bytes[..length])?;
                    Ok(to)
                }
                Err(kind) => Ok(kind),
            }
        },
    )?;
    linker.func_wrap(
        "torva",
        "decimal_new",
        |mut caller: Caller<'_, State>, text: i32| -> Result<i32> {
            let memory = memory(&caller)?;
            let made = read_str(&memory, &caller, text)?.parse::<Decimal>();
            match made {
                Ok(d) => Guest::of_caller(&mut caller)?.new_decimal(&d),
                Err(_) => Ok(INVALID_OPERATION),
            }
        },
    )?;
    linker.func_wrap(
        "torva",
        "decimal_to",
        |caller: Caller<'_, State>, value: i32, to: i32| -> Result<i64> {
            let number = read(&caller, value)?;
            if to == TO_FLOAT {
                return Ok(number.to_string().parse::<f64>()?.to_bits() as i64);
            }
            let int = number.to_int();
            Ok(if to == INT_FITS {
                int.is_some() as i64
            } else {
                int.unwrap_or_default()
            })
        },
    )?;
    Ok(())
}
