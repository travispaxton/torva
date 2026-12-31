//! The host side of `datetime` and `timedelta`, both microseconds: since
//! 1970-01-01 00:00 UTC for a `datetime`. A `date` is days since then.

#[cfg(not(target_family = "wasm"))]
use std::time::Duration;

#[cfg(not(target_family = "wasm"))]
use wasmtime::{Caller, Linker, Result};
#[cfg(not(target_family = "wasm"))]
use wasmtime_wasi::HostWallClock;

#[cfg(not(target_family = "wasm"))]
use crate::State;
use crate::constants::{DATE_MAX, DATE_MIN, DATETIME_MAX, DATETIME_MIN};

const SECOND: i64 = 1_000_000;
const DAY: i64 = 86_400 * SECOND;

/// The wall clock a call sees: it stays at the call's start, as `now()` does
/// through a Postgres transaction.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct FrozenClock(pub Duration);

#[cfg(not(target_family = "wasm"))]
impl HostWallClock for FrozenClock {
    fn resolution(&self) -> Duration {
        Duration::from_micros(1)
    }

    fn now(&self) -> Duration {
        self.0
    }
}

/// Days since 1970-01-01 of a proleptic Gregorian date.
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let doy = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The year, month and day `days` after 1970-01-01.
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (month <= 2) as i64, month, day)
}

/// How many days a month has.
pub fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// A `datetime` from its fields, or `i64::MIN` if one is out of range.
pub(crate) fn datetime_new(fields: [i64; 7]) -> i64 {
    let [year, month, day, hour, minute, second, micro] = fields;
    let valid = (1..=9999).contains(&year)
        && (1..=12).contains(&month)
        && (1..=days_in_month(year, month)).contains(&day)
        && (0..24).contains(&hour)
        && (0..60).contains(&minute)
        && (0..60).contains(&second)
        && (0..SECOND).contains(&micro);
    if !valid {
        return i64::MIN;
    }
    days_from_civil(year, month, day) * DAY + ((hour * 60 + minute) * 60 + second) * SECOND + micro
}

/// A `datetime`'s year, month, day, hour, minute, second, microsecond or,
/// for 7, weekday with Monday 0.
pub(crate) fn datetime_field(t: i64, field: i32) -> i64 {
    let days = t.div_euclid(DAY);
    let micros = t.rem_euclid(DAY);
    let (year, month, day) = civil_from_days(days);
    match field {
        0 => year,
        1 => month,
        2 => day,
        3 => micros / (3600 * SECOND),
        4 => micros / (60 * SECOND) % 60,
        5 => micros / SECOND % 60,
        6 => micros % SECOND,
        _ => (days + 3).rem_euclid(7),
    }
}

/// The time that many microseconds after midnight, as `str(time)` gives it.
pub fn clock(micros: i64) -> String {
    let (h, m, s, us) = (
        micros / (3600 * SECOND),
        micros / (60 * SECOND) % 60,
        micros / SECOND % 60,
        micros % SECOND,
    );
    if us == 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{h:02}:{m:02}:{s:02}.{us:06}")
    }
}

/// `t` as `datetime.isoformat()` (kind 0), `str(datetime)` (1) or
/// `str(timedelta)` (2) gives it, or the date `t` as `str(date)` does (3).
pub(crate) fn format_time(t: i64, kind: i32) -> String {
    if kind == 3 {
        let (year, month, day) = civil_from_days(t);
        return format!("{year:04}-{month:02}-{day:02}");
    }
    let days = t.div_euclid(DAY);
    let micros = t.rem_euclid(DAY);
    if kind == 2 {
        let time = clock(micros);
        let time = time.strip_prefix('0').unwrap_or(&time);
        return match days {
            0 => time.to_string(),
            1 | -1 => format!("{days} day, {time}"),
            _ => format!("{days} days, {time}"),
        };
    }
    let (year, month, day) = civil_from_days(days);
    let sep = if kind == 0 { 'T' } else { ' ' };
    format!("{year:04}-{month:02}-{day:02}{sep}{}", clock(micros))
}

pub(crate) fn datetime_repr(t: i64) -> String {
    let field = |i| datetime_field(t, i);
    let mut fields: Vec<_> = (0..7).map(field).collect();
    while fields.len() > 5 && fields.last() == Some(&0) {
        fields.pop();
    }
    let fields: Vec<_> = fields.iter().map(i64::to_string).collect();
    format!("datetime.datetime({})", fields.join(", "))
}

pub(crate) fn date_repr(days: i64) -> String {
    let (year, month, day) = civil_from_days(days);
    format!("datetime.date({year}, {month}, {day})")
}

pub(crate) fn timedelta_repr(t: i64) -> String {
    let micros = t.rem_euclid(DAY);
    let parts = [
        ("days", t.div_euclid(DAY)),
        ("seconds", micros / SECOND),
        ("microseconds", micros % SECOND),
    ];
    let parts: Vec<_> = parts
        .iter()
        .filter(|(_, n)| *n != 0)
        .map(|(name, n)| format!("{name}={n}"))
        .collect();
    if parts.is_empty() {
        return "datetime.timedelta(0)".into();
    }
    format!("datetime.timedelta({})", parts.join(", "))
}

/// A `datetime` as microseconds, if Python's `datetime` can hold it.
pub(crate) fn in_range(t: i64) -> bool {
    (DATETIME_MIN..=DATETIME_MAX).contains(&t)
}

/// Whether Python's `date` can hold this many days.
pub(crate) fn date_in_range(days: i64) -> bool {
    (DATE_MIN..=DATE_MAX).contains(&days)
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn add_to_linker(linker: &mut Linker<State>) -> Result<()> {
    linker.func_wrap("torva", "wall_time", |caller: Caller<'_, State>| {
        caller.data().now.as_micros() as i64
    })?;
    linker.func_wrap(
        "torva",
        "datetime_new",
        |y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64, us: i64| {
            datetime_new([y, mo, d, h, mi, s, us])
        },
    )?;
    linker.func_wrap("torva", "datetime_field", datetime_field)?;
    linker.func_wrap(
        "torva",
        "format_time",
        |mut caller: Caller<'_, State>, t: i64, kind: i32, at: i32| -> Result<i32> {
            let text = format_time(t, kind);
            let memory = crate::heap::handles(caller.data())?.memory;
            memory.write(&mut caller, at as u32 as usize, text.as_bytes())?;
            Ok(text.len() as i32)
        },
    )?;
    Ok(())
}
