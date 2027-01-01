//! The host side of `datetime` and `timedelta`, which `torva_base::time` has the
//! rest of.

use std::time::Duration;

use wasmtime::{Caller, Linker, Result};
use wasmtime_wasi::HostWallClock;

use crate::State;
pub(crate) use torva_base::time::{
    DATE_MAX, DATE_MIN, DATETIME_MAX, DATETIME_MIN, date_in_range, date_repr, datetime_field,
    datetime_new, datetime_repr, format_time, in_range, timedelta_repr,
};
pub use torva_base::time::{civil_from_days, clock, days_from_civil, days_in_month};

/// The wall clock a call sees: it stays at the call's start, as `now()` does
/// through a Postgres transaction.
pub(crate) struct FrozenClock(pub Duration);

impl HostWallClock for FrozenClock {
    fn resolution(&self) -> Duration {
        Duration::from_micros(1)
    }

    fn now(&self) -> Duration {
        self.0
    }
}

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
