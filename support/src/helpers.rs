//! The functions that programs import, as the runtime has them.

use crate::constants::{DECODE, FROM_HEX, FROM_INTS, HEX, INVALID_OPERATION, LEAF, STACK};
use crate::decimal::{self, Decimal};
use crate::format::Spec;
use crate::heap::{self, new_bytes, new_str, read_held, read_str};
use crate::{SHAPES, fail, program, text, time};

pub fn read_decimal(at: u32) -> Decimal {
    let bytes: [u8; decimal::SIZE] = {
        // the shorter form can be the last thing in the memory
        let start: [u8; 16] = heap::read(at);
        let mut bytes = [0; decimal::SIZE];
        bytes[..16].copy_from_slice(&start);
        if start[4] / 2 > 1 {
            bytes[16..].copy_from_slice(&heap::read::<8>(at + 16));
        }
        bytes
    };
    Decimal::decode(&bytes).unwrap_or_else(|_| fail())
}

pub fn new_decimal(d: &Decimal) -> u32 {
    let (bytes, size) = d.encode();
    let at = heap::alloc(size as u64, LEAF);
    heap::write(at, &bytes[..size]);
    at
}

/// Writes to the program's scratch memory, giving how much.
fn scratch(text: &str, at: u32) -> u32 {
    heap::write(at, text.as_bytes());
    text.len() as u32
}

#[unsafe(export_name = "torva.format_float")]
extern "C" fn format_float(x: f64, at: u32) -> u32 {
    scratch(&text::float_repr(x), at)
}

#[unsafe(export_name = "torva.datetime_new")]
extern "C" fn datetime_new(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64, us: i64) -> i64 {
    time::datetime_new([y, mo, d, h, mi, s, us])
}

#[unsafe(export_name = "torva.datetime_field")]
extern "C" fn datetime_field(t: i64, field: i32) -> i64 {
    time::datetime_field(t, field)
}

#[unsafe(export_name = "torva.format_time")]
extern "C" fn format_time(t: i64, kind: i32, at: u32) -> u32 {
    scratch(&time::format_time(t, kind), at)
}

#[unsafe(export_name = "torva.format")]
extern "C" fn format(kind: i32, value: i64, spec: u32) -> u32 {
    let Ok(spec) = Spec::parse(&read_str(spec)) else {
        fail()
    };
    let text = match kind {
        0 => spec.int(value),
        1 => spec.float(f64::from_bits(value as u64)),
        3 => {
            let (bytes, size) = read_decimal(value as u32).encode();
            spec.decimal(&bytes[..size]).unwrap_or_else(|_| fail())
        }
        _ => spec.str(&read_str(value as u32)),
    };
    new_str(&text)
}

#[unsafe(export_name = "torva.repr")]
extern "C" fn repr(ty: u32, value: i64) -> u32 {
    let ty = read_str(ty);
    SHAPES.with(|shapes| new_str(&crate::values::repr(shapes, &ty, value as u64)))
}

#[unsafe(export_name = "torva.decimal")]
extern "C" fn decimal_operation(a: u32, b: u32, op: i32, to: u32) -> i32 {
    let a = read_decimal(a);
    if op == decimal::TO_STR {
        return new_str(&a.to_string()) as i32;
    }
    let b = read_decimal(b);
    if op == decimal::COMPARE {
        return a.compare(&b) as i32;
    }
    match decimal::operate(&a, &b, op) {
        Some(Ok(d)) => {
            let (bytes, size) = d.encode();
            heap::write(to, &bytes[..size]);
            to as i32
        }
        Some(Err(kind)) => kind,
        None => fail(),
    }
}

#[unsafe(export_name = "torva.decimal_new")]
extern "C" fn decimal_new(text: u32) -> i32 {
    match read_str(text).parse() {
        Ok(d) => new_decimal(&d) as i32,
        Err(_) => INVALID_OPERATION,
    }
}

#[unsafe(export_name = "torva.decimal_to")]
extern "C" fn decimal_to(value: u32, to: i32) -> i64 {
    let number = read_decimal(value);
    if to == decimal::TO_FLOAT {
        let float: f64 = number.to_string().parse().unwrap_or_else(|_| fail());
        return float.to_bits() as i64;
    }
    let int = number.to_int();
    if to == decimal::INT_FITS {
        int.is_some() as i64
    } else {
        int.unwrap_or_default()
    }
}

#[unsafe(export_name = "torva.room")]
extern "C" fn room(size: i64) {
    heap::room(size as u64);
}

#[unsafe(export_name = "torva.resize")]
extern "C" fn resize(pointer: u32, size: i64) -> u32 {
    heap::resize(pointer, size as u64)
}

#[unsafe(export_name = "torva.release")]
extern "C" fn release(_: i64, _: i64) {}

/// The program only calls this if its stack of roots is full, as nothing here
/// says that it's time to collect.
#[unsafe(export_name = "torva.collect")]
extern "C" fn collect(from: u32, to: u32) {
    if to.checked_sub(from).is_none_or(|size| size > STACK) {
        fail();
    }
}

#[unsafe(export_name = "torva.split")]
extern "C" fn split(text: u32, separator: u32) -> u32 {
    let text = read_str(text);
    let separator = (separator != 0).then(|| read_str(separator));
    if separator.as_deref() == Some("") {
        return 0;
    }
    let parts = || text::split(&text, separator.as_deref());
    let count = parts().count() as u32;
    let data = heap::alloc(4 * count as u64, LEAF);
    for (i, part) in parts().enumerate() {
        heap::write(data + 4 * i as u32, &new_str(part).to_le_bytes());
    }
    let kind = SHAPES.with(|shapes| shapes.strs);
    heap::new_list(count, data, kind)
}

#[unsafe(export_name = "torva.join")]
extern "C" fn join(separator: u32, list: u32) -> u32 {
    let (count, data) = (heap::read_u32(list), heap::read_u32(list + 8));
    let item = |i: u32| heap::read_u32(data + 4 * i);
    let between = heap::read_u32(separator) as u64;
    let mut total = between * count.saturating_sub(1) as u64;
    for i in 0..count {
        total += heap::read_u32(item(i)) as u64;
    }
    let made = heap::alloc(4 + total, LEAF);
    heap::write(made, &(total as u32).to_le_bytes());
    let mut to = made + 4;
    for i in 0..count {
        for piece in [(i > 0).then_some(separator), Some(item(i))]
            .into_iter()
            .flatten()
        {
            let size = heap::read_u32(piece);
            unsafe { program::copy(to, piece + 4, size) };
            to += size;
        }
    }
    made
}

/// Gives what an operation makes, or 0 with an error's message at `to`.
#[unsafe(export_name = "torva.bytes")]
extern "C" fn bytes(op: i32, value: u32, to: u32) -> u32 {
    let made = match op {
        DECODE => text::decode(&read_held(value)).map(|_| value),
        HEX => Ok(new_str(&text::hex(&read_held(value)))),
        FROM_HEX => text::from_hex(&read_str(value)).map(|bytes| new_bytes(&bytes)),
        FROM_INTS => {
            let (count, data) = (heap::read_u32(value), heap::read_u32(value + 8));
            let bytes = (0..count).map(|i| {
                let n = heap::read_u64(data + 8 * i) as i64;
                u8::try_from(n).map_err(|_| text::NOT_A_BYTE.to_string())
            });
            bytes.collect::<Result<Vec<_>, _>>().map(|b| new_bytes(&b))
        }
        _ => fail(),
    };
    made.unwrap_or_else(|message| {
        heap::write(to, &new_str(&message).to_le_bytes());
        0
    })
}
