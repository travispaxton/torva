//! Moves values between the canonical ABI, in this module's memory, and the
//! program's, as `src/compile.rs` lays them out. A value here is the bits that
//! the program holds it as.

use crate::constants::{LEAF, OVERFLOW, RUNTIME, VALUE};
use crate::heap::{self, new_bytes, new_str, read_held, read_str, read_u32};
use crate::helpers::{new_decimal, read_decimal};
use crate::shape::{Function, Import, Params, Shape, Shapes, cases, offsets, tag_size};
use crate::time::{DATE_MAX, DATE_MIN, DATETIME_MAX, DATETIME_MIN};
use crate::{fail, hold, program, text, time};

/// How deeply a value may nest, and the longest its `repr` can be, as in the
/// runtime.
const DEPTH: usize = 300;
const REPR_BYTES: usize = 16 << 20;

/// Where a value comes from.
#[derive(Clone, Copy)]
enum From<'a> {
    Memory(*const u8),
    /// The values it's passed as.
    Flat(&'a [u64]),
}

impl<'a> From<'a> {
    fn raw<const N: usize>(self, at: u32) -> [u8; N] {
        match self {
            From::Memory(from) => unsafe { from.add(at as usize).cast::<[u8; N]>().read() },
            From::Flat(values) => {
                let bytes = values[0].to_le_bytes();
                std::array::from_fn(|i| bytes[i])
            }
        }
    }

    /// An unsigned number of so many bytes.
    fn number(self, bytes: u32) -> u64 {
        match bytes {
            1 => self.raw::<1>(0)[0] as u64,
            2 => u16::from_le_bytes(self.raw(0)) as u64,
            4 => u32::from_le_bytes(self.raw(0)) as u64,
            _ => u64::from_le_bytes(self.raw(0)),
        }
    }

    /// What follows, `at` bytes on or as many values.
    fn part(self, at: u32, values: usize) -> Self {
        match self {
            From::Memory(from) => From::Memory(unsafe { from.add(at as usize) }),
            From::Flat(all) => From::Flat(&all[values..]),
        }
    }

    /// The address and length of a string or list.
    fn slice(self) -> (*const u8, usize) {
        let at = self.number(4) as usize as *const u8;
        (at, self.part(4, 1).number(4) as usize)
    }

    fn bytes(self) -> &'a [u8] {
        let (at, size) = self.slice();
        if size == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(at, size) }
    }

    fn text(self) -> &'a str {
        std::str::from_utf8(self.bytes()).unwrap_or_else(|_| fail())
    }
}

/// Puts a call's parameters in the program's memory.
pub fn parameters(params: &Params, flat: &[u64]) -> Vec<u64> {
    let (at, _, _) = offsets(params.shapes.iter());
    let from = if params.indirect {
        From::Memory(flat[0] as u32 as usize as *const u8)
    } else {
        From::Flat(flat)
    };
    let mut values = 0;
    let mut found = Vec::new();
    for (shape, at) in params.shapes.iter().zip(at) {
        found.push(lift(shape, from.part(at, values)));
        values += shape.flat();
    }
    found
}

/// Reads the text of a date or datetime, which `isoformat` in Python writes.
fn moment(text: &str, with_time: bool) -> i64 {
    let number = |range: std::ops::Range<usize>| -> i64 {
        let digits = text.get(range).unwrap_or_else(|| fail());
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            fail();
        }
        digits.parse().unwrap_or_else(|_| fail())
    };
    let is = |at: usize, set: &str| {
        let found = text.as_bytes().get(at).unwrap_or_else(|| fail());
        if !set.as_bytes().contains(found) {
            fail();
        }
    };
    is(4, "-");
    is(7, "-");
    let mut fields = [number(0..4), number(5..7), number(8..10), 0, 0, 0, 0];
    let mut end = 10;
    if with_time {
        is(10, "T ");
        is(13, ":");
        is(16, ":");
        (fields[3], fields[4], fields[5]) = (number(11..13), number(14..16), number(17..19));
        end = 19;
        if text.as_bytes().get(end) == Some(&b'.') {
            let digits = text[20..].bytes().take_while(u8::is_ascii_digit).count();
            end = 20 + digits;
            if !(1..=6).contains(&digits) {
                fail();
            }
            fields[6] = number(20..end) * 10_i64.pow(6 - digits as u32);
        }
    }
    let rest = &text[end..];
    if !(rest.is_empty() || with_time && matches!(rest, "Z" | "+00:00")) {
        fail();
    }
    let t = time::datetime_new(fields);
    if t == i64::MIN {
        fail();
    }
    t
}

const DAY: i64 = 86_400_000_000;

fn lift(shape: &Shape, from: From) -> u64 {
    match shape {
        Shape::Bool => (from.number(1) != 0) as u64,
        Shape::Int { bytes, signed } => {
            let n = from.number(*bytes);
            let unused = 64 - 8 * bytes;
            if *signed {
                ((n << unused) as i64 >> unused) as u64
            } else if i64::try_from(n).is_err() {
                fail()
            } else {
                n
            }
        }
        Shape::F32 => (f32::from_bits(from.number(4) as u32) as f64).to_bits(),
        Shape::F64 => from.number(8),
        Shape::Str => new_str(from.text()) as u64,
        Shape::Bytes => new_bytes(from.bytes()) as u64,
        Shape::Decimal => match from.text().parse() {
            Ok(d) => new_decimal(&d) as u64,
            Err(_) => fail(),
        },
        Shape::Date => moment(from.text(), false).div_euclid(DAY) as u64,
        Shape::DateTime => moment(from.text(), true) as u64,
        Shape::Enum(names) => {
            let name = names.get(from.number(tag_size(names.len())) as usize);
            new_str(name.unwrap_or_else(|| fail())) as u64
        }
        Shape::List { item, kind } => {
            let (at, count) = from.slice();
            let size = item.layout().0 as usize;
            let data = heap::alloc(count as u64 * item.size() as u64, LEAF);
            for i in 0..count {
                let bits = lift(item, From::Memory(unsafe { at.add(i * size) }));
                store(item, data + i as u32 * item.size(), bits);
            }
            heap::new_list(count as u32, data, *kind) as u64
        }
        Shape::Option(some) => {
            if from.number(1) == 0 {
                return 0;
            }
            let bits = lift(some, from.part(some.layout().1, 1));
            if !some.boxed() {
                return bits;
            }
            let at = heap::alloc(8, LEAF);
            store(some, at, bits);
            at as u64
        }
        Shape::Record { fields, kind } => {
            let made = heap::alloc(8 * fields.len() as u64, *kind);
            let (at, _, _) = offsets(fields.iter().map(|(_, shape)| shape));
            let mut values = 0;
            for ((slot, shape), at) in fields.iter().zip(at) {
                let bits = lift(shape, from.part(at, values));
                store(shape, made + 8 * slot, bits);
                values += shape.flat();
            }
            made as u64
        }
        // `component.rs` takes these only as results
        Shape::Result { .. } => fail(),
    }
}

/// Writes a value to the program's memory.
fn store(shape: &Shape, at: u32, bits: u64) {
    heap::write(at, &bits.to_le_bytes()[..shape.size() as usize]);
}

/// Reads what `store` wrote.
fn load(shape: &Shape, at: u32) -> u64 {
    match shape.size() {
        1 => heap::read::<1>(at)[0] as u64,
        4 => read_u32(at) as u64,
        _ => heap::read_u64(at),
    }
}

/// Gives a call's result to its caller: a pointer to it, unless it's passed as
/// one value.
pub fn returned(shape: &Shape, bits: u64) -> u64 {
    let (size, align) = shape.layout();
    let to = hold(size as usize, align as usize);
    lower(shape, bits, to);
    match shape.flat() {
        1 => {
            let mut values = Vec::new();
            flatten(shape, to, &mut values);
            values[0]
        }
        _ => to as usize as u64,
    }
}

/// Calls an imported function with what's in the program's memory at `at`, where
/// its result goes too. Gives the kind and message of an error.
pub fn import(number: u32, import: &Import, at: u32) -> Option<(i32, String)> {
    let Import {
        raises,
        function: Function { params, result },
    } = import;
    let slots = || params.shapes.iter().zip(0..);
    for (shape, i) in slots() {
        if let Err(raised) = check(shape, load(shape, at + 8 * i)) {
            return Some(raised);
        }
    }
    let (places, size, align) = offsets(params.shapes.iter());
    let all = hold(size as usize, align as usize);
    let mut values = Vec::new();
    for ((shape, i), place) in slots().zip(places) {
        let to = unsafe { all.add(place as usize) };
        lower(shape, load(shape, at + 8 * i), to);
        if !params.indirect {
            flatten(shape, to, &mut values);
        }
    }
    if params.indirect {
        values.push(all as usize as u64);
    }

    let (size, align) = match result {
        _ if *raises => cases([result.as_ref(), Some(&Shape::Str)]),
        Some(result) => result.layout(),
        None => (0, 1),
    };
    let pointed = *raises || result.as_ref().is_some_and(|result| result.flat() > 1);
    let to = hold(size as usize, align as usize);
    if pointed {
        values.push(to as usize as u64);
    }
    let returned = [unsafe { program::import(number, values.as_ptr()) }];
    let mut from = if pointed {
        From::Memory(to)
    } else {
        From::Flat(&returned)
    };
    if *raises {
        let failed = from.number(1) != 0;
        from = from.part(align, 1);
        if failed {
            return Some((RUNTIME, from.text().into()));
        }
    }
    match result {
        Some(result) => store(result, at, lift(result, from)),
        None => heap::write(at, &[0; 4]),
    }
    None
}

/// Checks that a value is one that the WIT has.
fn check(shape: &Shape, bits: u64) -> Result<(), (i32, String)> {
    let at = bits as u32;
    match shape {
        Shape::Int { bytes, signed } if !fits(*bytes, *signed, bits as i64) => {
            let letter = if *signed { 's' } else { 'u' };
            let message = format!("{} is out of range for {letter}{}", bits as i64, 8 * bytes);
            Err((OVERFLOW, message))
        }
        Shape::Enum(names) => {
            let name = read_str(at);
            if names.contains(&name) {
                return Ok(());
            }
            Err((VALUE, format!("'{name}' isn't one of {}", names.join(", "))))
        }
        Shape::List { item, .. } => {
            let (count, data) = (read_u32(at), read_u32(at + 8));
            (0..count).try_for_each(|i| check(item, load(item, data + i * item.size())))
        }
        Shape::Option(some) if at != 0 => check(some, held(some, at)),
        Shape::Record { fields, .. } => fields
            .iter()
            .try_for_each(|(slot, shape)| check(shape, load(shape, at + 8 * slot))),
        _ => Ok(()),
    }
}

fn fits(bytes: u32, signed: bool, n: i64) -> bool {
    match (bytes, signed) {
        (8, true) => true,
        (8, false) => n >= 0,
        (bytes, true) => {
            let most = 1_i64 << (8 * bytes - 1);
            (-most..most).contains(&n)
        }
        (bytes, false) => (0..1_i64 << (8 * bytes)).contains(&n),
    }
}

/// The values that what's at `at` is passed as.
fn flatten(shape: &Shape, at: *const u8, values: &mut Vec<u64>) {
    let from = From::Memory(at);
    match shape {
        Shape::Bool => values.push(from.number(1)),
        Shape::Int { bytes, signed } => {
            let unused = 64 - 8 * bytes;
            let n = from.number(*bytes) << unused;
            values.push(if *signed {
                (n as i64 >> unused) as u64
            } else {
                n >> unused
            });
        }
        Shape::F32 => values.push(from.number(4)),
        Shape::F64 => values.push(from.number(8)),
        Shape::Enum(names) => values.push(from.number(tag_size(names.len()))),
        Shape::Str
        | Shape::Bytes
        | Shape::Decimal
        | Shape::Date
        | Shape::DateTime
        | Shape::List { .. } => {
            let (at, size) = from.slice();
            values.extend([at as usize as u64, size as u64]);
        }
        Shape::Option(some) => {
            let there = from.number(1);
            values.push(there);
            if there != 0 {
                flatten(some, unsafe { at.add(some.layout().1 as usize) }, values);
            } else {
                values.extend(std::iter::repeat_n(0, some.flat()));
            }
        }
        Shape::Record { fields, .. } => {
            let (offsets, _, _) = offsets(fields.iter().map(|(_, shape)| shape));
            for ((_, shape), offset) in fields.iter().zip(offsets) {
                flatten(shape, unsafe { at.add(offset as usize) }, values);
            }
        }
        // `component.rs` takes these only as results
        Shape::Result { .. } => fail(),
    }
}

fn lower(shape: &Shape, bits: u64, to: *mut u8) {
    let write = |at: u32, bytes: &[u8]| unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.add(at as usize), bytes.len());
    };
    let bytes = |bytes: &[u8]| {
        let at = hold(bytes.len(), 1);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
        write(0, &(at as u32).to_le_bytes());
        write(4, &(bytes.len() as u32).to_le_bytes());
    };
    let text = |text: &str| bytes(text.as_bytes());
    let at = bits as u32;
    match shape {
        Shape::Bool => write(0, &[(bits != 0) as u8]),
        Shape::Int { bytes, signed } => {
            if !fits(*bytes, *signed, bits as i64) {
                fail();
            }
            write(0, &bits.to_le_bytes()[..*bytes as usize]);
        }
        Shape::F32 => write(0, &(f64::from_bits(bits) as f32).to_le_bytes()),
        Shape::F64 => write(0, &bits.to_le_bytes()),
        Shape::Str => text(&read_str(at)),
        Shape::Bytes => bytes(&read_held(at)),
        Shape::Decimal => text(&read_decimal(at).plain()),
        Shape::Date => {
            if !(DATE_MIN..=DATE_MAX).contains(&(bits as i64)) {
                fail();
            }
            text(&time::format_time(bits as i64, 3));
        }
        Shape::DateTime => {
            if !(DATETIME_MIN..=DATETIME_MAX).contains(&(bits as i64)) {
                fail();
            }
            // It's in UTC, and says so.
            text(&(time::format_time(bits as i64, 0) + "+00:00"));
        }
        Shape::Enum(names) => {
            let name = read_str(at);
            let case = names.iter().position(|n| *n == name);
            let case = case.unwrap_or_else(|| fail()) as u32;
            write(0, &case.to_le_bytes()[..tag_size(names.len()) as usize]);
        }
        Shape::List { item, .. } => {
            let (count, data) = (read_u32(at), read_u32(at + 8));
            let (size, align) = item.layout();
            let Some(all) = (count as usize).checked_mul(size as usize) else {
                fail()
            };
            let made = hold(all, align as usize);
            for i in 0..count {
                let bits = load(item, data + i * item.size());
                lower(item, bits, unsafe { made.add((i * size) as usize) });
            }
            write(0, &(made as u32).to_le_bytes());
            write(4, &count.to_le_bytes());
        }
        Shape::Option(some) => {
            write(0, &[(at != 0) as u8]);
            if at != 0 {
                lower_some(some, at, unsafe { to.add(some.layout().1 as usize) });
            }
        }
        Shape::Record { fields, .. } => {
            let (offsets, _, _) = offsets(fields.iter().map(|(_, shape)| shape));
            for ((slot, shape), offset) in fields.iter().zip(offsets) {
                let bits = load(shape, at + 8 * slot);
                lower(shape, bits, unsafe { to.add(offset as usize) });
            }
        }
        Shape::Result { ok, err } => {
            let align = ok
                .as_ref()
                .map_or(1, |ok| ok.layout().1)
                .max(err.layout().1);
            let to = unsafe { to.add(align as usize) };
            let (good, bad) = match ok {
                Some(_) => (read_u32(at), read_u32(at + 8)),
                None => (0, at),
            };
            write(0, &[(bad != 0) as u8]);
            match ok.as_deref() {
                _ if bad != 0 => lower_some(err, bad, to),
                Some(ok @ Shape::Option(_)) => lower(ok, good as u64, to),
                Some(_) if good == 0 => fail(),
                Some(ok) => lower_some(ok, good, to),
                None => {}
            }
        }
    }
}

/// Lowers an optional that isn't `None`.
fn lower_some(shape: &Shape, at: u32, to: *mut u8) {
    lower(shape, held(shape, at), to);
}

/// The value of an optional that isn't `None`.
fn held(shape: &Shape, at: u32) -> u64 {
    if shape.boxed() {
        load(shape, at)
    } else {
        at as u64
    }
}

/// A type as `compile` writes it for `repr`.
enum Type<'a> {
    Int,
    Float,
    Bool,
    Str,
    Bytes,
    DateTime,
    TimeDelta,
    Date,
    Decimal,
    None,
    List(Box<Type<'a>>),
    Dict(Box<Type<'a>>, Box<Type<'a>>),
    Optional(Box<Type<'a>>),
    Record(&'a str),
}

impl<'a> Type<'a> {
    fn parse(text: &'a str) -> Self {
        let inside = |name: &str| text.strip_prefix(name)?.strip_suffix(']');
        if let Some(some) = text.strip_suffix(" | None") {
            Type::Optional(Box::new(Type::parse(some)))
        } else if let Some(item) = inside("list[") {
            Type::List(Box::new(Type::parse(item)))
        } else if let Some(both) = inside("dict[") {
            // a key has no comma in it
            let Some((key, value)) = both.split_once(", ") else {
                fail()
            };
            Type::Dict(Box::new(Type::parse(key)), Box::new(Type::parse(value)))
        } else {
            match text {
                "int" => Type::Int,
                "float" => Type::Float,
                "bool" => Type::Bool,
                "str" => Type::Str,
                "bytes" => Type::Bytes,
                "datetime" => Type::DateTime,
                "timedelta" => Type::TimeDelta,
                "date" => Type::Date,
                "Decimal" => Type::Decimal,
                "None" => Type::None,
                name => Type::Record(name),
            }
        }
    }

    fn size(&self) -> u32 {
        match self {
            Type::Bool => 1,
            Type::Int | Type::Float | Type::DateTime | Type::TimeDelta | Type::Date => 8,
            _ => 4,
        }
    }

    fn load(&self, at: u32) -> u64 {
        match self.size() {
            1 => heap::read::<1>(at)[0] as u64,
            4 => read_u32(at) as u64,
            _ => heap::read_u64(at),
        }
    }
}

struct Repr<'a> {
    shapes: &'a Shapes,
    out: String,
    /// The containers around what's being written.
    active: Vec<u32>,
}

/// The `repr` of a value, given its type.
pub fn repr(shapes: &Shapes, ty: &str, bits: u64) -> String {
    let mut repr = Repr {
        shapes,
        out: String::new(),
        active: Vec::new(),
    };
    repr.value(&Type::parse(ty), bits);
    repr.out
}

impl Repr<'_> {
    fn value(&mut self, ty: &Type, bits: u64) {
        let at = bits as u32;
        let text = match ty {
            Type::Int => (bits as i64).to_string(),
            Type::DateTime => time::datetime_repr(bits as i64),
            Type::TimeDelta => time::timedelta_repr(bits as i64),
            Type::Date => time::date_repr(bits as i64),
            Type::Decimal => format!("Decimal('{}')", read_decimal(at)),
            Type::Float => text::float_repr(f64::from_bits(bits)),
            Type::Bool => if bits != 0 { "True" } else { "False" }.into(),
            Type::Str => {
                text::str_repr(&read_str(at), &mut self.out, REPR_BYTES);
                String::new()
            }
            Type::Bytes => {
                text::bytes_repr(&read_held(at), &mut self.out, REPR_BYTES);
                String::new()
            }
            Type::None => "None".into(),
            Type::Optional(_) if at == 0 => "None".into(),
            Type::Optional(some) => {
                let boxed = some.size() != 4;
                self.value(some, if boxed { some.load(at) } else { bits });
                String::new()
            }
            Type::List(_) | Type::Dict(..) | Type::Record(_) => {
                self.container(ty, at);
                String::new()
            }
        };
        self.out.push_str(&text);
        if self.out.len() > REPR_BYTES {
            fail();
        }
    }

    fn container(&mut self, ty: &Type, at: u32) {
        let inside_itself = self.active.contains(&at);
        let (open, close) = match ty {
            Type::List(_) => ("[", "]"),
            Type::Dict(..) => ("{", "}"),
            Type::Record(name) if !inside_itself => {
                self.out.push_str(name.split('[').next().unwrap_or(name));
                ("(", ")")
            }
            _ => ("", ""),
        };
        self.out.push_str(open);
        if inside_itself {
            self.out.push_str("...");
        } else {
            if self.active.len() == DEPTH {
                fail();
            }
            self.active.push(at);
            self.items(ty, at);
            self.active.pop();
        }
        self.out.push_str(close);
    }

    fn comma(&mut self, i: u32) {
        if i > 0 {
            self.out.push_str(", ");
        }
    }

    fn items(&mut self, ty: &Type, at: u32) {
        match ty {
            Type::List(item) => {
                let (count, data) = (read_u32(at), read_u32(at + 8));
                for i in 0..count {
                    self.comma(i);
                    self.value(item, item.load(data + i * item.size()));
                }
            }
            Type::Dict(key, value) => {
                let (count, entries) = (read_u32(at), read_u32(at + 8));
                for i in 0..count {
                    self.comma(i);
                    let entry = entries + 16 * i;
                    self.value(key, heap::read_u64(entry));
                    self.out.push_str(": ");
                    self.value(value, value.load(entry + 8));
                }
            }
            Type::Record(name) => {
                let shapes = self.shapes;
                let class = shapes.classes.iter().find(|c| c.name == *name);
                let Some(class) = class else { fail() };
                for (i, (field, ty)) in (0..).zip(&class.fields) {
                    self.comma(i);
                    self.out.push_str(field);
                    self.out.push('=');
                    let ty = Type::parse(ty);
                    self.value(&ty, ty.load(at + 8 * i));
                }
            }
            _ => {}
        }
    }
}
