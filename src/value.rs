//! Moves values into and out of a program's memory, in the layouts
//! `compile` describes.

use wasmtime::{AsContextMut, Caller, Error, Instance, Linker, Memory, Result, Store, Val};

use std::collections::HashMap;
use std::sync::Arc;

use wasm_encoder::ValType;

use crate::compile::{Records, Shape, UNITS, hash, hash_bytes, parse_type};
use crate::constants::{DECODE, FROM_HEX, FROM_INTS, HEX};
use crate::format::{memory, read_str};
use crate::generics::bare;
use crate::heap;
use crate::host::Shared;
use crate::text::{NOT_A_BYTE, bytes_repr, decode, float_repr, from_hex, hex, split, str_repr};
use crate::{Decimal, Interpolation, Record, State, Tag, Template, Type, Value};

/// How deeply a value may nest. The host handles values recursively, so a
/// program could otherwise overflow its stack, with a list that contains
/// itself for one.
pub(crate) const DEPTH: usize = 300;

/// Whether `value` can be passed where the program expects a `ty`. Ints pass
/// as floats, as in Python.
pub(crate) fn conforms(value: &Value, ty: &Type, records: &Records) -> bool {
    matches_type(value, ty, records, true)
}

/// Whether `value` fits without converting any ints to floats.
pub(crate) fn conforms_exactly(value: &Value, ty: &Type, records: &Records) -> bool {
    matches_type(value, ty, records, false)
}

fn matches_type(value: &Value, ty: &Type, records: &Records, widen: bool) -> bool {
    let conforms = |value, ty| matches_type(value, ty, records, widen);
    match (value, ty) {
        (Value::Int(_), Type::Float) => widen,
        (Value::Int(_), Type::Int)
        | (Value::Float(_), Type::Float)
        | (Value::Bool(_), Type::Bool)
        | (Value::Str(_), Type::Str)
        | (Value::Bytes(_), Type::Bytes)
        | (Value::TimeDelta(_), Type::TimeDelta)
        | (Value::Decimal(_), Type::Decimal)
        | (Value::None, Type::None | Type::Optional(_)) => true,
        (value, Type::Optional(t)) => conforms(value, t),
        (Value::DateTime(t), Type::DateTime) => crate::time::in_range(*t),
        (Value::Date(days), Type::Date) => crate::time::date_in_range(*days),
        (Value::Record(name, fields), Type::Record(r)) => {
            name == r
                && records.get(r).is_some_and(|r| {
                    fields.len() == r.fields.len()
                        && fields
                            .iter()
                            .zip(&r.fields)
                            .all(|(v, (_, t))| conforms(v, t))
                })
        }
        (Value::Tagged(_, value), Type::Record(_)) => conforms(value, ty),
        (Value::List(items), Type::List(t)) => items.iter().all(|i| conforms(i, t)),
        (Value::Dict(items), Type::Dict(k, v)) => {
            items.iter().all(|(a, b)| conforms(a, k) && conforms(b, v))
        }
        _ => false,
    }
}

pub(crate) struct Guest<S> {
    pub store: S,
    memory: Memory,
    units: Units,
}

/// What a program's pointers count in: bytes, or more for a memory that can
/// pass 4 GiB.
#[derive(Clone, Copy)]
pub(crate) struct Units(u32);

impl Units {
    pub fn new(wide: bool) -> Self {
        Units(if wide { UNITS } else { 0 })
    }

    pub fn address(self, pointer: i32) -> usize {
        (pointer as u32 as usize) << self.0
    }

    /// The pointer to an address that `alloc` gave.
    pub fn pointer(self, address: usize) -> i32 {
        (address >> self.0) as u32 as i32
    }
}

/// A call needs more memory than its limit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutOfMemory;

impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the program is out of memory")
    }
}

impl std::error::Error for OutOfMemory {}

/// A value's `repr` is over `REPR_BYTES`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReprTooLong;

impl std::fmt::Display for ReprTooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a value's `repr` is over 16 MiB")
    }
}

impl std::error::Error for ReprTooLong {}

/// A length as the program holds it.
fn length(n: usize) -> Result<[u8; 4]> {
    let n = u32::try_from(n).map_err(|_| Error::msg("a value is too big"))?;
    Ok(n.to_le_bytes())
}

fn missing(name: &str) -> Error {
    Error::msg(format!("the module doesn't export `{name}`"))
}

impl<'a> Guest<&'a mut Store<State>> {
    pub fn new(store: &'a mut Store<State>) -> Result<Self> {
        Self::with(store)
    }

    /// Gives the program the call's seed for dicts.
    pub fn seed(&mut self, instance: &Instance) -> Result<()> {
        let seed = self.store.data().seed;
        for (name, half) in ["__seed", "__seed2"].into_iter().zip(seed) {
            let global = instance.get_global(&mut *self.store, name);
            let global = global.ok_or_else(|| missing(name))?;
            global.set(&mut *self.store, Val::I64(half as i64))?;
        }
        Ok(())
    }

    /// Takes the error the program raised and didn't catch: if a host
    /// function raised it, the very one it raised.
    pub fn exception(&mut self) -> Result<Error> {
        let exn = self
            .store
            .take_pending_exception()
            .ok_or_else(|| Error::msg("no pending exception"))?;
        let (Val::I32(kind), Val::I32(at)) = (
            exn.field(&mut *self.store, 0)?,
            exn.field(&mut *self.store, 1)?,
        ) else {
            return Err(Error::msg("an exception with an unknown payload"));
        };
        let shared = self.store.data().shared.clone();
        let kind = shared.exceptions.name(kind as u32 as usize);
        let kind = kind.ok_or_else(|| Error::msg("an exception of an unknown kind"))?;
        if let Some(raised) = self.store.data_mut().raised.take(kind, at) {
            return Ok(raised);
        }
        let Value::Str(message) = self.lift(&Type::Str, Val::I32(at))? else {
            unreachable!("lifting a str gives a str");
        };
        Ok(crate::Exception {
            kind: kind.to_string(),
            message,
        }
        .into())
    }
}

impl<'a, 'b> Guest<&'a mut Caller<'b, State>> {
    pub fn of_caller(caller: &'a mut Caller<'b, State>) -> Result<Self> {
        Self::with(caller)
    }
}

impl<S: AsContextMut<Data = State>> Guest<S> {
    fn with(store: S) -> Result<Self> {
        let state = store.as_context();
        let (units, handles) = (state.data().shared.units, heap::handles(state.data())?);
        Ok(Guest {
            units,
            memory: handles.memory,
            store,
        })
    }

    /// Takes memory, as a block of one of `heap`'s kinds.
    fn alloc(&mut self, size: usize, kind: u32) -> Result<usize> {
        heap::alloc(&mut self.store, size, kind)
    }

    fn kind(&self, ty: &Type) -> u32 {
        heap::kind(ty, &self.store.as_context().data().shared.records)
    }

    /// Makes a str in the program's memory.
    pub fn new_str(&mut self, text: &str) -> Result<i32> {
        self.new_bytes(text.as_bytes())
    }

    /// Makes a bytes, or the str that's those in UTF-8.
    fn new_bytes(&mut self, bytes: &[u8]) -> Result<i32> {
        let at = self.alloc(4 + bytes.len(), heap::LEAF)?;
        self.write(at, &length(bytes.len())?)?;
        self.write(at + 4, bytes)?;
        Ok(self.units.pointer(at))
    }

    /// Does one of `torva.bytes`'s operations on the value at `value`, giving
    /// what it makes or a `ValueError`'s message.
    fn bytes(&mut self, op: i32, value: i32) -> Result<Result<i32, String>> {
        let at = self.units.address(value);
        let reader = self.reader();
        let made = match op {
            // both are held alike, and neither can change
            DECODE => return Ok(decode(reader.bytes(at)?).map(|_| value)),
            HEX => Ok(hex(reader.bytes(at)?).into_bytes()),
            FROM_HEX => from_hex(reader.str(at)?),
            FROM_INTS => {
                let (len, data) = (reader.u32(at)?, reader.pointer(at + 8)?);
                let (ints, _) = reader.read(data, len.saturating_mul(8))?.as_chunks();
                let bytes = ints.iter().map(|n| {
                    u8::try_from(i64::from_le_bytes(*n)).map_err(|_| NOT_A_BYTE.to_string())
                });
                bytes.collect()
            }
            _ => return Err(Error::msg("the module's operation on bytes is unknown")),
        };
        Ok(match made {
            Ok(bytes) => Ok(self.new_bytes(&bytes)?),
            Err(message) => Err(message),
        })
    }

    /// Makes a list of strs in the program's memory.
    fn new_strs<'t, I: Iterator<Item = &'t str>>(&mut self, strs: impl Fn() -> I) -> Result<i32> {
        let count = strs().count();
        let data = self.alloc(count.saturating_mul(4), heap::LEAF)?;
        for (i, text) in strs().enumerate() {
            let text = self.new_str(text)?;
            self.write(data + 4 * i, &text.to_le_bytes())?;
        }
        let list = Type::List(Box::new(Type::Str));
        let at = self.alloc(12, self.kind(&list))?;
        let len = length(count)?;
        self.write(at, &len)?;
        self.write(at + 4, &len)?;
        self.write(at + 8, &self.units.pointer(data).to_le_bytes())?;
        Ok(self.units.pointer(at))
    }

    /// Joins the strs or bytes in `list`. They can share memory, and so be longer
    /// together than all of it.
    fn join(&mut self, separator: i32, list: i32) -> Result<i32> {
        let units = self.units;
        let reader = self.reader();
        let text = |at: usize| -> Result<std::ops::Range<usize>> {
            let len = reader.bytes(at)?.len();
            Ok(at + 4..at + 4 + len)
        };
        let separator = text(units.address(separator))?;
        let list = units.address(list);
        let (count, data) = (reader.u32(list)?, reader.pointer(list + 8)?);
        let mut total = separator.len().saturating_mul(count.saturating_sub(1));
        for i in 0..count {
            total = total.saturating_add(reader.u32(reader.pointer(data + 4 * i)?)?);
        }
        let made = self.alloc(total.saturating_add(4), heap::LEAF)?;
        self.write(made, &length(total)?)?;
        let mut to = made + 4;
        for i in 0..count {
            let item = {
                let reader = self.reader();
                let at = reader.pointer(data + 4 * i)?;
                at + 4..at + 4 + reader.u32(at)?
            };
            let before = if i == 0 { 0..0 } else { separator.clone() };
            for piece in [before, item] {
                let len = piece.len();
                let bytes = self.memory.data_mut(&mut self.store);
                if piece.end > bytes.len() || to + len > made + 4 + total {
                    return Err(Error::msg("the program's value is out of bounds"));
                }
                bytes.copy_within(piece, to);
                to += len;
            }
        }
        Ok(units.pointer(made))
    }

    /// Makes a `Decimal` in the program's memory.
    pub fn new_decimal(&mut self, d: &Decimal) -> Result<i32> {
        let (bytes, length) = d.encode();
        let at = self.alloc(length, heap::LEAF)?;
        self.write(at, &bytes[..length])?;
        Ok(self.units.pointer(at))
    }

    /// Makes a dict in the program's memory, as its `dict_set` would. A key
    /// that's there twice has its last value, as in Python.
    fn new_dict(&mut self, kind: u32, k: &Type, v: &Type, items: &[(Value, Value)]) -> Result<i32> {
        let dict = self.alloc(20, kind)?;
        if items.is_empty() {
            self.write(dict, &[0; 20])?;
            return Ok(self.units.pointer(dict));
        }
        let seed = self.store.as_context().data().seed;
        let capacity = items.len().next_power_of_two().max(8);
        let mask = 2 * capacity - 1;
        // an entry's number + 1, or 0
        let mut index = vec![0_u32; 2 * capacity];
        let mut entries: Vec<(i64, u32, &Value, &Value)> = Vec::new();
        for (key, value) in items {
            let (bits, hash) = match key {
                Value::Str(s) => (0, hash_bytes(seed, s.as_bytes())),
                Value::Bytes(b) => (0, hash_bytes(seed, b)),
                key => {
                    let bits = match self.lower(k, key)? {
                        Val::I64(i) => i,
                        Val::I32(i) => i as u32 as i64,
                        _ => unreachable!("keys are ints, bools, strs or bytes"),
                    };
                    (bits, hash(seed, &bits.to_le_bytes()))
                }
            };
            let mut slot = hash as usize & mask;
            loop {
                match index[slot] as usize {
                    0 => {
                        entries.push((bits, hash, key, value));
                        index[slot] = entries.len() as u32;
                        break;
                    }
                    n if entries[n - 1].2 == key => {
                        entries[n - 1].3 = value;
                        break;
                    }
                    _ => slot = (slot + 1) & mask,
                }
            }
        }
        let data = self.alloc(16 * capacity, heap::LEAF)?;
        for (i, (bits, hash, key, value)) in entries.iter().enumerate() {
            let text = match key {
                Value::Str(s) => Some(s.as_bytes()),
                Value::Bytes(b) => Some(&b[..]),
                _ => None,
            };
            let bits = match text {
                Some(text) => {
                    let key = self.new_bytes(text)?;
                    let kind = hash << heap::KIND_BITS | heap::LEAF;
                    self.write(self.units.address(key) - 4, &kind.to_le_bytes())?;
                    key as u32 as i64
                }
                None => *bits,
            };
            self.write(data + 16 * i, &bits.to_le_bytes())?;
            self.store_at(data + 16 * i + 8, v, value)?;
        }
        let slots = self.alloc(4 * index.len(), heap::LEAF)?;
        let index: Vec<u8> = index.iter().flat_map(|n| n.to_le_bytes()).collect();
        self.write(slots, &index)?;
        let header = [
            entries.len() as i32,
            capacity as i32,
            self.units.pointer(data),
            self.units.pointer(slots),
            mask as i32,
        ];
        let header: Vec<u8> = header.iter().flat_map(|n| n.to_le_bytes()).collect();
        self.write(dict, &header)?;
        Ok(self.units.pointer(dict))
    }

    fn write(&mut self, at: usize, bytes: &[u8]) -> Result<()> {
        Ok(self.memory.write(&mut self.store, at, bytes)?)
    }

    /// Copies `value` into the program's memory, returning it as the
    /// program's `ty` holds it.
    pub fn lower(&mut self, ty: &Type, value: &Value) -> Result<Val> {
        Ok(match (ty, value) {
            (Type::Int, Value::Int(i))
            | (Type::DateTime, Value::DateTime(i))
            | (Type::Date, Value::Date(i))
            | (Type::TimeDelta, Value::TimeDelta(i)) => Val::I64(*i),
            (Type::Float, Value::Float(f)) => Val::F64(f.to_bits()),
            (Type::Float, Value::Int(i)) => Val::F64((*i as f64).to_bits()),
            (Type::Bool, Value::Bool(b)) => Val::I32(*b as i32),
            (Type::Str, Value::Str(s)) => Val::I32(self.new_str(s)?),
            (Type::Bytes, Value::Bytes(b)) => Val::I32(self.new_bytes(b)?),
            (Type::Decimal, Value::Decimal(d)) => Val::I32(self.new_decimal(d)?),
            (Type::List(elem), Value::List(items)) => {
                let size = elem.size() as usize;
                let data = self.alloc(items.len().saturating_mul(size), heap::LEAF)?;
                for (i, item) in items.iter().enumerate() {
                    self.store_at(data + i * size, elem, item)?;
                }
                let at = self.alloc(12, self.kind(ty))?;
                let len = length(items.len())?;
                self.write(at, &len)?;
                self.write(at + 4, &len)?;
                self.write(at + 8, &self.units.pointer(data).to_le_bytes())?;
                Val::I32(self.units.pointer(at))
            }
            (Type::Dict(k, v), Value::Dict(items)) => {
                Val::I32(self.new_dict(self.kind(ty), k, v, items)?)
            }
            (Type::None | Type::Optional(_), Value::None) => Val::I32(0),
            (Type::Optional(t), value) if t.boxed() => {
                let at = self.alloc(8, heap::LEAF)?;
                self.store_at(at, t, value)?;
                Val::I32(self.units.pointer(at))
            }
            (Type::Optional(t), value) => self.lower(t, value)?,
            (Type::Record(r), Value::Record(_, fields)) => {
                let r = self.store.as_context().data().shared.records[r].clone();
                let at = self.alloc(8 * fields.len(), heap::fields(&r))?;
                for (i, ((_, ty), value)) in r.fields.iter().zip(fields).enumerate() {
                    self.store_at(at + 8 * i, ty, value)?;
                }
                Val::I32(self.units.pointer(at))
            }
            (Type::Record(_), Value::Tagged(tag, value)) => {
                let val = self.lower(ty, value)?;
                if let Val::I32(at) = val {
                    let at = self.units.address(at);
                    let mut store = self.store.as_context_mut();
                    store.data_mut().tags.insert(at, tag.clone());
                }
                val
            }
            _ => return Err(Error::msg(format!("expected {ty}, got {value:?}"))),
        })
    }

    /// Writes `value` at `at`, giving its pointer if it's held by one.
    pub fn store_at(&mut self, at: usize, ty: &Type, value: &Value) -> Result<i32> {
        match self.lower(ty, value)? {
            Val::I64(i) => self.write(at, &i.to_le_bytes())?,
            Val::F64(bits) => self.write(at, &bits.to_le_bytes())?,
            Val::I32(b) if *ty == Type::Bool => self.write(at, &[b as u8])?,
            Val::I32(i) => {
                self.write(at, &i.to_le_bytes())?;
                return Ok(i);
            }
            _ => unreachable!("values are i64, f64 or i32"),
        }
        Ok(0)
    }

    /// Reads a `ty` out of the program. What it takes in the host is limited
    /// like the program's memory, since a program's values can share what they
    /// hold.
    pub fn lift(&self, ty: &Type, val: Val) -> Result<Value> {
        self.reader().lift(ty, val)
    }

    /// Reads values from 8-byte slots starting at `at`, limited together.
    pub fn lift_slots<'t>(
        &self,
        at: usize,
        types: impl Iterator<Item = &'t Type>,
    ) -> Result<Vec<Value>> {
        let mut reader = self.reader();
        types
            .enumerate()
            .map(|(i, ty)| reader.lift(ty, reader.load(at + 8 * i, ty)?))
            .collect()
    }

    fn reader(&self) -> Reader<'_> {
        let store = self.store.as_context();
        let state = store.data();
        Reader {
            shared: &state.shared,
            tags: Some(&state.tags),
            budget: state.memory,
            depth: 0,
            data: self.memory.data(store),
        }
    }
}

/// Reads values from a program's memory.
struct Reader<'a> {
    data: &'a [u8],
    shared: &'a Shared,
    tags: Option<&'a HashMap<usize, Tag>>,
    budget: usize,
    depth: usize,
}

impl<'a> Reader<'a> {
    fn read(&self, at: usize, len: usize) -> Result<&[u8]> {
        at.checked_add(len)
            .and_then(|end| self.data.get(at..end))
            .ok_or_else(|| Error::msg("the program's value is out of bounds"))
    }

    fn u32(&self, at: usize) -> Result<usize> {
        let bytes = self.read(at, 4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")) as usize)
    }

    /// The address that a pointer held at `at` is to.
    fn pointer(&self, at: usize) -> Result<usize> {
        Ok(self.shared.units.address(self.u32(at)? as i32))
    }

    fn u64(&self, at: usize) -> Result<u64> {
        let bytes = self.read(at, 8)?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
    }

    fn str(&self, at: usize) -> Result<&str> {
        Ok(std::str::from_utf8(self.bytes(at)?)?)
    }

    /// What a bytes holds, or a str in UTF-8.
    fn bytes(&self, at: usize) -> Result<&[u8]> {
        self.read(at + 4, self.u32(at)?)
    }

    fn decimal(&self, at: usize) -> Result<Decimal> {
        Decimal::decode(self.data.get(at..).unwrap_or_default())
    }

    fn load(&self, at: usize, ty: &Type) -> Result<Val> {
        Ok(match ty.val() {
            ValType::I64 => Val::I64(self.u64(at)? as i64),
            ValType::F64 => Val::F64(self.u64(at)?),
            _ if *ty == Type::Bool => Val::I32(self.read(at, 1)?[0] as i32),
            _ => Val::I32(self.u32(at)? as i32),
        })
    }

    /// A dict's key from its entry.
    fn key(&self, entry: usize, ty: &Type) -> Result<Val> {
        let bits = self.u64(entry)?;
        Ok(match ty.val() {
            ValType::I64 => Val::I64(bits as i64),
            _ => Val::I32(bits as i32),
        })
    }

    /// Runs `f` a level deeper.
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth == DEPTH {
            return Err(Error::msg(format!(
                "the program's value nests over {DEPTH} deep, or contains itself"
            )));
        }
        self.depth += 1;
        let result = f(self);
        self.depth -= 1;
        result
    }

    fn spend(&mut self, bytes: usize) -> Result<()> {
        self.budget = self
            .budget
            .checked_sub(bytes)
            .ok_or_else(|| Error::msg("the program's result is too big"))?;
        Ok(())
    }

    fn lift(&mut self, ty: &Type, val: Val) -> Result<Value> {
        self.spend(size_of::<Value>())?;
        let at = match val {
            Val::I32(at) => self.shared.units.address(at),
            _ => 0,
        };
        Ok(match (ty, val) {
            (Type::Int, Val::I64(i)) => Value::Int(i),
            (Type::DateTime, Val::I64(t)) => Value::DateTime(t),
            (Type::TimeDelta, Val::I64(t)) => Value::TimeDelta(t),
            (Type::Date, Val::I64(days)) => Value::Date(days),
            (Type::Decimal, Val::I32(_)) => Value::Decimal(self.decimal(at)?),
            (Type::Float, Val::F64(bits)) => Value::Float(f64::from_bits(bits)),
            (Type::Bool, Val::I32(b)) => Value::Bool(b != 0),
            (Type::Str, Val::I32(_)) => {
                self.spend(self.u32(at)?)?;
                Value::Str(self.str(at)?.into())
            }
            (Type::Bytes, Val::I32(_)) => {
                self.spend(self.u32(at)?)?;
                Value::Bytes(self.bytes(at)?.into())
            }
            (Type::None, _) | (Type::Optional(_), Val::I32(0)) => Value::None,
            (Type::Optional(t), Val::I32(_)) if t.boxed() => self.lift(t, self.load(at, t)?)?,
            (Type::Optional(t), val) => self.lift(t, val)?,
            (Type::List(elem), Val::I32(_)) => self.nested(|r| {
                let (len, data) = (r.u32(at)?, r.pointer(at + 8)?);
                let mut items = Vec::new();
                for i in 0..len {
                    let item = r.load(data + i * elem.size() as usize, elem)?;
                    items.push(r.lift(elem, item)?);
                }
                Ok(Value::List(items))
            })?,
            (Type::Dict(k, v), Val::I32(_)) => self.nested(|r| {
                let (len, entries) = (r.u32(at)?, r.pointer(at + 8)?);
                let mut items = Vec::new();
                for entry in (0..len).map(|i| entries + i * 16) {
                    let key = r.lift(k, r.key(entry, k)?)?;
                    items.push((key, r.lift(v, r.load(entry + 8, v)?)?));
                }
                Ok(Value::Dict(items))
            })?,
            (Type::Record(name), Val::I32(_)) => self.nested(|r| {
                let mut fields = Vec::new();
                for (i, (_, ty)) in r.record(name)?.fields.iter().enumerate() {
                    fields.push(r.lift(ty, r.load(at + 8 * i, ty)?)?);
                }
                let record = Value::Record(name.clone(), fields);
                Ok(match r.tags.and_then(|tags| tags.get(&at)) {
                    Some(tag) => Value::Tagged(tag.clone(), Box::new(record)),
                    None => record,
                })
            })?,
            (Type::Template, Val::I32(_)) => self.nested(|r| {
                let shape = r.shape(at)?;
                r.spend(
                    shape
                        .strings
                        .iter()
                        .map(|s| s.len() + size_of::<String>())
                        .sum(),
                )?;
                let mut interpolations = Vec::new();
                for (i, hole) in shape.holes.iter().enumerate() {
                    r.spend(size_of::<Interpolation>())?;
                    r.spend(hole.expression.len() + hole.format_spec.len())?;
                    interpolations.push(Interpolation {
                        value: r.lift(&hole.ty, r.load(at + 8 * (i + 1), &hole.ty)?)?,
                        expression: hole.expression.clone(),
                        conversion: hole.conversion.chars().next(),
                        format_spec: hole.format_spec.clone(),
                    });
                }
                Ok(Value::Template(Template {
                    strings: shape.strings.clone(),
                    interpolations,
                }))
            })?,
            _ => return Err(Error::msg(format!("expected the program to return {ty}"))),
        })
    }

    /// What the template at `at` is, apart from its values.
    fn shape(&self, at: usize) -> Result<&'a Shape> {
        let shape = self.shared.templates.get(self.u32(at)?);
        shape.ok_or_else(|| Error::msg("the program's template is unknown"))
    }

    fn record(&self, name: &str) -> Result<Arc<Record>> {
        let record = self.shared.records.get(name).cloned();
        record.ok_or_else(|| Error::msg(format!("unknown record `{name}`")))
    }

    /// Writes a value as Python's `repr` does. `active` holds the containers
    /// around it, as one inside itself is written `...`.
    fn repr(
        &mut self,
        ty: &Type,
        val: Val,
        out: &mut String,
        active: &mut Vec<usize>,
    ) -> Result<()> {
        let at = match val {
            Val::I32(at) => self.shared.units.address(at),
            _ => 0,
        };
        match (ty, val) {
            (Type::Int, Val::I64(i)) => out.push_str(&i.to_string()),
            (Type::DateTime, Val::I64(t)) => out.push_str(&crate::time::datetime_repr(t)),
            (Type::TimeDelta, Val::I64(t)) => out.push_str(&crate::time::timedelta_repr(t)),
            (Type::Date, Val::I64(days)) => out.push_str(&crate::time::date_repr(days)),
            (Type::Decimal, Val::I32(_)) => {
                out.push_str(&format!("Decimal('{}')", self.decimal(at)?));
            }
            (Type::Float, Val::F64(bits)) => out.push_str(&float_repr(f64::from_bits(bits))),
            (Type::Bool, Val::I32(b)) => out.push_str(if b != 0 { "True" } else { "False" }),
            (Type::Str, Val::I32(_)) => str_repr(self.str(at)?, out, REPR_BYTES),
            (Type::Bytes, Val::I32(_)) => bytes_repr(self.bytes(at)?, out, REPR_BYTES),
            (Type::None, _) | (Type::Optional(_), Val::I32(0)) => out.push_str("None"),
            (Type::Optional(t), Val::I32(_)) if t.boxed() => {
                self.repr(t, self.load(at, t)?, out, active)?;
            }
            (Type::Optional(t), val) => self.repr(t, val, out, active)?,
            (Type::List(_) | Type::Dict(..) | Type::Record(_) | Type::Template, Val::I32(_)) => {
                let (open, close) = match ty {
                    Type::List(_) => ("[", "]"),
                    Type::Dict(..) => ("{", "}"),
                    Type::Record(name) if !active.contains(&at) => {
                        out.push_str(bare(name));
                        ("(", ")")
                    }
                    Type::Template => ("Template(", ")"),
                    _ => ("", ""),
                };
                out.push_str(open);
                if active.contains(&at) {
                    out.push_str("...");
                } else {
                    active.push(at);
                    self.nested(|r| r.items(ty, at, out, active))?;
                    active.pop();
                }
                out.push_str(close);
            }
            _ => return Err(Error::msg(format!("expected a {ty}"))),
        }
        if out.len() > REPR_BYTES {
            return Err(ReprTooLong.into());
        }
        Ok(())
    }

    /// Writes what a container holds, between its brackets.
    fn items(
        &mut self,
        ty: &Type,
        at: usize,
        out: &mut String,
        active: &mut Vec<usize>,
    ) -> Result<()> {
        let comma = |i: usize, out: &mut String| {
            if i > 0 {
                out.push_str(", ");
            }
        };
        match ty {
            Type::List(elem) => {
                let (len, data) = (self.u32(at)?, self.pointer(at + 8)?);
                for i in 0..len {
                    comma(i, out);
                    let item = self.load(data + i * elem.size() as usize, elem)?;
                    self.repr(elem, item, out, active)?;
                }
            }
            Type::Dict(k, v) => {
                let (len, entries) = (self.u32(at)?, self.pointer(at + 8)?);
                for i in 0..len {
                    comma(i, out);
                    let entry = entries + i * 16;
                    self.repr(k, self.key(entry, k)?, out, active)?;
                    out.push_str(": ");
                    self.repr(v, self.load(entry + 8, v)?, out, active)?;
                }
            }
            Type::Record(name) => {
                for (i, (field, ty)) in self.record(name)?.fields.iter().enumerate() {
                    comma(i, out);
                    out.push_str(field);
                    out.push('=');
                    self.repr(ty, self.load(at + 8 * i, ty)?, out, active)?;
                }
            }
            Type::Template => {
                let shape = self.shape(at)?;
                out.push_str("strings=(");
                for (i, s) in shape.strings.iter().enumerate() {
                    comma(i, out);
                    str_repr(s, out, REPR_BYTES);
                }
                // as Python writes a tuple of one
                let end = |len: usize| if len == 1 { ",)" } else { ")" };
                out.push_str(end(shape.strings.len()));
                out.push_str(", interpolations=(");
                for (i, hole) in shape.holes.iter().enumerate() {
                    comma(i, out);
                    out.push_str("Interpolation(");
                    let value = self.load(at + 8 * (i + 1), &hole.ty)?;
                    self.repr(&hole.ty, value, out, active)?;
                    out.push_str(", ");
                    str_repr(&hole.expression, out, REPR_BYTES);
                    out.push_str(", ");
                    match &hole.conversion[..] {
                        "" => out.push_str("None"),
                        c => str_repr(c, out, REPR_BYTES),
                    }
                    out.push_str(", ");
                    str_repr(&hole.format_spec, out, REPR_BYTES);
                    out.push(')');
                }
                out.push_str(end(shape.holes.len()));
            }
            _ => {}
        }
        Ok(())
    }
}

/// The longest a value's `repr` can be, as it's made in the host's memory and
/// the timeout can't interrupt that.
const REPR_BYTES: usize = 16 << 20;

/// The `repr` of the value of type `ty` that a program holds as `bits`.
pub(crate) fn repr(data: &[u8], shared: &Shared, ty: &str, bits: i64) -> Result<String> {
    let ty = parse_type(ty, &|n| shared.records.contains_key(n)).map_err(Error::msg)?;
    let val = match ty.val() {
        ValType::I64 => Val::I64(bits),
        ValType::F64 => Val::F64(bits as u64),
        _ => Val::I32(bits as i32),
    };
    let mut reader = Reader {
        data,
        shared,
        tags: None,
        budget: 0,
        depth: 0,
    };
    let mut out = String::new();
    reader.repr(&ty, val, &mut out, &mut Vec::new())?;
    Ok(out)
}

pub(crate) fn add_to_linker(linker: &mut Linker<State>) -> Result<()> {
    linker.func_wrap(
        "torva",
        "format_float",
        |mut caller: Caller<'_, State>, x: f64, at: i32| -> Result<i32> {
            let text = float_repr(x);
            let memory = heap::handles(caller.data())?.memory;
            memory.write(&mut caller, at as u32 as usize, text.as_bytes())?;
            Ok(text.len() as i32)
        },
    )?;
    // split(text, separator) -> list[str]: at whitespace if the separator is 0,
    // giving 0 if it's empty
    linker.func_wrap(
        "torva",
        "split",
        |mut caller: Caller<'_, State>, text: i32, separator: i32| -> Result<i32> {
            let memory = memory(&caller)?;
            let text = read_str(&memory, &caller, text)?.to_string();
            let separator = match separator {
                0 => None,
                at => Some(read_str(&memory, &caller, at)?.to_string()),
            };
            if separator.as_deref() == Some("") {
                return Ok(0);
            }
            Guest::of_caller(&mut caller)?.new_strs(|| split(&text, separator.as_deref()))
        },
    )?;
    linker.func_wrap(
        "torva",
        "join",
        |mut caller: Caller<'_, State>, separator: i32, list: i32| -> Result<i32> {
            Guest::of_caller(&mut caller)?.join(separator, list)
        },
    )?;
    // bytes(op, value, to) -> what it makes, or 0 with an error's message at `to`
    linker.func_wrap(
        "torva",
        "bytes",
        |mut caller: Caller<'_, State>, op: i32, value: i32, to: i32| -> Result<i32> {
            let mut guest = Guest::of_caller(&mut caller)?;
            match guest.bytes(op, value)? {
                Ok(made) => Ok(made),
                Err(message) => {
                    let message = guest.new_str(&message)?;
                    guest.write(to as u32 as usize, &message.to_le_bytes())?;
                    Ok(0)
                }
            }
        },
    )?;
    Ok(())
}
