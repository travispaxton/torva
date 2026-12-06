//! Each fiber's private heap of lists, maps and records, collected by mark and
//! sweep. Objects are reached by index and never move, so registers holding
//! `Value::Ref` stay valid. The fiber's registers and caught exception are roots.

use std::collections::{HashMap, hash_map::Entry};
use std::hash::{BuildHasherDefault, Hasher};
use std::mem;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::program::RecordDef;
use crate::value::{RecordValue, Str, Value};

pub enum Object {
    List(Vec<Value>),
    Map(IndexMap<Key, Value>),
    Record(u32, Box<[Value]>),
}

/// A map key: only values with a stable equality can be keys.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Key {
    Bool(bool),
    Int(i64),
    Str(Str),
}

impl Key {
    pub fn from_value(value: &Value) -> Option<Key> {
        match value {
            Value::Bool(b) => Some(Key::Bool(*b)),
            Value::Int(i) => Some(Key::Int(*i)),
            Value::Str(s) => Some(Key::Str(s.clone())),
            _ => None,
        }
    }

    pub fn value(&self) -> Value {
        match self {
            Key::Bool(b) => Value::Bool(*b),
            Key::Int(i) => Value::Int(*i),
            Key::Str(s) => Value::Str(s.clone()),
        }
    }
}

/// Bytes an object is charged against the memory limit: an estimate of its
/// header plus its entries.
pub fn size(object: &Object) -> usize {
    const HEADER: usize = 32;
    const SLOT: usize = 16;
    const ENTRY: usize = 40;
    HEADER
        + match object {
            Object::List(items) => items.len() * SLOT,
            Object::Map(entries) => entries.len() * ENTRY,
            Object::Record(_, fields) => fields.len() * SLOT,
        }
}

/// Copies nested deeper than this are refused rather than risk the stack.
const MAX_DEPTH: usize = 1_000;

/// The heap size below which no collection runs.
const FIRST_COLLECTION: usize = 256 * 1024;

pub struct Heap {
    slots: Vec<Option<Object>>,
    free: Vec<u32>,
    marks: Vec<bool>,
    /// Bytes of live and not yet collected objects, and of the strings in
    /// `strings`.
    pub bytes: usize,
    next_collection: usize,
    /// Whether to count strings: only under a memory limit.
    pub counts_strings: bool,
    /// One charge per string allocation reachable from this fiber.
    strings: Option<Strings>,
    /// Bytes of strings whose entries a newer string at the same address
    /// took over, released at the next collection.
    replaced: usize,
}

/// Tracked strings by address.
type Strings = HashMap<usize, TrackedString, BuildHasherDefault<AddressHasher>>;

/// Hashes an address: a keyed hash would cost more than the rest of
/// creating a short string, and addresses come from the allocator.
#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_usize(&mut self, address: usize) {
        self.write_u64(address as u64);
    }

    fn write_u64(&mut self, n: u64) {
        let mixed = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 32);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

struct TrackedString {
    bytes: usize,
    marked: bool,
}

impl Default for Heap {
    fn default() -> Heap {
        Heap {
            slots: Vec::new(),
            free: Vec::new(),
            marks: Vec::new(),
            bytes: 0,
            next_collection: FIRST_COLLECTION,
            counts_strings: false,
            strings: None,
            replaced: 0,
        }
    }
}

impl Heap {
    /// Adds `object`, returning its reference and size.
    pub fn alloc(&mut self, object: Object) -> (Value, usize) {
        let size = size(&object);
        self.bytes += size;
        let handle = match self.free.pop() {
            Some(handle) => {
                self.slots[handle as usize] = Some(object);
                handle
            }
            None => {
                self.slots.push(Some(object));
                (self.slots.len() - 1) as u32
            }
        };
        (Value::Ref(handle), size)
    }

    /// Counts string `s` until a collection finds this fiber no longer
    /// holds it, returning the bytes added.
    pub fn string(&mut self, s: &Str) -> usize {
        if !self.counts_strings || s.is_empty() {
            return 0;
        }
        let strings = self.strings.get_or_insert_with(Strings::default);
        let bytes = s.len();
        let string = TrackedString {
            bytes,
            marked: false,
        };
        match strings.entry(Arc::as_ptr(s).addr()) {
            Entry::Vacant(entry) => {
                entry.insert(string);
            }
            // The same string again, or a freed one's address reused by one
            // that costs the same: the charge already in place stands.
            Entry::Occupied(entry) if entry.get().bytes == bytes => return 0,
            // A freed string's address reused: its charge goes at the next
            // collection.
            Entry::Occupied(mut entry) => self.replaced += entry.insert(string).bytes,
        }
        self.bytes += bytes;
        bytes
    }

    pub fn get(&self, handle: u32) -> Option<&Object> {
        self.slots.get(handle as usize)?.as_ref()
    }

    /// Changes object `handle` with `change`, returning how much it grew in
    /// bytes (negative if it shrank) along with `change`'s result.
    pub fn change<T>(
        &mut self,
        handle: u32,
        change: impl FnOnce(&mut Object) -> T,
    ) -> Option<(isize, T)> {
        let object = self.slots.get_mut(handle as usize)?.as_mut()?;
        let before = size(object);
        let result = change(object);
        let grown = size(object) as isize - before as isize;
        self.bytes = self
            .bytes
            .checked_add_signed(grown)
            .expect("heap sizes stay in range");
        Some((grown, result))
    }

    /// Whether the heap has grown enough since the last collection to collect again.
    pub fn due(&self) -> bool {
        self.bytes >= self.next_collection
    }

    /// Frees objects and string charges unreachable from the fiber's roots.
    pub fn collect(&mut self, registers: &[Value], caught: Option<&Value>) -> usize {
        self.marks.clear();
        self.marks.resize(self.slots.len(), false);
        let roots = registers.iter().chain(caught);
        let mut pending: Vec<u32> = roots.clone().filter_map(reference).collect();
        while let Some(handle) = pending.pop() {
            let marked = &mut self.marks[handle as usize];
            if *marked {
                continue;
            }
            *marked = true;
            match &self.slots[handle as usize] {
                Some(Object::List(items)) => pending.extend(items.iter().filter_map(reference)),
                Some(Object::Record(_, fields)) => {
                    pending.extend(fields.iter().filter_map(reference));
                }
                Some(Object::Map(entries)) => {
                    pending.extend(entries.values().filter_map(reference))
                }
                None => {}
            }
        }
        let mut freed = mem::take(&mut self.replaced);
        for (handle, slot) in self.slots.iter_mut().enumerate() {
            if !self.marks[handle]
                && let Some(object) = slot.take()
            {
                freed += size(&object);
                self.free.push(handle as u32);
            }
        }
        if let Some(strings) = &mut self.strings
            && !strings.is_empty()
        {
            Self::mark_strings(strings, &self.slots, roots);
            strings.retain(|_, string| {
                if mem::take(&mut string.marked) {
                    return true;
                }
                freed += string.bytes;
                false
            });
        }
        self.bytes -= freed;
        self.next_collection = (self.bytes * 2).max(FIRST_COLLECTION);
        freed
    }

    /// Marks strings in the roots and in objects that survived the sweep.
    fn mark_strings<'a>(
        strings: &mut Strings,
        slots: &[Option<Object>],
        roots: impl Iterator<Item = &'a Value>,
    ) {
        let mut mark = |s: &Str| {
            if let Some(string) = strings.get_mut(&Arc::as_ptr(s).addr()) {
                string.marked = true;
            }
        };
        roots.filter_map(string_value).for_each(&mut mark);
        for object in slots.iter().flatten() {
            match object {
                Object::List(items) => items.iter().filter_map(string_value).for_each(&mut mark),
                Object::Record(_, fields) => {
                    fields.iter().filter_map(string_value).for_each(&mut mark);
                }
                Object::Map(entries) => {
                    for (key, value) in entries {
                        if let Key::Str(s) = key {
                            mark(s);
                        }
                        if let Value::Str(s) = value {
                            mark(s);
                        }
                    }
                }
            }
        }
    }

    /// A standalone copy of `value` that can leave this fiber, of at most
    /// `room` bytes as `standalone_size` counts them. An object reached twice
    /// is copied twice, so the copy can be far larger than the heap.
    pub fn export(
        &self,
        value: &Value,
        records: &[RecordDef],
        room: Option<usize>,
    ) -> Result<Value, Unexportable> {
        let mut copy = Copy {
            path: Vec::new(),
            room: room.unwrap_or(usize::MAX),
            spent: 0,
        };
        self.export_at(value, records, &mut copy)
    }

    fn export_at(
        &self,
        value: &Value,
        records: &[RecordDef],
        copy: &mut Copy,
    ) -> Result<Value, Unexportable> {
        let Value::Ref(handle) = *value else {
            copy.spend(standalone_size(value))?;
            return Ok(value.clone());
        };
        copy.spend(HEADER)?;
        let path = &mut copy.path;
        if path.contains(&handle) {
            return Err(Unexportable::Invalid(
                "cannot copy data that contains itself".into(),
            ));
        }
        if path.len() == MAX_DEPTH {
            return Err(Unexportable::Invalid(format!(
                "cannot copy data nested more than {MAX_DEPTH} deep"
            )));
        }
        path.push(handle);
        let object = self
            .get(handle)
            .ok_or_else(|| Unexportable::Invalid("dangling heap reference".into()))?;
        let path = copy;
        let copy = match object {
            Object::List(items) => Value::List(Arc::new(
                items
                    .iter()
                    .map(|item| self.export_at(item, records, path))
                    .collect::<Result<_, _>>()?,
            )),
            Object::Map(entries) => Value::Map(Arc::new(
                entries
                    .iter()
                    .map(|(key, value)| {
                        let key = key.value();
                        path.spend(8 + standalone_size(&key))?;
                        Ok((key, self.export_at(value, records, path)?))
                    })
                    .collect::<Result<_, Unexportable>>()?,
            )),
            Object::Record(record, fields) => {
                let def = &records[*record as usize];
                Value::Record(Arc::new(RecordValue {
                    name: def.name.clone(),
                    fields: def
                        .fields
                        .iter()
                        .zip(fields.iter())
                        .map(|((name, _), value)| {
                            Ok((name.clone(), self.export_at(value, records, path)?))
                        })
                        .collect::<Result<_, Unexportable>>()?,
                }))
            }
        };
        path.path.pop();
        Ok(copy)
    }

    /// Copies standalone `value` into this heap, returning the value to store
    /// and the bytes allocated. `record` finds a record type by name.
    pub fn import(
        &mut self,
        value: &Value,
        record: &dyn Fn(&str) -> Option<u32>,
    ) -> Result<(Value, usize), String> {
        let mut bytes = 0;
        let value = self.import_at(value, record, 0, &mut bytes)?;
        Ok((value, bytes))
    }

    fn import_at(
        &mut self,
        value: &Value,
        record: &dyn Fn(&str) -> Option<u32>,
        depth: usize,
        bytes: &mut usize,
    ) -> Result<Value, String> {
        if depth == MAX_DEPTH {
            return Err(format!(
                "cannot copy data nested more than {MAX_DEPTH} deep"
            ));
        }
        let object = match value {
            Value::List(items) => Object::List(
                items
                    .iter()
                    .map(|item| self.import_at(item, record, depth + 1, bytes))
                    .collect::<Result<_, _>>()?,
            ),
            Value::Map(entries) => Object::Map(
                entries
                    .iter()
                    .map(|(key, value)| {
                        let key = Key::from_value(key)
                            .ok_or_else(|| format!("a {} cannot be a map key", key.type_name()))?;
                        if let Key::Str(s) = &key {
                            *bytes += self.string(s);
                        }
                        Ok((key, self.import_at(value, record, depth + 1, bytes)?))
                    })
                    .collect::<Result<_, String>>()?,
            ),
            Value::Record(value) => {
                let index =
                    record(&value.name).ok_or_else(|| format!("no record {}", value.name))?;
                Object::Record(
                    index,
                    value
                        .fields
                        .iter()
                        .map(|(_, field)| self.import_at(field, record, depth + 1, bytes))
                        .collect::<Result<_, _>>()?,
                )
            }
            Value::Ref(_) => return Err("a heap reference cannot be copied in".into()),
            Value::Str(s) => {
                *bytes += self.string(s);
                return Ok(value.clone());
            }
            _ => return Ok(value.clone()),
        };
        let (value, size) = self.alloc(object);
        *bytes += size;
        Ok(value)
    }
}

/// Why a value couldn't be copied out of its fiber.
pub enum Unexportable {
    /// It contains itself, is nested too deeply, or is broken.
    Invalid(String),
    /// The copy would be larger than the room it was given: it had reached
    /// this many bytes, more than the room, when it stopped.
    TooLarge(usize),
}

/// An export in progress: the objects being copied, outermost first, the
/// bytes it may take, and the bytes it has.
struct Copy {
    path: Vec<u32>,
    room: usize,
    spent: usize,
}

impl Copy {
    fn spend(&mut self, bytes: usize) -> Result<(), Unexportable> {
        self.spent = self.spent.saturating_add(bytes);
        if self.spent > self.room {
            return Err(Unexportable::TooLarge(self.spent));
        }
        Ok(())
    }
}

const HEADER: usize = 32;
const SLOT: usize = 16;

/// Bytes a standalone value is charged while a task's result waits to be
/// taken, estimated like the heap objects it was copied from.
pub fn standalone_size(value: &Value) -> usize {
    match value {
        Value::Str(s) => SLOT + s.len(),
        Value::List(items) => HEADER + items.iter().map(standalone_size).sum::<usize>(),
        Value::Map(entries) => {
            HEADER
                + entries
                    .iter()
                    .map(|(k, v)| 8 + standalone_size(k) + standalone_size(v))
                    .sum::<usize>()
        }
        Value::Record(record) => {
            HEADER
                + record
                    .fields
                    .iter()
                    .map(|(_, v)| standalone_size(v))
                    .sum::<usize>()
        }
        _ => SLOT,
    }
}

fn reference(value: &Value) -> Option<u32> {
    match value {
        Value::Ref(handle) => Some(*handle),
        _ => None,
    }
}

fn string_value(value: &Value) -> Option<&Str> {
    match value {
        Value::Str(s) => Some(s),
        _ => None,
    }
}
