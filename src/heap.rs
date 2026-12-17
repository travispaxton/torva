//! The part of a program's allocator that's in the host: room to allocate in,
//! blocks of 512 bytes and up, and the garbage collector.
//!
//! A program's heap is blocks one after another, each with an 8-byte header:
//! its size in units of 8 bytes (u32) and then its kind (u32). Pointers are to
//! what follows the header. The program allocates from the region between its
//! `__heap` and `__end`, and asks for another when that's full.
//!
//! Collecting marks what the program's roots lead to and frees the rest.
//! Nothing moves. The program calls for it, between statements, once `__due`
//! is set, with its roots on a stack in its memory. They needn't all be
//! pointers, so each is checked to be one, and so is all that the collector
//! reads, as a module may come from anywhere.

use std::collections::{BTreeMap, BTreeSet};

use wasmtime::{
    AsContext, AsContextMut, Caller, Error, Extern, Global, Linker, Memory, Result, Trap, Val,
};

use crate::compile::{BLOCKS, JOINED, STACK, Type};
use crate::compile::{Record, Records};
use crate::value::{OutOfMemory, Units};
use crate::{Limits, State};

pub(crate) const HEADER: usize = 8;

/// How much a WebAssembly memory grows by at a time.
const PAGE: usize = 64 << 10;

/// The most freed memory that a region takes, unless more is needed.
const REGION: usize = 64 << 10;

/// The least that a program uses, after a collection, before the next.
const BETWEEN: usize = 32 << 20;

// The kinds of block, in the low bits of one, with what's a pointer in it above
// them.
const FREE: u32 = 0;
/// No pointers: strs, the memory of lists and dicts, boxed ints and the like.
/// Above it, a str has its hash as a dict's key, once that's known, or 0.
pub(crate) const LEAF: u32 = 1;
/// A bit for whether the elements are pointers.
const LIST: u32 = 2;
/// A bit for whether the keys are pointers, then one for the values.
const DICT: u32 = 3;
/// Values of 8 bytes, and a bit for each that's a pointer. The last bit is for
/// all those past it too, some of which may not be.
const SLOTS: u32 = 4;
pub(crate) const KIND_BITS: u32 = 3;
const LAST_SLOT: u32 = 31 - KIND_BITS;
/// Slots which may each be a pointer or not.
pub(crate) const ANY_SLOTS: u32 = SLOTS | !0 << KIND_BITS;

fn flag(on: bool, bit: u32) -> u32 {
    (on as u32) << (KIND_BITS + bit)
}

pub(crate) fn slots<'t>(types: impl Iterator<Item = &'t Type>) -> u32 {
    types.enumerate().fold(SLOTS, |kind, (i, ty)| {
        kind | flag(ty.is_pointer(), LAST_SLOT.min(i as u32))
    })
}

/// The kind of block that a pointer of type `ty` is to.
pub(crate) fn kind(ty: &Type, records: &Records) -> u32 {
    match ty {
        Type::List(elem) => LIST | flag(elem.is_pointer(), 0),
        Type::Dict(k, v) => DICT | flag(k.is_pointer(), 0) | flag(v.is_pointer(), 1),
        Type::Record(name) => records.get(name).map_or(ANY_SLOTS, |r| fields(r)),
        Type::Optional(t) if !t.boxed() => kind(t, records),
        Type::Template => ANY_SLOTS,
        _ => LEAF,
    }
}

pub(crate) fn fields(record: &Record) -> u32 {
    slots(record.fields.iter().map(|(_, ty)| ty))
}

/// What a module exports for the host to use its memory.
#[derive(Clone, Copy)]
pub(crate) struct Handles {
    pub memory: Memory,
    heap: Global,
    end: Global,
    /// Which lists of freed blocks aren't empty.
    freed: Global,
    /// Whether to collect garbage.
    due: Global,
}

impl Handles {
    pub fn new(mut export: impl FnMut(&str) -> Option<Extern>) -> Result<Self> {
        let missing = |name| Error::msg(format!("the module doesn't export `{name}`"));
        let memory = export("memory").and_then(Extern::into_memory);
        let memory = memory.ok_or_else(|| missing("memory"))?;
        let mut global = |name| {
            let global = export(name).and_then(Extern::into_global);
            global.ok_or_else(|| missing(name))
        };
        Ok(Handles {
            memory,
            heap: global("__heap")?,
            end: global("__end")?,
            freed: global("__freed")?,
            due: global("__due")?,
        })
    }
}

/// What the host knows of a call's memory.
#[derive(Default)]
pub(crate) struct Space {
    /// Where the heap starts.
    start: usize,
    /// The free blocks of `JOINED` bytes and up, none next to another, by
    /// address and by size. The program has lists of the smaller ones.
    by_address: BTreeMap<usize, usize>,
    by_size: BTreeSet<(usize, usize)>,
    /// The bytes that aren't free, or so few as not to matter.
    used: usize,
    /// How many are for it to be time to collect.
    due: usize,
    /// The most there may be.
    limit: usize,
}

impl Space {
    pub fn new(limits: &Limits) -> Self {
        Space {
            limit: limits.memory,
            due: BETWEEN.min(limits.memory / 2),
            ..Space::default()
        }
    }

    fn remove(&mut self, at: usize) -> Option<usize> {
        let size = self.by_address.remove(&at)?;
        self.by_size.remove(&(size, at));
        Some(size)
    }

    /// The free block that ends at `end`, if it's a big one.
    fn before(&self, end: usize) -> Option<(usize, usize)> {
        let (at, size) = self.by_address.range(..end).next_back()?;
        (at + size == end).then_some((*at, *size))
    }

    /// Adds a big free block, joining it with those beside it.
    fn add(&mut self, mut at: usize, mut size: usize) -> (usize, usize) {
        if let Some(after) = self.remove(at + size) {
            size += after;
        }
        if let Some((before, more)) = self.before(at) {
            self.remove(before);
            (at, size) = (before, size + more);
        }
        self.by_address.insert(at, size);
        self.by_size.insert((size, at));
        (at, size)
    }
}

fn get_u32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..)?.first_chunk()?;
    Some(u32::from_le_bytes(*bytes))
}

fn put(data: &mut [u8], at: usize, bytes: &[u8]) -> Result<()> {
    let to = at
        .checked_add(bytes.len())
        .and_then(|end| data.get_mut(at..end));
    to.ok_or_else(damaged)?.copy_from_slice(bytes);
    Ok(())
}

pub(crate) fn header(size: usize, kind: u32) -> [u8; 8] {
    ((size / HEADER) as u64 | (kind as u64) << 32).to_le_bytes()
}

/// A block's size and kind. There's always a next one, or the end.
fn block(data: &[u8], at: usize) -> Result<(usize, u32)> {
    let size = get_u32(data, at).ok_or_else(damaged)? as usize * HEADER;
    let kind = get_u32(data, at + 4).ok_or_else(damaged)?;
    if size == 0 || at + size > data.len() {
        return Err(damaged());
    }
    Ok((size, kind))
}

fn damaged() -> Error {
    Error::msg("the program's memory is damaged")
}

/// Where the program's list of free blocks of `size` bytes starts.
fn list(size: usize) -> usize {
    BLOCKS as usize + size / 2
}

/// The program's memory while the host changes it.
struct Heap<'a> {
    data: &'a mut [u8],
    state: &'a mut State,
    units: Units,
    heap: usize,
    end: usize,
    freed: u64,
}

impl<'a> Heap<'a> {
    fn open(store: &'a mut impl AsContextMut<Data = State>, handles: &Handles) -> Result<Self> {
        let mut get = |global: &Global| match global.get(&mut *store) {
            Val::I64(i) => Ok(i as u64),
            _ => Err(damaged()),
        };
        let (heap, end) = (get(&handles.heap)? as usize, get(&handles.end)? as usize);
        let freed = get(&handles.freed)?;
        let (data, state) = handles.memory.data_and_store_mut(store.as_context_mut());
        if heap > end || end > data.len() || !heap.is_multiple_of(8) || !end.is_multiple_of(8) {
            return Err(damaged());
        }
        Ok(Heap {
            units: state.shared.units,
            data,
            state,
            heap,
            end,
            freed,
        })
    }

    /// What the program's globals are to be.
    fn close(self) -> Globals {
        Globals {
            heap: self.heap,
            end: self.end,
            freed: self.freed,
            due: self.state.space.used > self.state.space.due,
        }
    }

    /// Frees `size` bytes, as the program's `release` does.
    fn release(&mut self, at: usize, size: usize) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        if size >= JOINED as usize {
            let (at, size) = self.state.space.add(at, size);
            return put(self.data, at, &header(size, FREE));
        }
        put(self.data, at, &header(size, FREE))?;
        if size >= 16 {
            let next = get_u32(self.data, list(size)).ok_or_else(damaged)?;
            put(self.data, at + HEADER, &next.to_le_bytes())?;
            let at = self.units.pointer(at);
            put(self.data, list(size), &at.to_le_bytes())?;
            self.freed |= 1 << (size / 8);
        }
        Ok(())
    }

    /// Frees what's left of the region.
    fn leave(&mut self) -> Result<()> {
        let left = self.end - self.heap;
        self.state.space.used = self.state.space.used.saturating_sub(left);
        self.release(self.heap, left)?;
        (self.heap, self.end) = (self.data.len(), self.data.len());
        Ok(())
    }

    /// Takes a whole free block of at least `size` bytes from the big ones, and
    /// that's enough for a region if there is one.
    fn take(&mut self, size: usize) -> Option<(usize, usize)> {
        let space = &mut self.state.space;
        let enough = space.by_size.range((size.max(REGION), 0)..).next();
        let biggest = enough.or(space.by_size.last()).copied();
        let (size, at) = biggest.filter(|(has, _)| *has >= size)?;
        space.remove(at);
        Some((at, size))
    }

    /// Takes `size` bytes from the program's lists of free blocks.
    fn take_small(&mut self, size: usize) -> Result<Option<usize>> {
        if size >= JOINED as usize {
            return Ok(None);
        }
        let lists = self.freed >> (size / 8);
        if lists == 0 {
            return Ok(None);
        }
        let has = size + 8 * lists.trailing_zeros() as usize;
        let pointer = get_u32(self.data, list(has)).ok_or_else(damaged)?;
        let at = self.units.address(pointer as i32);
        let next = get_u32(self.data, at + HEADER).ok_or_else(damaged)?;
        put(self.data, list(has), &next.to_le_bytes())?;
        if next == 0 {
            self.freed &= !(1 << (has / 8));
        }
        self.release(at + size, has - size)?;
        Ok(Some(at))
    }

    /// Frees what a program no longer reaches from the roots in `stack`.
    fn collect(&mut self, stack: std::ops::Range<usize>) -> Result<()> {
        self.leave()?;
        let start = self.state.space.start;
        let late = |n: usize, state: &State| -> Result<()> {
            if n.is_multiple_of(1 << 16) && (state.left)().is_zero() {
                return Err(Trap::Interrupt.into());
            }
            Ok(())
        };

        // a bit for what each block's pointer would be, until it's reached
        let mut blocks = vec![0_u64; self.data.len() / (HEADER * 64) + 1];
        let bit = |address: usize| {
            let i = address / HEADER;
            (i / 64, 1_u64 << (i % 64))
        };
        let (mut at, mut n) = (start, 1);
        while at < self.data.len() {
            let (size, kind) = block(self.data, at)?;
            if kind != FREE {
                let (word, bit) = bit(at + HEADER);
                blocks[word] |= bit;
            }
            at += size;
            late(n, self.state)?;
            n += 1;
        }

        let (data, units) = (&*self.data, self.units);
        let mut reached: Vec<usize> = Vec::new();
        let mut visit = |at: usize, reached: &mut Vec<usize>| {
            let Some(pointer) = get_u32(data, at) else {
                return;
            };
            let address = units.address(pointer as i32);
            let (word, bit) = bit(address);
            if address.is_multiple_of(HEADER)
                && let Some(word) = blocks.get_mut(word)
                && *word & bit != 0
            {
                *word &= !bit;
                // it leads nowhere, and a list can have very many
                let kind = get_u32(data, address - 4).unwrap_or(LEAF);
                if kind & ((1 << KIND_BITS) - 1) != LEAF {
                    reached.push(address);
                }
            }
        };
        for at in stack.step_by(4) {
            visit(at, &mut reached);
        }
        let mut n = 1;
        while let Some(address) = reached.pop() {
            let (size, kind) = block(data, address - HEADER)?;
            let is = |bit: u32| kind >> (KIND_BITS + bit) & 1 != 0;
            let u32_at = |at| get_u32(data, at).ok_or_else(damaged);
            match kind & ((1 << KIND_BITS) - 1) {
                LIST => {
                    visit(address + 8, &mut reached);
                    if is(0) {
                        let items = units.address(u32_at(address + 8)? as i32);
                        for i in 0..u32_at(address)? as usize {
                            visit(items + 4 * i, &mut reached);
                            late(n, self.state)?;
                            n += 1;
                        }
                    }
                }
                DICT => {
                    visit(address + 8, &mut reached);
                    visit(address + 12, &mut reached);
                    if is(0) || is(1) {
                        let entries = units.address(u32_at(address + 8)? as i32);
                        for i in 0..u32_at(address)? as usize {
                            if is(0) {
                                visit(entries + 16 * i, &mut reached);
                            }
                            if is(1) {
                                visit(entries + 16 * i + 8, &mut reached);
                            }
                            late(n, self.state)?;
                            n += 1;
                        }
                    }
                }
                SLOTS => {
                    for i in 0..size / 8 - 1 {
                        if is(LAST_SLOT.min(i as u32)) {
                            visit(address + 8 * i, &mut reached);
                        }
                    }
                }
                _ => {}
            }
            late(n, self.state)?;
            n += 1;
        }

        let kept = |address: usize| {
            let (word, bit) = bit(address);
            blocks.get(word).is_some_and(|word| word & bit == 0)
        };
        self.state.tags.retain(|address, _| kept(*address));
        self.state
            .raised
            .retain(|pointer| kept(units.address(pointer)));

        self.state.space.by_address.clear();
        self.state.space.by_size.clear();
        self.freed = 0;
        self.data[list(0)..list(JOINED as usize)].fill(0);
        let (mut at, mut free, mut used, mut n) = (start, start, 0, 1);
        while at < self.data.len() {
            let (size, kind) = block(self.data, at)?;
            if kind != FREE && kept(at + HEADER) {
                self.release(free, at - free)?;
                free = at + size;
                used += size;
            }
            at += size;
            late(n, self.state)?;
            n += 1;
        }
        self.release(free, at - free)?;

        // at most half of what's left, so that it's time before that runs out,
        // but not so little that a program near its limit does nothing else
        let space = &mut self.state.space;
        let left = space.limit.saturating_sub(used);
        let more = used.max(BETWEEN).min(left / 2).max(space.limit / 64);
        space.used = used;
        space.due = used + more;
        Ok(())
    }
}

struct Globals {
    heap: usize,
    end: usize,
    freed: u64,
    due: bool,
}

impl Globals {
    fn set(&self, store: &mut impl AsContextMut<Data = State>, handles: &Handles) -> Result<()> {
        handles.heap.set(&mut *store, Val::I64(self.heap as i64))?;
        handles.end.set(&mut *store, Val::I64(self.end as i64))?;
        handles
            .freed
            .set(&mut *store, Val::I64(self.freed as i64))?;
        handles.due.set(&mut *store, Val::I32(self.due as i32))
    }
}

/// Grows the memory to at least `size` bytes.
fn grow(
    store: &mut impl AsContextMut<Data = State>,
    handles: &Handles,
    size: Option<usize>,
) -> Result<()> {
    let have = handles.memory.data_size(&*store);
    let more = size.ok_or(OutOfMemory)?.saturating_sub(have).div_ceil(PAGE);
    handles.memory.grow(store, more as u64)?;
    Ok(())
}

pub(crate) fn handles(state: &State) -> Result<Handles> {
    state.handles.ok_or_else(damaged)
}

/// Notes where the heap starts, before anything's in it.
pub(crate) fn start(store: &mut impl AsContextMut<Data = State>) -> Result<()> {
    let heap = Heap::open(store, &handles(store.as_context().data())?)?;
    heap.state.space.start = heap.heap;
    heap.state.space.used = heap.end - heap.heap;
    Ok(())
}

/// Makes the region from `__heap` to `__end` another, with room for
/// `size` bytes.
fn room(store: &mut impl AsContextMut<Data = State>, size: usize) -> Result<()> {
    let handles = handles(store.as_context().data())?;
    let mut heap = Heap::open(store, &handles)?;
    heap.leave()?;
    if let Some((at, has)) = heap.take(size) {
        let takes = has.min(size.max(REGION));
        heap.release(at + takes, has - takes)?;
        (heap.heap, heap.end) = (at, at + takes);
        heap.state.space.used += takes;
        let globals = heap.close();
        return globals.set(store, &handles);
    }
    let had = heap.data.len();
    let (at, _) = heap.state.space.before(had).unwrap_or((had, 0));
    heap.state.space.remove(at);
    let freed = heap.freed;
    grow(store, &handles, at.checked_add(size))?;
    let mut heap = Heap::open(store, &handles)?;
    (heap.heap, heap.end, heap.freed) = (at, heap.data.len(), freed);
    heap.state.space.used += heap.end - at;
    let globals = heap.close();
    globals.set(store, &handles)
}

/// Allocates memory as the program's own `alloc` does, giving its
/// address. This doesn't call that, as WebAssembly can't be called from a host
/// function that a suspended call has made, unless that's asynchronous too.
pub(crate) fn alloc(
    store: &mut impl AsContextMut<Data = State>,
    size: usize,
    kind: u32,
) -> Result<usize> {
    let handles = handles(store.as_context().data())?;
    let size = size
        .checked_add(HEADER)
        .and_then(|size| size.checked_next_multiple_of(8))
        .filter(|size| i64::try_from(*size).is_ok())
        .ok_or(OutOfMemory)?;
    let mut region = || match (handles.heap.get(&mut *store), handles.end.get(&mut *store)) {
        (Val::I64(heap), Val::I64(end)) => Ok((heap as usize, end as usize)),
        _ => Err(damaged()),
    };
    let (mut at, end) = region()?;
    if end.saturating_sub(at) < size {
        let mut heap = Heap::open(store, &handles)?;
        if let Some(at) = heap.take_small(size)? {
            put(heap.data, at, &header(size, kind))?;
            heap.close().set(store, &handles)?;
            return Ok(at + HEADER);
        }
        room(store, size)?;
        let Val::I64(heap) = handles.heap.get(&mut *store) else {
            return Err(damaged());
        };
        at = heap as usize;
    }
    let to = Val::I64((at + size) as i64);
    handles.heap.set(&mut *store, to)?;
    put(handles.memory.data_mut(store), at, &header(size, kind))?;
    Ok(at + HEADER)
}

/// Makes a block of `LEAF` kind `size` bytes with its header, where it is or
/// else elsewhere, and gives the pointer to it.
fn resize(store: &mut impl AsContextMut<Data = State>, pointer: i32, size: usize) -> Result<i32> {
    let handles = handles(store.as_context().data())?;
    let mut heap = Heap::open(store, &handles)?;
    let units = heap.units;
    let at = units.address(pointer).checked_sub(HEADER);
    let at = at.ok_or_else(damaged)?;
    let (had, _) = block(heap.data, at)?;
    if size < had || !size.is_multiple_of(8) {
        return Err(damaged());
    }
    let memory = heap.data.len();
    if at + had == heap.heap && heap.end == memory {
        let to = at.checked_add(size);
        grow(store, &handles, to)?;
        let mut heap = Heap::open(store, &handles)?;
        let end = heap.data.len();
        heap.state.space.used += end - memory;
        put(heap.data, at, &header(size, LEAF))?;
        (heap.heap, heap.end) = (at + size, end);
        heap.close().set(store, &handles)?;
        return Ok(pointer);
    }
    let after = heap.state.space.by_address.get(&(at + had));
    if let Some(after) = after.copied().filter(|after| had + after >= size) {
        heap.state.space.remove(at + had);
        heap.release(at + size, had + after - size)?;
        heap.state.space.used += size - had;
        put(heap.data, at, &header(size, LEAF))?;
        heap.close().set(store, &handles)?;
        return Ok(pointer);
    }
    let fits = heap.state.space.by_size.range((size, 0)..).next().copied();
    let to = match fits {
        Some((has, to)) => {
            heap.state.space.remove(to);
            heap.release(to + size, has - size)?;
            heap.state.space.used += size;
            put(heap.data, to, &header(size, LEAF))?;
            heap.close().set(store, &handles)?;
            to
        }
        None => alloc(store, size - HEADER, LEAF)? - HEADER,
    };
    let mut heap = Heap::open(store, &handles)?;
    heap.data.copy_within(at + HEADER..at + had, to + HEADER);
    heap.state.space.used = heap.state.space.used.saturating_sub(had);
    heap.release(at, had)?;
    heap.close().set(store, &handles)?;
    Ok(units.pointer(to + HEADER))
}

pub(crate) fn add_to_linker(linker: &mut Linker<State>) -> Result<()> {
    linker.func_wrap(
        "torva",
        "room",
        |mut caller: Caller<'_, State>, size: i64| -> Result<()> {
            room(&mut caller, usize::try_from(size)?)
        },
    )?;
    linker.func_wrap(
        "torva",
        "resize",
        |mut caller: Caller<'_, State>, pointer: i32, size: i64| -> Result<i32> {
            resize(&mut caller, pointer, usize::try_from(size)?)
        },
    )?;
    // release(address, size): frees a block of `JOINED` bytes or more
    linker.func_wrap(
        "torva",
        "release",
        |mut caller: Caller<'_, State>, at: i64, size: i64| -> Result<()> {
            let handles = handles(caller.data())?;
            let mut heap = Heap::open(&mut caller, &handles)?;
            let (at, size) = (usize::try_from(at)?, usize::try_from(size)?);
            if size < JOINED as usize || at.checked_add(size).is_none_or(|e| e > heap.data.len()) {
                return Err(damaged());
            }
            heap.state.space.used = heap.state.space.used.saturating_sub(size);
            heap.release(at, size)
        },
    )?;
    // collect(from, to): frees what isn't reached from the roots between those
    // addresses; -1 is for a `to` that's past the end of their stack
    linker.func_wrap(
        "torva",
        "collect",
        |mut caller: Caller<'_, State>, from: i32, to: i32| -> Result<()> {
            let (from, to) = (from as u32 as usize, to as u32 as usize);
            if to
                .checked_sub(from)
                .is_none_or(|size| size > STACK as usize)
            {
                return Err(Trap::StackOverflow.into());
            }
            let handles = handles(caller.data())?;
            let mut heap = Heap::open(&mut caller, &handles)?;
            heap.collect(from..to)?;
            let globals = heap.close();
            globals.set(&mut caller, &handles)
        },
    )?;
    Ok(())
}
