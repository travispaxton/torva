//! The program's memory, laid out as `src/heap.rs` says. Nothing is collected
//! here: a component's memory is only used again once a call ends.

use crate::constants::LEAF;
use crate::{fail, program};

const HEADER: u32 = 8;
const PAGE: u64 = 64 << 10;

pub fn read<const N: usize>(at: u32) -> [u8; N] {
    let mut bytes = [0; N];
    unsafe { program::read(bytes.as_mut_ptr(), at, N) };
    bytes
}

pub fn read_u32(at: u32) -> u32 {
    u32::from_le_bytes(read(at))
}

pub fn read_u64(at: u32) -> u64 {
    u64::from_le_bytes(read(at))
}

pub fn read_bytes(at: u32, size: u32) -> Vec<u8> {
    // what isn't in the memory can't be allocated either
    if at as u64 + size as u64 > unsafe { program::size() } as u64 * PAGE {
        fail();
    }
    let mut bytes = vec![0; size as usize];
    unsafe { program::read(bytes.as_mut_ptr(), at, bytes.len()) };
    bytes
}

/// What a bytes holds, or a str in UTF-8.
pub fn read_held(at: u32) -> Vec<u8> {
    read_bytes(at + 4, read_u32(at))
}

pub fn read_str(at: u32) -> String {
    match String::from_utf8(read_held(at)) {
        Ok(text) => text,
        Err(_) => fail(),
    }
}

pub fn write(at: u32, bytes: &[u8]) {
    unsafe { program::write(at, bytes.as_ptr(), bytes.len()) };
}

fn header(at: u32, size: u32, kind: u32) {
    write(at, &(size / HEADER).to_le_bytes());
    write(at + 4, &kind.to_le_bytes());
}

fn region() -> (u64, u64) {
    unsafe { (program::heap() as u64, program::end() as u64) }
}

/// Makes the region that the program allocates from have `size` bytes at least.
/// It stays where it is if it's at the end of the memory.
pub fn room(size: u64) {
    let (heap, end) = region();
    let had = unsafe { program::size() } as u64 * PAGE;
    let start = if end == had { heap } else { had };
    let more = (start + size).saturating_sub(had).div_ceil(PAGE);
    if start + size > 1 << 32 || unsafe { program::grow(more as u32) } < 0 {
        fail();
    }
    unsafe {
        program::set_heap(start as i64);
        program::set_end((had + more * PAGE) as i64);
    }
}

/// Allocates memory as the program's own `alloc` does, giving a pointer to it.
pub fn alloc(size: u64, kind: u32) -> u32 {
    let size = (size + HEADER as u64).next_multiple_of(HEADER as u64);
    let (heap, end) = region();
    if end - heap < size {
        room(size);
    }
    let (at, _) = region();
    unsafe { program::set_heap((at + size) as i64) };
    header(at as u32, size as u32, kind);
    at as u32 + HEADER
}

pub fn new_str(text: &str) -> u32 {
    new_bytes(text.as_bytes())
}

/// Makes a bytes, or the str that's those in UTF-8.
pub fn new_bytes(bytes: &[u8]) -> u32 {
    let at = alloc(4 + bytes.len() as u64, LEAF);
    write(at, &(bytes.len() as u32).to_le_bytes());
    write(at + 4, bytes);
    at
}

/// Makes a list, whose values are at `data`.
pub fn new_list(count: u32, data: u32, kind: u32) -> u32 {
    let at = alloc(12, kind);
    for (i, n) in [count, count, data].into_iter().enumerate() {
        write(at + 4 * i as u32, &n.to_le_bytes());
    }
    at
}

/// Makes a `LEAF` block `size` bytes with its header, where it is or elsewhere.
pub fn resize(pointer: u32, size: u64) -> u32 {
    let at = pointer - HEADER;
    let had = read_u32(at) * HEADER;
    let (heap, _) = region();
    if at as u64 + had as u64 == heap {
        if at as u64 + size > region().1 {
            room(size - had as u64);
        }
        if region().0 == heap {
            unsafe { program::set_heap((at as u64 + size) as i64) };
            header(at, size as u32, LEAF);
            return pointer;
        }
    }
    let to = alloc(size - HEADER as u64, LEAF);
    unsafe { program::copy(to, pointer, had - HEADER) };
    to
}
