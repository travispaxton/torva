//! What the runtime does for programs, for those that are components: these have
//! no host but WIT's. `component.rs` joins this with a program into one module,
//! where each keeps its own memory.

#[allow(dead_code)]
#[path = "../../src/constants.rs"]
mod constants;
#[path = "../../src/decimal.rs"]
#[allow(dead_code)]
mod decimal;
#[path = "../../src/format.rs"]
#[allow(dead_code)]
mod format;
mod heap;
mod helpers;
mod shape;
#[path = "../../base/src/text.rs"]
#[allow(dead_code)]
mod text;
#[path = "../../base/src/time.rs"]
#[allow(dead_code)]
mod time;
mod values;

use std::alloc::{Layout, alloc, dealloc, realloc};
use std::cell::{Cell, RefCell};

use shape::{Function, Shapes};

type Result<T> = std::result::Result<T, Error>;

/// Something that only a mistake here or in the compiler leads to.
#[derive(Debug)]
struct Error;

impl Error {
    fn msg(_: impl std::fmt::Display) -> Self {
        Error
    }
}

/// What `component.rs` makes.
mod program {
    #[link(wasm_import_module = "program")]
    unsafe extern "C" {
        /// Copies from the program's memory.
        pub fn read(to: *mut u8, from: u32, size: usize);
        /// Copies to the program's memory.
        pub fn write(to: u32, from: *const u8, size: usize);
        /// Copies in the program's memory.
        pub fn copy(to: u32, from: u32, size: u32);
        /// The pages of the program's memory.
        pub fn size() -> u32;
        pub fn grow(pages: u32) -> i32;
        pub fn heap() -> i64;
        pub fn set_heap(at: i64);
        pub fn end() -> i64;
        pub fn set_end(at: i64);
        /// Makes the program's memory as it was before any call.
        pub fn reset();
        pub fn shapes_size() -> usize;
        pub fn shapes(to: *mut u8);
        /// Calls an exported function, giving 1 if it raised an error.
        pub fn call(function: u32, arguments: *const u64, result: *mut u64) -> u32;
        /// Calls an imported function with its flat parameters, giving its flat
        /// result or 0.
        pub fn import(function: u32, arguments: *const u64) -> u64;
    }
}

/// Ends the call. A component can't say why.
fn fail() -> ! {
    std::process::abort()
}

/// The most values that a function's parameters are passed as.
const FLAT: usize = 16;

thread_local! {
    static FLAT_VALUES: Cell<[u64; FLAT]> = const { Cell::new([0; FLAT]) };
    /// What's been allocated for the canonical ABI.
    static HELD: RefCell<Vec<(*mut u8, Layout)>> = const { RefCell::new(Vec::new()) };
    static SHAPES: Shapes = Shapes::load();
}

/// Allocates what the component's caller reads or writes.
fn hold(size: usize, align: usize) -> *mut u8 {
    if size == 0 {
        return align as *mut u8;
    }
    let Ok(layout) = Layout::from_size_align(size, align) else {
        fail()
    };
    let at = unsafe { alloc(layout) };
    if at.is_null() {
        fail();
    }
    HELD.with_borrow_mut(|held| held.push((at, layout)));
    at
}

fn free() {
    for (at, layout) in HELD.take() {
        unsafe { dealloc(at, layout) };
    }
}

#[unsafe(no_mangle)]
extern "C" fn cabi_realloc(old: *mut u8, had: usize, align: usize, size: usize) -> *mut u8 {
    if had == 0 {
        return hold(size, align);
    }
    HELD.with_borrow_mut(|held| {
        let Some(found) = held.iter_mut().rev().find(|(at, _)| *at == old) else {
            fail()
        };
        let at = unsafe { realloc(old, found.1, size.max(1)) };
        let Ok(layout) = Layout::from_size_align(size.max(1), align) else {
            fail()
        };
        if at.is_null() {
            fail();
        }
        *found = (at, layout);
        at
    })
}

/// Where the next call's flat parameters go, 8 bytes each.
#[unsafe(no_mangle)]
extern "C" fn flat() -> *mut u64 {
    FLAT_VALUES.with(|values| values.as_ptr().cast())
}

/// Calls the program's function by its number, with the parameters in `flat`,
/// giving a pointer to its result or the result itself, as the canonical ABI
/// does.
#[unsafe(no_mangle)]
extern "C" fn enter(function: u32) -> u64 {
    SHAPES.with(|shapes| {
        let Function { params, result } = &shapes.exports[function as usize];
        let arguments = values::parameters(params, &FLAT_VALUES.get());
        free();
        let mut returned = 0;
        if unsafe { program::call(function, arguments.as_ptr(), &mut returned) } != 0 {
            fail();
        }
        match result {
            Some(result) => values::returned(result, returned),
            None => 0,
        }
    })
}

/// The program's call of an imported function, whose arguments are in 8-byte
/// slots. The first of those gets the result, or the message of an error, whose
/// kind this gives, plus 1.
#[unsafe(export_name = "torva.call")]
extern "C" fn call(function: u32, at: u32) -> u32 {
    let raised =
        SHAPES.with(|shapes| values::import(function, &shapes.imports[function as usize], at));
    free();
    match raised {
        None => 0,
        Some((kind, message)) => {
            heap::write(at, &heap::new_str(&message).to_le_bytes());
            kind as u32 + 1
        }
    }
}

/// Frees what a call took once its result has been read.
#[unsafe(no_mangle)]
extern "C" fn leave() {
    free();
    unsafe { program::reset() };
}
