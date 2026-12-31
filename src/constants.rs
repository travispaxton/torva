//! What programs, the runtime and the helpers in `support` have to agree on.

// errors that helpers raise, by their numbers in `compile`'s `EXCEPTIONS`
pub(crate) const ZERO_DIVISION: i32 = 1;
pub(crate) const OVERFLOW: i32 = 4;
pub(crate) const VALUE: i32 = 5;
pub(crate) const INVALID_OPERATION: i32 = 7;
pub(crate) const RUNTIME: i32 = 9;

/// What `torva.bytes` does.
pub(crate) const DECODE: i32 = 0;
pub(crate) const HEX: i32 = 1;
pub(crate) const FROM_HEX: i32 = 2;
pub(crate) const FROM_INTS: i32 = 3;

/// Python's `datetime.min` and `datetime.max`, as `Type::DateTime`.
pub(crate) const DATETIME_MIN: i64 = -62_135_596_800_000_000;
pub(crate) const DATETIME_MAX: i64 = 253_402_300_799_999_999;

/// Python's `date.min` and `date.max`, as `Type::Date`.
pub(crate) const DATE_MIN: i64 = -719_162;
pub(crate) const DATE_MAX: i64 = 2_932_896;

/// Where the lists of freed blocks start in a program's memory.
pub(crate) const BLOCKS: i32 = 64;
/// The least that the host has the free blocks from, which joins those that are
/// next to each other.
pub(crate) const JOINED: i64 = 512;
/// The size of the stack of roots. It's as big as WebAssembly's own, where each
/// of those takes as much at least.
pub(crate) const STACK: u32 = 512 << 10;
/// No pointers: strs, the memory of lists and dicts, boxed ints and the like.
/// Above it, a str has its hash as a dict's key, once that's known, or 0.
pub(crate) const LEAF: u32 = 1;
