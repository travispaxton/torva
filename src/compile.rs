//! Compiles a restricted, statically typed subset of Python to a WebAssembly
//! module. Each top-level `def` becomes an export.
//!
//! Values live in linear memory, in blocks that `heap` describes. What lists and
//! dicts outgrow is freed at once, unless it's the newest block, which grows
//! where it is. The host frees the rest once nothing leads to it: `roots` has
//! the program tell it where to look. An instance serves one call and is then
//! dropped.
//!
//! The memory is 64-bit if it may pass 4 GiB. Pointers are i32s even so, as they
//! then count in units of 8 bytes, which all that's pointed to is aligned to.
//!
//! - `str`: a pointer to its UTF-8 byte length (i32) and then its bytes.
//! - `bytes`: the same, with any bytes.
//! - `list[T]`: a pointer to a header (len, cap, data: i32) whose data holds
//!   the elements at `Type::size` bytes each.
//! - a record: a pointer to its fields, 8 bytes each, in declared order.
//! - `dict[K, V]`: a pointer to a header (len, cap, entries, index, mask: i32).
//!   Entries are 16 bytes, the key as i64 then the value, in insertion order;
//!   the index is an open-addressed table of entry number + 1, 0 when empty,
//!   kept at most half full.
//! - `Decimal`: a pointer to its exponent (i32), twice the number of words its
//!   coefficient takes, plus 1 if it's negative (i32), and those words, each an
//!   i64, lowest first. One has at least one word, and no more than it needs.
//!   The program adds, multiplies and compares those that fit in one, and
//!   `torva.decimal` does the rest.
//! - `Template`: a pointer to its number in the module's list of t-strings
//!   (i32), then its values, 8 bytes each.
//! - `T | None`: 0 for `None`, else `T`'s pointer or, for a `T` that isn't
//!   one, a pointer to it.
//!
//! Each export's Python signature is kept in the module's `torva` custom
//! section, as stub lines such as `def fib(n: int) -> int: ...` after a
//! `class` stub for each record, marked `@dataclass` if the program defines
//! it, so a module loaded from its binary or text form can be called with
//! checked types. Each t-string is listed there too, as the text between its
//! values and each value's type, expression, conversion and format spec, as in
//! `["<p>", (int, "n", "", ".2f"), "</p>"]`. Last come the host functions it
//! calls, marked `@host`, in the order `torva.call` numbers them. A method is
//! marked with its class too, as in `@host.User`. One whose result depends on
//! its t-string is there for each of those, marked with its number, as in
//! `@host(2)`. The host builds arguments itself, from the address in the
//! `__heap` export, where free memory starts, to the one in `__end`, and sets
//! the `__seed` and `__seed2` exports, with which dicts' keys are hashed, before
//! it calls anything.
//!
//! Errors are WebAssembly exceptions with one tag, whose payload is the
//! error's kind (an index into `EXCEPTIONS`) and its message (a `str`).
//! `errors` has most of those that are caught do without.
//!
//! `print` writes to stdout through WASI's `fd_write`. The host formats floats
//! with `torva.format_float`, f-string specs with `torva.format` and other
//! values with `torva.repr`, which is given the value's type as text.
//! `torva.bytes` has what `bytes` does apart from that, as `DECODE` and those
//! after it number them. `torva.call` calls a function of the host's. `torva.room`, `resize`,
//! `release` and `collect` are the host's part of the allocator.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
use ruff_python_ast::{
    BoolOp, CmpOp, ConversionFlag, Expr, FStringPartRef, InterpolatedStringElement, Number,
    Operator, Stmt, UnaryOp,
};
use ruff_text_size::{Ranged, TextRange, TextSize};
use siphasher::sip::SipHasher13;
use wasm_encoder::{
    BlockType, Catch, CodeSection, ConstExpr, CustomSection, DataSection, ElementSection, Elements,
    EntityType, ExportKind, ExportSection, Function, FunctionSection, GlobalSection, GlobalType,
    ImportSection, Instruction as I, MemArg, MemArgTarget, MemorySection, MemoryType, Module,
    TagKind, TagSection, TagType, TypeSection, ValType,
};

use crate::Value;
pub(crate) use crate::constants::*;
use crate::decimal;
use crate::errors;
use crate::exceptions::{EXCEPTIONS, ExceptionClass, Exceptions, built_in};
use crate::format::{Kind, Spec};
use crate::generics;
use crate::heap;
use crate::host::{Function as HostFunction, Host, Param, Returns};
use crate::nesting;
use crate::roots;
use crate::text::{bytes_repr, float_repr, str_repr};
use crate::time::{DATE_MAX, DATE_MIN, DATETIME_MAX, DATETIME_MIN};
use crate::value::{conforms, conforms_exactly};

type Result<T> = std::result::Result<T, Error>;

/// What's wrong with a program, and where if that's known.
#[derive(Debug)]
pub(crate) struct Error {
    pub message: String,
    pub at: Option<TextRange>,
}

impl Error {
    /// Says what the error is in, as in "in `f`".
    fn within(mut self, what: &str) -> Self {
        self.message = format!("{what}: {}", self.message);
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Error { message, at: None }
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl From<ruff_python_parser::ParseError> for Error {
    fn from(e: ruff_python_parser::ParseError) -> Self {
        Error {
            message: e.error.to_string(),
            at: Some(e.location),
        }
    }
}

impl From<(String, TextRange)> for Error {
    fn from((message, at): (String, TextRange)) -> Self {
        Error {
            message,
            at: Some(at),
        }
    }
}

trait At {
    /// Places an error at `node` unless something within it already has.
    fn at(self, node: &impl Ranged) -> Self;
}

impl<T> At for Result<T> {
    fn at(self, node: &impl Ranged) -> Self {
        self.map_err(|mut e| {
            e.at.get_or_insert(node.range());
            e
        })
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Type {
    Int,
    Float,
    Bool,
    Str,
    Bytes,
    List(Box<Type>),
    Dict(Box<Type>, Box<Type>),
    /// Microseconds since 1970-01-01 00:00 UTC, in Python's range of years
    /// 1 to 9999.
    DateTime,
    /// Microseconds.
    TimeDelta,
    /// Days since 1970-01-01, in the years `DateTime` has.
    Date,
    /// A finite `decimal.Decimal`.
    Decimal,
    /// The class of that name, a `Record`.
    Record(String),
    /// A t-string. The host gets one as a `torva::Template`, but can't pass
    /// one in.
    Template,
    /// `T | None`, where `T` is neither `None` nor itself optional.
    Optional(Box<Type>),
    None,
    /// A caught error, `e` in `except ... as e`: its kind in the high 32 bits
    /// and its message in the low. Programs can't pass or return one.
    Exception,
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => f.write_str("int"),
            Type::Float => f.write_str("float"),
            Type::Bool => f.write_str("bool"),
            Type::Str => f.write_str("str"),
            Type::Bytes => f.write_str("bytes"),
            Type::List(t) => write!(f, "list[{t}]"),
            Type::Dict(k, v) => write!(f, "dict[{k}, {v}]"),
            Type::DateTime => f.write_str("datetime"),
            Type::TimeDelta => f.write_str("timedelta"),
            Type::Date => f.write_str("date"),
            Type::Decimal => f.write_str("Decimal"),
            Type::Exception => f.write_str("Exception"),
            Type::Record(r) => f.write_str(r),
            Type::Template => f.write_str("Template"),
            Type::Optional(t) => write!(f, "{t} | None"),
            Type::None => f.write_str("None"),
        }
    }
}

/// A class the host defines for a program: its name and its fields' names
/// and types.
#[derive(Clone, Debug)]
pub struct Record {
    pub name: String,
    pub fields: Vec<(String, Type)>,
    /// The values of fields a program may leave out. They are compiled into
    /// the program, so a module doesn't list them.
    defaults: HashMap<String, Value>,
    /// Whether only the program defines it, and not the host.
    pub(crate) own: bool,
    /// The host's class that the program's own one is based on.
    base: Option<String>,
    /// Whether an instance is made with keyword arguments only.
    kw_only: bool,
    /// The fields that otherwise need one.
    keywords: HashSet<String>,
    /// The fields that making an instance doesn't take.
    pub(crate) unset: HashSet<String>,
    /// Whether classes based on it are dataclasses without `@dataclass`, and if
    /// so, whether those are `kw_only`.
    transform: Option<bool>,
    /// Whether it isn't a dataclass, and so has no `==` or `repr` of its fields.
    plain: bool,
}

/// Ignores defaults, which a record read back from a module lacks.
impl PartialEq for Record {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.fields == other.fields
    }
}

impl Record {
    pub fn new(name: &str) -> Self {
        Record {
            name: name.into(),
            fields: Vec::new(),
            defaults: HashMap::new(),
            own: false,
            base: None,
            kw_only: false,
            keywords: HashSet::new(),
            unset: HashSet::new(),
            transform: None,
            plain: false,
        }
    }

    /// Has programs make instances with keyword arguments only.
    pub fn keyword_only(mut self) -> Self {
        self.kw_only = true;
        self
    }

    /// Has programs give the field `name` by keyword only.
    pub fn keyword(mut self, name: &str) -> Self {
        self.keywords.insert(name.into());
        self
    }

    fn needs_keyword(&self, name: &str) -> bool {
        self.kw_only || self.keywords.contains(name)
    }

    /// Has making an instance not take the field `name`, as
    /// `field(init=False)` does in Python. It starts as its default, and
    /// without one, programs can't make instances.
    pub fn unset(mut self, name: &str) -> Self {
        self.unset.insert(name.into());
        self
    }

    /// Makes a program's classes based on this one dataclasses without needing
    /// `@dataclass`, as Python's `dataclass_transform` does. `keyword_only` is
    /// whether theirs are.
    pub fn transform(mut self, keyword_only: bool) -> Self {
        self.transform = Some(keyword_only);
        self
    }

    /// Adds a field that is `default` when a program leaves it out, copied
    /// for each record.
    pub fn field_or(mut self, name: &str, ty: Type, default: Value) -> Self {
        self.defaults.insert(name.into(), default);
        self.field(name, ty)
    }

    pub fn field(mut self, name: &str, ty: Type) -> Self {
        self.fields.push((name.into(), ty));
        self
    }

    fn field_at(&self, name: &str) -> Option<(u64, &Type)> {
        let i = self.fields.iter().position(|(n, _)| n == name)?;
        Some((8 * i as u64, &self.fields[i].1))
    }
}

/// Names a class or function can't take, since the language gives them a
/// meaning. Nor can they take an exception's.
const RESERVED: [&str; 20] = [
    "int",
    "float",
    "bool",
    "str",
    "bytes",
    "list",
    "dict",
    "datetime",
    "timedelta",
    "date",
    "Decimal",
    "len",
    "range",
    "print",
    "repr",
    "time",
    "monotonic",
    "perf_counter",
    "Exception",
    "Template",
];

pub(crate) type Records = HashMap<String, Arc<Record>>;

impl Type {
    pub(crate) fn val(&self) -> ValType {
        match self {
            Type::Int | Type::DateTime | Type::TimeDelta | Type::Date | Type::Exception => {
                ValType::I64
            }
            Type::Float => ValType::F64,
            _ => ValType::I32,
        }
    }

    /// The bytes a list element or dict value of this type takes.
    pub(crate) fn size(&self) -> u32 {
        match self {
            Type::Bool => 1,
            _ if self.val() == ValType::I32 => 4,
            _ => 8,
        }
    }

    /// How dict keys of this type hash and compare: 0 as their i64 bits, 1 as
    /// strings or bytes.
    pub(crate) fn key_kind(&self) -> Option<i32> {
        match self {
            Type::Int | Type::Bool | Type::DateTime | Type::TimeDelta | Type::Date => Some(0),
            Type::Str | Type::Bytes => Some(1),
            _ => None,
        }
    }

    fn load(&self, offset: u64) -> I<'static> {
        match self {
            _ if self.val() == ValType::I64 => I::I64Load(mem(offset, 3)),
            Type::Float => I::F64Load(mem(offset, 3)),
            Type::Bool => I::I32Load8U(mem(offset, 0)),
            _ => I::I32Load(mem(offset, 2)),
        }
    }

    fn store(&self, offset: u64) -> I<'static> {
        match self {
            _ if self.val() == ValType::I64 => I::I64Store(mem(offset, 3)),
            Type::Float => I::F64Store(mem(offset, 3)),
            Type::Bool => I::I32Store8(mem(offset, 0)),
            _ => I::I32Store(mem(offset, 2)),
        }
    }

    /// Whether an optional one is a pointer to the value, rather than the
    /// value's own pointer.
    pub(crate) fn boxed(&self) -> bool {
        self.val() != ValType::I32 || *self == Type::Bool
    }

    /// Whether it's held as a pointer, which is 0 for an optional's `None`.
    pub(crate) fn is_pointer(&self) -> bool {
        self.val() == ValType::I32 && !matches!(self, Type::Bool | Type::None)
    }

    fn depth(&self) -> usize {
        match self {
            Type::Optional(t) | Type::List(t) => 1 + t.depth(),
            Type::Dict(_, value) => 1 + value.depth(),
            _ => 1,
        }
    }

    /// `self`, unless it's too deep to handle. One statement can nest another's
    /// type, so the limit on the program's own nesting doesn't cover this.
    fn bounded(self) -> Result<Self> {
        if self.depth() > nesting::DEPTH {
            return Err(format!("a type nests over {} levels deep", nesting::DEPTH).into());
        }
        Ok(self)
    }

    fn accepts_none(&self) -> bool {
        matches!(self, Type::None | Type::Optional(_))
    }

    fn numeric(&self) -> bool {
        matches!(self, Type::Int | Type::Float)
    }
}

pub(crate) fn mem(offset: u64, align: u32) -> MemArg {
    MemArg {
        offset,
        align,
        target: MemArgTarget::Memory(0),
        ordering: None,
    }
}

// Instructions on addresses, which are as wide as the program's memory needs.
// These SIMD ones, which nothing here uses, stand in for them until `encode`.
/// The type of an address.
pub(crate) const ADDRESS: ValType = ValType::V128;
pub(crate) use wasm_encoder::Instruction::{
    // the pointer to an address that's an i64
    I8x16Abs as POINT,
    // on addresses
    I8x16Add as ADD,
    I8x16Eq as EQ,
    I8x16GeU as GE_U,
    I8x16Neg as EQZ,
    // where a loop may collect garbage
    I8x16Popcnt as SAFEPOINT,
    // the address a pointer is to
    I8x16Splat as AT,
    I8x16Sub as SUB,
    I16x8Mul as MUL,
    // an i32 without a sign, as wide as an address
    I16x8Splat as WIDEN,
    // an address as an i64, and an i64 as an address
    I32x4Splat as TO_I64,
    I64x2Splat as FROM_I64,
};

/// In a memory over 4 GiB, pointers count in units of 1 << this many bytes, so
/// that they're still i32s.
pub(crate) const UNITS: u32 = 3;

/// What an instruction on addresses, or that gives one, takes and gives.
pub(crate) fn on_address(i: &I) -> Option<(usize, Option<ValType>)> {
    Some(match i {
        AT | WIDEN | FROM_I64 => (1, Some(ADDRESS)),
        TO_I64 => (1, Some(ValType::I64)),
        POINT | EQZ => (1, Some(ValType::I32)),
        ADD | SUB | MUL => (2, Some(ADDRESS)),
        EQ | GE_U => (2, Some(ValType::I32)),
        _ => return None,
    })
}

/// The type in a program whose memory is `wide`, or isn't.
fn encode_type(ty: ValType, wide: bool) -> ValType {
    match ty {
        ADDRESS if wide => ValType::I64,
        ADDRESS => ValType::I32,
        ty => ty,
    }
}

/// A block's kind as the high half of its header.
fn block_kind(kind: u32) -> I<'static> {
    I::I64Const((kind as i64) << 32)
}

fn encode(f: &mut Function, i: &I, wide: bool) {
    let units = I::I64Const(UNITS as i64);
    let is: &[I] = match (i, wide) {
        (AT, true) => &[I::I64ExtendI32U, units, I::I64Shl],
        (WIDEN, true) | (TO_I64, false) => &[I::I64ExtendI32U],
        (POINT, true) => &[units, I::I64ShrU, I::I32WrapI64],
        (FROM_I64 | POINT, false) => &[I::I32WrapI64],
        (AT | WIDEN, false) | (TO_I64 | FROM_I64, true) => &[],
        (ADD, true) => &[I::I64Add],
        (ADD, false) => &[I::I32Add],
        (SUB, true) => &[I::I64Sub],
        (SUB, false) => &[I::I32Sub],
        (MUL, true) => &[I::I64Mul],
        (MUL, false) => &[I::I32Mul],
        (EQ, true) => &[I::I64Eq],
        (EQ, false) => &[I::I32Eq],
        (EQZ, true) => &[I::I64Eqz],
        (EQZ, false) => &[I::I32Eqz],
        (GE_U, true) => &[I::I64GeU],
        (GE_U, false) => &[I::I32GeU],
        // Wasmtime doesn't inline this kind of call
        (I::Call(f), _) if *f == IMPORTS + RAISE => &[I::RefFunc(*f), I::CallRef(TAG_TYPE)],
        (i, _) => {
            f.instruction(i);
            return;
        }
    };
    for i in is {
        f.instruction(i);
    }
}

pub(crate) const HEAP: u32 = 0;
pub(crate) const END: u32 = 1;
const FREED: u32 = 2;
const SEED: u32 = 3;
const SEED2: u32 = 4;
// Whether to collect garbage, and the top of the stack of roots.
pub(crate) const DUE: u32 = 5;
pub(crate) const TOP: u32 = 6;
// The kind + 1 of the error that a function has just returned, and its message,
// or 0.
pub(crate) const ERROR: u32 = 7;
pub(crate) const MESSAGE: u32 = 8;
const TAG: u32 = 0;
// the first types: of `TAG`, and of a block that catches an error's kind and
// message
const TAG_TYPE: u32 = 0;
const CAUGHT_TYPE: u32 = 1;

// some of the numbers of `EXCEPTIONS`
const INDEX: i32 = 2;
const KEY: i32 = 3;
const TYPE: i32 = 6;
const UNBOUND_LOCAL: i32 = 8;

// Helper functions, numbered from the first index after the imports.
const ALLOC: u32 = 0;
const LIST_PUSH: u32 = 1;
const DICT_GET: u32 = 2;
const DICT_SET: u32 = 3;
const DICT_FIND: u32 = 4;
const STR_HASH: u32 = 5;
const STR_EQ: u32 = 6;
const STR_CONCAT: u32 = 7;
const STR_LEN: u32 = 8;
const RAISE: u32 = 9;
const STR_NEW: u32 = 10;
const FMOD: u32 = 11;
const FLOAT_MOD: u32 = 12;
const FLOAT_FLOOR_DIV: u32 = 13;
const INT_DIV: u32 = 14;
const TAKE: u32 = 15;
const RELEASE: u32 = 16;
const FREE: u32 = 17;
const RESIZE: u32 = 18;
const LIST_GROW: u32 = 19;
const STR_ALLOC: u32 = 20;
const WRITE: u32 = 21;
const INT_DIGITS: u32 = 22;
const STR_APPEND: u32 = 23;
const DECIMAL_MAKE: u32 = 24;
const DECIMAL_ADD: u32 = 25;
const DECIMAL_MUL: u32 = 26;
const DECIMAL_COMPARE: u32 = 27;
const DECIMAL_OTHER: u32 = 28;
const NEW_HASH: u32 = 29;
const DICT_GROW: u32 = 30;
const INT_HASH: u32 = 31;
const SLICE_BOUND: u32 = 32;
const SLICE_COUNT: u32 = 33;
const SLICE_COPY: u32 = 34;
const BYTES_SLICE: u32 = 35;
const LIST_SLICE: u32 = 36;
const CHAR_SKIP: u32 = 37;
const STR_SLICE: u32 = 38;
const STARTS_WITH: u32 = 39;
const HELPERS: u32 = 40;

// Imports of a module that uses the host: one that prints, makes strs, calls the
// host's functions, or uses the types of `datetime` or `decimal`, or `time`.
const FD_WRITE: u32 = 0;
const CLOCK_TIME_GET: u32 = 1;
const FORMAT_FLOAT: u32 = 2;
const DATETIME_NEW: u32 = 3;
const DATETIME_FIELD: u32 = 4;
const FORMAT_TIME: u32 = 5;
const FORMAT: u32 = 6;
const REPR: u32 = 7;
const CALL: u32 = 8;
const DECIMAL: u32 = 9;
const DECIMAL_NEW: u32 = 10;
const DECIMAL_TO: u32 = 11;
const MAKE_ROOM: u32 = 12;
const RESIZE_BIG: u32 = 13;
const RELEASE_BIG: u32 = 14;
pub(crate) const COLLECT: u32 = 15;
const WALL_TIME: u32 = 16;
const SPLIT: u32 = 17;
const JOIN: u32 = 18;
const BYTES: u32 = 19;
const IMPORTS: u32 = 20;

/// Whether a call of `f`, with `next` after it, leaves garbage. What lists and
/// dicts outgrow isn't, as that's freed at once, nor is an error's message.
pub(crate) fn is_garbage(f: u32, base: u32, next: Option<&I>) -> bool {
    let raised = matches!(next, Some(I::Call(f)) if *f == base + RAISE);
    let helpers = [
        ALLOC,
        STR_CONCAT,
        STR_APPEND,
        STR_NEW,
        STR_ALLOC,
        DECIMAL_MAKE,
        DECIMAL_ADD,
        DECIMAL_MUL,
        DECIMAL_OTHER,
        BYTES_SLICE,
        LIST_SLICE,
        STR_SLICE,
    ];
    let imports = [FORMAT, REPR, CALL, DECIMAL, DECIMAL_NEW, SPLIT, JOIN, BYTES];
    !raised && (imports.contains(&f) || helpers.iter().any(|h| base + h == f))
}

// WASI's clocks
const MONOTONIC: i32 = 1;

/// Floats hold every int up to this, from its negative.
const EXACT: i64 = 1 << 53;

/// A day in microseconds.
const DAY: i64 = 86_400_000_000;

/// `format_time`'s kinds.
const ISOFORMAT: i32 = 0;
const DATETIME_STR: i32 = 1;
const TIMEDELTA_STR: i32 = 2;
const DATE_STR: i32 = 3;

/// What `from ... import ...` may import, and how a program names them; `import time` gives `time.`.
const IMPORTABLE: [(&str, &str, &str); 19] = [
    ("dataclasses", "dataclass", "dataclass"),
    ("dataclasses", "field", "field"),
    ("datetime", "datetime", "datetime"),
    ("datetime", "timedelta", "timedelta"),
    ("datetime", "date", "date"),
    ("decimal", "Decimal", "Decimal"),
    ("decimal", "InvalidOperation", "InvalidOperation"),
    ("decimal", "ROUND_HALF_EVEN", "ROUND_HALF_EVEN"),
    ("decimal", "ROUND_HALF_UP", "ROUND_HALF_UP"),
    ("decimal", "ROUND_HALF_DOWN", "ROUND_HALF_DOWN"),
    ("decimal", "ROUND_UP", "ROUND_UP"),
    ("decimal", "ROUND_DOWN", "ROUND_DOWN"),
    ("decimal", "ROUND_FLOOR", "ROUND_FLOOR"),
    ("decimal", "ROUND_CEILING", "ROUND_CEILING"),
    ("string.templatelib", "Template", "Template"),
    ("time", "time", "time()"),
    ("time", "monotonic", "monotonic"),
    ("time", "perf_counter", "perf_counter"),
    ("typing", "Protocol", "Protocol"),
];

// print's memory: an iovec at 0, fd_write's byte count at 8, a buffer from
// SCRATCH up to DIGITS that int digits fill backwards and floats forwards, and
// the constant text at TEXT, after pointers to the first freed blocks at
// BLOCKS. String literals follow it, then the heap.
const NWRITTEN: i32 = 8;
const SCRATCH: i32 = 16;
const DIGITS: i32 = 64;
const TEXT: u32 = BLOCKS as u32 + 4 * (JOINED / 8) as u32;
const TEXT_BYTES: &[u8] = b"TrueFalse \n";
const TRUE: (i32, i32) = (TEXT as i32, 4);
const FALSE: (i32, i32) = (TEXT as i32 + 4, 5);
const SPACE: (i32, i32) = (TEXT as i32 + 9, 1);
const NEWLINE: (i32, i32) = (TEXT as i32 + 10, 1);

/// The least that a list grows by an eighth from.
const BIG: i64 = 64 << 10;

/// More than any memory holds, to ask for when a length passes 32 bits.
const TOO_MUCH: i64 = 1 << 40;

const NO_SLICE_TARGET: &str = "a slice of a list can't be changed: set its elements one by one";

/// A bound or step of a slice, and the local that it's in.
#[derive(Clone, Copy)]
enum Part {
    Absent,
    Int(u32),
    Optional(u32),
}

struct FindCall(bool);

impl<'a> Visitor<'a> for FindCall {
    fn visit_expr(&mut self, e: &'a Expr) {
        self.0 |= matches!(e, Expr::Call(_));
        walk_expr(self, e);
    }
}

pub(crate) struct Sig {
    index: u32,
    pub params: Vec<Type>,
    pub ret: Type,
    /// Each parameter's name.
    names: Vec<String>,
    /// Each parameter's default, if it has one.
    pub defaults: Vec<Option<Value>>,
    /// Whether it's a class's `@staticmethod`.
    is_static: bool,
}

impl Sig {
    fn check_defaults(
        &self,
        name: &str,
        def: &ruff_python_ast::StmtFunctionDef,
        records: &Records,
    ) -> Result<()> {
        let given = def.parameters.args.iter().zip(&self.params);
        for ((param, ty), default) in given.zip(&self.defaults) {
            if let Some(default) = default
                && !conforms(default, ty, records)
            {
                return Err(format!(
                    "the default of `{}` in `{name}` should be {ty}, not {default:?}",
                    param.parameter.name
                )
                .into())
                .at(param);
            }
        }
        Ok(())
    }
}

type Sigs = HashMap<String, Sig>;

const SIGNATURES: &str = "torva";

/// What a module's `torva` section says of it.
pub(crate) struct Signatures {
    pub records: Vec<Arc<Record>>,
    pub exceptions: Exceptions,
    pub functions: Sigs,
    /// The host functions it calls, by their numbers.
    pub calls: Vec<(Call, Sig)>,
    /// Its t-strings, by theirs.
    pub templates: Vec<Shape>,
}

/// A host function a program calls, with the types it gives it and the number of the t-string that decides
/// its result's type, if one does.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Call {
    pub name: String,
    pub template: Option<usize>,
    /// The type each parameter has in it.
    pub params: Vec<Type>,
}

impl Call {
    /// The mark of its stub: `@host`, or `@host.User(2)` at its fullest.
    fn mark(&self) -> String {
        let class = self.name.split_once('.');
        let class = class.map(|(class, _)| format!(".{class}"));
        let template = self.template.map(|n| format!("({n})"));
        format!(
            "@host{}{}",
            class.unwrap_or_default(),
            template.unwrap_or_default()
        )
    }

    /// Reads what `mark` wrote, on the stub of `name`.
    fn parse(name: String, sig: &Sig, mark: &Expr) -> Option<Self> {
        let (mark, template) = match mark {
            Expr::Call(c) => match &c.arguments.args[..] {
                [Expr::NumberLiteral(n)] => match &n.value {
                    Number::Int(i) => (&*c.func, Some(i.as_usize()?)),
                    _ => return None,
                },
                _ => return None,
            },
            mark => (mark, None),
        };
        let name = match mark {
            Expr::Name(_) => name,
            Expr::Attribute(a) => format!("{}.{name}", a.attr),
            _ => return None,
        };
        Some(Call {
            name,
            template,
            params: sig.params.clone(),
        })
    }
}

/// What a t-string is apart from its values: the text around them, which is
/// one more than them, and how each is written.
#[derive(Clone, PartialEq, Debug)]
pub struct Shape {
    pub strings: Vec<String>,
    pub holes: Vec<Hole>,
}

/// Where a t-string has a value.
#[derive(Clone, PartialEq, Debug)]
pub struct Hole {
    pub ty: Type,
    /// The value's expression, as written.
    pub expression: String,
    /// The `r` of `{x!r}`, or nothing.
    pub conversion: String,
    pub format_spec: String,
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = |s: &str| {
            let mut text = String::new();
            str_repr(s, &mut text, usize::MAX);
            text
        };
        write!(f, "[{}", text(&self.strings[0]))?;
        for (hole, after) in self.holes.iter().zip(&self.strings[1..]) {
            write!(
                f,
                ", ({}, {}, {}, {}), {}",
                hole.ty,
                text(&hole.expression),
                text(&hole.conversion),
                text(&hole.format_spec),
                text(after)
            )?;
        }
        f.write_str("]")
    }
}

impl Shape {
    /// Reads a shape as it's displayed.
    fn parse(e: &Expr, known: Known) -> Option<Self> {
        let text = |e: &Expr| match e {
            Expr::StringLiteral(s) => Some(s.value.to_str().to_string()),
            _ => None,
        };
        let Expr::List(list) = e else {
            return None;
        };
        let (first, rest) = list.elts.split_first()?;
        let mut shape = Shape {
            strings: vec![text(first)?],
            holes: Vec::new(),
        };
        for pair in rest.chunks(2) {
            let [Expr::Tuple(hole), after] = pair else {
                return None;
            };
            let [ty, expression, conversion, format_spec] = &hole.elts[..] else {
                return None;
            };
            shape.holes.push(Hole {
                ty: annotation(ty, known).ok()?,
                expression: text(expression)?,
                conversion: text(conversion)?,
                format_spec: text(format_spec)?,
            });
            shape.strings.push(text(after)?);
        }
        Some(shape)
    }
}

/// The class whose `@staticmethod` has this mark in the `torva` section.
fn static_of(mark: &Expr) -> Option<&str> {
    match mark {
        Expr::Attribute(a) if matches!(&*a.value, Expr::Name(n) if n.id.as_str() == "static") => {
            Some(a.attr.as_str())
        }
        _ => None,
    }
}

/// The program's `typing.Protocol` classes, by name. They hold no values: they
/// say what methods the classes based on them must have.
struct Protocols<'a>(HashMap<&'a str, &'a ruff_python_ast::StmtClassDef>);

impl<'a> Protocols<'a> {
    fn find(body: &'a [Stmt], imported: &HashSet<&'static str>) -> Result<Self> {
        let is_protocol = |e: &Expr| matches!(e, Expr::Name(n) if n.id.as_str() == "Protocol");
        let mut found = HashMap::new();
        for class in body.iter().filter_map(Stmt::as_class_def_stmt) {
            let Some(arguments) = class.arguments.as_deref() else {
                continue;
            };
            let Some(base) = arguments.args.iter().find(|e| is_protocol(e)) else {
                continue;
            };
            if !imported.contains("Protocol") {
                return Err("`Protocol` needs `from typing import Protocol`".into()).at(base);
            }
            if arguments.len() != 1 {
                return Err("a protocol's only base is `Protocol`".into()).at(arguments);
            }
            if let Some(decorator) = class.decorator_list.first() {
                return Err("a protocol has no decorator".into()).at(decorator);
            }
            for stmt in &class.body {
                let empty = |s: &Stmt| match s {
                    Stmt::Pass(_) => true,
                    Stmt::Expr(e) => {
                        matches!(&*e.value, Expr::StringLiteral(_) | Expr::EllipsisLiteral(_))
                    }
                    _ => false,
                };
                match stmt {
                    Stmt::FunctionDef(f) if f.body.iter().all(empty) => {}
                    Stmt::FunctionDef(f) => {
                        return Err("a protocol's method is only `...`".into()).at(&f.name);
                    }
                    s if empty(s) => {}
                    s => return Err("a protocol holds only methods".into()).at(s),
                }
            }
            let twice = body.iter().any(|s| match s {
                Stmt::ClassDef(c) => c.name.id == class.name.id && c.range != class.range,
                Stmt::FunctionDef(f) => f.name.id == class.name.id,
                _ => false,
            });
            if twice || !nameable(generics::bare(&class.name)) {
                let problem = if twice {
                    "is defined twice"
                } else {
                    "can't name a class"
                };
                return Err(format!("`{}` {problem}", class.name).into()).at(&class.name);
            }
            found.insert(class.name.as_str(), class);
        }
        Ok(Protocols(found))
    }

    /// The protocol that a class's base is, if it's one.
    fn of(&self, base: &Expr) -> Option<&'a ruff_python_ast::StmtClassDef> {
        self.0.get(base.as_name_expr()?.id.as_str()).copied()
    }

    /// The functions that a component imports: the static methods of protocols
    /// that no class is based on.
    fn imports(
        &self,
        body: &'a [Stmt],
        known: Known,
    ) -> Result<Vec<(HostFunction, &'a ruff_python_ast::StmtFunctionDef)>> {
        let classes = || body.iter().filter_map(Stmt::as_class_def_stmt);
        let used: HashSet<&str> = classes()
            .flat_map(|class| class.arguments.iter().flat_map(|a| &a.args))
            .filter_map(|base| Some(self.of(base)?.name.as_str()))
            .collect();
        let mut found = Vec::new();
        for class in classes() {
            let name = class.name.as_str();
            if !self.0.contains_key(name) || used.contains(name) {
                continue;
            }
            for def in class.body.iter().filter_map(Stmt::as_function_def_stmt) {
                if !is_static(def) {
                    continue;
                }
                let function =
                    imported(name, def, known).map_err(|e| e.within(&format!("in `{name}`")))?;
                found.push((function, def));
            }
        }
        Ok(found)
    }

    /// Checks that each class has the methods of the protocols it's based on.
    fn check(&self, body: &[Stmt], sigs: &Sigs, known: Known, host: &Host) -> Result<()> {
        let mut wanted = HashMap::new();
        for (name, protocol) in &self.0 {
            let mut methods = Vec::new();
            for def in protocol.body.iter().filter_map(Stmt::as_function_def_stmt) {
                let import = host.find(&format!("{name}.{}", def.name));
                if import.is_some_and(|f| f.imported) {
                    continue;
                }
                let sig = signature(def, Some(name), known)
                    .map_err(|e| e.within(&format!("in `{name}`")))?;
                methods.push((def.name.as_str(), sig));
            }
            wanted.insert(*name, methods);
        }
        for class in body.iter().filter_map(Stmt::as_class_def_stmt) {
            if self.0.contains_key(class.name.as_str()) {
                continue;
            }
            let bases = class.arguments.iter().flat_map(|a| &a.args);
            for protocol in bases.filter_map(|base| self.of(base)) {
                for (method, wants) in &wanted[protocol.name.as_str()] {
                    let skip = usize::from(!wants.is_static);
                    let shown = |sig: &Sig| format!("{method}{}", describe_own(sig, skip));
                    let has = sigs.get(&format!("{}.{method}", class.name));
                    let problem = match has {
                        None => format!("it has no `{}`", shown(wants)),
                        Some(has)
                            if has.is_static != wants.is_static
                                || has.ret != wants.ret
                                || has.params[skip..] != wants.params[skip..]
                                || has.names[skip..] != wants.names[skip..] =>
                        {
                            format!("`{}` should be `{}`", shown(has), shown(wants))
                        }
                        Some(_) => continue,
                    };
                    let message =
                        format!("`{}` isn't a `{}`: {problem}", class.name, protocol.name);
                    return Err(message.into()).at(&class.name);
                }
            }
        }
        Ok(())
    }
}

/// Reads what `compile` stored in a module's `torva` section.
pub(crate) fn signatures(wasm: &[u8]) -> Result<Signatures> {
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        if let wasmparser::Payload::CustomSection(c) = payload.map_err(|e| e.to_string())?
            && c.name() == SIGNATURES
        {
            let stubs = std::str::from_utf8(c.data()).map_err(|e| e.to_string())?;
            nesting::check(stubs)?;
            let parsed = ruff_python_parser::parse_module(stubs).map_err(|e| e.to_string())?;
            let names = class_names(&parsed.syntax().body);
            let names = &|n: &str| names.contains(n);
            let mut records = Vec::new();
            let mut exceptions = Exceptions::default();
            let mut functions = HashMap::new();
            let mut calls = Vec::new();
            let mut templates = Vec::new();
            for stmt in &parsed.syntax().body {
                let def = match stmt {
                    Stmt::FunctionDef(def) => def,
                    Stmt::ClassDef(class) if let Some(arguments) = &class.arguments => {
                        let [Expr::Name(base)] = &arguments.args[..] else {
                            return Err("an exception is listed wrongly".into());
                        };
                        let class = ExceptionClass {
                            name: class.name.to_string(),
                            base: base.id.to_string(),
                            own: !class.decorator_list.is_empty(),
                        };
                        check_exception(&class, &exceptions)?;
                        exceptions.add(class);
                        continue;
                    }
                    Stmt::ClassDef(class) => {
                        let mut record = Record::new(&generics::stubbed(class));
                        for field in &class.body {
                            match field {
                                Stmt::AnnAssign(a) => {
                                    let Expr::Name(n) = &*a.target else {
                                        return Err("a record field needs a name".into());
                                    };
                                    let ty = annotation(&a.annotation, names)?;
                                    record = record.field(n.id.as_str(), ty);
                                }
                                Stmt::Pass(_) => {}
                                _ => return Err("a record stub holds only fields".into()),
                            }
                        }
                        record.own = !class.decorator_list.is_empty();
                        records.push(Arc::new(record));
                        continue;
                    }
                    Stmt::Expr(e) => {
                        let shape = Shape::parse(&e.value, names);
                        templates.push(shape.ok_or("a t-string is listed wrongly")?);
                        continue;
                    }
                    _ => return Err("the `torva` section holds only stubs".into()),
                };
                let (name, sig) = (def.name.to_string(), read_signature(def, None, names)?);
                match def.decorator_list.first() {
                    None => {
                        functions.insert(name, sig);
                    }
                    // a class's `@staticmethod`
                    Some(mark) if let Some(class) = static_of(&mark.expression) => {
                        functions.insert(format!("{class}.{name}"), sig);
                    }
                    Some(mark) => {
                        let call = Call::parse(name, &sig, &mark.expression);
                        calls.push((call.ok_or("a host function is marked wrongly")?, sig));
                    }
                }
            }
            return Ok(Signatures {
                records,
                exceptions,
                functions,
                calls,
                templates,
            });
        }
    }
    Err("the module has no `torva` section of signatures".into())
}

fn is_static(def: &ruff_python_ast::StmtFunctionDef) -> bool {
    matches!(
        &def.decorator_list[..],
        [d] if matches!(&d.expression, Expr::Name(n) if n.id.as_str() == "staticmethod")
    )
}

/// The types that `a | b` names.
fn members(e: &Expr) -> Vec<&Expr> {
    match e {
        Expr::BinOp(b) if b.op == Operator::BitOr => [members(&b.left), members(&b.right)].concat(),
        e => vec![e],
    }
}

/// The function that a static method of the protocol `class` declares. As with
/// the host's functions, its parameters can be unions.
fn imported(
    class: &str,
    def: &ruff_python_ast::StmtFunctionDef,
    known: Known,
) -> Result<HostFunction> {
    let mut plain = def.clone();
    let mut choices = Vec::new();
    for p in &mut plain.parameters.args {
        let mut types = Vec::new();
        if let Some(e) = p.parameter.annotation.as_deref_mut()
            && annotation(e, known).is_err()
            && let all = members(e)
            && all.len() > 1
        {
            types = all
                .iter()
                .map(|e| annotation(e, known))
                .collect::<Result<_>>()?;
            let first = all[0].clone();
            *e = first;
        }
        choices.push(types);
    }
    let sig = signature(&plain, Some(class), known)?;
    let given = sig.names.iter().zip(&sig.params).zip(&sig.defaults);
    let params = given
        .zip(choices)
        .map(|(((name, ty), default), types)| Param {
            name: name.clone(),
            ty: ty.clone(),
            others: types.into_iter().skip(1).collect(),
            default: default.clone(),
        });
    let name = format!("{class}.{}", def.name);
    Ok(HostFunction::import(&name, params.collect(), sig.ret))
}

/// A function's signature, or a method's with `this` its class. A method can be
/// a `@staticmethod`.
fn signature(
    def: &ruff_python_ast::StmtFunctionDef,
    this: Option<&str>,
    known: Known,
) -> Result<Sig> {
    if def.is_async {
        return Err("`async def` is not supported in a program".into()).at(&def.name);
    }
    if let Some(params) = def.type_params.as_deref() {
        return Err("generic functions are not supported".into()).at(params);
    }
    if this.is_some() && is_static(def) {
        let sig = read_signature(def, None, known).at(&def.name)?;
        return Ok(Sig {
            is_static: true,
            ..sig
        });
    }
    if let Some(decorator) = def.decorator_list.first() {
        let but = if this.is_some() {
            ", except `@staticmethod`"
        } else {
            ""
        };
        return Err(format!("`{}`: decorators are not supported{but}", def.name).into())
            .at(decorator);
    }
    read_signature(def, this, known).at(&def.name)
}

fn read_signature(
    def: &ruff_python_ast::StmtFunctionDef,
    this: Option<&str>,
    known: Known,
) -> Result<Sig> {
    let p = &def.parameters;
    if !p.posonlyargs.is_empty()
        || !p.kwonlyargs.is_empty()
        || p.vararg.is_some()
        || p.kwarg.is_some()
    {
        return Err(format!(
            "`{}`: `*`, `**` and `/` parameters are not supported",
            def.name
        )
        .into());
    }
    let no_self = || {
        format!(
            "`{}` needs a `self` parameter, or `@staticmethod`",
            def.name
        )
    };
    if this.is_some() && p.args.is_empty() {
        return Err(no_self().into());
    }
    let mut params = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut defaults = Vec::new();
    for (i, p) in def.parameters.args.iter().enumerate() {
        let name = p.parameter.name.to_string();
        let default = match p.default.as_deref() {
            Some(e) => Some(
                literal(e)
                    .ok_or(
                        format!(
                            "the default of `{name}` must be a literal number, str, bool or None"
                        )
                        .into(),
                    )
                    .at(e)?,
            ),
            None => None,
        };
        if names.contains(&name) {
            return Err(format!("two parameters are named `{name}`").into()).at(p);
        }
        names.push(name);
        defaults.push(default);
        let ann = p.parameter.annotation.as_deref();
        if let Some(this) = this.filter(|_| i == 0 && ann.is_none()) {
            params.push(Type::Record(this.into()));
            continue;
        }
        let ty = annotation(
            ann.ok_or(format!("parameter `{}` needs a type", p.parameter.name).into())
                .at(p)?,
            known,
        )?;
        if i == 0 && this.is_some_and(|this| ty != Type::Record(this.into())) {
            return Err(no_self().into());
        }
        params.push(ty);
    }
    let ret = annotation(
        def.returns
            .as_deref()
            .ok_or(format!("`{}` needs a return type", def.name))?,
        known,
    )?;
    Ok(Sig {
        index: 0,
        params,
        ret,
        names,
        defaults,
        is_static: false,
    })
}

/// The value of a constant expression: a literal or a negated number.
fn literal(e: &Expr) -> Option<Value> {
    Some(match e {
        Expr::NumberLiteral(n) => match &n.value {
            Number::Int(i) => Value::Int(i.as_i64()?),
            Number::Float(f) => Value::Float(*f),
            Number::Complex { .. } => return None,
        },
        Expr::UnaryOp(u) if least_int(u) => Value::Int(i64::MIN),
        Expr::UnaryOp(u) if u.op == UnaryOp::USub => match literal(&u.operand)? {
            Value::Int(i) => Value::Int(i.checked_neg()?),
            Value::Float(f) => Value::Float(-f),
            _ => return None,
        },
        Expr::BooleanLiteral(b) => Value::Bool(b.value),
        Expr::StringLiteral(s) => Value::Str(s.value.to_str().into()),
        Expr::BytesLiteral(b) => Value::Bytes(b.value.bytes().collect()),
        Expr::NoneLiteral(_) => Value::None,
        Expr::Call(c) if matches!(&*c.func, Expr::Name(n) if n.id.as_str() == "Decimal") => {
            let ([arg], []) = (&c.arguments.args[..], &c.arguments.keywords[..]) else {
                return None;
            };
            match literal(arg)? {
                Value::Str(s) => Value::Decimal(s.parse().ok()?),
                Value::Int(i) => Value::Decimal(i.into()),
                _ => return None,
            }
        }
        _ => return None,
    })
}

/// Whether it's the one int whose digits, without the sign, are out of range.
fn least_int(u: &ruff_python_ast::ExprUnaryOp) -> bool {
    u.op == UnaryOp::USub
        && matches!(&*u.operand, Expr::NumberLiteral(n)
            if matches!(&n.value, Number::Int(i) if i.as_u64() == Some(1 << 63)))
}

/// Python source for a value `literal` gave.
fn literal_text(value: &Value) -> String {
    match value {
        Value::Int(i) => i.to_string(),
        // Python has no literal for infinity, but a big one overflows to it
        Value::Float(f) if f.is_infinite() => if *f > 0.0 { "1e999" } else { "-1e999" }.into(),
        Value::Float(f) => float_repr(*f),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Str(s) => {
            let mut text = String::new();
            str_repr(s, &mut text, usize::MAX);
            text
        }
        Value::Bytes(b) => {
            let mut text = String::new();
            bytes_repr(b, &mut text, usize::MAX);
            text
        }
        Value::Decimal(d) => format!("Decimal('{d}')"),
        _ => "None".into(),
    }
}

/// A field's default, if its value in the class gives one.
fn field_default(value: &Expr, imported: &HashSet<&'static str>) -> Result<Option<Value>> {
    const ALLOWED: &str = "a default must be a literal, or `field(default_factory=list)` or `dict`";
    let Expr::Call(call) = value else {
        return literal(value).map(Some).ok_or(ALLOWED.into());
    };
    if !matches!(&*call.func, Expr::Name(n) if n.id.as_str() == "field")
        || !call.arguments.args.is_empty()
    {
        return Err(ALLOWED.into());
    }
    if !imported.contains("field") {
        return Err("`field` needs `from dataclasses import field`".into());
    }
    match &*call.arguments.keywords {
        [] => Ok(None),
        [kw] => {
            let default = match (kw.arg.as_ref().map(|a| a.as_str()), &kw.value) {
                (Some("default"), value) => literal(value),
                (Some("default_factory"), Expr::Name(n)) => match n.id.as_str() {
                    "list" => Some(Value::List(Vec::new())),
                    "dict" => Some(Value::Dict(Vec::new())),
                    _ => None,
                },
                _ => None,
            };
            default.map(Some).ok_or(ALLOWED.into())
        }
        _ => Err(ALLOWED.into()),
    }
}

/// Reads a program's class, a `@dataclass` if it has fields: its fields as a record, after those of
/// its base, which is one of `hosts`, and its methods.
fn class<'a>(
    class: &'a ruff_python_ast::StmtClassDef,
    imported: &HashSet<&'static str>,
    hosts: &[Arc<Record>],
    protocols: &Protocols,
    known: Known,
) -> Result<(Record, Vec<&'a ruff_python_ast::StmtFunctionDef>)> {
    let decorated = matches!(
        &class.decorator_list[..],
        [d] if matches!(&d.expression, Expr::Name(n) if n.id.as_str() == "dataclass")
    );
    let mut record = Record::new(class.name.as_str());
    record.own = true;
    let arguments = class.arguments.as_deref().filter(|a| !a.is_empty());
    let mut base = None;
    let others = arguments.map(|a| (a, a.args.iter().filter(|e| protocols.of(e).is_none())));
    let others = others.map(|(a, others)| (a, others.collect::<Vec<_>>()));
    let others = others.filter(|(a, others)| !(others.is_empty() && a.keywords.is_empty()));
    if let Some((arguments, others)) = others {
        let ([Expr::Name(name)], []) = (&others[..], &arguments.keywords[..]) else {
            let message = "a class can only have one base, by its name, besides protocols";
            return Err(message.into()).at(arguments);
        };
        let found = hosts
            .iter()
            .find(|r| r.name == name.id.as_str() && r.name != record.name)
            .ok_or(
                format!(
                    "`{}` can't be a base: only exceptions and the host's classes can",
                    name.id
                )
                .into(),
            )
            .at(name)?;
        record.fields = found.fields.clone();
        record.defaults = found.defaults.clone();
        record.unset = found.unset.clone();
        record.base = Some(found.name.clone());
        let names = found.fields.iter().map(|(name, _)| name);
        let keywords = names.filter(|name| found.needs_keyword(name));
        record.keywords = keywords.cloned().collect();
        base = Some(found);
    }
    match base.filter(|base| base.transform.is_some()) {
        Some(base) => {
            if let Some(decorator) = class.decorator_list.first() {
                let message = format!(
                    "no decorator is needed: `{}` makes it a dataclass",
                    base.name
                );
                return Err(message.into()).at(decorator);
            }
        }
        None if base.is_none() && class.decorator_list.is_empty() => {
            if let Some(field) = class.body.iter().find(|s| s.is_ann_assign_stmt()) {
                return Err("a class with fields needs `@dataclass`".into()).at(field);
            }
            record.plain = true;
        }
        None if !decorated => {
            return Err(
                "a class needs `@dataclass`, without arguments, as its only decorator".into(),
            );
        }
        None if !imported.contains("dataclass") => {
            return Err("`@dataclass` needs `from dataclasses import dataclass`".into());
        }
        None => {}
    }
    let mut methods: Vec<&ruff_python_ast::StmtFunctionDef> = Vec::new();
    for stmt in &class.body {
        match stmt {
            Stmt::AnnAssign(a) => {
                let Expr::Name(n) = &*a.target else {
                    return Err("a field needs a name".into()).at(stmt);
                };
                let name = n.id.as_str();
                if let Some(base) = base.filter(|base| base.field_at(name).is_some()) {
                    let message = format!("`{}` already has a field `{name}`", base.name);
                    return Err(message.into()).at(stmt);
                }
                let ty = annotation(&a.annotation, known)
                    .map_err(|e| e.within(&format!("field `{name}`")))?;
                let default = match &a.value {
                    Some(value) => field_default(value, imported)
                        .at(&**value)
                        .map_err(|e| e.within(&format!("field `{name}`")))?,
                    None => None,
                };
                let positional = |r: &Record, n: &str| !r.needs_keyword(n) && !r.unset.contains(n);
                if base.and_then(|base| base.transform) == Some(true) {
                    record = record.keyword(name);
                }
                record = match default {
                    Some(default) => record.field_or(name, ty, default),
                    None if positional(&record, name)
                        && record.defaults.keys().any(|n| positional(&record, n)) =>
                    {
                        return Err(format!(
                            "field `{name}` without a default follows one with a default"
                        )
                        .into())
                        .at(stmt);
                    }
                    None => record.field(name, ty),
                };
            }
            Stmt::FunctionDef(def) if def.name.starts_with("__") => {
                return Err(format!("`{}`: special methods are not supported", def.name).into())
                    .at(&def.name);
            }
            Stmt::FunctionDef(def) => methods.push(def),
            Stmt::Pass(_) => {}
            Stmt::Expr(e) if matches!(&*e.value, Expr::StringLiteral(_)) => {}
            _ => return Err("a class holds only typed fields and methods".into()).at(stmt),
        }
    }
    if let Some(m) = methods
        .iter()
        .find(|m| record.field_at(m.name.as_str()).is_some())
    {
        return Err(format!("`{}` is both a field and a method", m.name).into()).at(&m.name);
    }
    Ok((record, methods))
}

/// What functions share: string literals, laid out after the constant text,
/// the types whose values they compare, the host functions they call and their
/// t-strings.
struct Pool {
    /// Whether the memory can pass 4 GiB.
    wide: bool,
    bytes: Vec<u8>,
    at: HashMap<Vec<u8>, i32>,
    /// The types with an equality function, numbered from `first_equal`.
    equals: Vec<Type>,
    first_equal: u32,
    /// Host functions and what they return, in the order of their numbers.
    calls: Vec<(Call, Type)>,
    /// T-strings, in the order of their numbers.
    templates: Vec<Shape>,
    /// Their numbers, by how they're written in the `torva` section.
    template_numbers: HashMap<String, usize>,
    /// The number of the t-string at each place in the source.
    template_at: HashMap<TextRange, usize>,
    source: String,
    /// Where the source's comments are.
    comments: Vec<TextRange>,
    /// The types found so far, if this is an analysis.
    notes: Option<Types>,
    /// How many instructions the functions before this one have.
    size: usize,
}

impl Pool {
    fn new(first_equal: u32, source: &str, comments: Vec<TextRange>, wide: bool) -> Self {
        Pool {
            wide,
            source: source.into(),
            comments,
            notes: None,
            size: 0,
            templates: Vec::new(),
            template_numbers: HashMap::new(),
            template_at: HashMap::new(),
            equals: Vec::new(),
            first_equal,
            calls: Vec::new(),
            bytes: TEXT_BYTES.to_vec(),
            at: HashMap::new(),
        }
    }

    /// Gives a pointer to `s` as a str.
    fn intern(&mut self, s: &str) -> i32 {
        self.intern_bytes(s.as_bytes())
    }

    /// Gives a pointer to `value` as a bytes.
    fn intern_bytes(&mut self, value: &[u8]) -> i32 {
        let mut bytes = (value.len() as u32).to_le_bytes().to_vec();
        bytes.extend(value);
        self.place(bytes)
    }

    fn decimal(&mut self, d: &decimal::Decimal) -> i32 {
        let (bytes, length) = d.encode();
        self.place(bytes[..length].to_vec())
    }

    /// Gives a pointer to those bytes, after a header as blocks have, for a
    /// str's hash.
    fn place(&mut self, bytes: Vec<u8>) -> i32 {
        if let Some(&at) = self.at.get(&bytes) {
            return at;
        }
        while !self.bytes.len().is_multiple_of(8) {
            self.bytes.push(0);
        }
        self.bytes.extend(heap::header(0, heap::LEAF));
        let at = TEXT as usize + self.bytes.len();
        let at = (if self.wide { at >> UNITS } else { at }) as i32;
        self.bytes.extend(&bytes);
        self.at.insert(bytes, at);
        at
    }

    /// What Python gives as an interpolation's `expression`: the text after its
    /// `{`, without comments or the whitespace at its end. (3.15 keeps that
    /// whitespace, and 3.14 doesn't.)
    fn expression(&self, e: &ruff_python_ast::InterpolatedElement) -> String {
        let mut text = String::new();
        let range = usize::from(e.start()) + 1..usize::from(e.end());
        for (i, c) in self.source[range.clone()].char_indices() {
            let at = ruff_text_size::TextSize::new((range.start + i) as u32);
            let before = self.comments.partition_point(|c| c.end() <= at);
            if self.comments.get(before).is_some_and(|c| c.contains(at)) {
                continue;
            }
            if at >= e.expression.end() && "!:}".contains(c) {
                break;
            }
            text.push(c);
        }
        let text = text.trim_end();
        text.replace("\r\n", "\n").replace('\r', "\n")
    }

    /// Compares the two `ty` on the stack as `==` does.
    fn equal(&mut self, base: u32, ty: &Type) -> Vec<I<'static>> {
        vec![match ty {
            Type::Float => I::F64Eq,
            // Python compares templates by identity
            Type::Bool | Type::Template => I::I32Eq,
            Type::Str | Type::Bytes => I::Call(base + STR_EQ),
            Type::Decimal => return vec![I::Call(base + DECIMAL_COMPARE), I::I32Eqz],
            Type::None => return vec![I::Drop, I::Drop, I::I32Const(1)],
            _ if ty.val() == ValType::I64 => I::I64Eq,
            _ => {
                let i = self.equals.iter().position(|t| t == ty);
                let i = i.unwrap_or_else(|| {
                    self.equals.push(ty.clone());
                    self.equals.len() - 1
                });
                I::Call(self.first_equal + i as u32)
            }
        }]
    }

    /// equal(a, b) -> whether two of a type held by pointer are equal.
    fn equal_fn(&mut self, base: u32, records: &Records, ty: &Type) -> Helper {
        use ValType::I32;
        // leaves the function with false if the bool on the stack is false
        let check = [
            I::I32Eqz,
            I::If(BlockType::Empty),
            I::I32Const(0),
            I::Return,
            I::End,
        ];
        // locals: an element of a 2, of b 3, the end of a's 4
        let mut body = vec![
            I::LocalGet(0),
            I::LocalGet(1),
            I::I32Eq,
            I::If(BlockType::Empty),
            I::I32Const(1),
            I::Return,
            I::End,
        ];
        match ty {
            Type::Optional(inner) => {
                for at in [0, 1] {
                    body.push(I::LocalGet(at));
                    body.extend([I::I32Eqz, I::I32Eqz]);
                    body.extend(check.clone());
                }
                for at in [0, 1] {
                    body.push(I::LocalGet(at));
                    if inner.boxed() {
                        body.extend([AT, inner.load(0)]);
                    }
                }
                body.extend(self.equal(base, inner));
            }
            Type::Record(r) => {
                for (i, (_, ty)) in records[r].fields.iter().enumerate() {
                    let load = ty.load(8 * i as u64);
                    body.extend([I::LocalGet(0), AT, load.clone(), I::LocalGet(1), AT, load]);
                    body.extend(self.equal(base, ty));
                    body.extend(check.clone());
                }
                body.push(I::I32Const(1));
            }
            Type::List(_) | Type::Dict(..) => {
                let size = match ty {
                    Type::List(elem) => elem.size() as i32,
                    _ => 16,
                };
                let len = I::I32Load(mem(0, 2));
                body.extend([
                    I::LocalGet(0),
                    AT,
                    len.clone(),
                    I::LocalGet(1),
                    AT,
                    len.clone(),
                    I::I32Eq,
                ]);
                body.extend(check.clone());
                body.extend([
                    I::LocalGet(0),
                    AT,
                    I::I32Load(mem(8, 2)),
                    AT,
                    I::LocalTee(2),
                    I::LocalGet(0),
                    AT,
                    len,
                    WIDEN,
                    I::I32Const(size),
                    WIDEN,
                    MUL,
                    ADD,
                    I::LocalSet(4),
                    I::LocalGet(1),
                    AT,
                    I::I32Load(mem(8, 2)),
                    AT,
                    I::LocalSet(3),
                    I::Block(BlockType::Empty),
                    I::Loop(BlockType::Empty),
                    I::LocalGet(2),
                    I::LocalGet(4),
                    EQ,
                    I::BrIf(1),
                ]);
                match ty {
                    Type::Dict(key, value) => {
                        body.extend([
                            I::LocalGet(1),
                            I::LocalGet(2),
                            I::I64Load(mem(0, 3)),
                            I::I32Const(key.key_kind().expect("checked key type")),
                            I::Call(base + DICT_GET),
                            I::LocalTee(3),
                        ]);
                        body.extend([EQZ, I::I32Eqz]);
                        body.extend(check.clone());
                        body.extend([I::LocalGet(2), value.load(8), I::LocalGet(3), value.load(0)]);
                        body.extend(self.equal(base, value));
                    }
                    Type::List(elem) => {
                        body.extend([I::LocalGet(2), elem.load(0), I::LocalGet(3), elem.load(0)]);
                        body.extend(self.equal(base, elem));
                    }
                    _ => unreachable!("matched above"),
                }
                body.extend(check);
                for at in [2, 3] {
                    body.extend([
                        I::LocalGet(at),
                        I::I32Const(size),
                        WIDEN,
                        ADD,
                        I::LocalSet(at),
                    ]);
                }
                body.extend([I::Br(0), I::End, I::End, I::I32Const(1)]);
            }
            _ => unreachable!("other types compare in place"),
        }
        helper(&[I32, I32], &[I32], &[ADDRESS; 3], body)
    }

    fn text_end(&self) -> u32 {
        (TEXT + self.bytes.len() as u32).next_multiple_of(8)
    }
}

/// Where a program defines a class, or a field of it.
type Place<'a> = &'a dyn Fn(&str, Option<&str>) -> Option<TextRange>;

/// Whether the host can give something this name.
fn nameable(name: &str) -> bool {
    identifier(name) && !name.starts_with("__") && !reserved(name)
}

fn reserved(name: &str) -> bool {
    RESERVED.contains(&name) || built_in(name)
}

fn identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Checks that an exception's name is free, and that it's based on one that's
/// built in or `before` it.
fn check_exception(class: &ExceptionClass, before: &Exceptions) -> std::result::Result<(), String> {
    let ExceptionClass { name, base, .. } = class;
    if !nameable(name) {
        return Err(format!("`{name}` can't name an exception"));
    }
    if before.get(name).is_some() {
        return Err(format!("two exceptions are named `{name}`"));
    }
    if !before.known(base) {
        return Err(format!(
            "`{name}` is based on `{base}`, which isn't an exception"
        ));
    }
    Ok(())
}

/// Checks the exceptions that the host gave.
fn check_exceptions(host: &Host, known: &Records) -> Result<()> {
    let mut before = Exceptions::default();
    for class in host.exceptions.all() {
        check_exception(class, &before)?;
        if known.contains_key(&class.name) || host.find(&class.name).is_some() {
            return Err(format!("the host gave `{}` twice", class.name).into());
        }
        before.add(class.clone());
    }
    Ok(())
}

/// Adds the program's exceptions to the host's.
fn own_exceptions(
    body: &[Stmt],
    given: &Host,
    protocols: &Protocols,
    imported: &HashSet<&'static str>,
) -> Result<Exceptions> {
    let mut names: HashMap<&str, usize> = HashMap::new();
    for s in body {
        let name = match s {
            Stmt::ClassDef(c) => c.name.as_str(),
            Stmt::FunctionDef(f) => f.name.as_str(),
            _ => continue,
        };
        *names.entry(name).or_default() += 1;
    }
    let mut known = given.exceptions.clone();
    for class in body.iter().filter_map(Stmt::as_class_def_stmt) {
        let name = class.name.as_str();
        let bases = class.arguments.iter().flat_map(|a| &a.args);
        let bases: Vec<_> = bases.filter_map(|e| e.as_name_expr()).collect();
        if !bases.iter().any(|base| known.known(&base.id)) {
            if known.get(name).is_some() {
                return Err(format!("`{name}` is an exception").into()).at(&class.name);
            }
            // as in Python, a class is there once it has been defined
            let later = bases.iter().find(|base| {
                let base = base.id.as_str();
                let defined = names.contains_key(base) && !protocols.0.contains_key(base);
                defined
                    && !given.records.iter().any(|r| r.name == base)
                    && body
                        .iter()
                        .filter_map(Stmt::as_class_def_stmt)
                        .any(|c| c.name.as_str() == base && c.range.start() > class.range.start())
            });
            if let Some(base) = later {
                let message = format!("`{}` has to be defined before `{name}`", base.id);
                return Err(message.into()).at(*base);
            }
            continue;
        }
        let arguments = class.arguments.as_deref().expect("it has a base");
        let ([Expr::Name(base)], [], None) = (
            &arguments.args[..],
            &arguments.keywords[..],
            &class.type_params,
        ) else {
            return Err("an exception can only have one base, by its name".into()).at(arguments);
        };
        raisable(&base.id, imported).at(base)?;
        if let Some(decorator) = class.decorator_list.first() {
            return Err("an exception has no decorator".into()).at(decorator);
        }
        for s in &class.body {
            let empty = match s {
                Stmt::Pass(_) => true,
                Stmt::Expr(e) => {
                    matches!(&*e.value, Expr::StringLiteral(_) | Expr::EllipsisLiteral(_))
                }
                _ => false,
            };
            if !empty {
                let message = "an exception only has a message: its class is only `pass`";
                return Err(message.into()).at(s);
            }
        }
        if names[name] > 1 {
            return Err(format!("`{name}` is defined twice").into()).at(&class.name);
        }
        let hosts = given.records.iter().any(|r| r.name == name)
            || given.find(name).is_some()
            || given.exceptions.get(name).is_some();
        if hosts {
            return Err(format!("`{name}` is the host's").into()).at(&class.name);
        }
        let found = ExceptionClass {
            name: name.into(),
            base: base.id.to_string(),
            own: true,
        };
        check_exception(&found, &known)
            .map_err(Error::from)
            .at(&class.name)?;
        known.add(found);
    }
    Ok(known)
}

/// Checks a type the host gave, or a program's once it knows its classes.
fn check_type(ty: &Type, known: &Records) -> std::result::Result<(), String> {
    match ty {
        Type::Optional(t) if t.accepts_none() => Err(format!("it can't be {t} | None")),
        Type::List(t) | Type::Optional(t) => check_type(t, known),
        Type::Dict(k, _) if k.key_kind().is_none() => Err(format!("{k} can't be a dict key")),
        Type::Dict(k, v) => check_type(k, known).and_then(|()| check_type(v, known)),
        Type::Record(used) if !known.contains_key(used) => {
            Err(format!("`{used}` isn't one of the records"))
        }
        Type::Exception => Err("it can't be an Exception".into()),
        _ => Ok(()),
    }
}

/// Checks that each record's name is free and its fields' types are known.
fn check_records(records: &[Arc<Record>], place: Place) -> Result<Records> {
    let mut known = Records::new();
    for r in records {
        if known.insert(r.name.clone(), r.clone()).is_some() {
            return Err(format!("two records are named `{}`", r.name).into());
        }
    }
    for r in records {
        if !nameable(generics::bare(&r.name)) {
            return Err(Error {
                message: format!("`{}` can't name a record", r.name),
                at: place(&r.name, None),
            });
        }
        let mut seen = HashSet::new();
        for (name, ty) in &r.fields {
            let fail = |message: String| {
                Err(Error {
                    message,
                    at: place(&r.name, Some(name)),
                })
            };
            if !identifier(name) || !seen.insert(name) {
                return fail(format!("`{}` can't have a field `{name}`", r.name));
            }
            if let Err(e) = check_type(ty, &known) {
                return fail(format!("`{}.{name}`: {e}", r.name));
            }
            if let Some(default) = r.defaults.get(name)
                && !conforms(default, ty, &known)
            {
                return fail(format!(
                    "the default of `{}.{name}` should be {ty}, not {default:?}",
                    r.name
                ));
            }
        }
    }
    Ok(known)
}

fn holds_template(ty: &Type) -> bool {
    match ty {
        Type::Template => true,
        Type::List(t) | Type::Optional(t) | Type::Dict(_, t) => holds_template(t),
        _ => false,
    }
}

/// Checks the type a host function returns.
pub(crate) fn check_result(
    name: &str,
    ty: &Type,
    known: &Records,
) -> std::result::Result<(), String> {
    check_type(ty, known).map_err(|e| format!("`{name}` returns: {e}"))?;
    if holds_template(ty) {
        return Err(format!("`{name}` can't return a Template"));
    }
    Ok(())
}

/// The types a parameter can have, as Python writes them.
pub(crate) fn choices(param: &Param) -> String {
    let types: Vec<_> = param.types().map(Type::to_string).collect();
    types.join(" | ")
}

/// Checks that each host function's name is free and its types are known.
fn check_functions(host: &Host, known: &Records) -> Result<()> {
    let mut names = HashSet::new();
    for f in &host.functions {
        let name = &f.name;
        if let Some((_, method)) = f.method().filter(|_| f.imported) {
            if !identifier(method) || method.starts_with("__") {
                return Err(format!("`{name}` can't name an imported function").into());
            }
        } else if let Some((class, method)) = f.method() {
            let record = known
                .get(class)
                .ok_or(format!("`{name}` is a method of an unknown class"))?;
            if !identifier(method) || method.starts_with("__") {
                return Err(format!("`{name}` can't name a host method").into());
            }
            if record.field_at(method).is_some() {
                return Err(format!("`{name}` is both a field and a method").into());
            }
            let this = f.params.first().map(|p| &p.ty);
            if !matches!(this, Some(Type::Record(r)) if r == class) {
                return Err(format!("`{name}` needs a `{class}` as its first parameter").into());
            }
        } else if !nameable(name) {
            return Err(format!("`{name}` can't name a host function").into());
        }
        if known.contains_key(name) || !names.insert(name) {
            return Err(format!("the host gave `{name}` twice").into());
        }
        match &f.returns {
            Returns::Always(ty) => check_result(name, ty, known)?,
            Returns::ByTemplate(_) => {
                if f.params.iter().filter(|p| p.ty == Type::Template).count() != 1 {
                    return Err(format!(
                        "`{name}` needs one Template parameter to decide what it returns"
                    )
                    .into());
                }
            }
        }
        let mut params = HashSet::new();
        for p in &f.params {
            let param = &p.name;
            if !identifier(param) || !params.insert(param) {
                return Err(format!("`{name}` can't have a parameter `{param}`").into());
            }
            for ty in p.types() {
                check_type(ty, known).map_err(|e| format!("`{param}` of `{name}`: {e}"))?;
                if holds_template(ty) && !p.others.is_empty() {
                    return Err(format!("`{param}` of `{name}` can only be a Template").into());
                }
            }
            if let Some(default) = &p.default
                && !p.types().any(|ty| conforms(default, ty, known))
            {
                return Err(format!(
                    "the default of `{param}` in `{name}` should be {}, not {default:?}",
                    choices(p)
                )
                .into());
            }
        }
    }
    Ok(())
}

type Parsed = ruff_python_parser::Parsed<ruff_python_ast::ModModule>;

fn comments(parsed: &Parsed) -> Vec<TextRange> {
    let tokens = parsed.tokens().iter();
    tokens
        .filter(|t| t.kind() == ruff_python_ast::token::TokenKind::Comment)
        .map(|t| t.range())
        .collect()
}

/// Refuses escapes of surrogates, such as `\ud800`. A program's strs are UTF-8,
/// which has none, and the parser replaces them with U+FFFD.
fn check_escapes(source: &str, parsed: &Parsed) -> Result<()> {
    for token in parsed.tokens() {
        let Some(flags) = token.string_flags() else {
            continue;
        };
        if flags.is_raw_string() {
            continue;
        }
        let text = &source[token.range()];
        let mut from = 0;
        while let Some(found) = text[from..].find('\\') {
            let at = from + found;
            let escape = &text[at + 1..];
            let digits = match escape.bytes().next() {
                Some(b'u') => 4,
                Some(b'U') => 8,
                _ => 0,
            };
            let code = escape.get(1..1 + digits);
            let code = code.and_then(|hex| u32::from_str_radix(hex, 16).ok());
            if code.is_some_and(|code| (0xd800..0xe000).contains(&code)) {
                let start = token.start() + TextSize::of(&text[..at]);
                let written = &text[at..at + 2 + digits];
                return Err(Error {
                    message: format!("a str can't hold the surrogate `{written}`"),
                    at: Some(TextRange::at(start, TextSize::of(written))),
                });
            }
            // past what's escaped, which may be a backslash
            from = at + 1 + escape.chars().next().map_or(0, char::len_utf8);
        }
    }
    Ok(())
}

/// The most instructions a function can have. A short program can ask for very
/// many, as each call writes out the defaults it leaves out, and Cranelift
/// takes about 1 KiB of the host's memory for each.
const FUNCTION_SIZE: usize = 250_000;
/// The most that a program's functions can have together.
const PROGRAM_SIZE: usize = 500_000;

/// Checks the size of a function, given that of those before it.
pub(crate) fn check_size(function: usize, before: usize) -> Result<()> {
    let (what, most) = if function > FUNCTION_SIZE {
        ("function", FUNCTION_SIZE)
    } else if before + function > PROGRAM_SIZE {
        ("program", PROGRAM_SIZE)
    } else {
        return Ok(());
    };
    Err(format!("the {what} is too long, as it takes over {most} WebAssembly instructions").into())
}

fn check_host(given: &Host) -> Result<()> {
    let known = check_records(&given.records, &|_, _| None)?;
    check_functions(given, &known)?;
    check_exceptions(given, &known)
}

/// The module's bytes and each exported function's signature. `wide` is
/// whether its memory can pass 4 GiB, which makes it slower.
pub(crate) fn compile(source: &str, given: &Host, wide: bool) -> Result<(Vec<u8>, Sigs)> {
    check_host(given)?;
    nesting::check(source)?;
    let parsed = ruff_python_parser::parse_module(source)?;
    check_escapes(source, &parsed)?;
    let comments = comments(&parsed);
    compile_module(source, parsed.syntax(), comments, given, wide, None)
}

/// What an analysis finds.
#[derive(Default)]
pub(crate) struct Notes {
    /// Each expression's type, or a function's signature, by where it is.
    pub types: Types,
    pub classes: Vec<Class>,
}

/// By start, then end.
type Types = BTreeMap<(u32, u32), String>;

/// A class that a program can use, with its types and signatures as Python
/// writes them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Class {
    pub name: String,
    pub fields: Vec<(String, String)>,
    /// Such as `("greet", "(times: int = ...) -> str")`.
    pub methods: Vec<(String, String)>,
    /// Those that are called on the class itself.
    pub static_methods: Vec<(String, String)>,
}

/// Compiles a program only for its types, going on past what's wrong with it.
/// An error is about what the host gave.
pub(crate) fn analyze(source: &str, given: &Host) -> Result<Notes> {
    check_host(given)?;
    if nesting::check(source).is_err() {
        return Ok(Notes::default());
    }
    let options = ruff_python_parser::ParseOptions::from(ruff_python_parser::Mode::Module);
    let parsed = ruff_python_parser::parse_unchecked(source, options);
    let parsed = parsed.try_into_module().expect("parsed as a module");
    let comments = comments(&parsed);
    let mut module = parsed.into_syntax();
    // the rest is wrong, and compiling again without each would take long
    module.body.retain(|s| {
        matches!(
            s,
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) | Stmt::ImportFrom(_) | Stmt::Import(_)
        )
    });
    loop {
        let mut notes = Notes::default();
        let compiled = compile_module(
            source,
            &module,
            comments.clone(),
            given,
            false,
            Some(&mut notes),
        );
        let Err(e) = compiled else {
            return Ok(notes);
        };
        // it's not in a function's body, so go on without what it's in
        let within = |s: &Stmt| e.at.is_some_and(|at| s.range().contains_range(at));
        match module.body.iter().position(within) {
            Some(i) => {
                // only the field or method it's in, if it's in one, or else what
                // the class is based on, which it may not have all of yet
                if let Stmt::ClassDef(class) = &mut module.body[i] {
                    if let Some(j) = class.body.iter().position(within) {
                        class.body.remove(j);
                        continue;
                    }
                    if class.arguments.take().is_some() {
                        continue;
                    }
                }
                module.body.remove(i);
            }
            None => return Ok(Notes::default()),
        }
    }
}

/// A function's signature, given each parameter's name, type and whether it has
/// a default.
fn describe<'a>(
    params: impl Iterator<Item = (&'a str, String, bool)>,
    ret: impl fmt::Display,
) -> String {
    let params: Vec<_> = params
        .map(|(name, ty, default)| format!("{name}: {ty}{}", if default { " = ..." } else { "" }))
        .collect();
    format!("({}) -> {ret}", params.join(", "))
}

fn describe_own(sig: &Sig, skip: usize) -> String {
    let params = sig.names.iter().zip(&sig.params).zip(&sig.defaults);
    let params = params.map(|((n, ty), default)| (n.as_str(), ty.to_string(), default.is_some()));
    describe(params.skip(skip), &sig.ret)
}

fn describe_host(f: &HostFunction, skip: usize, ret: Option<&Type>) -> String {
    let params = f.params.iter().skip(skip);
    let params = params.map(|p| (p.name.as_str(), choices(p), p.default.is_some()));
    match (ret, &f.returns) {
        (Some(ty), _) | (None, Returns::Always(ty)) => describe(params, ty),
        // which depends on the t-string
        (None, Returns::ByTemplate(_)) => describe(params, "..."),
    }
}

fn describe_classes(records: &[Arc<Record>], sigs: &Sigs, host: &Host) -> Vec<Class> {
    let own = |r: &Record, is_static: bool| {
        let found = sigs.iter().filter_map(|(name, sig)| {
            let (class, method) = name.split_once('.')?;
            let skip = usize::from(!is_static);
            (class == r.name && sig.is_static == is_static)
                .then(|| (method.to_string(), describe_own(sig, skip)))
        });
        found.collect::<BTreeMap<_, _>>()
    };
    let describe = |r: &Arc<Record>| {
        let mut methods = own(r, false);
        for f in &host.functions {
            if let Some((class, method)) = f.method()
                && (class == r.name || r.base.as_deref() == Some(class))
            {
                let signature = || describe_host(f, 1, None);
                methods.entry(method.to_string()).or_insert_with(signature);
            }
        }
        let fields = r.fields.iter();
        Class {
            name: r.name.clone(),
            fields: fields.map(|(n, ty)| (n.clone(), ty.to_string())).collect(),
            methods: methods.into_iter().collect(),
            static_methods: own(r, true).into_iter().collect(),
        }
    };
    let mut classes: Vec<_> = records.iter().map(describe).collect();
    let mut imported: BTreeMap<&str, BTreeMap<String, String>> = BTreeMap::new();
    for f in host.functions.iter().filter(|f| f.imported) {
        let Some((class, name)) = f.method() else {
            continue;
        };
        let functions = imported.entry(class).or_default();
        if f.refused.is_none() {
            functions.insert(name.into(), describe_host(f, 0, None));
        }
    }
    classes.extend(imported.into_iter().map(|(name, functions)| Class {
        name: name.into(),
        fields: Vec::new(),
        methods: Vec::new(),
        static_methods: functions.into_iter().collect(),
    }));
    classes
}

/// A function as the `torva` section has it.
fn stub(name: &str, sig: &Sig) -> String {
    let typed = sig.names.iter().zip(&sig.params).zip(&sig.defaults);
    let typed = typed.map(|((n, t), default)| match default {
        Some(default) => format!("{n}: {t} = {}", literal_text(default)),
        None => format!("{n}: {t}"),
    });
    let typed: Vec<_> = typed.collect();
    format!("def {name}({}) -> {}: ...\n", typed.join(", "), sig.ret)
}

/// Compiles a parsed program, or if it's given `notes`, fills those in without
/// making a module, and goes on past errors in functions' bodies.
fn compile_module(
    source: &str,
    module: &ruff_python_ast::ModModule,
    comments: Vec<TextRange>,
    given: &Host,
    wide: bool,
    notes: Option<&mut Notes>,
) -> Result<(Vec<u8>, Sigs)> {
    let records = &given.records;
    let expanded = generics::expand(module)?;
    let module = expanded.as_ref().unwrap_or(module);
    let mut imported = HashSet::new();
    // what the host found, by its name
    let mut resolved: BTreeMap<&str, (&str, Vec<HostFunction>, TextRange)> = BTreeMap::new();
    for stmt in &module.body {
        match stmt {
            Stmt::ImportFrom(i) => {
                let from = i.module.as_ref().map(|m| m.as_str()).unwrap_or("");
                if i.level > 0 {
                    return Err("relative imports are not supported".into()).at(i);
                }
                for alias in &i.names {
                    if alias.asname.is_some() {
                        return Err("`import ... as` is not supported".into()).at(alias);
                    }
                    let name = alias.name.as_str();
                    if let Some((_, _, known)) =
                        IMPORTABLE.iter().find(|(m, n, _)| *m == from && *n == name)
                    {
                        imported.insert(*known);
                        continue;
                    }
                    let own = IMPORTABLE.iter().any(|(m, _, _)| *m == from);
                    let found = match &given.resolver {
                        Some(resolver) if !own => (resolver.0)(from, name).map_err(Error::from),
                        _ => Ok(None),
                    };
                    let found = found
                        .at(alias)?
                        .ok_or(format!("can't import `{name}` from `{from}`").into())
                        .at(alias)?;
                    if !nameable(name) {
                        return Err(format!("`{name}` can't be imported").into()).at(alias);
                    }
                    let before = resolved.insert(name, (from, found, alias.range()));
                    if before.is_some_and(|(module, _, _)| module != from) {
                        return Err(format!("`{name}` is imported twice").into()).at(alias);
                    }
                }
            }
            Stmt::Import(i) => {
                for alias in &i.names {
                    if alias.name.as_str() != "time" || alias.asname.is_some() {
                        return Err(format!("can't import `{}`", alias.name).into()).at(alias);
                    }
                    imported.insert("time");
                }
            }
            _ => {}
        }
    }
    let hosts: HashSet<_> = records.iter().map(|r| r.name.clone()).collect();
    let given_records = records;
    let mut records = records.to_vec();
    let protocols = Protocols::find(&module.body, &imported)?;
    let mut names = class_names(&module.body);
    let exceptions = own_exceptions(&module.body, given, &protocols, &imported)?;
    names.retain(|name| !protocols.0.contains_key(name.as_str()) && exceptions.get(name).is_none());
    names.extend(hosts.iter().cloned());
    let is_class = &|n: &str| names.contains(n);
    let mut methods = Vec::new();
    for stmt in &module.body {
        let Stmt::ClassDef(c) = stmt else {
            continue;
        };
        if protocols.0.contains_key(c.name.as_str()) || exceptions.get(&c.name).is_some() {
            continue;
        }
        if given.find(&c.name).is_some() {
            return Err(format!("`{}` is a host function", c.name).into()).at(&c.name);
        }
        let (mut record, defs) = class(c, &imported, given_records, &protocols, is_class)
            .at(&c.name)
            .map_err(|e| e.within(&format!("in `{}`", c.name)))?;
        // a class the host defines too gains the program's defaults and methods
        let same = records.iter().position(|r| r.name == record.name);
        if methods
            .iter()
            .any(|(r, _): &(Arc<Record>, _)| r.name == record.name)
        {
            return Err(format!("`{}` is defined twice", c.name).into()).at(&c.name);
        }
        if let Some(i) = same {
            let hosts = &records[i];
            // an analysis has the program's fields, which are what's being edited
            if **hosts != record && notes.is_none() {
                return Err(format!("`{}` doesn't match the host's fields", c.name).into())
                    .at(&c.name);
            }
            record.kw_only = hosts.kw_only;
            record.keywords = hosts.keywords.clone();
            record.unset = hosts.unset.clone();
            for (name, default) in &hosts.defaults {
                if record.base.is_some() || record.unset.contains(name) {
                    let default = || default.clone();
                    record.defaults.entry(name.clone()).or_insert_with(default);
                }
            }
        }
        let record = Arc::new(record);
        match same {
            Some(i) => records[i] = record.clone(),
            None => records.push(record.clone()),
        }
        methods.push((record, defs));
    }
    let known = check_records(&records, &|class, field| {
        let class = module.body.iter().find_map(|s| match s {
            Stmt::ClassDef(c) if c.name.as_str() == class => Some(c),
            _ => None,
        })?;
        let Some(field) = field else {
            return Some(class.name.range());
        };
        class.body.iter().find_map(|s| match s {
            Stmt::AnnAssign(a) if matches!(&*a.target, Expr::Name(n) if n.id.as_str() == field) => {
                Some(a.range())
            }
            _ => None,
        })
    })?;
    let mut extended = given.clone();
    extended.exceptions = exceptions;
    if given.imports {
        for (function, def) in protocols.imports(&module.body, is_class)? {
            extended = extended.function(function);
            check_functions(&extended, &known).at(&def.name)?;
        }
    }
    for (name, (_, found, at)) in resolved {
        let defines = |s: &Stmt| match s {
            Stmt::ClassDef(c) => c.name.as_str() == name,
            Stmt::FunctionDef(f) => f.name.as_str() == name,
            _ => false,
        };
        if known.contains_key(name) || module.body.iter().any(defines) {
            return Err(format!("`{name}` is both imported and defined").into()).at(&at);
        }
        extended = found.into_iter().fold(extended, Host::function);
        check_functions(&extended, &known).at(&at)?;
    }
    let given = &extended;
    let base = IMPORTS;

    let mut defs = Vec::new();
    let mut sigs = HashMap::new();
    let mut stubs = String::new();
    for r in &records {
        if !hosts.contains(&r.name) {
            stubs.push_str("@dataclass\n");
        }
        stubs.push_str(&format!("class {}:\n", r.name));
        for (name, ty) in &r.fields {
            stubs.push_str(&format!("    {name}: {ty}\n"));
        }
        if r.fields.is_empty() {
            stubs.push_str("    pass\n");
        }
    }
    for ExceptionClass { name, base, own } in given.exceptions.all() {
        let mark = if *own { "@own\n" } else { "" };
        stubs.push_str(&format!("{mark}class {name}({base}):\n    pass\n"));
    }
    for stmt in &module.body {
        let def = match stmt {
            Stmt::FunctionDef(def) => def,
            Stmt::ImportFrom(_) | Stmt::Import(_) | Stmt::ClassDef(_) => continue,
            Stmt::Expr(e) if matches!(&*e.value, Expr::StringLiteral(_)) => continue,
            _ => {
                return Err(
                    "only functions, classes and imports are allowed at the top level".into(),
                )
                .at(stmt);
            }
        };
        if def.name.starts_with("__") {
            return Err(format!("`{}`: names starting `__` are reserved", def.name).into())
                .at(&def.name);
        }
        // `memory` is what WASI needs the module's memory to be exported as
        if def.name.as_str() == "memory" || reserved(&def.name) {
            return Err(format!("a function can't be named `{}`", def.name).into()).at(&def.name);
        }
        if given.find(&def.name).is_some() {
            return Err(format!("`{}` is a host function", def.name).into()).at(&def.name);
        }
        if known.contains_key(def.name.as_str()) || given.exceptions.get(&def.name).is_some() {
            return Err(format!("`{}` is a class", def.name).into()).at(&def.name);
        }
        let mut sig = signature(def, None, is_class)?;
        sig.check_defaults(&def.name, def, &known)?;
        stubs.push_str(&stub(&def.name, &sig));
        sig.index = base + HELPERS + defs.len() as u32;
        if sigs.insert(def.name.to_string(), sig).is_some() {
            return Err(format!("`{}` is defined twice", def.name).into()).at(&def.name);
        }
        defs.push((def.name.to_string(), def));
    }
    let exported = defs.len();
    for (record, methods) in &methods {
        for def in methods {
            let name = format!("{}.{}", record.name, def.name);
            let inherited = |base| given.find(&format!("{base}.{}", def.name)).is_some();
            if given.find(&name).is_some() || record.base.as_ref().is_some_and(inherited) {
                return Err(format!("`{name}` is a host method").into()).at(&def.name);
            }
            let mut sig = signature(def, Some(&record.name), is_class)
                .map_err(|e| e.within(&format!("in `{}`", record.name)))?;
            sig.check_defaults(&name, def, &known)?;
            if sig.is_static {
                let stub = stub(&def.name, &sig);
                stubs.push_str(&format!("@static.{}\n{stub}", record.name));
            }
            sig.index = base + HELPERS + defs.len() as u32;
            if sigs.insert(name.clone(), sig).is_some() {
                return Err(format!("`{name}` is defined twice").into()).at(&def.name);
            }
            defs.push((name, def));
        }
    }
    protocols.check(&module.body, &sigs, is_class, given)?;

    let mut types = TypeSection::new();
    let mut functions = FunctionSection::new();
    let mut code = CodeSection::new();
    let mut exports = ExportSection::new();
    let mut imports = ImportSection::new();
    types.ty().function([ValType::I32, ValType::I32], []);
    types.ty().function([], [ValType::I32, ValType::I32]);
    let mut tags = TagSection::new();
    tags.tag(TagType {
        kind: TagKind::Exception,
        func_type_idx: TAG_TYPE,
    });
    // each function's parameters and results
    let mut signatures = roots::Signatures::new();
    {
        use ValType::{F64, I32, I64};
        for (module, name, params, results) in [
            (
                "wasi_snapshot_preview1",
                "fd_write",
                &[I32; 4][..],
                &[I32][..],
            ),
            (
                "wasi_snapshot_preview1",
                "clock_time_get",
                &[I32, I64, I32],
                &[I32],
            ),
            ("torva", "format_float", &[F64, I32], &[I32]),
            ("torva", "datetime_new", &[I64; 7], &[I64]),
            ("torva", "datetime_field", &[I64, I32], &[I64]),
            ("torva", "format_time", &[I64, I32, I32], &[I32]),
            ("torva", "format", &[I32, I64, I32], &[I32]),
            ("torva", "repr", &[I32, I64], &[I32]),
            ("torva", "call", &[I32, I32], &[I32]),
            ("torva", "decimal", &[I32; 4], &[I32]),
            ("torva", "decimal_new", &[I32], &[I32]),
            ("torva", "decimal_to", &[I32, I32], &[I64]),
            ("torva", "room", &[I64], &[]),
            ("torva", "resize", &[I32, I64], &[I32]),
            ("torva", "release", &[I64, I64], &[]),
            ("torva", "collect", &[I32, I32], &[]),
            ("torva", "wall_time", &[], &[I64]),
            ("torva", "split", &[I32, I32], &[I32]),
            ("torva", "join", &[I32, I32], &[I32]),
            ("torva", "bytes", &[I32, I32, I32], &[I32]),
        ] {
            imports.import(module, name, EntityType::Function(types.len()));
            signatures.push((params.to_vec(), results.to_vec()));
            types
                .ty()
                .function(params.iter().copied(), results.iter().copied());
        }
    }
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("__heap", ExportKind::Global, HEAP);
    exports.export("__end", ExportKind::Global, END);
    exports.export("__freed", ExportKind::Global, FREED);
    exports.export("__seed", ExportKind::Global, SEED);
    exports.export("__seed2", ExportKind::Global, SEED2);
    exports.export("__due", ExportKind::Global, DUE);

    let add = |(params, results, locals, body): Helper,
               types: &mut TypeSection,
               functions: &mut FunctionSection,
               code: &mut CodeSection| {
        let encoded = |types: Vec<ValType>| types.into_iter().map(|ty| encode_type(ty, wide));
        functions.function(types.len());
        types.ty().function(encoded(params), encoded(results));
        let mut f = Function::new(encoded(locals).map(|ty| (1, ty)));
        for i in &body {
            encode(&mut f, i, wide);
        }
        f.instruction(&I::End);
        code.function(&f);
    };
    for helper in helpers(base, wide) {
        signatures.push((helper.0.clone(), helper.1.clone()));
        add(helper, &mut types, &mut functions, &mut code);
    }
    let first_equal = base + HELPERS + defs.len() as u32;
    let mut pool = Pool::new(first_equal, source, comments, wide);
    pool.notes = notes.is_some().then(Types::new);
    let mut bodies = Vec::new();
    let mut exported_as = Vec::new();
    for (i, (name, def)) in defs.iter().enumerate() {
        let sig = &sigs[name];
        functions.function(types.len());
        let params: Vec<_> = sig.params.iter().map(Type::val).collect();
        types.ty().function(params.clone(), [sig.ret.val()]);
        signatures.push((params, vec![sig.ret.val()]));
        let mut f = FnCtx::new(&sigs, sig, base, &imported, &known, given, &mut pool);
        for (p, ty) in def.parameters.args.iter().zip(&sig.params) {
            let local = f.locals.len() as u32;
            f.locals
                .insert(p.parameter.name.to_string(), (local, ty.clone()));
            f.note_plain(local, ty);
            f.note(&p.parameter.name, || ty.to_string());
        }
        f.note(&def.name, || describe_own(sig, 0));
        let mut built = Built::default();
        built.visit_body(&def.body);
        f.built = built.0;
        f.block(&def.body)
            .map_err(|e| e.within(&format!("in `{name}`")))?;
        if !f.flow.dead && !sig.ret.accepts_none() && notes.is_none() {
            let message = format!("`{name}` can end without returning {}", sig.ret);
            return Err(message.into()).at(&def.name);
        }
        f.code.push(if sig.ret.accepts_none() {
            I::I32Const(0)
        } else {
            I::Unreachable
        });
        f.code.push(I::End);
        let body = f.finish();
        pool.size += body.body.len();
        bodies.push(body);
        if i < exported || sig.is_static {
            exported_as.push((name, i));
        }
    }
    if let Some(notes) = notes {
        notes.types = pool.notes.take().unwrap_or_default();
        notes.classes = describe_classes(&records, &sigs, given);
        return Ok((Vec::new(), sigs));
    }
    // comparing one type can need another's function
    let mut equals = Vec::new();
    let mut next = 0;
    while let Some(ty) = pool.equals.get(next).cloned() {
        let helper = pool.equal_fn(base, &known, &ty);
        signatures.push((helper.0.clone(), helper.1.clone()));
        equals.push(helper);
        next += 1;
    }
    // the stack of roots is between the text and the heap
    let stack = pool.text_end();
    let first = base + HELPERS;
    let returns = errors::add(&mut bodies, first, base + RAISE, &signatures);
    let collects = roots::add(&mut bodies, first, base, &signatures, stack).map_err(|(i, e)| {
        let (name, def) = &defs[i];
        let at = e.at.unwrap_or(def.name.range());
        Error {
            at: Some(at),
            ..e.within(&format!("in `{name}`"))
        }
    })?;
    for body in bodies {
        let locals = body.locals.iter().map(|&ty| (1, encode_type(ty, wide)));
        let mut f = Function::new(locals);
        for i in &body.body {
            encode(&mut f, i, wide);
        }
        code.function(&f);
    }
    let mut next = first_equal + equals.len() as u32;
    for helper in equals {
        add(helper, &mut types, &mut functions, &mut code);
    }
    for (name, i) in exported_as {
        let mut index = first + i as u32;
        if returns[i] {
            let helper = errors::export(index, base + RAISE, &signatures);
            add(helper, &mut types, &mut functions, &mut code);
            index = next;
            next += 1;
        }
        exports.export(name, ExportKind::Func, index);
    }
    let heap = stack as u64 + if collects { STACK as u64 } else { 0 };

    for shape in &pool.templates {
        stubs.push_str(&format!("{shape}\n"));
    }
    for (call, ret) in &pool.calls {
        let f = given.find(&call.name).expect("only the host's functions");
        let name = f.method().map_or(&*f.name, |(_, name)| name);
        let params: Vec<_> = f
            .params
            .iter()
            .zip(&call.params)
            .map(|(p, ty)| format!("{}: {ty}", p.name))
            .collect();
        stubs.push_str(&format!(
            "{}\ndef {name}({}) -> {ret}: ...\n",
            call.mark(),
            params.join(", "),
        ));
    }

    let mut memories = MemorySection::new();
    let pages = heap.div_ceil(1 << 16);
    memories.memory(MemoryType {
        minimum: pages,
        maximum: None,
        memory64: wide,
        shared: false,
        page_size_log2: None,
    });
    let mut globals = GlobalSection::new();
    // in the order of HEAP, END, FREED, SEED and SEED2
    for start in [heap as i64, (pages as i64) << 16, 0, 0, 0] {
        globals.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i64_const(start),
        );
    }
    // and DUE, TOP, ERROR and MESSAGE
    for start in [0, stack as i32, 0, 0] {
        globals.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(start),
        );
    }
    if collects {
        // which says that the memory has a stack of roots
        exports.export("__stack", ExportKind::Global, TOP);
    }
    let mut elements = ElementSection::new();
    elements.declared(Elements::Functions(Cow::Borrowed(&[base + RAISE])));
    let mut data = DataSection::new();
    let text = if wide {
        ConstExpr::i64_const(TEXT as i64)
    } else {
        ConstExpr::i32_const(TEXT as i32)
    };
    data.active(0, &text, pool.bytes.iter().copied());

    let mut out = Module::new();
    out.section(&types)
        .section(&imports)
        .section(&functions)
        .section(&memories)
        .section(&tags)
        .section(&globals)
        .section(&exports)
        .section(&elements)
        .section(&code)
        .section(&data)
        .section(&CustomSection {
            name: Cow::Borrowed(SIGNATURES),
            data: Cow::Borrowed(stubs.as_bytes()),
        });
    Ok((out.finish(), sigs))
}

/// Whether `name` is an exception that's imported, if it needs to be.
fn raisable(name: &str, imported: &HashSet<&'static str>) -> Result<()> {
    if name == "InvalidOperation" && !imported.contains(name) {
        return Err(format!("`{name}` needs `from decimal import {name}`").into());
    }
    Ok(())
}

/// Whether a name is a class.
type Known<'a> = &'a dyn Fn(&str) -> bool;

/// The classes a module defines.
fn class_names(body: &[Stmt]) -> HashSet<String> {
    body.iter()
        .filter_map(|s| match s {
            Stmt::ClassDef(c) => Some(generics::stubbed(c)),
            _ => None,
        })
        .collect()
}

/// Reads a type as `Type` displays it.
pub(crate) fn parse_type(text: &str, known: Known) -> Result<Type> {
    // programs ask for these often, and parsing is slow
    if let Some(ty) = named(text, known) {
        return Ok(ty);
    }
    nesting::check(text).map_err(|(message, _)| message)?;
    let parsed = ruff_python_parser::parse_expression(text).map_err(|e| e.to_string())?;
    // `text` isn't the program, so a place in it means nothing there
    annotation(parsed.expr(), known).map_err(|e| e.message.into())
}

/// The type that's just a name.
fn named(name: &str, known: Known) -> Option<Type> {
    Some(match name {
        "int" => Type::Int,
        "float" => Type::Float,
        "bool" => Type::Bool,
        "str" => Type::Str,
        "bytes" => Type::Bytes,
        "datetime" => Type::DateTime,
        "timedelta" => Type::TimeDelta,
        "date" => Type::Date,
        "Decimal" => Type::Decimal,
        "Template" => Type::Template,
        other if known(other) => Type::Record(other.into()),
        _ => return None,
    })
}

fn annotation(e: &Expr, known: Known) -> Result<Type> {
    read_annotation(e, known).at(e)
}

fn read_annotation(e: &Expr, known: Known) -> Result<Type> {
    let annotation = |e| annotation(e, known);
    match e {
        Expr::NoneLiteral(_) => Ok(Type::None),
        // quoted, as a class not yet defined had to be before Python 3.14
        Expr::StringLiteral(s) => parse_type(s.value.to_str(), known),
        Expr::BinOp(b) if b.op == Operator::BitOr => {
            let inner = match (&*b.left, &*b.right) {
                (t, Expr::NoneLiteral(_)) | (Expr::NoneLiteral(_), t) => annotation(t)?,
                _ => return Err("the only unions supported are `T | None`".into()),
            };
            Ok(if inner.accepts_none() {
                inner
            } else {
                Type::Optional(Box::new(inner))
            })
        }
        Expr::Name(n) => {
            let name = n.id.as_str();
            named(name, known).ok_or_else(|| format!("unsupported type `{name}`").into())
        }
        Expr::Subscript(s) => match (&*s.value, &*s.slice) {
            (Expr::Name(n), elem) if n.id.as_str() == "list" => {
                Ok(Type::List(Box::new(annotation(elem)?)))
            }
            (Expr::Name(n), Expr::Tuple(t)) if n.id.as_str() == "dict" && t.elts.len() == 2 => {
                let key = annotation(&t.elts[0])?;
                if key.key_kind().is_none() {
                    return Err(format!(
                        "dict keys must be int, bool, str, bytes, date, datetime or timedelta, not {key}"
                    )
                    .into());
                }
                Ok(Type::Dict(Box::new(key), Box::new(annotation(&t.elts[1])?)))
            }
            (Expr::Name(n), arguments) => {
                let arguments = match arguments {
                    Expr::Tuple(t) => &t.elts[..],
                    one => std::slice::from_ref(one),
                };
                let names = arguments
                    .iter()
                    .map(|e| Some(e.as_name_expr()?.id.as_str()));
                let names: Vec<_> = names.collect::<Option<_>>().ok_or("unsupported type")?;
                let name = generics::full(&n.id, names.into_iter());
                named(&name, known).ok_or_else(|| format!("unsupported type `{name}`").into())
            }
            _ => Err("unsupported type".into()),
        },
        _ => Err("unsupported type".into()),
    }
}

fn field_of(record: &Record, name: &str) -> Result<(u64, Type)> {
    record
        .field_at(name)
        .map(|(offset, ty)| (offset, ty.clone()))
        .ok_or(format!("{} has no field `{name}`", record.name).into())
}

/// The format spec of `{x:spec}`, as written.
fn format_spec(e: &ruff_python_ast::InterpolatedElement) -> Result<String> {
    if e.debug_text.is_some() {
        return Err("`{x=}` is not supported".into());
    }
    let mut spec = String::new();
    for part in e.format_spec.iter().flat_map(|s| s.elements.iter()) {
        match part {
            InterpolatedStringElement::Literal(l) => spec.push_str(&l.value),
            InterpolatedStringElement::Interpolation(_) => {
                return Err("a format spec can't contain `{}`".into());
            }
        }
    }
    Ok(spec)
}

/// A function's parameters, results, other locals and body.
pub(crate) type Helper = (Vec<ValType>, Vec<ValType>, Vec<ValType>, Vec<I<'static>>);

/// How a dict's keys are hashed, in the program and in the host: by SipHash-1-3
/// with a secret seed, random for each call. Otherwise, keys could be chosen to
/// collide, and take a dict quadratic time to make.
pub(crate) fn hash(seed: [u64; 2], key: &[u8]) -> u32 {
    SipHasher13::new_with_keys(seed[0], seed[1]).hash(key) as u32
}

/// A str's or bytes', of as many bits as its block's header has room for.
pub(crate) fn hash_bytes(seed: [u64; 2], key: &[u8]) -> u32 {
    hash(seed, key) & (u32::MAX >> heap::KIND_BITS)
}

fn helper(
    params: &[ValType],
    results: &[ValType],
    locals: &[ValType],
    body: impl Into<Vec<I<'static>>>,
) -> Helper {
    (
        params.to_vec(),
        results.to_vec(),
        locals.to_vec(),
        body.into(),
    )
}

/// `fmod(a, b)`, C's remainder, which is exact, for a `b` that isn't zero.
/// Both are a whole number times a power of two, so it's long division, 11
/// bits at a time: what's left is under 2**53, so that's all an i64 has room
/// for.
fn fmod() -> Helper {
    use ValType::{F64, I64};
    const FRACTION: i64 = (1 << 52) - 1;
    let (a, b) = (0, 1);
    let (a_exp, b_exp, rest, divisor, shift) = (2, 3, 4, 5, 6);
    let mut body = vec![
        I::LocalGet(a),
        I::F64Abs,
        I::LocalGet(b),
        I::F64Abs,
        I::F64Lt,
        I::If(BlockType::Empty),
        I::LocalGet(a),
        I::Return,
        I::End,
        // NaN, if either is or `a` is infinite
        I::LocalGet(a),
        I::F64Abs,
        I::F64Const(f64::INFINITY.into()),
        I::F64Lt,
        I::I32Eqz,
        I::LocalGet(b),
        I::LocalGet(b),
        I::F64Ne,
        I::I32Or,
        I::If(BlockType::Empty),
        I::LocalGet(a),
        I::LocalGet(a),
        I::F64Sub,
        I::LocalGet(b),
        I::F64Add,
        I::Return,
        I::End,
    ];
    for (value, exp, whole) in [(a, a_exp, rest), (b, b_exp, divisor)] {
        body.extend([
            I::LocalGet(value),
            I::I64ReinterpretF64,
            I::I64Const(FRACTION),
            I::I64And,
            I::LocalSet(whole),
            I::LocalGet(value),
            I::I64ReinterpretF64,
            I::I64Const(52),
            I::I64ShrU,
            I::I64Const(0x7ff),
            I::I64And,
            I::LocalTee(exp),
            I::I64Eqz,
            I::If(BlockType::Empty),
            // subnormal
            I::I64Const(1),
            I::LocalSet(exp),
            I::Else,
            I::LocalGet(whole),
            I::I64Const(1 << 52),
            I::I64Or,
            I::LocalSet(whole),
            I::End,
        ]);
    }
    body.extend([
        I::LocalGet(rest),
        I::LocalGet(divisor),
        I::I64RemU,
        I::LocalSet(rest),
        I::Block(BlockType::Empty),
        I::Loop(BlockType::Empty),
        I::LocalGet(a_exp),
        I::LocalGet(b_exp),
        I::I64Sub,
        I::LocalTee(shift),
        I::I64Eqz,
        I::BrIf(1),
        I::I64Const(11),
        I::LocalGet(shift),
        I::LocalGet(shift),
        I::I64Const(11),
        I::I64GtS,
        I::Select,
        I::LocalSet(shift),
        I::LocalGet(rest),
        I::LocalGet(shift),
        I::I64Shl,
        I::LocalGet(divisor),
        I::I64RemU,
        I::LocalSet(rest),
        I::LocalGet(a_exp),
        I::LocalGet(shift),
        I::I64Sub,
        I::LocalSet(a_exp),
        I::Br(0),
        I::End,
        I::End,
        // times the last place of a float with `b`'s exponent
        I::LocalGet(rest),
        I::F64ConvertI64U,
        I::LocalGet(b_exp),
        I::I64Const(52),
        I::I64Shl,
        I::I64Const(1),
        I::I64Or,
        I::F64ReinterpretI64,
        I::LocalGet(b_exp),
        I::I64Const(52),
        I::I64Shl,
        I::F64ReinterpretI64,
        I::F64Sub,
        I::F64Mul,
        I::LocalGet(a),
        I::F64Copysign,
    ]);
    helper(&[F64, F64], &[F64], &[I64; 5], body)
}

/// `int_div(a, b)`, the float nearest to the exact `a / b`, for a `b` that
/// isn't zero. It's long division, a bit at a time, to at least 55 bits, the
/// last of which is also set if any after it would be: enough to round right.
fn int_div() -> Helper {
    use ValType::I64;
    let (a, b) = (0, 1);
    let (a_abs, b_abs, quotient, rest, scale) = (2, 3, 4, 5, 6);
    let mut body = vec![
        I::LocalGet(a),
        I::I64Eqz,
        I::If(BlockType::Empty),
        I::F64Const(0.0.into()),
        I::LocalGet(b),
        I::F64ConvertI64S,
        I::F64Copysign,
        I::Return,
        I::End,
    ];
    for (value, abs) in [(a, a_abs), (b, b_abs)] {
        body.extend([
            I::I64Const(0),
            I::LocalGet(value),
            I::I64Sub,
            I::LocalGet(value),
            I::LocalGet(value),
            I::I64Const(0),
            I::I64LtS,
            I::Select,
            I::LocalSet(abs),
        ]);
    }
    body.extend([
        I::LocalGet(a_abs),
        I::LocalGet(b_abs),
        I::I64DivU,
        I::LocalSet(quotient),
        I::LocalGet(a_abs),
        I::LocalGet(b_abs),
        I::I64RemU,
        I::LocalSet(rest),
        // the bits of 1.0, halved for each bit that's added
        I::I64Const(1023 << 52),
        I::LocalSet(scale),
        I::Block(BlockType::Empty),
        I::Loop(BlockType::Empty),
        I::LocalGet(quotient),
        I::I64Const(1 << 54),
        I::I64GeU,
        I::BrIf(1),
        I::LocalGet(quotient),
        I::I64Const(1),
        I::I64Shl,
        I::LocalGet(rest),
        I::I64Const(1),
        I::I64Shl,
        I::LocalTee(rest),
        I::LocalGet(b_abs),
        I::I64GeU,
        I::I64ExtendI32U,
        I::I64Or,
        I::LocalSet(quotient),
        I::LocalGet(rest),
        I::LocalGet(b_abs),
        I::I64Const(0),
        I::LocalGet(rest),
        I::LocalGet(b_abs),
        I::I64GeU,
        I::Select,
        I::I64Sub,
        I::LocalSet(rest),
        I::LocalGet(scale),
        I::I64Const(1 << 52),
        I::I64Sub,
        I::LocalSet(scale),
        I::Br(0),
        I::End,
        I::End,
        I::LocalGet(quotient),
        I::LocalGet(rest),
        I::I64Const(0),
        I::I64Ne,
        I::I64ExtendI32U,
        I::I64Or,
        I::F64ConvertI64U,
        I::LocalGet(scale),
        I::F64ReinterpretI64,
        I::F64Mul,
        // negative if one of them is
        I::LocalGet(a),
        I::LocalGet(b),
        I::I64Xor,
        I::F64ReinterpretI64,
        I::F64Copysign,
    ]);
    helper(&[I64, I64], &[ValType::F64], &[I64; 5], body)
}

/// The arithmetic of `Decimal`s with one word each and ordinary exponents, for
/// which nothing needs rounding. The host does what else there is.
fn decimals(base: u32) -> [Helper; 5] {
    use ValType::{I32, I64};
    let empty = BlockType::Empty;
    let call = |f: u32| I::Call(base + f);
    const NEAR: i32 = 1000;

    // decimal_make(exponent, negative, coefficient: i64) -> Decimal; local 3
    let make = helper(
        &[I32, I32, I64],
        &[I32],
        &[I32],
        [
            I::I64Const(16),
            block_kind(heap::LEAF),
            call(ALLOC),
            I::LocalTee(3),
            AT,
            I::LocalGet(0),
            I::I32Store(mem(0, 2)),
            I::LocalGet(3),
            AT,
            I::LocalGet(1),
            I::I32Const(2),
            I::I32Or,
            I::I32Store(mem(4, 2)),
            I::LocalGet(3),
            AT,
            I::LocalGet(2),
            I::I64Store(mem(8, 3)),
            I::LocalGet(3),
        ],
    );

    // The others have a block that they leave for the host, and these locals,
    // after 2, which only decimal_add uses, as a parameter
    const EXPONENT: [u32; 2] = [3, 4];
    const TAG: [u32; 2] = [5, 6];
    const COEFFICIENT: [u32; 2] = [7, 8];
    const RESULT: u32 = 9;
    let locals = [I32, I32, I32, I32, I32, I64, I64, I64];
    let load = || {
        let mut is = vec![I::Block(empty)];
        for i in 0..2 {
            is.extend([
                I::LocalGet(i as u32),
                AT,
                I::I32Load(mem(0, 2)),
                I::LocalTee(EXPONENT[i]),
                I::I32Const(NEAR),
                I::I32Add,
                I::I32Const(2 * NEAR),
                I::I32GtU,
                I::LocalGet(i as u32),
                AT,
                I::I32Load(mem(4, 2)),
                I::LocalTee(TAG[i]),
                I::I32Const(3),
                I::I32GtU,
                I::I32Or,
                I::BrIf(0),
                I::LocalGet(i as u32),
                AT,
                I::I64Load(mem(8, 3)),
                I::LocalSet(COEFFICIENT[i]),
            ]);
        }
        is
    };
    // gives both the lower exponent, if the other's coefficient has room
    let align = || {
        let lower = |i: usize| {
            [
                I::LocalGet(COEFFICIENT[i]),
                I::I64Const((u64::MAX / 10) as i64),
                I::I64GtU,
                I::BrIf(3),
                I::LocalGet(COEFFICIENT[i]),
                I::I64Const(10),
                I::I64Mul,
                I::LocalSet(COEFFICIENT[i]),
                I::LocalGet(EXPONENT[i]),
                I::I32Const(1),
                I::I32Sub,
                I::LocalSet(EXPONENT[i]),
            ]
        };
        let mut is = vec![
            I::Block(empty),
            I::Loop(empty),
            I::LocalGet(EXPONENT[0]),
            I::LocalGet(EXPONENT[1]),
            I::I32Eq,
            I::BrIf(1),
            I::LocalGet(EXPONENT[0]),
            I::LocalGet(EXPONENT[1]),
            I::I32GtS,
            I::If(empty),
        ];
        is.extend(lower(0));
        is.push(I::Else);
        is.extend(lower(1));
        is.extend([I::End, I::Br(0), I::End, I::End]);
        is
    };
    let signs_differ = [
        I::LocalGet(TAG[0]),
        I::LocalGet(TAG[1]),
        I::I32Xor,
        I::I32Const(1),
        I::I32And,
    ];
    let negative = |i: usize| [I::LocalGet(TAG[i]), I::I32Const(1), I::I32And];

    // decimal_add(a, b, op: ADD or SUB) -> Decimal, or an error's kind
    let mut body = load();
    body.extend(align());
    body.extend([
        I::LocalGet(TAG[1]),
        I::LocalGet(2),
        I::I32Xor,
        I::LocalSet(TAG[1]),
    ]);
    body.extend(signs_differ.clone());
    body.extend([
        I::If(empty),
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64LtU,
        I::If(empty),
        I::LocalGet(EXPONENT[0]),
    ]);
    body.extend(negative(1));
    body.extend([
        I::LocalGet(COEFFICIENT[1]),
        I::LocalGet(COEFFICIENT[0]),
        I::I64Sub,
        call(DECIMAL_MAKE),
        I::Return,
        I::End,
        I::LocalGet(EXPONENT[0]),
    ]);
    body.extend(negative(0));
    body.extend([
        // zero is positive
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64Ne,
        I::I32And,
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64Sub,
        call(DECIMAL_MAKE),
        I::Return,
        I::End,
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64Add,
        I::LocalTee(RESULT),
        I::LocalGet(COEFFICIENT[0]),
        I::I64LtU,
        I::BrIf(0),
        I::LocalGet(EXPONENT[0]),
    ]);
    body.extend(negative(0));
    body.extend([
        I::LocalGet(RESULT),
        call(DECIMAL_MAKE),
        I::Return,
        I::End,
        I::LocalGet(0),
        I::LocalGet(1),
        I::LocalGet(2),
        call(DECIMAL_OTHER),
    ]);
    let add = helper(&[I32, I32, I32], &[I32], &locals[1..], body);

    // decimal_mul(a, b) -> Decimal, or an error's kind
    let mut body = load();
    body.extend([
        // the product of numbers this long always fits
        I::LocalGet(COEFFICIENT[0]),
        I::I64Clz,
        I::LocalGet(COEFFICIENT[1]),
        I::I64Clz,
        I::I64Add,
        I::I64Const(64),
        I::I64LtU,
        I::BrIf(0),
        I::LocalGet(EXPONENT[0]),
        I::LocalGet(EXPONENT[1]),
        I::I32Add,
    ]);
    body.extend(signs_differ.clone());
    body.extend([
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64Mul,
        call(DECIMAL_MAKE),
        I::Return,
        I::End,
        I::LocalGet(0),
        I::LocalGet(1),
        I::I32Const(decimal::MUL),
        call(DECIMAL_OTHER),
    ]);
    let mul = helper(&[I32, I32], &[I32], &locals, body);

    // decimal_compare(a, b) -> below, at or above 0, as a is to b
    let mut body = load();
    body.extend(align());
    body.extend(signs_differ);
    body.extend([
        I::If(empty),
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64Or,
        I::I64Eqz,
        I::If(empty),
        I::I32Const(0),
        I::Return,
        I::End,
        // the sizes don't matter then
        I::I64Const(1),
        I::LocalSet(COEFFICIENT[0]),
        I::I64Const(0),
        I::LocalSet(COEFFICIENT[1]),
        I::End,
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64GtU,
        I::LocalGet(COEFFICIENT[0]),
        I::LocalGet(COEFFICIENT[1]),
        I::I64LtU,
        I::I32Sub,
        I::I32Const(1),
        I::I32Const(2),
    ]);
    body.extend(negative(0));
    body.extend([
        I::I32Mul,
        I::I32Sub,
        I::I32Mul,
        I::Return,
        I::End,
        I::LocalGet(0),
        I::LocalGet(1),
        I::I32Const(decimal::COMPARE),
        I::I32Const(0),
        I::Call(DECIMAL),
    ]);
    let compare = helper(&[I32, I32], &[I32], &locals, body);

    // decimal_other(a, b, op) -> Decimal, or an error's kind: the host's
    let other = helper(
        &[I32, I32, I32],
        &[I32],
        &[],
        [
            I::LocalGet(0),
            I::LocalGet(1),
            I::LocalGet(2),
            I::I64Const(decimal::SIZE as i64),
            block_kind(heap::LEAF),
            call(ALLOC),
            I::Call(DECIMAL),
        ],
    );
    [make, add, mul, compare, other]
}

/// `slice_bound`, `slice_count`, `slice_copy`, `bytes_slice`, `list_slice`,
/// `char_skip`, `str_slice` and `starts_with`.
fn slices(base: u32) -> [Helper; 8] {
    use ValType::{I32, I64};
    let call = |f: u32| I::Call(base + f);
    let empty = BlockType::Empty;
    let i64_result = BlockType::Result(I64);
    let copy = || I::MemoryCopy {
        src_mem: 0,
        dst_mem: 0,
    };
    // the address of what's `offset` bytes, a local, into a str or bytes
    let within = |value: u32, offset: u32| {
        [
            I::LocalGet(value),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalGet(offset),
            WIDEN,
            ADD,
        ]
    };
    let length = |value: u32| [I::LocalGet(value), AT, I::I32Load(mem(0, 2))];
    // makes the bounds in locals 1 and 2 ones within `n`, for the step in local
    // 3, and leaves how many are between them
    let between = |n: u32| {
        let mut body = Vec::new();
        for bound in [1, 2] {
            body.extend([I::LocalGet(bound), I::LocalGet(n), I::LocalGet(3)]);
            body.extend([call(SLICE_BOUND), I::LocalSet(bound)]);
        }
        body.extend([I::LocalGet(1), I::LocalGet(2), I::LocalGet(3)]);
        body.push(call(SLICE_COUNT));
        body
    };

    // slice_bound(i: i64, n: i64, step: i64) -> i64: where a slice of `n` starts
    // or stops for a bound of `i`, as CPython's `PySlice_AdjustIndices` has it.
    // Going backwards, -1 is before the first
    let bound = helper(
        &[I64, I64, I64],
        &[I64],
        &[],
        [
            I::LocalGet(0),
            I::I64Const(0),
            I::I64LtS,
            I::If(empty),
            I::LocalGet(0),
            I::LocalGet(1),
            I::I64Add,
            I::LocalTee(0),
            I::I64Const(0),
            I::I64LtS,
            I::If(empty),
            I::LocalGet(2),
            I::I64Const(63),
            I::I64ShrS,
            I::Return,
            I::End,
            I::End,
            I::LocalGet(0),
            I::LocalGet(1),
            I::I64LtS,
            I::If(i64_result),
            I::LocalGet(0),
            I::Else,
            I::LocalGet(1),
            I::LocalGet(2),
            I::I64Const(63),
            I::I64ShrS,
            I::I64Add,
            I::End,
        ],
    );

    // slice_count(start: i64, stop: i64, step: i64) -> i64: how many a slice
    // takes. The least step's magnitude is right as an i64 without a sign
    let count = helper(
        &[I64, I64, I64],
        &[I64],
        &[I64],
        [
            I::LocalGet(2),
            I::I64Const(0),
            I::I64LtS,
            I::If(empty),
            I::I64Const(0),
            I::LocalGet(2),
            I::I64Sub,
            I::LocalSet(2),
            I::LocalGet(0),
            I::LocalGet(1),
            I::I64Sub,
            I::LocalSet(3),
            I::Else,
            I::LocalGet(1),
            I::LocalGet(0),
            I::I64Sub,
            I::LocalSet(3),
            I::End,
            I::LocalGet(3),
            I::I64Const(0),
            I::I64LeS,
            I::If(i64_result),
            I::I64Const(0),
            I::Else,
            I::LocalGet(3),
            I::I64Const(1),
            I::I64Sub,
            I::LocalGet(2),
            I::I64DivU,
            I::I64Const(1),
            I::I64Add,
            I::End,
        ],
    );

    // slice_copy(to, from, start: i64, step: i64, count: i64, size): copies that
    // many elements of `size` bytes, which start at `from`
    let element = [
        I::LocalGet(0),
        I::LocalGet(1),
        I::LocalGet(2),
        FROM_I64,
        I::LocalGet(5),
        WIDEN,
        MUL,
        ADD,
    ];
    let mut body = vec![I::LocalGet(3), I::I64Const(1), I::I64Eq, I::If(empty)];
    body.extend(element.clone());
    body.extend([
        I::LocalGet(4),
        FROM_I64,
        I::LocalGet(5),
        WIDEN,
        MUL,
        copy(),
        I::Return,
        I::End,
        I::Block(empty),
        I::Loop(empty),
        I::LocalGet(4),
        I::I64Eqz,
        I::BrIf(1),
    ]);
    body.extend(element);
    body.extend([
        I::LocalGet(5),
        WIDEN,
        copy(),
        I::LocalGet(0),
        I::LocalGet(5),
        WIDEN,
        ADD,
        I::LocalSet(0),
        I::LocalGet(2),
        I::LocalGet(3),
        I::I64Add,
        I::LocalSet(2),
        I::LocalGet(4),
        I::I64Const(1),
        I::I64Sub,
        I::LocalSet(4),
        I::Br(0),
        I::End,
        I::End,
    ]);
    let slice_copy = helper(&[ADDRESS, ADDRESS, I64, I64, I64, I32], &[], &[], body);

    // bytes_slice(value, start: i64, stop: i64, step: i64) -> bytes; locals:
    // len 4, count 5, result 6
    let mut body = length(0).to_vec();
    body.extend([I::I64ExtendI32U, I::LocalSet(4)]);
    body.extend(between(4));
    body.extend([
        I::LocalTee(5),
        call(STR_ALLOC),
        I::LocalTee(6),
        AT,
        I::I32Const(4),
        WIDEN,
        ADD,
        I::LocalGet(0),
        AT,
        I::I32Const(4),
        WIDEN,
        ADD,
        I::LocalGet(1),
        I::LocalGet(3),
        I::LocalGet(5),
        I::I32Const(1),
        call(SLICE_COPY),
        I::LocalGet(6),
    ]);
    let bytes_slice = helper(&[I32, I64, I64, I64], &[I32], &[I64, I64, I32], body);

    // list_slice(list, start: i64, stop: i64, step: i64, size, kind: i64) -> a
    // list of that `block_kind`; locals: len 6, count 7, result 8, elements 9
    let mut body = length(0).to_vec();
    body.extend([I::I64ExtendI32U, I::LocalSet(6)]);
    body.extend(between(6));
    body.extend([
        I::LocalTee(7),
        I::I64Eqz,
        I::I32Eqz,
        I::If(empty),
        I::LocalGet(7),
        I::LocalGet(4),
        I::I64ExtendI32U,
        I::I64Mul,
        block_kind(heap::LEAF),
        call(ALLOC),
        I::LocalTee(9),
        AT,
        I::LocalGet(0),
        AT,
        I::I32Load(mem(8, 2)),
        AT,
        I::LocalGet(1),
        I::LocalGet(3),
        I::LocalGet(7),
        I::LocalGet(4),
        call(SLICE_COPY),
        I::End,
        I::I64Const(12),
        I::LocalGet(5),
        call(ALLOC),
        I::LocalSet(8),
    ]);
    for offset in [0, 4] {
        body.extend([I::LocalGet(8), AT, I::LocalGet(7), I::I32WrapI64]);
        body.push(I::I32Store(mem(offset, 2)));
    }
    body.extend([
        I::LocalGet(8),
        AT,
        I::LocalGet(9),
        I::I32Store(mem(8, 2)),
        I::LocalGet(8),
    ]);
    let params = [I32, I64, I64, I64, I32, I64];
    let list_slice = helper(&params, &[I32], &[I64, I64, I32, I32], body);

    // char_skip(s, at, count: i64) -> how many bytes into a str it is `count`
    // characters on from `at`, or back if that's negative
    let step = |by: i32| [I::LocalGet(1), I::I32Const(by), I::I32Add, I::LocalSet(1)];
    let continues = |at: u32| {
        let mut body = within(0, at).to_vec();
        body.extend([
            I::I32Load8U(mem(0, 0)),
            I::I32Const(0xc0),
            I::I32And,
            I::I32Const(0x80),
            I::I32Eq,
        ]);
        body
    };
    let mut body = vec![
        I::Block(empty),
        I::Loop(empty),
        I::LocalGet(2),
        I::I64Eqz,
        I::BrIf(1),
        I::LocalGet(2),
        I::I64Const(0),
        I::I64GtS,
        I::If(empty),
        I::Loop(empty),
    ];
    body.extend(step(1));
    body.push(I::LocalGet(1));
    body.extend(length(0));
    body.extend([I::I32LtU, I::If(empty)]);
    body.extend(continues(1));
    body.extend([
        I::BrIf(1),
        I::End,
        I::End,
        I::LocalGet(2),
        I::I64Const(1),
        I::I64Sub,
        I::LocalSet(2),
        I::Else,
        I::Loop(empty),
    ]);
    body.extend(step(-1));
    body.extend(continues(1));
    body.extend([
        I::BrIf(0),
        I::End,
        I::LocalGet(2),
        I::I64Const(1),
        I::I64Add,
        I::LocalSet(2),
        I::End,
        I::Br(0),
        I::End,
        I::End,
        I::LocalGet(1),
    ]);
    let char_skip = helper(&[I32, I32, I64], &[I32], &[], body);

    // str_slice(s, start: i64, stop: i64, step: i64) -> str, counting in
    // characters. Those next to each other are copied at once. It goes through
    // them twice, the first time to add up their bytes. Locals: characters 4,
    // count 5, how many to copy at once 6, how many times 7, where the first is
    // 8, where the next are 9, their bytes 10, the bytes before them 11, result
    // 12
    let mut body = vec![I::LocalGet(0), call(STR_LEN), I::LocalTee(4)];
    body.extend(length(0));
    body.extend([
        I::I64ExtendI32U,
        I::I64Eq,
        I::If(empty),
        I::LocalGet(0),
        I::LocalGet(1),
        I::LocalGet(2),
        I::LocalGet(3),
        call(BYTES_SLICE),
        I::Return,
        I::End,
    ]);
    body.extend(between(4));
    body.extend([
        I::LocalTee(5),
        I::I64Eqz,
        I::If(empty),
        I::I64Const(0),
        call(STR_ALLOC),
        I::Return,
        I::End,
        I::I64Const(1),
        I::LocalSet(6),
        I::LocalGet(3),
        I::I64Const(1),
        I::I64Eq,
        I::If(empty),
        I::LocalGet(5),
        I::LocalSet(6),
        I::I64Const(1),
        I::LocalSet(5),
        I::End,
        I::LocalGet(0),
        I::I32Const(0),
        I::LocalGet(1),
        call(CHAR_SKIP),
        I::LocalSet(8),
        I::Loop(empty),
        I::LocalGet(5),
        I::LocalSet(7),
        I::LocalGet(8),
        I::LocalSet(9),
        I::I32Const(0),
        I::LocalSet(11),
        I::Loop(empty),
        I::LocalGet(0),
        I::LocalGet(9),
        I::LocalGet(6),
        call(CHAR_SKIP),
        I::LocalGet(9),
        I::I32Sub,
        I::LocalSet(10),
        I::LocalGet(12),
        I::If(empty),
    ]);
    body.extend(within(12, 11));
    body.extend(within(0, 9));
    body.extend([
        I::LocalGet(10),
        WIDEN,
        copy(),
        I::End,
        I::LocalGet(11),
        I::LocalGet(10),
        I::I32Add,
        I::LocalSet(11),
        I::LocalGet(7),
        I::I64Const(1),
        I::I64Sub,
        I::LocalTee(7),
        I::I64Eqz,
        I::I32Eqz,
        I::If(empty),
        I::LocalGet(0),
        I::LocalGet(9),
        I::LocalGet(3),
        call(CHAR_SKIP),
        I::LocalSet(9),
        I::Br(1),
        I::End,
        I::End,
        I::LocalGet(12),
        I::I32Eqz,
        I::If(empty),
        I::LocalGet(11),
        I::I64ExtendI32U,
        call(STR_ALLOC),
        I::LocalSet(12),
        I::Br(1),
        I::End,
        I::End,
        I::LocalGet(12),
    ]);
    let locals = [I64, I64, I64, I64, I32, I32, I32, I32, I32];
    let str_slice = helper(&[I32, I64, I64, I64], &[I32], &locals, body);

    // starts_with(value, prefix) -> bool; local 2: how far
    let mut body = length(1).to_vec();
    body.extend(length(0));
    body.extend([
        I::I32GtU,
        I::If(empty),
        I::I32Const(0),
        I::Return,
        I::End,
        I::Block(empty),
        I::Loop(empty),
        I::LocalGet(2),
    ]);
    body.extend(length(1));
    body.extend([I::I32GeU, I::BrIf(1)]);
    for value in [0, 1] {
        body.extend(within(value, 2));
        body.push(I::I32Load8U(mem(0, 0)));
    }
    body.extend([
        I::I32Ne,
        I::If(empty),
        I::I32Const(0),
        I::Return,
        I::End,
        I::LocalGet(2),
        I::I32Const(1),
        I::I32Add,
        I::LocalSet(2),
        I::Br(0),
        I::End,
        I::End,
        I::I32Const(1),
    ]);
    let starts_with = helper(&[I32, I32], &[I32], &[I32], body);

    [
        bound,
        count,
        slice_copy,
        bytes_slice,
        list_slice,
        char_skip,
        str_slice,
        starts_with,
    ]
}

fn helpers(base: u32, wide: bool) -> Vec<Helper> {
    use ValType::{F64, I32, I64};
    let call = |f: u32| I::Call(base + f);
    let empty = BlockType::Empty;
    let i32_result = BlockType::Result(I32);

    let copy = || I::MemoryCopy {
        src_mem: 0,
        dst_mem: 0,
    };
    // rounds the size on the stack, plus `more`, up to a multiple of 8
    let align = |more: i64| [I::I64Const(7 + more), I::I64Add, I::I64Const(-8), I::I64And];
    const HEADER: i64 = heap::HEADER as i64;
    // writes a header, for a block's address, size and kind, at that address
    let header = |at: u32, size: u32, kind: I<'static>| {
        [
            I::LocalGet(at),
            FROM_I64,
            I::LocalGet(size),
            I::I64Const(3),
            I::I64ShrU,
            kind,
            I::I64Or,
            I::I64Store(mem(0, 3)),
        ]
    };
    // a block's size, for its address
    let size_of = |at: u32| {
        [
            I::LocalGet(at),
            FROM_I64,
            I::I32Load(mem(0, 2)),
            I::I64ExtendI32U,
            I::I64Const(3),
            I::I64Shl,
        ]
    };
    // a block's address, for a pointer to what's in it
    let block_of = |pointer: u32| {
        [
            I::LocalGet(pointer),
            AT,
            TO_I64,
            I::I64Const(HEADER),
            I::I64Sub,
        ]
    };

    // alloc(size: i64, kind: i64) -> a pointer to that many bytes, in a
    // block of that `block_kind`; locals: its address 2, its end 3
    let mut body = vec![I::LocalGet(0)];
    body.extend(align(HEADER));
    body.extend([
        I::LocalTee(0),
        I::GlobalGet(HEAP),
        I::LocalTee(2),
        I::I64Add,
        I::LocalTee(3),
        I::GlobalGet(END),
        I::I64GtU,
        I::If(empty),
        I::LocalGet(0),
        I::I64Const(JOINED),
        I::I64LtU,
        I::If(empty),
        I::LocalGet(0),
        call(TAKE),
        I::LocalTee(2),
        I::I64Eqz,
        I::I32Eqz,
        I::If(empty),
    ]);
    body.extend(header(2, 0, I::LocalGet(1)));
    body.extend([
        I::LocalGet(2),
        I::I64Const(HEADER),
        I::I64Add,
        POINT,
        I::Return,
        I::End,
        I::End,
        I::LocalGet(0),
        I::Call(MAKE_ROOM),
        I::GlobalGet(HEAP),
        I::LocalTee(2),
        I::LocalGet(0),
        I::I64Add,
        I::LocalSet(3),
        I::End,
        I::LocalGet(3),
        I::GlobalSet(HEAP),
    ]);
    body.extend(header(2, 0, I::LocalGet(1)));
    body.extend([I::LocalGet(2), I::I64Const(HEADER), I::I64Add, POINT]);
    let alloc = helper(&[I64, I64], &[I32], &[I64, I64], body);

    // Freed blocks under JOINED are in a list for each size, from BLOCKS. Each
    // has the pointer to the next after its header, and they point to headers.
    // FREED has a bit for each list that isn't empty. The host has the rest.

    // where the list on the stack starts
    let head = || [I::I64Const(2), I::I64Shl, FROM_I64];
    let next = || I::I32Load(mem(8, 2));

    // take(size: i64) -> the address of a freed block of that many bytes with
    // its header, as LEAF, or 0; locals: the list 1, the block 2, its size 3
    let mut body = vec![
        I::LocalGet(0),
        I::I64Const(3),
        I::I64ShrU,
        I::LocalTee(1),
        I::GlobalGet(FREED),
        I::LocalGet(1),
        I::I64ShrU,
        I::LocalTee(2),
        I::I64Ctz,
        I::I64Add,
        I::LocalSet(1),
        I::LocalGet(2),
        I::I64Eqz,
        I::If(empty),
        I::I64Const(0),
        I::Return,
        I::End,
        I::LocalGet(1),
    ];
    body.extend(head());
    body.push(I::LocalGet(1));
    body.extend(head());
    body.extend([
        I::I32Load(mem(BLOCKS as u64, 2)),
        AT,
        TO_I64,
        I::LocalTee(2),
        FROM_I64,
        next(),
        I::I32Store(mem(BLOCKS as u64, 2)),
        I::LocalGet(2),
        FROM_I64,
        next(),
        I::I32Eqz,
        I::If(empty),
        I::GlobalGet(FREED),
        I::I64Const(1),
        I::LocalGet(1),
        I::I64Shl,
        I::I64Xor,
        I::GlobalSet(FREED),
        I::End,
    ]);
    body.extend(size_of(2));
    body.extend([
        I::LocalSet(3),
        // the rest of it stays free
        I::LocalGet(2),
        I::LocalGet(0),
        I::I64Add,
        I::LocalGet(3),
        I::LocalGet(0),
        I::I64Sub,
        call(RELEASE),
    ]);
    body.extend(header(2, 0, block_kind(heap::LEAF)));
    body.push(I::LocalGet(2));
    let take = helper(&[I64], &[I64], &[I64, I64, I64], body);

    // release(address: i64, size: i64): makes that memory a free block, and has
    // no effect if there's none; local 2: the list
    let mut body = vec![
        I::LocalGet(1),
        I::I64Eqz,
        I::If(empty),
        I::Return,
        I::End,
        I::LocalGet(1),
        I::I64Const(JOINED),
        I::I64GeU,
        I::If(empty),
        I::LocalGet(0),
        I::LocalGet(1),
        I::Call(RELEASE_BIG),
        I::Return,
        I::End,
    ];
    body.extend(header(0, 1, block_kind(0)));
    body.extend([
        // one with only room for a header is in no list
        I::LocalGet(1),
        I::I64Const(16),
        I::I64LtU,
        I::If(empty),
        I::Return,
        I::End,
        I::LocalGet(0),
        FROM_I64,
        I::LocalGet(1),
        I::I64Const(3),
        I::I64ShrU,
        I::LocalTee(2),
    ]);
    body.extend(head());
    body.extend([
        I::I32Load(mem(BLOCKS as u64, 2)),
        I::I32Store(mem(8, 2)),
        I::LocalGet(2),
    ]);
    body.extend(head());
    body.extend([
        I::LocalGet(0),
        POINT,
        I::I32Store(mem(BLOCKS as u64, 2)),
        I::GlobalGet(FREED),
        I::I64Const(1),
        I::LocalGet(2),
        I::I64Shl,
        I::I64Or,
        I::GlobalSet(FREED),
    ]);
    let release = helper(&[I64, I64], &[], &[I64], body);

    // free(pointer), unless it's 0; locals: the block 1, its size 2
    let mut body = vec![I::LocalGet(0), I::I32Eqz, I::If(empty), I::Return, I::End];
    body.extend(block_of(0));
    body.push(I::LocalSet(1));
    body.extend(size_of(1));
    body.extend([
        I::LocalTee(2),
        I::LocalGet(1),
        I::I64Add,
        I::GlobalGet(HEAP),
        I::I64Eq,
        I::If(empty),
        // the newest goes back to the region
        I::LocalGet(1),
        I::GlobalSet(HEAP),
        I::Return,
        I::End,
        I::LocalGet(1),
        I::LocalGet(2),
        call(RELEASE),
    ]);
    let free = helper(&[I32], &[], &[I64, I64], body);

    // resize(pointer, size: i64) -> a pointer to `size` bytes that start with
    // what's at `pointer`, which is freed unless it's what grew, or is 0. Locals: the block 2, its size 3, the new one 4, and
    // its size 5
    let mut body = vec![I::LocalGet(1)];
    body.extend(align(HEADER));
    body.extend([I::LocalSet(5), I::LocalGet(0), I::If(empty)]);
    body.extend(block_of(0));
    body.push(I::LocalSet(2));
    body.extend(size_of(2));
    body.extend([
        I::LocalTee(3),
        I::LocalGet(2),
        I::I64Add,
        I::GlobalGet(HEAP),
        I::I64Eq,
        I::LocalGet(2),
        I::LocalGet(5),
        I::I64Add,
        I::LocalTee(4),
        I::GlobalGet(END),
        I::I64LeU,
        I::I32And,
        I::If(empty),
        I::LocalGet(4),
        I::GlobalSet(HEAP),
    ]);
    body.extend(header(2, 5, block_kind(heap::LEAF)));
    body.extend([
        I::LocalGet(0),
        I::Return,
        I::End,
        I::LocalGet(5),
        I::I64Const(JOINED),
        I::I64GeU,
        I::If(empty),
        I::LocalGet(0),
        I::LocalGet(5),
        I::Call(RESIZE_BIG),
        I::Return,
        I::End,
        I::End,
        I::LocalGet(1),
        block_kind(heap::LEAF),
        call(ALLOC),
        AT,
        TO_I64,
        I::I64Const(HEADER),
        I::I64Sub,
        I::LocalSet(4),
        I::LocalGet(0),
        I::If(empty),
        I::LocalGet(4),
        I::I64Const(HEADER),
        I::I64Add,
        FROM_I64,
        I::LocalGet(0),
        AT,
        I::LocalGet(3),
        I::I64Const(HEADER),
        I::I64Sub,
        FROM_I64,
        copy(),
        I::LocalGet(0),
        call(FREE),
        I::End,
        I::LocalGet(4),
        I::I64Const(HEADER),
        I::I64Add,
        POINT,
    ]);
    let resize = helper(&[I32, I64], &[I32], &[I64, I64, I64, I64], body);

    // list_push(list, size) -> the address of a new element; local 2: its index
    let list_push = helper(
        &[I32, I32],
        &[ADDRESS],
        &[I32],
        [
            I::LocalGet(0),
            AT,
            I::I32Load(mem(0, 2)),
            I::LocalTee(2),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(4, 2)),
            I::I32Eq,
            I::If(empty),
            I::LocalGet(0),
            I::LocalGet(1),
            call(LIST_GROW),
            I::End,
            I::LocalGet(0),
            AT,
            I::LocalGet(2),
            I::I32Const(1),
            I::I32Add,
            I::I32Store(mem(0, 2)),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(8, 2)),
            AT,
            I::LocalGet(2),
            WIDEN,
            I::LocalGet(1),
            WIDEN,
            MUL,
            ADD,
        ],
    );

    // list_grow(list, size): makes room for more elements. A copy needs both
    // blocks at once, so a big list grows by half, and one that grows where it
    // is by an eighth. Locals: capacity 2, its bytes 3, the new one 4
    let mut body = vec![
        I::LocalGet(0),
        AT,
        I::I32Load(mem(4, 2)),
        I::I64ExtendI32U,
        I::LocalTee(2),
        I::LocalGet(1),
        I::I64ExtendI32U,
        I::I64Mul,
        I::LocalTee(3),
        I::I64Const(BIG),
        I::I64GeU,
        I::LocalGet(0),
        AT,
        I::I32Load(mem(8, 2)),
        AT,
        TO_I64,
        I::LocalGet(3),
        I::I64Add,
    ];
    body.extend(align(0));
    body.extend([
        I::GlobalGet(HEAP),
        I::I64Eq,
        I::I32And,
        I::If(BlockType::Result(I64)),
        I::LocalGet(2),
        I::LocalGet(2),
        I::I64Const(3),
        I::I64ShrU,
        I::I64Add,
        I::Else,
        I::LocalGet(2),
        I::LocalGet(2),
        I::LocalGet(3),
        I::I64Const(1 << 20),
        I::I64GeU,
        I::I64ExtendI32U,
        I::I64ShrU,
        I::I64Add,
        I::I64Const(8),
        I::LocalGet(2),
        I::I64Eqz,
        I::I32Eqz,
        I::Select,
        I::End,
        I::LocalTee(4),
        I::I64Const(u32::MAX as i64),
        I::LocalGet(4),
        I::I64Const(u32::MAX as i64),
        I::I64LtU,
        I::Select,
        I::LocalTee(4),
        I::LocalGet(2),
        I::I64Eq,
        I::If(empty),
        I::I64Const(TOO_MUCH),
        I::Call(MAKE_ROOM),
        I::End,
        I::LocalGet(0),
        AT,
        I::LocalGet(0),
        AT,
        I::I32Load(mem(8, 2)),
        I::LocalGet(4),
        I::LocalGet(1),
        I::I64ExtendI32U,
        I::I64Mul,
        call(RESIZE),
        I::I32Store(mem(8, 2)),
        I::LocalGet(0),
        AT,
        I::LocalGet(4),
        I::I32WrapI64,
        I::I32Store(mem(4, 2)),
    ]);
    let list_grow = helper(&[I32, I32], &[], &[I64, I64, I64], body);

    // dict_get(dict, key, kind) -> address of the value, or 0; local 3: entry
    let dict_get = helper(
        &[I32, I64, I32],
        &[ADDRESS],
        &[I32],
        [
            I::LocalGet(0),
            AT,
            I::I32Load(mem(4, 2)),
            I::I32Eqz,
            I::If(empty),
            I::I32Const(0),
            WIDEN,
            I::Return,
            I::End,
            I::LocalGet(0),
            I::LocalGet(1),
            I::LocalGet(2),
            call(DICT_FIND),
            I::I32Load(mem(0, 2)),
            I::LocalTee(3),
            I::I32Eqz,
            I::If(empty),
            I::I32Const(0),
            WIDEN,
            I::Return,
            I::End,
            I::LocalGet(0),
            AT,
            I::I32Load(mem(8, 2)),
            AT,
            I::LocalGet(3),
            WIDEN,
            I::I32Const(16),
            WIDEN,
            MUL,
            ADD,
            // its value is 8 into it, and it's the one before that number
            I::I32Const(8),
            WIDEN,
            SUB,
        ],
    );

    // dict_set(dict, key, kind) -> address of the value, inserting the key if
    // missing; locals: the key's index slot and then its entry 3, len 4, the
    // number there 5
    let dict_set = helper(
        &[I32, I64, I32],
        &[ADDRESS],
        &[ADDRESS, I32, I32],
        [
            I::LocalGet(0),
            AT,
            I::I32Load(mem(4, 2)),
            I::If(empty),
            I::LocalGet(0),
            I::LocalGet(1),
            I::LocalGet(2),
            call(DICT_FIND),
            I::LocalTee(3),
            I::I32Load(mem(0, 2)),
            I::LocalTee(5),
            I::If(empty),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(8, 2)),
            AT,
            I::LocalGet(5),
            WIDEN,
            I::I32Const(16),
            WIDEN,
            MUL,
            ADD,
            // its value is 8 into it, and it's the one before that number
            I::I32Const(8),
            WIDEN,
            SUB,
            I::Return,
            I::End,
            I::End,
            I::LocalGet(0),
            AT,
            I::I32Load(mem(0, 2)),
            I::LocalTee(4),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(4, 2)),
            I::I32Eq,
            I::If(empty),
            I::LocalGet(0),
            I::LocalGet(2),
            call(DICT_GROW),
            I::LocalGet(0),
            I::LocalGet(1),
            I::LocalGet(2),
            call(DICT_FIND),
            I::LocalSet(3),
            I::End,
            // insert as entry `len`
            I::LocalGet(3),
            I::LocalGet(4),
            I::I32Const(1),
            I::I32Add,
            I::I32Store(mem(0, 2)),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(8, 2)),
            AT,
            I::LocalGet(4),
            WIDEN,
            I::I32Const(16),
            WIDEN,
            MUL,
            ADD,
            I::LocalTee(3),
            I::LocalGet(1),
            I::I64Store(mem(0, 3)),
            I::LocalGet(0),
            AT,
            I::LocalGet(4),
            I::I32Const(1),
            I::I32Add,
            I::I32Store(mem(0, 2)),
            I::LocalGet(3),
            I::I32Const(8),
            WIDEN,
            ADD,
        ],
    );

    // dict_grow(dict, kind): doubles the entries, and makes a twice-as-big index.
    // The old one goes first, as it's usually just after the entries. Locals:
    // len 2, the new index and then j 3, its size 4, the new capacity 5, a key
    // 6, where in the index it may go 7, and that slot 8
    let dict_grow = helper(
        &[I32, I32],
        &[],
        &[I32, I32, I64, I64, I64, I32, ADDRESS],
        [
            I::LocalGet(0),
            AT,
            I::I32Load(mem(0, 2)),
            I::LocalSet(2),
            I::LocalGet(2),
            I::I64ExtendI32U,
            I::I64Const(1),
            I::I64Shl,
            I::I64Const(8),
            I::LocalGet(2),
            I::Select,
            I::LocalSet(5),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(12, 2)),
            call(FREE),
            I::LocalGet(0),
            AT,
            I::LocalGet(0),
            AT,
            I::I32Load(mem(8, 2)),
            I::LocalGet(5),
            I::I64Const(4),
            I::I64Shl,
            call(RESIZE),
            I::I32Store(mem(8, 2)),
            I::LocalGet(0),
            AT,
            I::LocalGet(5),
            I::I32WrapI64,
            I::I32Store(mem(4, 2)),
            I::LocalGet(5),
            I::I64Const(3),
            I::I64Shl,
            I::LocalTee(4),
            block_kind(heap::LEAF),
            call(ALLOC),
            I::LocalTee(3),
            AT,
            I::I32Const(0),
            I::LocalGet(4),
            FROM_I64,
            I::MemoryFill(0),
            I::LocalGet(0),
            AT,
            I::LocalGet(3),
            I::I32Store(mem(12, 2)),
            I::I32Const(0),
            I::LocalSet(3),
            I::LocalGet(0),
            AT,
            I::LocalGet(5),
            I::I32WrapI64,
            I::I32Const(1),
            I::I32Shl,
            I::I32Const(1),
            I::I32Sub,
            I::I32Store(mem(16, 2)),
            I::Block(empty),
            I::Loop(empty),
            I::LocalGet(3),
            I::LocalGet(2),
            I::I32GeU,
            I::BrIf(1),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(8, 2)),
            AT,
            I::LocalGet(3),
            WIDEN,
            I::I32Const(16),
            WIDEN,
            MUL,
            ADD,
            I::I64Load(mem(0, 3)),
            I::LocalSet(6),
            I::LocalGet(1),
            I::If(i32_result),
            I::LocalGet(6),
            call(STR_HASH),
            I::Else,
            I::LocalGet(6),
            call(INT_HASH),
            I::End,
            I::LocalSet(7),
            // the first that's empty, as no two keys are equal
            I::Loop(empty),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(12, 2)),
            AT,
            I::LocalGet(7),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(16, 2)),
            I::I32And,
            WIDEN,
            I::I32Const(4),
            WIDEN,
            MUL,
            ADD,
            I::LocalSet(8),
            I::LocalGet(7),
            I::I32Const(1),
            I::I32Add,
            I::LocalSet(7),
            I::LocalGet(8),
            I::I32Load(mem(0, 2)),
            I::BrIf(0),
            I::End,
            I::LocalGet(8),
            I::LocalGet(3),
            I::I32Const(1),
            I::I32Add,
            I::LocalTee(3),
            I::I32Store(mem(0, 2)),
            I::Br(0),
            I::End,
            I::End,
        ],
    );

    // dict_find(dict, key, kind) -> address of the key's index slot, or of
    // the empty one where it belongs; locals: i 3, mask 4, slot 5, entry 6,
    // entry key 7
    // where the hash of the str in a local is
    let kept = |key| {
        [
            I::LocalGet(key),
            I::I32WrapI64,
            AT,
            I::I32Const(4),
            WIDEN,
            SUB,
        ]
    };
    let [of_entry, of_key, of_first] = [kept(7), kept(1), kept(0)];
    let dict_find = helper(
        &[I32, I64, I32],
        &[ADDRESS],
        &[I32, I32, ADDRESS, I32, I64],
        [
            &[
                I::LocalGet(0),
                AT,
                I::I32Load(mem(16, 2)),
                I::LocalSet(4),
                I::LocalGet(2),
                I::If(i32_result),
                I::LocalGet(1),
                call(STR_HASH),
                I::Else,
                I::LocalGet(1),
                call(INT_HASH),
                I::End,
                I::LocalGet(4),
                I::I32And,
                I::LocalSet(3),
                I::Loop(empty),
                I::LocalGet(0),
                AT,
                I::I32Load(mem(12, 2)),
                AT,
                I::LocalGet(3),
                WIDEN,
                I::I32Const(4),
                WIDEN,
                MUL,
                ADD,
                I::LocalTee(5),
                I::I32Load(mem(0, 2)),
                I::LocalTee(6),
                I::I32Eqz,
                I::If(empty),
                I::LocalGet(5),
                I::Return,
                I::End,
                I::LocalGet(0),
                AT,
                I::I32Load(mem(8, 2)),
                AT,
                I::LocalGet(6),
                I::I32Const(1),
                I::I32Sub,
                WIDEN,
                I::I32Const(16),
                WIDEN,
                MUL,
                ADD,
                I::I64Load(mem(0, 3)),
                I::LocalSet(7),
                I::LocalGet(2),
                I::If(i32_result),
            ][..],
            // all that are in a dict, or looked for, have theirs
            &of_entry,
            &[I::I32Load(mem(0, 2))],
            &of_key,
            &[
                I::I32Load(mem(0, 2)),
                I::I32Eq,
                I::If(i32_result),
                I::LocalGet(7),
                I::I32WrapI64,
                I::LocalGet(1),
                I::I32WrapI64,
                call(STR_EQ),
                I::Else,
                I::I32Const(0),
                I::End,
                I::Else,
                I::LocalGet(7),
                I::LocalGet(1),
                I::I64Eq,
                I::End,
                I::If(empty),
                I::LocalGet(5),
                I::Return,
                I::End,
                I::LocalGet(3),
                I::I32Const(1),
                I::I32Add,
                I::LocalGet(4),
                I::I32And,
                I::LocalSet(3),
                I::Br(0),
                I::End,
                I::Unreachable,
            ],
        ]
        .concat(),
    );

    // str_hash(key) -> i32: the one that the str has kept, or else `new_hash`,
    // apart as calling so big a function takes long even when it does nothing;
    // local 1: the hash
    let str_hash = helper(
        &[I64],
        &[I32],
        &[I32],
        [
            &of_first[..],
            &[
                I::I32Load(mem(0, 2)),
                I::I32Const(heap::KIND_BITS as i32),
                I::I32ShrU,
                I::LocalTee(1),
                I::If(empty),
                I::LocalGet(1),
                I::Return,
                I::End,
                I::LocalGet(0),
                call(NEW_HASH),
            ],
        ]
        .concat(),
    );

    // SipHash's state, in locals
    let [v0, v1, v2, v3] = [1, 2, 3, 4];
    let start = |v, seed, word: u64| {
        [
            I::GlobalGet(seed),
            I::I64Const(word as i64),
            I::I64Xor,
            I::LocalSet(v),
        ]
    };
    // a += b, then b = b.rotate_left(by) ^ a
    let mix = |a, b, by| {
        [
            I::LocalGet(a),
            I::LocalGet(b),
            I::I64Add,
            I::LocalTee(a),
            I::LocalGet(b),
            I::I64Const(by),
            I::I64Rotl,
            I::I64Xor,
            I::LocalSet(b),
        ]
    };
    let swap = |v| [I::LocalGet(v), I::I64Const(32), I::I64Rotl, I::LocalSet(v)];
    let round = [
        &mix(v0, v1, 13)[..],
        &swap(v0),
        &mix(v2, v3, 16),
        &mix(v0, v3, 21),
        &mix(v2, v1, 17),
        &swap(v2),
    ]
    .concat();
    let xor = |v, value| [I::LocalGet(v), value, I::I64Xor, I::LocalSet(v)];
    // of the block in local 0
    let block = [
        &xor(v3, I::LocalGet(0))[..],
        &round,
        &xor(v0, I::LocalGet(0)),
    ]
    .concat();
    let str_start = [
        I::LocalGet(0),
        I::I32WrapI64,
        AT,
        I::I32Const(4),
        WIDEN,
        ADD,
    ];
    let begin = [
        start(v0, SEED, 0x736f6d6570736575),
        start(v1, SEED2, 0x646f72616e646f6d),
        start(v2, SEED, 0x6c7967656e657261),
        start(v3, SEED2, 0x7465646279746573),
    ]
    .concat();
    // gives the hash
    let finish = [
        &xor(v2, I::I64Const(0xff))[..],
        &round,
        &round,
        &round,
        &[
            I::LocalGet(v0),
            I::LocalGet(v1),
            I::I64Xor,
            I::LocalGet(v2),
            I::I64Xor,
            I::LocalGet(v3),
            I::I64Xor,
            I::I32WrapI64,
        ],
    ]
    .concat();

    // int_hash(key) -> i32, as `hash` above of the 8 bytes of a key that isn't a
    // str
    let int_hash = helper(
        &[I64],
        &[I32],
        &[I64; 4],
        [
            &begin[..],
            &block,
            &[I::I64Const(8 << 56), I::LocalSet(0)],
            &block,
            &finish,
        ]
        .concat(),
    );

    // new_hash(key) -> i32, as `hash_str` above, which the str then keeps;
    // locals from 5: where its next block is, its end 6, its length's bits 7,
    // where its hash is 8; the hash 9
    let new_hash = helper(
        &[I64],
        &[I32],
        &[I64, I64, I64, I64, ADDRESS, ADDRESS, I64, ADDRESS, I32],
        [
            &begin[..],
            &of_first,
            &[I::LocalSet(8)],
            &str_start,
            &[
                I::LocalTee(5),
                I::LocalGet(0),
                I::I32WrapI64,
                AT,
                I::I32Load(mem(0, 2)),
                WIDEN,
                ADD,
                I::LocalTee(6),
                // its length, which goes in the last block
                I::LocalGet(5),
                SUB,
                TO_I64,
                I::I64Const(56),
                I::I64Shl,
                I::LocalSet(7),
                I::Block(empty),
                I::Loop(empty),
                I::I32Const(7),
                WIDEN,
                I::LocalGet(6),
                I::LocalGet(5),
                SUB,
                GE_U,
                I::BrIf(1),
                I::LocalGet(5),
                I::I64Load(mem(0, 0)),
                I::LocalSet(0),
            ],
            &block,
            &[
                I::LocalGet(5),
                I::I32Const(8),
                WIDEN,
                ADD,
                I::LocalSet(5),
                I::Br(0),
                I::End,
                I::End,
                // the 8 bytes up to the end, which are always in memory, less
                // those that aren't in the last block: one, then the others
                I::LocalGet(6),
                I::I32Const(8),
                WIDEN,
                SUB,
                I::I64Load(mem(0, 0)),
                I::I64Const(8),
                I::I64ShrU,
                I::I64Const(56),
                I::LocalGet(6),
                I::LocalGet(5),
                SUB,
                TO_I64,
                I::I64Const(3),
                I::I64Shl,
                I::I64Sub,
                I::I64ShrU,
                I::LocalGet(7),
                I::I64Or,
                I::LocalSet(0),
            ],
            &block,
            &finish,
            &[
                I::LocalSet(9),
                I::LocalGet(8),
                I::LocalGet(9),
                I::I32Const(heap::KIND_BITS as i32),
                I::I32Shl,
                I::LocalTee(9),
                I::I32Const(heap::LEAF as i32),
                I::I32Or,
                I::I32Store(mem(0, 2)),
                I::LocalGet(9),
                I::I32Const(heap::KIND_BITS as i32),
                I::I32ShrU,
            ],
        ]
        .concat(),
    );

    // str_eq(a, b) -> bool; locals: len 2, i 3
    let str_eq = helper(
        &[I32, I32],
        &[I32],
        &[I32, I32],
        [
            I::LocalGet(0),
            I::LocalGet(1),
            I::I32Eq,
            I::If(empty),
            I::I32Const(1),
            I::Return,
            I::End,
            I::LocalGet(0),
            AT,
            I::I32Load(mem(0, 2)),
            I::LocalTee(2),
            I::LocalGet(1),
            AT,
            I::I32Load(mem(0, 2)),
            I::I32Ne,
            I::If(empty),
            I::I32Const(0),
            I::Return,
            I::End,
            I::Block(empty),
            I::Loop(empty),
            I::LocalGet(3),
            I::LocalGet(2),
            I::I32GeU,
            I::BrIf(1),
            I::LocalGet(0),
            AT,
            I::LocalGet(3),
            WIDEN,
            ADD,
            I::I32Load8U(mem(4, 0)),
            I::LocalGet(1),
            AT,
            I::LocalGet(3),
            WIDEN,
            ADD,
            I::I32Load8U(mem(4, 0)),
            I::I32Ne,
            I::If(empty),
            I::I32Const(0),
            I::Return,
            I::End,
            I::LocalGet(3),
            I::I32Const(1),
            I::I32Add,
            I::LocalSet(3),
            I::Br(0),
            I::End,
            I::End,
            I::I32Const(1),
        ],
    );

    // str_alloc(len: i64) -> a str that long, its bytes still to write
    let str_alloc = helper(
        &[I64],
        &[I32],
        &[I32],
        [
            I::LocalGet(0),
            I::I64Const(4),
            I::I64Add,
            I::I64Const(TOO_MUCH),
            I::LocalGet(0),
            I::I64Const(u32::MAX as i64),
            I::I64LeU,
            I::Select,
            block_kind(heap::LEAF),
            call(ALLOC),
            I::LocalTee(1),
            AT,
            I::LocalGet(0),
            I::I32WrapI64,
            I::I32Store(mem(0, 2)),
            I::LocalGet(1),
        ],
    );

    // str_concat(a, b) -> str; locals: len a 2, len b 3, result 4
    let str_concat = helper(
        &[I32, I32],
        &[I32],
        &[I32, I32, I32],
        [
            I::LocalGet(0),
            AT,
            I::I32Load(mem(0, 2)),
            I::LocalTee(2),
            I::I64ExtendI32U,
            I::LocalGet(1),
            AT,
            I::I32Load(mem(0, 2)),
            I::LocalTee(3),
            I::I64ExtendI32U,
            I::I64Add,
            call(STR_ALLOC),
            I::LocalTee(4),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalGet(0),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalGet(2),
            WIDEN,
            copy(),
            I::LocalGet(4),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalGet(2),
            WIDEN,
            ADD,
            I::LocalGet(1),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalGet(3),
            WIDEN,
            copy(),
            I::LocalGet(4),
        ],
    );

    // str_append(a, b, owned) -> str: `a + b`, which takes over `a` if it's
    // `owned`, as nothing else then refers to it; locals: len a 3, bytes for
    // both 4, the block 5
    let mut body = vec![
        I::LocalGet(2),
        I::I32Eqz,
        I::If(empty),
        I::LocalGet(0),
        I::LocalGet(1),
        call(STR_CONCAT),
        I::Return,
        I::End,
        I::LocalGet(0),
        AT,
        I::I64Load32U(mem(0, 2)),
        I::LocalTee(3),
        I::LocalGet(1),
        AT,
        I::I64Load32U(mem(0, 2)),
        I::I64Add,
        I::I64Const(4),
        I::I64Add,
        I::LocalTee(4),
        I::I64Const(u32::MAX as i64 + 4),
        I::I64GtU,
        I::If(empty),
        I::I64Const(TOO_MUCH),
        I::Call(MAKE_ROOM),
        I::End,
    ];
    body.extend(block_of(0));
    body.extend([I::LocalSet(5), I::LocalGet(4)]);
    body.extend(size_of(5));
    body.extend([
        I::I64Const(HEADER),
        I::I64Sub,
        I::I64GtU,
        I::If(empty),
        I::LocalGet(0),
        // room for as much as makes copying rare: half, or an eighth if big
        I::LocalGet(4),
        I::LocalGet(4),
        I::I64Const(3),
        I::I64Const(1),
        I::LocalGet(4),
        I::I64Const(1 << 20),
        I::I64GeU,
        I::Select,
        I::I64ShrU,
        I::I64Add,
        call(RESIZE),
        I::LocalSet(0),
        I::End,
        I::LocalGet(0),
        AT,
        I::LocalGet(3),
        FROM_I64,
        ADD,
        I::I32Const(4),
        WIDEN,
        ADD,
        I::LocalGet(1),
        AT,
        I::I32Const(4),
        WIDEN,
        ADD,
        I::LocalGet(1),
        AT,
        I::I32Load(mem(0, 2)),
        WIDEN,
        copy(),
        I::LocalGet(0),
        AT,
        I::LocalGet(4),
        I::I64Const(4),
        I::I64Sub,
        I::I32WrapI64,
        I::I32Store(mem(0, 2)),
        // it no longer has the hash it had
        I::LocalGet(0),
        AT,
        I::I32Const(4),
        WIDEN,
        SUB,
        I::I32Const(heap::LEAF as i32),
        I::I32Store(mem(0, 2)),
        I::LocalGet(0),
    ]);
    let str_append = helper(&[I32, I32, I32], &[I32], &[I64, I64, I64], body);

    // str_len(s) -> int, counting code points as the bytes that don't
    // continue one; locals: p 1, end 2, count 3
    let str_len = helper(
        &[I32],
        &[I64],
        &[ADDRESS, ADDRESS, I64],
        [
            I::LocalGet(0),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalTee(1),
            I::LocalGet(0),
            AT,
            I::I32Load(mem(0, 2)),
            WIDEN,
            ADD,
            I::LocalSet(2),
            I::Block(empty),
            I::Loop(empty),
            I::LocalGet(1),
            I::LocalGet(2),
            GE_U,
            I::BrIf(1),
            I::LocalGet(3),
            I::LocalGet(1),
            I::I32Load8U(mem(0, 0)),
            I::I32Const(0xc0),
            I::I32And,
            I::I32Const(0x80),
            I::I32Ne,
            I::I64ExtendI32U,
            I::I64Add,
            I::LocalSet(3),
            I::LocalGet(1),
            I::I32Const(1),
            WIDEN,
            ADD,
            I::LocalSet(1),
            I::Br(0),
            I::End,
            I::End,
            I::LocalGet(3),
        ],
    );

    // float_mod(a, b) -> a % b, for a b that isn't zero, as CPython does it;
    // local 2: the result
    let float_mod = helper(
        &[F64, F64],
        &[F64],
        &[F64],
        [
            I::LocalGet(0),
            I::LocalGet(1),
            call(FMOD),
            I::LocalTee(2),
            I::F64Const(0.0.into()),
            I::F64Eq,
            I::If(BlockType::Result(F64)),
            I::F64Const(0.0.into()),
            I::LocalGet(1),
            I::F64Copysign,
            I::Else,
            I::LocalGet(2),
            I::LocalGet(1),
            I::F64Add,
            I::LocalGet(2),
            I::LocalGet(1),
            I::F64Const(0.0.into()),
            I::F64Lt,
            I::LocalGet(2),
            I::F64Const(0.0.into()),
            I::F64Lt,
            I::I32Ne,
            I::Select,
            I::End,
        ],
    );

    // float_floor_div(a, b) -> a // b, for a b that isn't zero, as CPython does
    // it; locals: the remainder 2, the quotient 3, its floor 4
    let float_floor_div = helper(
        &[F64, F64],
        &[F64],
        &[F64, F64, F64],
        [
            I::LocalGet(0),
            I::LocalGet(0),
            I::LocalGet(1),
            call(FMOD),
            I::LocalTee(2),
            I::F64Sub,
            I::LocalGet(1),
            I::F64Div,
            I::LocalSet(3),
            I::LocalGet(2),
            I::F64Const(0.0.into()),
            I::F64Ne,
            I::LocalGet(1),
            I::F64Const(0.0.into()),
            I::F64Lt,
            I::LocalGet(2),
            I::F64Const(0.0.into()),
            I::F64Lt,
            I::I32Ne,
            I::I32And,
            I::If(empty),
            I::LocalGet(3),
            I::F64Const(1.0.into()),
            I::F64Sub,
            I::LocalSet(3),
            I::End,
            I::LocalGet(3),
            I::F64Const(0.0.into()),
            I::F64Eq,
            I::If(empty),
            I::F64Const(0.0.into()),
            I::LocalGet(0),
            I::LocalGet(1),
            I::F64Div,
            I::F64Copysign,
            I::Return,
            I::End,
            // the division may have rounded it to just below a whole number
            I::LocalGet(3),
            I::F64Floor,
            I::LocalTee(4),
            I::F64Const(1.0.into()),
            I::F64Add,
            I::LocalGet(4),
            I::LocalGet(3),
            I::LocalGet(4),
            I::F64Sub,
            I::F64Const(0.5.into()),
            I::F64Gt,
            I::Select,
        ],
    );

    let mut all = vec![
        alloc,
        list_push,
        dict_get,
        dict_set,
        dict_find,
        str_hash,
        str_eq,
        str_concat,
        str_len,
        // Calling a function that can throw saves every register, so only this
        // one does, and `encode` keeps it from being inlined.
        helper(
            &[I32, I32],
            &[],
            &[],
            &[I::LocalGet(0), I::LocalGet(1), I::Throw(TAG)],
        ),
        // str_new(address, len) -> a str of those bytes; local 2: the str
        helper(
            &[ADDRESS, I32],
            &[I32],
            &[I32],
            [
                I::LocalGet(1),
                I::I64ExtendI32U,
                call(STR_ALLOC),
                I::LocalTee(2),
                AT,
                I::I32Const(4),
                WIDEN,
                ADD,
                I::LocalGet(0),
                I::LocalGet(1),
                WIDEN,
                copy(),
                I::LocalGet(2),
            ],
        ),
        fmod(),
        float_mod,
        float_floor_div,
        int_div(),
        take,
        release,
        free,
        resize,
        list_grow,
        str_alloc,
    ];
    // write(address, len)
    let vector = |start: &[I<'static>], len: u32| {
        let mut is = vec![I::I32Const(0), WIDEN];
        is.extend_from_slice(start);
        is.extend([
            I::I32Store(mem(0, 2)),
            I::I32Const(0),
            WIDEN,
            I::LocalGet(len),
            I::I32Store(mem(4, 2)),
            I::I32Const(1),
            I::I32Const(0),
            I::I32Const(1),
            I::I32Const(NWRITTEN),
            I::Call(FD_WRITE),
        ]);
        is
    };
    let mut body = Vec::new();
    if wide {
        // WASI takes only 32-bit addresses, so what's past those is copied, a
        // piece at a time, until it's all written or no more can be; local 2:
        // the piece's length
        body.extend([
            I::LocalGet(0),
            I::LocalGet(1),
            WIDEN,
            ADD,
            I::I64Const(32),
            I::I64ShrU,
            I::I64Eqz,
            I::I32Eqz,
            I::If(empty),
            I::Loop(empty),
            I::I32Const(SCRATCH),
            WIDEN,
            I::LocalGet(0),
            I::LocalGet(1),
            I::I32Const(DIGITS - SCRATCH),
            I::LocalGet(1),
            I::I32Const(DIGITS - SCRATCH),
            I::I32LtU,
            I::Select,
            I::LocalTee(2),
            WIDEN,
            copy(),
            I::LocalGet(0),
            I::LocalGet(2),
            WIDEN,
            ADD,
            I::LocalSet(0),
            I::LocalGet(1),
            I::LocalGet(2),
            I::I32Sub,
            I::LocalSet(1),
        ]);
        body.extend(vector(&[I::I32Const(SCRATCH)], 2));
        body.extend([
            I::I32Eqz,
            I::LocalGet(1),
            I::I32Const(0),
            I::I32Ne,
            I::I32And,
            I::BrIf(0),
            I::End,
            I::Return,
            I::End,
        ]);
    }
    body.extend(vector(&[I::LocalGet(0), TO_I64, I::I32WrapI64], 1));
    body.push(I::Drop);
    let write = helper(&[ADDRESS, I32], &[], &[I32], body);

    // int_digits(value) -> where its text starts, ending at DIGITS; locals:
    // position 1, magnitude 2
    let int_digits = helper(
        &[I64],
        &[I32],
        &[I32, I64],
        [
            I::I32Const(DIGITS),
            I::LocalSet(1),
            I::LocalGet(0),
            I::I64Const(0),
            I::I64LtS,
            I::If(empty),
            I::I64Const(0),
            I::LocalGet(0),
            I::I64Sub,
            I::LocalSet(2),
            I::Else,
            I::LocalGet(0),
            I::LocalSet(2),
            I::End,
            I::Loop(empty),
            I::LocalGet(1),
            I::I32Const(1),
            I::I32Sub,
            I::LocalTee(1),
            WIDEN,
            I::LocalGet(2),
            I::I64Const(10),
            I::I64RemU,
            I::I32WrapI64,
            I::I32Const(b'0' as i32),
            I::I32Add,
            I::I32Store8(mem(0, 0)),
            I::LocalGet(2),
            I::I64Const(10),
            I::I64DivU,
            I::LocalTee(2),
            I::I64Const(0),
            I::I64Ne,
            I::BrIf(0),
            I::End,
            I::LocalGet(0),
            I::I64Const(0),
            I::I64LtS,
            I::If(empty),
            I::LocalGet(1),
            I::I32Const(1),
            I::I32Sub,
            I::LocalTee(1),
            WIDEN,
            I::I32Const(b'-' as i32),
            I::I32Store8(mem(0, 0)),
            I::End,
            I::LocalGet(1),
        ],
    );

    all.push(write);
    all.push(int_digits);
    all.push(str_append);
    all.extend(decimals(base));
    all.extend([new_hash, dict_grow, int_hash]);
    all.extend(slices(base));
    all
}

/// Numbers a function's variables and their fields, as `x` or `x.f`.
#[derive(Default)]
struct Paths {
    numbers: HashMap<String, usize>,
    /// For each path, itself and those within it.
    within: Vec<Vec<usize>>,
}

impl Paths {
    fn number(&mut self, path: &str) -> usize {
        if let Some(&n) = self.numbers.get(path) {
            return n;
        }
        let n = self.within.len();
        self.numbers.insert(path.into(), n);
        self.within.push(vec![n]);
        for (dot, _) in path.match_indices('.') {
            let outer = self.number(&path[..dot]);
            self.within[outer].push(n);
        }
        n
    }
}

#[derive(Clone, Default)]
struct Bits(Vec<u64>);

impl Bits {
    fn contains(&self, n: usize) -> bool {
        let bits = self.0.get(n / 64);
        bits.is_some_and(|bits| bits & (1 << (n % 64)) != 0)
    }

    fn insert(&mut self, n: usize) {
        if self.0.len() <= n / 64 {
            self.0.resize(n / 64 + 1, 0);
        }
        self.0[n / 64] |= 1 << (n % 64);
    }

    fn remove(&mut self, n: usize) {
        if let Some(bits) = self.0.get_mut(n / 64) {
            *bits &= !(1 << (n % 64));
        }
    }

    fn add(&mut self, other: &Bits) {
        let len = self.0.len().max(other.0.len());
        self.0.resize(len, 0);
        for (bits, more) in self.0.iter_mut().zip(&other.0) {
            *bits |= more;
        }
    }

    fn keep(&mut self, other: &Bits) {
        self.0.truncate(other.0.len());
        for (bits, others) in self.0.iter_mut().zip(&other.0) {
            *bits &= others;
        }
    }
}

/// What's known at a point in a function. It's copied at each branch, so it's
/// in bits.
#[derive(Clone, Default)]
struct Flow {
    /// Which of `Paths` hold a value rather than `None`.
    known: Bits,
    /// Which locals have certainly been assigned.
    assigned: Bits,
    /// The point can't be reached.
    dead: bool,
}

impl Flow {
    fn knows(&self, paths: &Paths, path: &str) -> bool {
        let n = paths.numbers.get(path);
        n.is_some_and(|n| self.known.contains(*n))
    }

    fn learn(&mut self, paths: &mut Paths, learned: &HashSet<String>) {
        for path in learned {
            self.known.insert(paths.number(path));
        }
    }

    fn forget(&mut self, paths: &Paths, forgotten: &HashSet<String>) {
        let numbers = forgotten.iter().filter_map(|p| paths.numbers.get(p));
        for &n in numbers.flat_map(|n| &paths.within[*n]) {
            self.known.remove(n);
        }
    }

    /// Adds what `other` knows.
    fn add(&mut self, other: &Flow) {
        self.known.add(&other.known);
        self.assigned.add(&other.assigned);
    }

    fn join(mut self, other: Flow) -> Flow {
        match (self.dead, other.dead) {
            (true, _) => other,
            (_, true) => self,
            _ => {
                self.known.keep(&other.known);
                self.assigned.keep(&other.assigned);
                self
            }
        }
    }
}

/// `x` for a name, `x.f` for a field.
fn path(e: &Expr) -> Option<String> {
    match e {
        Expr::Name(n) => Some(n.id.to_string()),
        Expr::Attribute(a) => Some(format!("{}.{}", path(&a.value)?, a.attr)),
        _ => None,
    }
}

/// The paths a body assigns anywhere within it.
#[derive(Default)]
struct Assigned(HashSet<String>);

impl Assigned {
    fn by<'a>(bodies: impl IntoIterator<Item = &'a [Stmt]>) -> HashSet<String> {
        let mut found = Assigned::default();
        for body in bodies {
            found.visit_body(body);
        }
        found.0
    }
}

impl<'a> Visitor<'a> for Assigned {
    fn visit_stmt(&mut self, s: &'a Stmt) {
        match s {
            Stmt::Assign(a) => self.0.extend(a.targets.iter().filter_map(path)),
            Stmt::AnnAssign(a) => self.0.extend(path(&a.target)),
            Stmt::AugAssign(a) => self.0.extend(path(&a.target)),
            Stmt::For(f) => self.0.extend(path(&f.target)),
            Stmt::Try(t) => {
                for ruff_python_ast::ExceptHandler::ExceptHandler(h) in &t.handlers {
                    self.0.extend(h.name.as_ref().map(|n| n.to_string()));
                }
            }
            _ => {}
        }
        walk_stmt(self, s);
    }
}

/// What's added to `name` by an expression like `name + a + b`.
fn added<'e>(name: &str, e: &'e Expr) -> Option<Vec<&'e Expr>> {
    let Expr::BinOp(b) = e else { return None };
    if b.op != Operator::Add {
        return None;
    }
    let mut pieces = match &*b.left {
        Expr::Name(n) if n.id.as_str() == name => Vec::new(),
        left => added(name, left)?,
    };
    pieces.push(&*b.right);
    Some(pieces)
}

/// The variables a body adds to, which may be strs it builds.
#[derive(Default)]
struct Built(HashSet<String>);

impl<'a> Visitor<'a> for Built {
    fn visit_stmt(&mut self, s: &'a Stmt) {
        match s {
            Stmt::Assign(a) => {
                if let [Expr::Name(n)] = a.targets.as_slice()
                    && added(n.id.as_str(), &a.value).is_some()
                {
                    self.0.insert(n.id.to_string());
                }
            }
            Stmt::AugAssign(a) if a.op == Operator::Add => {
                if let Expr::Name(n) = &*a.target {
                    self.0.insert(n.id.to_string());
                }
            }
            _ => {}
        }
        walk_stmt(self, s);
    }
}

/// The expressions and bodies directly in a statement, or an expression's own.
#[derive(Default)]
struct Parts<'a> {
    exprs: Vec<&'a Expr>,
    bodies: Vec<&'a [Stmt]>,
}

impl<'a> Visitor<'a> for Parts<'a> {
    fn visit_expr(&mut self, e: &'a Expr) {
        self.exprs.push(e);
    }

    fn visit_body(&mut self, body: &'a [Stmt]) {
        self.bodies.push(body);
    }

    fn visit_annotation(&mut self, _: &'a Expr) {}
}

/// What a call gives a parameter, by its position or its name.
fn argument_for<'e>(
    name: &str,
    at: usize,
    args: &'e ruff_python_ast::Arguments,
) -> Option<&'e Expr> {
    let named = |k: &&ruff_python_ast::Keyword| k.arg.as_ref().is_some_and(|n| n == name);
    let given = args.args.get(at);
    given.or_else(|| args.keywords.iter().find(named).map(|k| &k.value))
}

/// The t-string in a call that decides what `f` returns. The call doesn't
/// write the first `skip` parameters.
fn template_argument<'e>(
    f: &HostFunction,
    skip: usize,
    args: &'e ruff_python_ast::Arguments,
) -> Result<&'e ruff_python_ast::ExprTString> {
    let params = &f.params[skip..];
    let i = params.iter().position(|p| p.ty == Type::Template);
    let i = i.expect("checked to have one");
    let name = &f.name;
    match argument_for(&params[i].name, i, args) {
        Some(Expr::TString(t)) => Ok(t),
        Some(e) => Err(format!(
            "`{name}` needs a t-string written in the call, as in {name}(t\"...\")"
        )
        .into())
        .at(e),
        None => Err(format!("`{name}` needs `{}`", params[i].name).into()),
    }
}

/// The locals holding an f-string's parts so far. Each full group is joined
/// into one part of the next, as Cranelift takes very long over a function with
/// thousands of locals in use at once.
#[derive(Default)]
struct Pieces(Vec<Vec<u32>>);

impl Pieces {
    const GROUP: usize = 32;
}

/// What a call gives for one parameter.
enum Arg<'a> {
    Expr(&'a Expr),
    /// A local its value is already in.
    Local(u32),
    Default(&'a Value),
}

type Facts = HashSet<String>;

/// What `test` shows isn't `None` when it's true and when it's false.
fn facts(test: &Expr) -> (Facts, Facts) {
    match test {
        Expr::Compare(c) => {
            let ([op], [left, right]) = (&c.ops[..], &c.operands[..]) else {
                return Default::default();
            };
            let Some(tested) = against_none(left, right) else {
                return Default::default();
            };
            let found = path(tested).into_iter().collect();
            match op {
                CmpOp::Is | CmpOp::Eq => (Facts::new(), found),
                CmpOp::IsNot | CmpOp::NotEq => (found, Facts::new()),
                _ => Default::default(),
            }
        }
        Expr::UnaryOp(u) if u.op == UnaryOp::Not => {
            let (yes, no) = facts(&u.operand);
            (no, yes)
        }
        Expr::BoolOp(b) => {
            let all = b.values.iter().map(facts);
            let either = |a: Facts, b: Facts| a.intersection(&b).cloned().collect::<Facts>();
            let both = |a: Facts, b: Facts| {
                let (mut more, fewer) = if a.len() < b.len() { (b, a) } else { (a, b) };
                more.extend(fewer);
                more
            };
            all.reduce(|(yes, no), (y, n)| {
                if b.op == BoolOp::And {
                    (both(yes, y), either(no, n))
                } else {
                    (either(yes, y), both(no, n))
                }
            })
            .unwrap_or_default()
        }
        _ => Default::default(),
    }
}

/// Whether an int is a literal that a float holds exactly.
fn exact(e: &Expr) -> bool {
    matches!(literal(e), Some(Value::Int(i)) if (-EXACT..=EXACT).contains(&i))
}

/// The other side of a comparison with a literal `None`.
fn against_none<'a>(left: &'a Expr, right: &'a Expr) -> Option<&'a Expr> {
    match (left, right) {
        (e, Expr::NoneLiteral(_)) | (Expr::NoneLiteral(_), e) => Some(e),
        _ => None,
    }
}

struct FnCtx<'a> {
    sigs: &'a HashMap<String, Sig>,
    /// How the program's imports are named, from `IMPORTABLE`.
    imported: &'a HashSet<&'static str>,
    records: &'a Records,
    host: &'a Host,
    pool: &'a mut Pool,
    base: u32,
    ret: Type,
    locals: HashMap<String, (u32, Type)>,
    nparams: u32,
    params: Vec<ValType>,
    extra: Vec<ValType>,
    temps: HashMap<&'static str, u32>,
    /// Those `hold` gave the statements being compiled, outermost first.
    held: Vec<(ValType, u32)>,
    /// Those of statements that are done.
    free: HashMap<ValType, Vec<u32>>,
    /// What `type_of` found in this statement.
    found: HashMap<TextRange, Type>,
    code: Vec<I<'static>>,
    depth: u32,
    flow: Flow,
    paths: Paths,
    /// For each local that's read where it may not have been assigned, the one
    /// that says whether it has.
    flags: HashMap<u32, u32>,
    /// Locals that are never pointers.
    plain: HashSet<u32>,
    /// The variables that are added to, and for the local of each that's a
    /// `str`, the one that says whether nothing else refers to it, so that it
    /// can grow where it is.
    built: HashSet<String>,
    owned: HashMap<u32, u32>,
    /// Each enclosing loop's (break, continue) label depths, and whether a
    /// `break` leaves it.
    loops: Vec<(u32, u32, bool)>,
    /// Exceptions available to a bare `raise`, innermost last.
    handling: Vec<Handling>,
    /// Each enclosing `try ... finally`, innermost last.
    finally: Vec<Finally>,
    /// Where a `return` inside a `try ... finally` keeps its value.
    ret_local: Option<u32>,
}

/// A `return`, or a `br` to an absolute label depth.
#[derive(Clone, Copy, PartialEq)]
enum Jump {
    Return,
    Br(u32),
}

#[derive(Clone, Copy)]
struct Handling {
    kind: u32,
    message: u32,
    /// In `finally`, the exception is active only if it caused entry.
    action: Option<u32>,
}

/// A `try ... finally` being compiled. A jump out of it sets `action` to
/// the jump's number in `jumps` + 1 and leaves the block at depth `start`,
/// after which the `finally` body runs and the jump goes on.
struct Finally {
    start: u32,
    action: u32,
    /// What a `return` that's waiting for this gives. Another `return` in the
    /// `finally` body can be abandoned, so it mustn't replace this.
    returned: u32,
    jumps: Vec<Jump>,
}

impl<'a> FnCtx<'a> {
    fn new(
        sigs: &'a HashMap<String, Sig>,
        sig: &Sig,
        base: u32,
        imported: &'a HashSet<&'static str>,
        records: &'a Records,
        host: &'a Host,
        pool: &'a mut Pool,
    ) -> Self {
        FnCtx {
            sigs,
            imported,
            records,
            host,
            pool,
            base,
            ret: sig.ret.clone(),
            locals: HashMap::new(),
            nparams: sig.params.len() as u32,
            params: sig.params.iter().map(Type::val).collect(),
            extra: Vec::new(),
            temps: HashMap::new(),
            held: Vec::new(),
            free: HashMap::new(),
            found: HashMap::new(),
            code: Vec::new(),
            depth: 0,
            flow: Flow::default(),
            paths: Paths::default(),
            flags: HashMap::new(),
            plain: HashSet::new(),
            built: HashSet::new(),
            owned: HashMap::new(),
            loops: Vec::new(),
            handling: Vec::new(),
            finally: Vec::new(),
            ret_local: None,
        }
    }

    fn finish(self) -> roots::Code {
        let mut body = Vec::with_capacity(self.code.len());
        for i in self.code {
            // a loop can assign a local after code that reads it, so the flags
            // are only all known now
            let (flag, owned) = match &i {
                I::LocalSet(local) => (self.flags.get(local), self.owned.get(local)),
                _ => (None, None),
            };
            body.push(i);
            for (local, value) in [(flag, 1), (owned, 0)] {
                if let Some(&local) = local {
                    body.extend([I::I32Const(value), I::LocalSet(local)]);
                }
            }
        }
        roots::Code {
            params: self.params,
            locals: self.extra,
            body,
            plain: self.plain,
        }
    }

    /// Notes whether a variable's local is never a pointer.
    fn note_plain(&mut self, local: u32, ty: &Type) {
        if !ty.is_pointer() && *ty != Type::Exception {
            self.plain.insert(local);
        }
    }

    fn new_local(&mut self, ty: ValType) -> u32 {
        self.extra.push(ty);
        self.nparams + self.extra.len() as u32 - 1
    }

    /// Scratch locals live only within one instruction sequence, so one per
    /// role is enough for the whole function.
    fn temp(&mut self, role: &'static str, ty: ValType) -> u32 {
        if let Some(&i) = self.temps.get(role) {
            return i;
        }
        let i = self.new_local(ty);
        self.temps.insert(role, i);
        i
    }

    /// A local for the rest of the statement, which later ones use again:
    /// Cranelift's time and memory grow with a function's locals times its
    /// blocks.
    fn hold(&mut self, ty: ValType) -> u32 {
        let free = self.free.get_mut(&ty).and_then(Vec::pop);
        let i = free.unwrap_or_else(|| self.new_local(ty));
        self.held.push((ty, i));
        i
    }

    fn emit(&mut self, is: impl IntoIterator<Item = I<'static>>) {
        self.code.extend(is);
    }

    fn call(&mut self, helper: u32) {
        self.code.push(I::Call(self.base + helper));
    }

    fn block(&mut self, body: &[Stmt]) -> Result<()> {
        for s in body {
            let held = self.held.len();
            self.found.clear();
            self.stmt(s)?;
            check_size(self.code.len(), self.pool.size).at(s)?;
            for (ty, i) in self.held.drain(held..) {
                self.free.entry(ty).or_default().push(i);
            }
        }
        Ok(())
    }

    /// The type `e` would have, emitting nothing. It's kept, as `e` is then
    /// compiled again, and would be twice as often for each level it nests.
    fn type_of(&mut self, e: &Expr) -> Result<Type> {
        if let Some(ty) = self.found.get(&e.range()) {
            return Ok(ty.clone());
        }
        let mark = self.code.len();
        let ty = self.expr(e)?;
        self.code.truncate(mark);
        self.found.insert(e.range(), ty.clone());
        Ok(ty)
    }

    fn assign_name(&mut self, name: &str, ty: Type) -> Result<()> {
        let index = match self.locals.get(name) {
            Some((i, t)) if *t == ty => *i,
            Some((_, t)) => return Err(format!("`{name}` is {t}, not {ty}").into()),
            None => {
                let i = self.new_local(ty.val());
                self.note_plain(i, &ty);
                self.locals.insert(name.into(), (i, ty));
                i
            }
        };
        self.set_name(index);
        Ok(())
    }

    /// Moves what's on the stack to a variable's local.
    fn set_name(&mut self, index: u32) {
        self.emit([I::LocalSet(index)]);
        self.flow.assigned.insert(index as usize);
    }

    /// Leaves a variable's value on the stack, raising if it may have none and
    /// doesn't.
    fn read_name(&mut self, name: &str) -> Result<Type> {
        let (index, ty) = self
            .locals
            .get(name)
            .cloned()
            .ok_or(format!("unknown `{name}`"))?;
        if index >= self.nparams && !self.flow.assigned.contains(index as usize) {
            let flag = match self.flags.get(&index) {
                Some(&flag) => flag,
                None => {
                    let flag = self.new_local(ValType::I32);
                    self.flags.insert(index, flag);
                    self.plain.insert(flag);
                    flag
                }
            };
            self.emit([I::LocalGet(flag), I::I32Eqz]);
            self.raise_if(
                UNBOUND_LOCAL,
                &format!(
                    "cannot access local variable '{name}' where it is not associated with a value"
                ),
            );
        }
        self.emit([I::LocalGet(index)]);
        if matches!(ty, Type::Str | Type::Bytes) && self.built.contains(name) {
            let owned = self.owned(index);
            self.emit([I::I32Const(0), I::LocalSet(owned)]);
        }
        Ok(ty)
    }

    /// The local that says whether a variable's `str` or `bytes` is only its own.
    fn owned(&mut self, index: u32) -> u32 {
        if let Some(&owned) = self.owned.get(&index) {
            return owned;
        }
        let owned = self.new_local(ValType::I32);
        self.owned.insert(index, owned);
        self.plain.insert(owned);
        owned
    }

    /// `expr`, for a value that's only looked at before anything can change it.
    fn borrow(&mut self, e: &Expr) -> Result<Type> {
        let ty = self.expr(e)?;
        if let [.., I::I32Const(0), I::LocalSet(local)] = self.code[..]
            && self.owned.values().any(|owned| *owned == local)
        {
            self.code.truncate(self.code.len() - 2);
        }
        Ok(ty)
    }

    /// Adds to a variable, if it's a `str` or `bytes` and so are the `pieces`.
    fn append(&mut self, name: &str, pieces: &[&Expr]) -> Result<bool> {
        let Some((index, ty @ (Type::Str | Type::Bytes))) = self.locals.get(name).cloned() else {
            return Ok(false);
        };
        // an analysis notes the types of the whole sum
        if self.pool.notes.is_some() {
            return Ok(false);
        }
        for piece in pieces {
            if self.type_of(piece)? != ty {
                return Ok(false);
            }
        }
        self.read_name(name)?;
        // all but the check that it's assigned
        self.code.truncate(self.code.len() - 3);
        let mut held = Vec::new();
        for piece in pieces {
            self.expr(piece)?;
            let at = self.hold(ValType::I32);
            self.emit([I::LocalSet(at)]);
            held.push(at);
        }
        let owned = self.owned(index);
        for at in held {
            self.emit([I::LocalGet(index), I::LocalGet(at), I::LocalGet(owned)]);
            self.call(STR_APPEND);
            self.set_name(index);
            self.emit([I::I32Const(1), I::LocalSet(owned)]);
        }
        Ok(true)
    }

    fn stmt(&mut self, s: &Stmt) -> Result<()> {
        if self.pool.notes.is_none() {
            return self.statement(s).at(s);
        }
        let flow = self.flow.clone();
        if !self.attempt(|f| f.statement(s))
            && !matches!(s, Stmt::FunctionDef(_) | Stmt::ClassDef(_))
        {
            self.flow = flow.clone();
            let mut parts = Parts::default();
            walk_stmt(&mut parts, s);
            for e in parts.exprs {
                self.explore(e);
            }
            for body in parts.bodies {
                let range = |s: &Stmt| (s.start().to_u32(), s.end().to_u32());
                let (Some(first), Some(last)) = (body.first(), body.last()) else {
                    continue;
                };
                let within = (range(first).0, 0)..(range(last).1, 0);
                let notes = self.pool.notes.as_ref();
                if notes.is_some_and(|n| n.range(within).next().is_none()) {
                    self.block(body)?;
                }
            }
            self.flow = flow;
        }
        Ok(())
    }

    /// For an analysis: compiles something, undoing it if it's wrong. Gives
    /// whether it was right.
    fn attempt<T>(&mut self, compile: impl FnOnce(&mut Self) -> Result<T>) -> bool {
        let (code, depth) = (self.code.len(), self.depth);
        let (loops, handling) = (self.loops.len(), self.handling.len());
        let finally = self.finally.len();
        let right = compile(self).is_ok();
        if !right {
            self.code.truncate(code);
            self.depth = depth;
            self.loops.truncate(loops);
            self.handling.truncate(handling);
            self.finally.truncate(finally);
        }
        right
    }

    /// For an analysis: notes the types of what it can within an expression
    /// that may be wrong, or in a statement that is.
    fn explore(&mut self, e: &Expr) {
        let at = (e.start().to_u32(), e.end().to_u32());
        let notes = self.pool.notes.as_ref();
        if notes.is_some_and(|n| n.contains_key(&at)) || self.attempt(|f| f.wide(e)) {
            return;
        }
        let mut parts = Parts::default();
        walk_expr(&mut parts, e);
        for e in parts.exprs {
            self.explore(e);
        }
    }

    /// Notes the type of what's at `node`, if this is an analysis.
    fn note(&mut self, node: &impl Ranged, ty: impl FnOnce() -> String) {
        if let Some(notes) = &mut self.pool.notes {
            notes.insert((node.start().to_u32(), node.end().to_u32()), ty());
        }
    }

    fn statement(&mut self, s: &Stmt) -> Result<()> {
        match s {
            Stmt::Assign(a) => {
                let [target] = a.targets.as_slice() else {
                    return Err("one assignment target only".into());
                };
                match target {
                    Expr::Name(n) => match self.locals.get(n.id.as_str()).cloned() {
                        Some((index, ty)) => {
                            self.note(target, || ty.to_string());
                            let name = n.id.as_str();
                            if let Some(pieces) = added(name, &a.value)
                                && self.append(name, &pieces)?
                            {
                                return Ok(());
                            }
                            let known = self.expect_known(&a.value, &ty)?;
                            self.set_name(index);
                            self.assigned(target, known);
                            Ok(())
                        }
                        None => {
                            let ty = self.expr(&a.value)?;
                            self.note(target, || ty.to_string());
                            self.assign_name(n.id.as_str(), ty)
                        }
                    },
                    Expr::Subscript(sub) => {
                        let ty = match self.type_of(&sub.value)? {
                            Type::List(_) if sub.slice.is_slice_expr() => {
                                return Err(NO_SLICE_TARGET.into());
                            }
                            Type::List(elem) => *elem,
                            Type::Dict(_, value) => *value,
                            Type::Bytes => return Err("bytes can't be changed".into()),
                            other => return Err(format!("{other} can't be indexed").into()),
                        };
                        // the value first, as in Python: it may raise, or
                        // move the container's elements
                        self.expect(&a.value, &ty)?;
                        let value = self.stash(&ty);
                        self.place(&sub.value, &sub.slice, true)?;
                        self.emit([I::LocalGet(value), ty.store(0)]);
                        Ok(())
                    }
                    Expr::Attribute(attr) => {
                        let mark = self.code.len();
                        let (offset, ty) = self.field(attr)?;
                        self.code.truncate(mark);
                        let known = self.expect_known(&a.value, &ty)?;
                        let value = self.stash(&ty);
                        self.field(attr)?;
                        self.emit([I::LocalGet(value), ty.store(offset)]);
                        self.assigned(target, known);
                        Ok(())
                    }
                    _ => Err("unsupported assignment target".into()),
                }
            }
            Stmt::AnnAssign(a) => {
                let Expr::Name(n) = &*a.target else {
                    return Err("unsupported assignment target".into());
                };
                let ty = annotation(&a.annotation, &|n| self.records.contains_key(n))?;
                self.note(&*a.target, || ty.to_string());
                if self.pool.notes.is_some() && !self.locals.contains_key(n.id.as_str()) {
                    // known even if its value is wrong
                    let index = self.new_local(ty.val());
                    self.locals.insert(n.id.to_string(), (index, ty.clone()));
                }
                let value = a.value.as_deref().ok_or("a declaration needs a value")?;
                let known = self.expect_known(value, &ty)?;
                self.assign_name(n.id.as_str(), ty)?;
                self.assigned(&a.target, known);
                Ok(())
            }
            Stmt::AugAssign(a) => match &*a.target {
                Expr::Name(n) => {
                    let (index, ty) = self
                        .locals
                        .get(n.id.as_str())
                        .cloned()
                        .ok_or(format!("unknown `{}`", n.id))?;
                    if a.op == Operator::Add && self.append(n.id.as_str(), &[&a.value])? {
                        return Ok(());
                    }
                    let left = self.expr(&a.target)?;
                    let right = self.expr(&a.value)?;
                    let result = self.arith(a.op, left, right)?;
                    self.convert(&result, &ty)?;
                    self.set_name(index);
                    Ok(())
                }
                Expr::Subscript(sub) => {
                    let mut find = FindCall(false);
                    find.visit_expr(&a.value);
                    if find.0 {
                        // a call may move the container's elements, so the
                        // place is found again for the result
                        let container = self.expr(&sub.value)?;
                        self.index(&sub.slice, &container)?;
                        let (c, i) = (
                            self.temp("aug container", ValType::I32),
                            self.temp("aug index", ValType::I64),
                        );
                        self.emit([
                            I::LocalSet(i),
                            I::LocalSet(c),
                            I::LocalGet(c),
                            I::LocalGet(i),
                        ]);
                        let ty = self.locate(&container, false)?;
                        self.emit([ty.load(0)]);
                        let right = self.expr(&a.value)?;
                        let result = self.arith(a.op, ty.clone(), right)?;
                        self.convert(&result, &ty)?;
                        let value = self.stash(&ty);
                        self.emit([I::LocalGet(c), I::LocalGet(i)]);
                        self.locate(&container, true)?;
                        self.emit([I::LocalGet(value), ty.store(0)]);
                        return Ok(());
                    }
                    let ty = self.place(&sub.value, &sub.slice, false)?;
                    let at = self.temp("aug", ADDRESS);
                    self.emit([I::LocalTee(at), I::LocalGet(at), ty.load(0)]);
                    let right = self.expr(&a.value)?;
                    let result = self.arith(a.op, ty.clone(), right)?;
                    self.convert(&result, &ty)?;
                    self.emit([ty.store(0)]);
                    Ok(())
                }
                Expr::Attribute(attr) => {
                    let (offset, ty) = self.field(attr)?;
                    let at = self.temp("aug", ADDRESS);
                    self.emit([I::LocalTee(at), I::LocalGet(at), ty.load(offset)]);
                    let left = self.narrow(&a.target, ty.clone());
                    let right = self.expr(&a.value)?;
                    let result = self.arith(a.op, left, right)?;
                    self.convert(&result, &ty)?;
                    self.emit([ty.store(offset)]);
                    Ok(())
                }
                _ => Err("unsupported assignment target".into()),
            },
            Stmt::If(s) => {
                self.expect(&s.test, &Type::Bool)?;
                self.emit([I::If(BlockType::Empty)]);
                self.depth += 1;
                let (yes, no) = facts(&s.test);
                let mut otherwise = self.flow.clone();
                otherwise.learn(&mut self.paths, &no);
                self.flow.learn(&mut self.paths, &yes);
                self.block(&s.body)?;
                let mut after = std::mem::replace(&mut self.flow, otherwise);
                let mut opened = 1;
                for clause in &s.elif_else_clauses {
                    self.emit([I::Else]);
                    match &clause.test {
                        Some(test) => {
                            self.expect(test, &Type::Bool)?;
                            self.emit([I::If(BlockType::Empty)]);
                            self.depth += 1;
                            opened += 1;
                            let (yes, no) = facts(test);
                            let mut otherwise = self.flow.clone();
                            otherwise.learn(&mut self.paths, &no);
                            self.flow.learn(&mut self.paths, &yes);
                            self.block(&clause.body)?;
                            let flow = std::mem::replace(&mut self.flow, otherwise);
                            after = after.join(flow);
                        }
                        None => self.block(&clause.body)?,
                    }
                }
                for _ in 0..opened {
                    self.emit([I::End]);
                }
                self.depth -= opened;
                self.flow = after.join(std::mem::take(&mut self.flow));
                Ok(())
            }
            Stmt::While(w) => {
                if !w.orelse.is_empty() {
                    return Err("`while ... else` is not supported".into()).at(&w.orelse[0]);
                }
                self.flow.forget(&self.paths, &Assigned::by([&w.body[..]]));
                let mut after = self.flow.clone();
                self.open_loop();
                self.expect(&w.test, &Type::Bool)?;
                self.emit([I::I32Eqz, I::BrIf(1)]);
                let (yes, no) = facts(&w.test);
                self.flow.learn(&mut self.paths, &yes);
                self.block(&w.body)?;
                if !self.close_loop() {
                    after.learn(&mut self.paths, &no);
                    after.dead |= matches!(&*w.test, Expr::BooleanLiteral(b) if b.value);
                }
                self.flow = after;
                Ok(())
            }
            Stmt::For(f) => {
                let mut assigned = Assigned::by([&f.body[..]]);
                assigned.extend(path(&f.target));
                self.flow.forget(&self.paths, &assigned);
                let after = self.flow.clone();
                self.for_loop(f)?;
                self.flow = after;
                Ok(())
            }
            Stmt::Break(_) => {
                let (out, _, broken) = self.loops.last_mut().ok_or("`break` outside a loop")?;
                *broken = true;
                let out = *out;
                self.jump(Jump::Br(out));
                self.flow.dead = true;
                Ok(())
            }
            Stmt::Continue(_) => {
                let (_, again, _) = *self.loops.last().ok_or("`continue` outside a loop")?;
                self.jump(Jump::Br(again));
                self.flow.dead = true;
                Ok(())
            }
            Stmt::Return(r) => {
                let ret = self.ret.clone();
                match r.value.as_deref() {
                    Some(value) => self.expect(value, &ret)?,
                    None if ret.accepts_none() => self.emit([I::I32Const(0)]),
                    None => return Err(format!("`return` needs a value of type {ret}").into()),
                }
                self.flow.dead = true;
                if self.finally.is_empty() {
                    self.emit([I::Return]);
                } else {
                    let at = self.ret_local();
                    self.emit([I::LocalSet(at)]);
                    self.jump(Jump::Return);
                }
                Ok(())
            }
            Stmt::Expr(e) => self.call_stmt(&e.value),
            Stmt::Pass(_) => Ok(()),
            Stmt::Try(t) => self.try_stmt(t),
            Stmt::Raise(r) => {
                self.flow.dead = true;
                if r.cause.is_some() {
                    return Err("`raise ... from` is not supported".into());
                }
                let Some(exc) = &r.exc else {
                    return self.reraise();
                };
                if let Expr::Name(n) = &**exc
                    && let Some((_, Type::Exception)) = self.locals.get(n.id.as_str())
                {
                    self.read_name(n.id.as_str())?;
                    self.unpack();
                    self.throw();
                    return Ok(());
                }
                let (name, args) = match &**exc {
                    Expr::Name(n) => (n.id.as_str(), &[][..]),
                    Expr::Call(c) => match &*c.func {
                        Expr::Name(n) => {
                            Self::no_keywords(n.id.as_str(), &c.arguments)?;
                            (n.id.as_str(), &c.arguments.args[..])
                        }
                        _ => return Err("`raise` needs an exception's name".into()),
                    },
                    _ => return Err("`raise` needs an exception's name".into()),
                };
                let kind = self
                    .host
                    .exceptions
                    .kind(name)
                    .ok_or(format!("unknown exception `{name}`"))?;
                self.not_variable(name)?;
                raisable(name, self.imported)?;
                self.emit([I::I32Const(kind as i32)]);
                match args {
                    [] => {
                        let empty = self.pool.intern("");
                        self.emit([I::I32Const(empty)]);
                    }
                    [message] => {
                        self.expect(message, &Type::Str)?;
                        // Python's `str` of one is its argument's `repr`
                        if self.host.exceptions.root(name) == "KeyError" {
                            self.repr(&Type::Str)?;
                        }
                    }
                    _ => return Err("an exception takes one message".into()),
                }
                self.throw();
                Ok(())
            }
            _ => Err("unsupported statement".into()),
        }
    }

    /// Opens `block { loop {`, where `break` leaves the block and `continue`
    /// starts the loop again.
    fn open_loop(&mut self) {
        self.emit([
            I::Block(BlockType::Empty),
            I::Loop(BlockType::Empty),
            SAFEPOINT,
        ]);
        self.depth += 2;
        self.loops.push((self.depth - 1, self.depth, false));
    }

    /// Whether a `break` leaves the loop.
    fn close_loop(&mut self) -> bool {
        self.emit([I::Br(0), I::End, I::End]);
        self.depth -= 2;
        self.loops.pop().is_some_and(|(_, _, broken)| broken)
    }

    fn for_loop(&mut self, f: &ruff_python_ast::StmtFor) -> Result<()> {
        if f.is_async {
            return Err("`async for` is not supported in a program".into()).at(f);
        }
        if !f.orelse.is_empty() {
            return Err("`for ... else` is not supported".into()).at(&f.orelse[0]);
        }
        let Expr::Name(target) = &*f.target else {
            return Err("a `for` loop needs a plain name".into()).at(&*f.target);
        };
        let target = target.id.as_str();

        if let Expr::Call(call) = &*f.iter
            && let Expr::Name(n) = &*call.func
            && n.id.as_str() == "range"
            && !self.locals.contains_key("range")
        {
            Self::no_keywords("range", &call.arguments)?;
            let (next, end) = (self.hold(ValType::I64), self.hold(ValType::I64));
            match &call.arguments.args[..] {
                [stop] => {
                    self.emit([I::I64Const(0), I::LocalSet(next)]);
                    self.expect(stop, &Type::Int)?;
                }
                [start, stop] => {
                    self.expect(start, &Type::Int)?;
                    self.emit([I::LocalSet(next)]);
                    self.expect(stop, &Type::Int)?;
                }
                _ => return Err("`range` takes one or two arguments".into()).at(call),
            }
            self.emit([I::LocalSet(end)]);
            self.open_loop();
            self.emit([
                I::LocalGet(next),
                I::LocalGet(end),
                I::I64GeS,
                I::BrIf(1),
                I::LocalGet(next),
            ]);
            self.note(&*f.target, || Type::Int.to_string());
            self.assign_name(target, Type::Int).at(&*f.target)?;
            self.emit([
                I::LocalGet(next),
                I::I64Const(1),
                I::I64Add,
                I::LocalSet(next),
            ]);
            self.block(&f.body)?;
            self.close_loop();
            return Ok(());
        }

        let iterable = self.expr(&f.iter)?;
        if iterable == Type::Bytes {
            return self.for_byte(f, target);
        }
        let (seq, i) = (self.hold(ValType::I32), self.hold(ValType::I32));
        self.emit([I::LocalSet(seq), I::I32Const(0), I::LocalSet(i)]);
        let length = [I::LocalGet(seq), AT, I::I32Load(mem(0, 2))];
        let size = matches!(iterable, Type::Dict(..)).then(|| self.hold(ValType::I32));
        if let Some(size) = size {
            self.emit(length.clone());
            self.emit([I::LocalSet(size)]);
        }
        self.open_loop();
        if let Some(size) = size {
            // nothing removes keys, so any change is to the size
            self.emit(length.clone());
            self.emit([I::LocalGet(size), I::I32Ne]);
            self.raise_if(RUNTIME, "dictionary changed size during iteration");
        }
        // the length is read each time round, as Python's iterators do
        self.emit([I::LocalGet(i)]);
        self.emit(length);
        self.emit([
            I::I32GeU,
            I::BrIf(1),
            I::LocalGet(seq),
            AT,
            I::I32Load(mem(8, 2)),
            AT,
            I::LocalGet(i),
            WIDEN,
        ]);
        let item = match iterable {
            Type::List(elem) => {
                self.emit([I::I32Const(elem.size() as i32), WIDEN, MUL, ADD]);
                self.emit([elem.load(0)]);
                *elem
            }
            Type::Dict(key, _) => {
                self.emit([I::I32Const(16), WIDEN, MUL, ADD, I::I64Load(mem(0, 3))]);
                if key.val() == ValType::I32 {
                    self.emit([I::I32WrapI64]);
                }
                *key
            }
            other => return Err(format!("can't loop over {other}").into()).at(&*f.iter),
        };
        self.note(&*f.target, || item.to_string());
        self.assign_name(target, item).at(&*f.target)?;
        self.emit([I::LocalGet(i), I::I32Const(1), I::I32Add, I::LocalSet(i)]);
        self.block(&f.body)?;
        self.close_loop();
        Ok(())
    }

    /// `for_loop`, over the bytes on the stack.
    fn for_byte(&mut self, f: &ruff_python_ast::StmtFor, target: &str) -> Result<()> {
        let (bytes, i) = (self.hold(ValType::I32), self.hold(ValType::I32));
        self.emit([I::LocalSet(bytes), I::I32Const(0), I::LocalSet(i)]);
        self.open_loop();
        self.emit([
            I::LocalGet(i),
            I::LocalGet(bytes),
            AT,
            I::I32Load(mem(0, 2)),
            I::I32GeU,
            I::BrIf(1),
            I::LocalGet(bytes),
            AT,
            I::LocalGet(i),
            WIDEN,
            ADD,
            I::I64Load8U(mem(4, 0)),
        ]);
        self.note(&*f.target, || Type::Int.to_string());
        self.assign_name(target, Type::Int).at(&*f.target)?;
        self.emit([I::LocalGet(i), I::I32Const(1), I::I32Add, I::LocalSet(i)]);
        self.block(&f.body)?;
        self.close_loop();
        Ok(())
    }

    fn call_stmt(&mut self, e: &Expr) -> Result<()> {
        if matches!(e, Expr::StringLiteral(_)) {
            return Ok(());
        }
        let Expr::Call(call) = e else {
            return Err("an expression statement must be a call".into());
        };
        if let Expr::Name(n) = &*call.func
            && n.id.as_str() == "print"
            && !self.locals.contains_key("print")
        {
            return self.print(&call.arguments);
        }
        if let Expr::Attribute(attr) = &*call.func
            && attr.attr.as_str() == "append"
            && let Type::List(elem) = self.type_of(&attr.value)?
        {
            Self::no_keywords("append", &call.arguments)?;
            self.expr(&attr.value)?;
            let [item] = &call.arguments.args[..] else {
                return Err("`append` takes one argument".into());
            };
            let list = self.temp("append", ValType::I32);
            self.emit([I::LocalSet(list)]);
            self.expect(item, &elem)?;
            let value = self.stash(&elem);
            self.emit([I::LocalGet(list), I::I32Const(elem.size() as i32)]);
            self.call(LIST_PUSH);
            self.emit([I::LocalGet(value), elem.store(0)]);
            return Ok(());
        }
        self.expr(e)?;
        self.emit([I::Drop]);
        Ok(())
    }

    /// Raises the error whose kind and message are on the stack.
    fn throw(&mut self) {
        self.call(RAISE);
        self.emit([I::Unreachable]);
    }

    fn reraise(&mut self) -> Result<()> {
        if self.handling.is_empty() {
            return Err("a bare `raise` must be in an `except` or `finally` clause".into());
        }
        for i in (0..self.handling.len()).rev() {
            let Handling {
                kind,
                message,
                action,
            } = self.handling[i];
            if let Some(action) = action {
                self.emit([
                    I::LocalGet(action),
                    I::I32Const(-1),
                    I::I32Eq,
                    I::If(BlockType::Empty),
                ]);
            }
            self.emit([I::LocalGet(kind), I::LocalGet(message)]);
            self.throw();
            if action.is_none() {
                return Ok(());
            }
            self.emit([I::End]);
        }
        let message = self.pool.intern("No active exception to reraise");
        self.emit([I::I32Const(RUNTIME), I::I32Const(message)]);
        self.throw();
        Ok(())
    }

    /// Notes an assignment to `target`, of a value `known` not to be `None`.
    fn assigned(&mut self, target: &Expr, known: bool) {
        let paths: HashSet<_> = path(target).into_iter().collect();
        self.flow.forget(&self.paths, &paths);
        if known {
            self.flow.learn(&mut self.paths, &paths);
        }
    }

    /// Raises an error of `kind` with a constant message.
    fn raise(&mut self, kind: i32, message: &str) {
        let message = self.pool.intern(message);
        self.emit([I::I32Const(kind), I::I32Const(message)]);
        self.throw();
    }

    /// Raises an error of `kind` if the bool on the stack is true.
    fn raise_if(&mut self, kind: i32, message: &str) {
        self.emit([I::If(BlockType::Empty)]);
        self.raise(kind, message);
        self.emit([I::End]);
    }

    fn ret_local(&mut self) -> u32 {
        if let Some(at) = self.ret_local {
            return at;
        }
        let at = self.new_local(self.ret.val());
        self.ret_local = Some(at);
        at
    }

    /// Returns (the value already in `ret_local` when a `finally` encloses
    /// this) or branches, through each `finally` the jump leaves.
    fn jump(&mut self, jump: Jump) {
        if let Some(f) = self.finally.last_mut() {
            let leaves = match jump {
                Jump::Return => true,
                Jump::Br(target) => target < f.start,
            };
            if leaves {
                let code = match f.jumps.iter().position(|j| *j == jump) {
                    Some(i) => i + 1,
                    None => {
                        f.jumps.push(jump);
                        f.jumps.len()
                    }
                };
                let (action, returned, exit) = (f.action, f.returned, f.start + 2);
                if jump == Jump::Return {
                    let at = self.ret_local();
                    self.emit([I::LocalGet(at), I::LocalSet(returned)]);
                }
                self.emit([
                    I::I32Const(code as i32),
                    I::LocalSet(action),
                    I::Br(self.depth - exit),
                ]);
                return;
            }
        }
        match jump {
            Jump::Return => {
                let at = self.ret_local();
                self.emit([I::LocalGet(at), I::Return]);
            }
            Jump::Br(target) => self.emit([I::Br(self.depth - target)]),
        }
    }

    /// Turns the caught error on the stack into its kind and message.
    fn unpack(&mut self) {
        let e = self.temp("exception", ValType::I64);
        self.emit([
            I::LocalTee(e),
            I::I64Const(32),
            I::I64ShrU,
            I::I32WrapI64,
            I::LocalGet(e),
            I::I32WrapI64,
        ]);
    }

    fn try_stmt(&mut self, t: &ruff_python_ast::StmtTry) -> Result<()> {
        if t.is_star {
            return Err("`except*` is not supported".into());
        }
        if t.finalbody.is_empty() {
            return self.try_except(t);
        }
        self.try_finally(t)
    }

    /// `block { block (kind, message) { try_table { try ... except } br out }
    /// action = -1 } finally; jumps... raise`. Leaving normally, by a jump or
    /// by an error all reach the one `finally`, and `action` says which, to go
    /// on from there. A copy for each would double at each level they nest.
    fn try_finally(&mut self, t: &ruff_python_ast::StmtTry) -> Result<()> {
        let action = self.hold(ValType::I32);
        let returned = self.hold(self.ret.val());
        let (kind, message) = (self.hold(ValType::I32), self.hold(ValType::I32));
        self.emit([
            I::I32Const(0),
            I::LocalSet(action),
            I::Block(BlockType::Empty),
            I::Block(BlockType::FunctionType(CAUGHT_TYPE)),
            I::TryTable(
                BlockType::Empty,
                Cow::Owned(vec![Catch::One { tag: TAG, label: 0 }]),
            ),
        ]);
        self.depth += 3;
        // the `finally` body can start from anywhere in the `try`
        let mut start = self.flow.clone();
        let handlers = t.handlers.iter().map(|h| {
            let ruff_python_ast::ExceptHandler::ExceptHandler(h) = h;
            &h.body[..]
        });
        start.forget(
            &self.paths,
            &Assigned::by(handlers.chain([&t.body[..], &t.orelse[..]])),
        );
        self.finally.push(Finally {
            start: self.depth - 2,
            action,
            returned,
            jumps: Vec::new(),
        });
        if t.handlers.is_empty() {
            self.block(&t.body)?;
        } else {
            self.try_except(t)?;
        }
        let frame = self.finally.pop().expect("pushed above");
        self.emit([
            I::End,
            I::Br(1),
            I::End,
            I::LocalSet(message),
            I::LocalSet(kind),
            I::I32Const(-1),
            I::LocalSet(action),
            I::End,
        ]);
        self.depth -= 3;
        let mut tried = std::mem::replace(&mut self.flow, start);
        self.handling.push(Handling {
            kind,
            message,
            action: Some(action),
        });
        self.block(&t.finalbody)?;
        self.handling.pop();
        tried.forget(&self.paths, &Assigned::by([&t.finalbody[..]]));
        tried.add(&self.flow);
        tried.dead |= self.flow.dead;
        for (i, jump) in frame.jumps.into_iter().enumerate() {
            self.emit([
                I::LocalGet(action),
                I::I32Const(i as i32 + 1),
                I::I32Eq,
                I::If(BlockType::Empty),
            ]);
            self.depth += 1;
            if jump == Jump::Return {
                let at = self.ret_local();
                self.emit([I::LocalGet(returned), I::LocalSet(at)]);
            }
            self.jump(jump);
            self.emit([I::End]);
            self.depth -= 1;
        }
        self.emit([
            I::LocalGet(action),
            I::I32Const(-1),
            I::I32Eq,
            I::If(BlockType::Empty),
            I::LocalGet(kind),
            I::LocalGet(message),
        ]);
        self.throw();
        self.emit([I::End]);
        self.flow = tried;
        Ok(())
    }

    /// The kinds an `except` clause naming `e` catches.
    fn caught(&self, e: &Expr) -> Result<Vec<usize>> {
        let Expr::Name(n) = e else {
            return Err("`except` needs exception names".into()).at(e);
        };
        self.not_variable(&n.id).at(e)?;
        raisable(&n.id, self.imported).at(e)?;
        let kinds = self.host.exceptions.caught(&n.id);
        kinds
            .ok_or(format!("unknown exception `{}`", n.id).into())
            .at(e)
    }

    /// Whether the error of the `kind` in a local is one of `kinds`, as a number
    /// that's 0 if it isn't.
    fn is_caught(&mut self, kind: u32, kinds: &HashSet<usize>) {
        // the bits of those built in, which are the first
        let built_in = kinds.iter().filter(|kind| **kind < EXCEPTIONS.len());
        let mask = built_in.fold(0, |mask, kind| mask | 1 << kind);
        self.emit([
            I::I32Const(1),
            I::LocalGet(kind),
            I::I32Shl,
            I::I32Const(mask),
            I::I32And,
        ]);
        if self.host.exceptions.all().is_empty() {
            return;
        }
        // a shift is by the kind modulo 32
        self.emit([
            I::I32Const(0),
            I::I32Ne,
            I::LocalGet(kind),
            I::I32Const(EXCEPTIONS.len() as i32),
            I::I32LtU,
            I::I32And,
        ]);
        let mut others: Vec<_> = kinds.iter().filter(|k| **k >= EXCEPTIONS.len()).collect();
        others.sort();
        // each run of numbers that follow each other, by its first and how many
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &other in others {
            match runs.last_mut() {
                Some((first, count)) if *first + *count == other => *count += 1,
                _ => runs.push((other, 1)),
            }
        }
        for (first, count) in runs {
            self.emit([
                I::LocalGet(kind),
                I::I32Const(first as i32),
                I::I32Sub,
                I::I32Const(count as i32),
                I::I32LtU,
                I::I32Or,
            ]);
        }
    }

    /// Checks that no variable hides what `name` means.
    fn not_variable(&self, name: &str) -> Result<()> {
        if self.locals.contains_key(name) {
            return Err(format!("`{name}` is a variable here").into());
        }
        Ok(())
    }

    /// `block { block (kind, message) { try_table { body } else; br out }
    /// handlers... raise }`: an error in the body leaves the inner block with
    /// its kind and message, for the handlers to test in order.
    fn try_except(&mut self, t: &ruff_python_ast::StmtTry) -> Result<()> {
        let (kind, message) = (self.hold(ValType::I32), self.hold(ValType::I32));
        self.emit([
            I::Block(BlockType::Empty),
            I::Block(BlockType::FunctionType(CAUGHT_TYPE)),
            I::TryTable(
                BlockType::Empty,
                Cow::Owned(vec![Catch::One { tag: TAG, label: 0 }]),
            ),
        ]);
        self.depth += 3;
        let mut failed = self.flow.clone();
        failed.forget(&self.paths, &Assigned::by([&t.body[..]]));
        self.block(&t.body)?;
        self.emit([I::End]);
        self.depth -= 1;
        self.block(&t.orelse)?;
        self.emit([I::Br(1), I::End, I::LocalSet(message), I::LocalSet(kind)]);
        self.depth -= 1;
        self.handling.push(Handling {
            kind,
            message,
            action: None,
        });
        let mut after = std::mem::take(&mut self.flow);
        for handler in &t.handlers {
            let ruff_python_ast::ExceptHandler::ExceptHandler(h) = handler;
            let kinds = match h.type_.as_deref() {
                None => self.host.exceptions.caught("Exception").unwrap_or_default(),
                Some(Expr::Tuple(names)) => {
                    let kinds = names.elts.iter().map(|e| self.caught(e));
                    kinds.collect::<Result<Vec<_>>>()?.concat()
                }
                Some(name) => self.caught(name)?,
            };
            self.is_caught(kind, &kinds.into_iter().collect());
            self.emit([I::If(BlockType::Empty)]);
            self.depth += 1;
            // `as e` binds the error for the clause only, as in Python, where
            // it's deleted at the end. That would delete a variable too.
            let bound = match &h.name {
                Some(name) => {
                    if self.locals.contains_key(name.as_str()) {
                        let message = format!("`{name}` is already a variable: use another name");
                        return Err(message.into()).at(name);
                    }
                    let e = self.hold(ValType::I64);
                    self.emit([
                        I::LocalGet(kind),
                        I::I64ExtendI32U,
                        I::I64Const(32),
                        I::I64Shl,
                        I::LocalGet(message),
                        I::I64ExtendI32U,
                        I::I64Or,
                        I::LocalSet(e),
                    ]);
                    self.note(name, || Type::Exception.to_string());
                    self.locals.insert(name.to_string(), (e, Type::Exception));
                    Some(name.as_str())
                }
                None => None,
            };
            self.flow = failed.clone();
            let name: HashSet<_> = h.name.iter().map(|n| n.to_string()).collect();
            self.flow.forget(&self.paths, &name);
            if let Some(name) = &h.name {
                let (index, _) = self.locals[name.as_str()];
                self.flow.assigned.insert(index as usize);
            }
            self.block(&h.body)?;
            self.flow.forget(&self.paths, &name);
            after = after.join(std::mem::take(&mut self.flow));
            if let Some(name) = bound {
                self.locals.remove(name);
            }
            self.emit([I::Br(1), I::End]);
            self.depth -= 1;
        }
        self.handling.pop();
        self.flow = after;
        self.emit([I::LocalGet(kind), I::LocalGet(message)]);
        self.throw();
        self.emit([I::End]);
        self.depth -= 1;
        Ok(())
    }

    fn write(&mut self, (ptr, len): (i32, i32)) {
        self.emit([I::I32Const(ptr), WIDEN, I::I32Const(len)]);
        self.call(WRITE);
    }

    fn print(&mut self, args: &ruff_python_ast::Arguments) -> Result<()> {
        if !args.keywords.is_empty() {
            return Err("`print` takes no keyword arguments".into());
        }
        if let [arg] = &args.args[..] {
            let ty = self.wide(arg)?;
            self.print_value(ty)?;
        } else {
            // each may print or raise, so they all come before any is written
            let mut values = Vec::new();
            for arg in &args.args {
                let ty = self.wide(arg)?;
                let at = self.hold(ty.val());
                self.emit([I::LocalSet(at)]);
                values.push((at, ty));
            }
            for (i, (at, ty)) in values.into_iter().enumerate() {
                if i > 0 {
                    self.write(SPACE);
                }
                self.emit([I::LocalGet(at)]);
                self.print_value(ty)?;
            }
        }
        self.write(NEWLINE);
        Ok(())
    }

    /// Prints the `ty` on the stack.
    fn print_value(&mut self, ty: Type) -> Result<()> {
        match ty {
            Type::Exception => {
                self.emit([I::I32WrapI64]);
                self.print_value(Type::Str)?;
            }
            Type::None => {
                self.emit([I::Drop]);
                self.write_none();
            }
            Type::Optional(inner) => {
                let at = self.temp("optional", ValType::I32);
                self.emit([I::LocalTee(at), I::If(BlockType::Empty), I::LocalGet(at)]);
                if inner.boxed() {
                    self.emit([AT, inner.load(0)]);
                }
                self.print_value(*inner)?;
                self.emit([I::Else]);
                self.write_none();
                self.emit([I::End]);
            }
            Type::Int => {
                self.int_digits();
                self.call(WRITE);
            }
            Type::Float => {
                let len = self.temp("len", ValType::I32);
                self.emit([
                    I::I32Const(SCRATCH),
                    I::Call(FORMAT_FLOAT),
                    I::LocalSet(len),
                    I::I32Const(SCRATCH),
                    WIDEN,
                    I::LocalGet(len),
                ]);
                self.call(WRITE);
            }
            Type::Bool => {
                let flag = self.temp("flag", ValType::I32);
                self.emit([
                    I::LocalSet(flag),
                    I::I32Const(TRUE.0),
                    I::I32Const(FALSE.0),
                    I::LocalGet(flag),
                    I::Select,
                    WIDEN,
                    I::I32Const(TRUE.1),
                    I::I32Const(FALSE.1),
                    I::LocalGet(flag),
                    I::Select,
                ]);
                self.call(WRITE);
            }
            Type::DateTime | Type::TimeDelta | Type::Date => {
                let kind = match ty {
                    Type::DateTime => DATETIME_STR,
                    Type::TimeDelta => TIMEDELTA_STR,
                    _ => DATE_STR,
                };
                let len = self.temp("len", ValType::I32);
                self.format_time(kind);
                self.emit([
                    I::LocalSet(len),
                    I::I32Const(SCRATCH),
                    WIDEN,
                    I::LocalGet(len),
                ]);
                self.call(WRITE);
            }
            Type::Str | Type::Decimal => {
                self.convert_to_str(&ty)?;
                let s = self.temp("str", ValType::I32);
                self.emit([
                    I::LocalTee(s),
                    AT,
                    I::I32Const(4),
                    WIDEN,
                    ADD,
                    I::LocalGet(s),
                    AT,
                    I::I32Load(mem(0, 2)),
                ]);
                self.call(WRITE);
            }
            other => {
                self.repr(&other)?;
                self.print_value(Type::Str)?;
            }
        }
        Ok(())
    }

    /// Turns the int on the stack into its text's address and length.
    fn int_digits(&mut self) {
        let at = self.temp("digits", ValType::I32);
        self.call(INT_DIGITS);
        self.emit([
            I::LocalTee(at),
            WIDEN,
            I::I32Const(DIGITS),
            I::LocalGet(at),
            I::I32Sub,
        ]);
    }

    /// Turns the length on the stack into a str of that much of the scratch
    /// buffer.
    fn scratch_str(&mut self) {
        let len = self.temp("len", ValType::I32);
        self.emit([
            I::LocalSet(len),
            I::I32Const(SCRATCH),
            WIDEN,
            I::LocalGet(len),
        ]);
        self.call(STR_NEW);
    }

    /// Turns the `ty` on the stack into a str, as `str()` does.
    fn convert_to_str(&mut self, ty: &Type) -> Result<()> {
        match ty {
            Type::Str => {}
            Type::Decimal => {
                let d = self.temp("decimal", ValType::I32);
                self.emit([
                    I::LocalTee(d),
                    I::LocalGet(d),
                    I::I32Const(decimal::TO_STR),
                    I::I32Const(0),
                    I::Call(DECIMAL),
                ]);
            }
            Type::Exception => self.emit([I::I32WrapI64]),
            Type::Int => {
                self.int_digits();
                self.call(STR_NEW);
            }
            Type::Float => {
                self.emit([I::I32Const(SCRATCH), I::Call(FORMAT_FLOAT)]);
                self.scratch_str();
            }
            Type::Bool => {
                let flag = self.temp("flag", ValType::I32);
                let (yes, no) = (self.pool.intern("True"), self.pool.intern("False"));
                self.emit([
                    I::LocalSet(flag),
                    I::I32Const(yes),
                    I::I32Const(no),
                    I::LocalGet(flag),
                    I::Select,
                ]);
            }
            Type::DateTime => {
                self.format_time(DATETIME_STR);
                self.scratch_str();
            }
            Type::TimeDelta => {
                self.format_time(TIMEDELTA_STR);
                self.scratch_str();
            }
            Type::Date => {
                self.format_time(DATE_STR);
                self.scratch_str();
            }
            Type::None => {
                let none = self.pool.intern("None");
                self.emit([I::Drop, I::I32Const(none)]);
            }
            Type::Optional(inner) => {
                let at = self.temp("optional", ValType::I32);
                let none = self.pool.intern("None");
                self.emit([
                    I::LocalTee(at),
                    I::If(BlockType::Result(ValType::I32)),
                    I::LocalGet(at),
                ]);
                if inner.boxed() {
                    self.emit([AT, inner.load(0)]);
                }
                self.convert_to_str(inner)?;
                self.emit([I::Else, I::I32Const(none), I::End]);
            }
            other => self.repr(other)?,
        }
        Ok(())
    }

    /// A class that isn't a dataclass and that a value of type `ty` can hold an
    /// instance of.
    fn plain_in(&self, ty: &Type) -> Option<&'a str> {
        let (mut left, mut seen) = (vec![ty], HashSet::new());
        while let Some(ty) = left.pop() {
            match ty {
                Type::List(t) | Type::Optional(t) => left.push(t),
                Type::Dict(k, v) => left.extend([&**k, &**v]),
                Type::Record(name) if seen.insert(name) => {
                    let record = &self.records[name];
                    if record.plain {
                        return Some(&record.name);
                    }
                    left.extend(record.fields.iter().map(|(_, ty)| ty));
                }
                _ => {}
            }
        }
        None
    }

    /// Turns the `ty` on the stack into a str, as `repr()` does.
    fn repr(&mut self, ty: &Type) -> Result<()> {
        let mut stack = vec![ty];
        while let Some(t) = stack.pop() {
            match t {
                Type::List(t) | Type::Optional(t) => stack.push(t),
                Type::Dict(k, v) => stack.extend([&**k, &**v]),
                Type::Exception => return Err("`repr` of an error is not supported".into()),
                _ => {}
            }
        }
        if let Some(class) = self.plain_in(ty) {
            return Err(format!("`{class}` needs `@dataclass` to have a `repr`").into());
        }
        if matches!(ty, Type::Int | Type::Float | Type::Bool) {
            return self.convert_to_str(ty);
        }
        match ty.val() {
            ValType::I32 => self.emit([I::I64ExtendI32U]),
            ValType::F64 => self.emit([I::I64ReinterpretF64]),
            _ => {}
        }
        let value = self.temp("formatted", ValType::I64);
        let ty = self.pool.intern(&ty.to_string());
        self.emit([
            I::LocalSet(value),
            I::I32Const(ty),
            I::LocalGet(value),
            I::Call(REPR),
        ]);
        Ok(())
    }

    /// Leaves `e` as a str, formatted as in `f"{e:spec}"`.
    fn interpolate(&mut self, e: &ruff_python_ast::InterpolatedElement) -> Result<()> {
        let spec = format_spec(e)?;
        let as_str = match e.conversion {
            ConversionFlag::None => false,
            ConversionFlag::Str => true,
            ConversionFlag::Repr => true,
            ConversionFlag::Ascii => return Err("`!a` in an f-string is not supported".into()),
        };
        if as_str || spec.is_empty() {
            let ty = self.wide(&e.expression)?;
            if e.conversion == ConversionFlag::Repr {
                self.repr(&ty)?;
            } else {
                self.convert_to_str(&ty)?;
            }
            if spec.is_empty() {
                return Ok(());
            }
        }
        let ty = if as_str {
            Type::Str
        } else {
            self.expr(&e.expression)?
        };
        let parsed = Spec::parse(&spec)?;
        let kind = match ty {
            Type::Int | Type::Bool => {
                if ty == Type::Bool {
                    self.emit([I::I64ExtendI32U]);
                }
                if parsed.wants_float() {
                    self.emit([I::F64ConvertI64S]);
                    Kind::Float
                } else {
                    Kind::Int
                }
            }
            Type::Float => Kind::Float,
            Type::Str => Kind::Str,
            Type::Decimal => Kind::Decimal,
            other => return Err(format!("{other} takes no format spec").into()),
        };
        parsed.check(kind)?;
        match kind {
            Kind::Int => {}
            Kind::Float => self.emit([I::I64ReinterpretF64]),
            Kind::Str | Kind::Decimal => self.emit([I::I64ExtendI32U]),
        }
        let value = self.temp("formatted", ValType::I64);
        let spec = self.pool.intern(&spec);
        self.emit([
            I::LocalSet(value),
            I::I32Const(kind as i32),
            I::LocalGet(value),
            I::I32Const(spec),
            I::Call(FORMAT),
        ]);
        Ok(())
    }

    fn f_string(&mut self, e: &ruff_python_ast::ExprFString) -> Result<()> {
        let mut pieces = Pieces::default();
        let mut literal = String::new();
        for part in &e.value {
            let elements = match part {
                FStringPartRef::Literal(l) => {
                    literal.push_str(l);
                    continue;
                }
                FStringPartRef::FString(f) => &f.elements,
            };
            for element in elements {
                match element {
                    InterpolatedStringElement::Literal(l) => literal.push_str(&l.value),
                    InterpolatedStringElement::Interpolation(e) => {
                        self.piece(&mut literal, &mut pieces);
                        self.interpolate(e).at(e)?;
                        let at = self.hold(ValType::I32);
                        self.emit([I::LocalSet(at)]);
                        self.add_piece(&mut pieces, at);
                    }
                }
            }
        }
        self.piece(&mut literal, &mut pieces);
        let pieces: Vec<_> = pieces.0.into_iter().rev().flatten().collect();
        if pieces.is_empty() {
            let empty = self.pool.intern("");
            self.emit([I::I32Const(empty)]);
        } else {
            self.join(&pieces);
        }
        Ok(())
    }

    fn add_piece(&mut self, pieces: &mut Pieces, mut at: u32) {
        for level in 0.. {
            if pieces.0.len() == level {
                pieces.0.push(Vec::new());
            }
            let group = &mut pieces.0[level];
            group.push(at);
            if group.len() < Pieces::GROUP {
                return;
            }
            let group = std::mem::take(group);
            self.join(&group);
            self.held.retain(|(_, held)| !group.contains(held));
            self.free.entry(ValType::I32).or_default().extend(group);
            at = self.hold(ValType::I32);
            self.emit([I::LocalSet(at)]);
        }
    }

    /// Leaves the strs in `pieces` as one.
    fn join(&mut self, pieces: &[u32]) {
        if let [only] = pieces {
            self.emit([I::LocalGet(*only)]);
            return;
        }
        let (out, to) = (
            self.temp("joined", ValType::I32),
            self.temp("join to", ADDRESS),
        );
        self.emit([I::I64Const(0)]);
        for &p in pieces {
            self.emit([
                I::LocalGet(p),
                AT,
                I::I32Load(mem(0, 2)),
                I::I64ExtendI32U,
                I::I64Add,
            ]);
        }
        self.call(STR_ALLOC);
        self.emit([
            I::LocalTee(out),
            AT,
            I::I32Const(4),
            WIDEN,
            ADD,
            I::LocalSet(to),
        ]);
        for &p in pieces {
            self.emit([
                I::LocalGet(to),
                I::LocalGet(p),
                AT,
                I::I32Const(4),
                WIDEN,
                ADD,
                I::LocalGet(p),
                AT,
                I::I32Load(mem(0, 2)),
                WIDEN,
                I::MemoryCopy {
                    src_mem: 0,
                    dst_mem: 0,
                },
                I::LocalGet(to),
                I::LocalGet(p),
                AT,
                I::I32Load(mem(0, 2)),
                WIDEN,
                ADD,
                I::LocalSet(to),
            ]);
        }
        self.emit([I::LocalGet(out)]);
    }

    fn t_string(&mut self, t: &ruff_python_ast::ExprTString) -> Result<()> {
        let mut shape = Shape {
            strings: vec![String::new()],
            holes: Vec::new(),
        };
        let elements = || t.value.iter().flat_map(|t| &t.elements);
        let values =
            elements().filter(|e| matches!(e, InterpolatedStringElement::Interpolation(_)));
        let at = self.allocate(1 + values.count(), heap::ANY_SLOTS);
        for element in elements() {
            let e = match element {
                InterpolatedStringElement::Literal(l) => {
                    let last = shape.strings.last_mut().expect("starts with one");
                    last.push_str(&l.value);
                    continue;
                }
                InterpolatedStringElement::Interpolation(e) => e,
            };
            let format_spec = format_spec(e).at(e)?;
            self.emit([I::LocalGet(at), AT]);
            let ty = self.wide(&e.expression)?;
            if ty == Type::Exception {
                return Err("a t-string can't hold an error, only its `str`".into()).at(e);
            }
            self.emit([ty.store(8 * (1 + shape.holes.len() as u64))]);
            shape.holes.push(Hole {
                ty,
                expression: self.pool.expression(e),
                conversion: e.conversion.to_char().map(String::from).unwrap_or_default(),
                format_spec,
            });
            shape.strings.push(String::new());
        }
        let templates = &mut self.pool.templates;
        let numbers = &mut self.pool.template_numbers;
        let number = *numbers.entry(shape.to_string()).or_insert_with(|| {
            templates.push(shape);
            templates.len() - 1
        });
        self.pool.template_at.insert(t.range(), number);
        self.emit([
            I::LocalGet(at),
            AT,
            I::I64Const(number as i64),
            Type::Int.store(0),
        ]);
        self.emit([I::LocalGet(at)]);
        Ok(())
    }

    /// Moves an f-string's literal text so far, if any, into `pieces`.
    fn piece(&mut self, literal: &mut String, pieces: &mut Pieces) {
        if literal.is_empty() {
            return;
        }
        let text = self.pool.intern(&std::mem::take(literal));
        let at = self.hold(ValType::I32);
        self.emit([I::I32Const(text), I::LocalSet(at)]);
        self.add_piece(pieces, at);
    }

    fn write_none(&mut self) {
        let none = self.pool.intern("None");
        self.emit([I::I32Const(none), AT, I::I32Const(4), WIDEN, ADD]);
        self.emit([I::I32Const(4)]);
        self.call(WRITE);
    }

    /// Compiles `e` as a `ty`, converting an int to a float where a float is
    /// expected, as Python allows.
    fn expect(&mut self, e: &Expr, ty: &Type) -> Result<()> {
        self.expect_known(e, ty).map(|_| ())
    }

    /// `expect`, giving whether the value is known not to be `None`.
    fn expect_known(&mut self, e: &Expr, ty: &Type) -> Result<bool> {
        let inner = match ty {
            Type::Optional(inner) => inner,
            ty => ty,
        };
        match (e, inner) {
            (Expr::List(l), Type::List(elem)) => {
                self.list_literal(&l.elts, elem)?;
                return Ok(true);
            }
            (Expr::Dict(d), Type::Dict(k, v)) => {
                self.dict_literal(&d.items, k, v)?;
                return Ok(true);
            }
            _ => {}
        }
        let mut got = self.wide(e)?;
        if got == *ty && got.accepts_none() {
            // a field can become `None` through another reference, so only a
            // variable passes on what's known of it
            return Ok(matches!(e, Expr::Name(n) if self.flow.knows(&self.paths, n.id.as_str())));
        }
        got = self.narrow(e, got);
        self.convert(&got, ty).at(e)?;
        Ok(got != Type::None)
    }

    /// Turns the `T | None` that `e` left on the stack into its `T` where
    /// it's known not to be `None`.
    fn narrow(&mut self, e: &Expr, ty: Type) -> Type {
        let Type::Optional(inner) = ty else {
            return ty;
        };
        let Some(path) = path(e).filter(|p| self.flow.knows(&self.paths, p)) else {
            return Type::Optional(inner);
        };
        if matches!(e, Expr::Attribute(_)) {
            let at = self.temp("optional", ValType::I32);
            self.emit([I::LocalTee(at), I::I32Eqz]);
            self.raise_if(TYPE, &format!("`{path}` became None"));
            self.emit([I::LocalGet(at)]);
        }
        if inner.boxed() {
            self.emit([AT, inner.load(0)]);
        }
        *inner
    }

    /// Turns the `ty` on the stack into a `ty | None`.
    fn wrap(&mut self, ty: &Type) {
        if !ty.boxed() {
            return;
        }
        let role = match ty.val() {
            ValType::I64 => "boxed i64",
            ValType::F64 => "boxed f64",
            _ => "boxed i32",
        };
        let value = self.temp(role, ty.val());
        let at = self.temp("box", ValType::I32);
        self.emit([I::LocalSet(value)]);
        self.alloc(8, heap::LEAF);
        self.emit([
            I::LocalTee(at),
            AT,
            I::LocalGet(value),
            ty.store(0),
            I::LocalGet(at),
        ]);
    }

    fn convert(&mut self, got: &Type, want: &Type) -> Result<()> {
        match (got, want) {
            _ if got == want => Ok(()),
            (Type::Int, Type::Float) => {
                self.emit([I::F64ConvertI64S]);
                Ok(())
            }
            (Type::None, Type::Optional(_)) => Ok(()),
            (_, Type::Optional(inner)) if !got.accepts_none() => {
                self.convert(got, inner)
                    .map_err(|_| format!("expected {want}, got {got}"))?;
                self.wrap(inner);
                Ok(())
            }
            _ => Err(format!("expected {want}, got {got}").into()),
        }
    }

    fn list_literal(&mut self, elts: &[Expr], elem: &Type) -> Result<()> {
        let ty = Type::List(Box::new(elem.clone()));
        let list = self.empty(&ty);
        for e in elts {
            self.emit([I::LocalGet(list), I::I32Const(elem.size() as i32)]);
            self.call(LIST_PUSH);
            self.expect(e, elem)?;
            self.emit([elem.store(0)]);
        }
        self.emit([I::LocalGet(list)]);
        Ok(())
    }

    fn dict_literal(
        &mut self,
        items: &[ruff_python_ast::DictItem],
        key: &Type,
        value: &Type,
    ) -> Result<()> {
        let ty = Type::Dict(Box::new(key.clone()), Box::new(value.clone()));
        let dict = self.empty(&ty);
        for item in items {
            let k = item.key.as_ref().ok_or("`**` in a dict is not supported")?;
            self.emit([I::LocalGet(dict)]);
            self.key(k, key)?;
            self.call(DICT_SET);
            self.expect(&item.value, value)?;
            self.emit([value.store(0)]);
        }
        self.emit([I::LocalGet(dict)]);
        Ok(())
    }

    /// Leaves a dict key as its i64 bits and then its kind.
    fn key(&mut self, e: &Expr, ty: &Type) -> Result<()> {
        self.expect(e, ty)?;
        self.key_bits(ty);
        Ok(())
    }

    /// Turns the key on the stack into its i64 bits and then its kind.
    fn key_bits(&mut self, ty: &Type) {
        if ty.val() == ValType::I32 {
            self.emit([I::I64ExtendI32U]);
        }
        self.emit([I::I32Const(ty.key_kind().expect("checked key type"))]);
    }

    /// Moves the `ty` on the stack to a local, until the statement's end.
    fn stash(&mut self, ty: &Type) -> u32 {
        let role = match ty.val() {
            ValType::I64 => "stashed i64",
            ValType::F64 => "stashed f64",
            _ => "stashed i32",
        };
        let at = self.temp(role, ty.val());
        self.emit([I::LocalSet(at)]);
        at
    }

    /// Leaves the address of `container[index]` on the stack. A list index
    /// out of range raises; negative indexes count from the end. A missing
    /// dict key raises, or with `insert` is added.
    fn place(&mut self, container: &Expr, index: &Expr, insert: bool) -> Result<Type> {
        let container = self.expr(container)?;
        self.index(index, &container)?;
        self.locate(&container, insert)
    }

    /// The bound of a slice, or its step, in a local. `None` is as good as
    /// leaving it out.
    fn slice_part(&mut self, e: Option<&Expr>) -> Result<Part> {
        let Some(e) = e else { return Ok(Part::Absent) };
        match self.expr(e)? {
            Type::None => {
                self.emit([I::Drop]);
                Ok(Part::Absent)
            }
            Type::Int => {
                let at = self.hold(ValType::I64);
                self.emit([I::LocalSet(at)]);
                Ok(Part::Int(at))
            }
            Type::Optional(inner) if *inner == Type::Int => {
                let at = self.hold(ValType::I32);
                self.emit([I::LocalSet(at)]);
                Ok(Part::Optional(at))
            }
            other => Err(format!("a slice takes ints, not {other}").into()).at(e),
        }
    }

    /// Leaves a slice's bound or step, or what `absent` leaves without one.
    fn part(&mut self, part: Part, absent: impl IntoIterator<Item = I<'static>>) {
        match part {
            Part::Absent => self.emit(absent),
            Part::Int(at) => self.emit([I::LocalGet(at)]),
            Part::Optional(at) => {
                self.emit([I::LocalGet(at), I::If(BlockType::Result(ValType::I64))]);
                self.emit([I::LocalGet(at), AT, Type::Int.load(0), I::Else]);
                self.emit(absent);
                self.emit([I::End]);
            }
        }
    }

    /// Leaves a slice of the `ty` on the stack, which is always a new one.
    fn slice(&mut self, ty: &Type, slice: &ruff_python_ast::ExprSlice) -> Result<()> {
        if !matches!(ty, Type::Str | Type::Bytes | Type::List(_)) {
            return Err(format!("{ty} has no slices").into());
        }
        let value = self.hold(ValType::I32);
        self.emit([I::LocalSet(value)]);
        let start = self.slice_part(slice.lower.as_deref())?;
        let stop = self.slice_part(slice.upper.as_deref())?;
        let given = self.slice_part(slice.step.as_deref())?;
        let step = self.hold(ValType::I64);
        self.part(given, [I::I64Const(1)]);
        self.emit([I::LocalTee(step), I::I64Eqz]);
        self.raise_if(VALUE, "slice step cannot be zero");
        // from one end to past the other, whichever way it goes
        let ends = |forwards: i64, backwards: i64| {
            [
                I::I64Const(forwards),
                I::I64Const(backwards),
                I::LocalGet(step),
                I::I64Const(0),
                I::I64GtS,
                I::Select,
            ]
        };
        self.emit([I::LocalGet(value)]);
        self.part(start, ends(0, i64::MAX));
        self.part(stop, ends(i64::MAX, i64::MIN));
        self.emit([I::LocalGet(step)]);
        match ty {
            Type::Str => self.call(STR_SLICE),
            Type::Bytes => self.call(BYTES_SLICE),
            _ => {
                let size = match ty {
                    Type::List(elem) => elem.size(),
                    _ => unreachable!("checked above"),
                };
                let kind = block_kind(heap::kind(ty, self.records));
                self.emit([I::I32Const(size as i32), kind]);
                self.call(LIST_SLICE);
            }
        }
        Ok(())
    }

    /// Leaves an index into a `container` as i64: a list's, or a key's bits.
    fn index(&mut self, index: &Expr, container: &Type) -> Result<()> {
        match container {
            Type::List(_) if index.is_slice_expr() => Err(NO_SLICE_TARGET.into()),
            Type::List(_) => self.expect(index, &Type::Int),
            Type::Dict(key, _) => {
                self.expect(index, key)?;
                if key.val() == ValType::I32 {
                    self.emit([I::I64ExtendI32U]);
                }
                Ok(())
            }
            Type::Bytes => Err("bytes can't be changed".into()),
            other => Err(format!("{other} can't be indexed").into()),
        }
    }

    /// Leaves the byte at an index, for the bytes and index on the stack.
    fn byte_at(&mut self) -> Type {
        let (bytes, i) = self.bounded("index out of range");
        self.emit([
            I::LocalGet(bytes),
            AT,
            I::LocalGet(i),
            FROM_I64,
            ADD,
            I::I64Load8U(mem(4, 0)),
        ]);
        Type::Int
    }

    /// Moves what's indexed and the index on the stack to locals, where one from
    /// the end is made one from the start. One out of range raises an error with
    /// `message`.
    fn bounded(&mut self, message: &str) -> (u32, u32) {
        let (l, i, n) = (
            self.temp("list", ValType::I32),
            self.temp("index", ValType::I64),
            self.temp("len64", ValType::I64),
        );
        self.emit([
            I::LocalSet(i),
            I::LocalTee(l),
            AT,
            I::I32Load(mem(0, 2)),
            I::I64ExtendI32U,
            I::LocalSet(n),
            I::LocalGet(i),
            I::I64Const(0),
            I::I64LtS,
            I::If(BlockType::Empty),
            I::LocalGet(i),
            I::LocalGet(n),
            I::I64Add,
            I::LocalSet(i),
            I::End,
            I::LocalGet(i),
            I::LocalGet(n),
            I::I64GeU,
        ]);
        self.raise_if(INDEX, message);
        (l, i)
    }

    /// `place`, for the container and index on the stack.
    fn locate(&mut self, container: &Type, insert: bool) -> Result<Type> {
        match container {
            Type::List(elem) => {
                let (l, i) = self.bounded("list index out of range");
                self.emit([
                    I::LocalGet(l),
                    AT,
                    I::I32Load(mem(8, 2)),
                    AT,
                    I::LocalGet(i),
                    FROM_I64,
                    I::I32Const(elem.size() as i32),
                    WIDEN,
                    MUL,
                    ADD,
                ]);
                Ok((**elem).clone())
            }
            Type::Dict(key, value) => {
                let kind = I::I32Const(key.key_kind().expect("checked key type"));
                if insert {
                    self.emit([kind]);
                    self.call(DICT_SET);
                } else {
                    let at = self.temp("at", ADDRESS);
                    let bits = self.temp("key", ValType::I64);
                    self.emit([I::LocalTee(bits), kind]);
                    self.call(DICT_GET);
                    self.emit([
                        I::LocalTee(at),
                        EQZ,
                        I::If(BlockType::Empty),
                        I::I32Const(KEY),
                        I::LocalGet(bits),
                    ]);
                    if key.val() == ValType::I32 {
                        self.emit([I::I32WrapI64]);
                    }
                    self.repr(key)?;
                    self.throw();
                    self.emit([I::End, I::LocalGet(at)]);
                }
                Ok((**value).clone())
            }
            other => Err(format!("{other} can't be indexed").into()),
        }
    }

    /// Promotes the two numbers on the stack to floats unless both are ints,
    /// returning whether they're floats.
    fn promote(&mut self, left: &Type, right: &Type) -> Result<bool> {
        if !left.numeric() || !right.numeric() {
            return Err(format!("expected numbers, got {left} and {right}").into());
        }
        if *left == Type::Int && *right == Type::Int {
            return Ok(false);
        }
        if *right == Type::Int {
            self.emit([I::F64ConvertI64S]);
        }
        if *left == Type::Int {
            let b = self.temp("fb", ValType::F64);
            self.emit([I::LocalSet(b), I::F64ConvertI64S, I::LocalGet(b)]);
        }
        Ok(true)
    }

    /// Makes both numbers on the stack `Decimal`s.
    fn both_decimal(&mut self, left: &Type, right: &Type) -> Result<()> {
        for ty in [left, right] {
            if !matches!(ty, Type::Int | Type::Decimal) {
                return Err(
                    format!("a Decimal goes only with a Decimal or an int, not {ty}").into(),
                );
            }
        }
        if *right == Type::Int {
            self.int_to_decimal();
        }
        if *left == Type::Int {
            let b = self.temp("decimal", ValType::I32);
            self.emit([I::LocalSet(b)]);
            self.int_to_decimal();
            self.emit([I::LocalGet(b)]);
        }
        Ok(())
    }

    fn int_to_decimal(&mut self) {
        let n = self.temp("whole", ValType::I64);
        self.emit([
            I::LocalSet(n),
            I::I32Const(0),
            I::LocalGet(n),
            I::I64Const(0),
            I::I64LtS,
            // the least int's is right too, as it's unsigned
            I::I64Const(0),
            I::LocalGet(n),
            I::I64Sub,
            I::LocalGet(n),
            I::LocalGet(n),
            I::I64Const(0),
            I::I64LtS,
            I::Select,
        ]);
        self.call(DECIMAL_MAKE);
    }

    /// Raises an error if that's what the host gave for a `Decimal`.
    fn check_decimal(&mut self) {
        let result = self.temp("decimal", ValType::I32);
        let (zero, big, invalid) = (
            self.pool.intern("division by zero"),
            self.pool.intern("the decimal is too big"),
            self.pool.intern("invalid decimal operation"),
        );
        self.emit([
            I::LocalTee(result),
            I::I32Const(decimal::FAILED),
            I::I32LtU,
            I::If(BlockType::Empty),
            I::LocalGet(result),
            I::I32Const(zero),
            I::I32Const(big),
            I::I32Const(invalid),
            I::LocalGet(result),
            I::I32Const(OVERFLOW),
            I::I32Eq,
            I::Select,
            I::LocalGet(result),
            I::I32Const(ZERO_DIVISION),
            I::I32Eq,
            I::Select,
        ]);
        self.throw();
        self.emit([I::End, I::LocalGet(result)]);
    }

    /// Applies `op` to two values on the stack, at least one a `date`.
    fn date_arith(&mut self, op: Operator, left: Type, right: Type) -> Result<Type> {
        use Type::{Date, TimeDelta as Td};
        // Python uses only a timedelta's whole days
        let days = [I::I64Const(DAY)];
        match (&left, &right, op) {
            (Date, Date, Operator::Sub) => {
                self.emit([I::I64Sub, I::I64Const(DAY), I::I64Mul]);
                return Ok(Td);
            }
            (Date, Td, Operator::Add | Operator::Sub) => {
                self.emit(days);
                self.arith(Operator::FloorDiv, Type::Int, Type::Int)?;
            }
            (Td, Date, Operator::Add) => {
                let date = self.temp("date", ValType::I64);
                self.emit([I::LocalSet(date)]);
                self.emit(days);
                self.arith(Operator::FloorDiv, Type::Int, Type::Int)?;
                self.emit([I::LocalGet(date)]);
            }
            _ => {
                return Err(format!("unsupported operation {op:?} on {left} and {right}").into());
            }
        }
        // neither is big enough to overflow
        self.emit([if op == Operator::Add {
            I::I64Add
        } else {
            I::I64Sub
        }]);
        self.in_range(DATE_MIN, DATE_MAX);
        Ok(Date)
    }

    /// Raises an error if the date or datetime on the stack isn't in range.
    fn in_range(&mut self, min: i64, max: i64) {
        let t = self.temp("r", ValType::I64);
        self.emit([
            I::LocalTee(t),
            I::I64Const(min),
            I::I64LtS,
            I::LocalGet(t),
            I::I64Const(max),
            I::I64GtS,
            I::I32Or,
        ]);
        self.raise_if(OVERFLOW, "date value out of range");
        self.emit([I::LocalGet(t)]);
    }

    /// Applies `op` to the two values on the stack.
    fn arith(&mut self, op: Operator, left: Type, right: Type) -> Result<Type> {
        use Type::{DateTime as Dt, Int, TimeDelta as Td};
        if left == Type::Decimal || right == Type::Decimal {
            let number = match op {
                Operator::Add => decimal::ADD,
                Operator::Sub => decimal::SUB,
                Operator::Mult => decimal::MUL,
                Operator::Div => decimal::DIV,
                Operator::FloorDiv => decimal::FLOOR_DIV,
                Operator::Mod => decimal::MOD,
                _ => return Err(format!("unsupported operator {op:?}").into()),
            };
            self.both_decimal(&left, &right)?;
            match number {
                decimal::ADD | decimal::SUB => {
                    self.emit([I::I32Const(number)]);
                    self.call(DECIMAL_ADD);
                }
                decimal::MUL => self.call(DECIMAL_MUL),
                number => {
                    self.emit([I::I32Const(number)]);
                    self.call(DECIMAL_OTHER);
                }
            }
            self.check_decimal();
            return Ok(Type::Decimal);
        }
        if left == Type::Date || right == Type::Date {
            return self.date_arith(op, left, right);
        }
        let timed = |t: &Type| matches!(t, Dt | Td);
        if timed(&left) || timed(&right) {
            let result = match (&left, &right, op) {
                (Dt, Td, Operator::Add | Operator::Sub) | (Td, Dt, Operator::Add) => Dt,
                (Dt, Dt, Operator::Sub) => Td,
                (Td, Td, Operator::Add | Operator::Sub) => Td,
                (Td, Int, Operator::Mult | Operator::FloorDiv) | (Int, Td, Operator::Mult) => Td,
                (Td, Td, Operator::FloorDiv) => Int,
                (Td, Td, Operator::Div) => Type::Float,
                _ => {
                    return Err(
                        format!("unsupported operation {op:?} on {left} and {right}").into(),
                    );
                }
            };
            self.arith(op, Int, Int)?;
            if result == Dt {
                self.in_range(DATETIME_MIN, DATETIME_MAX);
            }
            return Ok(result);
        }
        if matches!(left, Type::Str | Type::Bytes) && left == right && op == Operator::Add {
            self.call(STR_CONCAT);
            return Ok(left);
        }
        let floats = self.promote(&left, &right)?;
        if !floats && op == Operator::Div {
            let (a, b) = (self.temp("a", ValType::I64), self.temp("b", ValType::I64));
            self.emit([I::LocalSet(b), I::LocalSet(a), I::LocalGet(b), I::I64Eqz]);
            self.raise_if(ZERO_DIVISION, "division by zero");
            // floats hold ints exactly up to 2**53, and then one division
            // rounds right
            for (value, or) in [(a, None), (b, Some(I::I64Or))] {
                self.emit([I::LocalGet(value), I::I64Const(EXACT), I::I64Add]);
                self.emit(or);
            }
            self.emit([
                I::I64Const(2 * EXACT),
                I::I64LtU,
                I::If(BlockType::Result(ValType::F64)),
                I::LocalGet(a),
                I::F64ConvertI64S,
                I::LocalGet(b),
                I::F64ConvertI64S,
                I::F64Div,
                I::Else,
                I::LocalGet(a),
                I::LocalGet(b),
            ]);
            self.call(INT_DIV);
            self.emit([I::End]);
            return Ok(Type::Float);
        }
        if floats {
            let (a, b) = (self.temp("fa", ValType::F64), self.temp("fb", ValType::F64));
            if matches!(op, Operator::Div | Operator::FloorDiv | Operator::Mod) {
                self.emit([
                    I::LocalSet(b),
                    I::LocalSet(a),
                    I::LocalGet(b),
                    I::F64Const(0.0.into()),
                    I::F64Eq,
                ]);
                self.raise_if(ZERO_DIVISION, "division by zero");
                self.emit([I::LocalGet(a), I::LocalGet(b)]);
            }
            match op {
                Operator::Add => self.emit([I::F64Add]),
                Operator::Sub => self.emit([I::F64Sub]),
                Operator::Mult => self.emit([I::F64Mul]),
                Operator::Div => self.emit([I::F64Div]),
                Operator::FloorDiv => self.call(FLOAT_FLOOR_DIV),
                Operator::Mod => self.call(FLOAT_MOD),
                _ => return Err(format!("unsupported operator {op:?}").into()),
            }
            return Ok(Type::Float);
        }
        let (a, b, r) = (
            self.temp("a", ValType::I64),
            self.temp("b", ValType::I64),
            self.temp("r", ValType::I64),
        );
        match op {
            // a + b overflows when the result's sign differs from both a's
            // and b's; a - b when a's and b's signs differ and the result's
            // differs from a's
            Operator::Add | Operator::Sub => {
                let add = op == Operator::Add;
                self.emit([
                    I::LocalSet(b),
                    I::LocalTee(a),
                    I::LocalGet(b),
                    if add { I::I64Add } else { I::I64Sub },
                    I::LocalSet(r),
                    I::LocalGet(a),
                    if add { I::LocalGet(r) } else { I::LocalGet(b) },
                    I::I64Xor,
                    I::LocalGet(if add { b } else { a }),
                    I::LocalGet(r),
                    I::I64Xor,
                    I::I64And,
                    I::I64Const(0),
                    I::I64LtS,
                ]);
                self.raise_if(OVERFLOW, "integer overflow");
                self.emit([I::LocalGet(r)]);
            }
            // the 128-bit product fits when its high half is the low half's
            // sign extension
            Operator::Mult => {
                self.emit([
                    I::I64MulWideS,
                    I::LocalSet(b),
                    I::LocalTee(r),
                    I::I64Const(63),
                    I::I64ShrS,
                    I::LocalGet(b),
                    I::I64Ne,
                ]);
                self.raise_if(OVERFLOW, "integer overflow");
                self.emit([I::LocalGet(r)]);
            }
            Operator::FloorDiv | Operator::Mod => {
                self.emit([I::LocalSet(b), I::LocalSet(a), I::LocalGet(b), I::I64Eqz]);
                self.raise_if(ZERO_DIVISION, "division by zero");
                if op == Operator::FloorDiv {
                    self.emit([
                        I::LocalGet(a),
                        I::I64Const(i64::MIN),
                        I::I64Eq,
                        I::LocalGet(b),
                        I::I64Const(-1),
                        I::I64Eq,
                        I::I32And,
                    ]);
                    self.raise_if(OVERFLOW, "integer overflow");
                }
                let wrong_sign = [
                    I::LocalGet(a),
                    I::LocalGet(b),
                    I::I64RemS,
                    I::I64Const(0),
                    I::I64Ne,
                    I::LocalGet(a),
                    I::LocalGet(b),
                    I::I64Xor,
                    I::I64Const(0),
                    I::I64LtS,
                    I::I32And,
                ];
                if op == Operator::FloorDiv {
                    self.emit([I::LocalGet(a), I::LocalGet(b), I::I64DivS]);
                    self.emit(wrong_sign);
                    self.emit([I::I64ExtendI32U, I::I64Sub]);
                } else {
                    self.emit([
                        I::LocalGet(a),
                        I::LocalGet(b),
                        I::I64RemS,
                        I::LocalGet(b),
                        I::I64Const(0),
                    ]);
                    self.emit(wrong_sign);
                    self.emit([I::Select, I::I64Add]);
                }
            }
            _ => return Err(format!("unsupported operator {op:?}").into()),
        }
        Ok(Type::Int)
    }

    fn compare(&mut self, op: CmpOp, left: &Expr, right: &Expr) -> Result<()> {
        if let Some(e) = against_none(left, right)
            && matches!(op, CmpOp::Is | CmpOp::IsNot | CmpOp::Eq | CmpOp::NotEq)
        {
            if self.wide(e)?.accepts_none() {
                self.emit([I::I32Eqz]);
            } else {
                self.emit([I::Drop, I::I32Const(0)]);
            }
            if matches!(op, CmpOp::IsNot | CmpOp::NotEq) {
                self.emit([I::I32Eqz]);
            }
            return Ok(());
        }
        if matches!(op, CmpOp::In | CmpOp::NotIn) {
            let key_ty = self.type_of(left)?;
            if key_ty.key_kind().is_none() {
                return Err(format!("{key_ty} can't be a dict key").into());
            }
            let key = self.hold(ValType::I64);
            self.key(left, &key_ty)?;
            self.emit([I::Drop, I::LocalSet(key)]);
            let Type::Dict(k, _) = self.expr(right)? else {
                return Err("`in` needs a dict on its right".into());
            };
            if *k != key_ty {
                return Err(format!("the dict's keys are {k}, not {key_ty}").into());
            }
            self.emit([
                I::LocalGet(key),
                I::I32Const(k.key_kind().expect("checked key type")),
            ]);
            self.call(DICT_GET);
            self.emit([EQZ, I::I32Eqz]);
            if op == CmpOp::NotIn {
                self.emit([I::I32Eqz]);
            }
            return Ok(());
        }
        let equality = matches!(op, CmpOp::Eq | CmpOp::NotEq);
        let l = self.borrow(left)?;
        let r = match right {
            Expr::List(_) | Expr::Dict(_) if equality => {
                self.expect(right, &l)?;
                l.clone()
            }
            _ => self.borrow(right)?,
        };
        let held = |t: &Type| match t {
            Type::Optional(t) => (**t).clone(),
            t => t.clone(),
        };
        let pointer =
            !held(&l).boxed() && !matches!(held(&l), Type::Str | Type::Bytes | Type::Decimal);
        if held(&l) == held(&r) && matches!(op, CmpOp::Is | CmpOp::IsNot) && pointer {
            self.emit([if op == CmpOp::Is { I::I32Eq } else { I::I32Ne }]);
            return Ok(());
        }
        let optional = l.accepts_none() || r.accepts_none();
        if held(&l) == held(&r) && equality && (pointer || optional) {
            if l != r && optional {
                // the other is made optional too
                if r.accepts_none() {
                    let at = self.temp("compared", ValType::I32);
                    self.emit([I::LocalSet(at)]);
                    self.wrap(&l);
                    self.emit([I::LocalGet(at)]);
                } else {
                    self.wrap(&r);
                }
            }
            let ty = if r.accepts_none() { &r } else { &l };
            if let Some(class) = self.plain_in(ty) {
                let message = format!("`{class}` needs `@dataclass` for its instances to compare");
                return Err(message.into());
            }
            let equal = self.pool.equal(self.base, ty);
            self.emit(equal);
            if op == CmpOp::NotEq {
                self.emit([I::I32Eqz]);
            }
            return Ok(());
        }
        let i = match (&l, &r) {
            (Type::Str, Type::Str) | (Type::Bytes, Type::Bytes) => {
                self.call(STR_EQ);
                return match op {
                    CmpOp::Eq => Ok(()),
                    CmpOp::NotEq => {
                        self.emit([I::I32Eqz]);
                        Ok(())
                    }
                    _ if l == Type::Bytes => Err("bytes compare only with `==` and `!=`".into()),
                    _ => Err("strings compare only with `==` and `!=`".into()),
                };
            }
            (Type::Bool, Type::Bool) => match op {
                CmpOp::Eq => I::I32Eq,
                CmpOp::NotEq => I::I32Ne,
                _ => return Err("bools compare only with `==` and `!=`".into()),
            },
            (Type::Decimal, _) | (_, Type::Decimal) => {
                self.both_decimal(&l, &r)?;
                let op = match op {
                    CmpOp::Eq => I::I32Eq,
                    CmpOp::NotEq => I::I32Ne,
                    CmpOp::Lt => I::I32LtS,
                    CmpOp::LtE => I::I32LeS,
                    CmpOp::Gt => I::I32GtS,
                    CmpOp::GtE => I::I32GeS,
                    _ => return Err("unsupported comparison".into()),
                };
                self.call(DECIMAL_COMPARE);
                self.emit([I::I32Const(0), op]);
                return Ok(());
            }
            (Type::DateTime, Type::DateTime)
            | (Type::TimeDelta, Type::TimeDelta)
            | (Type::Date, Type::Date) => match op {
                CmpOp::Eq => I::I64Eq,
                CmpOp::NotEq => I::I64Ne,
                CmpOp::Lt => I::I64LtS,
                CmpOp::LtE => I::I64LeS,
                CmpOp::Gt => I::I64GtS,
                CmpOp::GtE => I::I64GeS,
                _ => return Err("unsupported comparison".into()),
            },
            (Type::Int, Type::Float) if !exact(left) => {
                return self.compare_int_float(op);
            }
            (Type::Float, Type::Int) if !exact(right) => {
                let (i, x) = (self.temp("a", ValType::I64), self.temp("fb", ValType::F64));
                self.emit([
                    I::LocalSet(i),
                    I::LocalSet(x),
                    I::LocalGet(i),
                    I::LocalGet(x),
                ]);
                return self.compare_int_float(match op {
                    CmpOp::Lt => CmpOp::Gt,
                    CmpOp::LtE => CmpOp::GtE,
                    CmpOp::Gt => CmpOp::Lt,
                    CmpOp::GtE => CmpOp::LtE,
                    op => op,
                });
            }
            _ if self.promote(&l, &r)? => match op {
                CmpOp::Eq => I::F64Eq,
                CmpOp::NotEq => I::F64Ne,
                CmpOp::Lt => I::F64Lt,
                CmpOp::LtE => I::F64Le,
                CmpOp::Gt => I::F64Gt,
                CmpOp::GtE => I::F64Ge,
                _ => return Err("unsupported comparison".into()),
            },
            _ => match op {
                CmpOp::Eq => I::I64Eq,
                CmpOp::NotEq => I::I64Ne,
                CmpOp::Lt => I::I64LtS,
                CmpOp::LtE => I::I64LeS,
                CmpOp::Gt => I::I64GtS,
                CmpOp::GtE => I::I64GeS,
                _ => return Err("unsupported comparison".into()),
            },
        };
        self.emit([i]);
        Ok(())
    }

    /// Compares the int and the float on the stack by the sign of their
    /// difference. The int's nearest float decides it, unless that equals the
    /// float: then what the int lost in rounding does.
    fn compare_int_float(&mut self, op: CmpOp) -> Result<()> {
        const LOW: i64 = 0xffff_ffff;
        let (i, x) = (self.temp("a", ValType::I64), self.temp("fb", ValType::F64));
        let near = self.temp("fa", ValType::F64);
        self.emit([
            I::LocalSet(x),
            I::LocalTee(i),
            I::F64ConvertI64S,
            I::LocalTee(near),
            I::LocalGet(x),
            I::F64Sub,
            // i - near, exactly: each half of `i` fits a float
            I::LocalGet(i),
            I::I64Const(LOW),
            I::I64And,
            I::F64ConvertI64S,
            I::LocalGet(near),
            I::LocalGet(i),
            I::I64Const(!LOW),
            I::I64And,
            I::F64ConvertI64S,
            I::F64Sub,
            I::F64Sub,
            I::LocalGet(near),
            I::LocalGet(x),
            I::F64Ne,
            I::Select,
            I::F64Const(0.0.into()),
            match op {
                CmpOp::Eq => I::F64Eq,
                CmpOp::NotEq => I::F64Ne,
                CmpOp::Lt => I::F64Lt,
                CmpOp::LtE => I::F64Le,
                CmpOp::Gt => I::F64Gt,
                CmpOp::GtE => I::F64Ge,
                _ => return Err("unsupported comparison".into()),
            },
        ]);
        Ok(())
    }

    fn expr(&mut self, e: &Expr) -> Result<Type> {
        let ty = self.wide(e)?;
        Ok(self.narrow(e, ty))
    }

    /// `expr`, but a `T | None` stays one even where it's known not to be
    /// `None`.
    fn wide(&mut self, e: &Expr) -> Result<Type> {
        let ty = self.expression(e).at(e)?;
        check_size(self.code.len(), self.pool.size).at(e)?;
        if self.pool.notes.is_some() {
            let known = path(e).is_some_and(|p| self.flow.knows(&self.paths, &p));
            let narrow = match &ty {
                Type::Optional(inner) if known => inner,
                ty => ty,
            };
            let text = narrow.to_string();
            self.note(e, || text);
        }
        Ok(ty)
    }

    fn expression(&mut self, e: &Expr) -> Result<Type> {
        match e {
            Expr::NoneLiteral(_) => {
                self.emit([I::I32Const(0)]);
                Ok(Type::None)
            }
            Expr::NumberLiteral(n) => match &n.value {
                Number::Int(i) => {
                    self.emit([I::I64Const(i.as_i64().ok_or("int literal out of range")?)]);
                    Ok(Type::Int)
                }
                Number::Float(f) => {
                    self.emit([I::F64Const((*f).into())]);
                    Ok(Type::Float)
                }
                Number::Complex { .. } => Err("complex numbers are not supported".into()),
            },
            Expr::BooleanLiteral(b) => {
                self.emit([I::I32Const(b.value as i32)]);
                Ok(Type::Bool)
            }
            Expr::StringLiteral(s) => {
                let at = self.pool.intern(s.value.to_str());
                self.emit([I::I32Const(at)]);
                Ok(Type::Str)
            }
            Expr::BytesLiteral(b) => {
                let bytes: Vec<u8> = b.value.bytes().collect();
                let at = self.pool.intern_bytes(&bytes);
                self.emit([I::I32Const(at)]);
                Ok(Type::Bytes)
            }
            Expr::FString(f) => {
                self.f_string(f)?;
                Ok(Type::Str)
            }
            Expr::TString(t) => {
                self.t_string(t)?;
                Ok(Type::Template)
            }
            Expr::Name(n) => self.read_name(n.id.as_str()),
            Expr::List(l) => {
                let first = l
                    .elts
                    .first()
                    .ok_or("an empty list needs a declared type, as in `xs: list[int] = []`")?;
                let elem = self.type_of(first)?;
                self.list_literal(&l.elts, &elem)?;
                Type::List(Box::new(elem)).bounded()
            }
            Expr::Dict(d) => {
                let first = d
                    .items
                    .first()
                    .ok_or("an empty dict needs a declared type, as in `d: dict[str, int] = {}`")?;
                let key = self.type_of(first.key.as_ref().ok_or("`**` is not supported")?)?;
                if key.key_kind().is_none() {
                    return Err(format!(
                        "dict keys must be int, bool, str, bytes, date, datetime or timedelta, not {key}"
                    )
                    .into());
                }
                let value = self.type_of(&first.value)?;
                self.dict_literal(&d.items, &key, &value)?;
                Type::Dict(Box::new(key), Box::new(value)).bounded()
            }
            Expr::BinOp(b) => {
                let left = self.expr(&b.left)?;
                let right = self.expr(&b.right)?;
                self.arith(b.op, left, right)
            }
            Expr::UnaryOp(u) if least_int(u) => {
                self.emit([I::I64Const(i64::MIN)]);
                Ok(Type::Int)
            }
            Expr::UnaryOp(u) => match u.op {
                UnaryOp::USub => {
                    let start = self.code.len();
                    match self.expr(&u.operand)? {
                        ty @ (Type::Int | Type::TimeDelta) => {
                            self.code.insert(start, I::I64Const(0));
                            self.arith(Operator::Sub, Type::Int, Type::Int)?;
                            Ok(ty)
                        }
                        Type::Float => {
                            self.emit([I::F64Neg]);
                            Ok(Type::Float)
                        }
                        Type::Decimal => {
                            let d = self.temp("decimal", ValType::I32);
                            self.emit([I::LocalTee(d), I::LocalGet(d), I::I32Const(decimal::NEG)]);
                            self.call(DECIMAL_OTHER);
                            self.check_decimal();
                            Ok(Type::Decimal)
                        }
                        other => Err(format!("can't negate {other}").into()),
                    }
                }
                UnaryOp::Not => {
                    self.expect(&u.operand, &Type::Bool)?;
                    self.emit([I::I32Eqz]);
                    Ok(Type::Bool)
                }
                _ => Err("unsupported unary operator".into()),
            },
            Expr::BoolOp(b) => {
                let (first, rest) = b.values.split_first().expect("two or more values");
                self.expect(first, &Type::Bool)?;
                let flow = self.flow.clone();
                let mut last = first;
                for value in rest {
                    let (yes, no) = facts(std::mem::replace(&mut last, value));
                    self.flow.learn(
                        &mut self.paths,
                        if b.op == BoolOp::And { &yes } else { &no },
                    );
                    self.emit([I::If(BlockType::Result(ValType::I32))]);
                    if b.op == BoolOp::And {
                        self.expect(value, &Type::Bool)?;
                        self.emit([I::Else, I::I32Const(0), I::End]);
                    } else {
                        self.emit([I::I32Const(1), I::Else]);
                        self.expect(value, &Type::Bool)?;
                        self.emit([I::End]);
                    }
                }
                self.flow = flow;
                Ok(Type::Bool)
            }
            Expr::Compare(c) => {
                let ([op], [left, right]) = (&c.ops[..], &c.operands[..]) else {
                    return Err("chained comparisons are not supported".into());
                };
                self.compare(*op, left, right)?;
                Ok(Type::Bool)
            }
            Expr::Subscript(s) => {
                let container = self.borrow(&s.value)?;
                if let Expr::Slice(slice) = &*s.slice {
                    self.slice(&container, slice)?;
                    return Ok(container);
                }
                if container == Type::Bytes {
                    self.expect(&s.slice, &Type::Int)?;
                    return Ok(self.byte_at());
                }
                self.index(&s.slice, &container)?;
                let ty = self.locate(&container, false)?;
                self.emit([ty.load(0)]);
                Ok(ty)
            }
            Expr::Call(call) => self.call_expr(call),
            Expr::Attribute(a) => self.attribute(a),
            _ => Err("unsupported expression".into()),
        }
    }

    /// Leaves the monotonic clock's time in seconds.
    fn monotonic_seconds(&mut self) -> Result<Type> {
        self.emit([
            I::I32Const(MONOTONIC),
            I::I64Const(1),
            I::I32Const(SCRATCH),
            I::Call(CLOCK_TIME_GET),
            I::If(BlockType::Empty),
            I::Unreachable,
            I::End,
            I::I32Const(SCRATCH),
            WIDEN,
            I::I64Load(mem(0, 3)),
            I::F64ConvertI64U,
            I::F64Const(1e9.into()),
            I::F64Div,
        ]);
        Ok(Type::Float)
    }

    fn wall_seconds(&mut self) -> Result<Type> {
        self.emit([I::Call(WALL_TIME), I::I64Const(1_000_000)]);
        self.arith(Operator::Div, Type::Int, Type::Int)
    }

    /// Formats the `datetime` or `timedelta` on the stack into the scratch
    /// buffer, leaving its length.
    fn format_time(&mut self, kind: i32) {
        self.emit([
            I::I32Const(kind),
            I::I32Const(SCRATCH),
            I::Call(FORMAT_TIME),
        ]);
    }

    /// Evaluates a call's arguments in the order they're written, giving the
    /// local and type of each of `names` that has one.
    fn keyword_args(
        &mut self,
        what: &str,
        names: &[&str],
        args: &ruff_python_ast::Arguments,
        each: impl Fn(&mut Self, &Expr) -> Result<Type>,
    ) -> Result<Vec<Option<(u32, Type)>>> {
        let mut given = vec![None; names.len()];
        let keep = |f: &mut Self, arg: &Expr| {
            let ty = each(f, arg)?;
            let at = f.hold(ty.val());
            f.emit([I::LocalSet(at)]);
            Ok::<_, Error>((at, ty))
        };
        if args.args.len() > names.len() {
            return Err(format!("`{what}` takes at most {} arguments", names.len()).into());
        }
        for (i, arg) in args.args.iter().enumerate() {
            given[i] = Some(keep(self, arg)?);
        }
        for kw in &args.keywords {
            let name = kw.arg.as_ref().ok_or(format!("`{what}` takes no `**`"))?;
            let i = names
                .iter()
                .position(|n| *n == name.as_str())
                .ok_or(format!("`{what}` has no argument `{name}`").into())
                .at(kw)?;
            if given[i].is_some() {
                return Err(format!("`{name}` is given twice").into()).at(kw);
            }
            given[i] = Some(keep(self, &kw.value)?);
        }
        Ok(given)
    }

    /// Leaves a call's arguments, which are ints, in the order of `names`, with
    /// 0 for those left out.
    fn int_args(
        &mut self,
        what: &str,
        names: &[&str],
        args: &ruff_python_ast::Arguments,
    ) -> Result<()> {
        let int = |f: &mut Self, arg: &Expr| f.expect(arg, &Type::Int).map(|_| Type::Int);
        let given = self.keyword_args(what, names, args, int)?;
        self.emit(given.into_iter().map(|arg| match arg {
            Some((at, _)) => I::LocalGet(at),
            None => I::I64Const(0),
        }));
        Ok(())
    }

    /// Converts the float on the stack to an int, as `int()` does.
    fn float_to_int(&mut self) {
        let x = self.temp("fa", ValType::F64);
        self.emit([I::LocalTee(x), I::LocalGet(x), I::F64Ne]);
        self.raise_if(VALUE, "cannot convert float NaN to integer");
        // in range when -2**63 <= x < 2**63
        self.emit([
            I::LocalGet(x),
            I::F64Const((-9223372036854775808.0).into()),
            I::F64Ge,
            I::LocalGet(x),
            I::F64Const(9223372036854775808.0.into()),
            I::F64Lt,
            I::I32And,
            I::I32Eqz,
        ]);
        self.raise_if(OVERFLOW, "float too large to convert to int");
        self.emit([I::LocalGet(x), I::I64TruncF64S]);
    }

    fn datetime(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        const NAMES: [&str; 7] = [
            "year",
            "month",
            "day",
            "hour",
            "minute",
            "second",
            "microsecond",
        ];
        if args.args.len() + args.keywords.len() < 3 {
            return Err("`datetime` needs a year, month and day".into());
        }
        self.int_args("datetime", &NAMES, args)?;
        let t = self.temp("r", ValType::I64);
        self.emit([
            I::Call(DATETIME_NEW),
            I::LocalTee(t),
            I::I64Const(i64::MIN),
            I::I64Eq,
        ]);
        self.raise_if(VALUE, "datetime argument out of range");
        self.emit([I::LocalGet(t)]);
        Ok(Type::DateTime)
    }

    fn date(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        if args.len() != 3 {
            return Err("`date` needs a year, month and day".into());
        }
        self.int_args("date", &["year", "month", "day"], args)?;
        let t = self.temp("r", ValType::I64);
        self.emit([const { I::I64Const(0) }; 4]);
        self.emit([
            I::Call(DATETIME_NEW),
            I::LocalTee(t),
            I::I64Const(i64::MIN),
            I::I64Eq,
        ]);
        self.raise_if(VALUE, "date argument out of range");
        self.emit([I::LocalGet(t), I::I64Const(DAY), I::I64DivS]);
        Ok(Type::Date)
    }

    /// Turns the datetime on the stack into its date.
    fn date_of(&mut self) -> Result<Type> {
        self.emit([I::I64Const(DAY)]);
        self.arith(Operator::FloorDiv, Type::Int, Type::Int)?;
        Ok(Type::Date)
    }

    fn decimal(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        let ([arg], []) = (&args.args[..], &args.keywords[..]) else {
            return Err("`Decimal` takes one argument".into());
        };
        // a bad one written out is found now
        if let Expr::StringLiteral(s) = arg {
            let Ok(d) = s.value.to_str().parse::<decimal::Decimal>() else {
                let message = format!("`{}` isn't a decimal number in range", s.value.to_str());
                return Err(message.into()).at(arg);
            };
            self.note(arg, || Type::Str.to_string());
            let at = self.pool.decimal(&d);
            self.emit([I::I32Const(at)]);
            return Ok(Type::Decimal);
        }
        match self.expr(arg)? {
            Type::Decimal => return Ok(Type::Decimal),
            Type::Int => {
                self.int_to_decimal();
                return Ok(Type::Decimal);
            }
            Type::Str => self.emit([I::Call(DECIMAL_NEW)]),
            // the shortest that's nearest to this float, where Python gives all
            // the digits of what it holds
            Type::Float => {
                self.convert_to_str(&Type::Float)?;
                self.emit([I::Call(DECIMAL_NEW)]);
            }
            other => return Err(format!("can't make a Decimal from {other}").into()),
        }
        self.check_decimal();
        Ok(Type::Decimal)
    }

    /// `quantize`, of the `Decimal` on the stack.
    fn quantize(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        const USAGE: &str = "`quantize` takes a Decimal, and `rounding=` one of `decimal`'s";
        let mut rounding = None;
        let mut to = args.args.first();
        if args.args.len() > 2 {
            return Err(USAGE.into());
        }
        let second = args.args.get(1).map(|e| ("rounding", e));
        let keywords = args.keywords.iter().map(|k| {
            let name = k.arg.as_ref().map_or("", |n| n.as_str());
            (name, &k.value)
        });
        for (name, value) in second.into_iter().chain(keywords) {
            let slot = match name {
                "exp" => &mut to,
                "rounding" => &mut rounding,
                _ => return Err(USAGE.into()),
            };
            if slot.replace(value).is_some() {
                return Err(format!("`{name}` is given twice").into()).at(value);
            }
        }
        let number = match rounding {
            None => 0,
            Some(e) => {
                let named = |(name, _): &(&str, _)| {
                    matches!(e, Expr::Name(n) if n.id.as_str() == *name) && self.imports(name)
                };
                let number = decimal::ROUNDINGS.iter().position(named);
                number.ok_or(USAGE.into()).at(e)?
            }
        };
        self.expect(to.ok_or(USAGE)?, &Type::Decimal)?;
        self.emit([I::I32Const(decimal::QUANTIZE + number as i32)]);
        self.call(DECIMAL_OTHER);
        self.check_decimal();
        Ok(Type::Decimal)
    }

    fn timedelta(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        const NAMES: [&str; 7] = [
            "days",
            "seconds",
            "microseconds",
            "milliseconds",
            "minutes",
            "hours",
            "weeks",
        ];
        // each one's microseconds, in the order CPython adds them
        const UNITS: [(usize, i64); 7] = [
            (2, 1),
            (3, 1_000),
            (1, 1_000_000),
            (4, 60_000_000),
            (5, 3_600_000_000),
            (0, DAY),
            (6, 7 * DAY),
        ];
        let mut given =
            self.keyword_args("timedelta", &NAMES, args, |f, arg| match f.expr(arg)? {
                ty @ (Type::Int | Type::Float) => Ok(ty),
                other => Err(format!("`timedelta` takes numbers, not {other}").into()).at(arg),
            })?;
        // like CPython, adds whole microseconds exactly, and what floats have
        // beyond those apart, to round once at the end
        let mut rest = None;
        self.emit([I::I64Const(0)]);
        for (i, unit) in UNITS {
            let Some((at, ty)) = given[i].take() else {
                continue;
            };
            self.emit([I::LocalGet(at)]);
            if ty == Type::Float {
                self.emit([I::F64Trunc]);
                self.float_to_int();
            }
            self.emit([I::I64Const(unit)]);
            self.arith(Operator::Mult, Type::Int, Type::Int)?;
            self.arith(Operator::Add, Type::Int, Type::Int)?;
            if ty == Type::Float {
                let rest = *rest.get_or_insert_with(|| {
                    let rest = self.hold(ValType::F64);
                    self.emit([I::F64Const(0.0.into()), I::LocalSet(rest)]);
                    rest
                });
                let part = self.temp("fa", ValType::F64);
                self.emit([
                    I::LocalGet(at),
                    I::LocalGet(at),
                    I::F64Trunc,
                    I::F64Sub,
                    I::F64Const((unit as f64).into()),
                    I::F64Mul,
                    I::LocalTee(part),
                    I::I64TruncF64S,
                ]);
                self.arith(Operator::Add, Type::Int, Type::Int)?;
                self.emit([
                    I::LocalGet(rest),
                    I::LocalGet(part),
                    I::LocalGet(part),
                    I::F64Trunc,
                    I::F64Sub,
                    I::F64Add,
                    I::LocalSet(rest),
                ]);
            }
        }
        if let Some(rest) = rest {
            let (total, near) = (self.hold(ValType::I64), self.temp("fa", ValType::F64));
            self.emit([
                I::LocalTee(total),
                // halfway, the other way if that makes the sum even
                I::LocalGet(rest),
                I::F64Const(2.0.into()),
                I::F64Mul,
                I::LocalGet(rest),
                I::F64Nearest,
                I::LocalTee(near),
                I::F64Sub,
                I::LocalGet(near),
                I::LocalGet(rest),
                I::LocalGet(near),
                I::F64Sub,
                I::F64Abs,
                I::F64Const(0.5.into()),
                I::F64Eq,
                I::LocalGet(total),
                I::I32WrapI64,
                I::I32And,
                I::Select,
                I::I64TruncF64S,
            ]);
            self.arith(Operator::Add, Type::Int, Type::Int)?;
        }
        Ok(Type::TimeDelta)
    }

    /// Whether the program imported `name`, which no local hides.
    fn imports(&self, name: &str) -> bool {
        self.imported.contains(name) && !self.locals.contains_key(name)
    }

    fn method_call(
        &mut self,
        attr: &ruff_python_ast::ExprAttribute,
        args: &ruff_python_ast::Arguments,
    ) -> Result<Type> {
        let method = attr.attr.as_str();
        let no_args = || Self::no_arguments(method, args);
        if let Expr::Name(module) = &*attr.value {
            match (module.id.as_str(), method) {
                ("datetime", "now") if self.imports("datetime") => {
                    no_args()?;
                    self.emit([I::Call(WALL_TIME)]);
                    return Ok(Type::DateTime);
                }
                ("date", "today") if self.imports("date") => {
                    no_args()?;
                    self.emit([I::Call(WALL_TIME), I::I64Const(DAY), I::I64DivS]);
                    return Ok(Type::Date);
                }
                ("bytes", "fromhex") if !self.locals.contains_key("bytes") => {
                    let ([text], []) = (&args.args[..], &args.keywords[..]) else {
                        return Err("`fromhex` takes one argument, a str".into());
                    };
                    self.expect(text, &Type::Str)?;
                    self.bytes_operation(FROM_HEX);
                    return Ok(Type::Bytes);
                }
                ("time", "time") if self.imports("time") => {
                    no_args()?;
                    return self.wall_seconds();
                }
                ("time", "monotonic" | "perf_counter") if self.imports("time") => {
                    no_args()?;
                    return self.monotonic_seconds();
                }
                _ => {}
            }
        }
        if let Expr::Name(class) = &*attr.value
            && !self.locals.contains_key(class.id.as_str())
            && self.records.contains_key(class.id.as_str())
        {
            let name = format!("{}.{method}", class.id);
            let sig = self.sigs.get(&name).filter(|sig| sig.is_static);
            let sig = sig.ok_or(format!("{} has no static method `{method}`", class.id))?;
            self.note(attr, || describe_own(sig, 0));
            return self.call_sig(&name, sig, 0, args);
        }
        if let Expr::Name(class) = &*attr.value
            && !self.locals.contains_key(class.id.as_str())
            && self.host.declares(&class.id)
        {
            let host = self.host;
            let name = format!("{}.{method}", class.id);
            let f = host.find(&name);
            let f = f.ok_or(format!("`{}` has no static method `{method}`", class.id))?;
            if let Some(why) = &f.refused {
                return Err(format!("`{name}` can't be called: {why}").into());
            }
            self.note(attr, || describe_host(f, 0, None));
            return self.call_host(f, None, args);
        }
        let this = self.expr(&attr.value)?;
        if let Type::Record(r) = &this {
            let name = format!("{r}.{method}");
            let host = self.host;
            let base = self.records[r].base.as_ref();
            let inherited = || host.find(&format!("{}.{method}", base?));
            if let Some(f) = host.find(&name).or_else(inherited) {
                self.note(attr, || describe_host(f, 1, None));
                let this = self.hold(ValType::I32);
                self.emit([I::LocalSet(this)]);
                return self.call_host(f, Some(this), args);
            }
            let sig = self
                .sigs
                .get(&name)
                .ok_or(format!("{r} has no method `{method}`"))?;
            if sig.is_static {
                return Err(format!("`{method}` is static: call it as `{name}`").into());
            }
            self.note(attr, || describe_own(sig, 1));
            return self.call_sig(&name, sig, 1, args);
        }
        if this == Type::Decimal && method == "quantize" {
            return self.quantize(args);
        }
        match (&this, method) {
            (Type::Str, "split") => return self.split(args),
            (Type::Str | Type::Bytes, "startswith") => {
                let ([prefix], []) = (&args.args[..], &args.keywords[..]) else {
                    return Err(format!("`startswith` takes one argument, a {this}").into());
                };
                self.expect(prefix, &this)?;
                self.call(STARTS_WITH);
                return Ok(Type::Bool);
            }
            (Type::Str | Type::Bytes, "join") => return self.join_list(args, &this),
            // the same value, as a str is held in UTF-8 and neither can change
            (Type::Str, "encode") => return Self::utf8(method, args).map(|_| Type::Bytes),
            (Type::Bytes, "decode") => {
                Self::utf8(method, args)?;
                self.bytes_operation(DECODE);
                return Ok(Type::Str);
            }
            _ => {}
        }
        let ret = match (this, method) {
            (Type::List(_), "append") => {
                Err("`append` has no result: call it on a line of its own".into())
            }
            (Type::List(_), "join") => {
                Err("`join` is a method of the separator: write `separator.join(items)`".into())
            }
            (Type::Bytes, "hex") => {
                self.bytes_operation(HEX);
                Ok(Type::Str)
            }
            (Type::DateTime, "date") => self.date_of(),
            (Type::Date, "isoformat") => {
                self.format_time(DATE_STR);
                self.scratch_str();
                Ok(Type::Str)
            }
            (Type::Date, "weekday") => {
                self.emit([
                    I::I64Const(DAY),
                    I::I64Mul,
                    I::I32Const(7),
                    I::Call(DATETIME_FIELD),
                ]);
                Ok(Type::Int)
            }
            (Type::DateTime, "isoformat") => {
                self.format_time(ISOFORMAT);
                self.scratch_str();
                Ok(Type::Str)
            }
            (Type::DateTime, "weekday") => {
                self.emit([I::I32Const(7), I::Call(DATETIME_FIELD)]);
                Ok(Type::Int)
            }
            (Type::TimeDelta, "total_seconds") => {
                self.emit([I::I64Const(1_000_000)]);
                self.arith(Operator::Div, Type::Int, Type::Int)
            }
            (ty, _) => Err(format!("{ty} has no method `{method}`").into()),
        }?;
        no_args()?;
        Ok(ret)
    }

    /// `split`, of the str on the stack.
    fn split(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        match (&args.args[..], &args.keywords[..]) {
            // no str is at 0, which stands for whitespace
            ([], []) => self.emit([I::I32Const(0)]),
            ([separator], []) => self.expect(separator, &Type::Str)?,
            _ => return Err("`split` takes a separator at most".into()),
        }
        let list = self.temp("split", ValType::I32);
        self.emit([I::Call(SPLIT), I::LocalTee(list), I::I32Eqz]);
        self.raise_if(VALUE, "empty separator");
        self.emit([I::LocalGet(list)]);
        Ok(Type::List(Box::new(Type::Str)))
    }

    /// `join`, of the separator on the stack, a `ty`.
    fn join_list(&mut self, args: &ruff_python_ast::Arguments, ty: &Type) -> Result<Type> {
        let ([items], []) = (&args.args[..], &args.keywords[..]) else {
            return Err(format!("`join` takes one argument, a list[{ty}]").into());
        };
        self.expect(items, &Type::List(Box::new(ty.clone())))?;
        self.emit([I::Call(JOIN)]);
        Ok(ty.clone())
    }

    /// Checks the arguments of `encode` or `decode`, which can name an encoding.
    fn utf8(method: &str, args: &ruff_python_ast::Arguments) -> Result<()> {
        let is_utf8 = |e: &Expr| {
            let name = e.as_string_literal_expr().map(|s| s.value.to_str());
            name.is_some_and(|name| matches!(&*name.to_lowercase(), "utf-8" | "utf8"))
        };
        match (&args.args[..], &args.keywords[..]) {
            ([], []) => Ok(()),
            ([name], []) if is_utf8(name) => Ok(()),
            _ => Err(format!("`{method}` only takes \"utf-8\", which it is without it").into())
                .at(args),
        }
    }

    /// Does one of the host's operations with the value on the stack, raising a
    /// `ValueError` if it gives one.
    fn bytes_operation(&mut self, op: i32) {
        let value = self.temp("bytes", ValType::I32);
        self.emit([
            I::LocalSet(value),
            I::I32Const(op),
            I::LocalGet(value),
            I::I32Const(SCRATCH),
            I::Call(BYTES),
            I::LocalTee(value),
            I::I32Eqz,
            I::If(BlockType::Empty),
            I::I32Const(VALUE),
            I::I32Const(SCRATCH),
            WIDEN,
            I::I32Load(mem(0, 2)),
        ]);
        self.throw();
        self.emit([I::End, I::LocalGet(value)]);
    }

    /// `bytes(...)`, of a list of ints or of bytes.
    fn bytes(&mut self, args: &ruff_python_ast::Arguments) -> Result<Type> {
        let ([arg], []) = (&args.args[..], &args.keywords[..]) else {
            return Err("`bytes` takes one argument, a list[int]".into());
        };
        let ints = Type::List(Box::new(Type::Int));
        let got = if arg.is_list_expr() {
            self.expect(arg, &ints)?;
            ints.clone()
        } else {
            self.expr(arg)?
        };
        match got {
            Type::Bytes => {}
            got if got == ints => self.bytes_operation(FROM_INTS),
            Type::Str => return Err("a str becomes bytes with `.encode()`".into()).at(arg),
            other => return Err(format!("can't make bytes from {other}").into()).at(arg),
        }
        Ok(Type::Bytes)
    }

    /// Leaves the record `a` reads a field of, giving the field's offset
    /// and type.
    fn field(&mut self, a: &ruff_python_ast::ExprAttribute) -> Result<(u64, Type)> {
        let name = a.attr.as_str();
        match self.expr(&a.value)? {
            Type::Record(r) => {
                let (offset, ty) = field_of(&self.records[&r], name)?;
                self.note(a, || ty.to_string());
                self.emit([AT]);
                Ok((offset, ty))
            }
            ty => Err(format!("{ty} has no field `{name}`").into()),
        }
    }

    fn construct(
        &mut self,
        record: &Arc<Record>,
        args: &ruff_python_ast::Arguments,
    ) -> Result<Type> {
        let fields = &record.fields;
        let params: Vec<_> = fields
            .iter()
            .filter(|(name, _)| !record.unset.contains(name))
            .map(|(name, ty)| (name.as_str(), ty, record.defaults.get(name)))
            .collect();
        let mut given = self
            .bind(
                &record.name,
                &params,
                &|name| record.needs_keyword(name),
                args,
            )?
            .into_iter();
        let mut values = Vec::new();
        for (name, ty) in fields {
            let value = if !record.unset.contains(name) {
                given.next().expect("one for each parameter")
            } else if let Some(default) = record.defaults.get(name) {
                Arg::Default(default)
            } else {
                let class = &record.name;
                return Err(
                    format!("only the host can make a `{class}`, as it sets `{name}`").into(),
                );
            };
            values.push((ty, value));
        }
        let at = self.slots(values.into_iter())?;
        self.emit([I::LocalGet(at)]);
        Ok(Type::Record(record.name.clone()))
    }

    /// Leaves a pointer to a new block, whose kind is one of `heap`'s.
    fn alloc(&mut self, size: usize, kind: u32) {
        self.emit([I::I64Const(size as i64), block_kind(kind)]);
        self.call(ALLOC);
    }

    /// Makes an empty list or dict, giving the local that holds its pointer.
    fn empty(&mut self, ty: &Type) -> u32 {
        let size = if matches!(ty, Type::List(_)) { 12 } else { 20 };
        let at = self.hold(ValType::I32);
        self.alloc(size, heap::kind(ty, self.records));
        self.emit([I::LocalSet(at)]);
        for offset in (0..size as u64).step_by(4) {
            self.emit([I::LocalGet(at), AT, I::I32Const(0)]);
            self.emit([I::I32Store(mem(offset, 2))]);
        }
        at
    }

    /// Makes memory for `values`, 8 bytes each, giving the local that holds its
    /// address.
    fn allocate(&mut self, values: usize, kind: u32) -> u32 {
        let at = self.hold(ValType::I32);
        self.alloc(8 * values, kind);
        self.emit([I::LocalSet(at)]);
        at
    }

    /// Puts values in new memory, 8 bytes each, giving the local that holds its
    /// address.
    fn slots<'e>(
        &mut self,
        values: impl ExactSizeIterator<Item = (&'e Type, Arg<'e>)>,
    ) -> Result<u32> {
        let values: Vec<_> = values.collect();
        let kind = heap::slots(values.iter().map(|(ty, _)| *ty));
        let at = self.allocate(values.len(), kind);
        for (i, (ty, value)) in values.into_iter().enumerate() {
            self.emit([I::LocalGet(at), AT]);
            self.argument(value, ty)?;
            self.emit([ty.store(8 * i as u64)]);
        }
        Ok(at)
    }

    /// The type each of a host function's parameters has in a call, which
    /// doesn't write the first `skip`.
    fn param_types(
        &mut self,
        f: &HostFunction,
        skip: usize,
        args: &ruff_python_ast::Arguments,
    ) -> Result<Vec<Type>> {
        let mut types = Vec::new();
        for (i, p) in f.params.iter().enumerate() {
            let ty = if p.others.is_empty() {
                p.ty.clone()
            } else if let Some(e) = argument_for(&p.name, i - skip, args) {
                self.choose(f, p, e)?
            } else if let Some(default) = &p.default {
                p.types()
                    .find(|ty| conforms_exactly(default, ty, self.records))
                    .or_else(|| p.types().find(|ty| conforms(default, ty, self.records)))
                    .unwrap_or(&p.ty)
                    .clone()
            } else {
                p.ty.clone()
            };
            types.push(ty);
        }
        Ok(types)
    }

    /// Prefers the expression's type, then wrapping it as an optional, then
    /// the first type it can convert to.
    fn choose(&mut self, f: &HostFunction, p: &Param, e: &Expr) -> Result<Type> {
        let got = self.type_of(e)?;
        if p.types().any(|ty| *ty == got) {
            return Ok(got);
        }
        if let Some(ty) = p
            .types()
            .find(|ty| matches!(ty, Type::Optional(inner) if **inner == got))
        {
            return Ok(ty.clone());
        }
        for ty in p.types() {
            let mark = self.code.len();
            let converts = self.convert(&got, ty).is_ok();
            self.code.truncate(mark);
            if converts {
                return Ok(ty.clone());
            }
        }
        Err(format!(
            "`{}` of `{}` should be {}, not {got}",
            p.name,
            f.name,
            choices(p)
        )
        .into())
        .at(e)
    }

    /// Calls a function of the host's, or a method with the local its object
    /// is in. The memory its arguments are in is also where its result or its
    /// error's message goes.
    fn call_host(
        &mut self,
        f: &HostFunction,
        this: Option<u32>,
        args: &ruff_python_ast::Arguments,
    ) -> Result<Type> {
        let skip = this.iter().len();
        let types = self.param_types(f, skip, args)?;
        let params: Vec<_> = f.params[skip..]
            .iter()
            .zip(&types[skip..])
            .map(|(p, ty)| (p.name.as_str(), ty, p.default.as_ref()))
            .collect();
        let template = match &f.returns {
            Returns::Always(_) => None,
            Returns::ByTemplate(_) => Some(template_argument(f, skip, args)?),
        };
        let bound = self.bind(&f.name, &params, &|_| false, args)?;
        let mut given: Vec<_> = types
            .iter()
            .zip(this.map(Arg::Local).into_iter().chain(bound))
            .collect();
        if given.is_empty() {
            given.push((&Type::None, Arg::Default(&Value::None)));
        }
        let at = self.slots(given.into_iter())?;
        // compiling the arguments gave the t-string its number
        let number = template.map(|t| self.pool.template_at[&t.range()]);
        let shape = number.map(|n| &self.pool.templates[n]);
        let ret = f.returned(shape, self.records).map_err(|e| e.into());
        let ret = match template {
            Some(t) => ret.at(t)?,
            None => ret?,
        };
        let call = Call {
            name: f.name.clone(),
            template: number,
            params: types.clone(),
        };
        let calls = &mut self.pool.calls;
        let number = calls.iter().position(|(c, _)| *c == call);
        let number = number.unwrap_or_else(|| {
            calls.push((call, ret.clone()));
            calls.len() - 1
        });
        let failed = self.temp("failed", ValType::I32);
        self.emit([
            I::I32Const(number as i32),
            I::LocalGet(at),
            I::Call(CALL),
            I::LocalTee(failed),
            I::If(BlockType::Empty),
            I::LocalGet(failed),
            I::I32Const(1),
            I::I32Sub,
            I::LocalGet(at),
            AT,
            I::I32Load(mem(0, 2)),
        ]);
        self.throw();
        self.emit([I::End, I::LocalGet(at), AT, ret.load(0)]);
        Ok(ret)
    }

    /// Leaves a fresh copy of `value`, which conforms to `ty`.
    fn constant(&mut self, value: &Value, ty: &Type) -> Result<()> {
        match (value, ty) {
            (Value::None, _) => self.emit([I::I32Const(0)]),
            (value, Type::Optional(inner)) => {
                self.constant(value, inner)?;
                self.wrap(inner);
            }
            (Value::Int(i), Type::Float) => self.emit([I::F64Const((*i as f64).into())]),
            (Value::Decimal(d), _) => {
                let at = self.pool.decimal(d);
                self.emit([I::I32Const(at)]);
            }
            (Value::Int(i) | Value::DateTime(i) | Value::TimeDelta(i) | Value::Date(i), _) => {
                self.emit([I::I64Const(*i)]);
            }
            (Value::Float(x), _) => self.emit([I::F64Const((*x).into())]),
            (Value::Bool(b), _) => self.emit([I::I32Const(*b as i32)]),
            (Value::Str(s), _) => {
                let at = self.pool.intern(s);
                self.emit([I::I32Const(at)]);
            }
            (Value::Bytes(b), _) => {
                let at = self.pool.intern_bytes(b);
                self.emit([I::I32Const(at)]);
            }
            (Value::List(items), Type::List(elem)) => {
                let list = self.empty(ty);
                for item in items {
                    self.emit([I::LocalGet(list), I::I32Const(elem.size() as i32)]);
                    self.call(LIST_PUSH);
                    self.constant(item, elem)?;
                    self.emit([elem.store(0)]);
                }
                self.emit([I::LocalGet(list)]);
            }
            (Value::Dict(items), Type::Dict(k, v)) => {
                let dict = self.empty(ty);
                for (key, value) in items {
                    self.emit([I::LocalGet(dict)]);
                    self.constant(key, k)?;
                    self.key_bits(k);
                    self.call(DICT_SET);
                    self.constant(value, v)?;
                    self.emit([v.store(0)]);
                }
                self.emit([I::LocalGet(dict)]);
            }
            (Value::Record(_, values), Type::Record(r)) => {
                let r = self.records[r].clone();
                let at = self.allocate(values.len(), heap::fields(&r));
                for (i, (value, (_, ty))) in values.iter().zip(&r.fields).enumerate() {
                    self.emit([I::LocalGet(at), AT]);
                    self.constant(value, ty)?;
                    self.emit([ty.store(8 * i as u64)]);
                }
                self.emit([I::LocalGet(at)]);
            }
            // each use of a constant is a new object
            (Value::Tagged(_, value), ty) => self.constant(value, ty)?,
            _ => return Err(format!("expected {ty}, got {value:?}").into()),
        }
        Ok(())
    }

    fn attribute(&mut self, a: &ruff_python_ast::ExprAttribute) -> Result<Type> {
        const SECOND: i64 = 1_000_000;
        let name = a.attr.as_str();
        match (self.expr(&a.value)?, name) {
            (Type::Record(r), _) => {
                let (offset, ty) = field_of(&self.records[&r], name)?;
                self.emit([AT, ty.load(offset)]);
                return Ok(ty);
            }
            (Type::DateTime, _) => {
                let field = [
                    "year",
                    "month",
                    "day",
                    "hour",
                    "minute",
                    "second",
                    "microsecond",
                ]
                .iter()
                .position(|f| *f == name)
                .ok_or(format!("datetime has no attribute `{name}`"))?;
                self.emit([I::I32Const(field as i32), I::Call(DATETIME_FIELD)]);
            }
            (Type::Date, _) => {
                let field = ["year", "month", "day"].iter().position(|f| *f == name);
                let field = field.ok_or(format!("date has no attribute `{name}`"))?;
                self.emit([
                    I::I64Const(DAY),
                    I::I64Mul,
                    I::I32Const(field as i32),
                    I::Call(DATETIME_FIELD),
                ]);
            }
            // Python keeps a timedelta as days, then 0 <= seconds < 86400 and
            // 0 <= microseconds < 1000000
            (Type::TimeDelta, "days") => {
                self.emit([I::I64Const(DAY)]);
                self.arith(Operator::FloorDiv, Type::Int, Type::Int)?;
            }
            (Type::TimeDelta, "seconds") => {
                self.emit([I::I64Const(DAY)]);
                self.arith(Operator::Mod, Type::Int, Type::Int)?;
                self.emit([I::I64Const(SECOND)]);
                self.arith(Operator::FloorDiv, Type::Int, Type::Int)?;
            }
            (Type::TimeDelta, "microseconds") => {
                self.emit([I::I64Const(SECOND)]);
                self.arith(Operator::Mod, Type::Int, Type::Int)?;
            }
            (ty, _) => return Err(format!("{ty} has no attribute `{name}`").into()),
        }
        Ok(Type::Int)
    }

    fn call_expr(&mut self, call: &ruff_python_ast::ExprCall) -> Result<Type> {
        if let Expr::Attribute(attr) = &*call.func {
            return self.method_call(attr, &call.arguments);
        }
        let Expr::Name(name) = &*call.func else {
            return Err("unsupported call".into());
        };
        if self.locals.contains_key(name.id.as_str()) {
            return Err(format!("`{}` is a variable, not a function", name.id).into());
        }
        match name.id.as_str() {
            "datetime" if self.imports("datetime") => return self.datetime(&call.arguments),
            "timedelta" if self.imports("timedelta") => return self.timedelta(&call.arguments),
            "date" if self.imports("date") => return self.date(&call.arguments),
            "Decimal" if self.imports("Decimal") => return self.decimal(&call.arguments),
            "time" if self.imports("time()") => {
                Self::no_arguments("time", &call.arguments)?;
                return self.wall_seconds();
            }
            n @ ("monotonic" | "perf_counter") if self.imports(n) => {
                Self::no_arguments(n, &call.arguments)?;
                return self.monotonic_seconds();
            }
            n if self.records.contains_key(n) => {
                let record = self.records[n].clone();
                return self.construct(&record, &call.arguments);
            }
            _ => {}
        }

        let args = &call.arguments.args;
        let one = || -> Result<&Expr> {
            Self::no_keywords(name.id.as_str(), &call.arguments)?;
            match &args[..] {
                [arg] => Ok(arg),
                _ => Err(format!("`{}` takes one argument", name.id).into()),
            }
        };
        match name.id.as_str() {
            "len" => {
                match self.borrow(one()?)? {
                    Type::Str => self.call(STR_LEN),
                    Type::Bytes | Type::List(_) | Type::Dict(..) => {
                        self.emit([AT, I::I32Load(mem(0, 2)), I::I64ExtendI32U])
                    }
                    other => return Err(format!("{other} has no `len`").into()),
                }
                return Ok(Type::Int);
            }
            "str" => {
                let ty = self.wide(one()?)?;
                self.convert_to_str(&ty)?;
                return Ok(Type::Str);
            }
            "bytes" => return self.bytes(&call.arguments),
            "repr" => {
                let ty = self.wide(one()?)?;
                self.repr(&ty)?;
                return Ok(Type::Str);
            }
            "float" => {
                let got = self.expr(one()?)?;
                if got == Type::Decimal {
                    self.emit([
                        I::I32Const(decimal::TO_FLOAT),
                        I::Call(DECIMAL_TO),
                        I::F64ReinterpretI64,
                    ]);
                    return Ok(Type::Float);
                }
                self.convert(&got, &Type::Float)?;
                return Ok(Type::Float);
            }
            "int" => {
                match self.expr(one()?)? {
                    Type::Int => {}
                    Type::Float => self.float_to_int(),
                    Type::Bool => self.emit([I::I64ExtendI32U]),
                    Type::Decimal => {
                        let d = self.temp("decimal", ValType::I32);
                        self.emit([
                            I::LocalTee(d),
                            I::I32Const(decimal::INT_FITS),
                            I::Call(DECIMAL_TO),
                            I::I64Eqz,
                        ]);
                        self.raise_if(OVERFLOW, "decimal too large to convert to int");
                        self.emit([
                            I::LocalGet(d),
                            I::I32Const(decimal::TO_INT),
                            I::Call(DECIMAL_TO),
                        ]);
                    }
                    other => return Err(format!("can't make an int from {other}").into()),
                }
                return Ok(Type::Int);
            }
            _ => {}
        }
        let (sigs, host) = (self.sigs, self.host);
        if let Some(f) = host.find(&name.id) {
            self.note(name, || describe_host(f, 0, None));
            let ret = self.call_host(f, None, &call.arguments)?;
            self.note(name, || describe_host(f, 0, Some(&ret)));
            return Ok(ret);
        }
        let sig = sigs
            .get(name.id.as_str())
            .ok_or(format!("unknown function `{}`", name.id))?;
        self.note(name, || describe_own(sig, 0));
        self.call_sig(name.id.as_str(), sig, 0, &call.arguments)
    }

    fn no_keywords(name: &str, args: &ruff_python_ast::Arguments) -> Result<()> {
        if let Some(keyword) = args.keywords.first() {
            return Err(format!("`{name}` takes no keyword arguments").into()).at(keyword);
        }
        Ok(())
    }

    fn no_arguments(name: &str, args: &ruff_python_ast::Arguments) -> Result<()> {
        if !args.is_empty() {
            return Err(format!("`{name}` takes no arguments").into()).at(args);
        }
        Ok(())
    }

    /// Calls a function of the program's with `args`, after `skip` arguments
    /// already on the stack.
    fn call_sig(
        &mut self,
        name: &str,
        sig: &Sig,
        skip: usize,
        args: &ruff_python_ast::Arguments,
    ) -> Result<Type> {
        let params: Vec<_> = sig
            .names
            .iter()
            .zip(&sig.params)
            .zip(&sig.defaults)
            .skip(skip)
            .map(|((name, ty), default)| (name.as_str(), ty, default.as_ref()))
            .collect();
        for (arg, (_, ty, _)) in self
            .bind(name, &params, &|_| false, args)?
            .into_iter()
            .zip(&params)
        {
            self.argument(arg, ty)?;
        }
        self.emit([I::Call(sig.index)]);
        Ok(sig.ret.clone())
    }

    /// Matches a call's arguments to `params`: each one's name, type and
    /// default, and whether it needs a keyword. Keywords in another order than the parameters are evaluated
    /// here, as Python evaluates arguments in the order they are written.
    fn bind<'e>(
        &mut self,
        what: &str,
        params: &[(&str, &Type, Option<&'e Value>)],
        needs_keyword: &dyn Fn(&str) -> bool,
        args: &'e ruff_python_ast::Arguments,
    ) -> Result<Vec<Arg<'e>>> {
        let positional: Vec<_> = (0..params.len())
            .filter(|i| !needs_keyword(params[*i].0))
            .collect();
        if let Some(extra) = args.args.get(positional.len()) {
            let message = match positional.len() {
                n if n == params.len() => {
                    return Err(format!("`{what}` takes {n} arguments").into());
                }
                0 => format!("`{what}` only takes keyword arguments"),
                n => format!("`{what}` takes {n} arguments without a keyword"),
            };
            return Err(message.into()).at(extra);
        }
        let mut written: Vec<(usize, &Expr)> = positional.into_iter().zip(&args.args).collect();
        for kw in &args.keywords {
            let name = kw.arg.as_ref().ok_or("`**` is not supported")?;
            let i = params
                .iter()
                .position(|(n, ..)| *n == name.as_str())
                .ok_or(format!("`{what}` has no argument `{name}`").into())
                .at(kw)?;
            if written.iter().any(|(j, _)| *j == i) {
                return Err(format!("`{name}` is given twice").into()).at(kw);
            }
            written.push((i, &kw.value));
        }
        let in_order = written.is_sorted_by_key(|(i, _)| *i);
        let mut given: Vec<_> = params
            .iter()
            .map(|(_, _, default)| default.map(Arg::Default))
            .collect();
        for (i, e) in written {
            given[i] = Some(if in_order {
                Arg::Expr(e)
            } else {
                let ty = params[i].1;
                self.expect(e, ty)?;
                let at = self.hold(ty.val());
                self.emit([I::LocalSet(at)]);
                Arg::Local(at)
            });
        }
        given
            .into_iter()
            .zip(params)
            .map(|(arg, (name, ..))| arg.ok_or(format!("`{what}` needs `{name}`").into()))
            .collect()
    }

    /// Leaves an argument's value as a `ty`.
    fn argument(&mut self, arg: Arg, ty: &Type) -> Result<()> {
        match arg {
            Arg::Expr(e) => self.expect(e, ty),
            Arg::Local(at) => {
                self.emit([I::LocalGet(at)]);
                Ok(())
            }
            Arg::Default(value) => self.constant(value, ty),
        }
    }
}
