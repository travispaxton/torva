use std::collections::HashMap;
use std::fmt;

use std::sync::Arc;

use crate::value::{ErrorKind, RecordValue, Str, Value};
use crate::verify;

pub type Reg = u16;

/// What an operand means, which decides how it is read, written and checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Reg,
    Int,
    Bool,
    Count,
    Label,
    Func,
    Error,
    Float,
    /// An index into the program's string table.
    Str,
    /// An index into the program's host imports.
    Host,
    /// An index into the program's type table.
    Type,
    /// An index into the program's record definitions.
    Record,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    Reg(Reg),
    Int(i64),
    Bool(bool),
    Count(u16),
    Label(u32),
    Func(u32),
    Error(ErrorKind),
    Float(f64),
    Str(u32),
    Host(u32),
    Type(u32),
    Record(u32),
}

macro_rules! field_type {
    (Reg) => {
        Reg
    };
    (Int) => {
        i64
    };
    (Bool) => {
        bool
    };
    (Count) => {
        u16
    };
    (Label) => {
        u32
    };
    (Func) => {
        u32
    };
    (Error) => {
        ErrorKind
    };
    (Float) => {
        f64
    };
    (Str) => {
        u32
    };
    (Host) => {
        u32
    };
    (Type) => {
        u32
    };
    (Record) => {
        u32
    };
}

/// The single instruction table: every format and the checker are derived from it.
macro_rules! ops {
    ($($code:literal $name:literal $variant:ident { $($field:ident: $kind:ident),* })*) => {
        #[derive(Clone, Copy, Debug)]
        pub enum Op {
            $($variant { $($field: field_type!($kind)),* },)*
        }

        impl Op {
            pub fn code(&self) -> u8 {
                match self {
                    $(Op::$variant { .. } => $code,)*
                }
            }

            pub fn name(&self) -> &'static str {
                match self {
                    $(Op::$variant { .. } => $name,)*
                }
            }

            /// The operands' names, in the order `args` gives them.
            pub fn fields(&self) -> &'static [&'static str] {
                match self {
                    $(Op::$variant { .. } => &[$(stringify!($field)),*],)*
                }
            }

            pub fn args(&self) -> Vec<Arg> {
                match *self {
                    $(Op::$variant { $($field),* } => vec![$(Arg::$kind($field)),*],)*
                }
            }

            pub fn lookup(name: &str) -> Option<(u8, &'static [Kind])> {
                match name {
                    $($name => Some(($code, &[$(Kind::$kind),*])),)*
                    _ => None,
                }
            }

            pub fn kinds(code: u8) -> Option<&'static [Kind]> {
                match code {
                    $($code => Some(&[$(Kind::$kind),*]),)*
                    _ => None,
                }
            }

            pub fn build(code: u8, args: &[Arg]) -> Option<Op> {
                match code {
                    $($code => {
                        let mut args = args.iter();
                        let op = Op::$variant {
                            $($field: match args.next()? {
                                Arg::$kind(value) => *value,
                                _ => return None,
                            },)*
                        };
                        args.next().is_none().then_some(op)
                    })*
                    _ => None,
                }
            }
        }
    };
}

ops! {
    1 "load_int" LoadInt { dst: Reg, value: Int }
    2 "load_bool" LoadBool { dst: Reg, value: Bool }
    3 "load_nil" LoadNil { dst: Reg }
    4 "move" Move { dst: Reg, src: Reg }
    5 "add" Add { dst: Reg, a: Reg, b: Reg }
    6 "sub" Sub { dst: Reg, a: Reg, b: Reg }
    7 "mul" Mul { dst: Reg, a: Reg, b: Reg }
    8 "div" Div { dst: Reg, a: Reg, b: Reg }
    9 "rem" Rem { dst: Reg, a: Reg, b: Reg }
    10 "neg" Neg { dst: Reg, src: Reg }
    11 "eq" Eq { dst: Reg, a: Reg, b: Reg }
    12 "ne" Ne { dst: Reg, a: Reg, b: Reg }
    13 "lt" Lt { dst: Reg, a: Reg, b: Reg }
    14 "not" Not { dst: Reg, src: Reg }
    15 "jump" Jump { target: Label }
    16 "jump_if" JumpIf { cond: Reg, target: Label }
    17 "jump_unless" JumpUnless { cond: Reg, target: Label }
    18 "call" Call { dst: Reg, func: Func, first: Reg, argc: Count }
    19 "ret" Ret { src: Reg }
    20 "async" Async { dst: Reg, func: Func, first: Reg, argc: Count }
    21 "await" Await { dst: Reg, task: Reg }
    22 "throw" Throw { src: Reg }
    23 "load_error" LoadError { dst: Reg, kind: Error }
    24 "load_float" LoadFloat { dst: Reg, value: Float }
    25 "load_string" LoadString { dst: Reg, value: Str }
    26 "to_int" ToInt { dst: Reg, src: Reg }
    27 "to_float" ToFloat { dst: Reg, src: Reg }
    28 "to_string" ToStr { dst: Reg, src: Reg }
    29 "length" Length { dst: Reg, src: Reg }
    // Typed instructions: the verifier proves their operand types, so they skip
    // the checks the general instructions above make at runtime.
    30 "add_int" AddInt { dst: Reg, a: Reg, b: Reg }
    31 "sub_int" SubInt { dst: Reg, a: Reg, b: Reg }
    32 "mul_int" MulInt { dst: Reg, a: Reg, b: Reg }
    33 "div_int" DivInt { dst: Reg, a: Reg, b: Reg }
    34 "rem_int" RemInt { dst: Reg, a: Reg, b: Reg }
    35 "neg_int" NegInt { dst: Reg, src: Reg }
    36 "lt_int" LtInt { dst: Reg, a: Reg, b: Reg }
    37 "eq_int" EqInt { dst: Reg, a: Reg, b: Reg }
    38 "ne_int" NeInt { dst: Reg, a: Reg, b: Reg }
    39 "add_float" AddFloat { dst: Reg, a: Reg, b: Reg }
    40 "sub_float" SubFloat { dst: Reg, a: Reg, b: Reg }
    41 "mul_float" MulFloat { dst: Reg, a: Reg, b: Reg }
    42 "div_float" DivFloat { dst: Reg, a: Reg, b: Reg }
    43 "rem_float" RemFloat { dst: Reg, a: Reg, b: Reg }
    44 "neg_float" NegFloat { dst: Reg, src: Reg }
    45 "lt_float" LtFloat { dst: Reg, a: Reg, b: Reg }
    46 "eq_float" EqFloat { dst: Reg, a: Reg, b: Reg }
    47 "ne_float" NeFloat { dst: Reg, a: Reg, b: Reg }
    // Typed int instructions whose second operand is a constant.
    48 "add_int_const" AddIntConst { dst: Reg, a: Reg, value: Int }
    49 "sub_int_const" SubIntConst { dst: Reg, a: Reg, value: Int }
    50 "mul_int_const" MulIntConst { dst: Reg, a: Reg, value: Int }
    51 "div_int_const" DivIntConst { dst: Reg, a: Reg, value: Int }
    52 "rem_int_const" RemIntConst { dst: Reg, a: Reg, value: Int }
    53 "lt_int_const" LtIntConst { dst: Reg, a: Reg, value: Int }
    54 "gt_int_const" GtIntConst { dst: Reg, a: Reg, value: Int }
    55 "eq_int_const" EqIntConst { dst: Reg, a: Reg, value: Int }
    56 "ne_int_const" NeIntConst { dst: Reg, a: Reg, value: Int }
    // Calls a function the host provides; the fiber waits until it replies.
    57 "call_host" CallHost { dst: Reg, host: Host, first: Reg, argc: Count }
    // Heap objects. `new_list` takes `count` items from registers `first..`,
    // `new_map` takes `count` key-value pairs, and `new_record` one register
    // per field.
    58 "new_list" NewList { dst: Reg, item: Type, first: Reg, count: Count }
    59 "new_map" NewMap { dst: Reg, key: Type, value: Type, first: Reg, count: Count }
    60 "new_record" NewRecord { dst: Reg, record: Record, first: Reg }
    // `get` and `set` index a list by int or a map by key.
    61 "get" Get { dst: Reg, object: Reg, key: Reg }
    62 "set" Set { object: Reg, key: Reg, value: Reg }
    63 "field" Field { dst: Reg, object: Reg, index: Count }
    64 "set_field" SetField { object: Reg, index: Count, value: Reg }
    65 "append" Append { list: Reg, value: Reg }
    66 "pop" Pop { dst: Reg, list: Reg }
    67 "has" Has { dst: Reg, map: Reg, key: Reg }
    68 "remove" Remove { map: Reg, key: Reg }
    69 "keys" Keys { dst: Reg, map: Reg }
    // Rounds a float to the nearest whole float, halves away from zero.
    70 "round_float" RoundFloat { dst: Reg, src: Reg }
    // Hands string `message` to the VM's logger at `level`: 0 debug, 1 info,
    // 2 warning, 3 error. Does nothing without a logger.
    71 "log" Log { level: Count, message: Reg }
    // `src` as type `result`, which it must be unless it's nil: `T?` to `T`.
    // Throws a TypeError for nil.
    72 "unwrap" Unwrap { dst: Reg, src: Reg, result: Type }
    // Bitwise int instructions. Shifts are bit operations, never overflowing:
    // a count of 64 or more shifts every bit out, and a negative count throws
    // a ValueError.
    73 "and_int" AndInt { dst: Reg, a: Reg, b: Reg }
    74 "or_int" OrInt { dst: Reg, a: Reg, b: Reg }
    75 "xor_int" XorInt { dst: Reg, a: Reg, b: Reg }
    76 "shl_int" ShlInt { dst: Reg, a: Reg, b: Reg }
    77 "shr_int" ShrInt { dst: Reg, a: Reg, b: Reg }
    78 "not_int" NotInt { dst: Reg, src: Reg }
    79 "and_int_const" AndIntConst { dst: Reg, a: Reg, value: Int }
    80 "or_int_const" OrIntConst { dst: Reg, a: Reg, value: Int }
    81 "xor_int_const" XorIntConst { dst: Reg, a: Reg, value: Int }
    82 "shl_int_const" ShlIntConst { dst: Reg, a: Reg, value: Int }
    83 "shr_int_const" ShrIntConst { dst: Reg, a: Reg, value: Int }
    // Rounds a float down or up to a whole float.
    84 "floor_float" FloorFloat { dst: Reg, src: Reg }
    85 "ceil_float" CeilFloat { dst: Reg, src: Reg }
    // Compare two ints, or an int and a constant, and jump if the comparison
    // holds: a comparison and `jump_if` in one instruction.
    86 "jump_lt_int" JumpLtInt { a: Reg, b: Reg, target: Label }
    87 "jump_ge_int" JumpGeInt { a: Reg, b: Reg, target: Label }
    88 "jump_eq_int" JumpEqInt { a: Reg, b: Reg, target: Label }
    89 "jump_ne_int" JumpNeInt { a: Reg, b: Reg, target: Label }
    90 "jump_lt_int_const" JumpLtIntConst { a: Reg, value: Int, target: Label }
    91 "jump_le_int_const" JumpLeIntConst { a: Reg, value: Int, target: Label }
    92 "jump_gt_int_const" JumpGtIntConst { a: Reg, value: Int, target: Label }
    93 "jump_ge_int_const" JumpGeIntConst { a: Reg, value: Int, target: Label }
    94 "jump_eq_int_const" JumpEqIntConst { a: Reg, value: Int, target: Label }
    95 "jump_ne_int_const" JumpNeIntConst { a: Reg, value: Int, target: Label }
}

impl Op {
    /// The target of a conditional jump, which otherwise goes on to the next
    /// instruction.
    pub fn branch(&self) -> Option<u32> {
        match *self {
            Op::JumpIf { target, .. }
            | Op::JumpUnless { target, .. }
            | Op::JumpLtInt { target, .. }
            | Op::JumpGeInt { target, .. }
            | Op::JumpEqInt { target, .. }
            | Op::JumpNeInt { target, .. }
            | Op::JumpLtIntConst { target, .. }
            | Op::JumpLeIntConst { target, .. }
            | Op::JumpGtIntConst { target, .. }
            | Op::JumpGeIntConst { target, .. }
            | Op::JumpEqIntConst { target, .. }
            | Op::JumpNeIntConst { target, .. } => Some(target),
            _ => None,
        }
    }
}

/// A register's static type. `Any` holds any value and is checked at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    Any,
    Nil,
    Bool,
    Int,
    Float,
    Str,
    Error,
    Task(Box<Type>),
    List(Box<Type>),
    Map(Box<Type>, Box<Type>),
    /// A record type: its index in the program's records, and its name.
    Record(u32, Arc<str>),
    /// `T?`: a `T` or nil. `T` is never nil, any or itself optional.
    Optional(Box<Type>),
}

/// The module format this Torva writes and reads. It goes up when the
/// format changes or an instruction's meaning does.
pub(crate) const FORMAT: u64 = 3;

/// Checks a module's format version.
pub(crate) fn check_format(version: u64) -> Result<(), String> {
    if version == FORMAT {
        Ok(())
    } else {
        Err(format!(
            "module format {version} is not the one this Torva reads, {FORMAT}; compile it again"
        ))
    }
}

/// Types nest at most this deep, so reading one can't exhaust the stack.
pub(crate) const MAX_TYPE_DEPTH: usize = 32;

impl Type {
    /// How many levels the type nests: 1 for `int`, 2 for `list[int]`.
    pub(crate) fn depth(&self) -> usize {
        1 + match self {
            Type::Task(t) | Type::List(t) | Type::Optional(t) => t.depth(),
            Type::Map(k, v) => k.depth().max(v.depth()),
            _ => 0,
        }
    }

    /// Reads a type such as `int`, `list[str]`, `map[str,int]` or `task[Point]`;
    /// `record` finds a record type by name.
    pub fn parse(text: &str, record: &dyn Fn(&str) -> Option<u32>) -> Option<Type> {
        Type::parse_at(text, record, 0)
    }

    fn parse_at(text: &str, record: &dyn Fn(&str) -> Option<u32>, depth: usize) -> Option<Type> {
        if depth == MAX_TYPE_DEPTH {
            return None;
        }
        let inner = |prefix: &str| text.strip_prefix(prefix)?.strip_suffix(']');
        let nested = |text: &str| Type::parse_at(text, record, depth + 1).map(Box::new);
        if let Some(value) = text.strip_suffix('?') {
            return Type::optional(*nested(value)?);
        }
        if let Some(result) = inner("task[") {
            return Some(Type::Task(nested(result)?));
        }
        if let Some(item) = inner("list[") {
            return Some(Type::List(nested(item)?));
        }
        if let Some(pair) = inner("map[") {
            // The comma between key and value is the one outside any brackets.
            let mut level = 0;
            let comma = pair.char_indices().find(|&(_, c)| {
                match c {
                    '[' => level += 1,
                    ']' => level -= 1,
                    _ => {}
                }
                c == ',' && level == 0
            })?;
            return Some(Type::Map(
                nested(&pair[..comma.0])?,
                nested(&pair[comma.0 + 1..])?,
            ));
        }
        Some(match text {
            "any" => Type::Any,
            "nil" => Type::Nil,
            "bool" => Type::Bool,
            "int" => Type::Int,
            "float" => Type::Float,
            "str" => Type::Str,
            "error" => Type::Error,
            _ => Type::Record(record(text)?, text.into()),
        })
    }

    /// `T?` for a `T` that can be optional: not nil, any or already optional.
    pub fn optional(value: Type) -> Option<Type> {
        match value {
            Type::Nil | Type::Any | Type::Optional(_) => None,
            value => Some(Type::Optional(Box::new(value))),
        }
    }

    /// Whether a value of this type may go where `slot` is expected: any
    /// value where any is, and a `T` or nil where a `T?` is.
    pub fn fits(&self, slot: &Type) -> bool {
        match slot {
            Type::Any => true,
            Type::Optional(value) => self == slot || *self == Type::Nil || self == &**value,
            _ => self == slot,
        }
    }

    /// Whether `value` can be a default for a parameter of this type: a
    /// scalar of this type, or an empty list or map for a list or map type.
    pub fn takes_default(&self, value: &Value) -> bool {
        match (self, value) {
            (Type::Optional(_), Value::Nil) => true,
            (Type::Optional(inner), value) => inner.takes_default(value),
            (Type::List(_), Value::List(items)) => items.is_empty(),
            (Type::Map(..), Value::Map(entries)) => entries.is_empty(),
            (
                Type::Any,
                Value::Nil | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Str(_),
            ) => true,
            (Type::Nil, Value::Nil)
            | (Type::Bool, Value::Bool(_))
            | (Type::Int, Value::Int(_))
            | (Type::Float, Value::Float(_))
            | (Type::Str, Value::Str(_)) => true,
            _ => false,
        }
    }

    /// Whether this type can key a map.
    pub fn is_key(&self) -> bool {
        matches!(self, Type::Any | Type::Bool | Type::Int | Type::Str)
    }

    /// Checks a value from the host against this type, converting where the
    /// language would: an int to a float, and a map with a record's field
    /// names to that record.
    pub fn coerce(&self, value: Value, records: &[RecordDef]) -> Result<Value, String> {
        self.coerce_at(value, records, 0)
    }

    fn coerce_at(
        &self,
        value: Value,
        records: &[RecordDef],
        depth: usize,
    ) -> Result<Value, String> {
        if depth == MAX_DEPTH {
            return Err("data nested too deeply".into());
        }
        let mismatch = |value: &Value| Err(format!("{}, not {self}", value.type_name()));
        Ok(match (self, value) {
            (_, Value::Ref(_)) => return Err("heap references cannot be passed in".into()),
            // A task's result type isn't known here, and its id may be another run's.
            (_, Value::Task(_)) => return Err("a task, which cannot be passed in".into()),
            (Type::Any, value) => {
                standalone(&value, depth)?;
                value
            }
            (Type::Optional(_), Value::Nil) => Value::Nil,
            (Type::Optional(inner), value) => inner.coerce_at(value, records, depth)?,
            (Type::Float, Value::Int(n)) => Value::Float(n as f64),
            (Type::Nil, v @ Value::Nil)
            | (Type::Bool, v @ Value::Bool(_))
            | (Type::Int, v @ Value::Int(_))
            | (Type::Float, v @ Value::Float(_))
            | (Type::Str, v @ Value::Str(_))
            | (Type::Error, v @ Value::Error(_)) => v,
            (Type::List(item), Value::List(items)) => Value::List(Arc::new(
                items
                    .iter()
                    .map(|v| item.coerce_at(v.clone(), records, depth + 1))
                    .collect::<Result<_, _>>()?,
            )),
            (Type::Map(key, value), Value::Map(entries)) => Value::Map(Arc::new(
                entries
                    .iter()
                    .map(|(k, v)| {
                        Ok((
                            key.coerce_at(k.clone(), records, depth + 1)?,
                            value.coerce_at(v.clone(), records, depth + 1)?,
                        ))
                    })
                    .collect::<Result<_, String>>()?,
            )),
            (Type::Record(index, name), value) => {
                let fields: Vec<(String, Value)> = match value {
                    Value::Record(r) if r.name == **name => r.fields.clone(),
                    Value::Map(entries) => entries
                        .iter()
                        .map(|(k, v)| match k {
                            Value::Str(s) => Ok((s.to_string(), v.clone())),
                            _ => Err(format!("{name} fields are named by strings")),
                        })
                        .collect::<Result<_, String>>()?,
                    value => return mismatch(&value),
                };
                let def = &records[*index as usize];
                if let Some((extra, _)) = fields
                    .iter()
                    .find(|(f, _)| !def.fields.iter().any(|(d, _)| d == f))
                {
                    return Err(format!("{name} has no field {extra}"));
                }
                Value::Record(Arc::new(RecordValue {
                    name: def.name.clone(),
                    fields: def
                        .fields
                        .iter()
                        .map(|(field, t)| {
                            let value = fields
                                .iter()
                                .find(|(f, _)| f == field)
                                .ok_or_else(|| format!("{name} is missing field {field}"))?;
                            Ok((
                                field.clone(),
                                t.coerce_at(value.1.clone(), records, depth + 1)?,
                            ))
                        })
                        .collect::<Result<_, String>>()?,
                }))
            }
            (_, value) => return mismatch(&value),
        })
    }

    /// A type for a register that holds `self` on one path and `other` on
    /// another: `T?` for a `T` and nil (or `T?`), otherwise any.
    pub fn join(&self, other: &Type) -> Type {
        if self == other {
            return self.clone();
        }
        let value = |t: &Type| match t {
            Type::Optional(value) => Some((**value).clone()),
            Type::Nil => None,
            t => Some(t.clone()),
        };
        match (value(self), value(other)) {
            (Some(a), Some(b)) if a == b => Type::optional(a).unwrap_or(Type::Any),
            (Some(a), None) | (None, Some(a)) => Type::optional(a).unwrap_or(Type::Any),
            _ => Type::Any,
        }
    }

    /// Whether every record this type names is one of the first `records`.
    fn valid(&self, records: usize) -> bool {
        match self {
            Type::Task(t) | Type::List(t) => t.valid(records),
            Type::Map(k, v) => k.is_key() && k.valid(records) && v.valid(records),
            Type::Record(index, _) => (*index as usize) < records,
            Type::Optional(value) => {
                !matches!(**value, Type::Nil | Type::Any | Type::Optional(_))
                    && value.valid(records)
            }
            _ => true,
        }
    }
}

/// Host data nested deeper than this is refused.
const MAX_DEPTH: usize = 1_000;

/// Checks that a value passed in as `any` holds no task or heap reference,
/// at any depth.
fn standalone(value: &Value, depth: usize) -> Result<(), String> {
    if depth == MAX_DEPTH {
        return Err("data nested too deeply".into());
    }
    match value {
        Value::Task(_) => Err("a task, which cannot be passed in".into()),
        Value::Ref(_) => Err("heap references cannot be passed in".into()),
        Value::List(items) => items.iter().try_for_each(|v| standalone(v, depth + 1)),
        Value::Map(entries) => entries.iter().try_for_each(|(k, v)| {
            standalone(k, depth + 1)?;
            standalone(v, depth + 1)
        }),
        Value::Record(record) => record
            .fields
            .iter()
            .try_for_each(|(_, v)| standalone(v, depth + 1)),
        _ => Ok(()),
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Any => f.write_str("any"),
            Type::Nil => f.write_str("nil"),
            Type::Bool => f.write_str("bool"),
            Type::Int => f.write_str("int"),
            Type::Float => f.write_str("float"),
            Type::Str => f.write_str("str"),
            Type::Error => f.write_str("error"),
            Type::Task(result) => write!(f, "task[{result}]"),
            Type::List(item) => write!(f, "list[{item}]"),
            Type::Map(key, value) => write!(f, "map[{key},{value}]"),
            Type::Record(_, name) => f.write_str(name),
            Type::Optional(value) => write!(f, "{value}?"),
        }
    }
}

/// A record type: its name, its fields, in order, and whether the host
/// declared it rather than the program.
#[derive(Clone, Debug)]
pub struct RecordDef {
    pub name: String,
    pub fields: Vec<(String, Type)>,
    pub host: bool,
}

/// A library Torva provides, which a host enables at a path it chooses,
/// such as `std.task`, and a module declares at the path it uses.
/// `async` needs `task` declared, and `log` needs `log`; `math` compiles to
/// ordinary instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Library {
    Task,
    Log,
    Math,
}

impl Library {
    pub const ALL: [Library; 3] = [Library::Task, Library::Log, Library::Math];

    pub fn name(self) -> &'static str {
        match self {
            Library::Task => "task",
            Library::Log => "log",
            Library::Math => "math",
        }
    }

    pub fn from_name(name: &str) -> Option<Library> {
        Library::ALL.into_iter().find(|l| l.name() == name)
    }
}

/// Checks a library's path: names joined by dots, `task` or `std.task`.
pub(crate) fn check_library_path(path: &str) -> Result<(), String> {
    if is_path(path) {
        Ok(())
    } else {
        Err(format!("{path:?} is not a library path, like std.task"))
    }
}

/// Checks the libraries a host enables, by path, given its functions'
/// names: each path is a library path that names no host function.
pub(crate) fn check_libraries<'a>(
    paths: impl IntoIterator<Item = &'a String>,
    functions: &dyn Fn(&str) -> bool,
) -> Result<(), String> {
    for path in paths {
        check_library_path(path)?;
        if functions(path) {
            return Err(format!("{path} is both a library and a host function"));
        }
    }
    Ok(())
}

/// What instructions refer to by index, for validating and verifying them.
pub struct Tables<'a> {
    pub libraries: &'a [(String, Library)],
    pub imports: &'a [Import],
    pub functions: &'a [Function],
    pub records: &'a [RecordDef],
    pub types: &'a [Type],
    pub strings: usize,
}

#[derive(Clone)]
pub struct Function {
    pub name: String,
    pub params: Vec<Type>,
    /// Values for the last `defaults.len()` parameters, which a call may
    /// leave out: nil, a bool, number or string, or an empty list or map.
    pub defaults: Vec<Value>,
    pub returns: Type,
    pub registers: u16,
    pub code: Vec<Op>,
    /// Innermost first: the first handler covering a throwing instruction catches it.
    pub handlers: Vec<Handler>,
    /// Source lines, by first instruction, in increasing order of `start`.
    pub lines: Vec<Line>,
}

/// Instructions from `start` up to the next entry's come from source `line`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub start: u32,
    pub line: u32,
}

impl Function {
    /// Where instruction `pc` is, for error messages: its source line if
    /// known, else its index.
    pub fn location(&self, pc: u32) -> String {
        let name = &self.name;
        match self.lines.partition_point(|l| l.start <= pc).checked_sub(1) {
            Some(i) => format!("{name} line {}", self.lines[i].line),
            None => format!("{name} instruction {pc}"),
        }
    }

    /// For each instruction, the instructions from it up to and including
    /// the next jump, call, return or throw: what a fiber entering there
    /// runs before control can go elsewhere, unless an instruction throws.
    pub(crate) fn block_costs(&self) -> Vec<u32> {
        let mut costs = vec![0; self.code.len()];
        let mut cost = 0;
        for (pc, op) in self.code.iter().enumerate().rev() {
            cost = match op {
                Op::Jump { .. } | Op::Call { .. } | Op::Ret { .. } | Op::Throw { .. } => 1,
                _ if op.branch().is_some() => 1,
                _ => cost + 1,
            };
            costs[pc] = cost;
        }
        costs
    }
}

/// Catches anything thrown by instructions `start..end`: the thrown value is
/// stored in `reg` and execution continues at `target`.
#[derive(Clone, Copy, Debug)]
pub struct Handler {
    pub start: u32,
    pub end: u32,
    pub target: u32,
    pub reg: Reg,
}

/// A function the host provides, declared with its types so calls to it can be verified.
#[derive(Clone)]
pub struct Import {
    pub name: String,
    pub params: Vec<Type>,
    pub returns: Type,
}

/// A compiled program, checked once when it is built: every register,
/// jump target and index is in range, and the verifier has proved the types
/// typed instructions rely on. Its fields are private to the crate, so a
/// `Module` can't change after that check. Cloning one is cheap: clones
/// share its contents.
#[derive(Clone)]
pub struct Module(Arc<ModuleData>);

/// A module's contents, which `Module` derefs to within the crate.
pub struct ModuleData {
    /// The libraries it uses, each at the path it imports it from.
    pub(crate) libraries: Vec<(String, Library)>,
    pub(crate) records: Vec<RecordDef>,
    /// Types instructions refer to, such as a new list's item type.
    pub(crate) types: Vec<Type>,
    pub(crate) imports: Vec<Import>,
    pub(crate) functions: Vec<Function>,
    /// String constants, referenced by index from `load_string`.
    pub(crate) strings: Vec<Str>,
    names: HashMap<String, u32>,
}

impl std::ops::Deref for Module {
    type Target = ModuleData;

    fn deref(&self) -> &ModuleData {
        &self.0
    }
}

impl Module {
    pub(crate) fn new(
        libraries: Vec<(String, Library)>,
        records: Vec<RecordDef>,
        types: Vec<Type>,
        imports: Vec<Import>,
        functions: Vec<Function>,
        strings: Vec<Str>,
    ) -> Result<Module, String> {
        for (index, (path, library)) in libraries.iter().enumerate() {
            check_library_path(path)?;
            if libraries[..index].iter().any(|(p, _)| p == path) {
                return Err(format!("duplicate library {path} ({})", library.name()));
            }
        }
        let mut record_names = std::collections::HashSet::new();
        for record in &records {
            let mut fields = std::collections::HashSet::new();
            if !is_path(&record.name) || !record_names.insert(&record.name) {
                return Err(format!("invalid or duplicate record {:?}", record.name));
            }
            for (field, t) in &record.fields {
                if !is_symbol(field) || !fields.insert(field) || !t.valid(records.len()) {
                    return Err(format!("record {}: invalid field {field:?}", record.name));
                }
            }
        }
        let valid = |t: &Type| t.valid(records.len());
        if !types.iter().all(valid)
            || !imports
                .iter()
                .all(|i| i.params.iter().all(valid) && valid(&i.returns))
            || !functions
                .iter()
                .all(|f| f.params.iter().all(valid) && valid(&f.returns))
        {
            return Err("a type names a missing record or has an invalid map key".into());
        }
        let mut seen = std::collections::HashSet::new();
        for import in &imports {
            if !is_import_name(&import.name) || !seen.insert(&import.name) {
                return Err(format!("invalid or duplicate import {:?}", import.name));
            }
        }
        let mut names = HashMap::new();
        for (index, function) in functions.iter().enumerate() {
            if !is_path(&function.name) {
                return Err(format!("invalid function name {:?}", function.name));
            }
            if names.insert(function.name.clone(), index as u32).is_some() {
                return Err(format!("duplicate function {}", function.name));
            }
        }
        let tables = Tables {
            libraries: &libraries,
            imports: &imports,
            functions: &functions,
            records: &records,
            types: &types,
            strings: strings.len(),
        };
        for function in &functions {
            validate(&tables, function)
                .and_then(|()| verify::verify(&tables, function))
                .map_err(|e| format!("{}: {e}", function.name))?;
        }
        Ok(Module(Arc::new(ModuleData {
            libraries,
            records,
            types,
            imports,
            functions,
            strings,
            names,
        })))
    }

    /// Reads a module in the text format.
    pub fn from_text(text: &str) -> Result<Module, String> {
        crate::text::parse(text)
    }

    /// Reads a module in the binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Module, String> {
        crate::binary::decode(bytes)
    }

    pub fn to_text(&self) -> String {
        crate::text::print(self)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        crate::binary::encode(self)
    }

    /// The libraries it uses, each with the path it expects the host to
    /// enable it at.
    pub fn libraries(&self) -> &[(String, Library)] {
        &self.libraries
    }

    /// Its record types, the host's included.
    pub fn records(&self) -> &[RecordDef] {
        &self.records
    }

    /// The names of the functions the module defines.
    pub fn function_names(&self) -> impl Iterator<Item = &str> {
        self.functions.iter().map(|f| f.name.as_str())
    }

    pub(crate) fn record(&self, name: &str) -> Option<u32> {
        self.records
            .iter()
            .position(|r| r.name == name)
            .map(|i| i as u32)
    }

    pub(crate) fn function(&self, name: &str) -> Option<u32> {
        self.names.get(name).copied()
    }
}

/// An import's name: a host function's, `query` or in a library `db.query`,
/// and for a generic host function's use with a record, `db.query[Router]`.
pub fn is_import_name(name: &str) -> bool {
    let (function, record) = match name.strip_suffix(']').map(|n| n.split_once('[')) {
        Some(Some((function, record))) => (function, Some(record)),
        Some(None) => return false,
        None => (name, None),
    };
    check_host_name(function).is_ok() && record.is_none_or(is_path)
}

/// Checks a host function's name: a namespace the host chooses and the
/// function's name, `db.query`, which programs import as `from db import
/// query`.
pub(crate) fn check_host_name(name: &str) -> Result<(), String> {
    if name.contains('.') && is_path(name) {
        Ok(())
    } else {
        Err(format!(
            "{name:?} is not a host function name, like db.query"
        ))
    }
}

/// The host function an import names: `db.query` for `db.query[Router]`.
pub fn import_base(name: &str) -> &str {
    name.split_once('[').map_or(name, |(base, _)| base)
}

/// A function's or record's name: a symbol, or for one from a Torva module,
/// its path and name, `sales.pricing.discount`.
pub fn is_path(name: &str) -> bool {
    name.split('.').all(is_symbol)
}

/// A name the text format can write back unchanged.
pub fn is_symbol(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn validate(t: &Tables, function: &Function) -> Result<(), String> {
    if function.params.len() > usize::from(function.registers) {
        return Err(format!(
            "{} params but only {} registers",
            function.params.len(),
            function.registers
        ));
    }
    if !matches!(
        function.code.last(),
        Some(Op::Ret { .. } | Op::Jump { .. } | Op::Throw { .. })
    ) {
        return Err("must end with ret, jump or throw".into());
    }
    for (pc, op) in function.code.iter().enumerate() {
        check(t, function, op).map_err(|e| format!("instruction {pc} ({}): {e}", op.name()))?;
    }
    let len = function.code.len() as u32;
    for (index, h) in function.handlers.iter().enumerate() {
        if h.start > h.end || h.end > len || h.target >= len || h.reg >= function.registers {
            return Err(format!("handler {index} out of range"));
        }
    }
    let mut next = 0;
    for (index, l) in function.lines.iter().enumerate() {
        if l.start < next || l.start >= len {
            return Err(format!("line entry {index} out of order or range"));
        }
        next = l.start + 1;
    }
    Ok(())
}

fn check(t: &Tables, function: &Function, op: &Op) -> Result<(), String> {
    for arg in op.args() {
        match arg {
            Arg::Reg(r) if r >= function.registers => {
                return Err(format!("register r{r} out of range"));
            }
            Arg::Label(target) if target as usize >= function.code.len() => {
                return Err(format!("jump target {target} out of range"));
            }
            Arg::Func(f) if f as usize >= t.functions.len() => {
                return Err(format!("no function {f}"));
            }
            Arg::Str(i) if i as usize >= t.strings => {
                return Err(format!("no string {i}"));
            }
            Arg::Host(h) if h as usize >= t.imports.len() => {
                return Err(format!("no import {h}"));
            }
            Arg::Type(i) if i as usize >= t.types.len() => {
                return Err(format!("no type {i}"));
            }
            Arg::Record(i) if i as usize >= t.records.len() => {
                return Err(format!("no record {i}"));
            }
            _ => {}
        }
    }
    let needs = match op {
        Op::Async { .. } => Some(Library::Task),
        Op::Log { .. } => Some(Library::Log),
        _ => None,
    };
    if let Some(library) = needs
        && !t.libraries.iter().any(|(_, l)| *l == library)
    {
        return Err(format!(
            "needs library {}, which isn't declared",
            library.name()
        ));
    }
    if let Op::DivIntConst { value: 0, .. } | Op::RemIntConst { value: 0, .. } = op {
        return Err("divides by the constant 0".into());
    }
    if let Op::ShlIntConst { value, .. } | Op::ShrIntConst { value, .. } = *op
        && value < 0
    {
        return Err("shifts by a negative constant".into());
    }
    // Instructions that read a run of registers.
    let window = match *op {
        Op::NewList { first, count, .. } => Some((first, u32::from(count))),
        Op::NewMap { first, count, .. } => Some((first, 2 * u32::from(count))),
        Op::NewRecord { record, first, .. } => {
            Some((first, t.records[record as usize].fields.len() as u32))
        }
        _ => None,
    };
    if let Some((first, count)) = window
        && u32::from(first) + count > u32::from(function.registers)
    {
        return Err(format!("registers r{first}..+{count} out of range"));
    }
    let call = match *op {
        Op::Call {
            func, first, argc, ..
        }
        | Op::Async {
            func, first, argc, ..
        } => {
            let callee = &t.functions[func as usize];
            Some((&callee.name, &callee.params, first, argc))
        }
        Op::CallHost {
            host, first, argc, ..
        } => {
            let callee = &t.imports[host as usize];
            Some((&callee.name, &callee.params, first, argc))
        }
        _ => None,
    };
    if let Some((name, params, first, argc)) = call {
        if usize::from(argc) != params.len() {
            return Err(format!(
                "{name} takes {} arguments, got {argc}",
                params.len()
            ));
        }
        if u32::from(first) + u32::from(argc) > u32::from(function.registers) {
            return Err(format!("arguments r{first}..+{argc} out of range"));
        }
    }
    Ok(())
}
