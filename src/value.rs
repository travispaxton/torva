use std::fmt;
use std::sync::Arc;

pub type TaskId = u64;

/// Strings are immutable, so fibers share them instead of copying.
pub type Str = Arc<String>;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Value {
    #[default]
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Str),
    Task(TaskId),
    Error(ErrorKind),
    /// A list passed between the host and a program. Inside a fiber, lists live
    /// in its heap; these copies are what crosses between fibers and the host.
    List(Arc<Vec<Value>>),
    /// A map passed between the host and a program, in insertion order.
    Map(Arc<Vec<(Value, Value)>>),
    /// A record passed between the host and a program.
    Record(Arc<RecordValue>),
    /// An object in the running fiber's heap. It never leaves that fiber: what
    /// crosses to another fiber or the host is a copy.
    #[doc(hidden)]
    Ref(u32),
}

impl Value {
    /// Whether the value owns nothing, so dropping it does nothing.
    #[inline(always)]
    pub(crate) fn is_scalar(&self) -> bool {
        !matches!(
            self,
            Value::Str(_) | Value::List(_) | Value::Map(_) | Value::Record(_)
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecordValue {
    pub name: String,
    pub fields: Vec<(String, Value)>,
}

// Registers are copied on every move and call; keep them two words.
const _: () = assert!(size_of::<Value>() == 16);

/// What an operation raises: the error kind and its description.
pub type Fault = (ErrorKind, String);

fn overflow() -> Fault {
    (ErrorKind::Overflow, "integer overflow".into())
}

fn division_by_zero() -> Fault {
    (ErrorKind::DivisionByZero, "division by zero".into())
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Nil => "nil",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::Task(_) => "task",
            Value::Error(_) => "error",
            Value::List(_) => "list",
            Value::Map(_) => "map",
            Value::Record(_) => "record",
            Value::Ref(_) => "object",
        }
    }

    fn mismatch(&self, verb: &str, other: &Value) -> Fault {
        (
            ErrorKind::TypeError,
            format!(
                "cannot {verb} {} and {}",
                self.type_name(),
                other.type_name()
            ),
        )
    }

    /// Both operands as floats when at least one is a float and neither is non-numeric.
    fn floats(&self, other: &Value) -> Option<(f64, f64)> {
        match (self, other) {
            (Value::Float(a), Value::Float(b)) => Some((*a, *b)),
            (Value::Int(a), Value::Float(b)) => Some((*a as f64, *b)),
            (Value::Float(a), Value::Int(b)) => Some((*a, *b as f64)),
            _ => None,
        }
    }

    #[inline]
    pub fn add(&self, other: &Value) -> Result<Value, Fault> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => {
                a.checked_add(*b).map(Value::Int).ok_or_else(overflow)
            }
            (Value::Str(a), Value::Str(b)) => {
                let mut joined = String::with_capacity(a.len() + b.len());
                joined.push_str(a);
                joined.push_str(b);
                Ok(Value::Str(Arc::new(joined)))
            }
            _ => match self.floats(other) {
                Some((a, b)) => Ok(Value::Float(a + b)),
                None => Err(self.mismatch("add", other)),
            },
        }
    }

    #[inline]
    pub fn sub(&self, other: &Value) -> Result<Value, Fault> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => {
                a.checked_sub(*b).map(Value::Int).ok_or_else(overflow)
            }
            _ => match self.floats(other) {
                Some((a, b)) => Ok(Value::Float(a - b)),
                None => Err(self.mismatch("subtract", other)),
            },
        }
    }

    #[inline]
    pub fn mul(&self, other: &Value) -> Result<Value, Fault> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => {
                a.checked_mul(*b).map(Value::Int).ok_or_else(overflow)
            }
            _ => match self.floats(other) {
                Some((a, b)) => Ok(Value::Float(a * b)),
                None => Err(self.mismatch("multiply", other)),
            },
        }
    }

    /// Integers truncate toward zero; dividing by zero raises for floats too.
    #[inline]
    pub fn div(&self, other: &Value) -> Result<Value, Fault> {
        match (self, other) {
            (Value::Int(_), Value::Int(0)) => Err(division_by_zero()),
            (Value::Int(a), Value::Int(b)) => {
                a.checked_div(*b).map(Value::Int).ok_or_else(overflow)
            }
            _ => match self.floats(other) {
                Some((_, 0.0)) => Err(division_by_zero()),
                Some((a, b)) => Ok(Value::Float(a / b)),
                None => Err(self.mismatch("divide", other)),
            },
        }
    }

    /// The remainder takes the sign of the dividend.
    #[inline]
    pub fn rem(&self, other: &Value) -> Result<Value, Fault> {
        match (self, other) {
            (Value::Int(_), Value::Int(0)) => Err(division_by_zero()),
            (Value::Int(a), Value::Int(b)) => {
                a.checked_rem(*b).map(Value::Int).ok_or_else(overflow)
            }
            _ => match self.floats(other) {
                Some((_, 0.0)) => Err(division_by_zero()),
                Some((a, b)) => Ok(Value::Float(a % b)),
                None => Err(self.mismatch("divide", other)),
            },
        }
    }

    pub fn neg(&self) -> Result<Value, Fault> {
        match self {
            Value::Int(a) => a.checked_neg().map(Value::Int).ok_or_else(overflow),
            Value::Float(a) => Ok(Value::Float(-a)),
            _ => Err((
                ErrorKind::TypeError,
                format!("cannot negate {}", self.type_name()),
            )),
        }
    }

    #[inline]
    pub fn less(&self, other: &Value) -> Result<bool, Fault> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => Ok(a < b),
            (Value::Str(a), Value::Str(b)) => Ok(a < b),
            _ => match self.floats(other) {
                Some((a, b)) => Ok(a < b),
                None => Err(self.mismatch("compare", other)),
            },
        }
    }

    /// Like `==`, except that an int equals the float with the same value.
    #[inline]
    pub fn equals(&self, other: &Value) -> bool {
        match self.floats(other) {
            Some((a, b)) => a == b,
            None => self == other,
        }
    }

    pub fn to_int(&self) -> Result<Value, Fault> {
        match self {
            Value::Int(_) => Ok(self.clone()),
            Value::Bool(b) => Ok(Value::Int(i64::from(*b))),
            // `as` saturates, so check the range first.
            Value::Float(f) if f.is_finite() && *f >= -(2f64.powi(63)) && *f < 2f64.powi(63) => {
                Ok(Value::Int(*f as i64))
            }
            Value::Float(f) => Err((ErrorKind::Overflow, format!("cannot convert {f:?} to int"))),
            Value::Str(s) => s
                .trim()
                .parse()
                .map(Value::Int)
                .map_err(|_| (ErrorKind::ValueError, format!("invalid int {s:?}"))),
            _ => Err((
                ErrorKind::TypeError,
                format!("cannot convert {} to int", self.type_name()),
            )),
        }
    }

    pub fn to_float(&self) -> Result<Value, Fault> {
        match self {
            Value::Float(_) => Ok(self.clone()),
            Value::Int(i) => Ok(Value::Float(*i as f64)),
            Value::Bool(b) => Ok(Value::Float(f64::from(u8::from(*b)))),
            Value::Str(s) => s
                .trim()
                .parse()
                .map(Value::Float)
                .map_err(|_| (ErrorKind::ValueError, format!("invalid float {s:?}"))),
            _ => Err((
                ErrorKind::TypeError,
                format!("cannot convert {} to float", self.type_name()),
            )),
        }
    }

    pub fn to_str(&self) -> Value {
        match self {
            Value::Str(_) => self.clone(),
            _ => Value::Str(Arc::new(self.to_string())),
        }
    }

    /// Counts characters, not bytes.
    pub fn length(&self) -> Result<Value, Fault> {
        match self {
            Value::Str(s) => Ok(Value::Int(s.chars().count() as i64)),
            _ => Err((
                ErrorKind::TypeError,
                format!("{} has no length", self.type_name()),
            )),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Nil => f.write_str("nil"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Int(i) => write!(f, "{i}"),
            // Debug keeps the fraction: `2.0`, not `2`.
            Value::Float(x) => write!(f, "{x:?}"),
            Value::Str(s) => f.write_str(s),
            Value::Task(id) => write!(f, "<task {id}>"),
            Value::Error(kind) => f.write_str(kind.name()),
            Value::List(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    item.quoted(f)?;
                }
                f.write_str("]")
            }
            Value::Map(entries) => {
                f.write_str("{")?;
                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    key.quoted(f)?;
                    f.write_str(": ")?;
                    value.quoted(f)?;
                }
                f.write_str("}")
            }
            Value::Record(record) => {
                write!(f, "{} {{ ", record.name)?;
                for (i, (name, value)) in record.fields.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{name}: ")?;
                    value.quoted(f)?;
                }
                f.write_str(" }")
            }
            Value::Ref(handle) => write!(f, "<object {handle}>"),
        }
    }
}

impl Value {
    /// Writes the value as it appears inside a list, map or record: strings quoted.
    fn quoted(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Str(s) => write!(f, "{:?}", s.as_str()),
            _ => write!(f, "{self}"),
        }
    }
}

macro_rules! error_kinds {
    ($($code:literal $kind:ident)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ErrorKind {
            $($kind,)*
        }

        impl ErrorKind {
            pub fn name(self) -> &'static str {
                match self {
                    $(ErrorKind::$kind => stringify!($kind),)*
                }
            }

            pub fn from_name(name: &str) -> Option<ErrorKind> {
                match name {
                    $(stringify!($kind) => Some(ErrorKind::$kind),)*
                    _ => None,
                }
            }

            pub fn code(self) -> u8 {
                match self {
                    $(ErrorKind::$kind => $code,)*
                }
            }

            pub fn from_code(code: u8) -> Option<ErrorKind> {
                match code {
                    $($code => Some(ErrorKind::$kind),)*
                    _ => None,
                }
            }
        }
    };
}

error_kinds! {
    1 Interrupted
    2 Cancelled
    3 TypeError
    4 DivisionByZero
    5 Overflow
    6 StackOverflow
    7 AlreadyAwaited
    8 ValueError
    9 HostError
    // Raised when a run exceeds its limits; programs cannot catch it.
    10 LimitExceeded
    // A fault inside the VM or a host function, such as a panic.
    11 InternalError
    // A list index out of range, or `pop` on an empty list.
    12 IndexError
    // A key missing from a map.
    13 KeyError
    // Raised when every fiber of a run waits on the run itself, for a task
    // slot or on such a fiber; programs cannot catch it.
    14 Deadlock
}

/// A thrown value plus the description the host sees if nothing catches it.
#[derive(Clone, Debug, PartialEq)]
pub struct Exception {
    pub value: Value,
    pub message: String,
}

impl fmt::Display for Exception {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Exception {}

impl From<bool> for Value {
    fn from(b: bool) -> Value {
        Value::Bool(b)
    }
}

impl From<i64> for Value {
    fn from(i: i64) -> Value {
        Value::Int(i)
    }
}

impl From<f64> for Value {
    fn from(x: f64) -> Value {
        Value::Float(x)
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Value {
        Value::Str(Arc::new(s.to_string()))
    }
}

impl From<String> for Value {
    fn from(s: String) -> Value {
        Value::Str(Arc::new(s))
    }
}
