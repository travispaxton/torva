//! Type checking and code generation, function by function, into the text
//! program format.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::rc::Rc;

use super::syntax::{Catch, Expr, Function, Param, Span, Stmt};
use super::{CompileError, Result, error};
use crate::program::{Library, MAX_TYPE_DEPTH, Type};
use crate::text::{default_text, quote};
use crate::value::{ErrorKind, Value};

use super::{Arg, HostCall, default_value};

/// Where `continue` and `break` go in a loop.
#[derive(Clone)]
struct Loop {
    next: String,
    end: String,
    protected_depth: usize,
}

type Reg = usize;

struct ProtectedBlock {
    start: String,
    start_pc: usize,
    target: String,
    error: Reg,
    ranges: Vec<String>,
    finally: Option<usize>,
}

enum Transfer {
    Jump { depth: usize, target: String },
    Return { value: Reg, ty: Type },
}

struct CleanupRoute {
    entry: String,
    assigned: Assigned,
    transfer: Transfer,
}

/// Built-in functions of one argument: the instruction each compiles to and
/// its result type. Which arguments they accept is checked in `builtin`.
const BUILTINS: &[(&str, &str, Type)] = &[
    ("len", "length", Type::Int),
    ("str", "to_string", Type::Str),
    ("int", "to_int", Type::Int),
    ("float", "to_float", Type::Float),
];

pub fn builtin(name: &str) -> Option<&'static (&'static str, &'static str, Type)> {
    BUILTINS.iter().find(|(n, _, _)| *n == name)
}

fn numeric(t: &Type) -> bool {
    matches!(t, Type::Int | Type::Float)
}

fn is_object(t: &Type) -> bool {
    matches!(t, Type::List(_) | Type::Map(..) | Type::Record(..))
}

/// Whether `a == b` compares an optional: with nil, or with a value or
/// optional of the same type that isn't a list, map or record.
fn optional_equality(a: &Type, b: &Type) -> bool {
    let value = |t: &Type| match t {
        Type::Optional(value) => Some((**value).clone()),
        _ => None,
    };
    match (value(a), value(b)) {
        (None, None) => false,
        (Some(_), None) if *b == Type::Nil => true,
        (None, Some(_)) if *a == Type::Nil => true,
        (Some(v), None) => v == *b && !is_object(&v),
        (None, Some(v)) => v == *a && !is_object(&v),
        (Some(v), Some(w)) => v == w && !is_object(&v),
    }
}

fn verb(op: &str) -> Option<&'static str> {
    Some(match op {
        "+" => "add",
        "-" => "subtract",
        "*" => "multiply",
        "/" | "%" => "divide",
        _ => return None,
    })
}

fn instruction(op: &str) -> &'static str {
    match op {
        "+" => "add",
        "-" => "sub",
        "*" => "mul",
        "/" => "div",
        "%" => "rem",
        "&" => "and",
        "|" => "or",
        "^" => "xor",
        "<<" => "shl",
        ">>" => "shr",
        "==" => "eq",
        "!=" => "ne",
        _ => "lt",
    }
}

/// The value a set stores: `value`, or for a compound assignment like `+=`,
/// `current op value`.
fn compound_value<'a>(
    op: Option<&str>,
    current: impl FnOnce() -> Expr,
    value: &'a Expr,
    line: usize,
) -> std::borrow::Cow<'a, Expr> {
    match op {
        Some(op) => std::borrow::Cow::Owned(Expr::Binary(
            op.to_string(),
            Box::new(current()),
            Box::new(value.clone()),
            Span::at(line),
        )),
        None => std::borrow::Cow::Borrowed(value),
    }
}

fn is_bitwise(op: &str) -> bool {
    matches!(op, "&" | "|" | "^" | "<<" | ">>")
}

fn binary_type(op: &str, a: &Type, b: &Type, line: usize) -> Result<Type> {
    if is_bitwise(op) {
        return match (a, b) {
            (Type::Int, Type::Int) => Ok(Type::Int),
            _ => Err(error(
                line,
                format!("{op} needs int operands, not {a} and {b}"),
            )),
        };
    }
    if let Some(verb) = verb(op) {
        return match (a, b) {
            (Type::Int, Type::Int) => Ok(Type::Int),
            _ if numeric(a) && numeric(b) => Ok(Type::Float),
            (Type::Str, Type::Str) if op == "+" => Ok(Type::Str),
            _ => Err(error(line, format!("cannot {verb} {a} and {b}"))),
        };
    }
    let equality = (op == "==" || op == "!=") && a == b && !is_object(a);
    let optional = |t: &Type| matches!(t, Type::Optional(_));
    if optional(a) || optional(b) {
        if (op == "==" || op == "!=") && optional_equality(a, b) {
            return Ok(Type::Bool);
        }
        return Err(error(line, format!("cannot compare {a} and {b}")));
    }
    if equality || (numeric(a) && numeric(b)) || (*a == Type::Str && *b == Type::Str) {
        return Ok(Type::Bool);
    }
    Err(error(line, format!("cannot compare {a} and {b}")))
}

/// For `x OP k` or `k OP x` with an int literal k: the constant-operand
/// instruction, whether to negate its result, k, and whether k is on the right.
fn constant_plan(
    op: &str,
    left: &Expr,
    right: &Expr,
    fold: bool,
) -> Option<(&'static str, bool, i64, bool)> {
    let right_plan = |op: &str| {
        Some(match op {
            "+" => ("add_int_const", false),
            "-" => ("sub_int_const", false),
            "*" => ("mul_int_const", false),
            "/" => ("div_int_const", false),
            "%" => ("rem_int_const", false),
            "&" => ("and_int_const", false),
            "|" => ("or_int_const", false),
            "^" => ("xor_int_const", false),
            "<<" => ("shl_int_const", false),
            ">>" => ("shr_int_const", false),
            "<" => ("lt_int_const", false),
            ">" => ("gt_int_const", false),
            "<=" => ("gt_int_const", true),
            ">=" => ("lt_int_const", true),
            "==" => ("eq_int_const", false),
            "!=" => ("ne_int_const", false),
            _ => return None,
        })
    };
    let left_plan = |op: &str| {
        Some(match op {
            "+" => ("add_int_const", false),
            "*" => ("mul_int_const", false),
            "&" => ("and_int_const", false),
            "|" => ("or_int_const", false),
            "^" => ("xor_int_const", false),
            "<" => ("gt_int_const", false),
            ">" => ("lt_int_const", false),
            "<=" => ("lt_int_const", true),
            ">=" => ("gt_int_const", true),
            "==" => ("eq_int_const", false),
            "!=" => ("ne_int_const", false),
            _ => return None,
        })
    };
    let literal = |expr| {
        if fold {
            int_literal(expr)
        } else {
            plain_literal(expr)
        }
    };
    match (literal(left), literal(right)) {
        (None, Some(k)) => {
            // Left to the general instruction, which throws when it runs.
            if (matches!(op, "/" | "%") && k == 0) || (matches!(op, "<<" | ">>") && k < 0) {
                return None;
            }
            let (instruction, negate) = right_plan(op)?;
            Some((instruction, negate, k, true))
        }
        (Some(k), None) => {
            let (instruction, negate) = left_plan(op)?;
            Some((instruction, negate, k, false))
        }
        _ => None,
    }
}

/// An int literal, or a negated one.
fn plain_literal(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Int(value, _) => Some(*value),
        Expr::Unary(op, operand, _) if op == "-" => match **operand {
            Expr::Int(value, _) => value.checked_neg(),
            _ => None,
        },
        _ => None,
    }
}

/// The value of an int expression of literals alone. None for one that
/// throws, such as by overflowing, which is left to throw when it runs.
fn int_literal(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Int(value, _) => Some(*value),
        Expr::Unary(op, operand, _) => {
            let value = int_literal(operand)?;
            match op.as_str() {
                "-" => value.checked_neg(),
                "~" => Some(!value),
                _ => None,
            }
        }
        Expr::Binary(op, left, right, _) => {
            let (a, b) = (int_literal(left)?, int_literal(right)?);
            match op.as_str() {
                "+" => a.checked_add(b),
                "-" => a.checked_sub(b),
                "*" => a.checked_mul(b),
                "/" => a.checked_div(b),
                "%" => a.checked_rem(b),
                "&" => Some(a & b),
                "|" => Some(a | b),
                "^" => Some(a ^ b),
                "<<" if b >= 0 => Some(if b < 64 { a << b } else { 0 }),
                ">>" if b >= 0 => Some(a >> b.min(63)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// For `if` and `while` on `a OP b`: the comparison under which to jump
/// past the body, which is the opposite of `op`.
fn opposite(op: &str) -> Option<&'static str> {
    Some(match op {
        "<" => ">=",
        ">" => "<=",
        "<=" => ">",
        ">=" => "<",
        "==" => "!=",
        "!=" => "==",
        _ => return None,
    })
}

/// `op` if it compares, for jumping when the comparison holds.
fn comparison(op: &str) -> Option<&'static str> {
    opposite(op).and_then(opposite)
}

/// Whether `expr` can be compiled twice, as a loop's test at its top and its
/// bottom: it calls nothing, and is small.
fn repeatable(expr: &Expr) -> bool {
    fn size(expr: &Expr) -> Option<usize> {
        match expr {
            Expr::Int(..) | Expr::Float(..) | Expr::Bool(..) | Expr::Nil(_) | Expr::Name(..) => {
                Some(1)
            }
            Expr::Unary(_, operand, _) | Expr::Field(operand, _, _) => Some(size(operand)? + 1),
            Expr::Binary(_, left, right, _) => Some(size(left)? + size(right)? + 1),
            _ => None,
        }
    }
    size(expr).is_some_and(|size| size <= 16)
}

/// `k OP x` as `x OP' k`.
fn mirrored(op: &str) -> &str {
    match op {
        "<" => ">",
        ">" => "<",
        "<=" => ">=",
        ">=" => "<=",
        other => other,
    }
}

fn const_branch(op: &str) -> &'static str {
    match op {
        "<" => "jump_lt_int_const",
        "<=" => "jump_le_int_const",
        ">" => "jump_gt_int_const",
        ">=" => "jump_ge_int_const",
        "==" => "jump_eq_int_const",
        _ => "jump_ne_int_const",
    }
}

/// A record type as the compiler sees it.
pub struct Record {
    pub index: u32,
    pub fields: Vec<(String, Type)>,
}

/// What completion offers: after `value.`, a field, a method, or a
/// library's function; in an import, a library or what it has.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    pub name: String,
    /// Its type, for a field, or its signature: `pop() -> int`.
    pub detail: String,
    /// "field", "method", "function", "constant" or, in an import, "module".
    pub kind: String,
}

/// The members of the value before the dot where completion asked, and
/// what that value is: its type, or the library.
#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub of: String,
    pub members: Vec<Member>,
}

/// A library's functions, for completion after `log.` and the like.
pub fn library_members(library: Library) -> Vec<Member> {
    if library == Library::Math {
        let constants = MATH_CONSTANTS.iter().map(|(name, _)| Member {
            name: name.to_string(),
            detail: "float".into(),
            kind: "constant".into(),
        });
        return constants.chain(functions(&MATH_FUNCTIONS)).collect();
    }
    let functions_of: &[(&str, &str)] = match library {
        Library::Task => &[("start", "start(function, ...args) -> task[T]")],
        Library::Math => &[],
        Library::Log => &[
            ("debug", "debug(value)"),
            ("info", "info(value)"),
            ("warning", "warning(value)"),
            ("error", "error(value)"),
        ],
    };
    functions(functions_of).collect()
}

const MATH_CONSTANTS: [(&str, f64); 3] = [
    ("inf", f64::INFINITY),
    ("pi", std::f64::consts::PI),
    ("e", std::f64::consts::E),
];

const MATH_FUNCTIONS: [(&str, &str); 9] = [
    ("abs", "abs(x)"),
    ("min", "min(a, b)"),
    ("max", "max(a, b)"),
    ("round", "round(x: float) -> int"),
    ("floor", "floor(x: float) -> int"),
    ("ceil", "ceil(x: float) -> int"),
    ("trunc", "trunc(x: float) -> int"),
    ("is_nan", "is_nan(x) -> bool"),
    ("is_finite", "is_finite(x) -> bool"),
];

fn functions<'a>(list: &'a [(&str, &str)]) -> impl Iterator<Item = Member> + 'a {
    list.iter().map(|(name, detail)| Member {
        name: name.to_string(),
        detail: detail.to_string(),
        kind: "function".into(),
    })
}

/// Compiles a program's functions.
pub struct ProgramCompiler {
    pub functions: HashMap<String, Rc<Function>>,
    pub hosts: HashMap<String, Rc<Function>>,
    /// Imported libraries, by the names the program uses, like `task`: the
    /// paths it imports them from, like `std.task`, and what they are.
    pub imports: HashMap<String, (String, Library)>,
    /// Members imported from libraries, by the names the program uses, like
    /// `start` in `from std.task import start`: the name `imports` has
    /// their library by, and their names in it.
    pub members: HashMap<String, (String, String)>,
    pub records: HashMap<String, Record>,
    pub wrappers: Vec<String>,
    /// What each function returns: nil for one that declares no return type.
    returns: HashMap<String, Type>,
    pub output: HashMap<String, String>,
    /// Every call to a host function, for the host to check.
    pub host_calls: Vec<HostCall>,
    /// For editors: instead of stopping at the first error, keep each in
    /// `errors` and go on, and keep each expression's type in `types`.
    pub analyzing: bool,
    pub errors: Vec<CompileError>,
    /// The type of each expression compiled, by its start and end offsets.
    pub types: HashMap<(usize, usize), Type>,
    /// Imports that had an error while analyzing, so errors from using them
    /// would only repeat it.
    pub poisoned: HashSet<String>,
    /// The host's name for each host function the program imports, by the
    /// name the program knows it by: `db.query` for `find` in
    /// `from db import query as find`.
    pub host_names: HashMap<String, String>,
    /// Whether the last error came from using a poisoned name, so isn't kept.
    silenced: bool,
    /// Whether to fold constants, fuse comparisons into branches and test
    /// loops at the bottom. Off only to check that these change no result.
    pub optimize: bool,
}

impl ProgramCompiler {
    /// The library the program imports as `local`, if it does.
    pub fn library(&self, local: &str) -> Option<Library> {
        self.imports.get(local).map(|(_, library)| *library)
    }

    /// The module's name for a host function the program calls by `local`:
    /// `db.query`, or for a generic one's use with a record, `db.query[Router]`.
    pub fn import_name(&self, local: &str) -> String {
        match local.split_once('.') {
            Some((base, record)) => format!("{}[{record}]", self.host_names[base]),
            None => self.host_names[local].clone(),
        }
    }

    pub fn new(
        functions: Vec<Function>,
        imports: HashMap<String, (String, Library)>,
        hosts: HashMap<String, Rc<Function>>,
        records: HashMap<String, Record>,
    ) -> ProgramCompiler {
        let returns = functions
            .iter()
            .map(|f| (f.name.clone(), f.ret.clone().unwrap_or(Type::Nil)))
            .collect();
        ProgramCompiler {
            functions: functions
                .into_iter()
                .map(|f| (f.name.clone(), Rc::new(f)))
                .collect(),
            hosts,
            imports,
            members: HashMap::new(),
            records,
            wrappers: Vec::new(),
            host_calls: Vec::new(),
            returns,
            output: HashMap::new(),
            analyzing: false,
            errors: Vec::new(),
            types: HashMap::new(),
            poisoned: HashSet::new(),
            host_names: HashMap::new(),
            silenced: false,
            optimize: true,
        }
    }

    pub fn compile(&mut self, name: &str) -> Result<()> {
        if self.output.contains_key(name) {
            return Ok(());
        }
        let function = self.functions[name].clone();
        let span = function.span;
        // An error about no expression or statement is about the function.
        let compiled = FunctionCompiler::new(function, self)
            .and_then(|mut compiler| compiler.compile())
            .map_err(|e| e.at(span));
        let text = match compiled {
            Ok(text) => text,
            Err(e) if self.analyzing => {
                self.keep(e);
                String::new()
            }
            Err(e) => return Err(e),
        };
        self.output.insert(name.to_string(), text);
        Ok(())
    }

    /// While analyzing, keeps `error` unless it came from a poisoned name.
    fn keep(&mut self, error: CompileError) {
        if !std::mem::take(&mut self.silenced) {
            self.errors.push(error);
        }
    }

    /// An error from using poisoned `name`, which isn't kept.
    fn silenced(&mut self, line: usize, name: &str) -> CompileError {
        self.silenced = true;
        error(line, format!("{name} had an error"))
    }

    /// The fields or methods a value of type `t` has.
    pub fn members(&self, t: &Type) -> Vec<Member> {
        let method = |name: &str, detail: String| Member {
            name: name.to_string(),
            detail,
            kind: "method".into(),
        };
        match t {
            Type::Record(_, name) => self
                .records
                .get(&**name)
                .map(|record| {
                    record
                        .fields
                        .iter()
                        .map(|(field, ty)| Member {
                            name: field.clone(),
                            detail: ty.to_string(),
                            kind: "field".into(),
                        })
                        .collect()
                })
                .unwrap_or_default(),
            Type::List(item) => {
                let mut methods = vec![
                    method("append", format!("append(item: {item})")),
                    method("pop", format!("pop() -> {item}")),
                ];
                if is_text(item) {
                    methods.push(method("join", "join(separator: str) -> str".into()));
                }
                methods
            }
            Type::Map(key, _) => vec![
                method("has", format!("has(key: {key}) -> bool")),
                method("keys", format!("keys() -> list[{key}]")),
                method("remove", format!("remove(key: {key})")),
            ],
            Type::Task(result) => vec![method("wait", format!("wait() -> {result}"))],
            _ => Vec::new(),
        }
    }

    /// A Torva function that calls host function `host`, so a task can run it:
    /// tasks start Torva functions only.
    fn task_wrapper(&mut self, host: &str) -> String {
        let name = format!("_task_{host}");
        if !self.functions.contains_key(&name) {
            let h = self.hosts[host].clone();
            let args = h
                .params
                .iter()
                .map(|p| Expr::Name(p.name.clone(), Span::at(h.line)))
                .collect();
            let call = Expr::Call(host.to_string(), args, Span::at(h.line));
            let wrapper = Function {
                name: name.clone(),
                params: h.params.clone(),
                ret: h.ret.clone(),
                body: vec![Stmt::Return {
                    value: Some(call),
                    line: h.line,
                }],
                line: h.line,
                span: h.span,
                named: false,
                bindings: Vec::new(),
            };
            self.returns
                .insert(name.clone(), h.ret.clone().unwrap_or(Type::Nil));
            self.functions.insert(name.clone(), Rc::new(wrapper));
            self.wrappers.push(name.clone());
        }
        name
    }

    /// What function `name` returns.
    pub fn known_return(&self, name: &str) -> Option<&Type> {
        self.returns.get(name)
    }
}

/// Which variables are assigned on every path to the current point.
type Assigned = HashSet<String>;

/// Parameters take the first registers, then each local as it is first
/// assigned; temporaries sit above the locals and are freed after each
/// statement. Types are checked as code is generated.
struct FunctionCompiler<'p> {
    function: Rc<Function>,
    program: &'p mut ProgramCompiler,
    locals: HashMap<String, Reg>,
    types: HashMap<String, Type>,
    assigned: Assigned,
    floor: Reg,
    top: Reg,
    registers: Reg,
    lines: Vec<String>,
    /// The source line of the last `(line N)` emitted.
    source_line: usize,
    handlers: Vec<String>,
    labels: usize,
    protected: Vec<ProtectedBlock>,
    cleanup_routes: Vec<Vec<CleanupRoute>>,
    pc: usize,
    /// The loops enclosing the code being compiled, innermost last.
    loops: Vec<Loop>,
    /// What the function returns: nil if it declares no return type.
    return_type: Type,
    /// While analyzing, variables whose assignment had an error.
    poisoned: HashSet<String>,
    /// Whether a statement didn't parse, so whether the function can end
    /// without returning isn't known.
    incomplete: bool,
}

impl<'p> FunctionCompiler<'p> {
    fn new(
        function: Rc<Function>,
        program: &'p mut ProgramCompiler,
    ) -> Result<FunctionCompiler<'p>> {
        let mut locals = HashMap::new();
        let mut types = HashMap::new();
        for param in &function.params {
            if locals.insert(param.name.clone(), locals.len()).is_some() {
                return Err(error(
                    function.line,
                    format!("duplicate parameter {}", param.name),
                ));
            }
            types.insert(param.name.clone(), param.ty.clone());
        }
        let floor = function.params.len();
        Ok(FunctionCompiler {
            assigned: locals.keys().cloned().collect(),
            return_type: function.ret.clone().unwrap_or(Type::Nil),
            function,
            program,
            locals,
            types,
            floor,
            top: floor,
            registers: floor,
            lines: Vec::new(),
            source_line: 0,
            handlers: Vec::new(),
            labels: 0,
            protected: Vec::new(),
            cleanup_routes: Vec::new(),
            pc: 0,
            loops: Vec::new(),
            poisoned: HashSet::new(),
            incomplete: false,
        })
    }

    fn compile(&mut self) -> Result<String> {
        let f = self.function.clone();
        let errors = self.program.errors.len();
        let terminates = self.block(&f.body);
        // Each variable has one type, known once the body is compiled.
        if self.program.analyzing {
            for (name, span) in &f.bindings {
                if let Some(t) = self
                    .types
                    .get(name)
                    .filter(|_| !self.poisoned.contains(name))
                {
                    self.program.types.insert((span.start, span.end), t.clone());
                }
            }
        }
        let terminates = terminates?;
        // After an error, such as in a return, or a statement that didn't
        // parse, whether it can end without returning isn't known.
        if !terminates && self.program.errors.len() == errors && !self.incomplete {
            if self.return_type != Type::Nil {
                return Err(error(
                    f.line,
                    format!("{} can end without returning {}", f.name, self.return_type),
                ));
            }
            let nil = self.temp();
            self.emit(format!("(load_nil r{nil})"));
            self.emit(format!("(ret r{nil})"));
        }
        if self.registers > usize::from(u16::MAX) {
            return Err(error(
                f.line,
                format!("{} needs too many registers", f.name),
            ));
        }
        let params: String = f.params.iter().map(|p| format!(" {}", p.ty)).collect();
        let defaults: Vec<String> = f
            .params
            .iter()
            .filter_map(|p| Some(default_text(&default_value(p.default.as_ref()?, &p.ty))))
            .collect();
        let defaults = if defaults.is_empty() {
            String::new()
        } else {
            format!(" (defaults {})", defaults.join(" "))
        };
        let mut out = format!(
            "(func {} (params{params}){defaults} (returns {}) (registers {})",
            f.name, self.return_type, self.registers
        );
        for line in self.lines.iter().chain(&self.handlers) {
            let _ = write!(out, "\n  {line}");
        }
        out.push_str(")\n");
        Ok(out)
    }

    fn emit(&mut self, line: String) {
        self.pc += 1;
        self.lines.push(line);
    }

    fn label(&mut self, kind: &str) -> String {
        self.labels += 1;
        format!("{kind}_{}", self.labels)
    }

    fn place(&mut self, label: &str) {
        self.lines.push(format!("(label {label})"));
    }

    fn temp(&mut self) -> Reg {
        let register = self.top;
        self.top += 1;
        self.registers = self.registers.max(self.top);
        register
    }

    fn free(&mut self) {
        self.top = self.floor;
    }

    /// A register no later temporary reuses. Only valid between statements.
    fn local(&mut self) -> Reg {
        let register = self.temp();
        self.floor = self.top;
        register
    }

    /// Checks that `actual` fits where `wanted` is expected, converting an int
    /// to a float in place.
    fn convert(
        &mut self,
        register: Reg,
        actual: &Type,
        wanted: &Type,
        line: usize,
        what: &str,
    ) -> Result<()> {
        if actual == wanted {
            return Ok(());
        }
        if *actual == Type::Int && *wanted == Type::Float {
            self.emit(format!("(to_float r{register} r{register})"));
            return Ok(());
        }
        // A T or nil can go where a T? is wanted, as is.
        if let Type::Optional(value) = wanted {
            if *actual == Type::Nil || actual == &**value {
                return Ok(());
            }
            if *actual == Type::Int && **value == Type::Float {
                self.emit(format!("(to_float r{register} r{register})"));
                return Ok(());
            }
        }
        // Every value carries its type, so any value can go where any is wanted.
        if *wanted == Type::Any {
            return Ok(());
        }
        Err(error(
            line,
            format!("{what} must be {wanted}, not {actual}"),
        ))
    }

    /// Evaluates `value` into a register this code owns, converted to `wanted`.
    fn converted(&mut self, value: &Expr, wanted: &Type, line: usize, what: &str) -> Result<Reg> {
        let register = self.temp();
        let (_, actual) = self.expr(value, Some(register), Some(wanted))?;
        self.convert(register, &actual, wanted, line, what)?;
        Ok(register)
    }

    /// `register` as a float, converting an int into a new temporary.
    fn widen(&mut self, register: Reg, t: &Type) -> Reg {
        if *t != Type::Int {
            return register;
        }
        let converted = self.temp();
        self.emit(format!("(to_float r{converted} r{register})"));
        converted
    }

    fn begin_protected(&mut self, target: &str, error: Reg, finally: Option<usize>) {
        let start = self.label("protected");
        self.place(&start);
        self.protected.push(ProtectedBlock {
            start,
            start_pc: self.pc,
            target: target.to_owned(),
            error,
            ranges: Vec::new(),
            finally,
        });
    }

    fn end_protected_range(&mut self) -> ProtectedBlock {
        let mut block = self.protected.pop().expect("protected block");
        if block.start_pc < self.pc {
            let end = self.label("protected_end");
            self.place(&end);
            block.ranges.push(format!(
                "(handler {} {end} {} r{})",
                block.start, block.target, block.error
            ));
        }
        block
    }

    // Route exits through the nearest cleanup outside its protected range.
    // Cleanup dispatch handles any remaining enclosing scopes.
    fn exit_protected(&mut self, transfer: Transfer) {
        let depth = match &transfer {
            Transfer::Jump { depth, .. } => *depth,
            Transfer::Return { .. } => 0,
        };
        let mut exited = Vec::new();
        let mut cleanup = None;
        while self.protected.len() > depth && cleanup.is_none() {
            let block = self.end_protected_range();
            cleanup = block.finally;
            exited.push(block);
        }
        if let Some(cleanup) = cleanup {
            let entry = self.label("leave_try");
            self.emit(format!("(jump {entry})"));
            self.cleanup_routes[cleanup].push(CleanupRoute {
                entry,
                assigned: self.assigned.clone(),
                transfer,
            });
        } else {
            match transfer {
                Transfer::Jump { target, .. } => self.emit(format!("(jump {target})")),
                Transfer::Return { value, .. } => self.emit(format!("(ret r{value})")),
            }
        }
        // Subsequent code may be reached by a different branch inside the
        // original try. Resume its protection at the current instruction.
        for mut block in exited.into_iter().rev() {
            block.start = self.label("protected");
            block.start_pc = self.pc;
            self.place(&block.start);
            self.protected.push(block);
        }
    }

    /// Compiles statements; returns whether they always return or throw.
    fn block(&mut self, body: &[Stmt]) -> Result<bool> {
        let mut terminated = false;
        for (index, stmt) in body.iter().enumerate() {
            let compiled = self.statement(stmt);
            self.free();
            let terminates = match compiled {
                Ok(terminates) => terminates,
                Err(e) if self.program.analyzing => {
                    // Keep going, past the error, and quietly past uses of
                    // what the statement would have assigned.
                    self.program.keep(e);
                    self.poison(stmt);
                    false
                }
                Err(e) => return Err(e),
            };
            if terminates && !terminated {
                terminated = true;
                if let Some(next) = body.get(index + 1) {
                    let unreachable = error(next.line(), "unreachable code");
                    if !self.program.analyzing {
                        return Err(unreachable);
                    }
                    self.program.keep(unreachable);
                }
            }
        }
        Ok(terminated)
    }

    /// Marks what `stmt`, which had an error, would have assigned.
    fn poison(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Assign { name, .. } => {
                self.poisoned.insert(name.clone());
            }
            Stmt::Partial { assigns, .. } => self.poisoned.extend(assigns.iter().cloned()),
            _ => {}
        }
    }

    /// Merges paths that rejoin: a variable stays assigned only if every path
    /// that falls through assigned it. Returns whether no path falls through.
    fn branches(&mut self, paths: Vec<(bool, Assigned)>) -> bool {
        let mut through = paths.into_iter().filter(|(t, _)| !t).map(|(_, a)| a);
        match through.next() {
            None => true,
            Some(first) => {
                self.assigned =
                    through.fold(first, |acc, a| acc.intersection(&a).cloned().collect());
                false
            }
        }
    }

    fn statement(&mut self, stmt: &Stmt) -> Result<bool> {
        // An error about the statement, like a value of the wrong type, is
        // about its value.
        let value = match stmt {
            Stmt::Assign { value, .. }
            | Stmt::SetIndex { value, .. }
            | Stmt::SetField { value, .. }
            | Stmt::Return {
                value: Some(value), ..
            }
            | Stmt::Throw { value, .. }
            | Stmt::Expr(value, _) => Some(value),
            Stmt::If { cond, .. } | Stmt::While { cond, .. } => Some(cond),
            Stmt::For { list, .. } => Some(list),
            _ => None,
        };
        let compiled = self.statement_at(stmt);
        match value {
            Some(value) => compiled.map_err(|e| e.at(value.span())),
            None => compiled,
        }
    }

    fn statement_at(&mut self, stmt: &Stmt) -> Result<bool> {
        if stmt.line() != self.source_line {
            self.source_line = stmt.line();
            self.lines.push(format!("(line {})", self.source_line));
        }
        match stmt {
            Stmt::Assign {
                name,
                value,
                line,
                annotation,
            } => {
                self.assign(name, value, *line, annotation.as_ref())?;
                Ok(false)
            }
            Stmt::SetIndex {
                object,
                key,
                op,
                value,
                line,
            } => {
                let (object, t) = self.expr(object, None, None)?;
                let (key_type, value_type) = match &t {
                    Type::List(item) => (Type::Int, (**item).clone()),
                    Type::Map(k, v) => ((**k).clone(), (**v).clone()),
                    other => return Err(error(*line, format!("cannot index {other}"))),
                };
                let key = self.converted(key, &key_type, *line, "the index")?;
                // `object[key] += value` reads the entry from the same object
                // and key, evaluated once.
                let current = || {
                    let object = Expr::Evaluated(object, t.clone());
                    let key = Expr::Evaluated(key, key_type.clone());
                    Expr::Index(Box::new(object), Box::new(key), Span::at(*line))
                };
                let value = compound_value(op.as_deref(), current, value, *line);
                let value = self.converted(&value, &value_type, *line, "the value")?;
                self.emit(format!("(set r{object} r{key} r{value})"));
                Ok(false)
            }
            Stmt::SetField {
                object,
                field,
                op,
                value,
                line,
            } => {
                let (object, t) = self.expr(object, None, None)?;
                let (index, field_type) = self.field(&t, field, *line)?;
                let current = || {
                    let object = Expr::Evaluated(object, t.clone());
                    Expr::Field(Box::new(object), field.clone(), Span::at(*line))
                };
                let value = compound_value(op.as_deref(), current, value, *line);
                let value = self.converted(&value, &field_type, *line, field)?;
                self.emit(format!("(set_field r{object} {index} r{value})"));
                Ok(false)
            }
            Stmt::If {
                cond,
                then,
                otherwise,
                line,
            } => self.if_statement(cond, then, otherwise, *line),
            Stmt::While { cond, body, line } => {
                let (start, end) = (self.label("while"), self.label("end"));
                let before = self.assigned.clone();
                if !self.program.optimize {
                    self.place(&start);
                    self.jump_when(cond, false, *line, &end)?;
                    self.free();
                    self.loop_body(body, &start, &end)?;
                    self.emit(format!("(jump {start})"));
                } else if matches!(cond, Expr::Bool(true, _)) {
                    self.place(&start);
                    self.loop_body(body, &start, &end)?;
                    self.emit(format!("(jump {start})"));
                } else if repeatable(cond) {
                    // Tested before the first pass and again at the bottom of
                    // each, so a pass takes one jump, not two. Only for a test
                    // that calls nothing, as compiling it twice would check
                    // a host call twice.
                    let next = self.label("next");
                    self.jump_when(cond, false, *line, &end)?;
                    self.free();
                    self.place(&start);
                    self.loop_body(body, &next, &end)?;
                    self.place(&next);
                    self.source_line = *line;
                    self.lines.push(format!("(line {line})"));
                    self.jump_when(cond, true, *line, &start)?;
                    self.free();
                } else {
                    self.place(&start);
                    self.jump_when(cond, false, *line, &end)?;
                    self.free();
                    self.loop_body(body, &start, &end)?;
                    self.emit(format!("(jump {start})"));
                }
                self.place(&end);
                self.assigned = before;
                Ok(false)
            }
            Stmt::For {
                index,
                item,
                index_at,
                item_at,
                list,
                body,
                line,
            } => {
                let index = index.as_deref().zip(*index_at);
                self.for_statement(index, (item, *item_at), list, body, *line)?;
                Ok(false)
            }
            Stmt::Return { value, line } => {
                self.return_statement(value.as_ref(), *line)?;
                Ok(true)
            }
            Stmt::Break(line) | Stmt::Continue(line) => {
                let is_break = matches!(stmt, Stmt::Break(_));
                let Some(inner) = self.loops.last().cloned() else {
                    let word = if is_break { "break" } else { "continue" };
                    return Err(error(*line, format!("{word} outside a loop")));
                };
                let target = if is_break { inner.end } else { inner.next };
                self.exit_protected(Transfer::Jump {
                    depth: inner.protected_depth,
                    target,
                });
                Ok(true)
            }
            Stmt::Expr(expr, _) => {
                match expr {
                    Expr::Method(receiver, name, args, line) => {
                        self.method(receiver, name, args, line.line, None, false)?;
                    }
                    Expr::Call(name, args, at) if self.program.members.contains_key(name) => {
                        let (library, member) = self.program.members[name].clone();
                        let receiver = Expr::Name(library, *at);
                        self.method(&receiver, &member, args, at.line, None, false)?;
                    }
                    _ => {
                        self.expr(expr, None, None)?;
                    }
                }
                Ok(false)
            }
            Stmt::Throw { value, line } => {
                let (register, t) = self.expr(value, None, None)?;
                if t != Type::Error {
                    return Err(error(*line, format!("can only throw errors, not {t}")));
                }
                self.emit(format!("(throw r{register})"));
                Ok(true)
            }
            Stmt::Try {
                body,
                catches,
                finally,
                ..
            } => self.try_statement(body, catches, finally.as_ref()),
            Stmt::Partial { exprs, .. } => {
                // Only typed, for editors: its statement's error is kept.
                for expr in exprs {
                    let _ = self.type_of(expr, None);
                    self.program.silenced = false;
                }
                self.poison(stmt);
                self.incomplete = true;
                Ok(false)
            }
        }
    }

    /// Compiles `for index, item in list { body }` as the `while` loop it
    /// stands for. The list and its length are read once, so appending to it
    /// in the body doesn't make the loop run longer. Its variables are its
    /// own: there only in its body.
    fn for_statement(
        &mut self,
        index: Option<(&str, Span)>,
        (item, item_at): (&str, Span),
        list: &Expr,
        body: &[Stmt],
        line: usize,
    ) -> Result<()> {
        for name in index.iter().map(|(name, _)| *name).chain([item]) {
            self.check_scoped(name, line)?;
        }
        if index.map(|(name, _)| name) == Some(item) {
            return Err(error(
                line,
                format!("the index and the item are both {item}"),
            ));
        }
        // Hidden locals: the list, its length and the position in it.
        let (items, length, position) = (self.local(), self.local(), self.local());
        let (register, t) = self.expr(list, Some(items), None)?;
        let item_type = match t {
            Type::List(item_type) => *item_type,
            Type::Map(..) => {
                return Err(error(
                    line,
                    format!("cannot loop over {t}; loop over its keys()"),
                ));
            }
            other => {
                return Err(error(
                    line,
                    format!("cannot loop over {other}, only a list"),
                ));
            }
        };
        if register != items {
            self.emit(format!("(move r{items} r{register})"));
        }
        self.free();
        self.emit(format!("(length r{length} r{items})"));
        self.emit(format!("(load_int r{position} 0)"));
        let item_register = self.scoped(item, item_at, &item_type, None);
        let index_register = index.map(|(index, at)| self.scoped(index, at, &Type::Int, None));
        // The test is at the bottom, so a pass round takes one jump, not two.
        let (start, end) = (self.label("for"), self.label("end"));
        if self.program.optimize {
            self.emit(format!("(jump_ge_int r{position} r{length} {end})"));
            self.place(&start);
        } else {
            self.place(&start);
            let more = self.temp();
            self.emit(format!("(lt_int r{more} r{position} r{length})"));
            self.emit(format!("(jump_unless r{more} {end})"));
            self.free();
        }
        self.emit(format!("(get r{item_register} r{items} r{position})"));
        if let Some(index_register) = index_register {
            self.emit(format!("(move r{index_register} r{position})"));
        }
        // Like a while loop's body, it might not run, so what it assigns,
        // the loop variables included, isn't assigned after it.
        let before = self.assigned.clone();
        let next = self.label("next");
        let result = self.loop_body(body, &next, &end);
        self.place(&next);
        self.emit(format!("(add_int_const r{position} r{position} 1)"));
        if self.program.optimize {
            self.emit(format!("(jump_lt_int r{position} r{length} {start})"));
        } else {
            self.emit(format!("(jump {start})"));
        }
        self.place(&end);
        self.assigned = before;
        for (name, _) in index.into_iter().chain([(item, item_at)]) {
            self.unscope(name);
        }
        result
    }

    /// A loop's body, where `continue` jumps to `next` and `break` to `end`.
    fn loop_body(&mut self, body: &[Stmt], next: &str, end: &str) -> Result<()> {
        self.loops.push(Loop {
            next: next.to_string(),
            end: end.to_string(),
            protected_depth: self.protected.len(),
        });
        let result = self.block(body);
        self.loops.pop();
        result.map(|_| ())
    }

    /// Refuses a loop or catch variable named like one already there, so a
    /// block's own variable never hides another.
    fn check_scoped(&self, name: &str, line: usize) -> Result<()> {
        if self.program.imports.contains_key(name) {
            return Err(error(line, format!("cannot assign to imported {name}")));
        }
        if self.types.contains_key(name) {
            return Err(error(line, format!("{name} is already a variable")));
        }
        Ok(())
    }

    /// Declares a loop or catch variable, assigned, in `register` or a new
    /// one, until `unscope` ends it.
    fn scoped(&mut self, name: &str, at: Span, t: &Type, register: Option<Reg>) -> Reg {
        let register = register.unwrap_or_else(|| self.local());
        self.locals.insert(name.to_string(), register);
        self.types.insert(name.to_string(), t.clone());
        self.assigned.insert(name.to_string());
        if self.program.analyzing {
            self.program.types.insert((at.start, at.end), t.clone());
        }
        register
    }

    /// Ends a loop or catch variable at the end of its block.
    fn unscope(&mut self, name: &str) {
        self.locals.remove(name);
        self.types.remove(name);
        self.assigned.remove(name);
    }

    fn assign(
        &mut self,
        name: &str,
        value: &Expr,
        line: usize,
        annotation: Option<&Type>,
    ) -> Result<()> {
        if self.program.imports.contains_key(name) {
            return Err(error(line, format!("cannot assign to imported {name}")));
        }
        if let Some(wanted) = self.types.get(name).cloned() {
            if annotation.is_some() {
                return Err(error(line, format!("{name} is already declared")));
            }
            let register = self.locals[name];
            let (_, actual) = self.expr(value, Some(register), Some(&wanted))?;
            self.convert(register, &actual, &wanted, line, name)?;
        } else {
            let register = self.local();
            let (_, actual) = self.expr(value, Some(register), annotation)?;
            if annotation.is_none() && actual == Type::Nil {
                return Err(error(
                    line,
                    format!("cannot infer the type of {name} from nil"),
                ));
            }
            let wanted = annotation.cloned().unwrap_or(actual.clone());
            self.convert(register, &actual, &wanted, line, name)?;
            self.locals.insert(name.to_string(), register);
            self.types.insert(name.to_string(), wanted);
        }
        self.assigned.insert(name.to_string());
        Ok(())
    }

    fn condition(&mut self, cond: &Expr, line: usize) -> Result<Reg> {
        let (register, t) = self.expr(cond, None, None)?;
        if t != Type::Bool {
            return Err(error(line, format!("condition must be bool, not {t}")));
        }
        Ok(register)
    }

    /// Jumps to `label` if `cond` is `holds`, comparing ints and jumping in
    /// one instruction where it can.
    fn jump_when(&mut self, cond: &Expr, holds: bool, line: usize, label: &str) -> Result<()> {
        let general = if holds { "jump_if" } else { "jump_unless" };
        let fused = match cond {
            Expr::Binary(op, left, right, _) if self.program.optimize => {
                let jump = if holds { comparison(op) } else { opposite(op) };
                jump.map(|jump| (op, left, right, jump))
            }
            _ => None,
        };
        let Some((op, left, right, jump)) = fused else {
            let cond = self.condition(cond, line)?;
            self.emit(format!("({general} r{cond} {label})"));
            return Ok(());
        };
        // Each operand is compiled once, then compared here if both are
        // ints, or else as `binary` would.
        let (left, right) = match (int_literal(left), int_literal(right)) {
            (None, Some(k)) => {
                let (x, t) = self.expr(left, None, None)?;
                if t == Type::Int {
                    self.emit(format!("({} r{x} {k} {label})", const_branch(jump)));
                    return Ok(());
                }
                (Expr::Evaluated(x, t), (**right).clone())
            }
            (Some(k), None) => {
                let (x, t) = self.expr(right, None, None)?;
                if t == Type::Int {
                    let jump = const_branch(mirrored(jump));
                    self.emit(format!("({jump} r{x} {k} {label})"));
                    return Ok(());
                }
                ((**left).clone(), Expr::Evaluated(x, t))
            }
            _ => {
                let (a, ta) = self.expr(left, None, None)?;
                let (b, tb) = self.expr(right, None, None)?;
                if ta == Type::Int && tb == Type::Int {
                    let (instruction, a, b) = match jump {
                        "<" => ("jump_lt_int", a, b),
                        ">" => ("jump_lt_int", b, a),
                        ">=" => ("jump_ge_int", a, b),
                        "<=" => ("jump_ge_int", b, a),
                        "==" => ("jump_eq_int", a, b),
                        _ => ("jump_ne_int", a, b),
                    };
                    self.emit(format!("({instruction} r{a} r{b} {label})"));
                    return Ok(());
                }
                (Expr::Evaluated(a, ta), Expr::Evaluated(b, tb))
            }
        };
        let (cond, _) = self.binary(op, &left, &right, line, None)?;
        self.emit(format!("({general} r{cond} {label})"));
        Ok(())
    }

    fn if_statement(
        &mut self,
        cond: &Expr,
        then: &[Stmt],
        otherwise: &[Stmt],
        line: usize,
    ) -> Result<bool> {
        let (otherwise_label, end) = (self.label("else"), self.label("end"));
        self.jump_when(cond, false, line, &otherwise_label)?;
        self.free();
        let before = self.assigned.clone();
        let then_terminates = self.block(then)?;
        let then_assigned = std::mem::replace(&mut self.assigned, before.clone());
        if otherwise.is_empty() {
            self.place(&otherwise_label);
            return Ok(self.branches(vec![(then_terminates, then_assigned), (false, before)]));
        }
        if !then_terminates {
            self.emit(format!("(jump {end})"));
        }
        self.place(&otherwise_label);
        let otherwise_terminates = self.block(otherwise)?;
        if !then_terminates {
            self.place(&end);
        }
        let otherwise_assigned = self.assigned.clone();
        Ok(self.branches(vec![
            (then_terminates, then_assigned),
            (otherwise_terminates, otherwise_assigned),
        ]))
    }

    fn return_statement(&mut self, value: Option<&Expr>, line: usize) -> Result<()> {
        // A `finally` run before returning must not reuse the result's register.
        let target = if self.protected.iter().all(|block| block.finally.is_none()) {
            None
        } else {
            Some(self.local())
        };
        let expected = self.return_type.clone();
        let name = &self.function.name;
        let (mut register, actual) = match value {
            None if expected != Type::Nil => {
                return Err(error(line, format!("{name} must return {expected}")));
            }
            None => {
                let register = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(load_nil r{register})"));
                (register, Type::Nil)
            }
            // Compiled first, so an error in it is the one reported.
            Some(value) if expected == Type::Nil => {
                self.expr(value, target, None)?;
                let name = &self.function.name;
                return Err(error(
                    line,
                    format!("{name} has no return type, so it cannot return a value"),
                ));
            }
            Some(value) => self.expr(value, target, Some(&expected))?,
        };
        match expected {
            Type::Float if actual == Type::Int => {
                let converted = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(to_float r{converted} r{register})"));
                register = converted;
            }
            // A T or nil returns as a T?.
            Type::Optional(value) if actual == Type::Nil || actual == *value => {}
            Type::Optional(value) if *value == Type::Float && actual == Type::Int => {
                let converted = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(to_float r{converted} r{register})"));
                register = converted;
            }
            expected if actual != expected => {
                let name = &self.function.name;
                return Err(error(
                    line,
                    format!("{name} must return {expected}, not {actual}"),
                ));
            }
            _ => {}
        }
        self.exit_protected(Transfer::Return {
            value: register,
            ty: self.return_type.clone(),
        });
        Ok(())
    }

    /// Catches cover the try body. The cleanup handler covers unmatched
    /// errors, and the same finally body also serves normal exits.
    fn try_statement(
        &mut self,
        body: &[Stmt],
        catches: &[Catch],
        finally: Option<&Vec<Stmt>>,
    ) -> Result<bool> {
        let finish = self.label("finish");
        let before = self.assigned.clone();
        let mut paths = Vec::new();
        let cleanup_index = finally.map(|_| {
            self.cleanup_routes.push(Vec::new());
            self.cleanup_routes.len() - 1
        });
        let cleanup = finally
            .as_ref()
            .map(|_| (self.label("cleanup"), self.local()));
        let catch = (!catches.is_empty()).then(|| (self.label("catch"), self.local()));
        let (target, reg) = catch.as_ref().or(cleanup.as_ref()).expect("try handler");
        self.begin_protected(target, *reg, cleanup_index);
        let terminates = self.block(body)?;
        let body_handler = self.end_protected_range();
        self.handlers.extend(body_handler.ranges);
        if !terminates {
            self.emit(format!("(jump {finish})"));
        }
        paths.push((terminates, self.assigned.clone()));
        if let Some((catch_start, caught)) = catch {
            self.place(&catch_start);
            if let Some((target, reg)) = &cleanup {
                self.begin_protected(target, *reg, cleanup_index);
            }
            for clause in catches {
                self.assigned = before.clone();
                let next = self.label("next");
                if let Some(kind) = &clause.kind {
                    let test = self.temp();
                    self.emit(format!("(load_error r{test} {kind})"));
                    self.emit(format!("(eq r{test} r{caught} r{test})"));
                    self.emit(format!("(jump_unless r{test} {next})"));
                    self.free();
                }
                let name = clause.name.as_deref().zip(clause.name_at);
                if let Some((name, at)) = name {
                    self.check_scoped(name, clause.line)?;
                    self.scoped(name, at, &Type::Error, Some(caught));
                }
                let terminates = self.block(&clause.body);
                if let Some((name, _)) = name {
                    self.unscope(name);
                }
                let terminates = terminates?;
                if !terminates {
                    self.emit(format!("(jump {finish})"));
                }
                paths.push((terminates, self.assigned.clone()));
                self.place(&next);
            }
            self.emit(format!("(throw r{caught})"));
            if cleanup.is_some() {
                let catch_handler = self.end_protected_range();
                self.handlers.extend(catch_handler.ranges);
            }
        }
        self.assigned = before.clone();
        let always_exits = self.branches(paths);
        let after = self.assigned.clone();
        let (Some(finally), Some((cleanup, pending))) = (finally, cleanup) else {
            if !always_exits {
                self.place(&finish);
            }
            return Ok(always_exits);
        };
        let routes = self.cleanup_routes.pop().expect("finally routes");
        let mut conditional_locals: Vec<_> = after
            .iter()
            .chain(routes.iter().flat_map(|route| &route.assigned))
            // Loop and catch variables a route left from are gone by now.
            .filter(|name| !before.contains(*name) && self.locals.contains_key(*name))
            .cloned()
            .collect();
        conditional_locals.sort_unstable_by_key(|name| self.locals[name]);
        conditional_locals.dedup();

        let shared = self.label("finally");
        let reason = self.local();
        let result = routes
            .iter()
            .any(|r| matches!(r.transfer, Transfer::Return { .. }))
            .then(|| self.local());

        self.place(&cleanup);
        self.clear_cleanup_locals(&conditional_locals, &before);
        if let Some(reg) = result {
            self.emit(format!("(load_nil r{reg})"));
        }
        self.emit(format!("(load_int r{reason} 0)"));
        self.emit(format!("(jump {shared})"));

        for (i, route) in routes.iter().enumerate() {
            self.place(&route.entry);
            self.clear_cleanup_locals(&conditional_locals, &route.assigned);
            if let Some(reg) = result {
                match &route.transfer {
                    Transfer::Return { value, .. } => self.emit(format!("(move r{reg} r{value})")),
                    Transfer::Jump { .. } => self.emit(format!("(load_nil r{reg})")),
                }
            }
            self.emit(format!("(load_error r{pending} TypeError)"));
            self.emit(format!("(load_int r{reason} {})", i + 1));
            self.emit(format!("(jump {shared})"));
        }

        if !always_exits {
            self.place(&finish);
            self.clear_cleanup_locals(&conditional_locals, &after);
            if let Some(reg) = result {
                self.emit(format!("(load_nil r{reg})"));
            }
            self.emit(format!("(load_error r{pending} TypeError)"));
            self.emit(format!("(load_int r{reason} {})", routes.len() + 1));
        }

        self.place(&shared);
        self.assigned = before;
        if self.block(finally)? {
            return Ok(true);
        }
        let cleaned = self.assigned.clone();
        let exceptional = self.label("rethrow");
        let test = self.local();
        self.emit(format!("(eq_int_const r{test} r{reason} 0)"));
        self.emit(format!("(jump_if r{test} {exceptional})"));
        for (i, route) in routes.into_iter().enumerate() {
            let next = self.label("next_exit");
            self.emit(format!("(eq_int_const r{test} r{reason} {})", i + 1));
            self.emit(format!("(jump_unless r{test} {next})"));
            self.assigned = cleaned.clone();
            self.restore_cleanup_locals(&conditional_locals, &route.assigned);
            let transfer = match route.transfer {
                Transfer::Return { ty, .. } => {
                    let value = result.expect("return payload");
                    // Use a route-specific register so the test path keeps the
                    // original payload type for other routes.
                    let restored = self.local();
                    self.emit(format!("(move r{restored} r{value})"));
                    self.restore_cleanup_type(restored, &ty);
                    Transfer::Return {
                        value: restored,
                        ty,
                    }
                }
                jump => jump,
            };
            self.exit_protected(transfer);
            self.place(&next);
        }
        self.assigned = cleaned;
        if always_exits {
            self.place(&exceptional);
            self.emit(format!("(throw r{pending})"));
        } else {
            let done = self.label("finally_done");
            self.emit(format!("(jump {done})"));
            self.place(&exceptional);
            self.emit(format!("(throw r{pending})"));
            self.place(&done);
            self.restore_cleanup_locals(&conditional_locals, &after);
        }
        Ok(always_exits)
    }

    // At the join, locals initialized only on some routes must be nil on
    // the remaining ones (their registers may previously have held temps).
    fn clear_cleanup_locals(&mut self, locals: &[String], assigned: &Assigned) {
        for name in locals {
            if !assigned.contains(name) {
                self.emit(format!("(load_nil r{})", self.locals[name]));
            }
        }
    }

    fn restore_cleanup_locals(&mut self, locals: &[String], assigned: &Assigned) {
        for name in locals {
            if assigned.contains(name) && self.assigned.insert(name.clone()) {
                let reg = self.locals[name];
                let ty = self.types[name].clone();
                self.restore_cleanup_type(reg, &ty);
            }
        }
    }

    fn restore_cleanup_type(&mut self, reg: Reg, ty: &Type) {
        if !matches!(ty, Type::Optional(_) | Type::Any | Type::Nil) {
            self.emit(format!("(unwrap r{reg} r{reg} {ty})"));
        }
    }

    /// A record field's index and type.
    fn field(&self, t: &Type, field: &str, line: usize) -> Result<(usize, Type)> {
        let Type::Record(_, name) = t else {
            return Err(error(line, format!("{t} has no field {field}")));
        };
        self.program.records[&**name]
            .fields
            .iter()
            .enumerate()
            .find(|(_, (f, _))| f == field)
            .map(|(i, (_, t))| (i, t.clone()))
            .ok_or_else(|| error(line, format!("{name} has no field {field}")))
    }

    /// Evaluates `expr` into `target`, or into whichever register is cheapest
    /// when no target is given, and returns that register and the expression's
    /// type. `expected` is the type the context wants, which lets empty list
    /// and map literals know theirs.
    fn expr(
        &mut self,
        expr: &Expr,
        target: Option<Reg>,
        expected: Option<&Type>,
    ) -> Result<(Reg, Type)> {
        // An error in it is about the innermost expression it's in.
        let (register, t) = self
            .expr_at(expr, target, expected)
            .map_err(|e| e.at(expr.span()))?;
        if t.depth() > MAX_TYPE_DEPTH {
            return Err(error(
                self.source_line,
                format!("a type nests more than {MAX_TYPE_DEPTH} deep"),
            ));
        }
        let span = expr.span();
        if self.program.analyzing && span.end > span.start {
            self.program.types.insert((span.start, span.end), t.clone());
        }
        Ok((register, t))
    }

    /// Records the operands of a folded int expression, all ints, as `expr`
    /// records what it compiles.
    fn record_ints(&mut self, expr: &Expr) {
        match expr {
            Expr::Unary(_, operand, _) => self.record_ints(operand),
            Expr::Binary(_, left, right, _) => {
                self.record_ints(left);
                self.record_ints(right);
            }
            _ => {}
        }
        let span = expr.span();
        if span.end > span.start {
            self.program.types.insert((span.start, span.end), Type::Int);
        }
    }

    fn expr_at(
        &mut self,
        expr: &Expr,
        target: Option<Reg>,
        expected: Option<&Type>,
    ) -> Result<(Reg, Type)> {
        let dst = |this: &mut Self| target.unwrap_or_else(|| this.temp());
        Ok(match expr {
            Expr::Int(value, _) => {
                let register = dst(self);
                self.emit(format!("(load_int r{register} {value})"));
                (register, Type::Int)
            }
            Expr::Unary(op, operand, _) if op == "-" && matches!(**operand, Expr::Int(_, _)) => {
                let Some(value) = int_literal(expr) else {
                    let Expr::Int(n, _) = **operand else {
                        unreachable!()
                    };
                    return Err(CompileError::new(format!("cannot negate {n}")));
                };
                let register = dst(self);
                self.emit(format!("(load_int r{register} {value})"));
                (register, Type::Int)
            }
            Expr::Unary(..) | Expr::Binary(..)
                if self.program.optimize && int_literal(expr).is_some() =>
            {
                let value = int_literal(expr).expect("checked by the guard");
                if self.program.analyzing {
                    self.record_ints(expr);
                }
                let register = dst(self);
                self.emit(format!("(load_int r{register} {value})"));
                (register, Type::Int)
            }
            Expr::Float(value, _) => {
                let register = dst(self);
                self.emit(format!("(load_float r{register} {value:?})"));
                (register, Type::Float)
            }
            Expr::Unary(op, operand, _) if op == "-" && matches!(**operand, Expr::Float(_, _)) => {
                let Expr::Float(value, _) = **operand else {
                    unreachable!()
                };
                let register = dst(self);
                self.emit(format!("(load_float r{register} {:?})", -value));
                (register, Type::Float)
            }
            Expr::Str(value, _) => {
                let register = dst(self);
                let mut literal = String::new();
                quote(&mut literal, value);
                self.emit(format!("(load_string r{register} {literal})"));
                (register, Type::Str)
            }
            Expr::Bool(value, _) => {
                let register = dst(self);
                self.emit(format!("(load_bool r{register} {value})"));
                (register, Type::Bool)
            }
            Expr::Nil(_) => {
                let register = dst(self);
                self.emit(format!("(load_nil r{register})"));
                (register, Type::Nil)
            }
            Expr::Name(name, _)
                if ErrorKind::from_name(name).is_some() && !self.locals.contains_key(name) =>
            {
                let register = dst(self);
                self.emit(format!("(load_error r{register} {name})"));
                (register, Type::Error)
            }
            Expr::Name(name, at)
                if self.program.members.contains_key(name) && !self.locals.contains_key(name) =>
            {
                let (library, member) = self.program.members[name].clone();
                let field = Expr::Field(Box::new(Expr::Name(library, *at)), member, *at);
                return self.expr(&field, target, expected);
            }
            Expr::Name(name, line) => self.variable(name, line.line, target)?,
            Expr::Named(name, _, at) => {
                return Err(error(
                    *at,
                    format!("{name}: only a function takes arguments by name"),
                ));
            }
            Expr::Evaluated(register, t) => match target {
                Some(target) if target != *register => {
                    self.emit(format!("(move r{target} r{register})"));
                    (target, t.clone())
                }
                _ => (*register, t.clone()),
            },
            Expr::Unary(op, operand, line) => {
                let (value, t) = self.expr(operand, None, None)?;
                if op == "-" && !numeric(&t) {
                    return Err(error(*line, format!("cannot negate {t}")));
                }
                if op == "!" && t != Type::Bool {
                    return Err(error(*line, format!("cannot apply ! to {t}")));
                }
                if op == "~" && t != Type::Int {
                    return Err(error(*line, format!("cannot apply ~ to {t}")));
                }
                let register = dst(self);
                if op == "-" {
                    self.emit(format!("(neg_{t} r{register} r{value})"));
                } else if op == "~" {
                    self.emit(format!("(not_int r{register} r{value})"));
                } else {
                    self.emit(format!("(not r{register} r{value})"));
                }
                (register, t)
            }
            Expr::Binary(op, left, right, line) if op == "??" => {
                self.coalesce(left, right, line.line, target)?
            }
            Expr::Binary(op, left, right, line) if op == "&&" || op == "||" => {
                // Both sides write the result, so it can't share a register with an operand.
                let register = self.temp();
                let end = self.label(if op == "&&" { "and" } else { "or" });
                let (_, a) = self.expr(left, Some(register), None)?;
                let jump = if op == "&&" { "jump_unless" } else { "jump_if" };
                self.emit(format!("({jump} r{register} {end})"));
                let (_, b) = self.expr(right, Some(register), None)?;
                if a != Type::Bool || b != Type::Bool {
                    return Err(error(
                        *line,
                        format!("{op} needs bool operands, not {a} and {b}"),
                    ));
                }
                self.place(&end);
                match target {
                    Some(target) => {
                        self.emit(format!("(move r{target} r{register})"));
                        (target, Type::Bool)
                    }
                    None => (register, Type::Bool),
                }
            }
            Expr::Binary(op, left, right, line) => {
                self.binary(op, left, right, line.line, target)?
            }
            Expr::Method(receiver, name, args, line) => {
                self.method(receiver, name, args, line.line, target, true)?
            }
            Expr::Call(name, args, line) if builtin(name).is_some() => {
                let &(_, instruction, ref result) = builtin(name).expect("checked by the guard");
                if args.len() != 1 {
                    return Err(error(
                        *line,
                        format!("{name} takes 1 argument, got {}", args.len()),
                    ));
                }
                let (value, t) = self.expr(&args[0], None, None)?;
                let accepted = match name.as_str() {
                    "len" => matches!(t, Type::Str | Type::List(_) | Type::Map(..)),
                    "str" => true,
                    _ => matches!(t, Type::Int | Type::Float | Type::Bool | Type::Str),
                };
                if !accepted {
                    return Err(error(*line, format!("{name} does not accept {t}")));
                }
                let register = dst(self);
                self.emit(format!("({instruction} r{register} r{value})"));
                (register, result.clone())
            }
            Expr::Call(name, args, at) if self.program.members.contains_key(name) => {
                let (library, member) = self.program.members[name].clone();
                let receiver = Expr::Name(library, *at);
                self.method(&receiver, &member, args, at.line, target, true)?
            }
            Expr::Call(name, args, at) => self.call(name, args, *at, target, "call")?,
            Expr::List(items, line) => {
                let item = match (expected, items.first()) {
                    (Some(Type::List(item)), _) => (**item).clone(),
                    (_, Some(first)) => self.static_type(first, line.line)?,
                    (_, None) => {
                        return Err(error(
                            *line,
                            "cannot infer the type of an empty list; annotate it",
                        ));
                    }
                };
                let first = self.block_of(items.len());
                for (i, value) in items.iter().enumerate() {
                    let (_, actual) = self.expr(value, Some(first + i), Some(&item))?;
                    self.convert(first + i, &actual, &item, line.line, "a list item")?;
                }
                let register = dst(self);
                self.emit(format!(
                    "(new_list r{register} {item} r{first} {})",
                    items.len()
                ));
                (register, Type::List(Box::new(item)))
            }
            Expr::Map(entries, line) => {
                let (key, value) = match (expected, entries.first()) {
                    (Some(Type::Map(k, v)), _) => ((**k).clone(), (**v).clone()),
                    (_, Some((k, v))) => (
                        self.static_type(k, line.line)?,
                        self.static_type(v, line.line)?,
                    ),
                    (_, None) => {
                        return Err(error(
                            *line,
                            "cannot infer the type of an empty map; annotate it",
                        ));
                    }
                };
                if !key.is_key() {
                    return Err(error(*line, format!("{key} cannot be a map key")));
                }
                let first = self.block_of(2 * entries.len());
                for (i, (k, v)) in entries.iter().enumerate() {
                    let (_, actual) = self.expr(k, Some(first + 2 * i), Some(&key))?;
                    self.convert(first + 2 * i, &actual, &key, line.line, "a map key")?;
                    let (_, actual) = self.expr(v, Some(first + 2 * i + 1), Some(&value))?;
                    self.convert(first + 2 * i + 1, &actual, &value, line.line, "a map value")?;
                }
                let register = dst(self);
                self.emit(format!(
                    "(new_map r{register} {key} {value} r{first} {})",
                    entries.len()
                ));
                (register, Type::Map(Box::new(key), Box::new(value)))
            }
            Expr::Record(name, values, line) => {
                let record = &self.program.records[name];
                let (index, fields) = (record.index, record.fields.clone());
                for (field, _) in values {
                    if !fields.iter().any(|(f, _)| f == field) {
                        return Err(error(*line, format!("{name} has no field {field}")));
                    }
                }
                let first = self.block_of(fields.len());
                for (i, (field, t)) in fields.iter().enumerate() {
                    let mut given = values.iter().filter(|(f, _)| f == field);
                    let (Some((_, value)), None) = (given.next(), given.next()) else {
                        return Err(error(
                            *line,
                            format!("{name} needs field {field} exactly once"),
                        ));
                    };
                    let (_, actual) = self.expr(value, Some(first + i), Some(t))?;
                    self.convert(first + i, &actual, t, line.line, field)?;
                }
                let register = dst(self);
                self.emit(format!("(new_record r{register} {name} r{first})"));
                (register, Type::Record(index, name.as_str().into()))
            }
            Expr::Index(object, key, line) => {
                let (object, t) = self.expr(object, None, None)?;
                let (key_type, result) = match &t {
                    Type::List(item) => (Type::Int, (**item).clone()),
                    Type::Map(k, v) => ((**k).clone(), (**v).clone()),
                    other => return Err(error(*line, format!("cannot index {other}"))),
                };
                let key = self.converted(key, &key_type, line.line, "the index")?;
                let register = dst(self);
                self.emit(format!("(get r{register} r{object} r{key})"));
                (register, result)
            }
            Expr::Field(object, field, line) if self.is_math(object) => {
                let Some(&(_, value)) = MATH_CONSTANTS.iter().find(|(name, _)| name == field)
                else {
                    return Err(error(line.line, format!("math has no constant {field}")));
                };
                let register = dst(self);
                self.emit(format!("(load_float r{register} {value:?})"));
                (register, Type::Float)
            }
            Expr::Field(object, field, line) => {
                let (object, t) = self.expr(object, None, None)?;
                let (index, field_type) = self.field(&t, field, line.line)?;
                let register = dst(self);
                self.emit(format!("(field r{register} r{object} {index})"));
                (register, field_type)
            }
        })
    }

    /// `count` consecutive temporaries, returning the first.
    fn block_of(&mut self, count: usize) -> Reg {
        let first = if count == 0 { 0 } else { self.top };
        for _ in 0..count {
            self.temp();
        }
        first
    }

    /// The type of `expr` without keeping its code: what a list or map
    /// literal's first entry decides its type from.
    fn static_type(&mut self, expr: &Expr, line: usize) -> Result<Type> {
        let t = self.type_of(expr, None)?;
        if t == Type::Nil {
            return Err(error(line, "cannot infer a type from nil; annotate it"));
        }
        Ok(t)
    }

    /// The type of `expr`, without emitting its code.
    fn type_of(&mut self, expr: &Expr, expected: Option<&Type>) -> Result<Type> {
        let (lines, labels, top, pc) = (self.lines.len(), self.labels, self.top, self.pc);
        let result = self.expr(expr, None, expected);
        self.lines.truncate(lines);
        self.labels = labels;
        self.top = top;
        self.pc = pc;
        result.map(|(_, t)| t)
    }

    /// A call to host function `name` (`query.Router` for `query[Router]`, as the program knows it),
    /// for the host to check.
    fn host_call(
        &mut self,
        name: &str,
        args: &[Expr],
        params: &[Type],
        at: Span,
        named: bool,
    ) -> Result<HostCall> {
        // Named arguments past its parameters, for the host to check apart.
        let (args, params, named) = match (named, args.split_last(), params.split_last()) {
            (true, Some((Expr::Map(entries, _), args)), Some((Type::Map(_, any), params))) => {
                let named = entries
                    .iter()
                    .map(|(key, value)| {
                        let Expr::Str(key, _) = key else {
                            unreachable!("named arguments have names");
                        };
                        Ok((key.clone(), self.host_arg(value, any)?))
                    })
                    .collect::<Result<_>>()?;
                (args, params, named)
            }
            _ => (args, params, Vec::new()),
        };
        let (function, record, args, params) = match name.split_once('.') {
            // The first argument of a generic call is the record's name.
            Some((function, record)) => {
                (function, Some(record.to_string()), &args[1..], &params[1..])
            }
            None => (name, None, args, params),
        };
        let function = self.program.host_names[function].clone();
        let args = args
            .iter()
            .zip(params)
            .map(|(arg, param)| self.host_arg(arg, param))
            .collect::<Result<_>>()?;
        Ok(HostCall {
            function,
            record,
            args,
            named,
            line: at.line,
            span: (at.end > 0).then_some((at.start, at.end)),
        })
    }

    /// `arg`, passed where a `param` is wanted.
    fn host_arg(&mut self, arg: &Expr, param: &Type) -> Result<Arg> {
        let value = match arg {
            Expr::Str(s, _) => Some(Value::from(s.as_str())),
            Expr::Int(n, _) => Some(Value::Int(*n)),
            Expr::Float(x, _) => Some(Value::Float(*x)),
            Expr::Bool(b, _) => Some(Value::Bool(*b)),
            Expr::Nil(_) => Some(Value::Nil),
            _ => None,
        };
        let items = match (arg, param) {
            (Expr::List(items, _), Type::List(item)) => Some(
                items
                    .iter()
                    .map(|i| self.host_arg(i, item))
                    .collect::<Result<_>>()?,
            ),
            _ => None,
        };
        let entries = match (arg, param) {
            (Expr::Map(entries, _), Type::Map(key, value)) => Some(
                entries
                    .iter()
                    .map(|(k, v)| Ok((self.host_arg(k, key)?, self.host_arg(v, value)?)))
                    .collect::<Result<_>>()?,
            ),
            _ => None,
        };
        Ok(Arg {
            ty: self.type_of(arg, Some(param))?,
            value,
            items,
            entries,
        })
    }

    /// `left ?? right`: `left`, a `T?`, as a T unless it's nil, otherwise
    /// `right`, which is only evaluated then. A `T?` on the right makes the
    /// result a `T?`, so `a ?? b ?? "none"` reads left to right.
    fn coalesce(
        &mut self,
        left: &Expr,
        right: &Expr,
        line: usize,
        target: Option<Reg>,
    ) -> Result<(Reg, Type)> {
        let (value, t) = self.expr(left, None, None)?;
        let Type::Optional(ref inner) = t else {
            return Err(error(
                line,
                format!("?? needs an optional on its left, not {t}"),
            ));
        };
        // Both sides write the result, so it can't share a register with an operand.
        let register = self.temp();
        let nil = self.temp();
        self.emit(format!("(load_nil r{nil})"));
        self.emit(format!("(eq r{nil} r{value} r{nil})"));
        let (otherwise, end) = (self.label("nil"), self.label("coalesced"));
        self.emit(format!("(jump_if r{nil} {otherwise})"));
        self.emit(format!("(unwrap r{register} r{value} {inner})"));
        self.emit(format!("(jump {end})"));
        self.place(&otherwise);
        let (_, actual) = self.expr(right, Some(register), Some(inner))?;
        if actual == Type::Nil {
            return Err(error(line, "?? needs a value on its right, not nil"));
        }
        let result = if actual == t {
            t.clone()
        } else {
            self.convert(register, &actual, inner, line, "the right side of ??")?;
            (**inner).clone()
        };
        self.place(&end);
        Ok(match target {
            Some(target) => {
                self.emit(format!("(move r{target} r{register})"));
                (target, result)
            }
            None => (register, result),
        })
    }

    fn binary(
        &mut self,
        op: &str,
        left: &Expr,
        right: &Expr,
        line: usize,
        target: Option<Reg>,
    ) -> Result<(Reg, Type)> {
        let ((a, ta), (b, tb)) = match constant_plan(op, left, right, self.program.optimize) {
            None => (self.expr(left, None, None)?, self.expr(right, None, None)?),
            Some((instruction, negate, k, constant_on_right)) => {
                let (other, literal) = if constant_on_right {
                    (left, right)
                } else {
                    (right, left)
                };
                let (value, t) = self.expr(other, None, None)?;
                if t == Type::Int {
                    let register = target.unwrap_or_else(|| self.temp());
                    self.emit(format!("({instruction} r{register} r{value} {k})"));
                    if negate {
                        self.emit(format!("(not r{register} r{register})"));
                    }
                    return Ok((register, binary_type(op, &Type::Int, &Type::Int, line)?));
                }
                // A float operand: compile the literal normally after all.
                let loaded = self.expr(literal, None, None)?;
                if constant_on_right {
                    ((value, t), loaded)
                } else {
                    (loaded, (value, t))
                }
            }
        };
        let result = binary_type(op, &ta, &tb, line)?;
        let (mut a, mut b, mut suffix) = (a, b, "");
        if numeric(&ta) && numeric(&tb) {
            // Typed instructions need both operands the same type.
            if ta == Type::Int && tb == Type::Int {
                suffix = "_int";
            } else {
                suffix = "_float";
                a = self.widen(a, &ta);
                b = self.widen(b, &tb);
            }
        }
        // The float comparison may read both operands twice. Keep its
        // result separate from the operands until both comparisons are done.
        if suffix == "_float" && matches!(op, "<=" | ">=") {
            let (left, right) = if op == "<=" { (a, b) } else { (b, a) };
            let test = self.temp();
            let end = self.label("compare");
            self.emit(format!("(lt_float r{test} r{left} r{right})"));
            self.emit(format!("(jump_if r{test} {end})"));
            self.emit(format!("(eq_float r{test} r{left} r{right})"));
            self.place(&end);
            return Ok(match target {
                Some(target) => {
                    self.emit(format!("(move r{target} r{test})"));
                    (target, result)
                }
                None => (test, result),
            });
        }
        let register = target.unwrap_or_else(|| self.temp());
        match op {
            ">" => self.emit(format!("(lt{suffix} r{register} r{b} r{a})")),
            "<=" => {
                self.emit(format!("(lt{suffix} r{register} r{b} r{a})"));
                self.emit(format!("(not r{register} r{register})"));
            }
            ">=" => {
                self.emit(format!("(lt{suffix} r{register} r{a} r{b})"));
                self.emit(format!("(not r{register} r{register})"));
            }
            _ => self.emit(format!(
                "({}{suffix} r{register} r{a} r{b})",
                instruction(op)
            )),
        }
        Ok((register, result))
    }

    /// A method call. Methods that return nothing only load nil when
    /// `needs_value`, for a call used as a value.
    fn method(
        &mut self,
        receiver: &Expr,
        name: &str,
        args: &[Expr],
        line: usize,
        target: Option<Reg>,
        needs_value: bool,
    ) -> Result<(Reg, Type)> {
        if let Expr::Name(library, _) = receiver
            && self.program.library(library) == Some(Library::Task)
            && !self.locals.contains_key(library)
        {
            if name != "start" {
                return Err(error(line, format!("unknown method {name}")));
            }
            let Some((Expr::Name(function, _), rest)) = args.split_first() else {
                return Err(error(line, "task.start takes a function name first"));
            };
            let function = if self.program.hosts.contains_key(function) {
                self.program.task_wrapper(function)
            } else if self.program.functions.contains_key(function) {
                function.clone()
            } else {
                return Err(error(line, "task.start takes a function name first"));
            };
            let (register, result) = self.call(&function, rest, Span::at(line), target, "async")?;
            return Ok((register, Type::Task(Box::new(result))));
        }
        if let Expr::Name(library, _) = receiver
            && self.program.library(library) == Some(Library::Log)
            && !self.locals.contains_key(library)
        {
            let Some(level) = ["debug", "info", "warning", "error"]
                .iter()
                .position(|l| *l == name)
            else {
                return Err(error(line, format!("log has no function {name}")));
            };
            let [message] = args else {
                return Err(error(
                    line,
                    format!("log.{name} takes 1 arguments, got {}", args.len()),
                ));
            };
            // Anything can be logged: what isn't a str is logged as str(x) shows it.
            let (mut register, t) = self.expr(message, None, None)?;
            if t != Type::Str {
                let text = self.temp();
                self.emit(format!("(to_string r{text} r{register})"));
                register = text;
            }
            self.emit(format!("(log {level} r{register})"));
            if !needs_value {
                return Ok((0, Type::Nil));
            }
            let register = target.unwrap_or_else(|| self.temp());
            self.emit(format!("(load_nil r{register})"));
            return Ok((register, Type::Nil));
        }
        if self.is_math(receiver) {
            let (register, t) = self.math(name, args, line)?;
            return Ok(match target {
                Some(target) if target != register => {
                    self.emit(format!("(move r{target} r{register})"));
                    (target, t)
                }
                _ => (register, t),
            });
        }
        let (object, t) = self.expr(receiver, None, None)?;
        let arity = |count: usize| {
            if args.len() == count {
                Ok(())
            } else {
                Err(error(
                    line,
                    format!("{name} takes {count} arguments, got {}", args.len()),
                ))
            }
        };
        let nothing = |this: &mut Self| {
            if !needs_value {
                return (0, Type::Nil);
            }
            let register = target.unwrap_or_else(|| this.temp());
            this.emit(format!("(load_nil r{register})"));
            (register, Type::Nil)
        };
        Ok(match (&t, name) {
            (Type::Task(result), "wait") => {
                arity(0)?;
                let register = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(await r{register} r{object})"));
                (register, (**result).clone())
            }
            (Type::List(item), "append") => {
                arity(1)?;
                let item = (**item).clone();
                let value = self.converted(&args[0], &item, line, "the item")?;
                self.emit(format!("(append r{object} r{value})"));
                nothing(self)
            }
            (Type::List(item), "pop") => {
                arity(0)?;
                let register = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(pop r{register} r{object})"));
                (register, (**item).clone())
            }
            (Type::Map(key, _), "has" | "remove") => {
                arity(1)?;
                let key = (**key).clone();
                let k = self.converted(&args[0], &key, line, "the key")?;
                if name == "has" {
                    let register = target.unwrap_or_else(|| self.temp());
                    self.emit(format!("(has r{register} r{object} r{k})"));
                    (register, Type::Bool)
                } else {
                    self.emit(format!("(remove r{object} r{k})"));
                    nothing(self)
                }
            }
            (Type::List(item), "join") if is_text(item) => {
                arity(1)?;
                let optional = matches!(**item, Type::Optional(_));
                let separator = self.converted(&args[0], &Type::Str, line, "the separator")?;
                self.join(object, separator, optional, target)
            }
            (Type::Map(key, _), "keys") => {
                arity(0)?;
                let register = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(keys r{register} r{object})"));
                (register, Type::List(key.clone()))
            }
            _ => return Err(error(line, format!("{t} has no method {name}"))),
        })
    }

    /// `items.join(separator)`: the items that aren't nil or empty, with
    /// `separator` between each two, in `target` or a new temporary. It's
    /// the loop it stands for, so modules need no instruction for it.
    fn join(
        &mut self,
        items: Reg,
        separator: Reg,
        optional: bool,
        target: Option<Reg>,
    ) -> (Reg, Type) {
        // Its own registers: `target` may be the separator's variable.
        let [out, empty, length, position, item, text, test] = std::array::from_fn(|_| self.temp());
        let (start, first, end) = (self.label("join"), self.label("first"), self.label("end"));
        self.emit(format!("(load_string r{out} \"\")"));
        self.emit(format!("(load_string r{empty} \"\")"));
        self.emit(format!("(length r{length} r{items})"));
        self.emit(format!("(load_int r{position} 0)"));
        self.place(&start);
        self.emit(format!("(lt_int r{test} r{position} r{length})"));
        self.emit(format!("(jump_unless r{test} {end})"));
        self.emit(format!("(get r{item} r{items} r{position})"));
        self.emit(format!("(add_int_const r{position} r{position} 1)"));
        if optional {
            let nil = self.temp();
            self.emit(format!("(load_nil r{nil})"));
            self.emit(format!("(eq r{test} r{item} r{nil})"));
            self.emit(format!("(jump_if r{test} {start})"));
            self.emit(format!("(unwrap r{text} r{item} str)"));
        } else {
            self.emit(format!("(move r{text} r{item})"));
        }
        self.emit(format!("(eq r{test} r{text} r{empty})"));
        self.emit(format!("(jump_if r{test} {start})"));
        self.emit(format!("(eq r{test} r{out} r{empty})"));
        self.emit(format!("(jump_if r{test} {first})"));
        self.emit(format!("(add r{out} r{out} r{separator})"));
        self.place(&first);
        self.emit(format!("(add r{out} r{out} r{text})"));
        self.emit(format!("(jump {start})"));
        self.place(&end);
        match target {
            Some(target) => {
                self.emit(format!("(move r{target} r{out})"));
                (target, Type::Str)
            }
            None => (out, Type::Str),
        }
    }

    /// Whether `expr` names the math library, not a variable.
    fn is_math(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Name(library, _)
            if self.program.library(library) == Some(Library::Math)
                && !self.locals.contains_key(library))
    }

    /// A call of one of `MATH_FUNCTIONS`, in a new temporary.
    fn math(&mut self, name: &str, args: &[Expr], line: usize) -> Result<(Reg, Type)> {
        let count = match name {
            "abs" | "round" | "floor" | "ceil" | "trunc" | "is_nan" | "is_finite" => 1,
            "min" | "max" => 2,
            _ => return Err(error(line, format!("math has no function {name}"))),
        };
        if args.len() != count {
            return Err(error(
                line,
                format!("math.{name} takes {count} arguments, got {}", args.len()),
            ));
        }
        let mut values = Vec::new();
        for arg in args {
            let (register, t) = self.expr(arg, None, None)?;
            if !numeric(&t) {
                return Err(error(line, format!("math.{name} takes numbers, not {t}")));
            }
            values.push((register, t));
        }
        let result = self.temp();
        let end = self.label("end");
        let t = match name {
            "abs" => {
                let (x, t) = values[0].clone();
                let negative = self.temp();
                self.emit(format!("(move r{result} r{x})"));
                if t == Type::Int {
                    self.emit(format!("(lt_int_const r{negative} r{result} 0)"));
                } else {
                    self.emit(format!("(load_float r{negative} 0.0)"));
                    self.emit(format!("(lt_float r{negative} r{result} r{negative})"));
                }
                self.emit(format!("(jump_unless r{negative} {end})"));
                self.emit(format!("(neg r{result} r{result})"));
                t
            }
            "is_nan" | "is_finite" => {
                let (x, t) = values[0].clone();
                if t == Type::Int {
                    self.emit(format!("(load_bool r{result} {})", name == "is_finite"));
                } else if name == "is_nan" {
                    self.emit(format!("(ne_float r{result} r{x} r{x})"));
                } else {
                    // `x - x` is NaN only for an infinite or NaN `x`.
                    self.emit(format!("(sub_float r{result} r{x} r{x})"));
                    self.emit(format!("(eq_float r{result} r{result} r{result})"));
                }
                Type::Bool
            }
            "round" | "floor" | "ceil" | "trunc" => {
                let (x, t) = values[0].clone();
                if t == Type::Int {
                    self.emit(format!("(move r{result} r{x})"));
                } else {
                    // Converting to int truncates, so trunc needs nothing first.
                    if name != "trunc" {
                        self.emit(format!("({name}_float r{result} r{x})"));
                    }
                    let from = if name == "trunc" { x } else { result };
                    self.emit(format!("(to_int r{result} r{from})"));
                }
                Type::Int
            }
            _ => {
                let ((a, ta), (b, tb)) = (values[0].clone(), values[1].clone());
                let (a, b, t, suffix) = if ta == Type::Int && tb == Type::Int {
                    (a, b, Type::Int, "_int")
                } else {
                    (
                        self.widen(a, &ta),
                        self.widen(b, &tb),
                        Type::Float,
                        "_float",
                    )
                };
                // min takes b if b < a; max takes b if a < b. A NaN `a`
                // is kept, as no comparison with it holds, and a NaN `b` is
                // taken, so either one makes the result NaN.
                let take_b = self.temp();
                let (left, right) = if name == "min" { (b, a) } else { (a, b) };
                self.emit(format!("(lt{suffix} r{take_b} r{left} r{right})"));
                self.emit(format!("(move r{result} r{a})"));
                let taken = (t == Type::Float).then(|| self.label("take"));
                if let Some(taken) = &taken {
                    self.emit(format!("(jump_if r{take_b} {taken})"));
                    self.emit(format!("(ne_float r{take_b} r{b} r{b})"));
                }
                self.emit(format!("(jump_unless r{take_b} {end})"));
                if let Some(taken) = &taken {
                    self.place(taken);
                }
                self.emit(format!("(move r{result} r{b})"));
                t
            }
        };
        self.place(&end);
        Ok((result, t))
    }

    fn variable(&mut self, name: &str, line: usize, target: Option<Reg>) -> Result<(Reg, Type)> {
        let unset = !self.locals.contains_key(name) || !self.assigned.contains(name);
        if unset && (self.poisoned.contains(name) || self.program.poisoned.contains(name)) {
            return Err(self.program.silenced(line, name));
        }
        if self.program.imports.contains_key(name) && !self.locals.contains_key(name) {
            return Err(error(line, format!("{name} is a library, not a value")));
        }
        let Some(&register) = self.locals.get(name) else {
            return Err(error(line, format!("undefined variable {name}")));
        };
        if !self.assigned.contains(name) {
            return Err(error(line, format!("{name} might not be assigned yet")));
        }
        let t = self.types[name].clone();
        match target {
            Some(target) if target != register => {
                self.emit(format!("(move r{target} r{register})"));
                Ok((target, t))
            }
            _ => Ok((register, t)),
        }
    }

    fn call(
        &mut self,
        name: &str,
        args: &[Expr],
        at: Span,
        target: Option<Reg>,
        op: &str,
    ) -> Result<(Reg, Type)> {
        let line = at.line;
        let host = self.program.hosts.get(name).cloned();
        let Some(function) = self.program.functions.get(name).cloned().or(host.clone()) else {
            if self.program.poisoned.contains(name) {
                return Err(self.program.silenced(line, name));
            }
            return Err(error(line, format!("undefined function {name}")));
        };
        // A host function's named arguments past its parameters go in its
        // last, which isn't given otherwise.
        let params = if function.named {
            &function.params[..function.params.len() - 1]
        } else {
            &function.params[..]
        };
        let given = args
            .iter()
            .take_while(|a| !matches!(a, Expr::Named(..)))
            .count();
        let (in_order, by_name) = args.split_at(given);
        let all = params.len();
        let required = params.iter().filter(|p| p.default.is_none()).count();
        if given > all || (by_name.is_empty() && given < required) {
            let takes = if required == all {
                all.to_string()
            } else {
                format!("{required} to {all}")
            };
            return Err(error(
                line,
                format!("{name} takes {takes} arguments, got {}", args.len()),
            ));
        }
        // Each parameter's argument, and the order they're written in.
        let mut slots: Vec<Option<Expr>> = vec![None; all];
        enum Argument {
            Parameter(usize),
            Keyword(usize),
        }
        let mut order: Vec<_> = (0..given).map(Argument::Parameter).collect();
        for (i, arg) in in_order.iter().enumerate() {
            slots[i] = Some(arg.clone());
        }
        let mut extra: Vec<(Expr, Expr)> = Vec::new();
        for arg in by_name {
            let Expr::Named(param, value, span) = arg else {
                unreachable!("the parser puts arguments by name last");
            };
            match params.iter().position(|p| &p.name == param) {
                Some(i) if slots[i].is_some() => {
                    return Err(error(*span, format!("argument {param} is given twice")));
                }
                Some(i) => {
                    slots[i] = Some((**value).clone());
                    order.push(Argument::Parameter(i));
                }
                None if function.named => {
                    order.push(Argument::Keyword(extra.len()));
                    extra.push((Expr::Str(param.clone(), *span), (**value).clone()));
                }
                None => {
                    return Err(error(*span, format!("{name} has no parameter {param}")));
                }
            }
        }
        // Parameters the call leaves out get their defaults.
        let mut args: Vec<Expr> = Vec::with_capacity(all + 1);
        for (i, (slot, param)) in slots.into_iter().zip(params).enumerate() {
            if slot.is_none() {
                order.push(Argument::Parameter(i));
            }
            match slot.or_else(|| param.default.clone()) {
                Some(arg) => args.push(arg),
                None => {
                    return Err(error(line, format!("{name} needs argument {}", param.name)));
                }
            }
        }
        if function.named {
            args.push(Expr::Map(extra, Span::at(line)));
        }
        let args = args.as_slice();
        if host.is_some() {
            let params: Vec<Type> = function.params.iter().map(|p| p.ty.clone()).collect();
            let call = self.host_call(name, args, &params, at, function.named)?;
            self.program.host_calls.push(call);
        }
        let first = self.block_of(args.len());
        let keywords = match args.last() {
            Some(Expr::Map(entries, _)) if function.named => entries.as_slice(),
            _ => &[],
        };
        let keyword_first = self.block_of(2 * keywords.len());
        for argument in order {
            match argument {
                Argument::Parameter(i) => {
                    let Param {
                        name: param, ty, ..
                    } = &function.params[i];
                    let (_, actual) = self.expr(&args[i], Some(first + i), Some(ty))?;
                    self.convert(
                        first + i,
                        &actual,
                        ty,
                        line,
                        &format!("argument {param} of {name}"),
                    )?;
                }
                Argument::Keyword(i) => {
                    let (key, value) = &keywords[i];
                    self.expr(key, Some(keyword_first + 2 * i), Some(&Type::Str))?;
                    self.expr(value, Some(keyword_first + 2 * i + 1), Some(&Type::Any))?;
                }
            }
        }
        if function.named {
            let map = first + args.len() - 1;
            self.emit(format!(
                "(new_map r{map} str any r{keyword_first} {})",
                keywords.len()
            ));
        }
        let (op, result, callee) = match host {
            Some(host) => (
                "call_host",
                host.ret.clone().unwrap_or(Type::Nil),
                self.program.import_name(name),
            ),
            None => (op, self.program.returns[name].clone(), name.to_string()),
        };
        let register = target.unwrap_or_else(|| self.temp());
        self.emit(format!(
            "({op} r{register} {callee} r{first} {})",
            args.len()
        ));
        Ok((register, result))
    }
}

/// `str` or `str?`: what `join` joins.
fn is_text(t: &Type) -> bool {
    match t {
        Type::Str => true,
        Type::Optional(inner) => **inner == Type::Str,
        _ => false,
    }
}
