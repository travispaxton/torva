//! Compiles the Torva language to a `Module`.
//!
//! ```
//! let program = torva::compile("fn double(x: int) -> int { return x * 2 }")?;
//! # Ok::<(), torva::CompileError>(())
//! ```
//!
//! `from host import NAME(PARAM: TYPE, ...) -> TYPE` declares a function the
//! host provides. A host can instead pass its signature to `compile_with`, as
//! the Python bindings do from a Python function's annotations; a signature in
//! the source must then agree with it. `compile_with` also takes the functions
//! the host requires the program to define, with their signatures, and
//! records the host declares. A program uses the host's records like its own,
//! without declaring them; in a signature, `Type::Record(i, _)` is the host's
//! record `i`.

mod codegen;
pub mod cst;
#[cfg(test)]
mod differential;
mod format;
mod inline;
mod strings;
mod syntax;

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

pub use codegen::{Completion, Member};
use codegen::{ProgramCompiler, Record, builtin};
pub use format::format;
pub use strings::{NamedArg, StringArg, Strings, string_args};
pub use syntax::wanted_records;
use syntax::{Expr, Function, Param, Parser, Span, lex, lexed};

use crate::program::{FORMAT, Module, RecordDef, Type, check_host_name};
use crate::value::Value;

/// A compile error: its message, which starts with the line it was found
/// on, as `line 3: ...`, and where in the source it is, if that's known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub message: String,
    /// The byte offsets of the start and end of the source it's about.
    pub span: Option<(usize, usize)>,
}

impl CompileError {
    /// An error that isn't about one place in the source.
    pub fn new(message: impl Into<String>) -> CompileError {
        CompileError {
            message: message.into(),
            span: None,
        }
    }

    /// The line the error names, if any.
    pub fn line(&self) -> Option<usize> {
        let rest = self.message.strip_prefix("line ")?;
        rest[..rest.find(':')?].parse().ok()
    }

    /// The message without its `line N: `.
    pub fn text(&self) -> &str {
        match self.message.split_once(": ") {
            Some((_, text)) if self.line().is_some() => text,
            _ => &self.message,
        }
    }

    /// This error, about `span` unless it already says where it is, or it's
    /// on another line.
    fn at(mut self, span: Span) -> CompileError {
        if self.span.is_none() && self.line().is_none_or(|line| line == span.line) {
            self.span = Where::from(span).span;
        }
        self
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CompileError {}

type Result<T> = std::result::Result<T, CompileError>;

/// Where an error is: a line, and the source it's about, if known.
struct Where {
    line: usize,
    span: Option<(usize, usize)>,
}

impl From<usize> for Where {
    fn from(line: usize) -> Where {
        Where { line, span: None }
    }
}

impl From<Span> for Where {
    fn from(span: Span) -> Where {
        // Code the compiler makes has no offsets.
        let known = span.end > 0;
        Where {
            line: span.line,
            span: known.then_some((span.start, span.end)),
        }
    }
}

fn error(at: impl Into<Where>, message: impl fmt::Display) -> CompileError {
    let Where { line, span } = at.into();
    CompileError {
        message: format!("line {line}: {message}"),
        span,
    }
}

/// A function's signature: its parameters' names and types, and the type it
/// returns. Only the types are compared.
///
/// A `generic` host function takes a record type, `T`, that each use names:
/// `query[Router](sql)`. Its first parameter receives the record's name, as a
/// `str`; elsewhere `Type::Record(TYPE_PARAM, _)` stands for `T`, so
/// `list[T]` is `Type::List(Type::Record(TYPE_PARAM, "T"))`. Only the host's
/// records can be `T`.
#[derive(Clone, Debug)]
pub struct Signature {
    pub params: Vec<(String, Type)>,
    pub returns: Type,
    pub generic: bool,
    /// The parameters' defaults, in order: `defaults[i]` is `params[i]`'s,
    /// and parameters past its end have none. Those with defaults come last,
    /// and each is nil, a bool, number or string, or an empty list or map.
    pub defaults: Vec<Option<Value>>,
    /// For an export: the program may leave it out, but if it defines it,
    /// it must have this signature.
    pub optional: bool,
    /// Whether it takes named arguments past its parameters, which its last
    /// parameter, a `map[str, any]`, receives: for Python's `**params`. Only
    /// a host function may, and the host must check them.
    pub named: bool,
}

/// The expression a default stands for, in a call that leaves it out.
fn default_expr(value: &Value, line: usize) -> Expr {
    let span = Span::at(line);
    match value {
        Value::Bool(b) => Expr::Bool(*b, span),
        Value::Int(n) => Expr::Int(*n, span),
        Value::Float(x) => Expr::Float(*x, span),
        Value::Str(s) => Expr::Str(s.to_string(), span),
        Value::List(_) => Expr::List(Vec::new(), span),
        Value::Map(_) => Expr::Map(Vec::new(), span),
        _ => Expr::Nil(span),
    }
}

/// The value a parameter's default literal is, as a `ty`: an int literal for
/// a float parameter is a float.
pub(crate) fn default_value(expr: &Expr, ty: &Type) -> Value {
    // A T? parameter's default is nil or a T.
    let ty = match ty {
        Type::Optional(value) => value,
        ty => ty,
    };
    let number = |n: i64| {
        if *ty == Type::Float {
            Value::Float(n as f64)
        } else {
            Value::Int(n)
        }
    };
    match expr {
        Expr::Bool(b, _) => Value::Bool(*b),
        Expr::Int(n, _) => number(*n),
        Expr::Float(x, _) => Value::Float(*x),
        Expr::Unary(_, operand, _) => match **operand {
            Expr::Int(n, _) => number(n.wrapping_neg()),
            Expr::Float(x, _) => Value::Float(-x),
            _ => Value::Nil,
        },
        Expr::Str(s, _) => Value::from(s.as_str()),
        Expr::List(..) => Value::List(std::sync::Arc::new(Vec::new())),
        Expr::Map(..) => Value::Map(std::sync::Arc::new(Vec::new())),
        _ => Value::Nil,
    }
}

/// A host signature's parameters, with their defaults.
fn host_params(signature: &Signature, line: usize) -> Vec<Param> {
    signature
        .params
        .iter()
        .enumerate()
        .map(|(i, (name, ty))| Param {
            name: name.clone(),
            ty: ty.clone(),
            default: signature
                .defaults
                .get(i)
                .cloned()
                .flatten()
                .map(|d| default_expr(&d, line)),
        })
        .collect()
}

/// Checks that each default fits its parameter's type, and that defaults
/// come last.
fn check_defaults(function: &str, params: &[Param], line: usize) -> Result<()> {
    let mut defaulted: Option<&str> = None;
    for param in params {
        let Some(default) = &param.default else {
            if let Some(previous) = defaulted {
                return Err(error(
                    line,
                    format!(
                        "{function}: {} needs a default, since {previous} before it has one",
                        param.name
                    ),
                ));
            }
            continue;
        };
        defaulted = Some(&param.name);
        // A T? parameter takes nil or a default a T would.
        let (optional, ty) = match &param.ty {
            Type::Optional(value) => (true, &**value),
            ty => (false, ty),
        };
        let (literal, fits) = match default {
            Expr::Nil(_) => ("nil", optional || matches!(ty, Type::Nil | Type::Any)),
            Expr::Bool(_, _) => ("bool", matches!(ty, Type::Bool | Type::Any)),
            Expr::Int(_, _) => ("int", matches!(ty, Type::Int | Type::Float | Type::Any)),
            Expr::Unary(_, operand, _) if matches!(**operand, Expr::Int(_, _)) => {
                ("int", matches!(ty, Type::Int | Type::Float | Type::Any))
            }
            Expr::Float(_, _) | Expr::Unary(..) => ("float", matches!(ty, Type::Float | Type::Any)),
            Expr::Str(_, _) => ("str", matches!(ty, Type::Str | Type::Any)),
            Expr::List(..) => ("[]", matches!(ty, Type::List(_))),
            Expr::Map(..) => ("{}", matches!(ty, Type::Map(..))),
            _ => ("that", false),
        };
        if !fits {
            return Err(error(
                line,
                format!(
                    "{function}: the default of {} must be {}, not {literal}",
                    param.name, param.ty
                ),
            ));
        }
    }
    Ok(())
}

/// A call to a host function, for the host to check as it compiles.
#[derive(Clone, Debug)]
pub struct HostCall {
    /// The host function: `query` for `query[Router](...)`.
    pub function: String,
    /// The record a generic call names: `Router` for `query[Router](...)`.
    pub record: Option<String>,
    /// The arguments, after the record a generic call names.
    pub args: Vec<Arg>,
    /// The arguments given by name past the function's parameters, for a
    /// host function that takes them, in order.
    pub named: Vec<(String, Arg)>,
    pub line: usize,
    /// The byte offsets of the start and end of the call, if known.
    pub span: Option<(usize, usize)>,
}

/// An argument of a host call, as the compiler sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    /// Its type in the source, before it's converted to the parameter's:
    /// `str` for an argument `"a"` to a parameter of type `any`.
    pub ty: Type,
    /// Its value if it's a literal: a string, number, bool or nil.
    pub value: Option<Value>,
    /// Its items if it's a list literal, like `[name, 1]`.
    pub items: Option<Vec<Arg>>,
    /// Its keys and values if it's a map literal, like `{"name": name}`.
    pub entries: Option<Vec<(Arg, Arg)>>,
}

/// Checks a host call as the program compiles, given the program's records
/// (the host's, then those the source declares); `Err` fails the compile at
/// the call's line.
pub type Check<'a> = dyn FnMut(&HostCall, &[RecordDef]) -> std::result::Result<(), String> + 'a;

/// The record index that stands for a generic function's type parameter.
pub const TYPE_PARAM: u32 = u32::MAX;

/// `t` with `record` in place of the type parameter.
fn substitute(t: &Type, record: &Type) -> Type {
    match t {
        Type::Record(TYPE_PARAM, _) => record.clone(),
        Type::List(item) => Type::List(Box::new(substitute(item, record))),
        Type::Task(result) => Type::Task(Box::new(substitute(result, record))),
        Type::Map(key, value) => Type::Map(
            Box::new(substitute(key, record)),
            Box::new(substitute(value, record)),
        ),
        other => other.clone(),
    }
}

/// `(int, int) -> int`
fn shape<'a>(params: impl Iterator<Item = &'a Type>, returns: &Type) -> String {
    let params: Vec<String> = params.map(Type::to_string).collect();
    format!("({}) -> {returns}", params.join(", "))
}

/// Compiles `source` into a program.
pub fn compile(source: &str) -> Result<Module> {
    compile_with(source, &HashMap::new(), &HashMap::new(), &[])
}

/// Like `compile`, with the signatures of the host's functions, by the
/// host's names for them (`log`, or in a library, `db.query`), those of the
/// functions the program must define (`exports`), and the records the host
/// declares, which the signatures refer to by index.
pub fn compile_with(
    source: &str,
    hosts: &HashMap<String, Signature>,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
) -> Result<Module> {
    compile_checked(source, hosts, exports, records, &mut |_, _| Ok(()))
}

/// Like `compile_with`, calling `check` with each call to a host function,
/// such as to check a query's literal SQL.
pub fn compile_checked(
    source: &str,
    hosts: &HashMap<String, Signature>,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
    check: &mut Check,
) -> Result<Module> {
    compile_options(source, hosts, exports, records, check, true)
}

/// `compile_checked`, optimizing only if `optimize`.
pub(crate) fn compile_options(
    source: &str,
    hosts: &HashMap<String, Signature>,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
    check: &mut Check,
    optimize: bool,
) -> Result<Module> {
    let text = checked_text(source, hosts, records, check, optimize)?;
    let module = Module::from_text(&text).map_err(|e| {
        CompileError::new(if records.is_empty() {
            format!("internal error: {e}")
        } else {
            format!("invalid host records: {e}")
        })
    })?;
    module.check(exports, records).map_err(CompileError::new)?;
    if !optimize {
        return Ok(module);
    }
    inline::inline(module).map_err(|e| CompileError::new(format!("internal error: {e}")))
}

/// `Point { x: float, y: float }`
fn layout(record: &RecordDef) -> String {
    let fields: Vec<String> = record
        .fields
        .iter()
        .map(|(name, t)| format!("{name}: {t}"))
        .collect();
    format!("{} {{ {} }}", record.name, fields.join(", "))
}

impl Module {
    /// Checks that the module defines each function in `exports`, with that
    /// signature, and each of the host's `records` with the same fields, for a
    /// host about to run a module it loaded.
    pub fn check(
        &self,
        exports: &HashMap<String, Signature>,
        records: &[RecordDef],
    ) -> std::result::Result<(), String> {
        for record in records {
            let wanted = layout(record);
            match self.record(&record.name) {
                None => return Err(format!("the host requires a record {wanted}")),
                Some(index) => {
                    let found = layout(&self.records[index as usize]);
                    if found != wanted {
                        return Err(format!("record {wanted} was compiled as {found}"));
                    }
                }
            }
        }
        let mut names: Vec<&String> = exports.keys().collect();
        names.sort();
        for name in names {
            let wanted = &exports[name];
            let wanted = shape(wanted.params.iter().map(|(_, t)| t), &wanted.returns);
            let Some(index) = self.function(name) else {
                if exports[name].optional {
                    continue;
                }
                return Err(format!("the host requires a function {name}{wanted}"));
            };
            let function = &self.functions[index as usize];
            let found = shape(function.params.iter(), &function.returns);
            if found != wanted {
                return Err(format!("{name} must be {name}{wanted}, not {name}{found}"));
            }
        }
        Ok(())
    }
}

/// Compiles `source` to the VM's text format, which shows what it compiles to.
pub fn compile_to_text(
    source: &str,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
) -> Result<String> {
    checked_text(source, signatures, host_records, &mut |_, _| Ok(()), true)
}

/// A parsed program, ready to compile function by function.
struct Prepared {
    program: ProgramCompiler,
    /// Its functions' names, in source order.
    names: Vec<String>,
    /// Every record, the host's first, with its fields.
    all: Vec<(String, Vec<(String, Type)>)>,
    /// The host functions it imports, in order.
    host_order: Vec<String>,
}

/// Checks `parsed`'s imports, records and functions against the host's,
/// and sets up compiling it.
///
/// Errors go in `errors`, and what had one is skipped; names it would have
/// defined are poisoned, so their uses add no more errors.
fn prepare(
    parsed: syntax::Source,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
    errors: &mut Vec<CompileError>,
) -> Prepared {
    let mut poisoned = std::collections::HashSet::new();
    let mut fail = |name: &str, e: CompileError| {
        poisoned.insert(name.to_string());
        errors.push(e);
    };
    let mut imports = HashMap::new();
    let mut hosts: HashMap<String, Rc<Function>> = HashMap::new();
    let mut host_order = Vec::new();
    let mut generics: HashMap<&str, &Signature> = HashMap::new();
    let mut host_names = HashMap::new();
    let mut imported = std::collections::HashSet::new();
    for item in &parsed.imports {
        for entry in &item.names {
            let local = &entry.local;
            if builtin(local).is_some() {
                fail(
                    local,
                    error(entry.local_span, format!("{local} is a built-in function")),
                );
                continue;
            }
            if !imported.insert(local) {
                fail(
                    local,
                    error(entry.local_span, format!("{local} is already imported")),
                );
                continue;
            }
            if item.library != "torva" {
                // The host's own name for it: `query`, or in a library, `db.query`.
                let name = &if item.library == "host" {
                    entry.name.clone()
                } else {
                    format!("{}.{}", item.library, entry.name)
                };
                if let Some(signature) = signatures.get(name).filter(|s| s.generic) {
                    if entry.signature.is_some() {
                        let message = format!("{name} is generic; import it without a signature");
                        fail(local, error(entry.span, message));
                        continue;
                    }
                    generics.insert(local, signature);
                    host_names.insert(local.clone(), name.clone());
                    continue;
                }
                let (params, ret) = match (&entry.signature, signatures.get(name)) {
                    (Some((params, ret)), Some(host)) => {
                        let declared = shape(params.iter().map(|p| &p.ty), ret);
                        let provided = shape(host.params.iter().map(|(_, t)| t), &host.returns);
                        if declared != provided {
                            let message = format!(
                                "{name}{declared} disagrees with the host's {name}{provided}"
                            );
                            fail(local, error(entry.span, message));
                            continue;
                        }
                        (params.clone(), ret.clone())
                    }
                    (Some((params, ret)), None) => (params.clone(), ret.clone()),
                    (None, Some(signature)) => {
                        (host_params(signature, item.line), signature.returns.clone())
                    }
                    (None, None)
                        if item.library != "host"
                            && !signatures.keys().any(|key| {
                                key.strip_prefix(item.library.as_str())
                                    .is_some_and(|rest| rest.starts_with('.'))
                            }) =>
                    {
                        let message = format!("unknown library {}", item.library);
                        fail(local, error(entry.span, message));
                        continue;
                    }
                    (None, None) => {
                        let message = format!(
                            "host function {name} needs a signature, like {name}(x: int) -> int"
                        );
                        fail(local, error(entry.span, message));
                        continue;
                    }
                };
                let host = Function {
                    name: local.clone(),
                    params,
                    ret: Some(ret),
                    body: Vec::new(),
                    line: item.line,
                    span: Span::at(item.line),
                    named: signatures.get(name).is_some_and(|s| s.named),
                    bindings: Vec::new(),
                };
                host_order.push(local.clone());
                host_names.insert(local.clone(), name.clone());
                hosts.insert(local.clone(), Rc::new(host));
                continue;
            }
            let name = &entry.name;
            if entry.signature.is_some() {
                fail(
                    local,
                    error(entry.span, "only host functions declare a signature"),
                );
                continue;
            }
            if !["task", "math", "log"].contains(&name.as_str()) {
                fail(local, error(entry.span, format!("torva has no {name}")));
                continue;
            }
            imports.insert(local.clone(), format!("torva.{name}"));
        }
    }
    // Each use of a generic host function with a record is its own import.
    for (base, record, line) in &parsed.instances {
        let name = format!("{base}.{record}");
        let Some(signature) = generics.get(base.as_str()) else {
            let message = format!("{base}[{record}]: {base} is not a generic host function");
            fail(&name, error(*line, message));
            continue;
        };
        // The host's records, then the source's, as in `all` below.
        let Some(index) = host_records
            .iter()
            .map(|r| &r.name)
            .chain(parsed.records.iter().map(|r| &r.name))
            .position(|name| name == record)
        else {
            let message = format!("{base}[{record}]: unknown record {record}");
            fail(&name, error(*line, message));
            continue;
        };
        if hosts.contains_key(&name) {
            continue;
        }
        let record = Type::Record(index as u32, record.as_str().into());
        let params = signature
            .params
            .iter()
            .enumerate()
            .zip(host_params(signature, *line))
            .map(|((i, _), param)| Param {
                ty: if i == 0 {
                    Type::Str
                } else {
                    substitute(&param.ty, &record)
                },
                ..param
            })
            .collect();
        let host = Function {
            name: name.clone(),
            params,
            ret: Some(substitute(&signature.returns, &record)),
            body: Vec::new(),
            line: *line,
            span: Span::at(*line),
            named: signature.named,
            bindings: Vec::new(),
        };
        host_order.push(name.clone());
        hosts.insert(name, Rc::new(host));
    }
    for host in hosts.values() {
        if let Err(e) = check_defaults(&host.name, &host.params, host.line) {
            errors.push(e);
        }
    }
    let mut seen = std::collections::HashSet::new();
    for function in &parsed.functions {
        if let Err(e) = check_defaults(&function.name, &function.params, function.line) {
            errors.push(e);
        }
        if !seen.insert(&function.name)
            || builtin(&function.name).is_some()
            || hosts.contains_key(&function.name)
            || generics.contains_key(function.name.as_str())
        {
            let message = format!("function {} already defined", function.name);
            errors.push(error(function.line, message));
        }
    }
    // The host's records come first, so its signatures' indices hold.
    let all: Vec<(String, Vec<(String, Type)>)> = host_records
        .iter()
        .map(|r| (r.name.clone(), r.fields.clone()))
        .chain(
            parsed
                .records
                .iter()
                .map(|r| (r.name.clone(), r.fields.clone())),
        )
        .collect();
    let records = all
        .iter()
        .enumerate()
        .map(|(index, (name, fields))| {
            let record = Record {
                index: index as u32,
                fields: fields.clone(),
            };
            (name.clone(), record)
        })
        .collect();
    let names: Vec<String> = parsed.functions.iter().map(|f| f.name.clone()).collect();
    let mut program = ProgramCompiler::new(parsed.functions, imports, hosts, records);
    program.poisoned = poisoned;
    program.host_names = host_names;
    Prepared {
        program,
        names,
        all,
        host_order,
    }
}

/// The lossless syntax tree of `source`: every character of it, whitespace
/// and comments included, in nodes for its items, statements and
/// expressions, with what doesn't parse in error nodes. Also its errors.
/// Capitalized names used as records are taken to be records.
pub fn syntax_tree(source: &str) -> (cst::SyntaxNode, Vec<CompileError>) {
    let lexed = lex(source);
    let host: Vec<String> = syntax::wanted_from(&lexed.tokens);
    let mut parser = Parser::new(lexed, &host).recovering();
    let _ = parser.source();
    let tree = parser.tree();
    (tree, std::mem::take(&mut parser.errors))
}

/// What the compiler finds in source that may be mid-edit, going on past
/// what doesn't parse or compile.
pub struct Analysis {
    /// Every error, by line: what doesn't lex or parse, and what doesn't
    /// compile, and what the host's `check` finds, if given. A use of what
    /// had an error adds none of its own.
    pub errors: Vec<CompileError>,
    /// The type of each expression that compiled, by its start and end byte
    /// offsets in the source.
    pub types: HashMap<(usize, usize), Type>,
    /// The string literals passed to functions as whole arguments, with
    /// their calls' named arguments typed, for hosts that give such strings
    /// a language.
    pub strings: Vec<StringArg>,
    /// What the names of records and functions in the source are, for an
    /// editor to show hovering over them, in order.
    pub hovers: Vec<Hover>,
}

/// What a name in the source is: a record's definition, or a function's
/// signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hover {
    /// The byte offsets of the start and end of the name.
    pub start: usize,
    pub end: usize,
    /// The definition, as source: `record Point { x: int, y: int }`, or
    /// `fn length(p: Point) -> float`. None for a variable, whose type is
    /// in the analysis's `types`.
    pub text: Option<String>,
    /// For a record, function, field or variable the source defines, where:
    /// the byte offsets of its name where it's defined, for go-to-definition;
    /// a variable's is where its function first binds it.
    pub definition: Option<(usize, usize)>,
}

/// An analysis, with what it was made from.
struct Analyzed {
    tree: cst::SyntaxNode,
    program: ProgramCompiler,
    errors: Vec<CompileError>,
}

fn analyzed(
    source: &str,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
    check: Option<&mut Check>,
) -> Analyzed {
    let host_names: Vec<String> = host_records.iter().map(|r| r.name.clone()).collect();
    let mut parser = Parser::new(lex(source), &host_names).recovering();
    let parsed = parser.source().unwrap_or_default();
    let tree = parser.tree();
    let mut errors = std::mem::take(&mut parser.errors);
    let Prepared {
        mut program,
        names,
        all,
        ..
    } = prepare(parsed, signatures, host_records, &mut errors);
    program.analyzing = true;
    for name in &names {
        // Analyzing, compile keeps its errors instead of failing.
        let _ = program.compile(name);
    }
    errors.append(&mut program.errors);
    if let Some(check) = check {
        let calls = std::mem::take(&mut program.host_calls);
        errors.extend(checked(calls, &all, host_records.len(), check));
    }
    errors.sort_by_key(CompileError::line);
    Analyzed {
        tree,
        program,
        errors,
    }
}

/// Analyzes `source`, as an editor would as it's typed: all its errors,
/// and the type of each expression. See `Analysis`. With `check`, host
/// calls are checked as `compile_checked` checks them, in the functions that
/// compile.
pub fn analyze(
    source: &str,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
    check: Option<&mut Check>,
) -> Analysis {
    let Analyzed {
        mut program,
        errors,
        tree,
    } = analyzed(source, signatures, host_records, check);
    let hovers = hovers(&tree, &program, signatures);
    let types = std::mem::take(&mut program.types);
    let mut strings = string_args(source);
    for arg in &mut strings {
        arg.type_named(&types);
    }
    Analysis {
        errors,
        types,
        strings,
        hovers,
    }
}

/// What the names of records and functions in `tree` are: each use of a
/// record, in a type, a record literal or a generic call, and each function
/// defined, called or imported. And what the name after a `.` is: a field
/// with its type, or a method or library function with its signature; and
/// each field a record literal sets or a record declares. With each, where
/// the source defines it, if it does.
fn hovers(
    tree: &cst::SyntaxNode,
    program: &ProgramCompiler,
    signatures: &HashMap<String, Signature>,
) -> Vec<Hover> {
    use cst::SyntaxKind as K;
    type At = (usize, usize);
    let at = |token: &cst::SyntaxToken| -> At {
        let range = token.text_range();
        (range.start().into(), range.end().into())
    };
    let first_name = |node: &cst::SyntaxNode| -> Option<cst::SyntaxToken> {
        node.children_with_tokens()
            .filter_map(|e| e.into_token())
            .find(|t| t.kind() == K::Ident)
    };
    // Where the records and functions the source defines are named, and
    // the fields of its records.
    let mut defined: HashMap<String, At> = HashMap::new();
    let mut fields_at: HashMap<(String, String), At> = HashMap::new();
    for node in tree.children() {
        if !matches!(node.kind(), K::Fn | K::Record) {
            continue;
        }
        let Some(name) = first_name(&node) else {
            continue;
        };
        defined.entry(name.text().to_string()).or_insert(at(&name));
        for field in node.children().filter(|n| n.kind() == K::RecordField) {
            if let Some(field) = first_name(&field) {
                fields_at
                    .entry((name.text().to_string(), field.text().to_string()))
                    .or_insert(at(&field));
            }
        }
    }
    let record = |name: &str| -> Option<(String, Option<At>)> {
        let record = program.records.get(name)?;
        let fields: Vec<String> = record
            .fields
            .iter()
            .map(|(field, t)| format!("{field}: {t}"))
            .collect();
        let text = format!("record {name} {{ {} }}", fields.join(", "));
        Some((text, defined.get(name).copied()))
    };
    let function = |name: &str| -> Option<(String, Option<At>)> {
        if let Some(f) = program.functions.get(name) {
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| match p.default.as_ref().and_then(literal_text) {
                    Some(default) => format!("{}: {} = {default}", p.name, p.ty),
                    None => format!("{}: {}", p.name, p.ty),
                })
                .collect();
            let ret = match program.known_return(name) {
                Some(Type::Nil) | None => String::new(),
                Some(t) => format!(" -> {t}"),
            };
            let text = format!("fn {name}({}){ret}", params.join(", "));
            return Some((text, defined.get(name).copied()));
        }
        let name = program.host_names.get(name)?;
        let signature = signatures.get(name)?;
        Some((signature_text(name, signature), None))
    };
    // A host function where an import item names it, by the host's name
    // for it: `db.query` in `from db import query as find`.
    let imported = |item: &cst::SyntaxNode| -> Option<(String, Option<At>)> {
        let library = first_name(&item.parent()?)?;
        let name = first_name(item)?;
        let name = match library.text() {
            "torva" => return None,
            "host" => name.text().to_string(),
            library => format!("{library}.{}", name.text()),
        };
        Some((signature_text(&name, signatures.get(&name)?), None))
    };
    // A record's field: `Account.name: str?`.
    let field = |record: &str, name: &str| -> Option<(String, Option<At>)> {
        let (_, t) = program
            .records
            .get(record)?
            .fields
            .iter()
            .find(|(f, _)| f == name)?;
        let key = (record.to_string(), name.to_string());
        Some((
            format!("{record}.{name}: {t}"),
            fields_at.get(&key).copied(),
        ))
    };
    // The name after the `.` in `receiver.name` or `receiver.name(...)`.
    let member = |expr: &cst::SyntaxNode, name: &str| -> Option<(String, Option<At>)> {
        let mut receiver = expr.children().next()?;
        while receiver.kind() == K::ParenExpr {
            receiver = receiver.children().next()?;
        }
        let range = receiver.text_range();
        let key = (usize::from(range.start()), usize::from(range.end()));
        if let Some(t) = program.types.get(&key) {
            if let Type::Record(_, record) = t {
                return field(record, name);
            }
            let found = program.members(t).into_iter().find(|m| m.name == name)?;
            return Some((found.detail, None));
        }
        // A library, like `log` in `log.info(...)`.
        let library = program.imports.get(&receiver.text().to_string())?;
        let found = codegen::library_members(library)
            .into_iter()
            .find(|m| m.name == name)?;
        Some((format!("{library}.{}", found.detail), None))
    };
    // The record a record literal or declaration names, for its fields.
    let record_of = |node: &cst::SyntaxNode| -> Option<String> {
        Some(first_name(&node.parent()?)?.text().to_string())
    };
    let mut found = Vec::new();
    for token in tree
        .descendants_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| t.kind() == K::Ident)
    {
        let Some(parent) = token.parent() else {
            continue;
        };
        let name = token.text();
        // The first name in a call or a definition is what's called or
        // defined; in an import, each name directly in an item is.
        let first = first_name(&parent).is_some_and(|t| t == token);
        let described = match parent.kind() {
            K::FieldExpr | K::MethodCallExpr => member(&parent, name),
            K::RecordExprField | K::RecordField if first => {
                record_of(&parent).and_then(|record| field(&record, name))
            }
            K::Type | K::RecordExpr => record(name),
            K::Record if first => record(name),
            K::CallExpr if first => function(name),
            K::CallExpr => record(name),
            K::Fn if first => function(name),
            K::ImportItem => imported(&parent),
            _ => None,
        };
        if let Some((text, definition)) = described {
            let (start, end) = at(&token);
            found.push(Hover {
                start,
                end,
                text: Some(text),
                definition,
            });
            continue;
        }
        // A loop or catch variable, where its loop or catch names it: itself,
        // or in that loop's or catch's body, the nearest that names it.
        let names = |node: &cst::SyntaxNode| {
            node.children_with_tokens()
                .filter_map(|e| e.into_token())
                .find(|t| {
                    t.kind() == K::Ident
                        && t.text() == name
                        && (node.kind() == K::ForStmt
                            || crate::value::ErrorKind::from_name(name).is_none())
                })
                .map(|t| at(&t))
        };
        let scoped = match parent.kind() {
            K::ForStmt | K::Catch => names(&parent),
            K::NameRef => {
                let outward: Vec<_> = token.parent_ancestors().collect();
                outward.windows(2).find_map(|pair| {
                    let in_body = pair[0].kind() == K::Block;
                    let binder = matches!(pair[1].kind(), K::ForStmt | K::Catch);
                    (in_body && binder).then(|| names(&pair[1])).flatten()
                })
            }
            _ => None,
        };
        // Any other variable, where its function first binds it: as a
        // parameter or by assignment.
        let binds = matches!(parent.kind(), K::NameRef | K::Param | K::AssignStmt);
        let function = token
            .parent_ancestors()
            .find(|n| n.kind() == K::Fn)
            .and_then(|f| first_name(&f))
            .and_then(|f| program.functions.get(f.text()));
        let bound = function
            .and_then(|f| f.bindings.iter().find(|(b, _)| b == name))
            .filter(|_| binds)
            .map(|(_, span)| (span.start, span.end));
        if let Some(definition) = scoped.or(bound) {
            let (start, end) = at(&token);
            found.push(Hover {
                start,
                end,
                text: None,
                definition: Some(definition),
            });
        }
    }
    found
}

/// A parameter's default as source: a literal, `[]` or `{}`.
fn literal_text(expr: &Expr) -> Option<String> {
    Some(match expr {
        Expr::Nil(_) => "nil".into(),
        Expr::Bool(b, _) => b.to_string(),
        Expr::Int(n, _) => n.to_string(),
        Expr::Float(x, _) => format!("{x:?}"),
        Expr::Str(s, _) => format!("{s:?}"),
        Expr::List(..) => "[]".into(),
        Expr::Map(..) => "{}".into(),
        Expr::Unary(op, operand, _) => format!("{op}{}", literal_text(operand)?),
        _ => return None,
    })
}

/// What can follow the `.` before `offset`, a count of characters into
/// `source`, as in `account.na` with `offset` after `na`: the fields of a
/// record, the methods of a list, map or task, or a library's functions.
/// The source may be mid-edit: what doesn't parse or compile is skipped.
/// None if there's no `.` there, or the value before it can't be typed.
///
/// In an import, what can be imported there. In a string passed to a
/// function, what `strings` says can go there.
pub fn complete(
    source: &str,
    offset: usize,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
    strings: &mut Strings,
) -> Option<Completion> {
    let byte = source
        .char_indices()
        .map(|(b, _)| b)
        .chain([source.len()])
        .nth(offset)?;
    if let Some(mut arg) = strings::string_arg_at(&lex(source).tokens, byte) {
        if !arg.named.is_empty() {
            let analysis = analyzed(source, signatures, host_records, None);
            arg.type_named(&analysis.program.types);
        }
        let members = strings(&arg, byte - arg.start)?;
        let of = format!("{} string", arg.function);
        return Some(Completion { of, members });
    }
    if let Some(imports) = complete_import(source, byte, signatures) {
        return imports;
    }
    let Analyzed { tree, program, .. } = analyzed(source, signatures, host_records, None);
    let at = tree
        .token_at_offset(rowan::TextSize::try_from(byte).ok()?)
        .left_biased()?;
    // Past `account.`, or in the name after it.
    let dot = if at.kind() == cst::SyntaxKind::Ident {
        at.prev_token()?
    } else {
        at
    };
    if dot.kind() != cst::SyntaxKind::Op || dot.text() != "." {
        return None;
    }
    let mut receiver =
        std::iter::successors(dot.prev_sibling_or_token(), |e| e.prev_sibling_or_token())
            .find(|e| !e.kind().is_trivia())?
            .into_node()?;
    while receiver.kind() == cst::SyntaxKind::ParenExpr {
        receiver = receiver.children().next()?;
    }
    let range = receiver.text_range();
    let key = (usize::from(range.start()), usize::from(range.end()));
    if let Some(t) = program.types.get(&key) {
        return Some(Completion {
            of: t.to_string(),
            members: program.members(t),
        });
    }
    // A library, unless a variable has its name.
    let name = receiver.text().to_string();
    let library = program.imports.get(&name)?;
    (receiver.kind() == cst::SyntaxKind::NameRef).then(|| Completion {
        of: library.clone(),
        members: codegen::library_members(library),
    })
}

/// What can go at byte `at` of `source` if it's in an import: after `from`,
/// the libraries; after `from torva import` or a comma, torva's libraries;
/// after `from host import` or a comma, the host's functions outside its
/// libraries, and after `from db import`, those in its library `db`. Each leaves
/// out what's imported already. None if `at` isn't in an import, and
/// `Some(None)` if it's in one where nothing can go.
fn complete_import(
    source: &str,
    at: usize,
    signatures: &HashMap<String, Signature>,
) -> Option<Option<Completion>> {
    let tokens = lex(source).tokens;
    let mut before: Vec<&syntax::Token> = tokens
        .iter()
        .take_while(|t| t.kind != syntax::Kind::Eof && t.offset < at)
        .collect();
    // The name being typed, if any, is replaced.
    let typing = before
        .last()
        .filter(|t| t.kind == syntax::Kind::Name && t.end >= at)
        .map(|t| t.offset);
    if typing.is_some() {
        before.pop();
    }
    let word = typing.unwrap_or(at);
    let from = before
        .iter()
        .rposition(|t| t.kind == syntax::Kind::Keyword && t.text == "from" && t.starts_line)?;
    let import = &before[from..];
    // An import spans lines only after a comma.
    let continues = |pair: &[&syntax::Token]| !pair[1].starts_line || pair[0].text == ",";
    let last = import.last()?;
    let gap = &source[last.end..word];
    if !import.windows(2).all(continues) || (gap.contains('\n') && last.text != ",") {
        return None;
    }
    let member = |name: &str, detail: String, kind: &str| Member {
        name: name.to_string(),
        detail,
        kind: kind.to_string(),
    };
    if import.len() == 1 {
        // `from▮` is still the keyword.
        if gap.is_empty() {
            return Some(None);
        }
        let mut members = vec![
            member("torva", "Torva's libraries".into(), "module"),
            member("host", "the host's functions".into(), "module"),
        ];
        let mut libraries: Vec<&str> = signatures
            .keys()
            .filter_map(|key| Some(key.split_once('.')?.0))
            .collect();
        libraries.sort();
        libraries.dedup();
        for library in libraries {
            members.push(member(
                library,
                format!("the host's {library} library"),
                "module",
            ));
        }
        let of = "libraries".to_string();
        return Some(Some(Completion { of, members }));
    }
    let depth = import.iter().fold(0i32, |depth, t| match t.text.as_str() {
        "(" | "[" => depth + 1,
        ")" | "]" => depth - 1,
        _ => depth,
    });
    let listing = import.len() >= 3
        && import[2].text == "import"
        && depth == 0
        && (last.text == "import" || last.text == ",")
        && (last.text == "," || !gap.is_empty());
    if !listing {
        return Some(None);
    }
    let library = import[1].text.as_str();
    let imported = imported_names(&tokens, library, typing);
    let members: Vec<Member> = match library {
        "torva" => ["task", "math", "log"]
            .iter()
            .map(|name| member(name, format!("torva.{name}"), "module"))
            .collect(),
        _ => {
            // The host's functions in the library, by their names in it.
            let mut names: Vec<(&str, &String)> = signatures
                .keys()
                .filter_map(|key| match key.split_once('.') {
                    Some((in_library, name)) if in_library == library => Some((name, key)),
                    None if library == "host" => Some((key.as_str(), key)),
                    _ => None,
                })
                .collect();
            if names.is_empty() && library != "host" {
                return Some(None);
            }
            names.sort();
            names
                .into_iter()
                .map(|(name, key)| member(name, signature_text(key, &signatures[key]), "function"))
                .collect()
        }
    };
    let members = members
        .into_iter()
        .filter(|m| !imported.contains(&m.name))
        .collect();
    let of = library.to_string();
    Some(Some(Completion { of, members }))
}

/// The names `tokens`' imports import from `library`, but for the one at
/// byte `skip`.
fn imported_names(tokens: &[syntax::Token], library: &str, skip: Option<usize>) -> Vec<String> {
    let mut names = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        if token.kind != syntax::Kind::Keyword || token.text != "from" || !token.starts_line {
            continue;
        }
        if tokens.get(i + 1).is_none_or(|t| t.text != library) {
            continue;
        }
        let mut depth = 0;
        for pair in tokens[i..].windows(2) {
            let (previous, token) = (&pair[0], &pair[1]);
            if token.kind == syntax::Kind::Eof || (token.starts_line && previous.text != ",") {
                break;
            }
            match token.text.as_str() {
                "(" | "[" => depth += 1,
                ")" | "]" => depth -= 1,
                _ => {}
            }
            let listed = depth == 0 && matches!(previous.text.as_str(), "import" | ",");
            if listed && token.kind == syntax::Kind::Name && Some(token.offset) != skip {
                names.push(token.text.clone());
            }
        }
    }
    names
}

/// A host function's signature as an import would declare it, as
/// `add_error(index: int, message: str)`, or for a generic one,
/// `query[T](sql: str) -> list[T]`.
fn signature_text(name: &str, signature: &Signature) -> String {
    // A generic function's first parameter is the record's name.
    let params = &signature.params[usize::from(signature.generic).min(signature.params.len())..];
    let named = usize::from(signature.named);
    let mut params: Vec<String> = params[..params.len() - named]
        .iter()
        .map(|(p, t)| format!("{p}: {t}"))
        .collect();
    // `**params`, named arguments the host takes.
    if let Some((p, _)) = signature.params.last().filter(|_| signature.named) {
        params.push(format!("**{p}"));
    }
    let generic = if signature.generic { "[T]" } else { "" };
    let ret = match &signature.returns {
        Type::Nil => String::new(),
        t => format!(" -> {t}"),
    };
    format!("{name}{generic}({}){ret}", params.join(", "))
}

/// The errors `check` finds in `calls`, by line. `all` is every record, the
/// host's `host` first.
fn checked(
    mut calls: Vec<HostCall>,
    all: &[(String, Vec<(String, Type)>)],
    host: usize,
    check: &mut Check,
) -> Vec<CompileError> {
    calls.sort_by_key(|call| (call.line, call.span));
    calls.dedup_by(|a, b| {
        a.span.is_some() && a.span == b.span && a.function == b.function && a.record == b.record
    });
    let defs: Vec<RecordDef> = all
        .iter()
        .enumerate()
        .map(|(index, (name, fields))| RecordDef {
            name: name.clone(),
            fields: fields.clone(),
            host: index < host,
        })
        .collect();
    let mut errors = Vec::new();
    for call in &calls {
        if let Err(message) = check(call, &defs) {
            let callee = match &call.record {
                Some(record) => format!("{}[{record}]", call.function),
                None => call.function.clone(),
            };
            let at = Where {
                line: call.line,
                span: call.span,
            };
            errors.push(error(at, format!("{callee}: {message}")));
        }
    }
    errors
}

fn checked_text(
    source: &str,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
    check: &mut Check,
    optimize: bool,
) -> Result<String> {
    for name in signatures.keys() {
        check_host_name(name).map_err(CompileError::new)?;
    }
    let host_names: Vec<String> = host_records.iter().map(|r| r.name.clone()).collect();
    let parsed = Parser::new(lexed(source)?, &host_names).source()?;
    let mut errors = Vec::new();
    let Prepared {
        mut program,
        names,
        all,
        host_order,
    } = prepare(parsed, signatures, host_records, &mut errors);
    if let Some(first) = errors.into_iter().next() {
        return Err(first);
    }
    program.optimize = optimize;
    for name in &names {
        program.compile(name)?;
    }
    // Wrappers made while compiling can make more, so this list can grow.
    let mut i = 0;
    while let Some(wrapper) = program.wrappers.get(i).cloned() {
        program.compile(&wrapper)?;
        i += 1;
    }
    let calls = std::mem::take(&mut program.host_calls);
    if let Some(first) = checked(calls, &all, host_records.len(), check)
        .into_iter()
        .next()
    {
        return Err(first);
    }
    let mut out = format!("(version {FORMAT})\n");
    for (index, (name, fields)) in all.iter().enumerate() {
        let fields: String = fields.iter().map(|(f, t)| format!(" ({f} {t})")).collect();
        let head = if index < host_records.len() {
            "host_record"
        } else {
            "record"
        };
        out.push_str(&format!("({head} {name}{fields})\n"));
    }
    for local in &host_order {
        let h = &program.hosts[local];
        let name = program.import_name(local);
        let params: String = h.params.iter().map(|p| format!(" {}", p.ty)).collect();
        let ret = h.ret.clone().unwrap_or(Type::Nil);
        out.push_str(&format!(
            "(import {name} (params{params}) (returns {ret}))\n"
        ));
    }
    for name in names.iter().chain(&program.wrappers) {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&program.output[name]);
    }
    Ok(out)
}
