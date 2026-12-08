//! Compiles the Torva language to a `Module`.
//!
//! ```
//! let program = torva::compile("fn double(x: int) -> int { return x * 2 }")?;
//! # Ok::<(), torva::CompileError>(())
//! ```
//!
//! `from host import NAME` imports a function the host binds at `host`. The
//! host gives its signature in the `HostModule` passed to `compile_with`, as
//! the Python bindings do from a Python function's annotations; the source
//! can't declare one. `compile_with` also takes the functions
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
mod link;
mod strings;
mod syntax;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

pub use codegen::{Completion, Member};
use codegen::{ProgramCompiler, Record, builtin};
pub use format::format;
pub use link::Modules;
pub use strings::{NamedArg, StringArg, Strings, string_args};
pub use syntax::wanted_records;
use syntax::{Expr, Function, Param, Parser, Span, lex, lexed};

use crate::program::{FORMAT, Library, Module, RecordDef, Type, check_host_name, check_libraries};

/// The host's function signatures and the libraries it enables, by path.
type Host<'a> = (&'a HashMap<String, Signature>, &'a HashMap<String, Library>);
use crate::value::Value;
use crate::vm::{HostModule, Interface};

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

impl Signature {
    /// Takes `params`, by name and type, and returns `returns`:
    /// `Signature::new([("n", Type::Int)], Type::Int)` is `(n: int) -> int`.
    pub fn new<N: Into<String>>(
        params: impl IntoIterator<Item = (N, Type)>,
        returns: Type,
    ) -> Signature {
        Signature {
            params: params.into_iter().map(|(n, t)| (n.into(), t)).collect(),
            returns,
            generic: false,
            defaults: Vec::new(),
            optional: false,
            named: false,
        }
    }

    /// Takes a record type each use names, `query[User](sql)`; see `generic`.
    pub fn generic(mut self) -> Signature {
        self.generic = true;
        self
    }

    /// Takes named arguments past its parameters; see `named`.
    pub fn named(mut self) -> Signature {
        self.named = true;
        self
    }

    /// An export the program may leave out; see `optional`.
    pub fn optional(mut self) -> Signature {
        self.optional = true;
        self
    }

    /// Its parameters' defaults, in order; see `defaults`.
    pub fn defaults(mut self, defaults: Vec<Option<Value>>) -> Signature {
        self.defaults = defaults;
        self
    }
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
        Type::Optional(inner) => Type::Optional(Box::new(substitute(inner, record))),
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
    compile_with(source, &HostModule::new(), &HashMap::new(), &[])
}

fn interface(bind: &HostModule) -> Result<Interface> {
    bind.interface().map_err(CompileError::new)
}

/// Like `compile`, with what the VM will bind, `bind`, as
/// `VirtualMachine::builder().bind_all(bind)` binds it: its functions'
/// signatures and its libraries, by their paths, which the program may
/// import (`from db import query`, `import std.task`). Also with the
/// signatures of the functions the program must define (`exports`), and
/// the records the host declares, which signatures refer to by index.
pub fn compile_with(
    source: &str,
    bind: &HostModule,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
) -> Result<Module> {
    compile_checked(source, bind, exports, records, &mut |_, _| Ok(()))
}

/// Like `compile_with`, calling `check` with each call to a host function,
/// such as to check a query's literal SQL.
pub fn compile_checked(
    source: &str,
    bind: &HostModule,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
    check: &mut Check,
) -> Result<Module> {
    let (hosts, libraries) = interface(bind)?;
    compile_options(source, &hosts, &libraries, exports, records, check, true)
}

/// Like `compile_checked`, linking in the modules the program imports, whose
/// sources `modules` gives by their paths: `from sales.pricing import
/// discount` asks it for `sales.pricing`, and `sales.pricing.discount`, in
/// case that's a module. It's never asked about a namespace `bind` binds
/// anything under, which comes first. See `link`.
pub fn compile_modules(
    source: &str,
    bind: &HostModule,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
    check: &mut Check,
    modules: &mut Modules,
) -> Result<Module> {
    let (hosts, libraries) = interface(bind)?;
    compile_linked(
        source,
        &hosts,
        &libraries,
        exports,
        records,
        check,
        true,
        Some(modules),
    )
}

/// `compile_checked`, optimizing only if `optimize`.
pub(crate) fn compile_options(
    source: &str,
    hosts: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
    check: &mut Check,
    optimize: bool,
) -> Result<Module> {
    compile_linked(
        source, hosts, libraries, exports, records, check, optimize, None,
    )
}

/// Compiles with the host's signatures and libraries by path, as
/// `interface` gives them: for hosts, like Python's, that have them so.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_linked(
    source: &str,
    hosts: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
    check: &mut Check,
    optimize: bool,
    modules: Option<&mut Modules>,
) -> Result<Module> {
    let text = checked_text(source, hosts, libraries, records, check, optimize, modules)?;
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
    bind: &HostModule,
    host_records: &[RecordDef],
) -> Result<String> {
    let (signatures, libraries) = interface(bind)?;
    checked_text(
        source,
        &signatures,
        &libraries,
        host_records,
        &mut |_, _| Ok(()),
        true,
        None,
    )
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
    libraries: &HashMap<String, Library>,
    host_records: &[RecordDef],
    errors: &mut Vec<CompileError>,
) -> Prepared {
    let mut poisoned = std::collections::HashSet::new();
    let mut fail = |name: &str, e: CompileError| {
        poisoned.insert(name.to_string());
        errors.push(e);
    };
    let mut imports = HashMap::new();
    let mut members = HashMap::new();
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
            // Whether the host binds anything under the namespace imported from.
            let in_namespace = |key: &String| {
                key.strip_prefix(item.library.as_str())
                    .is_some_and(|rest| rest.starts_with('.'))
            };
            // The host's name for it, `db.query`, or the path of a library
            // it binds, `std.task`.
            let name = &if item.library.is_empty() {
                entry.name.clone()
            } else {
                format!("{}.{}", item.library, entry.name)
            };
            if let Some(&library) = libraries.get(name) {
                imports.insert(local.clone(), (name.clone(), library));
                continue;
            }
            // A library's member, `start` in `from std.task import start`.
            if let Some(&library) = libraries.get(&item.library).filter(|_| !item.whole) {
                let known = codegen::library_members(library)
                    .iter()
                    .any(|m| m.name == entry.name);
                if !known {
                    let message = format!("{} has no {}", item.library, entry.name);
                    fail(local, error(entry.span, message));
                    continue;
                }
                // Its library, by a name the program can't use.
                let hidden = format!("<{}>", item.library);
                imports.insert(hidden.clone(), (item.library.clone(), library));
                members.insert(local.clone(), (hidden, entry.name.clone()));
                continue;
            }
            if item.whole {
                let message = format!("no library is bound to {name}");
                fail(local, error(entry.span, message));
                continue;
            }
            // The host gives each function it binds its signature.
            let Some(signature) = signatures.get(name) else {
                let bound =
                    signatures.keys().any(in_namespace) || libraries.keys().any(in_namespace);
                let message = if bound {
                    format!("{} has no {}", item.library, entry.name)
                } else {
                    format!("unknown library {}", item.library)
                };
                fail(local, error(entry.span, message));
                continue;
            };
            if signature.generic {
                generics.insert(local, signature);
                host_names.insert(local.clone(), name.clone());
                continue;
            }
            let (params, ret) = (host_params(signature, item.line), signature.returns.clone());
            let host = Function {
                name: local.clone(),
                params,
                ret: Some(ret),
                body: Vec::new(),
                line: item.line,
                span: Span::at(item.line),
                named: signature.named,
                bindings: Vec::new(),
            };
            host_order.push(local.clone());
            host_names.insert(local.clone(), name.clone());
            hosts.insert(local.clone(), Rc::new(host));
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
            || imported.contains(&function.name)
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
    program.members = members;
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
    /// The source of each module a hover's definition is in, by its path.
    pub modules: HashMap<String, String>,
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
    /// a variable's is where its function first binds it. For a function or
    /// record from a module, in the module's source; for a module imported
    /// whole, its start.
    pub definition: Option<(usize, usize)>,
    /// The module whose source `definition` is in, by its path, if it's
    /// not the program's.
    pub module: Option<String>,
}

/// An analysis, with what it was made from.
struct Analyzed {
    tree: cst::SyntaxNode,
    program: ProgramCompiler,
    errors: Vec<CompileError>,
    /// With modules: the names the program uses for the functions and
    /// records it imports from them, and their names in `program`,
    /// `sales.pricing.discount`.
    local: HashMap<String, String>,
    /// The modules it imports whole, by the names it uses, `pricing`, and
    /// their paths.
    modules: HashMap<String, String>,
    /// The source of each module linked in, by its path.
    sources: HashMap<String, String>,
}

fn analyzed(
    source: &str,
    signatures: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
    host_records: &[RecordDef],
    check: Option<&mut Check>,
    modules: Option<&mut Modules>,
) -> Analyzed {
    let host_names: Vec<String> = host_records.iter().map(|r| r.name.clone()).collect();
    let alone = |errors: &mut Vec<CompileError>| {
        let mut parser = Parser::new(lex(source), &host_names).recovering();
        let parsed = parser.source().unwrap_or_default();
        let tree = parser.tree();
        errors.append(&mut parser.errors);
        (parsed, tree)
    };
    let mut errors = Vec::new();
    let mut poisoned = Vec::new();
    let (mut from_modules, mut local, mut whole) = Default::default();
    let mut sources = HashMap::new();
    let (parsed, tree) = match modules {
        None => alone(&mut errors),
        Some(modules) => {
            // The program's functions, with the modules it imports linked
            // in, keep their places in its source; only they're analyzed.
            let mut linker = link::Linker::new(modules, signatures, libraries, host_names.clone());
            let program = linker.analyzed_program(source);
            let tree = program.tree;
            (errors, poisoned) = (program.errors, program.poisoned);
            sources = linker.sources();
            match linker.link(program.index) {
                Ok(linked) => {
                    (from_modules, local, whole) =
                        (linked.from_modules, linked.local, linked.modules);
                    (linked.source, tree)
                }
                Err(error) => {
                    errors = vec![error];
                    alone(&mut errors)
                }
            }
        }
    };
    let Prepared {
        mut program,
        names,
        all,
        ..
    } = prepare(parsed, signatures, libraries, host_records, &mut errors);
    program.analyzing = true;
    program.poisoned.extend(poisoned);
    for name in names.iter().filter(|name| !from_modules.contains(*name)) {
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
        local,
        modules: whole,
        sources,
    }
}

/// Analyzes `source`, as an editor would as it's typed: all its errors,
/// and the type of each expression. See `Analysis`. With `check`, host
/// calls are checked as `compile_checked` checks them, in the functions that
/// compile.
///
/// With `modules`, as for `compile_modules`, the program imports them: only
/// its own functions are analyzed, and what it uses from modules is named
/// by path, `sales.pricing.Quote`.
pub fn analyze(
    source: &str,
    bind: &HostModule,
    host_records: &[RecordDef],
    check: Option<&mut Check>,
    modules: Option<&mut Modules>,
) -> Analysis {
    match interface(bind) {
        Ok((signatures, libraries)) => analyze_with(
            source,
            &signatures,
            &libraries,
            host_records,
            check,
            modules,
        ),
        Err(error) => {
            let mut analysis = analyze_with(
                source,
                &HashMap::new(),
                &HashMap::new(),
                host_records,
                check,
                modules,
            );
            analysis.errors.insert(0, error);
            analysis
        }
    }
}

/// `analyze`, with the host's signatures and libraries by path.
pub(crate) fn analyze_with(
    source: &str,
    signatures: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
    host_records: &[RecordDef],
    check: Option<&mut Check>,
    modules: Option<&mut Modules>,
) -> Analysis {
    let mut analyzed = analyzed(source, signatures, libraries, host_records, check, modules);
    let hovers = hovers(&analyzed, signatures, libraries);
    let types = std::mem::take(&mut analyzed.program.types);
    let errors = analyzed.errors;
    let mut strings = string_args(source);
    for arg in &mut strings {
        arg.type_named(&types);
    }
    let modules = hovers
        .iter()
        .filter_map(|hover| hover.module.as_ref())
        .filter_map(|path| Some((path.clone(), analyzed.sources.get(path)?.clone())))
        .collect();
    Analysis {
        errors,
        types,
        strings,
        hovers,
        modules,
    }
}

/// What the names of records and functions in `tree` are: each use of a
/// record, in a type, a record literal or a generic call, and each function
/// defined, called or imported. And what the name after a `.` is: a field
/// with its type, or a method or library function with its signature; and
/// each field a record literal sets or a record declares. With each, where
/// the source defines it, if it does.
fn hovers(
    analyzed: &Analyzed,
    signatures: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
) -> Vec<Hover> {
    use cst::SyntaxKind as K;
    let (tree, program) = (&analyzed.tree, &analyzed.program);
    // What the program calls a function or record it imports from a
    // module, in the linked program.
    let global = |name: &str| -> String {
        analyzed
            .local
            .get(name)
            .cloned()
            .unwrap_or(name.to_string())
    };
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
    // Where something is defined: in the program, or in a module's source.
    type Place = (At, Option<String>);
    // Where each module linked in defines its records and functions, and
    // its records' fields, as `Quote.item`.
    let mut elsewhere: HashMap<(&str, String), At> = HashMap::new();
    for (path, source) in &analyzed.sources {
        let (tree, _) = syntax_tree(source);
        for node in tree.children() {
            if matches!(node.kind(), K::Fn | K::Record)
                && let Some(name) = first_name(&node)
            {
                elsewhere
                    .entry((path.as_str(), name.text().to_string()))
                    .or_insert(at(&name));
                for field in node.children().filter(|n| n.kind() == K::RecordField) {
                    if let Some(field) = first_name(&field) {
                        let key = format!("{}.{}", name.text(), field.text());
                        elsewhere.entry((path.as_str(), key)).or_insert(at(&field));
                    }
                }
            }
        }
    }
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
    // Where `name`, as the program calls it, is defined: in its source, or
    // for `linked`, a module's function or record, in the module's.
    let place = |name: &str, linked: &str| -> Option<Place> {
        if let Some(at) = defined.get(name) {
            return Some((*at, None));
        }
        let (module, original) = linked.rsplit_once('.')?;
        let at = elsewhere.get(&(module, original.to_string()))?;
        Some((*at, Some(module.to_string())))
    };
    let record = |name: &str| -> Option<(String, Option<Place>)> {
        let record = program.records.get(&global(name))?;
        let fields: Vec<String> = record
            .fields
            .iter()
            .map(|(field, t)| format!("{field}: {t}"))
            .collect();
        let text = format!("record {name} {{ {} }}", fields.join(", "));
        Some((text, place(name, &global(name))))
    };
    let function = |name: &str| -> Option<(String, Option<Place>)> {
        let linked = global(name);
        if let Some(f) = program.functions.get(&linked) {
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| match p.default.as_ref().and_then(literal_text) {
                    Some(default) => format!("{}: {} = {default}", p.name, p.ty),
                    None => format!("{}: {}", p.name, p.ty),
                })
                .collect();
            let ret = match program.known_return(&linked) {
                Some(Type::Nil) | None => String::new(),
                Some(t) => format!(" -> {t}"),
            };
            let text = format!("fn {name}({}){ret}", params.join(", "));
            return Some((text, place(name, &linked)));
        }
        let name = program.host_names.get(name)?;
        let signature = signatures.get(name)?;
        Some((signature_text(name, signature), None))
    };
    // A host function where an import item names it, by the host's name
    // for it: `db.query` in `from db import query as find`.
    let imported = |item: &cst::SyntaxNode| -> Option<(String, Option<Place>)> {
        // The namespace's path, `std.task`: what's between `from` and `import`.
        let library: String = item
            .parent()?
            .children_with_tokens()
            .filter_map(|e| e.into_token())
            .filter(|t| !t.kind().is_trivia())
            .skip(1)
            .take_while(|t| t.kind() == K::Ident || t.text() == ".")
            .map(|t| t.text().to_string())
            .collect();
        let name = first_name(item)?;
        if let Some(found) = libraries.get(&library) {
            // A library's member: `start` in `from std.task import start`.
            let member = codegen::library_members(*found)
                .into_iter()
                .find(|m| m.name == name.text())?;
            return Some((member.detail, None));
        }
        let name = format!("{library}.{}", name.text());
        if let Some(library) = libraries.get(&name) {
            return Some((format!("library {name} ({})", library.name()), None));
        }
        Some((signature_text(&name, signatures.get(&name)?), None))
    };
    // A record's field: `Account.name: str?`. `record` is its name in the
    // program, or for one it imports from a module, in the linked program.
    let field = |record: &str, name: &str| -> Option<(String, Option<Place>)> {
        let record = global(record);
        let (_, t) = program
            .records
            .get(&record)?
            .fields
            .iter()
            .find(|(f, _)| f == name)?;
        let key = (record.clone(), name.to_string());
        let place = match fields_at.get(&key) {
            Some(at) => Some((*at, None)),
            // A module's record's, in its source.
            None => record.rsplit_once('.').and_then(|(module, original)| {
                let at = elsewhere.get(&(module, format!("{original}.{name}")))?;
                Some((*at, Some(module.to_string())))
            }),
        };
        Some((format!("{record}.{name}: {t}"), place))
    };
    // The name after the `.` in `receiver.name` or `receiver.name(...)`.
    let member = |expr: &cst::SyntaxNode, name: &str| -> Option<(String, Option<Place>)> {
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
        // A function of a module imported whole, like `discount` in
        // `pricing.discount(x)`, by its path.
        if let Some(path) = analyzed.modules.get(&receiver.text().to_string()) {
            return function(&format!("{path}.{name}"));
        }
        // A library, like `log` in `log.info(...)`.
        let (path, library) = program.imports.get(&receiver.text().to_string())?;
        let found = codegen::library_members(*library)
            .into_iter()
            .find(|m| m.name == name)?;
        Some((format!("{path}.{}", found.detail), None))
    };
    // A module imported whole, by the name the program uses: `pricing` in
    // `from sales import pricing`.
    let module = |local: &str| -> Option<(String, Option<Place>)> {
        let path = analyzed.modules.get(local)?;
        Some((format!("module {path}"), Some(((0, 0), Some(path.clone())))))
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
            // Its name, or the name it's imported as: a host function, or
            // a module's function or record, by its path, or the module.
            K::ImportItem => imported(&parent).or_else(|| {
                let local = parent
                    .children_with_tokens()
                    .filter_map(|e| e.into_token())
                    .filter(|t| t.kind() == K::Ident)
                    .last()?;
                match analyzed.local.get(local.text()) {
                    Some(linked) => function(linked).or_else(|| record(linked)),
                    None => module(local.text()),
                }
            }),
            // Unless it's a variable, which has a type.
            K::NameRef => {
                let range = parent.text_range();
                let key = (usize::from(range.start()), usize::from(range.end()));
                if program.types.contains_key(&key) {
                    None
                } else {
                    module(name)
                }
            }
            _ => None,
        };
        if let Some((text, definition)) = described {
            let (start, end) = at(&token);
            let (definition, module) = match definition {
                Some((at, module)) => (Some(at), module),
                None => (None, None),
            };
            found.push(Hover {
                start,
                end,
                text: Some(text),
                definition,
                module,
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
                module: None,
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
/// function, what `strings` says can go there. With `modules`, the program
/// imports them, as for `analyze`; `paths` are the modules there are, which
/// an import's path completes to.
pub fn complete(
    source: &str,
    offset: usize,
    bind: &HostModule,
    host_records: &[RecordDef],
    strings: &mut Strings,
    modules: Option<&mut Modules>,
    paths: &[String],
) -> Option<Completion> {
    let (signatures, libraries) = interface(bind).ok()?;
    complete_with(
        source,
        offset,
        &signatures,
        &libraries,
        host_records,
        strings,
        modules,
        paths,
    )
}

/// `complete`, with the host's signatures and libraries by path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn complete_with(
    source: &str,
    offset: usize,
    signatures: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
    host_records: &[RecordDef],
    strings: &mut Strings,
    mut modules: Option<&mut Modules>,
    paths: &[String],
) -> Option<Completion> {
    let byte = source
        .char_indices()
        .map(|(b, _)| b)
        .chain([source.len()])
        .nth(offset)?;
    if let Some(mut arg) = strings::string_arg_at(&lex(source).tokens, byte) {
        if !arg.named.is_empty() {
            let analysis = analyzed(source, signatures, libraries, host_records, None, modules);
            arg.type_named(&analysis.program.types);
        }
        let members = strings(&arg, byte - arg.start)?;
        let of = format!("{} string", arg.function);
        return Some(Completion { of, members });
    }
    let reborrowed = modules.as_deref_mut();
    let host = (signatures, libraries);
    if let Some(imports) = complete_import(source, byte, host, reborrowed, paths) {
        return imports;
    }
    let analysis = analyzed(
        source,
        signatures,
        libraries,
        host_records,
        None,
        modules.as_deref_mut(),
    );
    let (tree, program) = (&analysis.tree, &analysis.program);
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
    // A library, or a module imported whole, unless a variable has its name.
    let name = receiver.text().to_string();
    if let Some(path) = analysis.modules.get(&name) {
        if receiver.kind() != cst::SyntaxKind::NameRef {
            return None;
        }
        // Its functions: `pricing.discount(x)` calls one.
        let members: Vec<Member> = module_members(path, modules, &[])?
            .into_iter()
            .filter(|m| m.kind == "function")
            .collect();
        return Some(Completion {
            of: path.clone(),
            members,
        });
    }
    let (path, library) = program.imports.get(&name)?;
    (receiver.kind() == cst::SyntaxKind::NameRef).then(|| Completion {
        of: path.clone(),
        members: codegen::library_members(*library),
    })
}

/// What can go at byte `at` of `source` if it's in an import: after `from`,
/// the libraries; after `from host import` or a comma, the host's functions
/// and the libraries it enables outside its own libraries, and after
/// `from db import`, those in its library `db`. Each leaves
/// out what's imported already. None if `at` isn't in an import, and
/// `Some(None)` if it's in one where nothing can go.
///
/// Modules too: after `from` and after each `.` in a module's path, the
/// next names of `paths`, so `sales` and then `pricing` for `sales.pricing`;
/// and after `from sales.pricing import`, its functions and records, from
/// its source, which `modules` gives, and the modules under it.
fn complete_import(
    source: &str,
    at: usize,
    (signatures, libraries): Host,
    modules: Option<&mut Modules>,
    paths: &[String],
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
    let from = before.iter().rposition(|t| {
        t.kind == syntax::Kind::Keyword && (t.text == "from" || t.text == "import") && t.starts_line
    })?;
    let import = &before[from..];
    // An import spans lines only after a comma.
    let continues = |pair: &[&syntax::Token]| !pair[1].starts_line || pair[0].text == ",";
    let last = import.last()?;
    let gap = &source[last.end..word];
    if !import.windows(2).all(continues) || (gap.contains('\n') && last.text != ",") {
        return None;
    }
    if import[0].text == "import" {
        return Some(whole_import_names(import, gap, libraries));
    }
    let member = |name: &str, detail: String, kind: &str| Member {
        name: name.to_string(),
        detail,
        kind: kind.to_string(),
    };
    let is_import = |t: &&syntax::Token| t.kind == syntax::Kind::Keyword && t.text == "import";
    let path_end = import.iter().position(is_import).unwrap_or(import.len());
    // The path's names, `sales` and `pricing`, if it's names joined by dots.
    let path: Option<Vec<&str>> = import[1..path_end]
        .iter()
        .enumerate()
        .map(|(i, t)| match (i % 2, t.kind) {
            (0, syntax::Kind::Name) => Some(Some(t.text.as_str())),
            (1, _) if t.text == "." => Some(None),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(|names| names.into_iter().flatten().collect());
    // In a module's path, past a `.`: `from sales.▮` or `from sales.pr▮`.
    if path_end == import.len() && last.text == "." && gap.is_empty() {
        let Some(prefix) = path else {
            return Some(None);
        };
        return Some(next_names(&prefix, (signatures, libraries), paths));
    }
    if import.len() == 1 {
        // `from▮` is still the keyword.
        if gap.is_empty() {
            return Some(None);
        }
        let mut members = Vec::new();
        let mut roots: Vec<&str> = signatures
            .keys()
            .chain(libraries.keys())
            .filter_map(|key| key.split('.').next())
            .collect();
        roots.sort();
        roots.dedup();
        for library in roots {
            members.push(member(library, format!("namespace {library}"), "module"));
        }
        if let Some(Completion { members: more, .. }) =
            next_names(&[], (signatures, libraries), paths)
        {
            members.extend(more);
        }
        let of = "libraries".to_string();
        return Some(Some(Completion { of, members }));
    }
    let depth = import.iter().fold(0i32, |depth, t| match t.text.as_str() {
        "(" | "[" => depth + 1,
        ")" | "]" => depth - 1,
        _ => depth,
    });
    let listing = path_end < import.len()
        && depth == 0
        && (last.text == "import" || last.text == ",")
        && (last.text == "," || !gap.is_empty());
    let (true, Some(path)) = (listing, path) else {
        return Some(None);
    };
    let library = path.join(".");
    let library = library.as_str();
    let imported = imported_names(&tokens, library, typing);
    let members: Vec<Member> = match library {
        _ if !link::hosts_library(library, signatures, libraries) => {
            match module_members(library, modules, paths) {
                Some(members) => members,
                None => return Some(None),
            }
        }
        // A library's members: `start` for `from std.task import`.
        _ if libraries.contains_key(library) => codegen::library_members(libraries[library]),
        _ => {
            // The host's functions and the libraries it enables in the
            // library, by their names in it.
            let in_library = |key: &'_ str| match key.rsplit_once('.') {
                Some((in_library, name)) if in_library == library => Some(name.to_string()),
                _ => None,
            };
            let mut found: Vec<Member> = signatures
                .iter()
                .filter_map(|(key, signature)| {
                    let name = in_library(key)?;
                    Some(member(&name, signature_text(&name, signature), "function"))
                })
                .chain(libraries.iter().filter_map(|(path, l)| {
                    let name = in_library(path)?;
                    Some(member(
                        &name,
                        format!("library {path} ({})", l.name()),
                        "module",
                    ))
                }))
                .collect();
            if found.is_empty() {
                return Some(None);
            }
            found.sort_by(|a, b| a.name.cmp(&b.name));
            found
        }
    };
    let members = members
        .into_iter()
        .filter(|m| !imported.contains(&m.name))
        .collect();
    let of = library.to_string();
    Some(Some(Completion { of, members }))
}

/// What can follow `import`, or a `.` in the path after it: the next name
/// of each library's path, `std` for `import▮` and `math` for `import std.▮`.
fn whole_import_names(
    import: &[&syntax::Token],
    gap: &str,
    libraries: &HashMap<String, Library>,
) -> Option<Completion> {
    let path = &import[1..];
    let after_dot = path.last().is_some_and(|t| t.text == ".") && gap.is_empty();
    if !(after_dot || path.is_empty() && !gap.is_empty()) {
        return None;
    }
    let mut prefix = Vec::new();
    for (i, t) in path.iter().enumerate() {
        match (i % 2, t.kind) {
            (0, syntax::Kind::Name) => prefix.push(t.text.as_str()),
            (1, _) if t.text == "." => {}
            _ => return None,
        }
    }
    let mut next: std::collections::BTreeMap<String, String> = Default::default();
    for (key, library) in libraries {
        let names: Vec<&str> = key.split('.').collect();
        if names.len() > prefix.len() && names[..prefix.len()] == *prefix {
            let full = names[..=prefix.len()].join(".");
            let detail = if names.len() == prefix.len() + 1 {
                format!("library {full} ({})", library.name())
            } else {
                format!("namespace {full}")
            };
            next.insert(names[prefix.len()].to_string(), detail);
        }
    }
    let members: Vec<Member> = next
        .into_iter()
        .map(|(name, detail)| Member {
            name,
            detail,
            kind: "module".into(),
        })
        .collect();
    (!members.is_empty()).then(|| Completion {
        of: match prefix[..] {
            [] => "libraries".to_string(),
            _ => prefix.join("."),
        },
        members,
    })
}

/// What can follow `prefix` in a module's path, `sales` for none and
/// `pricing` for `sales`: the next name of each of `paths` under it. None if
/// there's none, or it's the host's.
fn next_names(
    prefix: &[&str],
    (signatures, libraries): Host,
    paths: &[String],
) -> Option<Completion> {
    if prefix
        .first()
        .is_some_and(|root| link::hosts_library(root, signatures, libraries))
    {
        // The host's namespaces under it: `db` for `acme` and `acme.db.query`.
        let mut next: Vec<&str> = signatures
            .keys()
            .chain(libraries.keys())
            .filter_map(|key| {
                let names: Vec<&str> = key.split('.').collect();
                let namespace = &names[..names.len() - 1];
                (namespace.len() > prefix.len() && namespace[..prefix.len()] == *prefix)
                    .then(|| namespace[prefix.len()])
            })
            .collect();
        next.sort();
        next.dedup();
        let members: Vec<Member> = next
            .into_iter()
            .map(|name| Member {
                name: name.to_string(),
                detail: format!("namespace {}.{name}", prefix.join(".")),
                kind: "module".into(),
            })
            .collect();
        return (!members.is_empty()).then(|| Completion {
            of: prefix.join("."),
            members,
        });
    }
    // Each next name, and whether it ends a module's path.
    let mut next: std::collections::BTreeMap<&str, bool> = Default::default();
    for path in paths {
        let names: Vec<&str> = path.split('.').collect();
        if names.len() > prefix.len()
            && names[..prefix.len()] == *prefix
            && !link::hosts_library(path, signatures, libraries)
        {
            *next.entry(names[prefix.len()]).or_default() |= names.len() == prefix.len() + 1;
        }
    }
    if next.is_empty() {
        return None;
    }
    let members = next
        .into_iter()
        .map(|(name, whole)| {
            let full: Vec<&str> = prefix.iter().copied().chain([name]).collect();
            let full = full.join(".");
            Member {
                name: name.to_string(),
                detail: if whole {
                    format!("module {full}")
                } else {
                    format!("modules in {full}")
                },
                kind: "module".into(),
            }
        })
        .collect();
    let of = match prefix {
        [] => "libraries".to_string(),
        _ => format!("modules in {}", prefix.join(".")),
    };
    Some(Completion { of, members })
}

/// What module `library` has to import: its functions and records, from its
/// source, as far as it parses, and the modules in it, from `paths`. None
/// if it has nothing.
fn module_members(
    library: &str,
    modules: Option<&mut Modules>,
    paths: &[String],
) -> Option<Vec<Member>> {
    let mut members = Vec::new();
    if let Some(Ok(Some(source))) = modules.map(|modules| modules(library)) {
        let wanted = syntax::wanted_from(&lex(&source).tokens);
        let parsed = Parser::new(lex(&source), &wanted)
            .recovering()
            .source()
            .unwrap_or_default();
        for f in &parsed.functions {
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| match p.default.as_ref().and_then(literal_text) {
                    Some(default) => format!("{}: {} = {default}", p.name, p.ty),
                    None => format!("{}: {}", p.name, p.ty),
                })
                .collect();
            let ret = match &f.ret {
                Some(Type::Nil) | None => String::new(),
                Some(t) => format!(" -> {t}"),
            };
            members.push(Member {
                name: f.name.clone(),
                detail: format!("fn {}({}){ret}", f.name, params.join(", ")),
                kind: "function".into(),
            });
        }
        for record in &parsed.records {
            let fields: Vec<String> = record
                .fields
                .iter()
                .map(|(field, t)| format!("{field}: {t}"))
                .collect();
            members.push(Member {
                name: record.name.clone(),
                detail: format!("record {} {{ {} }}", record.name, fields.join(", ")),
                kind: "type".into(),
            });
        }
    }
    let prefix: Vec<&str> = library.split('.').collect();
    let no_host = (&HashMap::new(), &HashMap::new());
    if let Some(Completion { members: more, .. }) = next_names(&prefix, no_host, paths) {
        members.extend(more);
    }
    members.sort_by(|a, b| a.name.cmp(&b.name));
    (!members.is_empty()).then_some(members)
}

/// The names `tokens`' imports import from `library`, but for the one at
/// byte `skip`.
fn imported_names(tokens: &[syntax::Token], library: &str, skip: Option<usize>) -> Vec<String> {
    let mut names = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        if token.kind != syntax::Kind::Keyword || token.text != "from" || !token.starts_line {
            continue;
        }
        // Its library's path, `sales.pricing`: what's before `import`.
        let path: String = tokens[i + 1..]
            .iter()
            .take_while(|t| t.kind == syntax::Kind::Name || t.text == ".")
            .map(|t| t.text.as_str())
            .collect();
        if path != library {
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
    libraries: &HashMap<String, Library>,
    host_records: &[RecordDef],
    check: &mut Check,
    optimize: bool,
    modules: Option<&mut Modules>,
) -> Result<String> {
    for name in signatures.keys() {
        check_host_name(name).map_err(CompileError::new)?;
    }
    check_libraries(libraries.keys(), &|name| signatures.contains_key(name))
        .map_err(CompileError::new)?;
    let host_names: Vec<String> = host_records.iter().map(|r| r.name.clone()).collect();
    let Some(modules) = modules else {
        let parsed = Parser::new(lexed(source)?, &host_names).source()?;
        return text_of(
            parsed,
            signatures,
            libraries,
            host_records,
            check,
            optimize,
            &HashSet::new(),
        );
    };
    let mut linker = link::Linker::new(modules, signatures, libraries, host_names);
    let program = linker.program(source)?;
    // Each module compiles on its own first, after those it imports, so
    // what's wrong with it is said of it.
    for (index, path) in linker.libraries() {
        let linked = linker.link(index).map_err(|e| link::in_module(&path, e))?;
        text_of(
            linked.source,
            signatures,
            libraries,
            host_records,
            check,
            false,
            &linked.from_modules,
        )
        .map_err(|e| link::in_module(&path, e))?;
    }
    let linked = linker.link(program)?;
    text_of(
        linked.source,
        signatures,
        libraries,
        host_records,
        check,
        optimize,
        &linked.from_modules,
    )
}

/// The VM's text format of `parsed`, a whole program. `checked_already` are
/// the functions from modules, whose calls to host functions the host
/// checked already.
fn text_of(
    parsed: syntax::Source,
    signatures: &HashMap<String, Signature>,
    libraries: &HashMap<String, Library>,
    host_records: &[RecordDef],
    check: &mut Check,
    optimize: bool,
    checked_already: &HashSet<String>,
) -> Result<String> {
    let mut errors = Vec::new();
    let Prepared {
        mut program,
        names,
        all,
        host_order,
    } = prepare(parsed, signatures, libraries, host_records, &mut errors);
    if let Some(first) = errors.into_iter().next() {
        return Err(first);
    }
    program.optimize = optimize;
    for name in &names {
        let before = program.host_calls.len();
        program.compile(name)?;
        if checked_already.contains(name) {
            program.host_calls.truncate(before);
        }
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
    let used: std::collections::BTreeMap<&String, Library> =
        program.imports.values().map(|(p, l)| (p, *l)).collect();
    for (path, library) in used {
        out.push_str(&format!("(library {path} {})\n", library.name()));
    }
    for (index, (name, fields)) in all.iter().enumerate() {
        let fields: String = fields.iter().map(|(f, t)| format!(" ({f} {t})")).collect();
        let head = if index < host_records.len() {
            "host_record"
        } else {
            "record"
        };
        out.push_str(&format!("({head} {name}{fields})\n"));
    }
    // Modules, and aliases, can import one host function by several names.
    let mut imported = HashSet::new();
    for local in &host_order {
        let h = &program.hosts[local];
        let name = program.import_name(local);
        if !imported.insert(name.clone()) {
            continue;
        }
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
