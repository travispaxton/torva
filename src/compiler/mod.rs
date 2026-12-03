//! Compiles the Torva language to a `Module`.
//!
//! ```
//! let program = torva::compile("fn double(x: int) { return x * 2 }")?;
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
mod syntax;

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use codegen::{ProgramCompiler, Record, builtin};
pub use syntax::wanted_records;
use syntax::{Expr, Function, Param, Parser, tokenize};

use crate::program::{Module, RecordDef, Type};
use crate::value::Value;

/// A compile error, with the line it was found on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError(pub String);

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CompileError {}

type Result<T> = std::result::Result<T, CompileError>;

fn error(line: usize, message: impl fmt::Display) -> CompileError {
    CompileError(format!("line {line}: {message}"))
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
}

/// The expression a default stands for, in a call that leaves it out.
fn default_expr(value: &Value, line: usize) -> Expr {
    match value {
        Value::Bool(b) => Expr::Bool(*b),
        Value::Int(n) => Expr::Int(*n),
        Value::Float(x) => Expr::Float(*x),
        Value::Str(s) => Expr::Str(s.to_string()),
        Value::List(_) => Expr::List(Vec::new(), line),
        Value::Map(_) => Expr::Map(Vec::new(), line),
        _ => Expr::Nil,
    }
}

/// The value a parameter's default literal is, as a `ty`: an int literal for
/// a float parameter is a float.
pub(crate) fn default_value(expr: &Expr, ty: &Type) -> Value {
    let number = |n: i64| {
        if *ty == Type::Float {
            Value::Float(n as f64)
        } else {
            Value::Int(n)
        }
    };
    match expr {
        Expr::Bool(b) => Value::Bool(*b),
        Expr::Int(n) => number(*n),
        Expr::Float(x) => Value::Float(*x),
        Expr::Unary(_, operand, _) => match **operand {
            Expr::Int(n) => number(n.wrapping_neg()),
            Expr::Float(x) => Value::Float(-x),
            _ => Value::Nil,
        },
        Expr::Str(s) => Value::from(s.as_str()),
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
        let (literal, fits) = match default {
            Expr::Nil => ("nil", matches!(param.ty, Type::Nil | Type::Any)),
            Expr::Bool(_) => ("bool", matches!(param.ty, Type::Bool | Type::Any)),
            Expr::Int(_) => (
                "int",
                matches!(param.ty, Type::Int | Type::Float | Type::Any),
            ),
            Expr::Unary(_, operand, _) if matches!(**operand, Expr::Int(_)) => (
                "int",
                matches!(param.ty, Type::Int | Type::Float | Type::Any),
            ),
            Expr::Float(_) | Expr::Unary(..) => {
                ("float", matches!(param.ty, Type::Float | Type::Any))
            }
            Expr::Str(_) => ("str", matches!(param.ty, Type::Str | Type::Any)),
            Expr::List(..) => ("[]", matches!(param.ty, Type::List(_))),
            Expr::Map(..) => ("{}", matches!(param.ty, Type::Map(..))),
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
    pub line: usize,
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

/// Checks a host call as the program compiles; `Err` fails the compile at
/// the call's line.
pub type Check<'a> = dyn FnMut(&HostCall) -> std::result::Result<(), String> + 'a;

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

/// Like `compile`, with the signatures of the host's functions, those of the
/// functions the program must define (`exports`), and the records the host
/// declares, which the signatures refer to by index.
pub fn compile_with(
    source: &str,
    hosts: &HashMap<String, Signature>,
    exports: &HashMap<String, Signature>,
    records: &[RecordDef],
) -> Result<Module> {
    compile_checked(source, hosts, exports, records, &mut |_| Ok(()))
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
    let text = checked_text(source, hosts, records, check)?;
    let module = Module::from_text(&text).map_err(|e| {
        CompileError(if records.is_empty() {
            format!("internal error: {e}")
        } else {
            format!("invalid host records: {e}")
        })
    })?;
    module.check(exports, records).map_err(CompileError)?;
    Ok(module)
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
    checked_text(source, signatures, host_records, &mut |_| Ok(()))
}

fn checked_text(
    source: &str,
    signatures: &HashMap<String, Signature>,
    host_records: &[RecordDef],
    check: &mut Check,
) -> Result<String> {
    let host_names: Vec<String> = host_records.iter().map(|r| r.name.clone()).collect();
    let parsed = Parser::new(tokenize(source)?, &host_names)?.source()?;
    let mut imports = HashMap::new();
    let mut hosts: HashMap<String, Rc<Function>> = HashMap::new();
    let mut host_order = Vec::new();
    let mut generics: HashMap<&str, &Signature> = HashMap::new();
    let mut imported = std::collections::HashSet::new();
    for item in &parsed.imports {
        for entry in &item.names {
            let name = &entry.name;
            if !imported.insert(name) {
                return Err(error(item.line, format!("{name} is already imported")));
            }
            if item.library == "host" {
                if let Some(signature) = signatures.get(name).filter(|s| s.generic) {
                    if entry.signature.is_some() {
                        return Err(error(
                            item.line,
                            format!("{name} is generic; import it without a signature"),
                        ));
                    }
                    generics.insert(name, signature);
                    continue;
                }
                let (params, ret) = match (&entry.signature, signatures.get(name)) {
                    (Some((params, ret)), Some(host)) => {
                        let declared = shape(params.iter().map(|p| &p.ty), ret);
                        let provided = shape(host.params.iter().map(|(_, t)| t), &host.returns);
                        if declared != provided {
                            return Err(error(
                                item.line,
                                format!(
                                    "{name}{declared} disagrees with the host's {name}{provided}"
                                ),
                            ));
                        }
                        (params.clone(), ret.clone())
                    }
                    (Some((params, ret)), None) => (params.clone(), ret.clone()),
                    (None, Some(signature)) => {
                        (host_params(signature, item.line), signature.returns.clone())
                    }
                    (None, None) => {
                        return Err(error(
                            item.line,
                            format!(
                                "host function {name} needs a signature, like {name}(x: int) -> int"
                            ),
                        ));
                    }
                };
                let host = Function {
                    name: name.clone(),
                    params,
                    ret: Some(ret),
                    body: Vec::new(),
                    line: item.line,
                };
                host_order.push(name.clone());
                hosts.insert(name.clone(), Rc::new(host));
                continue;
            }
            if entry.signature.is_some() {
                return Err(error(item.line, "only host functions declare a signature"));
            }
            if item.library != "torva" {
                return Err(error(
                    item.line,
                    format!("unknown library {}", item.library),
                ));
            }
            if !["task", "math", "log"].contains(&name.as_str()) {
                return Err(error(item.line, format!("torva has no {name}")));
            }
            imports.insert(name.clone(), format!("torva.{name}"));
        }
    }
    // Each use of a generic host function with a record is its own import.
    for (base, record, line) in &parsed.instances {
        let Some(signature) = generics.get(base.as_str()) else {
            return Err(error(
                *line,
                format!("{base}[{record}]: {base} is not a generic host function"),
            ));
        };
        let Some(index) = host_records.iter().position(|r| &r.name == record) else {
            return Err(error(
                *line,
                format!("{base}[{record}] needs a record the host declares"),
            ));
        };
        let name = format!("{base}.{record}");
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
        };
        host_order.push(name.clone());
        hosts.insert(name, Rc::new(host));
    }
    for host in hosts.values() {
        check_defaults(&host.name, &host.params, host.line)?;
    }
    let mut seen = std::collections::HashSet::new();
    for function in &parsed.functions {
        check_defaults(&function.name, &function.params, function.line)?;
        if !seen.insert(&function.name)
            || builtin(&function.name).is_some()
            || hosts.contains_key(&function.name)
            || generics.contains_key(function.name.as_str())
        {
            return Err(error(
                function.line,
                format!("function {} already defined", function.name),
            ));
        }
    }
    // The host's records come first, so its signatures' indices hold.
    let all: Vec<(&String, &Vec<(String, Type)>)> = host_records
        .iter()
        .map(|r| (&r.name, &r.fields))
        .chain(parsed.records.iter().map(|r| (&r.name, &r.fields)))
        .collect();
    let records = all
        .iter()
        .enumerate()
        .map(|(index, (name, fields))| {
            let record = Record {
                index: index as u32,
                fields: (*fields).clone(),
            };
            ((*name).clone(), record)
        })
        .collect();
    let names: Vec<String> = parsed.functions.iter().map(|f| f.name.clone()).collect();
    let mut program = ProgramCompiler::new(parsed.functions, imports, hosts, records);
    for name in &names {
        program.compile(name)?;
    }
    // Wrappers made while compiling can make more, so this list can grow.
    let mut i = 0;
    while let Some(wrapper) = program.wrappers.get(i).cloned() {
        program.compile(&wrapper)?;
        i += 1;
    }
    let mut calls = std::mem::take(&mut program.host_calls);
    calls.sort_by_key(|call| call.line);
    for call in &calls {
        check(call).map_err(|message| {
            let callee = match &call.record {
                Some(record) => format!("{}[{record}]", call.function),
                None => call.function.clone(),
            };
            error(call.line, format!("{callee}: {message}"))
        })?;
    }
    let mut out = String::new();
    for (index, (name, fields)) in all.iter().enumerate() {
        let fields: String = fields.iter().map(|(f, t)| format!(" ({f} {t})")).collect();
        let head = if index < host_records.len() {
            "host_record"
        } else {
            "record"
        };
        out.push_str(&format!("({head} {name}{fields})\n"));
    }
    for name in &host_order {
        let h = &program.hosts[name];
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
