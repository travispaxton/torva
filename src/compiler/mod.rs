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
//! the host requires the program to define, with their signatures.

mod codegen;
mod syntax;

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use codegen::{ProgramCompiler, Record, builtin};
use syntax::{Function, Param, Parser, tokenize};

use crate::program::{Module, Type};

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
#[derive(Clone, Debug)]
pub struct Signature {
    pub params: Vec<(String, Type)>,
    pub returns: Type,
}

/// `(int, int) -> int`
fn shape<'a>(params: impl Iterator<Item = &'a Type>, returns: &Type) -> String {
    let params: Vec<String> = params.map(Type::to_string).collect();
    format!("({}) -> {returns}", params.join(", "))
}

/// Compiles `source` into a program.
pub fn compile(source: &str) -> Result<Module> {
    compile_with(source, &HashMap::new(), &HashMap::new())
}

/// Like `compile`, with the signatures of the host's functions, and those of
/// the functions the program must define (`exports`).
pub fn compile_with(
    source: &str,
    hosts: &HashMap<String, Signature>,
    exports: &HashMap<String, Signature>,
) -> Result<Module> {
    let text = compile_to_text(source, hosts)?;
    let module =
        Module::from_text(&text).map_err(|e| CompileError(format!("internal error: {e}")))?;
    module.check(exports).map_err(CompileError)?;
    Ok(module)
}

impl Module {
    /// Checks that the module defines each function in `exports`, with that
    /// signature, for a host about to run a module it loaded.
    pub fn check(&self, exports: &HashMap<String, Signature>) -> std::result::Result<(), String> {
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
pub fn compile_to_text(source: &str, signatures: &HashMap<String, Signature>) -> Result<String> {
    let parsed = Parser::new(tokenize(source)?)?.source()?;
    let mut imports = HashMap::new();
    let mut hosts: HashMap<String, Rc<Function>> = HashMap::new();
    let mut host_order = Vec::new();
    for item in &parsed.imports {
        for entry in &item.names {
            let name = &entry.name;
            if item.library == "host" {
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
                    (None, Some(signature)) => (
                        signature
                            .params
                            .iter()
                            .map(|(name, ty)| Param {
                                name: name.clone(),
                                ty: ty.clone(),
                            })
                            .collect(),
                        signature.returns.clone(),
                    ),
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
            if name != "task" {
                return Err(error(item.line, format!("torva has no {name}")));
            }
            imports.insert(name.clone(), format!("torva.{name}"));
        }
    }
    let mut seen = std::collections::HashSet::new();
    for function in &parsed.functions {
        if !seen.insert(&function.name)
            || builtin(&function.name).is_some()
            || hosts.contains_key(&function.name)
        {
            return Err(error(
                function.line,
                format!("function {} already defined", function.name),
            ));
        }
    }
    let records = parsed
        .records
        .iter()
        .enumerate()
        .map(|(index, r)| {
            let record = Record {
                index: index as u32,
                fields: r.fields.clone(),
            };
            (r.name.clone(), record)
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
    let mut out = String::new();
    for record in &parsed.records {
        let fields: String = record
            .fields
            .iter()
            .map(|(f, t)| format!(" ({f} {t})"))
            .collect();
        out.push_str(&format!("(record {}{fields})\n", record.name));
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
