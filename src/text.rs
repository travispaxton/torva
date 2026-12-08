//! The human-readable program format:
//!
//! ```text
//! ; comment
//! (func fib (params int) (returns int) (registers 5)
//!   (load_int r1 2)
//!   (lt r2 r0 r1)
//!   (jump_unless r2 recurse)   ; strings: "a \"quoted\" word\n"
//!   (ret r0)
//!   (label recurse)
//!   ...
//!   (handler try_start try_end on_error r4))   ; catch throws in try_start..try_end
//! ```
//!
//! A function whose last parameters have defaults lists them after its
//! params: `(func greet (params str str) (defaults "hello") ...)`. Each is
//! `nil`, `true`, `false`, a number, a string, `list` (an empty list) or `map`
//! (an empty map).
//!
//! Directives (`label`, `handler`, `line`) may appear anywhere in a function
//! body. `(line N)` says the instructions after it come from source line N.
//!
//! A function or record from a Torva module is named by its path:
//! `(func sales.pricing.discount ...)`.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;
use std::sync::Arc;

use crate::program::{
    Arg, FORMAT, Function, Handler, Import, Kind, Library, Line, Module, Op, RecordDef, Type,
    check_format, is_import_name, is_path, is_symbol,
};
use crate::value::{ErrorKind, Str, Value};

enum Sexp {
    Atom(String, usize),
    Str(String, usize),
    List(Vec<Sexp>, usize),
}

impl Sexp {
    fn line(&self) -> usize {
        match self {
            Sexp::Atom(_, line) | Sexp::Str(_, line) | Sexp::List(_, line) => *line,
        }
    }

    fn atom(&self) -> Option<&str> {
        match self {
            Sexp::Atom(text, _) => Some(text),
            _ => None,
        }
    }

    fn list(&self) -> Option<&[Sexp]> {
        match self {
            Sexp::List(items, _) => Some(items),
            _ => None,
        }
    }
}

/// Collects the string and type constants instructions refer to, storing
/// each distinct one once.
#[derive(Default)]
struct Constants {
    string_index: HashMap<String, u32>,
    strings: Vec<Str>,
    type_index: HashMap<String, u32>,
    types: Vec<Type>,
}

impl Constants {
    fn string(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.string_index.get(s) {
            return i;
        }
        let i = self.strings.len() as u32;
        self.string_index.insert(s.to_string(), i);
        self.strings.push(Arc::new(s.to_string()));
        i
    }

    fn type_(&mut self, t: Type) -> u32 {
        let key = t.to_string();
        if let Some(&i) = self.type_index.get(&key) {
            return i;
        }
        let i = self.types.len() as u32;
        self.type_index.insert(key, i);
        self.types.push(t);
        i
    }
}

/// Record, function and import names, resolved to their indexes.
#[derive(Default)]
struct Names {
    records: HashMap<String, u32>,
    functions: HashMap<String, u32>,
    hosts: HashMap<String, u32>,
}

impl Names {
    fn type_(&self, text: &str, line: usize) -> Result<Type, String> {
        Type::parse(text, &|name| self.records.get(name).copied())
            .ok_or_else(|| format!("line {line}: unknown type {text}"))
    }
}

pub fn parse(text: &str) -> Result<Module, String> {
    let forms = read(text)?;
    let (first, forms) = forms.split_first().ok_or("expected (version N) first")?;
    match first.list() {
        Some([keyword, version]) if keyword.atom() == Some("version") => {
            let version = version.atom().and_then(|v| v.parse().ok());
            check_format(version.ok_or("expected (version N) first")?)
                .map_err(|e| format!("line {}: {e}", first.line()))?;
        }
        _ => return Err(format!("line {}: expected (version N) first", first.line())),
    }
    let record_forms: Vec<&Sexp> = forms
        .iter()
        .filter(|f| matches!(head(f), Some("record" | "host_record")))
        .collect();
    let mut names = Names::default();
    // Record names come first, since any type may name any record.
    for (index, form) in record_forms.iter().enumerate() {
        let name = form
            .list()
            .and_then(|l| l.get(1))
            .and_then(Sexp::atom)
            .ok_or_else(|| {
                format!(
                    "line {}: expected (record NAME (FIELD TYPE)...)",
                    form.line()
                )
            })?;
        if names
            .records
            .insert(name.to_string(), index as u32)
            .is_some()
        {
            return Err(format!("line {}: duplicate record {name}", form.line()));
        }
    }
    let records = record_forms
        .iter()
        .map(|form| record(form, &names))
        .collect::<Result<Vec<_>, _>>()?;
    let libraries = forms
        .iter()
        .filter(|f| head(f) == Some("library"))
        .map(library)
        .collect::<Result<Vec<_>, _>>()?;
    let imports = forms
        .iter()
        .filter(|f| head(f) == Some("import"))
        .map(|form| import(form, &names))
        .collect::<Result<Vec<_>, _>>()?;
    let headers = forms
        .iter()
        .filter(|f| {
            !matches!(
                head(f),
                Some("library" | "record" | "host_record" | "import")
            )
        })
        .map(|form| header(form, &names))
        .collect::<Result<Vec<_>, _>>()?;
    for (index, i) in imports.iter().enumerate() {
        names.hosts.insert(i.name.clone(), index as u32);
    }
    for (index, h) in headers.iter().enumerate() {
        if names
            .functions
            .insert(h.name.to_string(), index as u32)
            .is_some()
        {
            return Err(format!("line {}: duplicate function {}", h.line, h.name));
        }
    }
    let mut constants = Constants::default();
    let mut functions = Vec::new();
    for h in headers {
        let (code, handlers, lines) = body_code(h.body, &names, &mut constants)?;
        functions.push(Function {
            name: h.name.to_string(),
            params: h.params,
            defaults: h.defaults,
            returns: h.returns,
            registers: h.registers,
            code,
            handlers,
            lines,
        });
    }
    Module::new(
        libraries,
        records,
        constants.types,
        imports,
        functions,
        constants.strings,
    )
}

/// `(library PATH NAME)`: the module uses library NAME, at PATH.
fn library(form: &Sexp) -> Result<(String, Library), String> {
    let line = form.line();
    match form
        .list()
        .map(|l| l.iter().map(Sexp::atom).collect::<Vec<_>>())
    {
        Some(atoms) if atoms.len() == 3 => {
            let (path, name) = (atoms[1].unwrap_or(""), atoms[2].unwrap_or(""));
            let library = Library::from_name(name)
                .ok_or_else(|| format!("line {line}: no library {name}"))?;
            Ok((path.to_string(), library))
        }
        _ => Err(format!("line {line}: expected (library PATH NAME)")),
    }
}

/// The keyword a top-level form starts with.
fn head(form: &Sexp) -> Option<&str> {
    form.list()?.first()?.atom()
}

/// `(record NAME (FIELD TYPE)...)`, or `host_record` for one the host declared.
fn record(form: &Sexp, names: &Names) -> Result<RecordDef, String> {
    let line = form.line();
    let expected = || format!("line {line}: expected (record NAME (FIELD TYPE)...)");
    let [_, name, fields @ ..] = form.list().ok_or_else(expected)? else {
        return Err(expected());
    };
    Ok(RecordDef {
        host: head(form) == Some("host_record"),
        name: name.atom().ok_or_else(expected)?.to_string(),
        fields: fields
            .iter()
            .map(|field| {
                let [field, t] = field.list().ok_or_else(expected)? else {
                    return Err(expected());
                };
                let field = field.atom().ok_or_else(expected)?;
                Ok((
                    field.to_string(),
                    names.type_(t.atom().ok_or_else(expected)?, line)?,
                ))
            })
            .collect::<Result<_, String>>()?,
    })
}

/// `(import NAME (params TYPE...) (returns TYPE))`
fn import(form: &Sexp, names: &Names) -> Result<Import, String> {
    let line = form.line();
    let expected =
        || format!("line {line}: expected (import NAME (params TYPE...) (returns TYPE))");
    let [_, name, params, returns] = form.list().ok_or_else(expected)? else {
        return Err(expected());
    };
    let name = name
        .atom()
        .filter(|n| is_import_name(n))
        .ok_or_else(expected)?;
    let parse_type = |text: &str| names.type_(text, line);
    let [returns] = clause(returns, "returns", &expected)?[..] else {
        return Err(expected());
    };
    Ok(Import {
        name: name.to_string(),
        params: clause(params, "params", &expected)?
            .into_iter()
            .map(parse_type)
            .collect::<Result<_, _>>()?,
        returns: parse_type(returns)?,
    })
}

/// How deeply lists may nest. Modules nest a few levels; this keeps deep
/// input from overflowing the stack when its lists are dropped.
const MAX_NESTING: usize = 64;

fn read(text: &str) -> Result<Vec<Sexp>, String> {
    let mut stack: Vec<(Vec<Sexp>, usize)> = vec![(Vec::new(), 0)];
    let mut line = 1;
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        match c {
            '\n' => line += 1,
            ';' => while chars.next_if(|&(_, c)| c != '\n').is_some() {},
            '(' if stack.len() > MAX_NESTING => {
                return Err(format!("line {line}: nested too deeply"));
            }
            '(' => stack.push((Vec::new(), line)),
            ')' => {
                let (items, opened) = stack.pop().expect("the root list is never popped");
                let Some((parent, _)) = stack.last_mut() else {
                    return Err(format!("line {line}: unexpected ')'"));
                };
                parent.push(Sexp::List(items, opened));
            }
            '"' => {
                let mut value = String::new();
                loop {
                    match chars.next() {
                        None => return Err(format!("line {line}: unterminated string")),
                        Some((_, '"')) => break,
                        Some((_, '\\')) => value.push(match chars.next() {
                            Some((_, 'n')) => '\n',
                            Some((_, 't')) => '\t',
                            Some((_, 'r')) => '\r',
                            Some((_, c @ ('"' | '\\'))) => c,
                            Some((_, 'u')) => unicode_escape(&mut chars)
                                .ok_or_else(|| format!("line {line}: invalid \\u{{...}} escape"))?,
                            _ => return Err(format!("line {line}: invalid escape")),
                        }),
                        Some((_, c)) => {
                            if c == '\n' {
                                line += 1;
                            }
                            value.push(c);
                        }
                    }
                }
                let (items, _) = stack.last_mut().expect("the root list is never popped");
                items.push(Sexp::Str(value, line));
            }
            c if c.is_whitespace() => {}
            _ => {
                let mut end = start + c.len_utf8();
                while let Some((i, c)) =
                    chars.next_if(|&(_, c)| !c.is_whitespace() && !matches!(c, '(' | ')' | ';'))
                {
                    end = i + c.len_utf8();
                }
                let (items, _) = stack.last_mut().expect("the root list is never popped");
                items.push(Sexp::Atom(text[start..end].to_string(), line));
            }
        }
    }
    let (forms, opened) = stack.pop().expect("the root list is never popped");
    if stack.is_empty() {
        Ok(forms)
    } else {
        Err(format!("line {opened}: unclosed '('"))
    }
}

/// Reads the `{HEX}` after `\\u`.
fn unicode_escape(chars: &mut impl Iterator<Item = (usize, char)>) -> Option<char> {
    if chars.next()?.1 != '{' {
        return None;
    }
    let mut code = 0u32;
    loop {
        match chars.next()?.1 {
            '}' => return char::from_u32(code),
            c => code = code.checked_mul(16)?.checked_add(c.to_digit(16)?)?,
        }
    }
}

/// Writes `s` as a string literal the reader accepts.
pub(crate) fn quote(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Header<'a> {
    name: &'a str,
    line: usize,
    params: Vec<Type>,
    defaults: Vec<Value>,
    returns: Type,
    registers: u16,
    body: &'a [Sexp],
}

/// The atoms of `(KEY ATOM...)`.
fn clause<'a>(
    form: &'a Sexp,
    key: &str,
    expected: &dyn Fn() -> String,
) -> Result<Vec<&'a str>, String> {
    let items = form.list().ok_or_else(expected)?;
    let Some((k, values)) = items.split_first() else {
        return Err(expected());
    };
    if k.atom() != Some(key) {
        return Err(expected());
    }
    values
        .iter()
        .map(|v| v.atom().ok_or_else(expected))
        .collect()
}

/// A default's text: `nil`, `true`, `false`, a number, a string, `list` or
/// `map`.
pub(crate) fn default_text(value: &Value) -> String {
    match value {
        Value::Nil => "nil".into(),
        Value::Bool(b) => b.to_string(),
        Value::Int(n) => n.to_string(),
        Value::Float(x) => format!("{x:?}"),
        Value::Str(s) => {
            let mut out = String::new();
            quote(&mut out, s);
            out
        }
        Value::List(_) => "list".into(),
        Value::Map(_) => "map".into(),
        other => format!("{other:?}"),
    }
}

fn default_value(form: &Sexp) -> Option<Value> {
    Some(match form {
        Sexp::Str(s, _) => Value::from(s.as_str()),
        Sexp::Atom(text, _) => match text.as_str() {
            "nil" => Value::Nil,
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "list" => Value::List(Arc::new(Vec::new())),
            "map" => Value::Map(Arc::new(Vec::new())),
            text => match text.parse::<i64>() {
                Ok(n) => Value::Int(n),
                Err(_) => Value::Float(text.parse().ok()?),
            },
        },
        Sexp::List(..) => return None,
    })
}

/// `(func NAME (params TYPE...) [(defaults VALUE...)]
/// (returns TYPE) (registers N) BODY...)`
fn header<'a>(form: &'a Sexp, names: &Names) -> Result<Header<'a>, String> {
    let line = form.line();
    let expected = || {
        format!(
            "line {line}: expected (func NAME (params TYPE...) (returns TYPE) (registers N) ...)"
        )
    };
    let items = form.list().ok_or_else(expected)?;
    let [keyword, name, rest @ ..] = items else {
        return Err(expected());
    };
    let [params, rest @ ..] = rest else {
        return Err(expected());
    };
    let (defaults, rest) = match rest {
        [first, rest @ ..]
            if first.list().and_then(|l| l.first()).and_then(Sexp::atom) == Some("defaults") =>
        {
            let values = first.list().expect("a list")[1..]
                .iter()
                .map(|v| default_value(v).ok_or_else(|| format!("line {line}: invalid default")))
                .collect::<Result<Vec<_>, _>>()?;
            (values, rest)
        }
        _ => (Vec::new(), rest),
    };
    let [returns, registers, body @ ..] = rest else {
        return Err(expected());
    };
    if keyword.atom() != Some("func") {
        return Err(expected());
    }
    let name = name.atom().filter(|n| is_path(n)).ok_or_else(expected)?;
    let clause = |form, key| clause(form, key, &expected);
    let parse_type = |text: &str| names.type_(text, line);
    let params = clause(params, "params")?
        .into_iter()
        .map(parse_type)
        .collect::<Result<_, _>>()?;
    let [returns] = clause(returns, "returns")?[..] else {
        return Err(expected());
    };
    let [registers] = clause(registers, "registers")?[..] else {
        return Err(expected());
    };
    Ok(Header {
        name,
        line,
        params,
        defaults,
        returns: parse_type(returns)?,
        registers: registers.parse().map_err(|_| expected())?,
        body,
    })
}

/// A function's code, handlers and line table.
type Body = (Vec<Op>, Vec<Handler>, Vec<Line>);

fn body_code(body: &[Sexp], names: &Names, constants: &mut Constants) -> Result<Body, String> {
    let mut labels = HashMap::new();
    let mut instructions = Vec::new();
    let mut handlers = Vec::new();
    let mut lines: Vec<Line> = Vec::new();
    for form in body {
        let line = form.line();
        let items = form
            .list()
            .ok_or_else(|| format!("line {line}: expected an instruction or directive"))?;
        match items {
            [k, name] if k.atom() == Some("label") => {
                let name = name
                    .atom()
                    .filter(|n| is_symbol(n))
                    .ok_or_else(|| format!("line {line}: invalid label"))?;
                if labels.insert(name, instructions.len() as u32).is_some() {
                    return Err(format!("line {line}: duplicate label {name}"));
                }
            }
            [k, operands @ ..] if k.atom() == Some("handler") => handlers.push((operands, line)),
            [k, n] if k.atom() == Some("line") => {
                let entry = Line {
                    start: instructions.len() as u32,
                    line: n
                        .atom()
                        .and_then(|n| n.parse().ok())
                        .ok_or_else(|| format!("line {line}: invalid line number"))?,
                };
                match lines.last_mut() {
                    Some(last) if last.start == entry.start => *last = entry,
                    Some(last) if last.line == entry.line => {}
                    _ => lines.push(entry),
                }
            }
            _ => instructions.push((items, line)),
        }
    }
    let label = |operand: &Sexp| {
        operand
            .atom()
            .and_then(|name| labels.get(name).copied())
            .ok_or_else(|| "unknown label".to_string())
    };
    let handlers = handlers
        .into_iter()
        .map(|(operands, line)| {
            let [start, end, target, reg] = operands else {
                return Err(format!(
                    "line {line}: expected (handler START END TARGET REG)"
                ));
            };
            let reg = reg
                .atom()
                .and_then(|r| r.strip_prefix('r')?.parse().ok())
                .ok_or_else(|| format!("line {line}: invalid register"));
            Ok(Handler {
                start: label(start).map_err(|e| format!("line {line}: {e}"))?,
                end: label(end).map_err(|e| format!("line {line}: {e}"))?,
                target: label(target).map_err(|e| format!("line {line}: {e}"))?,
                reg: reg?,
            })
        })
        .collect::<Result<_, String>>()?;
    let code = instructions
        .into_iter()
        .map(|(items, line)| {
            instruction(items, &labels, names, constants).map_err(|e| format!("line {line}: {e}"))
        })
        .collect::<Result<Vec<_>, String>>()?;
    // A line directive after the last instruction covers nothing.
    lines.retain(|l| (l.start as usize) < code.len());
    Ok((code, handlers, lines))
}

fn instruction(
    items: &[Sexp],
    labels: &HashMap<&str, u32>,
    names: &Names,
    constants: &mut Constants,
) -> Result<Op, String> {
    let Some((name, operands)) = items.split_first() else {
        return Err("empty instruction".into());
    };
    let name = name.atom().ok_or("expected an instruction name")?;
    let (code, kinds) = Op::lookup(name).ok_or_else(|| format!("unknown instruction {name}"))?;
    if operands.len() != kinds.len() {
        return Err(format!(
            "{name} takes {} operands, got {}",
            kinds.len(),
            operands.len()
        ));
    }
    let args = operands
        .iter()
        .zip(kinds)
        .map(|(operand, &kind)| {
            if kind == Kind::Str {
                return match operand {
                    Sexp::Str(s, _) => Ok(Arg::Str(constants.string(s))),
                    _ => Err(format!("{name}: expected a string literal")),
                };
            }
            let text = operand.atom().ok_or("operands are atoms")?;
            let invalid = || format!("{name}: invalid operand {text}");
            Ok(match kind {
                Kind::Reg => Arg::Reg(
                    text.strip_prefix('r')
                        .and_then(|n| n.parse().ok())
                        .ok_or_else(invalid)?,
                ),
                Kind::Int => Arg::Int(text.parse().map_err(|_| invalid())?),
                Kind::Bool => Arg::Bool(text.parse().map_err(|_| invalid())?),
                Kind::Count => Arg::Count(text.parse().map_err(|_| invalid())?),
                Kind::Label => Arg::Label(
                    *labels
                        .get(text)
                        .ok_or_else(|| format!("unknown label {text}"))?,
                ),
                Kind::Func => Arg::Func(
                    *names
                        .functions
                        .get(text)
                        .ok_or_else(|| format!("no function {text}"))?,
                ),
                Kind::Host => Arg::Host(
                    *names
                        .hosts
                        .get(text)
                        .ok_or_else(|| format!("no import {text}"))?,
                ),
                Kind::Type => Arg::Type(
                    constants.type_(
                        Type::parse(text, &|name| names.records.get(name).copied())
                            .ok_or_else(|| format!("unknown type {text}"))?,
                    ),
                ),
                Kind::Record => Arg::Record(
                    *names
                        .records
                        .get(text)
                        .ok_or_else(|| format!("no record {text}"))?,
                ),
                Kind::Float => Arg::Float(text.parse().map_err(|_| invalid())?),
                Kind::Str => unreachable!("string operands are handled above"),
                Kind::Error => Arg::Error(
                    ErrorKind::from_name(text)
                        .ok_or_else(|| format!("unknown error kind {text}"))?,
                ),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Op::build(code, &args).expect("operands match the instruction's kinds"))
}

/// Writes a program as text. Labels are named after the instruction they mark.
/// Writes `op` as the text format does, without its parentheses:
/// `add_int r2 r0 r1`. Jump targets are instruction numbers, as `L4`.
pub(crate) fn write_op(out: &mut String, program: &Module, op: &Op) {
    out.push_str(op.name());
    for arg in op.args() {
        let _ = match arg {
            Arg::Reg(r) => write!(out, " r{r}"),
            Arg::Int(i) => write!(out, " {i}"),
            Arg::Bool(b) => write!(out, " {b}"),
            Arg::Count(c) => write!(out, " {c}"),
            Arg::Label(t) => write!(out, " L{t}"),
            Arg::Func(f) => write!(out, " {}", program.functions[f as usize].name),
            Arg::Host(h) => write!(out, " {}", program.imports[h as usize].name),
            Arg::Type(i) => write!(out, " {}", program.types[i as usize]),
            Arg::Record(i) => write!(out, " {}", program.records[i as usize].name),
            Arg::Error(kind) => write!(out, " {}", kind.name()),
            Arg::Float(x) => write!(out, " {x:?}"),
            Arg::Str(i) => {
                out.push(' ');
                quote(out, &program.strings[i as usize]);
                Ok(())
            }
        };
    }
}

pub fn print(program: &Module) -> String {
    let mut out = format!("(version {FORMAT})\n\n");
    for (path, library) in &program.libraries {
        let _ = writeln!(out, "(library {path} {})", library.name());
    }
    let types = |types: &[Type]| -> String { types.iter().map(|t| format!(" {t}")).collect() };
    for record in &program.records {
        let fields: String = record
            .fields
            .iter()
            .map(|(f, t)| format!(" ({f} {t})"))
            .collect();
        let head = if record.host { "host_record" } else { "record" };
        let _ = writeln!(out, "({head} {}{fields})", record.name);
    }
    for import in &program.imports {
        let _ = writeln!(
            out,
            "(import {} (params{}) (returns {}))",
            import.name,
            types(&import.params),
            import.returns
        );
    }
    for (index, function) in program.functions.iter().enumerate() {
        if index > 0
            || !program.libraries.is_empty()
            || !program.imports.is_empty()
            || !program.records.is_empty()
        {
            out.push('\n');
        }
        let params: Vec<String> = function.params.iter().map(Type::to_string).collect();
        let defaults: String = if function.defaults.is_empty() {
            String::new()
        } else {
            let values: Vec<String> = function.defaults.iter().map(default_text).collect();
            format!(" (defaults {})", values.join(" "))
        };
        let _ = write!(
            out,
            "(func {} (params{}{}){defaults} (returns {}) (registers {})",
            function.name,
            if params.is_empty() { "" } else { " " },
            params.join(" "),
            function.returns,
            function.registers
        );
        let mut targets: BTreeSet<u32> = function
            .code
            .iter()
            .flat_map(Op::args)
            .filter_map(|arg| match arg {
                Arg::Label(t) => Some(t),
                _ => None,
            })
            .collect();
        for h in &function.handlers {
            targets.extend([h.start, h.end, h.target]);
        }
        let mut lines = function.lines.iter().peekable();
        for (pc, op) in function.code.iter().enumerate() {
            if targets.contains(&(pc as u32)) {
                let _ = write!(out, "\n  (label L{pc})");
            }
            if let Some(l) = lines.next_if(|l| l.start == pc as u32) {
                let _ = write!(out, "\n  (line {})", l.line);
            }
            out.push_str("\n  (");
            write_op(&mut out, program, op);
            out.push(')');
        }
        let len = function.code.len();
        if targets.contains(&(len as u32)) {
            let _ = write!(out, "\n  (label L{len})");
        }
        for h in &function.handlers {
            let _ = write!(
                out,
                "\n  (handler L{} L{} L{} r{})",
                h.start, h.end, h.target, h.reg
            );
        }
        out.push_str(")\n");
    }
    out
}
