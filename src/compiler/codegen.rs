//! Type checking and code generation, function by function, into the text
//! program format.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::rc::Rc;

use super::syntax::{Catch, Expr, Function, Param, Stmt};
use super::{CompileError, Result, error};
use crate::program::Type;
use crate::text::quote;
use crate::value::ErrorKind;

type Reg = usize;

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
        "==" => "eq",
        "!=" => "ne",
        _ => "lt",
    }
}

fn binary_type(op: &str, a: &Type, b: &Type, line: usize) -> Result<Type> {
    if let Some(verb) = verb(op) {
        return match (a, b) {
            (Type::Int, Type::Int) => Ok(Type::Int),
            _ if numeric(a) && numeric(b) => Ok(Type::Float),
            (Type::Str, Type::Str) if op == "+" => Ok(Type::Str),
            _ => Err(error(line, format!("cannot {verb} {a} and {b}"))),
        };
    }
    let equality = (op == "==" || op == "!=") && a == b && !is_object(a);
    if equality || (numeric(a) && numeric(b)) || (*a == Type::Str && *b == Type::Str) {
        return Ok(Type::Bool);
    }
    Err(error(line, format!("cannot compare {a} and {b}")))
}

/// For `x OP k` or `k OP x` with an int literal k: the constant-operand
/// instruction, whether to negate its result, k, and whether k is on the right.
fn constant_plan(op: &str, left: &Expr, right: &Expr) -> Option<(&'static str, bool, i64, bool)> {
    let right_plan = |op: &str| {
        Some(match op {
            "+" => ("add_int_const", false),
            "-" => ("sub_int_const", false),
            "*" => ("mul_int_const", false),
            "/" => ("div_int_const", false),
            "%" => ("rem_int_const", false),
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
            "<" => ("gt_int_const", false),
            ">" => ("lt_int_const", false),
            "<=" => ("lt_int_const", true),
            ">=" => ("gt_int_const", true),
            "==" => ("eq_int_const", false),
            "!=" => ("ne_int_const", false),
            _ => return None,
        })
    };
    match (int_literal(left), int_literal(right)) {
        (None, Some(k)) => {
            if matches!(op, "/" | "%") && k == 0 {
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

fn int_literal(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Int(value) => Some(*value),
        Expr::Unary(op, operand, _) if op == "-" => match **operand {
            Expr::Int(value) => value.checked_neg(),
            _ => None,
        },
        _ => None,
    }
}

/// A record type as the compiler sees it.
pub struct Record {
    pub index: u32,
    pub fields: Vec<(String, Type)>,
}

/// Compiles functions on demand, so a call can learn the inferred return type
/// of a function defined later in the file.
pub struct ProgramCompiler {
    pub functions: HashMap<String, Rc<Function>>,
    pub hosts: HashMap<String, Rc<Function>>,
    /// Imported library names, like `task`, and what they refer to.
    pub imports: HashMap<String, String>,
    pub records: HashMap<String, Record>,
    pub wrappers: Vec<String>,
    returns: HashMap<String, Type>,
    pub output: HashMap<String, String>,
    compiling: HashSet<String>,
}

impl ProgramCompiler {
    pub fn new(
        functions: Vec<Function>,
        imports: HashMap<String, String>,
        hosts: HashMap<String, Rc<Function>>,
        records: HashMap<String, Record>,
    ) -> ProgramCompiler {
        let returns = functions
            .iter()
            .filter_map(|f| Some((f.name.clone(), f.ret.clone()?)))
            .collect();
        ProgramCompiler {
            functions: functions
                .into_iter()
                .map(|f| (f.name.clone(), Rc::new(f)))
                .collect(),
            hosts,
            imports,
            records,
            wrappers: Vec::new(),
            returns,
            output: HashMap::new(),
            compiling: HashSet::new(),
        }
    }

    pub fn compile(&mut self, name: &str) -> Result<()> {
        if self.output.contains_key(name) {
            return Ok(());
        }
        self.compiling.insert(name.to_string());
        let function = self.functions[name].clone();
        let mut compiler = FunctionCompiler::new(function, self)?;
        let text = compiler.compile()?;
        let returns = compiler.return_type.clone();
        self.output.insert(name.to_string(), text);
        self.returns.insert(name.to_string(), returns);
        self.compiling.remove(name);
        Ok(())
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
                .map(|p| Expr::Name(p.name.clone(), h.line))
                .collect();
            let call = Expr::Call(host.to_string(), args, h.line);
            let wrapper = Function {
                name: name.clone(),
                params: h.params.clone(),
                ret: h.ret.clone(),
                body: vec![Stmt::Return {
                    value: Some(call),
                    line: h.line,
                }],
                line: h.line,
            };
            self.returns
                .insert(name.clone(), h.ret.clone().unwrap_or(Type::Nil));
            self.functions.insert(name.clone(), Rc::new(wrapper));
            self.wrappers.push(name.clone());
        }
        name
    }

    fn return_type(&mut self, name: &str, line: usize) -> Result<Type> {
        if !self.returns.contains_key(name) {
            if self.compiling.contains(name) {
                return Err(error(
                    line,
                    format!(
                        "cannot infer the return type of {name}, which calls itself; annotate it with -> TYPE"
                    ),
                ));
            }
            self.compile(name)?;
        }
        Ok(self.returns[name].clone())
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
    /// `finally` bodies enclosing the code being compiled, which `return` must run.
    finally_stack: Vec<Vec<Stmt>>,
    inferred: Option<Type>,
    return_type: Type,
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
            finally_stack: Vec::new(),
            inferred: None,
            return_type: Type::Nil,
        })
    }

    fn expected_return(&self) -> Option<Type> {
        self.function.ret.clone().or_else(|| self.inferred.clone())
    }

    fn compile(&mut self) -> Result<String> {
        let f = self.function.clone();
        let terminates = self.block(&f.body)?;
        self.return_type = self.expected_return().unwrap_or(Type::Nil);
        if !terminates {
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
        let mut out = format!(
            "(func {} (params{params}) (returns {}) (registers {})",
            f.name, self.return_type, self.registers
        );
        for line in self.lines.iter().chain(&self.handlers) {
            let _ = write!(out, "\n  {line}");
        }
        out.push_str(")\n");
        Ok(out)
    }

    fn emit(&mut self, line: String) {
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

    /// Inlines every enclosing `finally`, innermost first, before a `return`.
    fn run_finally(&mut self) -> Result<()> {
        let stack = self.finally_stack.clone();
        for depth in (0..stack.len()).rev() {
            self.finally_stack = stack[..depth].to_vec();
            self.block(&stack[depth])?;
        }
        self.finally_stack = stack;
        Ok(())
    }

    /// Compiles statements; returns whether they always return or throw.
    fn block(&mut self, body: &[Stmt]) -> Result<bool> {
        for (index, stmt) in body.iter().enumerate() {
            let terminates = self.statement(stmt)?;
            self.free();
            if terminates {
                if let Some(next) = body.get(index + 1) {
                    return Err(error(next.line(), "unreachable code"));
                }
                return Ok(true);
            }
        }
        Ok(false)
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
        if stmt.line() != self.source_line {
            self.source_line = stmt.line();
            self.emit(format!("(line {})", self.source_line));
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
                let value = self.converted(value, &value_type, *line, "the value")?;
                self.emit(format!("(set r{object} r{key} r{value})"));
                Ok(false)
            }
            Stmt::SetField {
                object,
                field,
                value,
                line,
            } => {
                let (object, t) = self.expr(object, None, None)?;
                let (index, field_type) = self.field(&t, field, *line)?;
                let value = self.converted(value, &field_type, *line, field)?;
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
                self.place(&start);
                let cond = self.condition(cond, *line)?;
                self.emit(format!("(jump_unless r{cond} {end})"));
                self.free();
                let before = self.assigned.clone();
                self.block(body)?;
                self.emit(format!("(jump {start})"));
                self.place(&end);
                self.assigned = before;
                Ok(false)
            }
            Stmt::Return { value, line } => {
                self.return_statement(value.as_ref(), *line)?;
                Ok(true)
            }
            Stmt::Expr(expr, _) => {
                match expr {
                    Expr::Method(receiver, name, args, line) => {
                        self.method(receiver, name, args, *line, None, false)?;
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
        }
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

    fn if_statement(
        &mut self,
        cond: &Expr,
        then: &[Stmt],
        otherwise: &[Stmt],
        line: usize,
    ) -> Result<bool> {
        let (otherwise_label, end) = (self.label("else"), self.label("end"));
        let cond = self.condition(cond, line)?;
        self.emit(format!("(jump_unless r{cond} {otherwise_label})"));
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
        let target = if self.finally_stack.is_empty() {
            None
        } else {
            Some(self.local())
        };
        let expected = self.expected_return();
        let (mut register, actual) = match value {
            None => {
                let register = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(load_nil r{register})"));
                (register, Type::Nil)
            }
            Some(value) => self.expr(value, target, expected.as_ref())?,
        };
        match expected {
            None => self.inferred = Some(actual),
            Some(Type::Float) if actual == Type::Int => {
                let converted = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(to_float r{converted} r{register})"));
                register = converted;
            }
            Some(expected) if actual != expected => {
                let name = &self.function.name;
                if self.function.ret.is_none() {
                    return Err(error(
                        line,
                        format!(
                            "{name} returns both {expected} and {actual}; annotate its return type"
                        ),
                    ));
                }
                return Err(error(
                    line,
                    format!("{name} must return {expected}, not {actual}"),
                ));
            }
            Some(_) => {}
        }
        self.run_finally()?;
        self.emit(format!("(ret r{register})"));
        Ok(())
    }

    /// Layout, where handlers cover the body and, with `finally`, the catches:
    ///
    /// ```text
    /// try:     body              catch:   clauses, each ending `jump finish`
    /// try_end: jump finish                no match: rethrow
    ///                            cleanup: finally; rethrow   (with finally)
    ///                            finish:  finally            (when reachable)
    /// ```
    fn try_statement(
        &mut self,
        body: &[Stmt],
        catches: &[Catch],
        finally: Option<&Vec<Stmt>>,
    ) -> Result<bool> {
        let (start, end, finish) = (
            self.label("try"),
            self.label("try_end"),
            self.label("finish"),
        );
        let before = self.assigned.clone();
        let mut paths = Vec::new();
        if let Some(finally) = finally {
            self.finally_stack.push(finally.clone());
        }
        self.place(&start);
        let terminates = self.block(body)?;
        self.place(&end);
        if !terminates {
            self.emit(format!("(jump {finish})"));
        }
        paths.push((terminates, self.assigned.clone()));
        let mut covered = (start.clone(), end.clone());
        if !catches.is_empty() {
            let caught = self.local();
            let (catch_start, catch_end) = (self.label("catch"), self.label("catch_end"));
            self.handlers
                .push(format!("(handler {start} {end} {catch_start} r{caught})"));
            self.place(&catch_start);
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
                if let Some(name) = &clause.name {
                    self.bind_error(name, caught, clause.line)?;
                }
                let terminates = self.block(&clause.body)?;
                if !terminates {
                    self.emit(format!("(jump {finish})"));
                }
                paths.push((terminates, self.assigned.clone()));
                self.place(&next);
            }
            self.emit(format!("(throw r{caught})"));
            self.place(&catch_end);
            covered = (catch_start, catch_end);
        }
        self.assigned = before.clone();
        let mut always_exits = self.branches(paths);
        let after = self.assigned.clone();
        if let Some(finally) = finally {
            self.finally_stack.pop();
            let (cleanup, pending) = (self.label("cleanup"), self.local());
            self.handlers.push(format!(
                "(handler {} {} {cleanup} r{pending})",
                covered.0, covered.1
            ));
            self.place(&cleanup);
            self.assigned = before;
            self.block(finally)?;
            self.emit(format!("(throw r{pending})"));
            self.assigned = after;
            if !always_exits {
                self.place(&finish);
                always_exits = self.block(finally)?;
            }
        } else if !always_exits {
            self.place(&finish);
        }
        Ok(always_exits)
    }

    fn bind_error(&mut self, name: &str, caught: Reg, line: usize) -> Result<()> {
        match self.types.get(name) {
            Some(Type::Error) => self.emit(format!("(move r{} r{caught})", self.locals[name])),
            Some(other) => {
                return Err(error(
                    line,
                    format!("{name} is {other}, so it cannot hold an error"),
                ));
            }
            None => {
                self.locals.insert(name.to_string(), caught);
                self.types.insert(name.to_string(), Type::Error);
            }
        }
        self.assigned.insert(name.to_string());
        Ok(())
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
        let dst = |this: &mut Self| target.unwrap_or_else(|| this.temp());
        Ok(match expr {
            Expr::Int(value) => {
                let register = dst(self);
                self.emit(format!("(load_int r{register} {value})"));
                (register, Type::Int)
            }
            Expr::Unary(op, operand, _) if op == "-" && matches!(**operand, Expr::Int(_)) => {
                let Some(value) = int_literal(expr) else {
                    let Expr::Int(n) = **operand else {
                        unreachable!()
                    };
                    return Err(CompileError(format!("cannot negate {n}")));
                };
                let register = dst(self);
                self.emit(format!("(load_int r{register} {value})"));
                (register, Type::Int)
            }
            Expr::Float(value) => {
                let register = dst(self);
                self.emit(format!("(load_float r{register} {value:?})"));
                (register, Type::Float)
            }
            Expr::Unary(op, operand, _) if op == "-" && matches!(**operand, Expr::Float(_)) => {
                let Expr::Float(value) = **operand else {
                    unreachable!()
                };
                let register = dst(self);
                self.emit(format!("(load_float r{register} {:?})", -value));
                (register, Type::Float)
            }
            Expr::Str(value) => {
                let register = dst(self);
                let mut literal = String::new();
                quote(&mut literal, value);
                self.emit(format!("(load_string r{register} {literal})"));
                (register, Type::Str)
            }
            Expr::Bool(value) => {
                let register = dst(self);
                self.emit(format!("(load_bool r{register} {value})"));
                (register, Type::Bool)
            }
            Expr::Nil => {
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
            Expr::Name(name, line) => self.variable(name, *line, target)?,
            Expr::Unary(op, operand, line) => {
                let (value, t) = self.expr(operand, None, None)?;
                if op == "-" && !numeric(&t) {
                    return Err(error(*line, format!("cannot negate {t}")));
                }
                if op == "!" && t != Type::Bool {
                    return Err(error(*line, format!("cannot apply ! to {t}")));
                }
                let register = dst(self);
                if op == "-" {
                    self.emit(format!("(neg_{t} r{register} r{value})"));
                } else {
                    self.emit(format!("(not r{register} r{value})"));
                }
                (register, t)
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
            Expr::Binary(op, left, right, line) => self.binary(op, left, right, *line, target)?,
            Expr::Method(receiver, name, args, line) => {
                self.method(receiver, name, args, *line, target, true)?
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
            Expr::Call(name, args, line) => self.call(name, args, *line, target, "call")?,
            Expr::List(items, line) => {
                let item = match (expected, items.first()) {
                    (Some(Type::List(item)), _) => (**item).clone(),
                    (_, Some(first)) => self.static_type(first, *line)?,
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
                    self.convert(first + i, &actual, &item, *line, "a list item")?;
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
                    (_, Some((k, v))) => (self.static_type(k, *line)?, self.static_type(v, *line)?),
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
                    self.convert(first + 2 * i, &actual, &key, *line, "a map key")?;
                    let (_, actual) = self.expr(v, Some(first + 2 * i + 1), Some(&value))?;
                    self.convert(first + 2 * i + 1, &actual, &value, *line, "a map value")?;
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
                    self.convert(first + i, &actual, t, *line, field)?;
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
                let key = self.converted(key, &key_type, *line, "the index")?;
                let register = dst(self);
                self.emit(format!("(get r{register} r{object} r{key})"));
                (register, result)
            }
            Expr::Field(object, field, line) => {
                let (object, t) = self.expr(object, None, None)?;
                let (index, field_type) = self.field(&t, field, *line)?;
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
        let (lines, labels, top) = (self.lines.len(), self.labels, self.top);
        let (_, t) = self.expr(expr, None, None)?;
        self.lines.truncate(lines);
        self.labels = labels;
        self.top = top;
        if t == Type::Nil {
            return Err(error(line, "cannot infer a type from nil; annotate it"));
        }
        Ok(t)
    }

    fn binary(
        &mut self,
        op: &str,
        left: &Expr,
        right: &Expr,
        line: usize,
        target: Option<Reg>,
    ) -> Result<(Reg, Type)> {
        let ((a, ta), (b, tb)) = match constant_plan(op, left, right) {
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
            && self.program.imports.get(library).map(String::as_str) == Some("torva.task")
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
            let (register, result) = self.call(&function, rest, line, target, "async")?;
            return Ok((register, Type::Task(Box::new(result))));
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
            (Type::Map(key, _), "keys") => {
                arity(0)?;
                let register = target.unwrap_or_else(|| self.temp());
                self.emit(format!("(keys r{register} r{object})"));
                (register, Type::List(key.clone()))
            }
            _ => return Err(error(line, format!("{t} has no method {name}"))),
        })
    }

    fn variable(&mut self, name: &str, line: usize, target: Option<Reg>) -> Result<(Reg, Type)> {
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
        line: usize,
        target: Option<Reg>,
        op: &str,
    ) -> Result<(Reg, Type)> {
        let host = self.program.hosts.get(name).cloned();
        let Some(function) = self.program.functions.get(name).cloned().or(host.clone()) else {
            return Err(error(line, format!("undefined function {name}")));
        };
        if args.len() != function.params.len() {
            return Err(error(
                line,
                format!(
                    "{name} takes {} arguments, got {}",
                    function.params.len(),
                    args.len()
                ),
            ));
        }
        let first = self.block_of(args.len());
        for (i, (arg, Param { name: param, ty })) in args.iter().zip(&function.params).enumerate() {
            let (_, actual) = self.expr(arg, Some(first + i), Some(ty))?;
            self.convert(
                first + i,
                &actual,
                ty,
                line,
                &format!("argument {param} of {name}"),
            )?;
        }
        let (op, result) = match host {
            Some(host) => ("call_host", host.ret.clone().unwrap_or(Type::Nil)),
            None => (op, self.program.return_type(name, line)?),
        };
        let register = target.unwrap_or_else(|| self.temp());
        self.emit(format!("({op} r{register} {name} r{first} {})", args.len()));
        Ok((register, result))
    }
}
