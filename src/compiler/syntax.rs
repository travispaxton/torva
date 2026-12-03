//! Tokens, the syntax tree and the parser.

use std::collections::HashMap;

use super::{CompileError, Result, error};
use crate::program::Type;

pub const KEYWORDS: &[&str] = &[
    "fn", "if", "else", "while", "return", "true", "false", "nil", "from", "import", "try",
    "catch", "finally", "throw", "record", "for", "in", "break", "continue",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Int,
    Float,
    Str,
    Name,
    Keyword,
    Op,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: Kind,
    pub text: String,
    pub line: usize,
    /// Whether a newline comes before this token: a binary operator or call
    /// parenthesis there starts a new statement instead of continuing one.
    pub starts_line: bool,
}

/// The records `source` names but doesn't declare, which a host may provide:
/// capitalized names used as types (`x: User`, `-> User`, `list[User]`,
/// `map[str, User]`, `query[User]`) or in record literals (`User { ... }`).
pub fn wanted_records(source: &str) -> Result<Vec<String>> {
    let tokens = tokenize(source)?;
    let declared: Vec<&str> = tokens
        .windows(2)
        .filter(|pair| pair[0].kind == Kind::Keyword && pair[0].text == "record")
        .map(|pair| pair[1].text.as_str())
        .collect();
    let mut wanted: Vec<String> = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        let capitalized = token.text.starts_with(|c: char| c.is_ascii_uppercase());
        if token.kind != Kind::Name || !capitalized || declared.contains(&token.text.as_str()) {
            continue;
        }
        let before = i.checked_sub(1).map(|j| tokens[j].text.as_str());
        let after = tokens.get(i + 1);
        let typed = matches!(before, Some(":" | "->" | "["));
        let literal = after.is_some_and(|t| t.text == "{" && !t.starts_line);
        let closes = after.is_some_and(|t| t.text == "]");
        if (typed || literal || closes) && !wanted.contains(&token.text) {
            wanted.push(token.text.clone());
        }
    }
    Ok(wanted)
}

pub fn tokenize(source: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let (mut line, mut starts_line, mut i) = (1, true, 0);
    let mut push = |kind, text: String, line, starts_line: &mut bool| {
        tokens.push(Token {
            kind,
            text,
            line,
            starts_line: *starts_line,
        });
        *starts_line = false;
    };
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        match c {
            '\n' => {
                line += 1;
                starts_line = true;
                i += 1;
            }
            ' ' | '\t' | '\r' => i += 1,
            '/' if next == Some('/') => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '0'..='9' => {
                let start = i;
                while chars.get(i).is_some_and(char::is_ascii_digit) {
                    i += 1;
                }
                let mut kind = Kind::Int;
                if chars.get(i) == Some(&'.') && chars.get(i + 1).is_some_and(char::is_ascii_digit)
                {
                    kind = Kind::Float;
                    i += 1;
                    while chars.get(i).is_some_and(char::is_ascii_digit) {
                        i += 1;
                    }
                    if matches!(chars.get(i), Some('e' | 'E')) {
                        let mut j = i + 1;
                        if matches!(chars.get(j), Some('+' | '-')) {
                            j += 1;
                        }
                        if chars.get(j).is_some_and(char::is_ascii_digit) {
                            i = j;
                            while chars.get(i).is_some_and(char::is_ascii_digit) {
                                i += 1;
                            }
                        }
                    }
                }
                push(
                    kind,
                    chars[start..i].iter().collect(),
                    line,
                    &mut starts_line,
                );
            }
            '"' => {
                let start = i;
                i += 1;
                loop {
                    match chars.get(i) {
                        None | Some('\n') => return Err(error(line, "unterminated string")),
                        Some('"') => break,
                        Some('\\') => i += 2,
                        Some(_) => i += 1,
                    }
                }
                i += 1;
                push(
                    Kind::Str,
                    chars[start..i].iter().collect(),
                    line,
                    &mut starts_line,
                );
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while chars
                    .get(i)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let kind = if KEYWORDS.contains(&text.as_str()) {
                    Kind::Keyword
                } else {
                    Kind::Name
                };
                push(kind, text, line, &mut starts_line);
            }
            _ => {
                let pair: String = [c, next.unwrap_or(' ')].iter().collect();
                let text = if ["==", "!=", "<=", ">=", "&&", "||", "->"].contains(&pair.as_str()) {
                    pair
                } else if "-+*/%<>!=(){},;.:[]".contains(c) {
                    c.to_string()
                } else {
                    return Err(error(line, format!("unexpected character {c:?}")));
                };
                i += text.len();
                push(Kind::Op, text, line, &mut starts_line);
            }
        }
    }
    tokens.push(Token {
        kind: Kind::Eof,
        text: "end of file".into(),
        line,
        starts_line: true,
    });
    Ok(tokens)
}

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Nil,
    Name(String, usize),
    Unary(String, Box<Expr>, usize),
    Binary(String, Box<Expr>, Box<Expr>, usize),
    Call(String, Vec<Expr>, usize),
    Method(Box<Expr>, String, Vec<Expr>, usize),
    List(Vec<Expr>, usize),
    Map(Vec<(Expr, Expr)>, usize),
    Record(String, Vec<(String, Expr)>, usize),
    Index(Box<Expr>, Box<Expr>, usize),
    Field(Box<Expr>, String, usize),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign {
        name: String,
        value: Expr,
        line: usize,
        annotation: Option<Type>,
    },
    SetIndex {
        object: Expr,
        key: Expr,
        value: Expr,
        line: usize,
    },
    SetField {
        object: Expr,
        field: String,
        value: Expr,
        line: usize,
    },
    If {
        cond: Expr,
        then: Vec<Stmt>,
        otherwise: Vec<Stmt>,
        line: usize,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
        line: usize,
    },
    /// `for item in list { }`, or `for index, item in list { }`.
    For {
        index: Option<String>,
        item: String,
        list: Expr,
        body: Vec<Stmt>,
        line: usize,
    },
    Return {
        value: Option<Expr>,
        line: usize,
    },
    /// A call or method call, run for its effect.
    Expr(Expr, usize),
    Try {
        body: Vec<Stmt>,
        catches: Vec<Catch>,
        finally: Option<Vec<Stmt>>,
        line: usize,
    },
    Throw {
        value: Expr,
        line: usize,
    },
    Break(usize),
    Continue(usize),
}

impl Stmt {
    pub fn line(&self) -> usize {
        match self {
            Stmt::Assign { line, .. }
            | Stmt::SetIndex { line, .. }
            | Stmt::SetField { line, .. }
            | Stmt::If { line, .. }
            | Stmt::While { line, .. }
            | Stmt::For { line, .. }
            | Stmt::Return { line, .. }
            | Stmt::Expr(_, line)
            | Stmt::Try { line, .. }
            | Stmt::Throw { line, .. }
            | Stmt::Break(line)
            | Stmt::Continue(line) => *line,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Catch {
    pub kind: Option<String>,
    pub name: Option<String>,
    pub body: Vec<Stmt>,
    pub line: usize,
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub ty: Type,
    /// A literal that calls leaving this parameter out pass instead.
    pub default: Option<Expr>,
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub ret: Option<Type>,
    pub body: Vec<Stmt>,
    pub line: usize,
}

pub struct Imported {
    pub name: String,
    /// The declared signature, if any: `from host import f(x: int) -> int`.
    pub signature: Option<(Vec<Param>, Type)>,
}

pub struct Import {
    pub library: String,
    pub names: Vec<Imported>,
    pub line: usize,
}

pub struct RecordDecl {
    pub name: String,
    pub fields: Vec<(String, Type)>,
}

pub struct Source {
    pub records: Vec<RecordDecl>,
    pub imports: Vec<Import>,
    pub functions: Vec<Function>,
    /// Generic host functions used with a record, as `query[Router](...)`:
    /// the function, the record and the line.
    pub instances: Vec<(String, String, usize)>,
}

const BINARY: &[&[&str]] = &[
    &["||"],
    &["&&"],
    &["==", "!=", "<", "<=", ">", ">="],
    &["+", "-"],
    &["*", "/", "%"],
];

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// Record names by declaration order, known before parsing so types and
    /// record literals can name records declared later in the file.
    records: HashMap<String, u32>,
    instances: Vec<(String, String, usize)>,
}

impl Parser {
    /// `host` names the records the host declares, which come first.
    pub fn new(tokens: Vec<Token>, host: &[String]) -> Result<Parser> {
        let mut records: HashMap<String, u32> = host
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), index as u32))
            .collect();
        for pair in tokens.windows(2) {
            if pair[0].kind == Kind::Keyword
                && pair[0].text == "record"
                && pair[1].kind == Kind::Name
            {
                let name = &pair[1].text;
                if host.contains(name) {
                    return Err(error(
                        pair[1].line,
                        format!("record {name} is defined by the host"),
                    ));
                }
                let index = records.len() as u32;
                if records.insert(name.clone(), index).is_some() {
                    return Err(error(
                        pair[1].line,
                        format!("record {name} already defined"),
                    ));
                }
            }
        }
        Ok(Parser {
            tokens,
            pos: 0,
            records,
            instances: Vec::new(),
        })
    }

    fn peek(&self, ahead: usize) -> &Token {
        &self.tokens[(self.pos + ahead).min(self.tokens.len() - 1)]
    }

    fn advance(&mut self) -> Token {
        let token = self.peek(0).clone();
        self.pos += 1;
        token
    }

    fn at(&self, text: &str) -> bool {
        let token = self.peek(0);
        matches!(token.kind, Kind::Op | Kind::Keyword) && token.text == text
    }

    /// Like `at`, but only on the same line as the previous token.
    fn continues(&self, text: &str) -> bool {
        self.at(text) && !self.peek(0).starts_line
    }

    fn expect(&mut self, text: &str) -> Result<Token> {
        if !self.at(text) {
            return Err(self.error(format!("expected '{text}'")));
        }
        Ok(self.advance())
    }

    fn name(&mut self) -> Result<Token> {
        if self.peek(0).kind != Kind::Name {
            return Err(self.error("expected a name"));
        }
        Ok(self.advance())
    }

    fn error(&self, message: impl std::fmt::Display) -> CompileError {
        let token = self.peek(0);
        error(token.line, format!("{message}, found '{}'", token.text))
    }

    pub fn source(&mut self) -> Result<Source> {
        let mut source = Source {
            records: Vec::new(),
            imports: Vec::new(),
            functions: Vec::new(),
            instances: Vec::new(),
        };
        while self.peek(0).kind != Kind::Eof {
            if self.at("from") {
                source.imports.push(self.import()?);
            } else if self.at("record") {
                source.records.push(self.record()?);
            } else {
                source.functions.push(self.function()?);
            }
        }
        source.instances = std::mem::take(&mut self.instances);
        Ok(source)
    }

    pub fn ty(&mut self) -> Result<Type> {
        let token = self.peek(0).clone();
        if token.kind != Kind::Name {
            return Err(self.error("expected a type"));
        }
        self.advance();
        let inner = |parser: &mut Parser| -> Result<Box<Type>> { Ok(Box::new(parser.ty()?)) };
        Ok(match token.text.as_str() {
            "int" => Type::Int,
            "float" => Type::Float,
            "bool" => Type::Bool,
            "str" => Type::Str,
            "task" | "list" => {
                self.expect("[")?;
                let item = inner(self)?;
                self.expect("]")?;
                if token.text == "task" {
                    Type::Task(item)
                } else {
                    Type::List(item)
                }
            }
            "map" => {
                self.expect("[")?;
                let key = inner(self)?;
                if !key.is_key() {
                    return Err(error(token.line, format!("{key} cannot be a map key")));
                }
                self.expect(",")?;
                let value = inner(self)?;
                self.expect("]")?;
                Type::Map(key, value)
            }
            name => match self.records.get(name) {
                Some(&index) => Type::Record(index, name.into()),
                None => {
                    self.pos -= 1;
                    return Err(self.error(
                        "expected a type (int, float, bool, str, a record, list[T], map[K, V] or task[T])",
                    ));
                }
            },
        })
    }

    /// `from LIBRARY import ITEM, ITEM...`, where a host function's item may
    /// declare its signature: `NAME(PARAM: TYPE, ...) [-> TYPE]`.
    fn import(&mut self) -> Result<Import> {
        let line = self.expect("from")?.line;
        let library = self.name()?.text;
        self.expect("import")?;
        let mut names = vec![self.imported()?];
        while self.at(",") {
            self.advance();
            names.push(self.imported()?);
        }
        Ok(Import {
            library,
            names,
            line,
        })
    }

    fn imported(&mut self) -> Result<Imported> {
        let name = self.name()?.text;
        if !self.at("(") {
            return Ok(Imported {
                name,
                signature: None,
            });
        }
        let params = self.listed(Parser::param)?;
        let mut ret = Type::Nil;
        if self.at("->") {
            self.advance();
            ret = self.ty()?;
        }
        Ok(Imported {
            name,
            signature: Some((params, ret)),
        })
    }

    /// `record NAME { FIELD: TYPE, ... }`
    fn record(&mut self) -> Result<RecordDecl> {
        self.expect("record")?;
        let name = self.name()?.text;
        self.expect("{")?;
        let mut fields: Vec<(String, Type)> = Vec::new();
        while !self.at("}") {
            let field = self.name()?;
            if fields.iter().any(|(f, _)| *f == field.text) {
                return Err(error(field.line, format!("duplicate field {}", field.text)));
            }
            self.expect(":")?;
            fields.push((field.text, self.ty()?));
            if !self.at("}") {
                self.expect(",")?;
            }
        }
        self.expect("}")?;
        Ok(RecordDecl { name, fields })
    }

    /// `fn NAME(PARAM: TYPE, ...) [-> TYPE] { ... }`
    fn function(&mut self) -> Result<Function> {
        let line = self.expect("fn")?.line;
        let name = self.name()?.text;
        let params = self.listed(Parser::param)?;
        let mut ret = None;
        if self.at("->") {
            self.advance();
            ret = Some(self.ty()?);
        }
        Ok(Function {
            name,
            params,
            ret,
            body: self.block()?,
            line,
        })
    }

    /// `NAME: TYPE`, or `NAME: TYPE = LITERAL` with a default.
    fn param(&mut self) -> Result<Param> {
        let name = self.name()?.text;
        self.expect(":")?;
        let ty = self.ty()?;
        let mut default = None;
        if self.at("=") {
            self.advance();
            let line = self.peek(0).line;
            let value = self.expr(0)?;
            if !is_literal(&value) {
                return Err(error(
                    line,
                    format!(
                        "the default of {name} must be a literal: nil, true, false, a number, a string, [] or {{}}"
                    ),
                ));
            }
            default = Some(value);
        }
        Ok(Param { name, ty, default })
    }

    fn listed<T>(&mut self, mut item: impl FnMut(&mut Parser) -> Result<T>) -> Result<Vec<T>> {
        self.expect("(")?;
        let mut items = Vec::new();
        if !self.at(")") {
            items.push(item(self)?);
            while self.at(",") {
                self.advance();
                items.push(item(self)?);
            }
        }
        self.expect(")")?;
        Ok(items)
    }

    fn block(&mut self) -> Result<Vec<Stmt>> {
        self.expect("{")?;
        let mut body = Vec::new();
        while !self.at("}") {
            if self.at(";") {
                self.advance();
            } else if self.peek(0).kind == Kind::Eof {
                return Err(self.error("expected '}'"));
            } else {
                body.push(self.statement()?);
            }
        }
        self.expect("}")?;
        Ok(body)
    }

    fn statement(&mut self) -> Result<Stmt> {
        let token = self.peek(0).clone();
        let line = token.line;
        if self.at("if") {
            return self.if_statement();
        }
        if self.at("while") {
            self.advance();
            let cond = self.expr(0)?;
            return Ok(Stmt::While {
                cond,
                body: self.block()?,
                line,
            });
        }
        if self.at("for") {
            self.advance();
            let mut item = self.name()?.text;
            let mut index = None;
            if self.at(",") {
                self.advance();
                index = Some(item);
                item = self.name()?.text;
            }
            self.expect("in")?;
            let list = self.expr(0)?;
            return Ok(Stmt::For {
                index,
                item,
                list,
                body: self.block()?,
                line,
            });
        }
        if self.at("break") {
            self.advance();
            return Ok(Stmt::Break(line));
        }
        if self.at("continue") {
            self.advance();
            return Ok(Stmt::Continue(line));
        }
        if self.at("try") {
            return self.try_statement();
        }
        if self.at("throw") {
            self.advance();
            return Ok(Stmt::Throw {
                value: self.expr(0)?,
                line,
            });
        }
        if self.at("return") {
            self.advance();
            let ends = self.at("}") || self.at(";") || self.peek(0).starts_line;
            let value = if ends { None } else { Some(self.expr(0)?) };
            return Ok(Stmt::Return { value, line });
        }
        if token.kind == Kind::Name && self.peek(1).kind == Kind::Op {
            if self.peek(1).text == "=" {
                self.pos += 2;
                return Ok(Stmt::Assign {
                    name: token.text,
                    value: self.expr(0)?,
                    line,
                    annotation: None,
                });
            }
            if self.peek(1).text == ":" {
                self.pos += 2;
                let annotation = Some(self.ty()?);
                self.expect("=")?;
                return Ok(Stmt::Assign {
                    name: token.text,
                    value: self.expr(0)?,
                    line,
                    annotation,
                });
            }
        }
        let expr = self.expr(0)?;
        if self.at("=") {
            self.advance();
            let value = self.expr(0)?;
            return match expr {
                Expr::Index(object, key, _) => Ok(Stmt::SetIndex {
                    object: *object,
                    key: *key,
                    value,
                    line,
                }),
                Expr::Field(object, field, _) => Ok(Stmt::SetField {
                    object: *object,
                    field,
                    value,
                    line,
                }),
                _ => Err(error(line, "cannot assign to this expression")),
            };
        }
        if !matches!(expr, Expr::Call(..) | Expr::Method(..)) {
            return Err(error(line, "expected a statement"));
        }
        Ok(Stmt::Expr(expr, line))
    }

    /// `try {} catch KIND {} catch NAME {} catch {} finally {}`
    fn try_statement(&mut self) -> Result<Stmt> {
        let line = self.expect("try")?.line;
        let body = self.block()?;
        let mut catches = Vec::new();
        while self.at("catch") {
            let catch_line = self.advance().line;
            let (mut kind, mut name) = (None, None);
            if self.peek(0).kind == Kind::Name {
                let token = self.advance();
                if matches!(token.text.as_str(), "LimitExceeded" | "Deadlock") {
                    return Err(error(
                        token.line,
                        format!("{} cannot be caught", token.text),
                    ));
                }
                if crate::value::ErrorKind::from_name(&token.text).is_some() {
                    kind = Some(token.text);
                } else {
                    name = Some(token.text);
                }
            }
            catches.push(Catch {
                kind,
                name,
                body: self.block()?,
                line: catch_line,
            });
        }
        let mut finally = None;
        if self.at("finally") {
            self.advance();
            finally = Some(self.block()?);
        }
        if catches.is_empty() && finally.is_none() {
            return Err(self.error("expected 'catch' or 'finally'"));
        }
        Ok(Stmt::Try {
            body,
            catches,
            finally,
            line,
        })
    }

    fn if_statement(&mut self) -> Result<Stmt> {
        let line = self.expect("if")?.line;
        let cond = self.expr(0)?;
        let then = self.block()?;
        let mut otherwise = Vec::new();
        if self.at("else") {
            self.advance();
            otherwise = if self.at("if") {
                vec![self.if_statement()?]
            } else {
                self.block()?
            };
        }
        Ok(Stmt::If {
            cond,
            then,
            otherwise,
            line,
        })
    }

    fn expr(&mut self, level: usize) -> Result<Expr> {
        if level == BINARY.len() {
            return self.unary();
        }
        let mut left = self.expr(level + 1)?;
        loop {
            let token = self.peek(0);
            if token.kind != Kind::Op
                || !BINARY[level].contains(&token.text.as_str())
                || token.starts_line
            {
                return Ok(left);
            }
            let token = self.advance();
            let right = self.expr(level + 1)?;
            left = Expr::Binary(token.text, Box::new(left), Box::new(right), token.line);
        }
    }

    fn unary(&mut self) -> Result<Expr> {
        if self.at("-") || self.at("!") {
            let token = self.advance();
            return Ok(Expr::Unary(token.text, Box::new(self.unary()?), token.line));
        }
        let mut expr = self.primary()?;
        loop {
            if self.continues(".") {
                self.advance();
                let name = self.name()?;
                expr = if self.continues("(") {
                    let args = self.listed(|p| p.expr(0))?;
                    Expr::Method(Box::new(expr), name.text, args, name.line)
                } else {
                    Expr::Field(Box::new(expr), name.text, name.line)
                };
            } else if self.continues("[") {
                let line = self.advance().line;
                let key = self.expr(0)?;
                self.expect("]")?;
                expr = Expr::Index(Box::new(expr), Box::new(key), line);
            } else {
                return Ok(expr);
            }
        }
    }

    fn primary(&mut self) -> Result<Expr> {
        let token = self.advance();
        let line = token.line;
        Ok(match (token.kind, token.text.as_str()) {
            (Kind::Int, text) => Expr::Int(
                text.parse()
                    .map_err(|_| error(line, format!("integer {text} is too large")))?,
            ),
            (Kind::Float, text) => {
                Expr::Float(text.parse().map_err(|_| error(line, "invalid float"))?)
            }
            (Kind::Str, text) => Expr::Str(unescape(&text[1..text.len() - 1], line)?),
            (Kind::Keyword, "true") => Expr::Bool(true),
            (Kind::Keyword, "false") => Expr::Bool(false),
            (Kind::Keyword, "nil") => Expr::Nil,
            (Kind::Name, name) if self.records.contains_key(name) && self.continues("{") => {
                let name = name.to_string();
                let fields = self.entries("}", |p| {
                    let field = p.name()?.text;
                    p.expect(":")?;
                    Ok((field, p.expr(0)?))
                })?;
                Expr::Record(name, fields, line)
            }
            (Kind::Name, name)
                if self.continues("[")
                    && self.peek(1).kind == Kind::Name
                    && self.records.contains_key(&self.peek(1).text)
                    && self.peek(2).text == "]"
                    && self.peek(3).text == "(" =>
            {
                // `query[Router](sql)` calls the host's generic query with
                // Router: it becomes `query.Router("Router", sql)`.
                let name = name.to_string();
                self.advance();
                let record = self.advance().text;
                self.advance();
                let mut args = vec![Expr::Str(record.clone())];
                args.extend(self.listed(|p| p.expr(0))?);
                self.instances.push((name.clone(), record.clone(), line));
                Expr::Call(format!("{name}.{record}"), args, line)
            }
            (Kind::Name, name)
                if self.continues("[")
                    && self.peek(1).kind == Kind::Name
                    && self
                        .peek(1)
                        .text
                        .starts_with(|c: char| c.is_ascii_uppercase())
                    && self.peek(2).text == "]"
                    && self.peek(3).text == "(" =>
            {
                let record = &self.peek(1).text;
                return Err(error(
                    line,
                    format!("{name}[{record}]: unknown record {record}"),
                ));
            }
            (Kind::Name, name) => {
                let name = name.to_string();
                if self.continues("(") {
                    Expr::Call(name, self.listed(|p| p.expr(0))?, line)
                } else {
                    Expr::Name(name, line)
                }
            }
            (Kind::Op, "(") => {
                let expr = self.expr(0)?;
                self.expect(")")?;
                expr
            }
            (Kind::Op, "[") => {
                self.pos -= 1;
                Expr::List(self.entries("]", |p| p.expr(0))?, line)
            }
            (Kind::Op, "{") => {
                self.pos -= 1;
                let entries = self.entries("}", |p| {
                    let key = p.expr(0)?;
                    p.expect(":")?;
                    Ok((key, p.expr(0)?))
                })?;
                Expr::Map(entries, line)
            }
            _ => {
                self.pos -= 1;
                return Err(self.error("expected an expression"));
            }
        })
    }

    /// Comma-separated entries between an opening bracket and `close`; a
    /// trailing comma is allowed, and entries may span lines.
    fn entries<T>(
        &mut self,
        close: &str,
        mut entry: impl FnMut(&mut Parser) -> Result<T>,
    ) -> Result<Vec<T>> {
        self.advance();
        let mut items = Vec::new();
        while !self.at(close) {
            items.push(entry(self)?);
            if !self.at(close) {
                self.expect(",")?;
            }
        }
        self.expect(close)?;
        Ok(items)
    }
}

fn unescape(text: &str, line: usize) -> Result<String> {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        out.push(match chars.next() {
            Some('n') => '\n',
            Some('t') => '\t',
            Some('r') => '\r',
            Some(c @ ('"' | '\\')) => c,
            Some(c) => return Err(error(line, format!("invalid escape \\{c}"))),
            None => return Err(error(line, "invalid escape")),
        });
    }
    Ok(out)
}

/// Whether `expr` can be a parameter's default.
pub fn is_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Nil | Expr::Bool(_) | Expr::Int(_) | Expr::Float(_) | Expr::Str(_) => true,
        Expr::Unary(op, operand, _) => {
            op == "-" && matches!(**operand, Expr::Int(_) | Expr::Float(_))
        }
        Expr::List(items, _) => items.is_empty(),
        Expr::Map(entries, _) => entries.is_empty(),
        _ => false,
    }
}
