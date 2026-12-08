//! Tokens, the syntax tree and the parser.
//!
//! The lexer keeps every character: whitespace and comments become trivia
//! tokens. The parser reads the other tokens and builds two trees at once:
//! the AST the compiler uses, whose expressions carry spans, and a lossless
//! rowan tree (see `cst`) for editors and the formatter.

use std::collections::HashMap;
use std::fmt;

use rowan::{Checkpoint, GreenNodeBuilder};

use super::cst::{SyntaxKind, SyntaxNode};
use super::{CompileError, Result, error};
use crate::program::{MAX_TYPE_DEPTH, Type};

pub const KEYWORDS: &[&str] = &[
    "fn", "if", "else", "while", "return", "true", "false", "nil", "from", "import", "try",
    "catch", "finally", "throw", "for", "in", "break", "continue", "as",
];

/// Starts a record's declaration, `record NAME { ... }`, but is a name
/// anywhere else: `record = new[0]`.
pub const RECORD: &str = "record";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Int,
    Float,
    Str,
    Name,
    Keyword,
    Op,
    /// What doesn't lex: no rule accepts it, so the parser stops there.
    Error,
    Eof,
}

/// Where an expression is: the line its errors name, and the byte offsets
/// where it starts and ends in the source.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Span {
    pub line: usize,
    pub start: usize,
    pub end: usize,
}

impl Span {
    /// A span for code the compiler makes, which has a line but no offsets.
    pub fn at(line: usize) -> Span {
        Span {
            line,
            start: 0,
            end: 0,
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.line)
    }
}

/// A token the parser reads: anything but whitespace and comments.
#[derive(Clone, Debug)]
pub struct Token {
    pub kind: Kind,
    pub text: String,
    pub line: usize,
    /// Its byte offsets in the source.
    pub offset: usize,
    pub end: usize,
    /// Whether a newline comes before this token: a binary operator or call
    /// parenthesis there starts a new statement instead of continuing one.
    pub starts_line: bool,
    /// Its index among all the tokens, trivia included.
    pub raw: usize,
}

impl Token {
    pub fn span(&self) -> Span {
        Span {
            line: self.line,
            start: self.offset,
            end: self.end,
        }
    }
}

/// A token of the lossless tree, trivia included.
#[derive(Clone, Debug)]
pub struct RawToken {
    pub kind: SyntaxKind,
    pub text: String,
}

/// A source's tokens: all of them, the ones the parser reads, and what
/// didn't lex.
pub struct Lexed {
    pub raw: Vec<RawToken>,
    pub tokens: Vec<Token>,
    pub errors: Vec<CompileError>,
}

/// The records `source` names but doesn't declare, which a host may provide:
/// capitalized names used as types (`x: User`, `-> User`, `list[User]`,
/// `map[str, User]`, `query[User]`) or in record literals (`User { ... }`).
pub fn wanted_records(source: &str) -> Result<Vec<String>> {
    Ok(wanted_from(&tokenize(source)?))
}

/// The records `tokens` name but don't declare: see `wanted_records`.
pub fn wanted_from(tokens: &[Token]) -> Vec<String> {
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
    wanted
}

/// An int literal's value: decimal, or hex (`0xff`) or binary (`0b1010`),
/// which give its 64 bits, so `0xffffffffffffffff` is -1.
fn int(text: &str) -> std::result::Result<i64, String> {
    let (digits, radix, kind) = match text.split_at_checked(2) {
        Some(("0x", digits)) => (digits, 16, "hex"),
        Some(("0b", digits)) => (digits, 2, "binary"),
        _ => {
            return text
                .parse()
                .map_err(|_| format!("integer {text} is too large"));
        }
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return Err(format!("invalid {kind} literal {text}"));
    }
    u64::from_str_radix(digits, radix)
        .map(|bits| bits as i64)
        .map_err(|_| format!("{kind} literal {text} is more than 64 bits"))
}

/// The tokens the parser reads, or the first that doesn't lex.
pub fn tokenize(source: &str) -> Result<Vec<Token>> {
    Ok(lexed(source)?.tokens)
}

/// `source`'s tokens, or the first that doesn't lex.
pub fn lexed(source: &str) -> Result<Lexed> {
    let mut lexed = lex(source);
    if !lexed.errors.is_empty() {
        return Err(lexed.errors.remove(0));
    }
    Ok(lexed)
}

/// Splits `source` into tokens, keeping every character: what doesn't lex
/// becomes an error token, and an error.
pub fn lex(source: &str) -> Lexed {
    lex_at(source, 0, 1)
}

/// As `lex`, for `source` found at byte `base` and line `first_line` of a
/// larger source: the code interpolated in a string.
fn lex_at(source: &str, base: usize, first_line: usize) -> Lexed {
    let chars: Vec<(usize, char)> = source.char_indices().collect();
    let byte = |i: usize| chars.get(i).map_or(source.len(), |(b, _)| *b);
    let at = |i: usize| chars.get(i).map(|(_, c)| *c);
    let mut lexed = Lexed {
        raw: Vec::new(),
        tokens: Vec::new(),
        errors: Vec::new(),
    };
    let (mut line, mut starts_line, mut i) = (first_line, true, 0);
    while i < chars.len() {
        let start = i;
        // Lines a token spans past its first: a backtick string's.
        let mut lines_in = 0;
        let c = chars[i].1;
        let next = at(i + 1);
        let kind = match c {
            ' ' | '\t' | '\r' | '\n' => {
                while let Some(c @ (' ' | '\t' | '\r' | '\n')) = at(i) {
                    if c == '\n' {
                        line += 1;
                        starts_line = true;
                    }
                    i += 1;
                }
                lexed.raw.push(RawToken {
                    kind: SyntaxKind::Whitespace,
                    text: source[byte(start)..byte(i)].to_string(),
                });
                continue;
            }
            '/' if next == Some('/') => {
                while at(i).is_some_and(|c| c != '\n') {
                    i += 1;
                }
                lexed.raw.push(RawToken {
                    kind: SyntaxKind::Comment,
                    text: source[byte(start)..byte(i)].to_string(),
                });
                continue;
            }
            // Hex or binary: the rest of the word, checked when parsed.
            '0' if matches!(next, Some('x' | 'b')) => {
                i += 2;
                while at(i).is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                    i += 1;
                }
                Some(Kind::Int)
            }
            '0'..='9' => {
                while at(i).is_some_and(|c| c.is_ascii_digit()) {
                    i += 1;
                }
                let mut kind = Kind::Int;
                if at(i) == Some('.') && at(i + 1).is_some_and(|c| c.is_ascii_digit()) {
                    kind = Kind::Float;
                    i += 1;
                    while at(i).is_some_and(|c| c.is_ascii_digit()) {
                        i += 1;
                    }
                }
                if matches!(at(i), Some('e' | 'E')) {
                    let mut j = i + 1;
                    if matches!(at(j), Some('+' | '-')) {
                        j += 1;
                    }
                    if at(j).is_some_and(|c| c.is_ascii_digit()) {
                        kind = Kind::Float;
                        i = j;
                        while at(i).is_some_and(|c| c.is_ascii_digit()) {
                            i += 1;
                        }
                    }
                }
                Some(kind)
            }
            // A string, with any code interpolated in it: one in backticks
            // is raw, and may span lines.
            quote @ ('"' | '`') => {
                let mut scanner = Scanner {
                    chars: &chars,
                    too_deep: false,
                };
                let closed;
                (i, closed) = scanner.string(i + 1, quote, 0, None);
                lines_in = source[byte(start)..byte(i)].matches('\n').count();
                if !closed {
                    let span = Span {
                        line,
                        start: byte(start),
                        end: byte(i),
                    };
                    let message = if scanner.too_deep {
                        "strings nest too deeply"
                    } else {
                        "unterminated string"
                    };
                    lexed.errors.push(error(span, message));
                }
                closed.then_some(Kind::Str)
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                while at(i).is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                    i += 1;
                }
                let text = &source[byte(start)..byte(i)];
                Some(if KEYWORDS.contains(&text) {
                    Kind::Keyword
                } else {
                    Kind::Name
                })
            }
            _ => {
                let pair: String = [c, next.unwrap_or(' ')].iter().collect();
                let triple: String = [c, next.unwrap_or(' '), at(i + 2).unwrap_or(' ')]
                    .iter()
                    .collect();
                i += 1;
                if THREE_CHAR_OPS.contains(&triple.as_str()) {
                    i += 2;
                    Some(Kind::Op)
                } else if TWO_CHAR_OPS.contains(&pair.as_str()) {
                    i += 1;
                    Some(Kind::Op)
                } else if "-+*/%<>!=(){},;.:[]?&|^~".contains(c) {
                    Some(Kind::Op)
                } else {
                    let span = Span {
                        line,
                        start: byte(start),
                        end: byte(i),
                    };
                    let message = format!("unexpected character {c:?}");
                    lexed.errors.push(error(span, message));
                    None
                }
            }
        };
        let text = source[byte(start)..byte(i)].to_string();
        let kind = kind.unwrap_or(Kind::Error);
        lexed.tokens.push(Token {
            kind,
            text: text.clone(),
            line,
            offset: byte(start),
            end: byte(i),
            starts_line,
            raw: lexed.raw.len(),
        });
        starts_line = false;
        line += lines_in;
        let kind = match kind {
            Kind::Int => SyntaxKind::Int,
            Kind::Float => SyntaxKind::Float,
            Kind::Str => SyntaxKind::Str,
            Kind::Name => SyntaxKind::Ident,
            Kind::Keyword => SyntaxKind::Keyword,
            Kind::Error => SyntaxKind::ErrorToken,
            Kind::Op | Kind::Eof => SyntaxKind::Op,
        };
        lexed.raw.push(RawToken { kind, text });
    }
    // `record` is the keyword where it declares one: a name follows it.
    for i in 1..lexed.tokens.len() {
        let (before, after) = lexed.tokens.split_at_mut(i);
        let (token, next) = (&mut before[i - 1], &after[0]);
        if token.kind == Kind::Name
            && token.text == RECORD
            && next.kind == Kind::Name
            && !next.starts_line
        {
            token.kind = Kind::Keyword;
            lexed.raw[token.raw].kind = SyntaxKind::Keyword;
        }
    }
    lexed.tokens.push(Token {
        kind: Kind::Eof,
        text: "end of file".into(),
        line,
        offset: source.len(),
        end: source.len(),
        starts_line: true,
        raw: lexed.raw.len(),
    });
    if base > 0 {
        for token in &mut lexed.tokens {
            token.offset += base;
            token.end += base;
        }
        for error in &mut lexed.errors {
            error.span = error.span.map(|(start, end)| (start + base, end + base));
        }
    }
    lexed
}

/// Finds where strings end, past the code interpolated in them, which may
/// have strings of its own.
struct Scanner<'a> {
    chars: &'a [(usize, char)],
    /// Whether strings nested in interpolated code too deeply to follow.
    too_deep: bool,
}

impl Scanner<'_> {
    fn at(&self, i: usize) -> Option<char> {
        self.chars.get(i).map(|&(_, c)| c)
    }

    /// From just past a string's opening `quote`, to just past its closing
    /// one, and whether it has one. `code` gets where the code interpolated
    /// in it is, past each `${` and before its `}`.
    fn string(
        &mut self,
        mut i: usize,
        quote: char,
        depth: usize,
        mut code: Option<&mut Vec<(usize, usize)>>,
    ) -> (usize, bool) {
        loop {
            match self.at(i) {
                None => return (i, false),
                Some('\n') if quote == '"' => return (i, false),
                Some(c) if c == quote => return (i + 1, true),
                Some('\\') if quote == '"' => i = (i + 2).min(self.chars.len()),
                Some('$') if self.at(i + 1) == Some('{') => {
                    let (end, closed) = self.code(i + 2, quote == '`', depth + 1);
                    if !closed {
                        return (end, false);
                    }
                    if let Some(code) = code.as_deref_mut() {
                        code.push((i + 2, end - 1));
                    }
                    i = end;
                }
                Some(_) => i += 1,
            }
        }
    }

    /// From just past `${` to just past the `}` that closes it, and whether
    /// one does. In a string in double quotes, it may not span lines.
    fn code(&mut self, mut i: usize, lines: bool, depth: usize) -> (usize, bool) {
        if depth > MAX_NESTING {
            self.too_deep = true;
            return (i, false);
        }
        let mut braces = 0usize;
        loop {
            match self.at(i) {
                None => return (i, false),
                Some('\n') if !lines => return (i, false),
                Some(quote @ ('"' | '`')) => {
                    let (end, closed) = self.string(i + 1, quote, depth, None);
                    if !closed {
                        return (end, false);
                    }
                    i = end;
                }
                Some('{') => {
                    braces += 1;
                    i += 1;
                }
                Some('}') if braces == 0 => return (i + 1, true),
                Some('}') => {
                    braces -= 1;
                    i += 1;
                }
                Some(_) => i += 1,
            }
        }
    }
}

/// Where the code interpolated in a string token is: the byte ranges of
/// `text` past each `${` and before its `}`.
pub(super) fn interpolations(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let Some(&(_, quote)) = chars.first() else {
        return Vec::new();
    };
    let byte = |i: usize| chars.get(i).map_or(text.len(), |&(b, _)| b);
    let mut code = Vec::new();
    let mut scanner = Scanner {
        chars: &chars,
        too_deep: false,
    };
    scanner.string(1, quote, 0, Some(&mut code));
    code.into_iter()
        .map(|(start, end)| (byte(start), byte(end)))
        .collect()
}

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64, Span),
    Float(f64, Span),
    Str(String, Span),
    Bool(bool, Span),
    Nil(Span),
    Name(String, Span),
    Unary(String, Box<Expr>, Span),
    Binary(String, Box<Expr>, Box<Expr>, Span),
    Call(String, Vec<Expr>, Span),
    Method(Box<Expr>, String, Vec<Expr>, Span),
    List(Vec<Expr>, Span),
    Map(Vec<(Expr, Expr)>, Span),
    Record(String, Vec<(String, Expr)>, Span),
    Index(Box<Expr>, Box<Expr>, Span),
    Field(Box<Expr>, String, Span),
    /// `name: value`, an argument of a call given by name. Only in a call's
    /// arguments, after those given in order.
    Named(String, Box<Expr>, Span),
    /// A value the compiler already put in a register: the object or key of
    /// a compound assignment like `counts[key] += 1`. Never parsed.
    Evaluated(usize, Type),
}

impl Expr {
    /// Where the expression is; one the compiler made has no span.
    pub fn span(&self) -> Span {
        match self {
            Expr::Int(_, span)
            | Expr::Float(_, span)
            | Expr::Str(_, span)
            | Expr::Bool(_, span)
            | Expr::Nil(span)
            | Expr::Name(_, span)
            | Expr::Unary(_, _, span)
            | Expr::Binary(_, _, _, span)
            | Expr::Call(_, _, span)
            | Expr::Method(_, _, _, span)
            | Expr::List(_, span)
            | Expr::Map(_, span)
            | Expr::Record(_, _, span)
            | Expr::Index(_, _, span)
            | Expr::Field(_, _, span)
            | Expr::Named(_, _, span) => *span,
            Expr::Evaluated(..) => Span::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign {
        name: String,
        value: Expr,
        line: usize,
        annotation: Option<Type>,
    },
    /// `object[key] = value`, or with `op`, `object[key] += value` and the like.
    SetIndex {
        object: Expr,
        key: Expr,
        op: Option<String>,
        value: Expr,
        line: usize,
    },
    /// `object.field = value`, or with `op`, `object.field += value` and the like.
    SetField {
        object: Expr,
        field: String,
        op: Option<String>,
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
    /// `for item in list { }`, or `for index, item in list { }`. Its
    /// variables are its own, there only while it runs.
    For {
        index: Option<String>,
        item: String,
        /// Where the variables are named.
        index_at: Option<Span>,
        item_at: Span,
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
    /// What was parsed of a statement that didn't parse, while recovering:
    /// its complete expressions, typed for editors but never run, and the
    /// variables it would have assigned.
    Partial {
        exprs: Vec<Expr>,
        assigns: Vec<String>,
        line: usize,
    },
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
            | Stmt::Continue(line)
            | Stmt::Partial { line, .. } => *line,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Catch {
    pub kind: Option<String>,
    /// The variable that holds what it catches, its own, there only while
    /// its body runs; and where it's named.
    pub name: Option<String>,
    pub name_at: Option<Span>,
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
    /// Where its name is: what errors about the function as a whole are about.
    pub span: Span,
    /// For a host function: whether it takes named arguments past its
    /// parameters, which its last parameter, a `map[str, any]`, receives,
    /// and the host checks.
    pub named: bool,
    /// The variables it binds for all of it, each where it does: its
    /// parameters and what it assigns to, for editors. Loop and catch
    /// variables are their blocks' own, not its.
    pub bindings: Vec<(String, Span)>,
}

pub struct Imported {
    pub name: String,
    /// Where its name is.
    pub span: Span,
    /// The name the program knows it by, and where that is: `find` for
    /// `from search import query as find`, or else its name.
    pub local: String,
    pub local_span: Span,
}

/// `from LIBRARY import NAMES`, or for `import LIBRARY.NAME`, which imports
/// what's at a path whole, `whole` and the one name.
pub struct Import {
    pub library: String,
    pub names: Vec<Imported>,
    pub line: usize,
    pub whole: bool,
}

pub struct RecordDecl {
    pub name: String,
    pub fields: Vec<(String, Type)>,
}

#[derive(Default)]
pub struct Source {
    pub records: Vec<RecordDecl>,
    pub imports: Vec<Import>,
    pub functions: Vec<Function>,
    /// Generic host functions used with a record, as `query[Router](...)`:
    /// the function, the record and the line.
    pub instances: Vec<(String, String, usize)>,
}

/// Operators of three characters.
const THREE_CHAR_OPS: &[&str] = &["<<=", ">>="];

/// Operators of two characters; the rest are one.
const TWO_CHAR_OPS: &[&str] = &[
    "==", "!=", "<=", ">=", "&&", "||", "->", "+=", "-=", "*=", "/=", "%=", "??", "<<", ">>", "&=",
    "|=", "^=",
];

/// `x += e` and the like: each is `x = x + e`, with the target evaluated once.
pub const COMPOUND: &[&str] = &["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="];

/// From loosest to tightest. The bitwise operators bind tighter than
/// comparison, so `x & 1 == 0` is `(x & 1) == 0`.
const BINARY: &[&[&str]] = &[
    &["??"],
    &["||"],
    &["&&"],
    &["==", "!=", "<", "<=", ">", ">="],
    &["|"],
    &["^"],
    &["&"],
    &["<<", ">>"],
    &["+", "-"],
    &["*", "/", "%"],
];

/// The binary operator of compound assignment `text`: `+` for `+=`.
fn compound(text: &str) -> Option<String> {
    COMPOUND
        .contains(&text)
        .then(|| text.trim_end_matches('=').to_string())
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// Record names by declaration order, known before parsing so types and
    /// record literals can name records declared later in the file.
    records: HashMap<String, u32>,
    instances: Vec<(String, String, usize)>,
    /// How deeply the expressions, blocks and types being parsed nest.
    depth: usize,
    /// For editors: skip statements and items that don't parse instead of
    /// failing, as source being edited often has some.
    recover: bool,
    /// While recovering, the complete expressions of the statement being
    /// parsed that its error stranded, for `Stmt::Partial`.
    stranded: Vec<Expr>,
    /// Every token, trivia included, for the lossless tree, and how many of
    /// them are in it so far.
    raw: Vec<RawToken>,
    emitted: usize,
    /// The lossless tree so far: its root, a SourceFile, is open, and each
    /// construct is wrapped in its node once it parses.
    builder: GreenNodeBuilder<'static>,
    /// The end of the last token read.
    last_end: usize,
    /// The variables the function being parsed binds, and where.
    bindings: Vec<(String, Span)>,
    /// What didn't lex, records declared twice, and while recovering, what
    /// didn't parse.
    pub errors: Vec<CompileError>,
}

/// How deeply source may nest. Parsing and compiling recurse into nested
/// code, so this keeps deep input from overflowing the stack.
const MAX_NESTING: usize = 100;

impl Parser {
    /// `host` names the records the host declares, which come first.
    pub fn new(lexed: Lexed, host: &[String]) -> Parser {
        let tokens = lexed.tokens;
        let mut errors = lexed.errors;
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
                    errors.push(error(
                        pair[1].span(),
                        format!("record {name} is defined by the host"),
                    ));
                    continue;
                }
                let index = records.len() as u32;
                if records.insert(name.clone(), index).is_some() {
                    errors.push(error(
                        pair[1].span(),
                        format!("record {name} already defined"),
                    ));
                }
            }
        }
        let mut builder = GreenNodeBuilder::new();
        builder.start_node(SyntaxKind::SourceFile.into());
        Parser {
            depth: 0,
            tokens,
            pos: 0,
            records,
            instances: Vec::new(),
            recover: false,
            stranded: Vec::new(),
            raw: lexed.raw,
            emitted: 0,
            builder,
            last_end: 0,
            bindings: Vec::new(),
            errors,
        }
    }

    /// This parser, recovering from statements and items that don't parse.
    pub fn recovering(mut self) -> Parser {
        self.recover = true;
        self
    }

    /// The lossless tree of what was parsed, with any tokens not yet read at
    /// its end. The parser can't be used after.
    pub fn tree(&mut self) -> SyntaxNode {
        self.emit_through(self.raw.len());
        let mut builder = std::mem::take(&mut self.builder);
        builder.finish_node();
        SyntaxNode::new_root(builder.finish())
    }

    /// Adds the raw tokens before index `end` to the tree.
    fn emit_through(&mut self, end: usize) {
        while self.emitted < end.min(self.raw.len()) {
            let token = &self.raw[self.emitted];
            self.builder.token(token.kind.into(), &token.text);
            self.emitted += 1;
        }
    }

    /// A point to wrap what's read after it in a node, once that parses:
    /// after the trivia before the next token, which stays outside.
    fn checkpoint(&mut self) -> Checkpoint {
        let next = self.peek(0).raw;
        self.emit_through(next);
        self.builder.checkpoint()
    }

    /// Wraps what was read since `checkpoint` in a node of `kind`.
    fn wrap(&mut self, checkpoint: Checkpoint, kind: SyntaxKind) {
        self.builder.start_node_at(checkpoint, kind.into());
        self.builder.finish_node();
    }

    /// The span on `line` from byte `start` to the end of the last token read.
    fn span(&self, line: usize, start: usize) -> Span {
        Span {
            line,
            start,
            end: self.last_end.max(start),
        }
    }

    /// The braces opened, less those closed, by the tokens read since
    /// `start`.
    fn opened_since(&self, start: usize) -> usize {
        let mut depth = 0usize;
        for token in &self.tokens[start..self.pos.min(self.tokens.len())] {
            if token.kind == Kind::Op && token.text == "{" {
                depth += 1;
            } else if token.kind == Kind::Op && token.text == "}" {
                depth = depth.saturating_sub(1);
            }
        }
        depth
    }

    /// Skips the rest of a statement that didn't parse, which started at
    /// token `start`: to the next line outside any braces it opens, or the
    /// block's end.
    fn skip_statement(&mut self, start: usize) {
        let mut depth = self.opened_since(start);
        let mut first = self.pos == start;
        loop {
            let token = self.peek(0);
            if token.kind == Kind::Eof || (!first && depth == 0 && token.starts_line) {
                return;
            }
            if token.kind == Kind::Op && token.text == "}" {
                if depth == 0 {
                    return;
                }
                depth -= 1;
            } else if token.kind == Kind::Op && token.text == "{" {
                depth += 1;
            }
            first = false;
            self.advance();
        }
    }

    /// Skips the rest of an import, record or function that didn't parse,
    /// which started at token `start`, to the next one.
    fn skip_item(&mut self, start: usize) {
        let mut depth = self.opened_since(start);
        if self.pos == start {
            self.advance();
        }
        loop {
            let token = self.peek(0);
            if token.kind == Kind::Eof {
                return;
            }
            let starts_item = token.kind == Kind::Keyword
                && matches!(token.text.as_str(), "fn" | "record" | "from" | "import");
            if depth == 0 && token.starts_line && starts_item {
                return;
            }
            if token.kind == Kind::Op && token.text == "{" {
                depth += 1;
            } else if token.kind == Kind::Op && token.text == "}" {
                depth = depth.saturating_sub(1);
            }
            self.advance();
        }
    }

    fn peek(&self, ahead: usize) -> &Token {
        &self.tokens[(self.pos + ahead).min(self.tokens.len() - 1)]
    }

    fn advance(&mut self) -> Token {
        let token = self.peek(0).clone();
        if token.kind != Kind::Eof {
            self.emit_through(token.raw + 1);
            self.last_end = token.end;
        }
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

    /// Like `continues`, for the token after the next.
    fn continues_after(&self, text: &str) -> bool {
        let token = self.peek(1);
        token.kind == Kind::Op && token.text == text && !token.starts_line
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

    /// Goes one level deeper, failing past `MAX_NESTING`.
    fn deeper(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(error(self.peek(0).span(), "nested too deeply"));
        }
        Ok(())
    }

    /// Parses with `parse` one level deeper.
    fn nested<T>(&mut self, parse: impl FnOnce(&mut Parser) -> Result<T>) -> Result<T> {
        self.deeper()?;
        let parsed = parse(self);
        self.depth -= 1;
        parsed
    }

    fn error(&self, message: impl std::fmt::Display) -> CompileError {
        let token = self.peek(0);
        error(token.span(), format!("{message}, found '{}'", token.text))
    }

    /// The source's items. Without recovering, fails at the first error;
    /// recovering, skips what doesn't parse, adding it to `errors`.
    pub fn source(&mut self) -> Result<Source> {
        if !self.recover && !self.errors.is_empty() {
            return Err(self.errors.remove(0));
        }
        let mut source = Source {
            records: Vec::new(),
            imports: Vec::new(),
            functions: Vec::new(),
            instances: Vec::new(),
        };
        while self.peek(0).kind != Kind::Eof {
            let (start, depth) = (self.pos, self.depth);
            let checkpoint = self.checkpoint();
            let parsed = if self.at("from") {
                self.import().map(|i| source.imports.push(i))
            } else if self.at("import") {
                self.whole_import().map(|i| source.imports.push(i))
            } else if self.peek(0).text == RECORD {
                // Mid-edit, `record` with no name yet is a record too.
                self.record().map(|r| source.records.push(r))
            } else {
                self.function().map(|f| source.functions.push(f))
            };
            if let Err(e) = parsed {
                if !self.recover {
                    return Err(e);
                }
                self.report(e);
                self.depth = depth;
                self.skip_item(start);
                self.wrap(checkpoint, SyntaxKind::Error);
            }
        }
        source.instances = std::mem::take(&mut self.instances);
        Ok(source)
    }

    pub fn ty(&mut self) -> Result<Type> {
        let line = self.peek(0).line;
        let checkpoint = self.checkpoint();
        let t = self.nested(Parser::type_at)?;
        self.wrap(checkpoint, SyntaxKind::Type);
        if t.depth() > MAX_TYPE_DEPTH {
            return Err(error(
                line,
                format!("a type nests more than {MAX_TYPE_DEPTH} deep"),
            ));
        }
        Ok(t)
    }

    fn type_at(&mut self) -> Result<Type> {
        let token = self.peek(0).clone();
        if token.kind != Kind::Name {
            return Err(self.error("expected a type"));
        }
        let builtin = matches!(
            token.text.as_str(),
            "int" | "float" | "bool" | "str" | "task" | "list" | "map"
        );
        if !builtin && !self.records.contains_key(&token.text) {
            return Err(self.error(
                "expected a type (int, float, bool, str, a record, list[T], map[K, V] or task[T])",
            ));
        }
        self.advance();
        let inner = |parser: &mut Parser| -> Result<Box<Type>> { Ok(Box::new(parser.ty()?)) };
        let base = match token.text.as_str() {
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
                    return Err(error(token.span(), format!("{key} cannot be a map key")));
                }
                self.expect(",")?;
                let value = inner(self)?;
                self.expect("]")?;
                Type::Map(key, value)
            }
            name => Type::Record(self.records[name], name.into()),
        };
        // `T?`: a T or nil.
        if self.at("??") {
            return Err(error(token.span(), format!("{base}? cannot be optional")));
        }
        if !self.at("?") || self.peek(0).starts_line {
            return Ok(base);
        }
        self.advance();
        Type::optional(base.clone())
            .ok_or_else(|| error(token.span(), format!("{base} cannot be optional")))
    }

    /// `from LIBRARY import ITEM, ITEM...`, where a host function's item may
    /// declare its signature and rename it:
    /// `from PATH import NAME [as LOCAL], ...`.
    fn import(&mut self) -> Result<Import> {
        let checkpoint = self.checkpoint();
        let line = self.expect("from")?.line;
        // A module's path is dotted: `from sales.pricing import discount`.
        let mut library = self.name()?.text;
        while self.at(".") && !self.peek(0).starts_line {
            self.advance();
            library.push('.');
            library.push_str(&self.name()?.text);
        }
        self.expect("import")?;
        let mut names = vec![self.imported()?];
        while self.at(",") {
            self.advance();
            names.push(self.imported()?);
        }
        self.wrap(checkpoint, SyntaxKind::Import);
        Ok(Import {
            library,
            names,
            line,
            whole: false,
        })
    }

    /// `import PATH [as LOCAL]`: what's at the path, whole, by its last name
    /// or LOCAL.
    fn whole_import(&mut self) -> Result<Import> {
        let checkpoint = self.checkpoint();
        let line = self.expect("import")?.line;
        let item = self.checkpoint();
        let mut path = vec![self.name()?];
        while self.at(".") && !self.peek(0).starts_line {
            self.advance();
            path.push(self.name()?);
        }
        let last = path.pop().expect("a path has a name");
        let library: Vec<String> = path.into_iter().map(|t| t.text).collect();
        let (mut local, mut local_span) = (last.text.clone(), last.span());
        if self.at("as") {
            self.advance();
            let alias = self.name()?;
            local_span = alias.span();
            local = alias.text;
        }
        self.wrap(item, SyntaxKind::ImportItem);
        self.wrap(checkpoint, SyntaxKind::Import);
        Ok(Import {
            library: library.join("."),
            names: vec![Imported {
                span: last.span(),
                name: last.text,
                local,
                local_span,
            }],
            line,
            whole: true,
        })
    }

    fn imported(&mut self) -> Result<Imported> {
        let checkpoint = self.checkpoint();
        let name = self.name()?;
        let span = name.span();
        let name = name.text;
        // The host gives what it binds its signature; a program can't.
        if self.at("(") {
            let message = format!("{name} must be imported without a signature: the host gives it");
            return Err(error(self.peek(0).span(), message));
        }
        let (mut local, mut local_span) = (name.clone(), span);
        if self.at("as") {
            self.advance();
            let alias = self.name()?;
            local_span = alias.span();
            local = alias.text;
        }
        self.wrap(checkpoint, SyntaxKind::ImportItem);
        Ok(Imported {
            name,
            span,
            local,
            local_span,
        })
    }

    /// `record NAME { FIELD: TYPE, ... }`
    fn record(&mut self) -> Result<RecordDecl> {
        let checkpoint = self.checkpoint();
        self.advance();
        let name = self.name()?.text;
        self.expect("{")?;
        let mut fields: Vec<(String, Type)> = Vec::new();
        while !self.at("}") {
            let field_checkpoint = self.checkpoint();
            let field = self.name()?;
            if fields.iter().any(|(f, _)| *f == field.text) {
                return Err(error(
                    field.span(),
                    format!("duplicate field {}", field.text),
                ));
            }
            self.expect(":")?;
            fields.push((field.text, self.ty()?));
            if !self.at("}") {
                self.expect(",")?;
            }
            self.wrap(field_checkpoint, SyntaxKind::RecordField);
        }
        self.expect("}")?;
        self.wrap(checkpoint, SyntaxKind::Record);
        Ok(RecordDecl { name, fields })
    }

    /// `fn NAME(PARAM: TYPE, ...) [-> TYPE] { ... }`
    fn function(&mut self) -> Result<Function> {
        let checkpoint = self.checkpoint();
        self.bindings.clear();
        let line = self.expect("fn")?.line;
        let name = self.name()?;
        let span = name.span();
        let name = name.text;
        let params = self.listed(SyntaxKind::ParamList, Parser::param)?;
        let mut ret = None;
        if self.at("->") {
            self.advance();
            ret = Some(self.ty()?);
        }
        let body = self.block()?;
        self.wrap(checkpoint, SyntaxKind::Fn);
        Ok(Function {
            name,
            params,
            ret,
            body,
            line,
            span,
            named: false,
            bindings: std::mem::take(&mut self.bindings),
        })
    }

    /// `NAME: TYPE`, or `NAME: TYPE = LITERAL` with a default.
    fn param(&mut self) -> Result<Param> {
        let checkpoint = self.checkpoint();
        let name = self.bound()?;
        self.expect(":")?;
        let ty = self.ty()?;
        let mut default = None;
        if self.at("=") {
            self.advance();
            let line = self.peek(0).line;
            let value = self.expr(0)?;
            if !is_literal(&value) {
                return Err(error(
                    Span {
                        line,
                        ..value.span()
                    },
                    format!(
                        "the default of {name} must be a literal: nil, true, false, a number, a string, [] or {{}}"
                    ),
                ));
            }
            default = Some(value);
        }
        self.wrap(checkpoint, SyntaxKind::Param);
        Ok(Param { name, ty, default })
    }

    /// `(ITEM, ...)`, in a node of `kind`.
    fn listed<T>(
        &mut self,
        kind: SyntaxKind,
        mut item: impl FnMut(&mut Parser) -> Result<T>,
    ) -> Result<Vec<T>> {
        let checkpoint = self.checkpoint();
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
        self.wrap(checkpoint, kind);
        Ok(items)
    }

    /// A call's arguments: those given in order, then those given by name.
    fn args(&mut self) -> Result<Vec<Expr>> {
        let args = self.listed(SyntaxKind::ArgList, Parser::arg)?;
        let mut named: Vec<&str> = Vec::new();
        for arg in &args {
            match arg {
                Expr::Named(name, _, span) => {
                    if named.contains(&name.as_str()) {
                        return Err(error(*span, format!("argument {name} is given twice")));
                    }
                    named.push(name);
                }
                other if !named.is_empty() => {
                    let message = "an argument given in order can't follow one given by name";
                    return Err(error(other.span(), message));
                }
                _ => {}
            }
        }
        Ok(args)
    }

    /// An argument: `value`, or by name, `name: value`.
    fn arg(&mut self) -> Result<Expr> {
        let named = self.peek(0).kind == Kind::Name
            && self.peek(1).kind == Kind::Op
            && self.peek(1).text == ":";
        if !named {
            return self.expr(0);
        }
        let checkpoint = self.checkpoint();
        let name = self.advance();
        self.advance();
        let value = self.expr(0)?;
        self.wrap(checkpoint, SyntaxKind::NamedArg);
        let span = self.span(name.line, name.offset);
        Ok(Expr::Named(name.text, Box::new(value), span))
    }

    fn block(&mut self) -> Result<Vec<Stmt>> {
        self.nested(Parser::block_at)
    }

    fn block_at(&mut self) -> Result<Vec<Stmt>> {
        let block = self.checkpoint();
        self.expect("{")?;
        let mut body = Vec::new();
        while !self.at("}") {
            if self.at(";") {
                self.advance();
            } else if self.peek(0).kind == Kind::Eof {
                if self.recover {
                    // Source being edited may not have closed it yet.
                    let e = self.error("expected '}'");
                    self.report(e);
                    self.wrap(block, SyntaxKind::Block);
                    return Ok(body);
                }
                return Err(self.error("expected '}'"));
            } else if self.recover {
                let (start, depth) = (self.pos, self.depth);
                let line = self.peek(0).line;
                let checkpoint = self.checkpoint();
                self.stranded.clear();
                match self.statement() {
                    Ok(stmt) => {
                        body.push(stmt);
                        if let Err(e) = self.separated() {
                            self.report(e);
                        }
                    }
                    Err(e) => {
                        self.report(e);
                        body.push(Stmt::Partial {
                            exprs: std::mem::take(&mut self.stranded),
                            assigns: self.assigns(start),
                            line,
                        });
                        self.depth = depth;
                        self.skip_statement(start);
                        self.wrap(checkpoint, SyntaxKind::Error);
                    }
                }
            } else {
                body.push(self.statement()?);
                self.separated()?;
            }
        }
        self.expect("}")?;
        self.wrap(block, SyntaxKind::Block);
        Ok(body)
    }

    /// After a statement: a line break or `;` before the next one, or the
    /// end of the block.
    fn separated(&self) -> Result<()> {
        let next = self.peek(0);
        if next.starts_line || next.kind == Kind::Eof || self.at("}") || self.at(";") {
            return Ok(());
        }
        Err(self.error("expected a new line or ; between statements"))
    }

    /// The variables the statement at token `start` assigns, from its first
    /// tokens: `x = ...`, `x: T = ...`, `x += ...` or `for a, b in ...`.
    fn assigns(&self, start: usize) -> Vec<String> {
        let token = |i: usize| self.tokens.get(start + i);
        let text = |i: usize| token(i).map_or("", |t| t.text.as_str());
        let is_name = |i: usize| token(i).is_some_and(|t| t.kind == Kind::Name);
        if is_name(0) && (matches!(text(1), "=" | ":") || COMPOUND.contains(&text(1))) {
            return vec![text(0).to_string()];
        }
        if text(0) == "for" && token(0).is_some_and(|t| t.kind == Kind::Keyword) {
            let mut names = Vec::new();
            let mut i = 1;
            while is_name(i) {
                names.push(text(i).to_string());
                if text(i + 1) != "," {
                    break;
                }
                i += 2;
            }
            return names;
        }
        Vec::new()
    }

    /// While recovering, keeps `error`, unless it's at what didn't lex, which
    /// the lexer reported.
    fn report(&mut self, error: CompileError) {
        // At an error token, or at the end after one, which an unclosed
        // backtick string runs to: the lexer said what's wrong.
        let at = self.peek(0).kind;
        let ends_in_error =
            self.tokens.len() > 1 && self.tokens[self.tokens.len() - 2].kind == Kind::Error;
        if at != Kind::Error && !(at == Kind::Eof && ends_in_error) {
            self.errors.push(error);
        }
    }

    /// Keeps `expr`, complete when `error` stopped its statement, for
    /// `Stmt::Partial`.
    fn strand(&mut self, expr: Expr, error: CompileError) -> CompileError {
        if self.recover {
            self.stranded.push(expr);
        }
        error
    }

    fn statement(&mut self) -> Result<Stmt> {
        let checkpoint = self.checkpoint();
        let (stmt, kind) = self.statement_at()?;
        self.wrap(checkpoint, kind);
        Ok(stmt)
    }

    /// A statement, and the kind of node it goes in. Blocks nest through
    /// here, so its cases are apart from it, keeping its stack frame small.
    fn statement_at(&mut self) -> Result<(Stmt, SyntaxKind)> {
        let token = self.peek(0);
        let line = token.line;
        if token.kind == Kind::Keyword {
            match token.text.as_str() {
                "if" => return Ok((self.if_statement()?, SyntaxKind::IfStmt)),
                "while" => return self.while_statement(),
                "for" => return self.for_statement(),
                "try" => return Ok((self.try_statement()?, SyntaxKind::TryStmt)),
                "break" => {
                    self.advance();
                    return Ok((Stmt::Break(line), SyntaxKind::BreakStmt));
                }
                "continue" => {
                    self.advance();
                    return Ok((Stmt::Continue(line), SyntaxKind::ContinueStmt));
                }
                "throw" | "return" => return self.jump(),
                _ => {}
            }
        }
        if token.kind == Kind::Name
            && self.peek(1).kind == Kind::Op
            && (matches!(self.peek(1).text.as_str(), "=" | ":")
                || COMPOUND.contains(&self.peek(1).text.as_str()))
        {
            return self.assignment();
        }
        self.expression_statement()
    }

    #[inline(never)]
    fn while_statement(&mut self) -> Result<(Stmt, SyntaxKind)> {
        let line = self.advance().line;
        let cond = self.expr(0)?;
        let body = self.block()?;
        Ok((Stmt::While { cond, body, line }, SyntaxKind::WhileStmt))
    }

    #[inline(never)]
    fn for_statement(&mut self) -> Result<(Stmt, SyntaxKind)> {
        let line = self.advance().line;
        let first = self.name()?;
        let (mut item, mut item_at) = (first.text.clone(), first.span());
        let mut index = None;
        let mut index_at = None;
        if self.at(",") {
            self.advance();
            (index, index_at) = (Some(item), Some(item_at));
            let second = self.name()?;
            (item, item_at) = (second.text.clone(), second.span());
        }
        self.expect("in")?;
        let list = self.expr(0)?;
        let body = self.block()?;
        let stmt = Stmt::For {
            index,
            item,
            index_at,
            item_at,
            list,
            body,
            line,
        };
        Ok((stmt, SyntaxKind::ForStmt))
    }

    /// `throw VALUE`, or `return [VALUE]`.
    #[inline(never)]
    fn jump(&mut self) -> Result<(Stmt, SyntaxKind)> {
        let token = self.advance();
        let line = token.line;
        if token.text == "throw" {
            let value = self.expr(0)?;
            return Ok((Stmt::Throw { value, line }, SyntaxKind::ThrowStmt));
        }
        let ends = self.at("}") || self.at(";") || self.peek(0).starts_line;
        let value = if ends { None } else { Some(self.expr(0)?) };
        Ok((Stmt::Return { value, line }, SyntaxKind::ReturnStmt))
    }

    /// A name a variable is bound to, noted in `bindings`.
    fn bound(&mut self) -> Result<String> {
        let name = self.name()?;
        self.bindings.push((name.text.clone(), name.span()));
        Ok(name.text)
    }

    /// `NAME = VALUE`, `NAME: TYPE = VALUE` or `NAME += VALUE` and the like.
    #[inline(never)]
    fn assignment(&mut self) -> Result<(Stmt, SyntaxKind)> {
        let name = self.advance();
        self.bindings.push((name.text.clone(), name.span()));
        let op = self.advance();
        let line = name.line;
        let mut annotation = None;
        let value = if let Some(op) = compound(&op.text) {
            // `x += e` is `x = x + e`.
            let target = Expr::Name(name.text.clone(), self.span(line, name.offset));
            let right = self.expr(0)?;
            let span = self.span(line, name.offset);
            Expr::Binary(op, Box::new(target), Box::new(right), span)
        } else {
            if op.text == ":" {
                annotation = Some(self.ty()?);
                self.expect("=")?;
            }
            self.expr(0)?
        };
        let stmt = Stmt::Assign {
            name: name.text,
            value,
            line,
            annotation,
        };
        Ok((stmt, SyntaxKind::AssignStmt))
    }

    /// A call run for its effect, or an assignment to an index or field.
    #[inline(never)]
    fn expression_statement(&mut self) -> Result<(Stmt, SyntaxKind)> {
        let line = self.peek(0).line;
        let expr = self.expr(0)?;
        let op = compound(&self.peek(0).text);
        if self.at("=") || op.is_some() {
            self.advance();
            let value = match self.expr(0) {
                Ok(value) => value,
                Err(e) => return Err(self.strand(expr, e)),
            };
            let stmt = match expr {
                Expr::Index(object, key, _) => Stmt::SetIndex {
                    object: *object,
                    key: *key,
                    op,
                    value,
                    line,
                },
                Expr::Field(object, field, _) => Stmt::SetField {
                    object: *object,
                    field,
                    op,
                    value,
                    line,
                },
                _ => {
                    let span = Span {
                        line,
                        ..expr.span()
                    };
                    return Err(error(span, "cannot assign to this expression"));
                }
            };
            return Ok((stmt, SyntaxKind::SetStmt));
        }
        if !matches!(expr, Expr::Call(..) | Expr::Method(..)) {
            return Err(error(
                Span {
                    line,
                    ..expr.span()
                },
                "expected a statement",
            ));
        }
        Ok((Stmt::Expr(expr, line), SyntaxKind::ExprStmt))
    }

    /// `try {} catch KIND {} catch NAME {} catch {} finally {}`
    fn try_statement(&mut self) -> Result<Stmt> {
        let line = self.expect("try")?.line;
        let body = self.block()?;
        let mut catches = Vec::new();
        while self.at("catch") {
            let checkpoint = self.checkpoint();
            let catch_line = self.advance().line;
            let (mut kind, mut name, mut name_at) = (None, None, None);
            if self.peek(0).kind == Kind::Name {
                let token = self.advance();
                if matches!(token.text.as_str(), "LimitExceeded" | "Deadlock") {
                    return Err(error(
                        token.span(),
                        format!("{} cannot be caught", token.text),
                    ));
                }
                if crate::value::ErrorKind::from_name(&token.text).is_some() {
                    kind = Some(token.text);
                } else {
                    name_at = Some(token.span());
                    name = Some(token.text);
                }
            }
            let body = self.block()?;
            self.wrap(checkpoint, SyntaxKind::Catch);
            catches.push(Catch {
                kind,
                name,
                name_at,
                body,
                line: catch_line,
            });
        }
        let mut finally = None;
        if self.at("finally") {
            let checkpoint = self.checkpoint();
            self.advance();
            finally = Some(self.block()?);
            self.wrap(checkpoint, SyntaxKind::Finally);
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
        self.nested(Parser::if_at)
    }

    fn if_at(&mut self) -> Result<Stmt> {
        let line = self.expect("if")?.line;
        let cond = self.expr(0)?;
        let then = self.block()?;
        let mut otherwise = Vec::new();
        if self.at("else") {
            self.advance();
            otherwise = if self.at("if") {
                let checkpoint = self.checkpoint();
                let nested = self.if_statement()?;
                self.wrap(checkpoint, SyntaxKind::IfStmt);
                vec![nested]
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
        let start = self.peek(0).offset;
        let checkpoint = self.checkpoint();
        let left = self.expr(level + 1)?;
        self.operators(level, start, checkpoint, left)
    }

    /// The operators of `level` that follow `left`, and their operands.
    /// Apart from `expr`, which every expression recurses through, to keep
    /// its stack frame small.
    #[inline(never)]
    fn operators(
        &mut self,
        level: usize,
        start: usize,
        checkpoint: Checkpoint,
        mut left: Expr,
    ) -> Result<Expr> {
        // Each operator nests the expression so far one level deeper.
        let mut chained = 0;
        loop {
            let token = self.peek(0);
            if token.kind != Kind::Op
                || !BINARY[level].contains(&token.text.as_str())
                || token.starts_line
            {
                self.depth -= chained;
                return Ok(left);
            }
            let token = self.advance();
            self.deeper()?;
            chained += 1;
            let right = match self.expr(level + 1) {
                Ok(right) => right,
                Err(e) => return Err(self.strand(left, e)),
            };
            self.wrap(checkpoint, SyntaxKind::BinaryExpr);
            let span = self.span(token.line, start);
            left = Expr::Binary(token.text, Box::new(left), Box::new(right), span);
        }
    }

    fn unary(&mut self) -> Result<Expr> {
        self.nested(Parser::unary_at)
    }

    fn unary_at(&mut self) -> Result<Expr> {
        let start = self.peek(0).offset;
        let checkpoint = self.checkpoint();
        if self.at("-") || self.at("!") || self.at("~") {
            let token = self.advance();
            let operand = self.unary()?;
            self.wrap(checkpoint, SyntaxKind::UnaryExpr);
            let span = self.span(token.line, start);
            return Ok(Expr::Unary(token.text, Box::new(operand), span));
        }
        let mut expr = self.primary()?;
        // Each field, index or method call nests the expression one level deeper.
        let mut chained = 0;
        loop {
            if !self.continues(".") && !self.continues("[") {
                self.depth -= chained;
                return Ok(expr);
            }
            if let Err(e) = self.deeper() {
                return Err(self.strand(expr, e));
            }
            chained += 1;
            // On an error, `expr` is still what was parsed before it.
            if let Err(e) = self.postfix(start, checkpoint, &mut expr) {
                return Err(self.strand(expr, e));
            }
        }
    }

    /// Extends `expr` by the field, method call or index that follows it.
    /// It's changed only once all of that parses.
    #[inline(never)]
    fn postfix(&mut self, start: usize, checkpoint: Checkpoint, expr: &mut Expr) -> Result<()> {
        let placeholder = || Expr::Nil(Span::default());
        if self.continues("[") {
            let line = self.advance().line;
            let key = self.expr(0)?;
            self.expect("]")?;
            self.wrap(checkpoint, SyntaxKind::IndexExpr);
            let span = self.span(line, start);
            let object = std::mem::replace(expr, placeholder());
            *expr = Expr::Index(Box::new(object), Box::new(key), span);
            return Ok(());
        }
        self.advance();
        if self.recover && self.peek(0).starts_line {
            // Mid-edit, `account.` ends its line; the next line's first
            // name isn't its field.
            return Err(self.error("expected a name"));
        }
        let name = self.name()?;
        if self.continues("(") {
            let args = self.args()?;
            self.wrap(checkpoint, SyntaxKind::MethodCallExpr);
            let span = self.span(name.line, start);
            let object = std::mem::replace(expr, placeholder());
            *expr = Expr::Method(Box::new(object), name.text, args, span);
        } else {
            self.wrap(checkpoint, SyntaxKind::FieldExpr);
            let span = self.span(name.line, start);
            let object = std::mem::replace(expr, placeholder());
            *expr = Expr::Field(Box::new(object), name.text, span);
        }
        Ok(())
    }

    /// Whether the tokens after a name are `[NAME](`, as in
    /// `query[Router](sql)`, with the name between the brackets passing
    /// `record`.
    fn generic(&self, record: impl Fn(&str) -> bool) -> bool {
        self.continues_after("[")
            && self.peek(2).kind == Kind::Name
            && record(&self.peek(2).text)
            && self.peek(3).text == "]"
            && self.peek(4).text == "("
    }

    fn primary(&mut self) -> Result<Expr> {
        let checkpoint = self.checkpoint();
        let token = self.peek(0);
        let (expr, kind) = match (token.kind, token.text.as_str()) {
            (Kind::Int | Kind::Float | Kind::Str, _)
            | (Kind::Keyword, "true" | "false" | "nil") => (self.literal()?, SyntaxKind::Literal),
            (Kind::Name, _) => self.named()?,
            (Kind::Op, "(") => {
                self.advance();
                let expr = self.expr(0)?;
                self.expect(")")?;
                (expr, SyntaxKind::ParenExpr)
            }
            (Kind::Op, "[" | "{") => self.collection()?,
            _ => return Err(self.error("expected an expression")),
        };
        self.wrap(checkpoint, kind);
        Ok(expr)
    }

    // `primary` recurses through nested expressions, so its cases are apart
    // from it, keeping its stack frame small.

    #[inline(never)]
    fn literal(&mut self) -> Result<Expr> {
        let token = self.advance();
        let (line, text) = (token.line, token.text.as_str());
        let span = self.span(line, token.offset);
        Ok(match token.kind {
            Kind::Int => Expr::Int(int(text).map_err(|e| error(span, e))?, span),
            Kind::Float => Expr::Float(
                text.parse().map_err(|_| error(span, "invalid float"))?,
                span,
            ),
            Kind::Str => self.string(&token, span)?,
            _ if text == "nil" => Expr::Nil(span),
            _ => Expr::Bool(text == "true", span),
        })
    }

    /// A string: its text, joined with the code interpolated in it, as
    /// `"a ${b} c"` is `"a " + str(b) + " c"`.
    fn string(&mut self, token: &Token, span: Span) -> Result<Expr> {
        let text = &token.text[1..token.text.len() - 1];
        // Ranges in `text`.
        let code: Vec<(usize, usize)> = interpolations(&token.text)
            .into_iter()
            .map(|(start, end)| (start - 1, end - 1))
            .collect();
        let mut pieces: Vec<&str> = Vec::new();
        let mut from = 0;
        for &(start, end) in &code {
            pieces.push(&text[from..start - 2]);
            from = end + 1;
        }
        pieces.push(&text[from..]);
        let pieces: Vec<String> = if token.text.starts_with('`') {
            dedent_pieces(&pieces)
        } else {
            pieces
                .iter()
                .map(|piece| unescape(piece, token.line).map_err(|e| e.at(span)))
                .collect::<Result<_>>()?
        };
        let mut parts: Vec<Expr> = Vec::new();
        for (k, piece) in pieces.into_iter().enumerate() {
            if !piece.is_empty() || code.is_empty() {
                parts.push(Expr::Str(piece, span));
            }
            if let Some(&(start, end)) = code.get(k) {
                let base = token.offset + 1;
                let line = token.line + text[..start].matches('\n').count();
                let value = self.interpolated(&text[start..end], base + start, line)?;
                let at = Span {
                    line,
                    start: base + start - 2,
                    end: base + end + 1,
                };
                parts.push(Expr::Call("str".into(), vec![value], at));
            }
        }
        Ok(parts
            .into_iter()
            .reduce(|a, b| Expr::Binary("+".into(), Box::new(a), Box::new(b), span))
            .expect("a string has a part"))
    }

    /// The expression `code` is, interpolated in a string at byte `offset`
    /// and line `line`.
    fn interpolated(&mut self, code: &str, offset: usize, line: usize) -> Result<Expr> {
        let lexed = lex_at(code, offset, line);
        if let Some(e) = lexed.errors.first() {
            return Err(e.clone());
        }
        let mut builder = GreenNodeBuilder::new();
        builder.start_node(SyntaxKind::SourceFile.into());
        let mut parser = Parser {
            depth: self.depth + 1,
            tokens: lexed.tokens,
            pos: 0,
            records: self.records.clone(),
            instances: Vec::new(),
            recover: false,
            stranded: Vec::new(),
            raw: lexed.raw,
            emitted: 0,
            builder,
            last_end: offset,
            bindings: Vec::new(),
            errors: Vec::new(),
        };
        if parser.depth > MAX_NESTING {
            return Err(error(line, "strings nest too deeply"));
        }
        let expr = parser.expr(0)?;
        let after = parser.peek(0);
        if after.kind != Kind::Eof {
            let message = format!("expected '}}', found '{}'", after.text);
            return Err(error(after.span(), message));
        }
        self.instances.append(&mut parser.instances);
        Ok(expr)
    }

    /// What starts with a name: a variable, a call, a record literal or a
    /// generic call like `query[Router](sql)`.
    #[inline(never)]
    fn named(&mut self) -> Result<(Expr, SyntaxKind)> {
        let token = self.peek(0).clone();
        let (line, start, name) = (token.line, token.offset, token.text);
        if self.records.contains_key(&name) && self.continues_after("{") {
            self.advance();
            let fields = self.entries("}", |p| {
                let checkpoint = p.checkpoint();
                let field = p.name()?.text;
                p.expect(":")?;
                let value = p.expr(0)?;
                p.wrap(checkpoint, SyntaxKind::RecordExprField);
                Ok((field, value))
            })?;
            let span = self.span(line, start);
            return Ok((Expr::Record(name, fields, span), SyntaxKind::RecordExpr));
        }
        if self.generic(|r| self.records.contains_key(r)) {
            // `query[Router](sql)` calls the host's generic query with
            // Router: it becomes `query.Router("Router", sql)`.
            self.advance();
            self.advance();
            let record = self.advance();
            self.advance();
            let record_span = Span {
                line,
                start: record.offset,
                end: record.end,
            };
            let mut args = vec![Expr::Str(record.text.clone(), record_span)];
            args.extend(self.args()?);
            self.instances
                .push((name.clone(), record.text.clone(), line));
            let call = format!("{name}.{}", record.text);
            return Ok((
                Expr::Call(call, args, self.span(line, start)),
                SyntaxKind::CallExpr,
            ));
        }
        if self.generic(|r| r.starts_with(|c: char| c.is_ascii_uppercase())) {
            let record = &self.peek(2).text;
            return Err(error(
                self.peek(2).span(),
                format!("{name}[{record}]: unknown record {record}"),
            ));
        }
        self.advance();
        if self.continues("(") {
            let args = self.args()?;
            let span = self.span(line, start);
            return Ok((Expr::Call(name, args, span), SyntaxKind::CallExpr));
        }
        let span = self.span(line, start);
        Ok((Expr::Name(name, span), SyntaxKind::NameRef))
    }

    /// A list literal, `[ITEM, ...]`, or a map literal, `{KEY: VALUE, ...}`.
    #[inline(never)]
    fn collection(&mut self) -> Result<(Expr, SyntaxKind)> {
        let token = self.peek(0);
        let (line, start, list) = (token.line, token.offset, token.text == "[");
        if list {
            let items = self.entries("]", |p| p.expr(0))?;
            let span = self.span(line, start);
            return Ok((Expr::List(items, span), SyntaxKind::ListExpr));
        }
        let entries = self.entries("}", |p| {
            let checkpoint = p.checkpoint();
            let key = p.expr(0)?;
            p.expect(":")?;
            let value = p.expr(0)?;
            p.wrap(checkpoint, SyntaxKind::MapEntry);
            Ok((key, value))
        })?;
        let span = self.span(line, start);
        Ok((Expr::Map(entries, span), SyntaxKind::MapExpr))
    }

    /// Comma-separated entries between the opening bracket, the next token,
    /// and `close`; a trailing comma is allowed, and entries may span lines.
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

/// `dedent` for a string in pieces, with code between them.
fn dedent_pieces(pieces: &[&str]) -> Vec<String> {
    if pieces.len() == 1 {
        return vec![dedent(pieces[0])];
    }
    // The code stands in as a character none of the pieces has.
    let stand_in = ('\u{e000}'..='\u{f8ff}')
        .find(|&c| pieces.iter().all(|p| !p.contains(c)))
        .unwrap_or('\u{f8ff}');
    dedent(&pieces.join(&stand_in.to_string()))
        .split(stand_in)
        .map(str::to_string)
        .collect()
}

/// A backtick string's value: its text as written, less a first line and a
/// last line with nothing but spaces (the lines its backticks are on), and
/// less the indentation its other lines have in common. A blank line counts
/// as empty. One on a single line is as written.
fn dedent(text: &str) -> String {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if lines.len() == 1 {
        return text.to_string();
    }
    if lines[0].trim().is_empty() {
        lines.remove(0);
    }
    if lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }
    let indent = |l: &str| l.len() - l.trim_start_matches([' ', '\t']).len();
    let mut common: Option<&str> = None;
    for l in lines.iter().filter(|l| !l.trim().is_empty()) {
        let mine = &l[..indent(l)];
        common = Some(match common {
            None => mine,
            Some(c) => {
                let same = c
                    .bytes()
                    .zip(mine.bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                &c[..same]
            }
        });
    }
    let common = common.unwrap_or("").len();
    lines
        .iter()
        .map(|l| {
            if l.trim().is_empty() {
                ""
            } else {
                &l[common..]
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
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
            Some(c @ ('"' | '\\' | '$')) => c,
            Some(c) => return Err(error(line, format!("invalid escape \\{c}"))),
            None => return Err(error(line, "invalid escape")),
        });
    }
    Ok(out)
}

/// Whether `expr` can be a parameter's default.
pub fn is_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Nil(_) | Expr::Bool(..) | Expr::Int(..) | Expr::Float(..) | Expr::Str(..) => true,
        Expr::Unary(op, operand, _) => {
            op == "-" && matches!(**operand, Expr::Int(..) | Expr::Float(..))
        }
        Expr::List(items, _) => items.is_empty(),
        Expr::Map(entries, _) => entries.is_empty(),
        _ => false,
    }
}
