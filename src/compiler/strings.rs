//! String literals passed to functions, for hosts that give such strings a
//! language of their own: the query in `query[Account]("SELECT name FROM
//! Account")`, say. It works from tokens, so it finds strings in source that
//! doesn't parse, as source being edited often doesn't.

use std::collections::HashMap;

use super::syntax::{Kind, Token, interpolations, lex};
use crate::program::Type;

/// A string literal passed to a function as a whole argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringArg {
    /// The function: `query` for `query[Account]("...")`. For a host function
    /// it's the host's name: `db.query` for `find` in
    /// `from db import query as find`.
    pub function: String,
    /// The record a generic call names: `Account` for `query[Account]("...")`.
    pub record: Option<String>,
    /// Which argument it is, from 0, after the record a generic call names.
    pub index: usize,
    /// What's between its quotes or backticks, as written: escapes aren't
    /// undone, nor a backtick string's indentation taken off. A string that
    /// isn't closed yet runs to the end of its line, or for a backtick
    /// string, of the source.
    pub text: String,
    /// The byte offset of `text` in the source.
    pub start: usize,
    /// The arguments the call gives by name, in order: `id` for
    /// `query[Account]("... :id", id: 1)`.
    pub named: Vec<NamedArg>,
}

/// An argument given by name in the call a string argument is passed to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedArg {
    pub name: String,
    /// The byte offset of its value in the source.
    pub at: usize,
    /// Its value's type, once the source is analyzed, if it has one.
    pub ty: Option<String>,
}

impl StringArg {
    /// Its named arguments' types, from an analysis's `types`: each value's
    /// is that of the outermost expression starting where it does.
    pub fn type_named(&mut self, types: &HashMap<(usize, usize), Type>) {
        for named in &mut self.named {
            named.ty = types
                .iter()
                .filter(|((start, _), _)| *start == named.at)
                .max_by_key(|((_, end), _)| *end)
                .map(|(_, t)| t.to_string());
        }
    }
}

/// Gives what can go at a byte offset into a string argument's text, for
/// `complete`; None if nothing can.
pub type Strings<'a> = dyn FnMut(&StringArg, usize) -> Option<Vec<super::Member>> + 'a;

/// Every string literal in `source` passed as a whole argument to a call of
/// a named function, as `f("...")` or `f[Record]("...")`, in order.
pub fn string_args(source: &str) -> Vec<StringArg> {
    let tokens = lex(source).tokens;
    let hosts = host_names(&tokens);
    (0..tokens.len())
        .filter_map(|i| string_arg(&tokens, i, &hosts))
        .collect()
}

/// The host's name for each host function `tokens` import, by the name the
/// program knows it by.
fn host_names(tokens: &[Token]) -> HashMap<String, String> {
    let mut names = HashMap::new();
    for (i, token) in tokens.iter().enumerate() {
        if token.kind != Kind::Keyword || token.text != "from" || !token.starts_line {
            continue;
        }
        let Some(library) = tokens.get(i + 1).filter(|t| t.kind == Kind::Name) else {
            continue;
        };
        if library.text == "torva" {
            continue;
        }
        let mut depth = 0;
        let mut name = None;
        for pair in tokens[i + 1..].windows(2) {
            let (previous, token) = (&pair[0], &pair[1]);
            if token.kind == Kind::Eof || (token.starts_line && previous.text != ",") {
                break;
            }
            match token.text.as_str() {
                "(" | "[" => depth += 1,
                ")" | "]" => depth -= 1,
                _ => {}
            }
            if depth != 0 || token.kind != Kind::Name {
                continue;
            }
            match previous.text.as_str() {
                "import" | "," => {
                    let host = if library.text == "host" {
                        token.text.clone()
                    } else {
                        format!("{}.{}", library.text, token.text)
                    };
                    names.insert(token.text.clone(), host);
                    name = Some(&token.text);
                }
                // Renamed, it's known only by its new name.
                "as" => {
                    if let Some(host) = name.take().and_then(|name| names.remove(name)) {
                        names.insert(token.text.clone(), host);
                    }
                }
                _ => {}
            }
        }
    }
    names
}

/// The string argument byte `at` is inside, if any: past its opening quote,
/// and before its closing one.
pub(super) fn string_arg_at(tokens: &[Token], at: usize) -> Option<StringArg> {
    let i = tokens.iter().position(|token| {
        let inside = match token.kind {
            Kind::Str => at < token.end,
            // Not closed yet: to the end of its line.
            Kind::Error => at <= token.end,
            _ => false,
        };
        token.offset < at && inside
    })?;
    string_arg(tokens, i, &host_names(tokens))
}

/// The string argument `tokens[i]` is, if it is one.
fn string_arg(tokens: &[Token], i: usize, hosts: &HashMap<String, String>) -> Option<StringArg> {
    let token = &tokens[i];
    let closed = token.kind == Kind::Str;
    if !closed && !(token.kind == Kind::Error && token.text.starts_with(['"', '`'])) {
        return None;
    }
    // Code interpolated in it makes it no longer a string to give a language.
    if !interpolations(&token.text).is_empty() {
        return None;
    }
    let op = |t: &Token, text: &str| t.kind == Kind::Op && t.text == text;
    // A closed literal must also end the argument, rather than be the
    // first operand of a larger expression.
    if closed
        && !tokens
            .get(i + 1)
            .is_none_or(|next| next.kind == Kind::Eof || op(next, ",") || op(next, ")"))
    {
        return None;
    }
    // A whole argument comes right after `(` or `,`.
    let previous = &tokens[i.checked_sub(1)?];
    if !op(previous, "(") && !op(previous, ",") {
        return None;
    }
    // Back to the call's `(`, counting the arguments before this one.
    let (mut index, mut depth, mut j) = (0, 0usize, i);
    loop {
        j = j.checked_sub(1)?;
        let t = &tokens[j];
        if t.kind != Kind::Op {
            continue;
        }
        match t.text.as_str() {
            ")" | "]" | "}" => depth += 1,
            "(" | "[" | "{" if depth > 0 => depth -= 1,
            "(" => break,
            // In a list, map or record literal, or a block.
            "[" | "{" => return None,
            "," if depth == 0 => index += 1,
            _ => {}
        }
    }
    // Before the `(`: `name`, or `name[Record]`.
    let at = |k: usize| j.checked_sub(k).map(|x| (x, &tokens[x]));
    let (name_at, name, record) = match at(1)? {
        (x, t) if t.kind == Kind::Name => (x, t, None),
        (_, t) if op(t, "]") => {
            let (_, record) = at(2)?;
            let (_, open) = at(3)?;
            let (x, name) = at(4)?;
            if record.kind != Kind::Name || !op(open, "[") || name.kind != Kind::Name {
                return None;
            }
            (x, name, Some(record.text.clone()))
        }
        _ => return None,
    };
    // A method, `x.f(...)`, isn't a function.
    if name_at > 0 && op(&tokens[name_at - 1], ".") {
        return None;
    }
    let end = if closed {
        token.text.len() - 1
    } else {
        token.text.len()
    };
    Some(StringArg {
        function: hosts.get(&name.text).unwrap_or(&name.text).clone(),
        record,
        index,
        text: token.text[1..end].to_string(),
        start: token.offset + 1,
        named: named_args(&tokens[j + 1..]),
    })
}

/// The names of the arguments given by name in `tokens`, those after a
/// call's `(`: up to the `)` that closes it, or if none does yet, the end of
/// its block.
fn named_args(tokens: &[Token]) -> Vec<NamedArg> {
    let mut named = Vec::new();
    let mut depth = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        if token.kind != Kind::Op {
            continue;
        }
        match token.text.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" if depth == 0 => break,
            ")" | "]" | "}" => depth -= 1,
            ":" if depth == 0 && i > 0 && tokens[i - 1].kind == Kind::Name => {
                named.push(NamedArg {
                    name: tokens[i - 1].text.clone(),
                    at: tokens.get(i + 1).map_or(token.end, |t| t.offset),
                    ty: None,
                });
            }
            _ => {}
        }
    }
    named
}
