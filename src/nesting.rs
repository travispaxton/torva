//! Bounds how deeply a program nests, from its tokens. The parser and the
//! compiler are recursive, so one nested without limit would overflow the
//! host's stack, which can't be caught.

use std::collections::HashSet;

use ruff_python_ast::token::TokenKind as T;
use ruff_python_parser::{Mode, lexer::lex};
use ruff_text_size::TextRange;

/// How deeply an expression, or a type, may nest.
pub(crate) const DEPTH: usize = 200;
/// How many distinct code indentations to allow during parser recovery.
const INDENTS: usize = 100;

/// Gives what's wrong and where, if the program may nest too deeply. Each
/// bracket, operator and keyword in a statement counts as a level until the next
/// comma beside it. That's often more levels than there are, but it doesn't
/// depend on how the parser reads code that's wrong.
pub(crate) fn check(source: &str) -> Result<(), (String, TextRange)> {
    let mut lexer = lex(source, Mode::Module);
    let mut indents = HashSet::new();
    let mut next_line = 0;
    // each open bracket, and the depth outside it
    let mut open: Vec<(T, usize)> = Vec::new();
    let mut depth = 0;
    // these take commas of their own, and programs can't use them, so they're
    // counted to the end
    let mut unsupported = 0;
    loop {
        let token = lexer.next_token();
        match token {
            T::EndOfFile => return Ok(()),
            T::Newline if open.is_empty() => {
                depth = 0;
                continue;
            }
            T::Comment | T::Newline | T::NonLogicalNewline | T::Indent | T::Dedent => continue,
            T::FStringMiddle | T::TStringMiddle => continue,
            T::Comma => depth = open.last().map_or(0, |(_, outside)| *outside),
            T::Lambda | T::Yield => unsupported += 1,
            T::Lpar | T::Lsqb | T::Lbrace | T::FStringStart | T::TStringStart => {
                depth += 1;
                open.push((token, depth));
            }
            T::Rpar | T::Rsqb | T::Rbrace | T::FStringEnd | T::TStringEnd => {
                let opener = match token {
                    T::Rpar => T::Lpar,
                    T::Rsqb => T::Lsqb,
                    T::Rbrace => T::Lbrace,
                    T::FStringEnd => T::FStringStart,
                    _ => T::TStringStart,
                };
                if let Some((_, outside)) = open.pop_if(|(bracket, _)| *bracket == opener) {
                    depth = outside;
                }
                if matches!(token, T::FStringEnd | T::TStringEnd) {
                    continue;
                }
            }
            T::Identifier | T::Int | T::Float | T::Complex | T::String | T::Ellipsis => {}
            T::True | T::False | T::None | T::Colon => {}
            _ => depth += 1,
        }
        let at = lexer.current_range().start().to_usize();
        if at >= next_line {
            let start = source[..at].rfind(['\n', '\r']).map_or(0, |i| i + 1);
            next_line = at + source[at..].find(['\n', '\r']).unwrap_or(source.len() - at) + 1;
            let indent = &source[start..at];
            // A parser can re-read a continuation as a new statement on error.
            // Count those code lines too, skipping text inside strings and comments.
            if indent.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\x0c'))
                && indents.insert(indent)
                && indents.len() > INDENTS
            {
                let message = format!("the program has over {INDENTS} levels of indentation");
                let range =
                    TextRange::new(start.try_into().unwrap(), lexer.current_range().start());
                return Err((message, range));
            }
        }
        if depth + unsupported > DEPTH {
            let message = format!("this nests over {DEPTH} levels deep");
            return Err((message, lexer.current_range()));
        }
    }
}
