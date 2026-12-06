//! The formatter: Torva source in its standard layout, from the lossless
//! tree.
//!
//! Newlines end statements, so it keeps each line break the source has, and
//! adds only those between top-level items and before the `}` of a block
//! whose `{` ends a line; it collapses blank lines to one.
//! It sets the spacing between tokens on a line, and indents four spaces for
//! each bracket left open at the end of a line, one more for a line that
//! continues an expression.

use super::cst::{SyntaxKind, SyntaxToken};
use super::syntax::COMPOUND;
use super::{Result, syntax_tree};

/// `source` in the standard layout; an error if it doesn't lex or parse.
pub fn format(source: &str) -> Result<String> {
    let (tree, errors) = syntax_tree(source);
    if let Some(error) = errors.into_iter().next() {
        return Err(error);
    }
    let mut out = String::new();
    // The open brackets, and whether each indents the lines after it.
    let mut open: Vec<bool> = Vec::new();
    let mut opened_on_line: usize = 0;
    let mut newlines = 0;
    let mut previous: Option<SyntaxToken> = None;
    for token in tree
        .descendants_with_tokens()
        .filter_map(|e| e.into_token())
    {
        if token.kind() == SyntaxKind::Whitespace {
            newlines += token.text().matches('\n').count();
            continue;
        }
        let text = token.text();
        let closes = is_op(&token, &[")", "]", "}"]);
        if closes {
            let Some(indented) = open.pop() else {
                unreachable!("the parser balances brackets");
            };
            // A block's `}` goes on a line of its own when its `{` ended one.
            let block = token
                .parent()
                .is_some_and(|p| p.kind() == SyntaxKind::Block);
            if block && indented && previous.is_some() {
                newlines = newlines.max(1);
            }
        }
        if let Some(previous) = &previous {
            let comment_before = previous.kind() == SyntaxKind::Comment;
            if newlines > 0 || comment_before {
                let mut lines = newlines.clamp(1, 2);
                if (starts_item(&token) || leads_item(&token)) && !comment_before {
                    lines = 2;
                }
                if closes || is_op(previous, &["{", "(", "["]) {
                    lines = 1;
                }
                // The innermost bracket opened on the line ending indents
                // the lines after it.
                if opened_on_line > 0
                    && let Some(last) = open.last_mut()
                {
                    *last = true;
                }
                opened_on_line = 0;
                for _ in 0..lines {
                    out.push('\n');
                }
                let continues = usize::from(continues_expression(previous) && !closes);
                let indent = open.iter().filter(|&&i| i).count() + continues;
                out.push_str(&"    ".repeat(indent));
            } else if spaced(previous, &token) {
                out.push(' ');
            }
        }
        if token.kind() == SyntaxKind::Comment {
            out.push_str(text.trim_end());
        } else {
            out.push_str(text);
        }
        if is_op(&token, &["{", "(", "["]) {
            open.push(false);
            opened_on_line += 1;
        } else if closes {
            opened_on_line = opened_on_line.saturating_sub(1);
        }
        newlines = 0;
        previous = Some(token);
    }
    if !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}

fn is_op(token: &SyntaxToken, texts: &[&str]) -> bool {
    token.kind() == SyntaxKind::Op && texts.contains(&token.text())
}

/// Whether `token` starts a top-level function or record.
fn starts_item(token: &SyntaxToken) -> bool {
    token.parent().is_some_and(|node| {
        matches!(node.kind(), SyntaxKind::Fn | SyntaxKind::Record)
            && node
                .parent()
                .is_some_and(|p| p.kind() == SyntaxKind::SourceFile)
            && node.first_token().as_ref() == Some(token)
    })
}

/// Whether `token` is a comment, among comments that come right before a
/// top-level function or record.
fn leads_item(token: &SyntaxToken) -> bool {
    let mut next = Some(token.clone());
    while let Some(token) = next {
        match token.kind() {
            SyntaxKind::Comment => {}
            // Whitespace with a blank line separates the comment from it.
            SyntaxKind::Whitespace if token.text().matches('\n').count() < 2 => {}
            _ => return starts_item(&token),
        }
        next = token.next_token();
    }
    false
}

/// Whether a line ending with `token` continues onto the next: it ends
/// with a binary operator or an assignment's `=`.
fn continues_expression(token: &SyntaxToken) -> bool {
    let Some(parent) = token.parent() else {
        return false;
    };
    token.kind() == SyntaxKind::Op
        && match parent.kind() {
            SyntaxKind::BinaryExpr => true,
            SyntaxKind::AssignStmt | SyntaxKind::SetStmt | SyntaxKind::Param => {
                token.text() == "=" || COMPOUND.contains(&token.text())
            }
            _ => false,
        }
}

/// Whether a space goes between `a` and `b` on one line.
fn spaced(a: &SyntaxToken, b: &SyntaxToken) -> bool {
    if b.kind() == SyntaxKind::Comment {
        return true;
    }
    let (x, y) = (a.text(), b.text());
    // `-x` and `!x`.
    if a.kind() == SyntaxKind::Op
        && a.parent().is_some_and(|p| {
            p.kind() == SyntaxKind::UnaryExpr && p.first_token().as_ref() == Some(a)
        })
    {
        return false;
    }
    let op = |t: &SyntaxToken, texts: &[&str]| is_op(t, texts);
    if op(b, &[",", ")", "]", ".", ":", "?", ";"]) || op(a, &["(", "[", "."]) {
        return false;
    }
    if op(a, &["{"]) {
        return y != "}";
    }
    if op(b, &["}", "{"]) {
        return x != "{";
    }
    // A call, `f(x)`, or index or type argument, `xs[0]` and `list[int]`:
    // after a name or a closing bracket. A keyword is spaced: `return (x)`.
    if op(b, &["(", "["]) {
        return !(a.kind() == SyntaxKind::Ident || op(a, &[")", "]"]));
    }
    true
}
