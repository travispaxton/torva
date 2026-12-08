//! Checks that optimizing changes no result: every program in the examples
//! and the tests, compiled with and without optimizations, must compile or
//! fail alike, and its functions, run on sample arguments, must return the
//! same values or throw the same kinds of error.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use super::compile_options;
use crate::program::{Library, Module, Type};
use crate::value::{ErrorKind, Value};
use crate::{HostModule, Limits, VirtualMachine};

/// Arguments tried for each function, at most.
const TRIES: usize = 6;

#[test]
fn optimizing_changes_no_result() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = Vec::new();
    for dir in ["examples", "tests"] {
        let mut paths: Vec<_> = std::fs::read_dir(root.join(dir))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        for path in paths {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            match path.extension().and_then(|e| e.to_str()) {
                Some("tv") => sources.push(text),
                Some("rs") => sources.extend(rust_strings(&text)),
                Some("py") => sources.extend(python_strings(&text)),
                _ => {}
            }
        }
    }
    sources.retain(|source| source.contains("fn "));
    // The tests import Torva's libraries from `std`, and the examples whole.
    let libraries: HashMap<String, Library> = Library::ALL
        .into_iter()
        .flat_map(|l| [(format!("std.{}", l.name()), l), (l.name().to_string(), l)])
        .collect();
    let std = Library::ALL
        .into_iter()
        .fold(HostModule::new(), |std, l| std.bind(l.name(), l));
    let vm = Library::ALL
        .into_iter()
        .fold(VirtualMachine::builder(), |vm, l| vm.bind(l.name(), l))
        .bind("std", std)
        .workers(2)
        .limits(Limits {
            fuel: Some(1_000_000),
            time: Some(Duration::from_secs(2)),
            ..Limits::default()
        })
        .build()
        .unwrap();
    let (mut compiled, mut compared) = (0, 0);
    for source in &sources {
        let build = |optimize| {
            compile_options(
                source,
                &HashMap::new(),
                &libraries,
                &HashMap::new(),
                &[],
                &mut |_, _| Ok(()),
                optimize,
            )
        };
        let (optimized, plain) = match (build(true), build(false)) {
            (Ok(optimized), Ok(plain)) => (optimized, plain),
            (Err(a), Err(b)) => {
                assert_eq!(a.to_string(), b.to_string(), "{source}");
                continue;
            }
            (a, b) => panic!(
                "compiles only {}:\n{source}\n{:?}",
                if a.is_ok() {
                    "optimized"
                } else {
                    "unoptimized"
                },
                a.err().or(b.err())
            ),
        };
        compiled += 1;
        for function in &plain.functions {
            for args in samples(&function.params) {
                let run = |module: &Module| {
                    vm.run(module, &function.name, args.clone())
                        .map(|call| call.wait())
                };
                let (a, b) = (run(&optimized), run(&plain));
                let limited = |result: &Result<Result<Value, crate::Exception>, String>| matches!(result, Ok(Err(e)) if e.value == Value::Error(ErrorKind::LimitExceeded));
                if limited(&a) || limited(&b) {
                    continue;
                }
                let outcome = |result: Result<Result<Value, crate::Exception>, String>| match result
                {
                    Ok(Ok(value)) => format!("{value:?}"),
                    Ok(Err(exception)) => format!("throws {:?}", exception.value),
                    Err(refused) => format!("refused: {refused}"),
                };
                assert_eq!(
                    outcome(a),
                    outcome(b),
                    "{}({args:?}) differs when optimized in:\n{source}",
                    function.name
                );
                compared += 1;
            }
        }
    }
    // Guards against finding nothing to compare.
    assert!(compiled >= 35, "only {compiled} programs compiled");
    assert!(compared >= 600, "only {compared} runs compared");
}

/// Up to `TRIES` argument lists for parameters of `params`, or none if a
/// parameter's type has no samples.
fn samples(params: &[Type]) -> Vec<Vec<Value>> {
    (0..TRIES)
        .map(|k| {
            params
                .iter()
                .enumerate()
                .map(|(i, t)| sample(t, k + i))
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

fn sample(t: &Type, k: usize) -> Option<Value> {
    let ints = [-3, 0, 1, 2, 7, 100];
    Some(match t {
        Type::Int => Value::Int(ints[k % ints.len()]),
        Type::Float => Value::Float([-1.5, 0.0, 0.5, 2.0, 10.25, 3.0][k % 6]),
        Type::Bool => Value::Bool(k.is_multiple_of(2)),
        Type::Str => Value::from(["", "a", "hello", "x y", "42", "torva"][k % 6]),
        Type::Nil => Value::Nil,
        Type::Optional(_) if k.is_multiple_of(3) => Value::Nil,
        Type::Optional(inner) => sample(inner, k)?,
        Type::List(item) => {
            let items = (0..k % 4)
                .map(|i| sample(item, k + i))
                .collect::<Option<_>>()?;
            Value::List(Arc::new(items))
        }
        _ => return None,
    })
}

/// The string literals in Rust source, raw or not, decoded.
fn rust_strings(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut found = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '/' if chars.get(i + 1) == Some(&'/') => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '\'' => {
                // A char literal or a lifetime: skip a quoted char only.
                if chars.get(i + 2) == Some(&'\'') {
                    i += 2;
                } else if chars.get(i + 1) == Some(&'\\') && chars.get(i + 3) == Some(&'\'') {
                    i += 3;
                }
            }
            'r' if matches!(chars.get(i + 1), Some('#' | '"'))
                && (i == 0 || !chars[i - 1].is_alphanumeric()) =>
            {
                let mut j = i + 1;
                while chars.get(j) == Some(&'#') {
                    j += 1;
                }
                if chars.get(j) != Some(&'"') {
                    i += 1;
                    continue;
                }
                let hashes = j - i - 1;
                let close: String = std::iter::once('"')
                    .chain("#".repeat(hashes).chars())
                    .collect();
                let rest: String = chars[j + 1..].iter().collect();
                let end = rest.find(&close).unwrap_or(rest.len());
                found.push(rest[..end].to_string());
                i = j + 1 + rest[..end].chars().count() + close.len();
                continue;
            }
            '"' => {
                let mut value = String::new();
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' {
                        i += 1;
                        match chars.get(i) {
                            Some('n') => value.push('\n'),
                            Some('t') => value.push('\t'),
                            Some('\n') => {
                                while chars.get(i + 1).is_some_and(|c| c.is_whitespace()) {
                                    i += 1;
                                }
                            }
                            Some(&c) => value.push(c),
                            None => {}
                        }
                    } else {
                        value.push(chars[i]);
                    }
                    i += 1;
                }
                found.push(value);
            }
            _ => {}
        }
        i += 1;
    }
    found
}

/// The triple-quoted strings in Python source, other than f-strings,
/// decoded.
fn python_strings(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("\"\"\"") {
        let prefixed = rest[..start].ends_with(['f', 'F']);
        let raw = rest[..start].ends_with(['r', 'R']);
        let after = &rest[start + 3..];
        let Some(end) = after.find("\"\"\"") else {
            break;
        };
        let body = &after[..end];
        if !prefixed {
            found.push(if raw {
                body.to_string()
            } else {
                body.replace("\\n", "\n")
                    .replace("\\\"", "\"")
                    .replace("\\\\", "\\")
            });
        }
        rest = &after[end + 3..];
    }
    found
}
