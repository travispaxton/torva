//! Makes the errors that a program catches cheap, as throwing one walks the
//! stack.
//!
//! One raised inside a `try` of the same function is a branch to its handlers.
//! A function that's called inside a `try`, or by such a function, returns its
//! errors instead: it sets `ERROR` and `MESSAGE` and gives a value that means
//! nothing, and whatever calls it checks `ERROR`. All others throw, so that
//! calling them costs nothing more, as do the exports of those that don't.

use wasm_encoder::{BlockType, Instruction as I, ValType};

use crate::compile::{ERROR, Helper, MESSAGE};
use crate::roots::{Code, Signatures};

/// Where the error goes that's raised, or returned by a call, at a place in a
/// function: to the handlers that branching to that label from there gets to,
/// or out of the function.
fn handlers(body: &[I]) -> Vec<Option<u32>> {
    let mut open = Vec::new();
    let mut found = Vec::with_capacity(body.len());
    for i in body {
        match i {
            I::Block(_) | I::Loop(_) | I::If(_) => open.push(false),
            I::TryTable(..) => open.push(true),
            I::End => {
                open.pop();
            }
            _ => {}
        }
        // a `try`'s handlers follow the block around it
        let label = open.iter().rev().position(|tried| *tried);
        found.push(label.map(|label| label as u32 + 1));
    }
    found
}

/// The error in the globals, which are cleared, as its kind and message.
const TAKE: [I; 6] = [
    I::GlobalGet(ERROR),
    I::I32Const(1),
    I::I32Sub,
    I::GlobalGet(MESSAGE),
    I::I32Const(0),
    I::GlobalSet(ERROR),
];

/// Returns from a function that has set `ERROR`.
fn leave(result: ValType) -> [I<'static>; 2] {
    let nothing = match result {
        ValType::I64 => I::I64Const(0),
        ValType::F64 => I::F64Const(0.0.into()),
        _ => I::I32Const(0),
    };
    [nothing, I::Return]
}

/// Rewrites how `functions`, numbered from `first`, raise with the function
/// `raise` and call each other, giving whether each returns its errors.
pub(crate) fn add(
    functions: &mut [Code],
    first: u32,
    raise: u32,
    signatures: &Signatures,
) -> Vec<bool> {
    let count = functions.len();
    let number = |f: u32| {
        let f = f.checked_sub(first)? as usize;
        (f < count).then_some(f)
    };
    let handled: Vec<_> = functions.iter().map(|f| handlers(&f.body)).collect();
    // whether each raises, and what it calls inside a `try` and outside one
    let mut raises = vec![false; count];
    let mut tried = Vec::new();
    let mut calls = vec![Vec::new(); count];
    let mut callers = vec![Vec::new(); count];
    for (f, function) in functions.iter().enumerate() {
        for (i, handler) in function.body.iter().zip(&handled[f]) {
            match (i, handler) {
                (I::Call(callee), None) if *callee == raise => raises[f] = true,
                (I::Call(callee), handler) => {
                    if let Some(callee) = number(*callee) {
                        if handler.is_some() {
                            tried.push(callee);
                        } else {
                            calls[f].push(callee);
                            callers[callee].push(f);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut left: Vec<_> = (0..count).filter(|f| raises[*f]).collect();
    while let Some(f) = left.pop() {
        for &caller in &callers[f] {
            if !std::mem::replace(&mut raises[caller], true) {
                left.push(caller);
            }
        }
    }
    let mut returns = vec![false; count];
    let mut left = tried;
    while let Some(f) = left.pop() {
        if raises[f] && !std::mem::replace(&mut returns[f], true) {
            left.extend(&calls[f]);
        }
    }

    for (f, function) in functions.iter_mut().enumerate() {
        let leave = leave(signatures[first as usize + f].1[0]);
        let body = std::mem::take(&mut function.body);
        for (i, handler) in body.into_iter().zip(&handled[f]) {
            let callee = match i {
                I::Call(callee) => callee,
                i => {
                    function.body.push(i);
                    continue;
                }
            };
            let out = &mut function.body;
            if callee == raise {
                match handler {
                    Some(label) => out.push(I::Br(*label)),
                    None if returns[f] => {
                        out.extend([
                            I::GlobalSet(MESSAGE),
                            I::I32Const(1),
                            I::I32Add,
                            I::GlobalSet(ERROR),
                        ]);
                        out.extend(leave.clone());
                    }
                    None => out.push(I::Call(raise)),
                }
                continue;
            }
            out.push(I::Call(callee));
            if !number(callee).is_some_and(|callee| returns[callee]) {
                continue;
            }
            out.extend([I::GlobalGet(ERROR), I::If(BlockType::Empty)]);
            match handler {
                Some(label) => {
                    out.extend(TAKE);
                    out.push(I::Br(label + 1));
                }
                None if returns[f] => out.extend(leave.clone()),
                None => {
                    out.extend(TAKE);
                    out.extend([I::Call(raise), I::Unreachable]);
                }
            }
            out.push(I::End);
        }
    }
    returns
}

/// What's exported for a function that returns its errors, which throws them.
pub(crate) fn export(function: u32, raise: u32, signatures: &Signatures) -> Helper {
    let (params, results) = signatures[function as usize].clone();
    let mut body: Vec<_> = (0..params.len() as u32).map(I::LocalGet).collect();
    body.extend([
        I::Call(function),
        I::GlobalGet(ERROR),
        I::If(BlockType::Empty),
    ]);
    body.extend(TAKE);
    body.extend([I::Call(raise), I::Unreachable, I::End]);
    (params, results, Vec::new(), body)
}
