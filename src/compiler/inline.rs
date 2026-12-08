//! Replaces calls to small functions with the functions' instructions.

use crate::program::{Arg, Function, Module, Op};

/// Instructions, besides its return, a function may have to be inlined.
const SMALL: usize = 8;

/// `module` with each call to a small function replaced by its
/// instructions, which then run as part of the caller, and report errors at
/// the call's line.
pub(crate) fn inline(module: Module) -> Result<Module, String> {
    let small: Vec<bool> = module.functions.iter().map(is_small).collect();
    let calls_small = |f: &Function| {
        f.code
            .iter()
            .any(|op| matches!(*op, Op::Call { func, .. } if small[func as usize]))
    };
    if !module.functions.iter().any(calls_small) {
        return Ok(module);
    }
    let functions = module
        .functions
        .iter()
        .map(|f| inline_calls(f, &module.functions, &small))
        .collect();
    Module::new(
        module.libraries.clone(),
        module.records.clone(),
        module.types.clone(),
        module.imports.clone(),
        functions,
        module.strings.clone(),
    )
}

/// Whether `f` is one block ending in its only return, of few instructions,
/// with no handlers, that names no run of registers and reads each of its
/// own registers, other than its parameters, only after writing it.
fn is_small(f: &Function) -> bool {
    let Some((Op::Ret { .. }, body)) = f.code.split_last() else {
        return false;
    };
    if body.len() > SMALL || !f.handlers.is_empty() {
        return false;
    }
    let mut written = vec![false; usize::from(f.registers)];
    written[..f.params.len()].fill(true);
    for op in f.code.iter() {
        if matches!(
            op,
            Op::Jump { .. }
                | Op::Call { .. }
                | Op::CallHost { .. }
                | Op::Async { .. }
                | Op::Throw { .. }
                | Op::NewList { .. }
                | Op::NewMap { .. }
                | Op::NewRecord { .. }
        ) || op.branch().is_some()
        {
            return false;
        }
        for (name, arg) in op.fields().iter().zip(op.args()) {
            if let Arg::Reg(r) = arg {
                if *name == "dst" {
                    written[usize::from(r)] = true;
                } else if !written[usize::from(r)] {
                    return false;
                }
            }
        }
    }
    true
}

/// `f` with its calls to small functions inlined, its jumps, handlers and
/// lines moved to match.
fn inline_calls(f: &Function, functions: &[Function], small: &[bool]) -> Function {
    let mut code = Vec::with_capacity(f.code.len());
    // Where each of `f`'s instructions, and its end, ends up.
    let mut at = Vec::with_capacity(f.code.len() + 1);
    let mut registers = usize::from(f.registers);
    for op in &f.code {
        at.push(code.len() as u32);
        match *op {
            Op::Call {
                dst,
                func,
                first,
                argc,
            } if small[func as usize]
                && usize::from(argc) == functions[func as usize].params.len() =>
            {
                if !expand(
                    &functions[func as usize],
                    dst,
                    first,
                    &mut registers,
                    &mut code,
                ) {
                    code.push(*op);
                }
            }
            _ => code.push(*op),
        }
    }
    at.push(code.len() as u32);
    for op in &mut code {
        *op = map(op, |arg| match arg {
            Arg::Label(target) => Arg::Label(at[target as usize]),
            other => other,
        });
    }
    let mut inlined = f.clone();
    inlined.code = code;
    inlined.registers = u16::try_from(registers).expect("registers are capped when inlining");
    for handler in &mut inlined.handlers {
        handler.start = at[handler.start as usize];
        handler.end = at[handler.end as usize];
        handler.target = at[handler.target as usize];
    }
    for line in &mut inlined.lines {
        line.start = at[line.start as usize];
    }
    inlined
}

/// Appends `callee`'s instructions to `code` in place of `(call dst callee
/// first ...)`. Parameters it only reads are the caller's argument
/// registers; its other registers are new ones past `registers`. False,
/// changing nothing, if the caller would need too many registers.
fn expand(
    callee: &Function,
    dst: u16,
    first: u16,
    registers: &mut usize,
    code: &mut Vec<Op>,
) -> bool {
    let (body, ret) = callee.code.split_at(callee.code.len() - 1);
    let Op::Ret { src } = ret[0] else {
        unreachable!("a small function ends in its return")
    };
    let params = callee.params.len();
    let mut written = vec![false; usize::from(callee.registers)];
    for op in body {
        for (name, arg) in op.fields().iter().zip(op.args()) {
            if let (&"dst", Arg::Reg(r)) = (name, arg) {
                written[usize::from(r)] = true;
            }
        }
    }
    let fresh = (0..written.len())
        .filter(|&r| r >= params || written[r])
        .count();
    if *registers + fresh > usize::from(u16::MAX) {
        return false;
    }
    let mut place = vec![0u16; written.len()];
    for (r, place) in place.iter_mut().enumerate() {
        if r < params && !written[r] {
            *place = first + r as u16;
        } else {
            *place = *registers as u16;
            *registers += 1;
        }
    }
    for r in 0..params {
        if written[r] {
            code.push(Op::Move {
                dst: place[r],
                src: first + r as u16,
            });
        }
    }
    let rename = |op: &Op| {
        map(op, |arg| match arg {
            Arg::Reg(r) => Arg::Reg(place[usize::from(r)]),
            other => other,
        })
    };
    let start = code.len();
    code.extend(body.iter().map(rename));
    // The last instruction can write the result straight to `dst`.
    if let Some(last) = code[start..].last_mut()
        && writes(last) == Some(place[usize::from(src)])
        && usize::from(src) >= params
    {
        *last = retarget(last, dst);
        return true;
    }
    if place[usize::from(src)] != dst {
        code.push(Op::Move {
            dst,
            src: place[usize::from(src)],
        });
    }
    true
}

/// The register `op` writes, if it writes one.
fn writes(op: &Op) -> Option<u16> {
    op.fields()
        .iter()
        .zip(op.args())
        .find_map(|(name, arg)| match (name, arg) {
            (&"dst", Arg::Reg(r)) => Some(r),
            _ => None,
        })
}

/// `op` writing `dst` instead.
fn retarget(op: &Op, dst: u16) -> Op {
    let mut args = op.args();
    for (name, arg) in op.fields().iter().zip(&mut args) {
        if *name == "dst" {
            *arg = Arg::Reg(dst);
        }
    }
    Op::build(op.code(), &args).expect("the same instruction with another register")
}

fn map(op: &Op, f: impl Fn(Arg) -> Arg) -> Op {
    let args: Vec<Arg> = op.args().into_iter().map(f).collect();
    Op::build(op.code(), &args).expect("the same instruction with other operands")
}
