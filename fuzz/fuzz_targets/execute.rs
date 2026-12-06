//! Generates programs, mostly ill-typed, and runs each one the verifier
//! accepts under tight limits. The VM must never report an InternalError: that
//! means a panic, or (with the `checked` feature) a typed instruction meeting
//! a type the verifier said it could not.

#![no_main]

use std::fmt::Write;
use std::time::Duration;

use arbitrary::{Result, Unstructured};
use libfuzzer_sys::fuzz_target;
use torva::{ErrorKind, Limits, Module, Value, VirtualMachine};

const TYPES: &[&str] = &[
    "int", "float", "bool", "str", "any", "error", "nil", "int?", "str?",
];

/// Instruction names and their operands: r register, i int, f float, b bool,
/// s string, e error kind, l label, t type; calls are generated separately.
const OPS: &[(&str, &str)] = &[
    ("load_int", "ri"),
    ("load_float", "rf"),
    ("load_bool", "rb"),
    ("load_nil", "r"),
    ("load_string", "rs"),
    ("load_error", "re"),
    ("move", "rr"),
    ("add", "rrr"),
    ("sub", "rrr"),
    ("mul", "rrr"),
    ("div", "rrr"),
    ("rem", "rrr"),
    ("neg", "rr"),
    ("eq", "rrr"),
    ("ne", "rrr"),
    ("lt", "rrr"),
    ("not", "rr"),
    ("to_int", "rr"),
    ("to_float", "rr"),
    ("to_string", "rr"),
    ("length", "rr"),
    ("jump", "l"),
    ("jump_if", "rl"),
    ("jump_unless", "rl"),
    ("ret", "r"),
    ("throw", "r"),
    ("await", "rr"),
    ("add_int", "rrr"),
    ("sub_int", "rrr"),
    ("mul_int", "rrr"),
    ("div_int", "rrr"),
    ("rem_int", "rrr"),
    ("neg_int", "rr"),
    ("lt_int", "rrr"),
    ("eq_int", "rrr"),
    ("ne_int", "rrr"),
    ("add_float", "rrr"),
    ("sub_float", "rrr"),
    ("mul_float", "rrr"),
    ("div_float", "rrr"),
    ("rem_float", "rrr"),
    ("neg_float", "rr"),
    ("round_float", "rr"),
    ("floor_float", "rr"),
    ("ceil_float", "rr"),
    ("unwrap", "rrt"),
    ("lt_float", "rrr"),
    ("eq_float", "rrr"),
    ("ne_float", "rrr"),
    ("add_int_const", "rri"),
    ("sub_int_const", "rri"),
    ("mul_int_const", "rri"),
    ("div_int_const", "rri"),
    ("rem_int_const", "rri"),
    ("lt_int_const", "rri"),
    ("gt_int_const", "rri"),
    ("eq_int_const", "rri"),
    ("ne_int_const", "rri"),
    ("and_int", "rrr"),
    ("or_int", "rrr"),
    ("xor_int", "rrr"),
    ("shl_int", "rrr"),
    ("shr_int", "rrr"),
    ("not_int", "rr"),
    ("and_int_const", "rri"),
    ("or_int_const", "rri"),
    ("xor_int_const", "rri"),
    ("shl_int_const", "rri"),
    ("shr_int_const", "rri"),
];

struct Signature {
    params: Vec<&'static str>,
    returns: &'static str,
    registers: u16,
}

fn program(u: &mut Unstructured) -> Result<(String, Vec<Signature>)> {
    let signatures: Vec<Signature> = (0..u.int_in_range(1..=3)?)
        .map(|_| {
            let params: Vec<_> = (0..u.int_in_range(0..=2)?)
                .map(|_| u.choose(TYPES).copied())
                .collect::<Result<_>>()?;
            Ok(Signature {
                registers: params.len() as u16 + u.int_in_range(1..=4)?,
                returns: u.choose(TYPES)?,
                params,
            })
        })
        .collect::<Result<_>>()?;
    let mut text = String::from("(version 1)\n");
    for (f, sig) in signatures.iter().enumerate() {
        let regs = sig.registers;
        let reg = |u: &mut Unstructured| -> Result<String> {
            Ok(format!("r{}", u.int_in_range(0..=regs - 1)?))
        };
        let length = u.int_in_range(1..=24)?;
        let label = |u: &mut Unstructured| -> Result<String> {
            Ok(format!("L{}", u.int_in_range(0..=length)?))
        };
        let _ = write!(
            text,
            "(func f{f} (params {}) (returns {}) (registers {regs})",
            sig.params.join(" "),
            sig.returns
        );
        for pc in 0..length {
            let _ = write!(text, "\n  (label L{pc})");
            if u.ratio(1, 8)? {
                // A call or task, with a register window that fits.
                let callee = u.int_in_range(0..=signatures.len() - 1)?;
                let argc = signatures[callee].params.len() as u16;
                let first = u.int_in_range(0..=regs - argc.min(regs))?;
                let op = if u.arbitrary()? { "call" } else { "async" };
                let _ = write!(text, "\n  ({op} {} f{callee} r{first} {argc})", reg(u)?);
                continue;
            }
            let (name, operands) = *u.choose(OPS)?;
            let _ = write!(text, "\n  ({name}");
            for operand in operands.chars() {
                let _ = match operand {
                    'r' => write!(text, " {}", reg(u)?),
                    'i' => write!(text, " {}", u.int_in_range(-3i64..=3)?),
                    'f' => write!(text, " {:?}", f64::from(u.int_in_range(-4i8..=4)?) / 2.0),
                    'b' => write!(text, " {}", u.arbitrary::<bool>()?),
                    's' => write!(text, " {:?}", if u.arbitrary()? { "ab" } else { "" }),
                    'e' => write!(text, " {}", u.choose(&["Overflow", "ValueError"])?),
                    'l' => write!(text, " {}", label(u)?),
                    't' => write!(text, " {}", u.choose(TYPES)?),
                    _ => unreachable!(),
                };
            }
            text.push(')');
        }
        let _ = write!(text, "\n  (label L{length})\n  (ret {})", reg(u)?);
        if u.ratio(1, 3)? {
            let (start, end, target) = (label(u)?, label(u)?, label(u)?);
            let _ = write!(text, "\n  (handler {start} {end} {target} {})", reg(u)?);
        }
        text.push_str(")\n");
    }
    Ok((text, signatures))
}

fn argument(u: &mut Unstructured, t: &str) -> Result<Value> {
    Ok(match t {
        "int" => Value::Int(u.int_in_range(-3..=3)?),
        "float" => Value::Float(u.arbitrary()?),
        "bool" => Value::Bool(u.arbitrary()?),
        "str" => Value::from(if u.arbitrary()? { "ab" } else { "" }),
        optional if optional.ends_with('?') && u.arbitrary()? => {
            argument(u, optional.trim_end_matches('?'))?
        }
        _ => Value::Nil,
    })
}

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);
    let Ok((text, signatures)) = program(&mut u) else {
        return;
    };
    // TORVA_FUZZ_PRINT=1 shows the generated program, to reproduce a finding.
    if std::env::var_os("TORVA_FUZZ_PRINT").is_some() {
        eprintln!("{text}");
    }
    let Ok(module) = Module::from_text(&text) else {
        return;
    };
    let vm = VirtualMachine::builder()
        .workers(2)
        .limits(Limits {
            fuel: Some(20_000),
            time: Some(Duration::from_secs(2)),
            memory: Some(1 << 20),
            tasks: Some(16),
            ..Limits::default()
        })
        .build()
        .expect("a VM with valid limits and workers builds");
    for (f, sig) in signatures.iter().enumerate() {
        let Ok(args) = sig
            .params
            .iter()
            .map(|t| argument(&mut u, t))
            .collect::<Result<Vec<_>>>()
        else {
            return;
        };
        // Arguments of type any or error get nil, which `run` may reject.
        let Ok(call) = vm.run(&module, &format!("f{f}"), args) else {
            continue;
        };
        if let Err(error) = call.wait() {
            assert_ne!(
                error.value,
                Value::Error(ErrorKind::InternalError),
                "{error}\n{text}"
            );
        }
    }
});
