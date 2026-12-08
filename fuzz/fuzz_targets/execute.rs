//! Generates programs, mostly ill-typed, with a host function whose import
//! may not match the one the VM binds, and runs each one the VM loads under
//! tight limits. The VM must never report an InternalError: that
//! means a panic, or (with the `checked` feature) a typed instruction meeting
//! a type the verifier said it could not.

#![no_main]

use std::fmt::Write;
use std::time::Duration;

use arbitrary::{Result, Unstructured};
use libfuzzer_sys::fuzz_target;
use torva::{
    ErrorKind, HostModule, Library, Limits, Module, Signature as HostSignature, Type, Value,
    VirtualMachine,
};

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

/// The host function `host.echo`: its parameter and return types.
struct Echo {
    param: &'static str,
    returns: &'static str,
}

fn program(u: &mut Unstructured) -> Result<(String, Vec<Signature>, Echo)> {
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
    let echo = Echo {
        param: u.choose(TYPES)?,
        returns: u.choose(TYPES)?,
    };
    let mut text = format!(
        "(version 3)\n(library task task)\n(import host.echo (params {}) (returns {}))\n",
        echo.param, echo.returns
    );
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
            if u.ratio(1, 16)? {
                let _ = write!(text, "\n  (call_host {} host.echo {} 1)", reg(u)?, reg(u)?);
                continue;
            }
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
    Ok((text, signatures, echo))
}

fn host_type(t: &str) -> Type {
    match t.strip_suffix('?') {
        Some(inner) => Type::Optional(Box::new(host_type(inner))),
        None => match t {
            "int" => Type::Int,
            "float" => Type::Float,
            "bool" => Type::Bool,
            "str" => Type::Str,
            "any" => Type::Any,
            "error" => Type::Error,
            _ => Type::Nil,
        },
    }
}

/// A value the host function answers with: of `t`, or, to test the VM's
/// check of host results, of another type.
fn answer(t: &str) -> Value {
    match t {
        "int" => Value::Int(1),
        "float" => Value::Float(0.5),
        "bool" => Value::Bool(true),
        "str" => Value::from("ab"),
        "error" => Value::Error(ErrorKind::ValueError),
        "any" => Value::Int(2),
        _ => Value::Nil,
    }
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

/// Generates a program from `data` and runs each of its functions the VM
/// will start: how many it started.
fn exercise(data: &[u8]) -> usize {
    let mut u = Unstructured::new(data);
    let Ok((text, signatures, echo)) = program(&mut u) else {
        return 0;
    };
    // Usually the types the program imports, so it loads; else any.
    let Ok((param, returns, answers)) = (|| -> Result<_> {
        let same = u.ratio(3, 4)?;
        let param = if same { echo.param } else { u.choose(TYPES)? };
        let returns = if same { echo.returns } else { u.choose(TYPES)? };
        Ok((param, returns, *u.choose(TYPES)?))
    })() else {
        return 0;
    };
    // TORVA_FUZZ_PRINT=1 shows the generated program, to reproduce a finding.
    if std::env::var_os("TORVA_FUZZ_PRINT").is_some() {
        eprintln!("{text}");
    }
    let Ok(module) = Module::from_text(&text) else {
        return 0;
    };
    let signature = HostSignature::new([("x", host_type(param))], host_type(returns));
    let answer = answer(answers);
    let host = HostModule::new().function("echo", signature, move |_, _| Ok(answer.clone()));
    let vm = VirtualMachine::builder()
        .bind("host", host)
        .bind("task", Library::Task)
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
    let mut started = 0;
    for (f, sig) in signatures.iter().enumerate() {
        let Ok(args) = sig
            .params
            .iter()
            .map(|t| argument(&mut u, t))
            .collect::<Result<Vec<_>>>()
        else {
            break;
        };
        // Arguments of type any or error get nil, which `run` may reject.
        let Ok(call) = vm.run(&module, &format!("f{f}"), args) else {
            continue;
        };
        started += 1;
        if let Err(error) = call.wait() {
            assert_ne!(
                error.value,
                Value::Error(ErrorKind::InternalError),
                "{error}\n{text}"
            );
        }
    }
    started
}

/// Bytes the generator makes a program from that the VM loads and starts.
const SMOKE: &[u8] = &[0, 2];

static SMOKE_CHECK: std::sync::Once = std::sync::Once::new();

fuzz_target!(|data: &[u8]| {
    // If the generator's modules stop loading, as when the module format
    // changes, every input would end at the load: fail at once instead.
    SMOKE_CHECK.call_once(|| {
        assert!(
            exercise(SMOKE) > 0,
            "the generator's smoke program doesn't reach the VM"
        );
    });
    exercise(data);
});
