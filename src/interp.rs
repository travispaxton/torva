use std::fmt;
use std::fmt::Write;
use std::mem;
use std::sync::Arc;

use crate::fiber::{Fiber, Frame, Task};
use crate::heap::{Key, Object, Unexportable};
use crate::limits::{REGISTER, Slice};
use crate::program::{Arg, Function, Op, RecordDef};
use crate::scheduler::{Awaited, Ctx};
use crate::value::{ErrorKind, Exception, Value};
use indexmap::IndexMap;

/// Jumps and calls a fiber may take before yielding its worker.
const BUDGET: u32 = 4_000;
const MAX_FRAMES: usize = 10_000;

pub enum Exit {
    Yield,
    /// Waiting in `task.start` for a free task slot.
    TaskSlot,
    Await(Arc<Task>),
    Done(Value),
    Error(Exception),
}

/// Runs `fiber` for one slice, charging the jumps and calls it took to its fuel.
pub fn run(fiber: &mut Fiber, ctx: &Ctx) -> Exit {
    let budget = fiber.budget.clone();
    let slice = match budget
        .as_ref()
        .map_or(Slice::Run(BUDGET), |b| b.reserve(BUDGET))
    {
        Slice::Run(n) => n,
        Slice::Wait => return Exit::Yield,
        // `execute` fails the fiber when its slice is empty.
        Slice::Spent => 0,
    };
    let mut left = slice;
    let exit = if ctx.shared.trace.is_some() {
        execute::<true>(fiber, ctx, &mut left)
    } else {
        execute::<false>(fiber, ctx, &mut left)
    };
    if let Some(budget) = budget {
        budget.settle(slice, slice - left);
    }
    exit
}

/// With `TRACE`, reports each instruction to the VM's tracer before running
/// it; the copy without it has no tracing code.
fn execute<const TRACE: bool>(fiber: &mut Fiber, ctx: &Ctx, left: &mut u32) -> Exit {
    // Held here, not borrowed from `fiber`, which the loop changes.
    let loaded = fiber.program.clone();
    let module = &loaded.module;
    let functions = &module.functions;
    let strings = &module.strings;
    let mut frame = *fiber.frames.last().expect("a runnable fiber has a frame");
    let mut code: &[Op] = &functions[frame.func as usize].code;
    // A local, not `left`, so it stays in a register through the hot loop.
    let mut budget = *left;
    // The current frame's registers. Refreshed by `sync!` whenever the frame
    // changes or the registers move, so `reg!` needn't go through `fiber`.
    let mut window: *mut Value = fiber.regs[frame.base as usize..].as_mut_ptr();
    macro_rules! sync {
        () => {
            code = &functions[frame.func as usize].code;
            window = fiber.regs[frame.base as usize..].as_mut_ptr();
        };
    }

    macro_rules! leave {
        ($exit:expr) => {{
            *left = budget;
            return $exit;
        }};
    }

    macro_rules! reg {
        ($r:expr) => {
            *{
                let i = usize::from($r);
                #[cfg(feature = "checked")]
                assert!(
                    frame.base as usize + i < fiber.regs.len(),
                    "r{i} out of range"
                );
                // SAFETY: the verifier keeps register operands below the
                // function's register count, which the frame's window holds.
                unsafe { &mut *window.add(i) }
            }
        };
    }
    /// Raises `exception` as if thrown by instruction `at` of the current
    /// frame. Reaching a handler counts as a jump, so a loop that keeps
    /// catching still spends fuel and yields.
    macro_rules! throw {
        ($at:expr, $exception:expr) => {{
            let exception = $exception;
            match unwind(fiber, functions, frame, $at, exception) {
                Ok(handler) => {
                    frame = handler;
                    sync!();
                    budget -= 1;
                    if budget == 0 {
                        leave!(Exit::Yield)
                    }
                    continue;
                }
                Err(exception) => leave!(Exit::Error(exception)),
            }
        }};
    }
    macro_rules! location {
        ($at:expr) => {
            functions[frame.func as usize].location($at)
        };
    }
    macro_rules! fail {
        ($kind:ident, $($msg:tt)*) => {
            throw!(
                frame.pc - 1,
                fault(functions, frame.func, frame.pc - 1, ErrorKind::$kind, format_args!($($msg)*))
            )
        };
    }
    /// Ends the fiber with `LimitExceeded` or `Deadlock`, which no handler
    /// catches.
    macro_rules! limit {
        ($at:expr) => {{
            leave!(Exit::Error(limit_error(
                fiber,
                &functions[frame.func as usize],
                $at
            )))
        }};
    }
    macro_rules! allocate {
        ($bytes:expr) => {
            if let Some(b) = &fiber.budget
                && !b.allocate($bytes)
            {
                limit!(frame.pc - 1)
            }
        };
    }
    /// Collects garbage when the heap has grown enough. Only at the start of
    /// an instruction, so every live object is reachable from a register.
    macro_rules! collect_if_due {
        () => {
            if fiber.heap.due() {
                let freed = fiber.heap.collect(&fiber.regs);
                if let Some(b) = &fiber.budget {
                    b.release(freed);
                }
            }
        };
    }
    /// Charges heap growth to the memory limit. A run over its limit gets a
    /// collection first; only memory still in use counts against it.
    macro_rules! charge {
        ($bytes:expr) => {{
            let bytes = $bytes;
            if let Some(b) = &fiber.budget {
                if !b.fits(bytes) {
                    let freed = fiber.heap.collect(&fiber.regs);
                    b.release(freed);
                }
                if !b.allocate(bytes) {
                    limit!(frame.pc - 1)
                }
            }
        }};
    }
    macro_rules! release {
        ($bytes:expr) => {
            if let Some(b) = &fiber.budget {
                b.release($bytes);
            }
        };
    }
    /// The heap object register `$r` refers to.
    macro_rules! object {
        ($r:expr) => {
            match reg!($r) {
                Value::Ref(handle) => match fiber.heap.get(handle) {
                    Some(_) => handle,
                    None => fail!(InternalError, "dangling heap reference"),
                },
                ref v => fail!(
                    TypeError,
                    "expected a list, map or record, found {}",
                    v.type_name()
                ),
            }
        };
    }
    /// What a copy leaving this fiber may take: what is left of the memory limit.
    macro_rules! room {
        () => {
            fiber.budget.as_ref().and_then(|b| b.room())
        };
    }
    /// Raises the failure to copy a value out of this fiber.
    macro_rules! unexportable {
        ($error:expr) => {
            match $error {
                Unexportable::TooLarge(bytes) => {
                    if let Some(b) = &fiber.budget {
                        b.exceed_memory(bytes);
                    }
                    limit!(frame.pc - 1)
                }
                Unexportable::Invalid(error) => fail!(ValueError, "{error}"),
            }
        };
    }
    /// A standalone copy of register `$r`, to leave this fiber.
    macro_rules! export {
        ($value:expr) => {
            match fiber.heap.export($value, &module.records, room!()) {
                Ok(value) => value,
                Err(error) => unexportable!(error),
            }
        };
    }
    /// Standalone copies of `$count` registers from `$start`, to leave this fiber.
    macro_rules! export_all {
        ($start:expr, $count:expr) => {{
            let records = &module.records;
            let room = room!();
            let exported: Result<Vec<Value>, Unexportable> = fiber.regs
                [$start..$start + usize::from($count)]
                .iter()
                .map(|value| fiber.heap.export(value, records, room))
                .collect();
            match exported {
                Ok(values) => values,
                Err(error) => unexportable!(error),
            }
        }};
    }
    /// Copies a standalone value into this fiber's heap, in register `$dst`.
    /// Stored before it is charged: charging can collect, and only what
    /// registers hold survives a collection.
    macro_rules! import {
        ($dst:expr, $value:expr) => {{
            match fiber.heap.import(&$value, &|name| module.record(name)) {
                Ok((value, bytes)) => {
                    reg!($dst) = value;
                    charge!(bytes);
                }
                Err(error) => fail!(TypeError, "{error}"),
            }
        }};
    }
    macro_rules! key {
        ($r:expr) => {
            match Key::from_value(&reg!($r)) {
                Some(key) => key,
                None => fail!(TypeError, "a {} cannot be a map key", reg!($r).type_name()),
            }
        };
    }
    macro_rules! index {
        ($r:expr, $len:expr) => {
            match reg!($r) {
                Value::Int(i) if i >= 0 && (i as usize) < $len => i as usize,
                Value::Int(i) => fail!(IndexError, "index {i} out of range for length {}", $len),
                ref v => fail!(TypeError, "a list index must be int, not {}", v.type_name()),
            }
        };
    }
    /// Raises what is pending for this fiber: a limit exceeded by its run, or
    /// `Interrupted` (`Cancelled` in tasks) once after the VM is interrupted.
    macro_rules! interrupt_point {
        ($at:expr) => {
            if fiber
                .budget
                .as_ref()
                .is_some_and(|b| b.exceeded().is_some())
            {
                limit!($at)
            }
            if !fiber.signaled && ctx.shared.interrupted() {
                fiber.signaled = true;
                let (kind, what) = if fiber.is_task() {
                    (ErrorKind::Cancelled, "cancelled")
                } else {
                    (ErrorKind::Interrupted, "interrupted")
                };
                throw!(
                    $at,
                    Exception {
                        value: Value::Error(kind),
                        message: format!("{}: {what}", location!($at)),
                    }
                )
            }
        };
    }
    macro_rules! boolean {
        ($r:expr) => {
            match &reg!($r) {
                Value::Bool(b) => *b,
                v => fail!(TypeError, "expected bool, found {}", v.type_name()),
            }
        };
    }
    macro_rules! raise {
        ($fault:expr) => {{
            let (kind, message) = $fault;
            throw!(
                frame.pc - 1,
                Exception {
                    value: Value::Error(kind),
                    message: format!("{}: {message}", location!(frame.pc - 1)),
                }
            )
        }};
    }
    /// Stores the result of a fallible value operation, or raises its fault.
    macro_rules! store {
        ($dst:expr, $result:expr) => {
            match $result {
                Ok(value) => reg!($dst) = value,
                Err(fault) => raise!(fault),
            }
        };
    }
    // The verifier proved these registers hold the named type before every
    // typed instruction that reads them. Checked anyway, so a verifier bug
    // fails the fiber with an InternalError instead of misreading a value.
    macro_rules! typed {
        ($r:expr, $variant:ident, $name:literal) => {
            match reg!($r) {
                Value::$variant(x) => x,
                ref v => wrong_type($r, v.type_name(), $name),
            }
        };
    }
    macro_rules! int {
        ($r:expr) => {
            typed!($r, Int, "int")
        };
    }
    macro_rules! float {
        ($r:expr) => {
            typed!($r, Float, "float")
        };
    }
    /// Stores a value in a register, skipping the drop of a scalar it
    /// replaces: the full drop is too big to inline and the hot loop would
    /// call it on every write.
    macro_rules! put {
        ($r:expr, $value:expr) => {{
            let value = $value;
            let slot = &mut reg!($r);
            if slot.is_scalar() {
                // A scalar owns nothing, so forgetting it leaks nothing.
                mem::forget(mem::replace(slot, value))
            } else {
                *slot = value
            }
        }};
    }
    macro_rules! checked_int {
        ($dst:expr, $result:expr) => {
            match $result {
                Some(v) => put!($dst, Value::Int(v)),
                None => fail!(Overflow, "integer overflow"),
            }
        };
    }
    macro_rules! suspend {
        ($exit:expr) => {{
            *fiber
                .frames
                .last_mut()
                .expect("a runnable fiber has a frame") = frame;
            leave!($exit);
        }};
    }
    macro_rules! tick {
        () => {
            budget -= 1;
            if budget == 0 {
                interrupt_point!(frame.pc);
                suspend!(Exit::Yield)
            }
        };
    }

    if budget == 0
        || fiber
            .budget
            .as_ref()
            .is_some_and(|b| b.exceeded().is_some())
    {
        if let Some(b) = &fiber.budget {
            b.exceed("fuel");
        }
        limit!(frame.pc);
    }
    // Each slice starts by checking for an interrupt, as a jump does, so a
    // fiber that only ever yields from handlers still receives it.
    if !fiber.signaled && ctx.shared.interrupted() {
        fiber.signaled = true;
        let (kind, what) = if fiber.is_task() {
            (ErrorKind::Cancelled, "cancelled")
        } else {
            (ErrorKind::Interrupted, "interrupted")
        };
        let exception = Exception {
            value: Value::Error(kind),
            message: format!("{}: {what}", location!(frame.pc)),
        };
        // The interrupted call's reply, when it comes, is for no one.
        if let Some((id, _)) = fiber.host_call.take() {
            ctx.forget(id);
        }
        match unwind(fiber, functions, frame, frame.pc, exception) {
            Ok(handler) => {
                frame = handler;
                sync!();
                fiber.rerun = false;
            }
            Err(exception) => leave!(Exit::Error(exception)),
        }
    }

    loop {
        #[cfg(feature = "checked")]
        let op = code[frame.pc as usize];
        // SAFETY: the verifier keeps jump targets in range and ends every
        // function with a jump, return or throw, so `frame.pc` stays in range.
        #[cfg(not(feature = "checked"))]
        let op = *unsafe { code.get_unchecked(frame.pc as usize) };
        if TRACE {
            if fiber.rerun {
                fiber.rerun = false;
            } else {
                trace(ctx, fiber, frame, &op);
            }
        }
        frame.pc += 1;
        match op {
            Op::LoadInt { dst, value } => put!(dst, Value::Int(value)),
            Op::LoadBool { dst, value } => put!(dst, Value::Bool(value)),
            Op::LoadNil { dst } => reg!(dst) = Value::Nil,
            Op::LoadError { dst, kind } => reg!(dst) = Value::Error(kind),
            Op::LoadFloat { dst, value } => put!(dst, Value::Float(value)),
            Op::LoadString { dst, value } => {
                reg!(dst) = Value::Str(strings[value as usize].clone());
            }
            Op::Move { dst, src } => reg!(dst) = reg!(src).clone(),
            Op::Add { dst, a, b } => {
                store!(dst, reg!(a).add(&reg!(b)));
                if let Value::Str(s) = &reg!(dst) {
                    allocate!(s.len());
                }
            }
            Op::Sub { dst, a, b } => store!(dst, reg!(a).sub(&reg!(b))),
            Op::Mul { dst, a, b } => store!(dst, reg!(a).mul(&reg!(b))),
            Op::Div { dst, a, b } => store!(dst, reg!(a).div(&reg!(b))),
            Op::Rem { dst, a, b } => store!(dst, reg!(a).rem(&reg!(b))),
            Op::Neg { dst, src } => store!(dst, reg!(src).neg()),
            Op::Eq { dst, a, b } => put!(dst, Value::Bool(reg!(a).equals(&reg!(b)))),
            Op::Ne { dst, a, b } => put!(dst, Value::Bool(!reg!(a).equals(&reg!(b)))),
            Op::Lt { dst, a, b } => store!(dst, reg!(a).less(&reg!(b)).map(Value::Bool)),
            Op::ToInt { dst, src } => store!(dst, reg!(src).to_int()),
            Op::ToFloat { dst, src } => store!(dst, reg!(src).to_float()),
            Op::ToStr { dst, src } => {
                reg!(dst) = match reg!(src) {
                    Value::Ref(_) => Value::Str(Arc::new(export!(&reg!(src)).to_string())),
                    ref v => v.to_str(),
                };
                if let Value::Str(s) = &reg!(dst) {
                    allocate!(s.len());
                }
            }
            Op::Length { dst, src } => match reg!(src) {
                Value::Ref(_) => {
                    let handle = object!(src);
                    reg!(dst) = Value::Int(match fiber.heap.get(handle) {
                        Some(Object::List(items)) => items.len() as i64,
                        Some(Object::Map(entries)) => entries.len() as i64,
                        _ => fail!(TypeError, "a record has no length"),
                    });
                }
                _ => store!(dst, reg!(src).length()),
            },
            Op::NewList {
                dst, first, count, ..
            } => {
                collect_if_due!();
                let start = frame.base as usize + usize::from(first);
                let items = fiber.regs[start..start + usize::from(count)].to_vec();
                let (list, bytes) = fiber.heap.alloc(Object::List(items));
                reg!(dst) = list;
                charge!(bytes);
            }
            Op::NewMap {
                dst, first, count, ..
            } => {
                collect_if_due!();
                let mut entries = IndexMap::with_capacity(usize::from(count));
                let mut bad_key = None;
                for i in 0..count {
                    match Key::from_value(&reg!(first + 2 * i)) {
                        Some(key) => {
                            entries.insert(key, reg!(first + 2 * i + 1).clone());
                        }
                        None => {
                            bad_key = Some(first + 2 * i);
                            break;
                        }
                    }
                }
                // Raised outside the loop: `fail!` continues the interpreter's loop.
                if let Some(r) = bad_key {
                    fail!(TypeError, "a {} cannot be a map key", reg!(r).type_name());
                }
                let (map, bytes) = fiber.heap.alloc(Object::Map(entries));
                reg!(dst) = map;
                charge!(bytes);
            }
            Op::NewRecord { dst, record, first } => {
                collect_if_due!();
                let fields = module.records[record as usize].fields.len();
                let start = frame.base as usize + usize::from(first);
                let values = fiber.regs[start..start + fields].to_vec();
                let (object, bytes) = fiber.heap.alloc(Object::Record(record, values.into()));
                reg!(dst) = object;
                charge!(bytes);
            }
            Op::Get { dst, object, key } => {
                let handle = object!(object);
                let value = match fiber.heap.get(handle) {
                    Some(Object::List(items)) => items[index!(key, items.len())].clone(),
                    Some(Object::Map(entries)) => match entries.get(&key!(key)) {
                        Some(value) => value.clone(),
                        None => fail!(KeyError, "no key {}", reg!(key)),
                    },
                    _ => fail!(TypeError, "a record cannot be indexed"),
                };
                reg!(dst) = value;
            }
            Op::Set { object, key, value } => {
                let handle = object!(object);
                let value = reg!(value).clone();
                let grown = match fiber.heap.get(handle) {
                    Some(Object::List(items)) => {
                        let i = index!(key, items.len());
                        fiber.heap.change(handle, |o| {
                            if let Object::List(items) = o {
                                items[i] = value;
                            }
                        })
                    }
                    Some(Object::Map(_)) => {
                        let key = key!(key);
                        fiber.heap.change(handle, |o| {
                            if let Object::Map(entries) = o {
                                entries.insert(key, value);
                            }
                        })
                    }
                    _ => fail!(TypeError, "a record cannot be indexed"),
                };
                match grown {
                    Some((grown, ())) if grown > 0 => charge!(grown as usize),
                    _ => {}
                }
            }
            Op::Field { dst, object, index } => {
                let handle = object!(object);
                let value = match fiber.heap.get(handle) {
                    Some(Object::Record(_, fields)) => match fields.get(usize::from(index)) {
                        Some(value) => value.clone(),
                        None => fail!(TypeError, "the record has no field {index}"),
                    },
                    _ => fail!(TypeError, "only records have fields"),
                };
                reg!(dst) = value;
            }
            Op::SetField {
                object,
                index,
                value,
            } => {
                let handle = object!(object);
                let value = reg!(value).clone();
                let _ = fiber.heap.change(handle, |o| {
                    if let Object::Record(_, fields) = o {
                        fields[usize::from(index)] = value;
                    }
                });
            }
            Op::Append { list, value } => {
                let handle = object!(list);
                let value = reg!(value).clone();
                if let Some((grown, ())) = fiber.heap.change(handle, |o| {
                    if let Object::List(items) = o {
                        items.push(value);
                    }
                }) {
                    charge!(grown.max(0) as usize);
                }
            }
            Op::Pop { dst, list } => {
                let handle = object!(list);
                let popped = fiber.heap.change(handle, |o| match o {
                    Object::List(items) => items.pop(),
                    _ => None,
                });
                match popped {
                    Some((shrunk, Some(value))) => {
                        release!(shrunk.unsigned_abs());
                        reg!(dst) = value;
                    }
                    _ => fail!(IndexError, "pop from an empty list"),
                }
            }
            Op::Has { dst, map, key } => {
                let handle = object!(map);
                let wanted = key!(key);
                let found = match fiber.heap.get(handle) {
                    Some(Object::Map(entries)) => entries.contains_key(&wanted),
                    _ => fail!(TypeError, "only maps have keys"),
                };
                reg!(dst) = Value::Bool(found);
            }
            Op::Remove { map, key } => {
                let handle = object!(map);
                let wanted = key!(key);
                let removed = fiber.heap.change(handle, |o| match o {
                    Object::Map(entries) => entries.shift_remove(&wanted).is_some(),
                    _ => false,
                });
                match removed {
                    Some((shrunk, true)) => release!(shrunk.unsigned_abs()),
                    _ => fail!(KeyError, "no key {}", reg!(key)),
                }
            }
            // The verifier proved `src` is `result` or nil.
            Op::Unwrap { dst, src, .. } => {
                if matches!(reg!(src), Value::Nil) {
                    fail!(TypeError, "the value is nil");
                }
                reg!(dst) = reg!(src).clone();
            }
            Op::Log { level, message } => {
                if let Some(logger) = &ctx.shared.logger {
                    let level = crate::scheduler::Level::ALL[usize::from(level)];
                    match &reg!(message) {
                        Value::Str(text) => logger(level, text),
                        other => fail!(TypeError, "can only log a str, not {}", other.type_name()),
                    }
                }
            }
            Op::Keys { dst, map } => {
                collect_if_due!();
                let handle = object!(map);
                let keys = match fiber.heap.get(handle) {
                    Some(Object::Map(entries)) => entries.keys().map(Key::value).collect(),
                    _ => fail!(TypeError, "only maps have keys"),
                };
                let (list, bytes) = fiber.heap.alloc(Object::List(keys));
                reg!(dst) = list;
                charge!(bytes);
            }
            Op::Not { dst, src } => put!(dst, Value::Bool(!boolean!(src))),
            Op::AddInt { dst, a, b } => checked_int!(dst, int!(a).checked_add(int!(b))),
            Op::SubInt { dst, a, b } => checked_int!(dst, int!(a).checked_sub(int!(b))),
            Op::MulInt { dst, a, b } => checked_int!(dst, int!(a).checked_mul(int!(b))),
            Op::DivInt { dst, a, b } => {
                if int!(b) == 0 {
                    fail!(DivisionByZero, "division by zero");
                }
                checked_int!(dst, int!(a).checked_div(int!(b)))
            }
            Op::RemInt { dst, a, b } => {
                if int!(b) == 0 {
                    fail!(DivisionByZero, "division by zero");
                }
                checked_int!(dst, int!(a).checked_rem(int!(b)))
            }
            Op::NegInt { dst, src } => checked_int!(dst, int!(src).checked_neg()),
            Op::LtInt { dst, a, b } => put!(dst, Value::Bool(int!(a) < int!(b))),
            Op::EqInt { dst, a, b } => put!(dst, Value::Bool(int!(a) == int!(b))),
            Op::NeInt { dst, a, b } => put!(dst, Value::Bool(int!(a) != int!(b))),
            Op::AddIntConst { dst, a, value } => checked_int!(dst, int!(a).checked_add(value)),
            Op::SubIntConst { dst, a, value } => checked_int!(dst, int!(a).checked_sub(value)),
            Op::MulIntConst { dst, a, value } => checked_int!(dst, int!(a).checked_mul(value)),
            // Loading rejects a constant divisor of 0.
            Op::DivIntConst { dst, a, value } => checked_int!(dst, int!(a).checked_div(value)),
            Op::RemIntConst { dst, a, value } => checked_int!(dst, int!(a).checked_rem(value)),
            Op::LtIntConst { dst, a, value } => put!(dst, Value::Bool(int!(a) < value)),
            Op::GtIntConst { dst, a, value } => put!(dst, Value::Bool(int!(a) > value)),
            Op::EqIntConst { dst, a, value } => put!(dst, Value::Bool(int!(a) == value)),
            Op::NeIntConst { dst, a, value } => put!(dst, Value::Bool(int!(a) != value)),
            Op::AddFloat { dst, a, b } => put!(dst, Value::Float(float!(a) + float!(b))),
            Op::SubFloat { dst, a, b } => put!(dst, Value::Float(float!(a) - float!(b))),
            Op::MulFloat { dst, a, b } => put!(dst, Value::Float(float!(a) * float!(b))),
            Op::DivFloat { dst, a, b } => {
                if float!(b) == 0.0 {
                    fail!(DivisionByZero, "division by zero");
                }
                reg!(dst) = Value::Float(float!(a) / float!(b))
            }
            Op::RemFloat { dst, a, b } => {
                if float!(b) == 0.0 {
                    fail!(DivisionByZero, "division by zero");
                }
                reg!(dst) = Value::Float(float!(a) % float!(b))
            }
            Op::NegFloat { dst, src } => put!(dst, Value::Float(-float!(src))),
            Op::RoundFloat { dst, src } => put!(dst, Value::Float(float!(src).round())),
            Op::LtFloat { dst, a, b } => put!(dst, Value::Bool(float!(a) < float!(b))),
            Op::EqFloat { dst, a, b } => put!(dst, Value::Bool(float!(a) == float!(b))),
            Op::NeFloat { dst, a, b } => put!(dst, Value::Bool(float!(a) != float!(b))),
            Op::Jump { target } => {
                frame.pc = target;
                tick!();
            }
            Op::JumpIf { cond, target } => {
                if boolean!(cond) {
                    frame.pc = target;
                    tick!();
                }
            }
            Op::JumpUnless { cond, target } => {
                if !boolean!(cond) {
                    frame.pc = target;
                    tick!();
                }
            }
            Op::Call {
                dst,
                func,
                first,
                argc,
            } => {
                if fiber.frames.len() == MAX_FRAMES {
                    fail!(StackOverflow, "stack overflow");
                }
                *fiber
                    .frames
                    .last_mut()
                    .expect("a runnable fiber has a frame") = frame;
                let callee = &functions[func as usize];
                let base = fiber.regs.len();
                let args = frame.base as usize + usize::from(first);
                fiber
                    .regs
                    .extend_from_within(args..args + usize::from(argc));
                fiber
                    .regs
                    .resize(base + usize::from(callee.registers), Value::Nil);
                allocate!(usize::from(callee.registers) * REGISTER);
                frame = Frame {
                    func,
                    pc: 0,
                    base: base as u32,
                    ret: dst,
                };
                fiber.frames.push(frame);
                sync!();
                tick!();
            }
            Op::Ret { src } => {
                let value = mem::take(&mut reg!(src));
                let ret = frame.ret;
                fiber.frames.pop();
                shrink(fiber, frame.base as usize);
                match fiber.frames.last() {
                    None => leave!(ended(
                        fiber,
                        &module.records,
                        &functions[frame.func as usize],
                        frame.pc - 1,
                        &value
                    )),
                    Some(caller) => frame = *caller,
                }
                sync!();
                reg!(ret) = value;
            }
            Op::Async {
                dst,
                func,
                first,
                argc,
            } => {
                let start = frame.base as usize + usize::from(first);
                let args = export_all!(start, argc);
                let Some(id) = ctx.start(
                    &loaded,
                    func,
                    &args,
                    fiber.context.clone(),
                    fiber.budget.clone(),
                    &fiber.run,
                ) else {
                    // Every task slot is in use: wait for one, then try again.
                    frame.pc -= 1;
                    fiber.rerun = true;
                    suspend!(Exit::TaskSlot)
                };

                reg!(dst) = Value::Task(id);
            }
            Op::Await { dst, task } => {
                interrupt_point!(frame.pc - 1);
                let id = match &reg!(task) {
                    Value::Task(id) => *id,
                    v => fail!(TypeError, "expected task, found {}", v.type_name()),
                };
                match ctx.poll(&fiber.run, id) {
                    Awaited::Ready(Ok(value)) => {
                        collect_if_due!();
                        import!(dst, value);
                    }
                    Awaited::Ready(Err(error)) => throw!(
                        frame.pc - 1,
                        Exception {
                            value: error.value,
                            message: format!(
                                "{}: awaited task failed: {}",
                                location!(frame.pc - 1),
                                error.message
                            ),
                        }
                    ),
                    Awaited::Gone => fail!(AlreadyAwaited, "task already awaited"),
                    Awaited::Pending(task) => {
                        frame.pc -= 1;
                        fiber.rerun = true;
                        suspend!(Exit::Await(task))
                    }
                }
            }
            Op::CallHost {
                dst,
                host,
                first,
                argc,
            } => {
                // The fiber runs this instruction again once the call is answered
                // (or the VM is interrupted), finding its pending call.
                let Some((id, task)) = fiber.host_call.take() else {
                    let start = frame.base as usize + usize::from(first);
                    let args = export_all!(start, argc);
                    let (id, task) = ctx.call_host(&loaded, host, args, fiber.context.as_ref());
                    fiber.host_call = Some((id, task.clone()));
                    frame.pc -= 1;
                    fiber.rerun = true;
                    suspend!(Exit::Await(task))
                };
                let result = task.lock().unwrap().result.take();
                match result {
                    Some(Ok(value)) => {
                        ctx.forget(id);
                        collect_if_due!();
                        import!(dst, value);
                        if let Value::Str(s) = &reg!(dst) {
                            allocate!(s.len());
                        }
                    }
                    Some(Err(error)) => {
                        ctx.forget(id);
                        throw!(
                            frame.pc - 1,
                            Exception {
                                value: error.value,
                                message: format!("{}: {}", location!(frame.pc - 1), error.message),
                            }
                        )
                    }
                    None => {
                        let limited = fiber
                            .budget
                            .as_ref()
                            .is_some_and(|b| b.exceeded().is_some());
                        if limited || (ctx.shared.interrupted() && !fiber.signaled) {
                            ctx.forget(id);
                            interrupt_point!(frame.pc - 1);
                        }
                        fiber.host_call = Some((id, task.clone()));
                        frame.pc -= 1;
                        fiber.rerun = true;
                        suspend!(Exit::Await(task))
                    }
                }
            }
            Op::Throw { src } => {
                let value = reg!(src).clone();
                // Rethrowing what a handler caught keeps the original description.
                let exception = match fiber.caught.take() {
                    Some(caught) if caught.value == value => caught,
                    _ => Exception {
                        message: format!("{}: throw {value}", location!(frame.pc - 1)),
                        value,
                    },
                };
                throw!(frame.pc - 1, exception)
            }
        }
    }
}

/// The error a fiber ends with on exceeding a limit at instruction `at` of
/// `function`. Out of line, like `fault`, to keep the interpreter loop small.
#[cold]
#[inline(never)]
fn limit_error(fiber: &Fiber, function: &Function, at: u32) -> Exception {
    let location = function.location(at);
    match &fiber.budget {
        Some(b) => b.failure(&location),
        None => Exception {
            value: Value::Error(ErrorKind::LimitExceeded),
            message: format!("{location}: fuel limit exceeded"),
        },
    }
}

/// How a fiber ends when its first frame returns `value` from instruction
/// `at` of `function`: the result leaves the fiber, so it can't stay in its
/// heap. Out of line: it runs once per fiber.
#[inline(never)]
fn ended(
    fiber: &Fiber,
    records: &[RecordDef],
    function: &Function,
    at: u32,
    value: &Value,
) -> Exit {
    let room = fiber.budget.as_ref().and_then(|b| b.room());
    match fiber.heap.export(value, records, room) {
        Ok(result) => Exit::Done(result),
        Err(Unexportable::TooLarge(bytes)) => {
            if let Some(b) = &fiber.budget {
                b.exceed_memory(bytes);
            }
            Exit::Error(limit_error(fiber, function, at))
        }
        Err(Unexportable::Invalid(error)) => Exit::Error(Exception {
            value: Value::Error(ErrorKind::ValueError),
            message: format!("{}: {error}", function.location(at)),
        }),
    }
}

/// A typed instruction found a register of another type: a verifier bug.
/// The worker turns the panic into an InternalError for this fiber.
#[cold]
#[inline(never)]
fn wrong_type(r: u16, actual: &str, wanted: &str) -> ! {
    panic!("verifier error: r{r} is {actual}, not {wanted}")
}

/// The exception for a fault in the instruction just run. Out of line, like
/// `raise`, to keep the interpreter loop small.
#[cold]
#[inline(never)]
fn fault(
    functions: &[Function],
    func: u32,
    at: u32,
    kind: ErrorKind,
    message: fmt::Arguments,
) -> Exception {
    Exception {
        value: Value::Error(kind),
        message: format!("{}: {message}", functions[func as usize].location(at)),
    }
}

/// Reports `op`, about to run in `frame`, to the VM's tracer, with the values
/// of the registers it reads: `[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`.
#[inline(never)]
fn trace(ctx: &Ctx, fiber: &Fiber, frame: Frame, op: &Op) {
    let program = &fiber.program.module;
    let fiber_kind = if fiber.is_task() { "task" } else { "run" };
    let mut line = format!(
        "[{fiber_kind} {}] {} {}: ",
        fiber.id, program.functions[frame.func as usize].name, frame.pc
    );
    crate::text::write_op(&mut line, program, op);
    let mut reads = Vec::new();
    let args = op.args();
    for (i, (name, arg)) in op.fields().iter().zip(&args).enumerate() {
        let Arg::Reg(r) = *arg else { continue };
        let count = match (*name, args.get(i + 1), op) {
            ("dst", ..) => 0,
            ("first", _, Op::NewRecord { record, .. }) => {
                program.records[*record as usize].fields.len()
            }
            ("first", Some(Arg::Count(n)), Op::NewMap { .. }) => 2 * usize::from(*n),
            ("first", Some(Arg::Count(n)), _) => usize::from(*n),
            _ => 1,
        };
        reads.extend((0..count).map(|k| usize::from(r) + k));
    }
    for (i, r) in reads.iter().enumerate() {
        line.push_str(if i == 0 { " ; " } else { " " });
        let value = &fiber.regs[frame.base as usize + r];
        let value = match value {
            Value::Ref(_) => fiber
                .heap
                .export(value, &program.records, Some(TRACED))
                .unwrap_or(value.clone()),
            _ => value.clone(),
        };
        let shown = match &value {
            Value::Str(s) => format!("{:?}", s.as_str()),
            value => value.to_string(),
        };
        let _ = write!(line, "r{r}={}", clip(&shown));
    }
    if let Some(trace) = &ctx.shared.trace {
        trace(&line);
    }
}

/// The most a traced register's value is copied to show it.
const TRACED: usize = 4096;

/// `text`, cut to 60 characters so one register can't flood a trace line.
fn clip(text: &str) -> String {
    match text.char_indices().nth(60) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// Drops the registers above `len`, giving their memory back to the budget.
fn shrink(fiber: &mut Fiber, len: usize) {
    if let Some(budget) = &fiber.budget {
        budget.release((fiber.regs.len() - len) * REGISTER);
    }
    fiber.regs.truncate(len);
}

/// Finds the innermost handler for instruction `at` of `frame`, popping frames
/// that have none. On success the handler's frame is current and returned.
/// `LimitExceeded` and `Deadlock` are never caught.
#[cold]
#[inline(never)]
fn unwind(
    fiber: &mut Fiber,
    functions: &[Function],
    mut frame: Frame,
    mut at: u32,
    exception: Exception,
) -> Result<Frame, Exception> {
    if matches!(
        exception.value,
        Value::Error(ErrorKind::LimitExceeded | ErrorKind::Deadlock)
    ) {
        return Err(exception);
    }
    loop {
        let function = &functions[frame.func as usize];
        if let Some(handler) = function
            .handlers
            .iter()
            .find(|h| h.start <= at && at < h.end)
        {
            fiber.regs[frame.base as usize + usize::from(handler.reg)] = exception.value.clone();
            fiber.caught = Some(exception);
            frame.pc = handler.target;
            *fiber
                .frames
                .last_mut()
                .expect("an unwinding fiber has a frame") = frame;
            return Ok(frame);
        }
        fiber.frames.pop();
        shrink(fiber, frame.base as usize);
        match fiber.frames.last() {
            None => return Err(exception),
            Some(caller) => {
                frame = *caller;
                at = frame.pc - 1;
            }
        }
    }
}
