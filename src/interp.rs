use std::fmt;
use std::fmt::Write;
use std::mem;
use std::sync::Arc;

use crate::fiber::{Fiber, Frame, Task};
use crate::heap::{Key, Object, Unexportable};
use crate::limits::{FuelMode, REGISTER};
use crate::program::{Arg, Function, Op, RecordDef};
use crate::scheduler::{Awaited, Ctx};
use crate::value::{ErrorKind, Exception, Value};
use indexmap::IndexMap;

/// Fuel a worker reserves from the run's pool at a time.
const RESERVE: u32 = 40_000;
/// Jumps and calls taken, and errors caught, by a fiber before it yields its
/// worker. Counting these instead of instructions keeps the instruction loop
/// free of a counter, which would cost a register.
const TICKS: u32 = 4_000;
const MAX_FRAMES: usize = 10_000;

const OFF: u8 = 0;
const INSTRUCTIONS: u8 = 1;
const CONTROL_FLOW: u8 = 2;

pub enum Exit {
    Yield,
    /// Waiting in `task.start` for a free task slot.
    TaskSlot,
    Await(Arc<Task>),
    Done(Value),
    Error(Exception),
}

/// Runs `fiber` for one slice using the VM's trace and fuel settings.
pub fn run(fiber: &mut Fiber, ctx: &Ctx) -> Exit {
    match (ctx.shared.trace.is_some(), ctx.shared.fuel_mode) {
        (false, None) => execute::<false, OFF>(fiber, ctx),
        (false, Some(FuelMode::Instructions)) => execute::<false, INSTRUCTIONS>(fiber, ctx),
        (false, Some(FuelMode::ControlFlow)) => execute::<false, CONTROL_FLOW>(fiber, ctx),
        (true, None) => execute::<true, OFF>(fiber, ctx),
        (true, Some(FuelMode::Instructions)) => execute::<true, INSTRUCTIONS>(fiber, ctx),
        (true, Some(FuelMode::ControlFlow)) => execute::<true, CONTROL_FLOW>(fiber, ctx),
    }
}

/// Specializes the instruction loop for tracing and fuel so the usual path
/// with both disabled needs neither check inside the loop.
fn execute<const TRACE: bool, const MODE: u8>(fiber: &mut Fiber, ctx: &Ctx) -> Exit {
    // Held here, not borrowed from `fiber`, which the loop changes.
    let loaded = fiber.program.clone();
    let module = &loaded.module;
    let functions = &module.functions;
    let strings = &module.strings;
    let mut frame = *fiber.frames.last().expect("a runnable fiber has a frame");
    let mut code: &[Op] = &functions[frame.func as usize].code;
    let mut costs: &[u32] = if MODE == INSTRUCTIONS {
        &loaded.costs[frame.func as usize]
    } else {
        &[]
    };
    let mut ticks = TICKS;
    // The current frame's registers. Refreshed by `sync!` whenever the frame
    // changes or the registers move, so `reg!` needn't go through `fiber`.
    let mut window: *mut Value = fiber.regs[frame.base as usize..].as_mut_ptr();
    macro_rules! sync {
        () => {
            code = &functions[frame.func as usize].code;
            if MODE == INSTRUCTIONS {
                costs = &loaded.costs[frame.func as usize];
            }
            window = fiber.regs[frame.base as usize..].as_mut_ptr();
        };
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
    /// frame and continues at the handler if there is one.
    macro_rules! throw {
        ($at:expr, $exception:expr) => {{
            let exception = $exception;
            match unwind(fiber, functions, frame, $at, exception) {
                Ok(handler) => {
                    frame = handler;
                    sync!();
                    pay!();
                    pay_event!(frame.pc);
                    // A loop that only throws and catches still yields.
                    ticks -= 1;
                    if ticks == 0 {
                        suspend!(Exit::Yield)
                    }
                    continue;
                }
                Err(exception) => return Exit::Error(exception),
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
        ($at:expr) => {{ return Exit::Error(limit_error(fiber, &functions[frame.func as usize], $at)) }};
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
    macro_rules! collect {
        () => {
            fiber
                .heap
                .collect(&fiber.regs, fiber.caught.as_ref().map(|e| &e.value))
        };
    }
    /// Collects garbage when the heap has grown enough, before an
    /// instruction can create values that are still outside its roots.
    macro_rules! collect_if_due {
        () => {
            if fiber.heap.due() {
                let freed = collect!();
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
            let mut bytes = $bytes;
            if let Some(b) = &fiber.budget {
                if !b.fits(bytes) {
                    let freed = collect!();
                    // Collection can also free some of the growth that has
                    // yet to be charged, so account for the net change.
                    if freed > bytes {
                        b.release(freed - bytes);
                    }
                    bytes = bytes.saturating_sub(freed);
                }
                if !b.allocate(bytes) {
                    limit!(frame.pc - 1)
                }
            }
        }};
    }
    /// Counts a string the instruction made in `dst` until it is freed.
    macro_rules! string {
        ($dst:expr) => {
            if fiber.heap.counts_strings
                && let Value::Str(s) = &reg!($dst)
            {
                let s = s.clone();
                let bytes = fiber.heap.string(&s);
                charge!(bytes);
                collect_if_due!();
            }
        };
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
            return $exit;
        }};
    }
    /// Counts a jump or call toward yielding, checking for an interrupt or
    /// exceeded limit when it does.
    macro_rules! tick {
        () => {
            pay!();
            pay_event!(frame.pc);
            ticks -= 1;
            if ticks == 0 {
                interrupt_point!(frame.pc);
                suspend!(Exit::Yield)
            }
        };
    }

    /// Jumps to `target` if `taken`, else goes on to the next block.
    macro_rules! branch {
        ($taken:expr, $target:expr) => {
            if $taken {
                frame.pc = $target;
                tick!();
            } else {
                pay!();
            }
        };
    }

    if fiber
        .budget
        .as_ref()
        .is_some_and(|b| b.exceeded().is_some())
    {
        limit!(frame.pc);
    }
    // Check before resuming an instruction, including a parked host call.
    let mut caught = false;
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
                fiber.entered = false;
                if MODE == CONTROL_FLOW {
                    fiber.task_start_paid = false;
                }
                caught = true;
            }
            Err(exception) => return Exit::Error(exception),
        }
    }
    let budget = if MODE != OFF {
        fiber.budget.clone()
    } else {
        None
    };
    let fuel = budget
        .as_ref()
        .and_then(|budget| budget.fuel_slice(RESERVE));
    macro_rules! charge_fuel {
        ($units:expr, $at:expr) => {
            if let Some(fuel) = &fuel
                && !fuel.charge($units)
            {
                limit!($at)
            }
        };
    }
    /// Prepays the instructions in the block the fiber is entering.
    macro_rules! pay {
        () => {
            if MODE == INSTRUCTIONS {
                charge_fuel!(u64::from(costs[frame.pc as usize]), frame.pc);
            }
        };
    }
    macro_rules! pay_event {
        ($at:expr) => {
            if MODE == CONTROL_FLOW {
                charge_fuel!(1, $at);
            }
        };
    }
    if MODE == INSTRUCTIONS && !fiber.entered {
        fiber.entered = true;
        pay!();
    }
    if caught {
        pay_event!(frame.pc);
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
                string!(dst);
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
                if !matches!(reg!(src), Value::Str(_)) {
                    reg!(dst) = match reg!(src) {
                        Value::Ref(_) => Value::Str(Arc::new(export!(&reg!(src)).to_string())),
                        ref v => v.to_str(),
                    };
                    string!(dst);
                } else {
                    reg!(dst) = reg!(src).clone();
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
            Op::AndInt { dst, a, b } => put!(dst, Value::Int(int!(a) & int!(b))),
            Op::OrInt { dst, a, b } => put!(dst, Value::Int(int!(a) | int!(b))),
            Op::XorInt { dst, a, b } => put!(dst, Value::Int(int!(a) ^ int!(b))),
            Op::NotInt { dst, src } => put!(dst, Value::Int(!int!(src))),
            Op::ShlInt { dst, a, b } => {
                let count = int!(b);
                if count < 0 {
                    fail!(ValueError, "negative shift count");
                }
                put!(dst, Value::Int(shl(int!(a), count)))
            }
            Op::ShrInt { dst, a, b } => {
                let count = int!(b);
                if count < 0 {
                    fail!(ValueError, "negative shift count");
                }
                put!(dst, Value::Int(shr(int!(a), count)))
            }
            Op::AndIntConst { dst, a, value } => put!(dst, Value::Int(int!(a) & value)),
            Op::OrIntConst { dst, a, value } => put!(dst, Value::Int(int!(a) | value)),
            Op::XorIntConst { dst, a, value } => put!(dst, Value::Int(int!(a) ^ value)),
            // Loading rejects a negative constant count.
            Op::ShlIntConst { dst, a, value } => put!(dst, Value::Int(shl(int!(a), value))),
            Op::ShrIntConst { dst, a, value } => put!(dst, Value::Int(shr(int!(a), value))),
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
            Op::FloorFloat { dst, src } => put!(dst, Value::Float(float!(src).floor())),
            Op::CeilFloat { dst, src } => put!(dst, Value::Float(float!(src).ceil())),
            Op::LtFloat { dst, a, b } => put!(dst, Value::Bool(float!(a) < float!(b))),
            Op::EqFloat { dst, a, b } => put!(dst, Value::Bool(float!(a) == float!(b))),
            Op::NeFloat { dst, a, b } => put!(dst, Value::Bool(float!(a) != float!(b))),
            Op::Jump { target } => {
                frame.pc = target;
                tick!();
            }
            Op::JumpIf { cond, target } => branch!(boolean!(cond), target),
            Op::JumpUnless { cond, target } => branch!(!boolean!(cond), target),
            Op::JumpLtInt { a, b, target } => branch!(int!(a) < int!(b), target),
            Op::JumpGeInt { a, b, target } => branch!(int!(a) >= int!(b), target),
            Op::JumpEqInt { a, b, target } => branch!(int!(a) == int!(b), target),
            Op::JumpNeInt { a, b, target } => branch!(int!(a) != int!(b), target),
            Op::JumpLtIntConst { a, value, target } => branch!(int!(a) < value, target),
            Op::JumpLeIntConst { a, value, target } => branch!(int!(a) <= value, target),
            Op::JumpGtIntConst { a, value, target } => branch!(int!(a) > value, target),
            Op::JumpGeIntConst { a, value, target } => branch!(int!(a) >= value, target),
            Op::JumpEqIntConst { a, value, target } => branch!(int!(a) == value, target),
            Op::JumpNeIntConst { a, value, target } => branch!(int!(a) != value, target),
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
                // Grown once, then the arguments copied into place.
                fiber
                    .regs
                    .resize_with(base + usize::from(callee.registers), || Value::Nil);
                for i in 0..usize::from(argc) {
                    let arg = fiber.regs[args + i].clone();
                    // A nil owns nothing, so forgetting it leaks nothing.
                    mem::forget(mem::replace(&mut fiber.regs[base + i], arg));
                }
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
                    None => {
                        return ended(
                            fiber,
                            &module.records,
                            &functions[frame.func as usize],
                            frame.pc - 1,
                            &value,
                        );
                    }
                    Some(caller) => frame = *caller,
                }
                sync!();
                put!(ret, value);
                pay!();
            }
            Op::Async {
                dst,
                func,
                first,
                argc,
            } => {
                if MODE == CONTROL_FLOW && !mem::take(&mut fiber.task_start_paid) {
                    charge_fuel!(1, frame.pc - 1);
                }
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
                    if MODE == CONTROL_FLOW {
                        fiber.task_start_paid = true;
                    }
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
                    pay_event!(frame.pc - 1);
                    let start = frame.base as usize + usize::from(first);
                    let args = export_all!(start, argc);
                    let (id, task) = ctx.call_host(
                        &loaded,
                        host,
                        args,
                        fiber.context.as_ref(),
                        fiber.budget.as_ref(),
                    );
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
        Ok(result) => {
            if let Some(budget) = &fiber.budget
                && budget.exceeded().is_some()
            {
                return Exit::Error(budget.failure(&function.location(at)));
            }
            Exit::Done(result)
        }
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
    // Dropping only what owns something: a register is usually a scalar,
    // and dropping each one is most of what returning costs.
    for value in &mut fiber.regs[len..] {
        if !value.is_scalar() {
            drop(mem::take(value));
        }
    }
    // SAFETY: every value past `len` is now a scalar, which owns nothing, so
    // not dropping them leaks nothing.
    unsafe { fiber.regs.set_len(len) }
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

/// `a << count` for a count of 0 or more, with bits shifted out lost.
fn shl(a: i64, count: i64) -> i64 {
    if count < 64 { a << count } else { 0 }
}

/// `a >> count` for a count of 0 or more, keeping the sign.
fn shr(a: i64, count: i64) -> i64 {
    a >> count.min(63)
}
