//! Infers the type of every register before every instruction, following
//! jumps, fallthrough and exception handlers until nothing changes, and
//! rejects a function whose typed instructions could see a wrong type. The
//! interpreter relies on this to skip type checks in typed instructions.

use crate::program::{Function, Op, Reg, Tables, Type};

type State = Vec<Type>;

/// The most register types the verifier keeps at once: one per register at
/// each instruction where paths meet. Bounds the memory loading takes.
const MAX_CELLS: usize = 1 << 22;

/// The most register types the verifier may copy or join in all. Bounds the
/// time loading takes.
const MAX_WORK: usize = 1 << 28;

pub fn verify(tables: &Tables, function: &Function) -> Result<(), String> {
    let Some(first) = function.params.len().checked_sub(function.defaults.len()) else {
        return Err("more defaults than parameters".into());
    };
    for (i, (param, value)) in function.params[first..]
        .iter()
        .zip(&function.defaults)
        .enumerate()
    {
        if !param.takes_default(value) {
            return Err(format!(
                "parameter {} of type {param} cannot default to {}",
                first + i,
                crate::text::default_text(value)
            ));
        }
    }
    // States are kept only where paths meet: the entry, jump and handler
    // targets, and after each jump, return or throw. Between those, each
    // instruction has only its predecessor's state.
    let code = &function.code;
    let mut meets = vec![false; code.len()];
    meets[0] = true;
    for (pc, op) in code.iter().enumerate() {
        if let Some(target) = op.branch() {
            meets[target as usize] = true;
        }
        if let Op::Jump { target } = *op {
            meets[target as usize] = true;
        }
        if (matches!(op, Op::Jump { .. } | Op::Ret { .. } | Op::Throw { .. })
            || op.branch().is_some())
            && pc + 1 < code.len()
        {
            meets[pc + 1] = true;
        }
    }
    for handler in &function.handlers {
        meets[handler.target as usize] = true;
    }
    let cells = meets.iter().filter(|&&m| m).count() * usize::from(function.registers);
    if cells > MAX_CELLS {
        return Err(format!(
            "too large to verify: {cells} register types to track, at most {MAX_CELLS}"
        ));
    }
    let mut entry = vec![Type::Nil; usize::from(function.registers)];
    for (register, param) in entry.iter_mut().zip(&function.params) {
        *register = param.clone();
    }
    let registers = usize::from(function.registers).max(1);
    let mut spent = 0;
    let mut spend = |units| {
        spent += units;
        if spent > MAX_WORK {
            Err(format!(
                "too large to verify: over {MAX_WORK} register types to check"
            ))
        } else {
            Ok(())
        }
    };
    // Start order and prefix maximum ends bound the candidate ranges.
    // Charge even a rejected candidate when an earlier range overlaps it.
    let mut handlers: Vec<_> = function.handlers.iter().collect();
    handlers.sort_unstable_by_key(|handler| handler.start);
    let mut max_end = 0;
    let ends: Vec<_> = handlers
        .iter()
        .map(|handler| {
            max_end = max_end.max(handler.end);
            max_end
        })
        .collect();
    let mut states: Vec<Option<State>> = vec![None; code.len()];
    let mut work = Vec::new();
    merge(&mut states, &mut work, 0, entry);
    while let Some(start) = work.pop() {
        spend(registers)?;
        let mut state = states[start]
            .clone()
            .expect("queued instructions have a state");
        let mut pc = start;
        loop {
            let first = ends.partition_point(|&end| end as usize <= pc);
            let last = handlers.partition_point(|handler| handler.start as usize <= pc);
            for handler in &handlers[first..last] {
                spend(1)?;
                if pc < handler.end as usize {
                    spend(registers)?;
                    let mut caught = state.clone();
                    caught[usize::from(handler.reg)] = Type::Error;
                    merge(&mut states, &mut work, handler.target as usize, caught);
                }
            }
            spend(registers)?;
            let op = code[pc];
            state = step(tables, function, &op, state)
                .map_err(|e| format!("instruction {pc} ({}): {e}", op.name()))?;
            if let Some(target) = op.branch() {
                merge(&mut states, &mut work, target as usize, state.clone());
                merge(&mut states, &mut work, pc + 1, state);
                break;
            }
            match op {
                Op::Ret { .. } | Op::Throw { .. } => break,
                Op::Jump { target } => {
                    merge(&mut states, &mut work, target as usize, state);
                    break;
                }
                _ if meets[pc + 1] => {
                    merge(&mut states, &mut work, pc + 1, state);
                    break;
                }
                _ => pc += 1,
            }
        }
    }
    Ok(())
}

/// Joins `state` into what is known before instruction `pc`, queueing it if that changed.
fn merge(states: &mut [Option<State>], work: &mut Vec<usize>, pc: usize, state: State) {
    match &mut states[pc] {
        None => {
            states[pc] = Some(state);
            work.push(pc);
        }
        Some(known) => {
            let mut changed = false;
            for (old, new) in known.iter_mut().zip(&state) {
                let joined = old.join(new);
                if joined != *old {
                    *old = joined;
                    changed = true;
                }
            }
            if changed {
                work.push(pc);
            }
        }
    }
}

/// The state after `op`, given the state before it.
fn step(tables: &Tables, function: &Function, op: &Op, mut s: State) -> Result<State, String> {
    let t = |s: &State, r: Reg| s[usize::from(r)].clone();
    let require = |s: &State, r: Reg, wanted: &Type| {
        let actual = &s[usize::from(r)];
        if actual == wanted {
            Ok(())
        } else {
            Err(format!("r{r} is {actual}, not {wanted}"))
        }
    };
    let arguments = |s: &State, name: &str, params: &[Type], returns: &Type, first: Reg| {
        for (i, param) in params.iter().enumerate() {
            let actual = &s[usize::from(first) + i];
            if !actual.fits(param) {
                return Err(format!("argument {i} of {name} is {actual}, not {param}"));
            }
        }
        Ok(returns.clone())
    };
    let function_call = |s: &State, func: u32, first: Reg| {
        let callee = &tables.functions[func as usize];
        arguments(s, &callee.name, &callee.params, &callee.returns, first)
    };
    let fits = |s: &State, r: Reg, slot: &Type| {
        let actual = &s[usize::from(r)];
        if actual.fits(slot) {
            Ok(())
        } else {
            Err(format!("r{r} is {actual}, not {slot}"))
        }
    };
    // Changing an object needs its exact type: storing through `any` could put
    // a value of the wrong type where typed code expects another.
    let changeable = |s: &State, r: Reg| {
        let actual = t(s, r);
        match actual {
            Type::List(_) | Type::Map(..) | Type::Record(..) => Ok(actual),
            _ => Err(format!(
                "r{r} is {actual}, not a list, map or record of known type"
            )),
        }
    };
    let (dst, result) = match *op {
        Op::LoadInt { dst, .. } => (dst, Type::Int),
        Op::LoadBool { dst, .. } => (dst, Type::Bool),
        Op::LoadNil { dst } => (dst, Type::Nil),
        Op::LoadError { dst, .. } => (dst, Type::Error),
        Op::LoadFloat { dst, .. } => (dst, Type::Float),
        Op::LoadString { dst, .. } => (dst, Type::Str),
        Op::Move { dst, src } => (dst, t(&s, src)),
        Op::Add { dst, a, b } => (dst, arithmetic(&t(&s, a), &t(&s, b), true)),
        Op::Sub { dst, a, b }
        | Op::Mul { dst, a, b }
        | Op::Div { dst, a, b }
        | Op::Rem { dst, a, b } => (dst, arithmetic(&t(&s, a), &t(&s, b), false)),
        Op::Neg { dst, src } => match t(&s, src) {
            numeric @ (Type::Int | Type::Float) => (dst, numeric),
            _ => (dst, Type::Any),
        },
        Op::Eq { dst, .. } | Op::Ne { dst, .. } | Op::Lt { dst, .. } | Op::Not { dst, .. } => {
            (dst, Type::Bool)
        }
        Op::ToInt { dst, .. } | Op::Length { dst, .. } => (dst, Type::Int),
        Op::ToFloat { dst, .. } => (dst, Type::Float),
        Op::ToStr { dst, .. } => (dst, Type::Str),
        Op::AddInt { dst, a, b }
        | Op::SubInt { dst, a, b }
        | Op::MulInt { dst, a, b }
        | Op::DivInt { dst, a, b }
        | Op::RemInt { dst, a, b }
        | Op::AndInt { dst, a, b }
        | Op::OrInt { dst, a, b }
        | Op::XorInt { dst, a, b }
        | Op::ShlInt { dst, a, b }
        | Op::ShrInt { dst, a, b } => {
            require(&s, a, &Type::Int)?;
            require(&s, b, &Type::Int)?;
            (dst, Type::Int)
        }
        Op::NegInt { dst, src } | Op::NotInt { dst, src } => {
            require(&s, src, &Type::Int)?;
            (dst, Type::Int)
        }
        Op::LtInt { dst, a, b } | Op::EqInt { dst, a, b } | Op::NeInt { dst, a, b } => {
            require(&s, a, &Type::Int)?;
            require(&s, b, &Type::Int)?;
            (dst, Type::Bool)
        }
        Op::AddFloat { dst, a, b }
        | Op::SubFloat { dst, a, b }
        | Op::MulFloat { dst, a, b }
        | Op::DivFloat { dst, a, b }
        | Op::RemFloat { dst, a, b } => {
            require(&s, a, &Type::Float)?;
            require(&s, b, &Type::Float)?;
            (dst, Type::Float)
        }
        Op::NegFloat { dst, src }
        | Op::RoundFloat { dst, src }
        | Op::FloorFloat { dst, src }
        | Op::CeilFloat { dst, src } => {
            require(&s, src, &Type::Float)?;
            (dst, Type::Float)
        }
        Op::LtFloat { dst, a, b } | Op::EqFloat { dst, a, b } | Op::NeFloat { dst, a, b } => {
            require(&s, a, &Type::Float)?;
            require(&s, b, &Type::Float)?;
            (dst, Type::Bool)
        }
        Op::AddIntConst { dst, a, .. }
        | Op::SubIntConst { dst, a, .. }
        | Op::MulIntConst { dst, a, .. }
        | Op::DivIntConst { dst, a, .. }
        | Op::RemIntConst { dst, a, .. }
        | Op::AndIntConst { dst, a, .. }
        | Op::OrIntConst { dst, a, .. }
        | Op::XorIntConst { dst, a, .. }
        | Op::ShlIntConst { dst, a, .. }
        | Op::ShrIntConst { dst, a, .. } => {
            require(&s, a, &Type::Int)?;
            (dst, Type::Int)
        }
        Op::LtIntConst { dst, a, .. }
        | Op::GtIntConst { dst, a, .. }
        | Op::EqIntConst { dst, a, .. }
        | Op::NeIntConst { dst, a, .. } => {
            require(&s, a, &Type::Int)?;
            (dst, Type::Bool)
        }
        Op::NewList {
            dst,
            item,
            first,
            count,
        } => {
            let item = &tables.types[item as usize];
            for i in 0..count {
                fits(&s, first + i, item)?;
            }
            (dst, Type::List(Box::new(item.clone())))
        }
        Op::NewMap {
            dst,
            key,
            value,
            first,
            count,
        } => {
            let (key, value) = (&tables.types[key as usize], &tables.types[value as usize]);
            if !key.is_key() {
                return Err(format!("{key} cannot be a map key"));
            }
            for i in 0..count {
                fits(&s, first + 2 * i, key)?;
                fits(&s, first + 2 * i + 1, value)?;
            }
            (
                dst,
                Type::Map(Box::new(key.clone()), Box::new(value.clone())),
            )
        }
        Op::NewRecord { dst, record, first } => {
            let def = &tables.records[record as usize];
            for (i, (_, field)) in def.fields.iter().enumerate() {
                fits(&s, first + i as Reg, field)?;
            }
            (dst, Type::Record(record, def.name.as_str().into()))
        }
        Op::Get { dst, object, key } => match t(&s, object) {
            Type::List(item) => {
                require(&s, key, &Type::Int)?;
                (dst, *item)
            }
            Type::Map(k, v) => {
                fits(&s, key, &k)?;
                (dst, *v)
            }
            Type::Any => (dst, Type::Any),
            other => return Err(format!("cannot index {other}")),
        },
        Op::Set { object, key, value } => {
            match changeable(&s, object)? {
                Type::List(item) => {
                    require(&s, key, &Type::Int)?;
                    fits(&s, value, &item)?;
                }
                Type::Map(k, v) => {
                    fits(&s, key, &k)?;
                    fits(&s, value, &v)?;
                }
                other => return Err(format!("cannot index {other}")),
            }
            return Ok(s);
        }
        Op::Field { dst, object, index } => match t(&s, object) {
            Type::Record(record, name) => {
                let fields = &tables.records[record as usize].fields;
                let (_, field) = fields
                    .get(usize::from(index))
                    .ok_or_else(|| format!("{name} has no field {index}"))?;
                (dst, field.clone())
            }
            Type::Any => (dst, Type::Any),
            other => return Err(format!("{other} has no fields")),
        },
        Op::SetField {
            object,
            index,
            value,
        } => {
            let Type::Record(record, name) = changeable(&s, object)? else {
                return Err(format!("r{object} is not a record"));
            };
            let (_, field) = tables.records[record as usize]
                .fields
                .get(usize::from(index))
                .ok_or_else(|| format!("{name} has no field {index}"))?;
            fits(&s, value, field)?;
            return Ok(s);
        }
        Op::Append { list, value } => {
            let Type::List(item) = changeable(&s, list)? else {
                return Err(format!("r{list} is not a list"));
            };
            fits(&s, value, &item)?;
            return Ok(s);
        }
        Op::Pop { dst, list } => match t(&s, list) {
            Type::List(item) => (dst, *item),
            Type::Any => (dst, Type::Any),
            other => return Err(format!("cannot pop from {other}")),
        },
        Op::Has { dst, map, key } => {
            match t(&s, map) {
                Type::Map(k, _) => fits(&s, key, &k)?,
                Type::Any => {}
                other => return Err(format!("{other} is not a map")),
            }
            (dst, Type::Bool)
        }
        Op::Unwrap { dst, src, result } => {
            let result = &tables.types[result as usize];
            let actual = t(&s, src);
            let fits = match &actual {
                Type::Optional(value) => **value == *result,
                Type::Nil => true,
                actual => actual == result,
            };
            if !fits || Type::optional(result.clone()).is_none() {
                return Err(format!("r{src} is {actual}, not {result} or nil"));
            }
            (dst, result.clone())
        }
        Op::Log { level, message } => {
            if usize::from(level) >= crate::scheduler::Level::ALL.len() {
                return Err(format!("unknown log level {level}"));
            }
            fits(&s, message, &Type::Str)?;
            return Ok(s);
        }
        Op::Remove { map, key } => {
            match t(&s, map) {
                Type::Map(k, _) => fits(&s, key, &k)?,
                Type::Any => {}
                other => return Err(format!("{other} is not a map")),
            }
            return Ok(s);
        }
        Op::Keys { dst, map } => match t(&s, map) {
            Type::Map(k, _) => (dst, Type::List(k)),
            Type::Any => (dst, Type::List(Box::new(Type::Any))),
            other => return Err(format!("{other} is not a map")),
        },
        Op::Jump { .. } | Op::JumpIf { .. } | Op::JumpUnless { .. } => return Ok(s),
        Op::JumpLtInt { a, b, .. }
        | Op::JumpGeInt { a, b, .. }
        | Op::JumpEqInt { a, b, .. }
        | Op::JumpNeInt { a, b, .. } => {
            require(&s, a, &Type::Int)?;
            require(&s, b, &Type::Int)?;
            return Ok(s);
        }
        Op::JumpLtIntConst { a, .. }
        | Op::JumpLeIntConst { a, .. }
        | Op::JumpGtIntConst { a, .. }
        | Op::JumpGeIntConst { a, .. }
        | Op::JumpEqIntConst { a, .. }
        | Op::JumpNeIntConst { a, .. } => {
            require(&s, a, &Type::Int)?;
            return Ok(s);
        }
        Op::Call {
            dst, func, first, ..
        } => (dst, function_call(&s, func, first)?),
        Op::Async {
            dst, func, first, ..
        } => (dst, Type::Task(Box::new(function_call(&s, func, first)?))),
        Op::CallHost {
            dst, host, first, ..
        } => {
            let callee = &tables.imports[host as usize];
            (
                dst,
                arguments(&s, &callee.name, &callee.params, &callee.returns, first)?,
            )
        }
        Op::Await { dst, task } => match t(&s, task) {
            Type::Task(result) => (dst, *result),
            _ => (dst, Type::Any),
        },
        Op::Ret { src } => {
            let actual = t(&s, src);
            if !actual.fits(&function.returns) {
                return Err(format!("returns {actual}, not {}", function.returns));
            }
            return Ok(s);
        }
        // Only errors are thrown, so a handler's register always holds an error.
        Op::Throw { src } => {
            require(&s, src, &Type::Error)?;
            return Ok(s);
        }
    };
    s[usize::from(dst)] = result;
    Ok(s)
}

/// The result type of a general arithmetic instruction.
fn arithmetic(a: &Type, b: &Type, joins_strings: bool) -> Type {
    match (a, b) {
        (Type::Int, Type::Int) => Type::Int,
        (Type::Int | Type::Float, Type::Int | Type::Float) => Type::Float,
        (Type::Str, Type::Str) if joins_strings => Type::Str,
        _ => Type::Any,
    }
}
