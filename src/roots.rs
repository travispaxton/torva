//! Finds where each function may collect garbage, and saves its roots there.
//!
//! The collector can't see WebAssembly's locals and operands, so the code puts
//! those that may be pointers on a stack in memory. That's only done where it
//! matters: at a loop that makes garbage or on entry to a recursive function
//! that does, once it's time to collect, and before a call of a function that
//! has one of those. A function that has none costs nothing more.
//!
//! Each function saves its roots from where the stack's top was on entry, and
//! sets the top after them. So nothing has to restore it, not even where an
//! error is caught.

use std::collections::{HashMap, HashSet};

use wasm_encoder::{BlockType, Instruction as I, ValType};

use crate::compile::{
    ADDRESS, COLLECT, DUE, Error, POINT, SAFEPOINT, STACK, TO_I64, TOP, WIDEN, check_size,
    is_garbage, mem,
};

/// A function whose code isn't final.
pub(crate) struct Code {
    pub params: Vec<ValType>,
    pub locals: Vec<ValType>,
    pub body: Vec<I<'static>>,
    /// Locals that are never pointers.
    pub plain: HashSet<u32>,
}

/// Each function's parameters and results, by its index.
pub(crate) type Signatures = Vec<(Vec<ValType>, Vec<ValType>)>;

/// A set of locals.
#[derive(Clone, PartialEq, Default)]
struct Set(Vec<u64>);

impl Set {
    fn insert(&mut self, i: u32) {
        let word = i as usize / 64;
        if self.0.len() <= word {
            self.0.resize(word + 1, 0);
        }
        self.0[word] |= 1 << (i % 64);
    }

    fn remove(&mut self, i: u32) {
        if let Some(word) = self.0.get_mut(i as usize / 64) {
            *word &= !(1 << (i % 64));
        }
    }

    fn add(&mut self, other: &Set) {
        if self.0.len() < other.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        for (word, more) in self.0.iter_mut().zip(&other.0) {
            *word |= more;
        }
    }

    fn iter(&self) -> impl Iterator<Item = u32> {
        let words = self.0.iter().enumerate();
        words.flat_map(|(i, &word)| {
            (0..64)
                .filter(move |bit| word >> bit & 1 != 0)
                .map(move |bit| i as u32 * 64 + bit)
        })
    }
}

/// Whether a call at `i` makes garbage itself. One whose result is only raised
/// doesn't, as the loop around it then ends or catches that, which it's rare to
/// do often.
fn makes_garbage(body: &[I], i: usize, base: u32) -> bool {
    matches!(body[i], I::Call(f) if is_garbage(f, base, body.get(i + 1)))
}

/// Adds what `functions`, numbered from `first`, need for collecting garbage,
/// giving whether any does. If one gets too long, gives which and the error.
pub(crate) fn add(
    functions: &mut [Code],
    first: u32,
    base: u32,
    signatures: &Signatures,
    stack: u32,
) -> Result<bool, (usize, Error)> {
    let callees: Vec<Vec<usize>> = functions
        .iter()
        .map(|f| {
            let calls = f.body.iter().filter_map(|i| match i {
                I::Call(f) => (*f).checked_sub(first).map(|f| f as usize),
                _ => None,
            });
            let calls: HashSet<_> = calls.filter(|f| *f < functions.len()).collect();
            calls.into_iter().collect()
        })
        .collect();
    let mut callers = vec![Vec::new(); functions.len()];
    for (f, callees) in callees.iter().enumerate() {
        for &callee in callees {
            callers[callee].push(f);
        }
    }
    // also those that call one of them
    let spread = |mut found: Vec<bool>| {
        let mut left: Vec<_> = (0..found.len()).filter(|f| found[*f]).collect();
        while let Some(f) = left.pop() {
            for &caller in &callers[f] {
                if !std::mem::replace(&mut found[caller], true) {
                    left.push(caller);
                }
            }
        }
        found
    };
    let garbage = spread(
        functions
            .iter()
            .map(|f| (0..f.body.len()).any(|i| makes_garbage(&f.body, i, base)))
            .collect(),
    );

    // those left once the ones that call no others are gone, again and again,
    // are recursive or call one that is
    let mut recursive = vec![true; functions.len()];
    let mut calls: Vec<_> = callees.iter().map(Vec::len).collect();
    let mut left: Vec<_> = (0..calls.len()).filter(|f| calls[*f] == 0).collect();
    while let Some(f) = left.pop() {
        recursive[f] = false;
        for &caller in &callers[f] {
            calls[caller] -= 1;
            if calls[caller] == 0 {
                left.push(caller);
            }
        }
    }

    let is_garbage_at = |body: &[I], i: usize| {
        makes_garbage(body, i, base)
            || matches!(body[i], I::Call(f)
                if f.checked_sub(first).and_then(|f| garbage.get(f as usize)) == Some(&true))
    };
    let ends: Vec<_> = functions.iter().map(|f| ends(&f.body)).collect();
    for (f, ends) in functions.iter_mut().zip(&ends) {
        // what's left of those that were removed, so that places stay the same
        let mut makes = vec![0_u32; f.body.len() + 1];
        for i in 0..f.body.len() {
            makes[i + 1] = makes[i] + is_garbage_at(&f.body, i) as u32;
        }
        for i in 1..f.body.len() {
            if matches!(f.body[i], SAFEPOINT) && makes[ends[i - 1]] == makes[i] {
                f.body[i] = I::Nop;
            }
        }
    }
    let collects = spread(
        functions
            .iter()
            .enumerate()
            .map(|(i, f)| {
                recursive[i] && garbage[i] || f.body.iter().any(|i| matches!(i, SAFEPOINT))
            })
            .collect(),
    );
    let mut size = 0;
    for (i, f) in functions.iter_mut().enumerate() {
        if collects[i] {
            let is_site = |i: &I| match i {
                SAFEPOINT => true,
                I::Call(f) => {
                    f.checked_sub(first).and_then(|f| collects.get(f as usize)) == Some(&true)
                }
                _ => false,
            };
            let sites: Vec<_> = f.body.iter().map(is_site).collect();
            save(
                f,
                &ends[i],
                &sites,
                recursive[i] && garbage[i],
                signatures,
                stack,
                size,
            )
            .map_err(|e| (i, e))?;
        }
        f.body.retain(|i| !matches!(i, I::Nop));
        check_size(f.body.len(), size).map_err(|e| (i, e))?;
        size += f.body.len();
    }
    Ok(collects.contains(&true))
}

/// For each instruction that starts a block, where that ends; for an `if` with
/// an `else` that's also at the `else`.
fn ends(body: &[I]) -> Vec<usize> {
    let mut ends = vec![0; body.len()];
    let mut open = Vec::new();
    for (i, instruction) in body.iter().enumerate() {
        match instruction {
            I::Block(_) | I::Loop(_) | I::If(_) | I::TryTable(..) => open.push(vec![i]),
            I::Else => {
                if let Some(starts) = open.last_mut() {
                    starts.push(i);
                }
            }
            I::End => {
                for start in open.pop().unwrap_or_default() {
                    ends[start] = i;
                }
            }
            _ => {}
        }
    }
    ends
}

/// The locals that may be read after each site, or by a handler of what it
/// raises.
fn live(body: &[I], ends: &[usize], sites: &[bool]) -> HashMap<usize, Set> {
    struct Open {
        /// Where it starts.
        start: usize,
        /// What's live where a branch to it goes.
        target: Set,
        /// What's live after it.
        after: Set,
    }
    let mut starts = vec![0; body.len()];
    for (start, &end) in ends.iter().enumerate() {
        if end != 0 && !matches!(body[start], I::Else) {
            starts[end] = start;
        }
    }
    let mut loops: HashMap<usize, Set> = HashMap::new();
    loop {
        let mut changed = false;
        let mut found = HashMap::new();
        let mut open: Vec<Open> = Vec::new();
        let mut live = Set::default();
        // the function's own end
        for (i, instruction) in body.iter().enumerate().rev().skip(1) {
            let target = |open: &[Open], label: u32| {
                let outer = open.len().checked_sub(1 + label as usize);
                outer.map(|at| open[at].target.clone()).unwrap_or_default()
            };
            match instruction {
                I::End => {
                    let start = starts[i];
                    let target = match body[start] {
                        I::Loop(_) => loops.get(&start).cloned().unwrap_or_default(),
                        _ => live.clone(),
                    };
                    open.push(Open {
                        start,
                        target,
                        after: live.clone(),
                    });
                }
                I::Else => {
                    if let Some(open) = open.last_mut() {
                        live = std::mem::replace(&mut open.after, live);
                    }
                }
                I::If(_) => {
                    if let Some(open) = open.pop() {
                        live.add(&open.after);
                    }
                }
                I::Loop(_) => {
                    open.pop();
                    if loops.get(&i) != Some(&live) {
                        loops.insert(i, live.clone());
                        changed = true;
                    }
                }
                I::Block(_) | I::TryTable(..) => {
                    open.pop();
                }
                I::Br(label) => live = target(&open, *label),
                I::BrIf(label) => live.add(&target(&open, *label)),
                I::Return | I::Unreachable => live = Set::default(),
                I::LocalGet(l) => live.insert(*l),
                I::LocalSet(l) | I::LocalTee(l) => live.remove(*l),
                I::Call(_) | SAFEPOINT => {
                    // each handler is for the block around its `try_table`
                    for (at, inner) in open.iter().enumerate().skip(1) {
                        if matches!(body[inner.start], I::TryTable(..)) {
                            live.add(&open[at - 1].target);
                        }
                    }
                    if sites[i] {
                        found.insert(i, live.clone());
                    }
                }
                _ => {}
            }
        }
        if !changed {
            return found;
        }
    }
}

/// A block that's open where an instruction is.
struct Block {
    /// How many operands are under it.
    height: usize,
    results: Vec<ValType>,
    /// The locals where it saved those operands that may be pointers.
    saved: Vec<(u32, ValType)>,
}

fn results(ty: &BlockType) -> Vec<ValType> {
    match ty {
        BlockType::Empty => Vec::new(),
        BlockType::Result(ty) => vec![*ty],
        // the only one is of a block that catches
        BlockType::FunctionType(_) => vec![ValType::I32; 2],
    }
}

/// Whether a value of that type may be a pointer: a dict's key or a caught
/// error is an i64 with one.
fn may_point(ty: ValType) -> bool {
    matches!(ty, ValType::I32 | ValType::I64 | ADDRESS)
}

/// The local for the operand at each height, of each type.
type Spare = HashMap<(usize, ValType), u32>;

/// Moves the operands from the first past `floor` that may be a pointer, if
/// it's under the top `keep`, to locals and back, giving the locals of those
/// that may be.
fn park(
    operands: &[ValType],
    keep: usize,
    floor: usize,
    types: &mut Vec<ValType>,
    spare: &mut Spare,
    out: &mut Vec<I>,
) -> Vec<(u32, ValType)> {
    let under = operands.len() - keep;
    let Some(from) = (floor..under).find(|&at| may_point(operands[at])) else {
        return Vec::new();
    };
    let locals: Vec<_> = (from..operands.len())
        .map(|at| {
            let local = *spare.entry((at, operands[at])).or_insert_with(|| {
                types.push(operands[at]);
                types.len() as u32 - 1
            });
            (local, operands[at])
        })
        .collect();
    out.extend(locals.iter().rev().map(|(l, _)| I::LocalSet(*l)));
    out.extend(locals.iter().map(|(l, _)| I::LocalGet(*l)));
    let saved = locals[..under - from].iter().copied();
    saved.filter(|(_, ty)| may_point(*ty)).collect()
}

/// Writes a function again, saving its roots at each site.
fn save(
    f: &mut Code,
    ends: &[usize],
    sites: &[bool],
    on_entry: bool,
    signatures: &Signatures,
    stack: u32,
    size: usize,
) -> Result<(), Error> {
    let live = live(&f.body, ends, sites);
    let mut before = vec![0_u32; sites.len() + 1];
    for (i, site) in sites.iter().enumerate() {
        before[i + 1] = before[i] + *site as u32;
    }
    let nparams = f.params.len() as u32;
    let mut types: Vec<_> = f.params.iter().chain(&f.locals).copied().collect();
    let top = types.len() as u32;
    types.push(ValType::I32);
    let mut spare = Spare::new();
    let mut most = 0;
    let mut out: Vec<I> = Vec::new();

    let mut operands: Vec<ValType> = Vec::new();
    let mut open: Vec<Block> = Vec::new();
    // how many blocks are open within one that can't be reached
    let mut dead = None;

    for (i, instruction) in std::mem::take(&mut f.body).into_iter().enumerate() {
        if let Some(inner) = &mut dead {
            match &instruction {
                I::Block(_) | I::Loop(_) | I::If(_) | I::TryTable(..) => *inner += 1,
                I::End if *inner > 0 => *inner -= 1,
                I::End | I::Else if *inner == 0 => {
                    dead = None;
                    if let Some(block) = open.last() {
                        operands.truncate(block.height);
                        if matches!(instruction, I::End) {
                            operands.extend(&block.results);
                            open.pop();
                        }
                    }
                }
                _ => {}
            }
            if !matches!(instruction, SAFEPOINT) {
                out.push(instruction);
            }
            continue;
        }

        check_size(out.len(), size)?;
        let floor = open.last().map_or(0, |b| b.height);

        if sites[i] {
            let keep = match &instruction {
                I::Call(f) => signatures[*f as usize].0.len(),
                _ => 0,
            };
            let mut code = Vec::new();
            let parked = park(&operands, keep, floor, &mut types, &mut spare, &mut out);
            let locals = live.get(&i).into_iter().flat_map(Set::iter);
            let locals: Vec<_> = locals
                .filter(|l| !f.plain.contains(l))
                .map(|l| (l, types[l as usize]))
                .filter(|(_, ty)| may_point(*ty))
                .collect();
            let outer = open.iter().flat_map(|b| b.saved.iter().copied());
            let mut n = 0;
            for (local, ty) in locals.into_iter().chain(outer).chain(parked) {
                code.extend([I::LocalGet(top), WIDEN, I::LocalGet(local)]);
                match ty {
                    ValType::I64 => code.push(I::I32WrapI64),
                    ADDRESS => code.extend([TO_I64, POINT]),
                    _ => {}
                }
                code.push(I::I32Store(mem(4 * n, 2)));
                n += 1;
            }
            most = n.max(most);
            let end = [I::LocalGet(top), I::I32Const(4 * n as i32), I::I32Add];
            if matches!(instruction, SAFEPOINT) {
                out.extend([I::GlobalGet(DUE), I::If(BlockType::Empty)]);
                out.extend(code);
                out.push(I::I32Const(stack as i32));
                out.extend(end);
                out.extend([I::Call(COLLECT), I::End]);
                continue;
            }
            out.extend(code);
            out.extend(end);
            out.push(I::GlobalSet(TOP));
        }

        match &instruction {
            I::Block(ty) | I::Loop(ty) | I::If(ty) | I::TryTable(ty, _) => {
                let condition = matches!(instruction, I::If(_)) as usize;
                let saved = if before[ends[i]] > before[i] {
                    park(
                        &operands, condition, floor, &mut types, &mut spare, &mut out,
                    )
                } else {
                    Vec::new()
                };
                operands.truncate(operands.len() - condition);
                open.push(Block {
                    height: operands.len(),
                    results: results(ty),
                    saved,
                });
            }
            I::Else => operands.truncate(floor),
            I::End => {
                open.pop();
            }
            I::Br(_) | I::Return | I::Unreachable => dead = Some(0),
            other => apply(other, &mut operands, &types, signatures),
        }
        out.push(instruction);
    }

    let mut start = vec![
        I::GlobalGet(TOP),
        I::LocalTee(top),
        I::I32Const((stack + STACK) as i32 - 4 * most as i32),
        I::I32GtU,
        I::If(BlockType::Empty),
        I::I32Const(0),
        I::I32Const(-1),
        I::Call(COLLECT),
        I::End,
    ];
    if on_entry {
        start.extend([I::GlobalGet(DUE), I::If(BlockType::Empty)]);
        let params = (0..nparams).filter(|p| !f.plain.contains(p));
        let params: Vec<_> = params.filter(|p| may_point(types[*p as usize])).collect();
        for (n, &p) in params.iter().enumerate() {
            start.extend([I::LocalGet(top), WIDEN, I::LocalGet(p)]);
            if types[p as usize] == ValType::I64 {
                start.push(I::I32WrapI64);
            }
            start.push(I::I32Store(mem(4 * n as u64, 2)));
        }
        most = most.max(params.len() as u64);
        start[2] = I::I32Const((stack + STACK) as i32 - 4 * most as i32);
        start.extend([
            I::I32Const(stack as i32),
            I::LocalGet(top),
            I::I32Const(4 * params.len() as i32),
            I::I32Add,
            I::Call(COLLECT),
            I::End,
        ]);
    }
    start.extend(out);
    f.body = start;
    f.locals = types.split_off(nparams as usize);
    Ok(())
}

/// What an instruction other than those that make blocks or leave them does to
/// the operands' types.
fn apply(
    instruction: &I,
    operands: &mut Vec<ValType>,
    locals: &[ValType],
    signatures: &Signatures,
) {
    use ValType::{F64, I32, I64};

    let (takes, gives): (usize, Option<ValType>) = match instruction {
        I::LocalGet(l) => (0, Some(locals[*l as usize])),
        I::LocalSet(_) | I::Drop | I::BrIf(_) | I::GlobalSet(_) => (1, None),
        I::LocalTee(_) | I::Nop => (0, None),
        I::GlobalGet(crate::compile::ERROR | crate::compile::MESSAGE) => (0, Some(I32)),
        I::Call(f) => {
            let (params, results) = &signatures[*f as usize];
            operands.truncate(operands.len() - params.len());
            operands.extend(results);
            return;
        }
        I::Select => {
            operands.truncate(operands.len() - 2);
            return;
        }
        I::I64MulWideS | I::I64MulWideU => (0, None),
        I::MemoryCopy { .. } => (3, None),
        I::I32Store(_) | I::I32Store8(_) | I::I64Store(_) | I::F64Store(_) => (2, None),
        I::I32Const(_) => (0, Some(I32)),
        I::I64Const(_) => (0, Some(I64)),
        I::F64Const(_) => (0, Some(F64)),
        I::I32Load(_) | I::I32Load8U(_) | I::I32Eqz | I::I32WrapI64 | I::I64Eqz => (1, Some(I32)),
        I::I64Load(_)
        | I::I64Load8U(_)
        | I::I64ExtendI32U
        | I::I64ExtendI32S
        | I::I64ReinterpretF64
        | I::I64TruncF64S => (1, Some(I64)),
        I::F64Load(_)
        | I::F64Abs
        | I::F64Neg
        | I::F64Trunc
        | I::F64Nearest
        | I::F64ConvertI64S
        | I::F64ReinterpretI64 => (1, Some(F64)),
        I::I32Add
        | I::I32Sub
        | I::I32Mul
        | I::I32And
        | I::I32Or
        | I::I32Xor
        | I::I32Shl
        | I::I32ShrU
        | I::I32Eq
        | I::I32Ne
        | I::I32LtS
        | I::I32LtU
        | I::I32GtS
        | I::I32GtU
        | I::I32LeS
        | I::I32GeS
        | I::I32GeU
        | I::I64Eq
        | I::I64Ne
        | I::I64LtS
        | I::I64LtU
        | I::I64GtS
        | I::I64GtU
        | I::I64LeS
        | I::I64LeU
        | I::I64GeS
        | I::I64GeU
        | I::F64Eq
        | I::F64Ne
        | I::F64Lt
        | I::F64Gt
        | I::F64Le
        | I::F64Ge => (2, Some(I32)),
        I::I64Add
        | I::I64Sub
        | I::I64Mul
        | I::I64DivS
        | I::I64RemS
        | I::I64And
        | I::I64Or
        | I::I64Xor
        | I::I64Shl
        | I::I64ShrS
        | I::I64ShrU => (2, Some(I64)),
        I::F64Add | I::F64Sub | I::F64Mul | I::F64Div | I::F64Copysign => (2, Some(F64)),
        other => match crate::compile::on_address(other) {
            Some(effect) => effect,
            None => unreachable!("functions don't use {other:?}"),
        },
    };
    operands.truncate(operands.len() - takes);
    operands.extend(gives);
}
