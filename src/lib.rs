//! Compiles a restricted, statically typed subset of Python to WebAssembly
//! and runs it sandboxed in Wasmtime.
//!
//! ```
//! let runtime = torva::Runtime::new(torva::Limits::default())?;
//! let program = runtime.load("def double(x: int) -> int:\n    return x * 2\n")?;
//! let result = runtime.call(&program, "double", &[torva::Value::Int(21)])?;
//! assert_eq!(result, torva::Value::Int(42));
//! # Ok::<(), wasmtime::Error>(())
//! ```

mod compile;
mod component;
mod constants;
mod decimal;
mod errors;
mod exceptions;
mod format;
mod generics;
mod heap;
mod host;
mod nesting;
#[cfg(feature = "python")]
mod python;
mod roots;
pub mod text;
pub mod time;
mod value;

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::future::poll_fn;
use std::hash::{BuildHasher, RandomState};
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::{Duration, Instant, SystemTime};

use async_io::Timer;
use cpu_time::ThreadTime;
use rayon::{ThreadPool, ThreadPoolBuilder};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use wasmtime::{
    Config, Engine, EngineWeak, Error, Func, Instance, InstancePre, Linker, Module, OptLevel,
    ResourceLimiter, Result, Store, Trap, UpdateDeadline, Val,
};
use wasmtime_wasi::WasiCtxBuilder;
use wasmtime_wasi::p1::WasiP1Ctx;
use wasmtime_wasi::p2::pipe::MemoryOutputPipe;

pub use compile::{Class, Hole, Record, Shape, Type};
pub use decimal::{Decimal, ParseDecimalError};
pub use exceptions::ExceptionClass;
pub use host::{Function, Host, Param, Returns};

const TICK: Duration = Duration::from_millis(10);
/// The most printed output a call can log.
const OUTPUT_BYTES: usize = 1 << 20;
/// The most WebAssembly a function can have for Cranelift to optimize its
/// program. Beyond this, the time that takes grows with the square of it.
const OPTIMIZED_BYTES: usize = 64 << 10;

/// Why a program didn't compile.
#[derive(Debug)]
pub struct CompileError {
    pub message: String,
    /// Where the problem is, unless it's in what the host passed.
    pub span: Option<Span>,
}

/// Part of a program, from its first character to just past its last. Lines
/// and columns count from 1, and columns count characters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
}

/// Where a source's lines start.
struct Lines<'a> {
    source: &'a str,
    starts: Vec<usize>,
    /// How many characters start before each `BLOCK` bytes, so that a place in
    /// a long line is quick to find.
    characters: Vec<usize>,
}

const BLOCK: usize = 64;

fn characters(bytes: &[u8]) -> usize {
    // UTF-8's other bytes are 0b10xxxxxx
    bytes.iter().filter(|b| **b & 0xc0 != 0x80).count()
}

impl<'a> Lines<'a> {
    fn new(source: &'a str) -> Self {
        // a line ends in `\n`, `\r\n` or `\r`
        let is_end = |&(i, c): &(usize, char)| {
            c == '\n' || c == '\r' && source.as_bytes().get(i + 1) != Some(&b'\n')
        };
        let ends = source.char_indices().filter(is_end);
        let starts = std::iter::once(0).chain(ends.map(|(i, _)| i + 1)).collect();
        let mut before = 0;
        let mut counts = vec![0];
        for block in source.as_bytes().chunks(BLOCK) {
            before += characters(block);
            counts.push(before);
        }
        Lines {
            source,
            starts,
            characters: counts,
        }
    }

    /// How many characters there are before a byte.
    fn characters_before(&self, at: usize) -> usize {
        let block = at / BLOCK;
        self.characters[block] + characters(&self.source.as_bytes()[block * BLOCK..at])
    }

    /// The span of a range of bytes.
    fn span(&self, bytes: std::ops::Range<usize>) -> Span {
        let place = |at: usize| {
            let line = self.starts.partition_point(|start| *start <= at);
            let start = self.characters_before(self.starts[line - 1]);
            (line, self.characters_before(at) - start + 1)
        };
        let ((line, column), (end_line, end_column)) = (place(bytes.start), place(bytes.end));
        Span {
            line,
            column,
            end_line,
            end_column,
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(span) = self.span {
            write!(f, "line {}: ", span.line)?;
        }
        f.write_str(&self.message)
    }
}

impl std::error::Error for CompileError {}

/// What an editor can show about a program.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Analysis {
    /// In the order they start, a longer one before those within it.
    pub expressions: Vec<Expression>,
    /// Those it can use: the host's, then its own.
    pub classes: Vec<Class>,
}

/// An expression, or a name that's given a value, and its type as Python
/// writes it. Where a function is named, that's its signature, such as
/// `(x: int) -> str`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Expression {
    pub span: Span,
    pub ty: String,
}

/// Finds the types in a program. It can be incomplete or wrong, as it is while
/// it's being typed: what that leaves unknown isn't included. `load_with` says
/// what's wrong. The only errors here are about what `host` holds.
pub fn analyze(source: &str, host: &Host) -> std::result::Result<Analysis, CompileError> {
    let notes = compile::analyze(source, host).map_err(|e| CompileError {
        message: e.message,
        span: None,
    })?;
    Ok(described(source, notes))
}

/// `analyze` for a program that's to be a component, given what `component` is.
/// What it imports is among the classes, with its functions as static methods. The
/// only errors here are about the WIT: whether the program fits it isn't checked.
pub fn analyze_component(source: &str, wit: &str, given: &Component) -> Result<Analysis> {
    let linked = Linked::new(wit, given)?;
    let notes = compile::analyze(source, &linked.host).map_err(|e| Error::msg(e.message))?;
    Ok(described(source, notes))
}

fn described(source: &str, notes: compile::Notes) -> Analysis {
    let lines = Lines::new(source);
    let mut types: Vec<_> = notes.types.into_iter().collect();
    types.sort_by_key(|((start, end), _)| (*start, std::cmp::Reverse(*end)));
    let expressions = types.into_iter().map(|((start, end), ty)| Expression {
        span: lines.span(start as usize..end as usize),
        ty,
    });
    Analysis {
        expressions: expressions.collect(),
        classes: notes.classes,
    }
}

/// Arguments that don't match the function's parameters, or a host
/// function's result that doesn't match its type.
#[derive(Debug)]
pub struct ArgumentError(pub String);

impl fmt::Display for ArgumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ArgumentError {}

/// An error the program raised and didn't catch, such as a `KeyError`, or one
/// that a host function raises for it to catch.
#[derive(Debug)]
pub struct Exception {
    /// The name of its class: one that's built in, or of `Program::exceptions`.
    pub kind: String,
    /// What Python's `str` gives of it, which for a `KeyError` is its key's
    /// `repr`.
    pub message: String,
}

impl fmt::Display for Exception {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for Exception {}

/// A value passed into or returned from a program. A dict keeps its items
/// in order.
#[derive(Clone, PartialEq, Debug)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    /// Microseconds since 1970-01-01 00:00 UTC.
    DateTime(i64),
    /// Microseconds.
    TimeDelta(i64),
    /// Days since 1970-01-01.
    Date(i64),
    Decimal(Decimal),
    None,
    /// An instance of the named record, its fields in the record's order.
    Record(String, Vec<Value>),
    /// A record that the host has tagged. A program sees just the record, and
    /// doesn't see the tag, but when that object comes back from it, changed or
    /// not, so does its tag. One the program makes has none.
    Tagged(Tag, Box<Value>),
    /// A t-string, which only goes from a program to the host.
    Template(Template),
}

/// Anything of the host's, to know a record by. Tags are equal if they are
/// clones of one.
#[derive(Clone)]
pub struct Tag(Arc<dyn Any + Send + Sync>);

impl Tag {
    pub fn new(tag: impl Any + Send + Sync) -> Self {
        Tag(Arc::new(tag))
    }

    /// What the tag was made with, if that's a `T`.
    pub fn get<T: Any>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

impl PartialEq for Tag {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Tag(..)")
    }
}

/// A t-string's text and values, as in Python's `string.templatelib`.
#[derive(Clone, PartialEq, Debug)]
pub struct Template {
    /// The text around the values, so one more than there are of them.
    pub strings: Vec<String>,
    pub interpolations: Vec<Interpolation>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Interpolation {
    pub value: Value,
    /// The value's expression, as written.
    pub expression: String,
    /// The `r` of `{x!r}`. Nothing has applied it or `format_spec`.
    pub conversion: Option<char>,
    pub format_spec: String,
}

/// The most memory that programs have unless their limit is over it, as using
/// more makes them slower.
const NARROW: usize = 4 << 30;

/// The most memory a program can have.
const WIDE: usize = NARROW << compile::UNITS;

/// What each call may use. A call that runs past `timeout` traps with an
/// interrupt; one that needs over `memory` bytes fails as out of memory, and
/// its result may take no more than that in the host. `memory` can be at most
/// 32 GiB. Programs loaded with a limit over 4 GiB run slower.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub timeout: Duration,
    /// The most time it may spend running, if that's limited too. That leaves
    /// out what it spends waiting, as for a core when many calls run at once.
    pub cpu_timeout: Option<Duration>,
    pub memory: usize,
    /// The most calls a runtime has at once, running or suspended. A call also
    /// counts toward the capacity of the runtime that loaded its program.
    /// More wait their turn, which their `timeout` includes. On Linux, each
    /// reserves address space of 4 times `memory`, or 16 GiB if that's more,
    /// and a process on x86-64 has 128 TiB.
    pub calls: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            timeout: Duration::from_secs(5),
            cpu_timeout: None,
            memory: 256 << 20,
            calls: 1000,
        }
    }
}

/// Finds the WIT's interface that a program imports, by its module and name, or
/// says why it can't. `None` is for what isn't there.
pub type Resolve = dyn Fn(&str, &str) -> std::result::Result<Option<String>, String> + Send + Sync;

/// How a program and a WIT go together to make a component.
#[derive(Clone, Default)]
pub struct Component {
    /// The world that it's for, which can be left out if the WIT has only one.
    pub world: Option<String>,
    /// The WIT's functions for some of those that a program's protocols declare,
    /// as in `("Database.insert", "orders.insert")`, or with a call's types,
    /// `("Database.insert(list[Order])", "orders.insert")`, for a function that has
    /// a parameter that's a union. Others are in the interface with the protocol's
    /// name.
    pub imports: Vec<(String, String)>,
    /// The interfaces that some of a program's classes are exported as, as in
    /// `("Text", "text-tools")`. Others need the interface's name.
    pub exports: Vec<(String, String)>,
    /// What the WIT's types with these names are in a program: a str, `Decimal`,
    /// date or datetime. Each has to be a string, or a record with only one.
    pub types: Vec<(String, Type)>,
    /// What `from module import name` means, for modules that aren't Torva's own.
    /// It's called as the program is compiled.
    pub resolve: Option<Arc<Resolve>>,
}

impl fmt::Debug for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Component")
            .field("world", &self.world)
            .field("imports", &self.imports)
            .field("exports", &self.exports)
            .field("types", &self.types)
            .finish_non_exhaustive()
    }
}

/// A WIT's world, and what a program for it can use.
struct Linked {
    world: Arc<component::World>,
    host: Host,
    /// The WIT's functions for what the program imported.
    named: Arc<Mutex<Vec<(String, String)>>>,
}

impl Linked {
    fn new(wit: &str, given: &Component) -> Result<Self> {
        let world = component::World::read(wit, given.world.as_deref(), given.types.clone());
        let world = Arc::new(world.map_err(unfit)?);
        let named = Arc::new(Mutex::new(Vec::new()));
        let resolver = given.resolve.clone().map(|resolve| {
            let (world, named) = (world.clone(), named.clone());
            host::Resolver(Arc::new(move |module: &str, name: &str| {
                let Some(interface) = resolve(module, name)? else {
                    return Ok(None);
                };
                let mut functions = Vec::new();
                for (function, wit) in world.functions(&interface, name)? {
                    let mut named = named.lock().unwrap_or_else(|e| e.into_inner());
                    named.push((function.name.clone(), wit));
                    functions.push(function);
                }
                Ok(Some(functions))
            }))
        });
        let host = Host {
            imports: true,
            resolver,
            ..Host::default()
        };
        Ok(Linked { world, host, named })
    }
}

fn unfit(e: component::Error) -> Error {
    match e {
        component::Error::Program(message) => CompileError {
            message,
            span: None,
        }
        .into(),
        component::Error::Wit(message) => Error::msg(message),
    }
}

/// Compiles Python source to a WebAssembly component that has the functions which
/// a world in `wit` exports. It includes all that it needs, and so can run without
/// Torva.
///
/// An interface that the world exports is a class with its functions as static
/// methods. The static methods of a protocol that no class is based on are
/// functions that the component imports, as are those of what
/// `Component::resolve` finds.
pub fn component(source: &str, wit: &str, given: &Component) -> Result<Vec<u8>> {
    let linked = Linked::new(wit, given)?;
    let (wasm, _) = compile::compile(source, &linked.host, false).map_err(|e| CompileError {
        message: e.message,
        span: e.at.map(|at| Lines::new(source).span(at.into())),
    })?;
    let named = linked.named.lock().unwrap_or_else(|e| e.into_inner());
    let mut named = named.clone();
    named.extend(given.imports.iter().cloned());
    component::encode(&wasm, &linked.world, &named, &given.exports).map_err(unfit)
}

/// Functions a program must define, each with the parameter and return types
/// given.
#[derive(Clone, Debug, Default)]
pub struct Protocol {
    functions: Vec<(String, Vec<Type>, Type)>,
}

impl Protocol {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn function(
        mut self,
        name: &str,
        params: impl IntoIterator<Item = Type>,
        ret: Type,
    ) -> Self {
        self.functions
            .push((name.into(), params.into_iter().collect(), ret));
        self
    }
}

/// A mismatch between a program and its required protocol, host functions, or
/// host record layouts.
#[derive(Debug)]
pub struct ProtocolError(pub String);

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProtocolError {}

fn signature(params: &[Type], ret: &Type) -> String {
    let params: Vec<_> = params.iter().map(Type::to_string).collect();
    format!("({}) -> {ret}", params.join(", "))
}

/// Checks the module's memory layout and returns the size of its largest function.
fn wasm_layout(wasm: &[u8]) -> Result<usize> {
    use wasmparser::{Payload, TypeRef};

    let read_error = |e: wasmparser::BinaryReaderError| Error::msg(e.to_string());
    let mut largest = 0;
    let mut has_memory = false;
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        match payload.map_err(read_error)? {
            Payload::ImportSection(imports) => {
                for import in imports.into_imports() {
                    if !matches!(
                        import.map_err(read_error)?.ty,
                        TypeRef::Func(_) | TypeRef::FuncExact(_)
                    ) {
                        return Err(Error::msg("a Torva module can only import functions"));
                    }
                }
            }
            Payload::MemorySection(memories) => {
                for memory in memories {
                    if has_memory || memory.map_err(read_error)?.shared {
                        return Err(Error::msg("a Torva module requires one unshared memory"));
                    }
                    has_memory = true;
                }
            }
            Payload::TableSection(tables) if tables.count() != 0 => {
                return Err(Error::msg("a Torva module cannot define tables"));
            }
            Payload::CodeSectionEntry(body) => largest = largest.max(body.as_bytes().len()),
            _ => {}
        }
    }
    if !has_memory {
        return Err(Error::msg("a Torva module requires one unshared memory"));
    }
    Ok(largest)
}

/// A compiled program, ready to call any number of times.
pub struct Program {
    wasm: Vec<u8>,
    pre: InstancePre<State>,
    /// For calls that can be suspended.
    pre_async: InstancePre<State>,
    ticker: Arc<Ticker>,
    instances: Arc<Semaphore>,
    functions: HashMap<String, compile::Sig>,
    records: Vec<Arc<Record>>,
    shared: Arc<host::Shared>,
}

impl Program {
    /// Checks that the program defines each of the protocol's functions with
    /// exactly its types.
    pub fn satisfies(&self, protocol: &Protocol) -> std::result::Result<(), ProtocolError> {
        let problems: Vec<_> = protocol
            .functions
            .iter()
            .filter_map(|(name, params, ret)| match self.functions.get(name) {
                None => Some(format!("missing `{name}{}`", signature(params, ret))),
                Some(sig) if sig.params != *params || sig.ret != *ret => Some(format!(
                    "`{name}` is {}, not {}",
                    signature(&sig.params, &sig.ret),
                    signature(params, ret)
                )),
                Some(_) => None,
            })
            .collect();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(ProtocolError(problems.join("; ")))
        }
    }

    /// The records the program was loaded with, then those it defines.
    pub fn records(&self) -> &[Arc<Record>] {
        &self.records
    }

    /// The exceptions besides those built in: those the program was loaded with,
    /// then those it defines, each after what it's based on.
    pub fn exceptions(&self) -> &[ExceptionClass] {
        self.shared.exceptions.all()
    }

    /// The program's WebAssembly binary, which `Runtime::load_wasm` loads.
    pub fn to_wasm(&self) -> &[u8] {
        &self.wasm
    }

    /// The program's WebAssembly text, which `Runtime::load_wat` loads.
    pub fn to_wat(&self) -> Result<String> {
        wasmprinter::print_bytes(&self.wasm).map_err(|e| Error::msg(e.to_string()))
    }
}

struct State {
    /// Set up by the first use, as most calls need none.
    wasi: Option<WasiP1Ctx>,
    stdout: MemoryOutputPipe,
    now: Duration,
    /// The most bytes its memory may have, and a value the host reads may take
    /// there.
    memory: usize,
    handles: Option<heap::Handles>,
    space: heap::Space,
    /// How much longer the call may run.
    left: Arc<dyn Fn() -> Duration + Send + Sync>,
    /// What its dicts hash keys with, which no one else may know.
    seed: [u64; 2],
    shared: Arc<host::Shared>,
    raised: host::Raised,
    /// The tags of the host's records, by their addresses, until those are
    /// freed.
    tags: HashMap<usize, Tag>,
}

impl State {
    fn check_time(&self) -> Result<()> {
        if (self.left)().is_zero() {
            return Err(Trap::Interrupt.into());
        }
        Ok(())
    }
}

impl ResourceLimiter for State {
    fn memory_growing(&mut self, _: usize, desired: usize, _: Option<usize>) -> Result<bool> {
        // the stack isn't the program's, and is hardly ever used
        if desired > self.memory.saturating_add(self.shared.stack) {
            return Err(value::OutOfMemory.into());
        }
        Ok(true)
    }

    fn memory_grow_failed(&mut self, _: Error) -> Result<()> {
        Err(value::OutOfMemory.into())
    }

    fn table_growing(&mut self, _: usize, _: usize, _: Option<usize>) -> Result<bool> {
        Ok(false)
    }
}

type Logger = Box<dyn Fn(&str) + Send + Sync>;

/// Makes native code from WebAssembly.
struct Compiler {
    engine: Engine,
    linker: Linker<State>,
    /// For calls that can be suspended.
    linker_async: Linker<State>,
}

impl Compiler {
    fn new(optimize: OptLevel, limits: &Limits) -> Result<Self> {
        let memory = limits.memory;
        let mut config = Config::new();
        config.epoch_interruption(true);
        config.wasm_memory64(true);
        config.wasm_gc(false);
        if memory > NARROW {
            // a memory that outgrows this is copied
            config.memory_reservation(memory as u64 + compile::STACK as u64);
        }
        // they don't work in a forked child
        config.macos_use_mach_ports(false);
        // elsewhere it's no faster
        #[cfg(target_os = "linux")]
        {
            let mut pool = wasmtime::PoolingAllocationConfig::new();
            pool.total_core_instances(limits.calls)
                .total_stacks(limits.calls)
                .total_tables(limits.calls)
                .total_gc_heaps(limits.calls)
                // each call has its own and one for exceptions
                .total_memories(limits.calls.saturating_mul(2))
                .max_memory_size(if memory > NARROW {
                    memory + compile::STACK as usize
                } else {
                    NARROW
                })
                .linear_memory_keep_resident(1 << 20)
                .pagemap_scan(wasmtime::Enabled::Auto);
            config.allocation_strategy(pool);
        }
        config.cranelift_opt_level(optimize);
        if !matches!(optimize, OptLevel::None) {
            config.compiler_inlining(wasmtime::Inlining::Yes);
        }
        let engine = Engine::new(&config);
        #[cfg(target_os = "linux")]
        let engine = engine.map_err(|e| {
            e.context(format!(
                "can't reserve address space for {} calls: share one runtime, or lower \
                 `calls`, or `memory` if it's over 4 GiB",
                limits.calls
            ))
        });
        let engine = engine?;
        let (mut linker, mut linker_async) = (Linker::new(&engine), Linker::new(&engine));
        fn wasi(state: &mut State) -> &mut WasiP1Ctx {
            state.wasi.get_or_insert_with(|| {
                WasiCtxBuilder::new()
                    .stdout(state.stdout.clone())
                    .wall_clock(time::FrozenClock(state.now))
                    .build_p1()
            })
        }
        wasmtime_wasi::p1::add_to_linker_sync(&mut linker, wasi)?;
        wasmtime_wasi::p1::add_to_linker_async(&mut linker_async, wasi)?;
        host::add_to_linker(&mut linker)?;
        host::add_to_linker_async(&mut linker_async)?;
        for linker in [&mut linker, &mut linker_async] {
            value::add_to_linker(linker)?;
            format::add_to_linker(linker)?;
            time::add_to_linker(linker)?;
            decimal::add_to_linker(linker)?;
            heap::add_to_linker(linker)?;
        }
        Ok(Compiler {
            engine,
            linker,
            linker_async,
        })
    }
}

/// The time a call has taken, including processor time across its threads.
struct Clock {
    start: Instant,
    times: Mutex<Times>,
}

#[derive(Default)]
struct Times {
    /// What it took before it was last suspended.
    before: Duration,
    /// The thread's time when it last started or resumed.
    since: Duration,
}

impl Clock {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            times: Mutex::default(),
        }
    }

    fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    fn times(&self) -> std::sync::MutexGuard<'_, Times> {
        self.times.lock().expect("nothing panics with it")
    }

    fn resume(&self) {
        self.times().since = ThreadTime::now().as_duration();
    }

    fn pause(&self) {
        let ran = self.ran();
        self.times().before = ran;
    }

    fn measure<T>(&self, run: impl FnOnce() -> T) -> T {
        self.resume();
        let result = run();
        self.pause();
        result
    }

    /// What it has taken, if it's running on this thread.
    fn ran(&self) -> Duration {
        let Times { before, since } = *self.times();
        before + ThreadTime::now().as_duration().saturating_sub(since)
    }
}

/// A call that's being made.
struct Checked<'a> {
    name: &'a str,
    sig: &'a compile::Sig,
    /// With the defaults of those left out.
    args: Vec<&'a Value>,
    /// Since 1970.
    now: Duration,
}

/// A call's places with the runtime that calls it and the one that loaded it.
struct Slot {
    _caller: OwnedSemaphorePermit,
    _instance: OwnedSemaphorePermit,
}

/// The error of a call that timed out before its turn.
fn no_turn() -> Error {
    Error::from(Trap::Interrupt).context("the call timed out while it waited for its turn")
}

/// Says plainly why a call ended, where Wasmtime gives a backtrace of the
/// WebAssembly. The `Trap` can still be had from the error.
fn explained(e: Error) -> Error {
    let (trap, message) = match e.downcast_ref::<Trap>() {
        Some(trap @ Trap::Interrupt) => (*trap, "the call timed out"),
        Some(trap @ Trap::StackOverflow) => (*trap, "the program recursed too deeply"),
        _ => return e,
    };
    Error::from(trap).context(message)
}

/// Blocks the thread until `future` is done, or no time is `left`.
fn wait<T>(future: impl Future<Output = T>, left: impl Fn() -> Duration) -> Option<T> {
    struct Unpark(Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(done) = future.as_mut().poll(&mut Context::from_waker(&waker)) {
            return Some(done);
        }
        match left() {
            Duration::ZERO => return None,
            left => std::thread::park_timeout(left),
        }
    }
}

struct Call<'a> {
    name: &'a str,
    sig: &'a compile::Sig,
    /// With the defaults of those left out.
    args: Vec<&'a Value>,
    store: Store<State>,
    stdout: MemoryOutputPipe,
    logger: Option<&'a Logger>,
    /// Dropped after the store, whose room the next call takes.
    _slot: Slot,
}

impl Call<'_> {
    /// Passes the arguments to the function.
    fn enter(&mut self, instance: &Instance) -> Result<(Func, Vec<Val>)> {
        self.store.data().check_time()?;
        let handles = heap::Handles::new(|name| instance.get_export(&mut self.store, name))?;
        self.store.data_mut().handles = Some(handles);
        heap::start(&mut self.store)?;
        let mut guest = value::Guest::new(&mut self.store)?;
        guest.seed(instance)?;
        let args = (self.args.iter().zip(&self.sig.params))
            .map(|(arg, ty)| guest.lower(ty, arg))
            .collect::<Result<_>>()?;
        let func = instance.get_func(&mut self.store, self.name);
        self.store.data().check_time()?;
        Ok((func.expect("every def is exported"), args))
    }

    /// Takes what the function returned or raised.
    fn leave(&mut self, ran: Result<()>, result: Val) -> Result<Value> {
        match ran {
            Ok(()) => {
                self.store.data().check_time()?;
                let value = value::Guest::new(&mut self.store)?.lift(&self.sig.ret, result)?;
                self.store.data().check_time()?;
                Ok(value)
            }
            Err(e) if e.is::<wasmtime::ThrownException>() => {
                self.store.data().check_time()?;
                Err(value::Guest::new(&mut self.store)?.exception()?)
            }
            // without where in the WebAssembly it happened
            Err(e) => Err(if let Some(e) = e.downcast_ref::<value::OutOfMemory>() {
                (*e).into()
            } else if let Some(e) = e.downcast_ref::<value::ReprTooLong>() {
                (*e).into()
            } else {
                e
            }),
        }
    }
}

impl Drop for Call<'_> {
    /// Logs what it printed, however it ended.
    fn drop(&mut self) {
        if let Some(logger) = self.logger {
            let printed = self.stdout.contents();
            let kept = if printed.len() > OUTPUT_BYTES {
                // not within a character
                let starts = |i: &usize| printed[*i] & 0xc0 != 0x80;
                (0..=OUTPUT_BYTES).rev().find(starts).unwrap_or(0)
            } else {
                printed.len()
            };
            String::from_utf8_lossy(&printed[..kept])
                .lines()
                .for_each(logger);
            if kept < printed.len() {
                logger("[output past 1 MiB was dropped]");
            }
        }
    }
}

/// Advances the engines' epochs, which is how calls know that time passes.
struct Ticker {
    engines: [EngineWeak; 2],
    /// The one whose thread does it, as a forked child has only the thread that
    /// forked.
    process: AtomicU32,
}

impl Ticker {
    /// Starts the thread, if this process has none.
    fn start(&self) {
        let process = std::process::id();
        if self.process.swap(process, Ordering::Relaxed) == process {
            return;
        }
        let engines = self.engines.clone();
        std::thread::spawn(move || {
            let mut next = Instant::now();
            // until neither is left, and no program of theirs
            while engines
                .iter()
                .filter_map(|weak| weak.upgrade())
                .map(|engine| engine.increment_epoch())
                .count()
                > 0
            {
                // waking late mustn't add up, so the ticks it missed follow at
                // once; calls check the time itself when they see one
                next += TICK;
                std::thread::sleep(next.saturating_duration_since(Instant::now()));
            }
        });
    }
}

/// The process that made the first runtime.
static FIRST_PROCESS: OnceLock<u32> = OnceLock::new();

/// Makes native code, on several threads. A forked child doesn't have those of
/// rayon's global pool, and would wait for them forever, so it gets its own.
fn native(engine: &Engine, wasm: &[u8]) -> Result<Module> {
    static FORKED: Mutex<Option<(u32, Arc<ThreadPool>)>> = Mutex::new(None);
    let process = std::process::id();
    if FIRST_PROCESS.get() == Some(&process) {
        return Module::new(engine, wasm);
    }
    let pool = {
        let mut forked = FORKED.lock().expect("nothing panics with it");
        match &*forked {
            Some((owner, pool)) if *owner == process => pool.clone(),
            _ => {
                let pool = Arc::new(ThreadPoolBuilder::new().build()?);
                // the parent's is never dropped, as its threads aren't here
                std::mem::forget(forked.replace((process, pool.clone())));
                pool
            }
        }
    };
    pool.install(|| Module::new(engine, wasm))
}

pub struct Runtime {
    optimizing: Compiler,
    /// For programs with a function over `OPTIMIZED_BYTES`.
    plain: Compiler,
    ticker: Arc<Ticker>,
    limits: Limits,
    /// One for each call there can be at once.
    slots: Arc<Semaphore>,
    /// One for each active instance of a program loaded here, across callers.
    instances: Arc<Semaphore>,
    logger: Option<Logger>,
}

impl Runtime {
    pub fn new(limits: Limits) -> Result<Self> {
        if limits.memory > WIDE {
            return Err(Error::msg("the memory limit can be at most 32 GiB"));
        }
        if limits.calls == 0 {
            return Err(Error::msg("the limit of calls must be at least 1"));
        }
        let optimizing = Compiler::new(OptLevel::Speed, &limits)?;
        let plain = Compiler::new(OptLevel::None, &limits)?;
        FIRST_PROCESS.get_or_init(std::process::id);
        let ticker = Arc::new(Ticker {
            engines: [optimizing.engine.weak(), plain.engine.weak()],
            process: AtomicU32::new(0),
        });
        ticker.start();
        Ok(Runtime {
            optimizing,
            plain,
            ticker,
            limits,
            slots: Arc::new(Semaphore::new(limits.calls as usize)),
            instances: Arc::new(Semaphore::new(limits.calls as usize)),
            logger: None,
        })
    }

    /// Sends each line a call prints to `logger` once the call ends, whether
    /// or not it succeeded. Past 1 MiB, the rest is dropped and a last line
    /// says so. Without a logger, all printed output is dropped.
    pub fn with_logger(mut self, logger: impl Fn(&str) + Send + Sync + 'static) -> Self {
        self.logger = Some(Box::new(logger));
        self
    }

    /// Compiles Python source to native code through WebAssembly.
    pub fn load(&self, source: &str) -> Result<Program> {
        self.load_with(source, &Host::default())
    }

    /// Compiles Python source that can use what `host` holds.
    pub fn load_with(&self, source: &str, host: &Host) -> Result<Program> {
        let (wasm, _) =
            compile::compile(source, host, self.limits.memory > NARROW).map_err(|e| {
                CompileError {
                    message: e.message,
                    span: e.at.map(|at| Lines::new(source).span(at.into())),
                }
            })?;
        self.load_wasm_with(&wasm, host)
    }

    /// Loads a trusted WebAssembly binary in Torva's format, as produced by
    /// `Program::to_wasm`. Use `load_wasm_with` to supply host functions or
    /// records, and `load` for untrusted source.
    pub fn load_wasm(&self, wasm: &[u8]) -> Result<Program> {
        self.load_wasm_with(wasm, &Host::default())
    }

    /// Loads a trusted Torva binary with host functions and records. Function
    /// signatures and any supplied record layouts must match the binary's.
    pub fn load_wasm_with(&self, wasm: &[u8], host: &Host) -> Result<Program> {
        let largest = wasm_layout(wasm)?;
        let compile::Signatures {
            records,
            exceptions,
            functions,
            calls,
            templates,
        } = compile::signatures(wasm).map_err(Error::msg)?;
        let known: compile::Records = records
            .iter()
            .map(|r| (r.name.clone(), r.clone()))
            .collect();
        for record in &host.records {
            if let Some(expected) = known.get(&record.name)
                && record != expected
            {
                return Err(ProtocolError(format!(
                    "the dataclass `{}` doesn't match the program's",
                    record.name
                ))
                .into());
            }
        }
        for class in exceptions.all().iter().filter(|class| !class.own) {
            if host.exceptions.get(&class.name) != Some(class) {
                return Err(ProtocolError(format!(
                    "the program needs the exception `{}`, based on `{}`",
                    class.name, class.base
                ))
                .into());
            }
        }
        let mut calls_to = Vec::new();
        for (compile::Call { name, template, .. }, sig) in &calls {
            let wants = signature(&sig.params, &sig.ret);
            let f = host.find(name).ok_or_else(|| {
                ProtocolError(format!(
                    "the program needs the host function `{name}{wants}`"
                ))
            })?;
            let template = match template {
                Some(n) => Some(
                    templates
                        .get(*n)
                        .ok_or_else(|| Error::msg("the program's template is unknown"))?,
                ),
                None => None,
            };
            let ret = f.returned(template, &known).map_err(|e| {
                ProtocolError(format!(
                    "the program needs the host function `{name}` to be {wants}: {e}"
                ))
            })?;
            let takes = f.params.len() == sig.params.len()
                && (f.params.iter().zip(&sig.params)).all(|(p, ty)| p.types().any(|t| t == ty));
            if !takes || ret != sig.ret {
                let params: Vec<_> = f.params.iter().map(compile::choices).collect();
                let given = format!("({}) -> {ret}", params.join(", "));
                return Err(ProtocolError(format!(
                    "the program needs the host function `{name}` to be {wants}, not {given}"
                ))
                .into());
            }
            calls_to.push(host::Called {
                function: f.clone(),
                params: sig.params.clone(),
                ret,
            });
        }
        let compiler = if largest > OPTIMIZED_BYTES {
            &self.plain
        } else {
            &self.optimizing
        };
        let module = native(&compiler.engine, wasm)?;
        for (name, sig) in &functions {
            let Some(wasmtime::ExternType::Func(f)) = module.get_export(name) else {
                return Err(Error::msg(format!(
                    "the module exports no function `{name}`"
                )));
            };
            let declared = sig.params.iter().chain([&sig.ret]);
            let actual = f.params().chain(f.results());
            if f.params().len() != sig.params.len()
                || f.results().len() != 1
                || !declared.zip(actual).all(|(t, v)| {
                    use wasm_encoder::ValType as W;
                    use wasmtime::ValType as V;
                    matches!(
                        (t.val(), v),
                        (W::I64, V::I64) | (W::F64, V::F64) | (W::I32, V::I32)
                    )
                })
            {
                return Err(Error::msg(format!("`{name}` doesn't match its signature")));
            }
        }
        let Some(wasmtime::ExternType::Memory(memory)) = module.get_export("memory") else {
            return Err(Error::msg("the module must export its memory as `memory`"));
        };
        let wide = memory.is_64();
        let pre = compiler.linker.instantiate_pre(&module)?;
        let pre_async = compiler.linker_async.instantiate_pre(&module)?;
        Ok(Program {
            wasm: wasm.to_vec(),
            pre,
            pre_async,
            ticker: self.ticker.clone(),
            instances: self.instances.clone(),
            functions,
            shared: Arc::new(host::Shared {
                units: value::Units::new(wide),
                stack: module
                    .get_export("__stack")
                    .map_or(0, |_| compile::STACK as usize),
                records: known,
                exceptions,
                functions: calls_to,
                templates,
            }),
            records,
        })
    }

    /// Loads trusted WebAssembly text in the format produced by `Program::to_wat`.
    /// Use `load_wat_with` to supply host functions or records.
    pub fn load_wat(&self, wat: &str) -> Result<Program> {
        self.load_wat_with(wat, &Host::default())
    }

    /// `load_wasm_with`, for WebAssembly text.
    pub fn load_wat_with(&self, wat: &str, host: &Host) -> Result<Program> {
        self.load_wasm_with(&wat::parse_str(wat)?, host)
    }

    /// Calls `name` in a fresh instance, so no state survives between calls.
    /// Arguments with defaults can be left off the end. `datetime.now()` gives
    /// the time the call was made.
    ///
    /// It runs on the calling thread until it returns. Async code should use
    /// `call_async`.
    pub fn call(&self, program: &Program, name: &str, args: &[Value]) -> Result<Value> {
        self.call_at(program, name, args, SystemTime::now())
    }

    /// Calls `name` with `datetime.now()`, `date.today()` and `time.time()`
    /// frozen at `now`, which must be in the years 1970 through 9999.
    pub fn call_at(
        &self,
        program: &Program,
        name: &str,
        args: &[Value],
        now: SystemTime,
    ) -> Result<Value> {
        let clock = Arc::new(Clock::new());
        let checked = self.check(program, name, args, now, false)?;
        let left = || self.limits.timeout.saturating_sub(clock.elapsed());
        let slot = wait(self.slot(program), left).ok_or_else(no_turn)?;
        if left().is_zero() {
            return Err(no_turn());
        }
        let mut call = self.start(program, checked, clock.clone(), slot, false)?;
        clock.resume();
        let mut run = || {
            let instance = program.pre.instantiate(&mut call.store)?;
            let (func, args) = call.enter(&instance)?;
            let mut result = [Val::I64(0)];
            let ran = func.call(&mut call.store, &args, &mut result);
            let [result] = result;
            call.leave(ran, result)
        };
        run().map_err(explained)
    }

    /// `call`, for async code. The program is written the same, but when it
    /// calls an asynchronous host function it's suspended until that's done,
    /// and takes no thread meanwhile. It also yields every 10 milliseconds
    /// it runs, so that others get a turn.
    ///
    /// What it runs takes the thread that polls this, up to those 10
    /// milliseconds, or for as long as a host function that isn't
    /// asynchronous takes. Dropping the future ends the call. A queued call
    /// wakes at its deadline. For a call suspended in an async host function,
    /// the timeout is checked when it resumes. To stop waiting for that host
    /// function sooner, use your async runtime's own timeout too.
    pub async fn call_async(&self, program: &Program, name: &str, args: &[Value]) -> Result<Value> {
        self.call_async_at(program, name, args, SystemTime::now())
            .await
    }

    /// `call_at`, for async code, as `call_async` is.
    pub async fn call_async_at(
        &self,
        program: &Program,
        name: &str,
        args: &[Value],
        now: SystemTime,
    ) -> Result<Value> {
        let clock = Arc::new(Clock::new());
        self.call_after(
            self.slot_before(program, &clock),
            program,
            name,
            args,
            now,
            clock.clone(),
        )
        .await
    }

    /// `call_async_at`, once `slot` gives the call its turn.
    async fn call_after(
        &self,
        slot: impl Future<Output = Result<Slot>>,
        program: &Program,
        name: &str,
        args: &[Value],
        now: SystemTime,
        clock: Arc<Clock>,
    ) -> Result<Value> {
        let checked = self.check(program, name, args, now, true)?;
        let slot = slot.await?;
        if clock.elapsed() >= self.limits.timeout {
            return Err(no_turn());
        }
        let mut call = self.start(program, checked, clock.clone(), slot, true)?;
        let mut running = pin!(async {
            let instance = program.pre_async.instantiate_async(&mut call.store).await?;
            let (func, args) = call.enter(&instance)?;
            let mut result = [Val::I64(0)];
            let ran = func.call_async(&mut call.store, &args, &mut result).await;
            let [result] = result;
            call.leave(ran, result)
        });
        poll_fn(|cx| {
            if clock.elapsed() >= self.limits.timeout {
                return Poll::Ready(Err(Trap::Interrupt.into()));
            }
            clock.measure(|| running.as_mut().poll(cx))
        })
        .await
        .map_err(explained)
    }

    /// Waits for a turn and wakes the caller at the deadline even if no slot
    /// becomes available. The timer only starts polling if the slot waits.
    async fn slot_before(&self, program: &Program, clock: &Clock) -> Result<Slot> {
        let mut slot = pin!(self.slot(program));
        let mut deadline = clock
            .start
            .checked_add(self.limits.timeout)
            .map_or_else(Timer::never, Timer::at);
        poll_fn(|cx| {
            if let Poll::Ready(slot) = slot.as_mut().poll(cx) {
                return Poll::Ready(Ok(slot));
            }
            Pin::new(&mut deadline).poll(cx).map(|_| Err(no_turn()))
        })
        .await
    }

    /// Waits for both the caller's concurrency limit and the program's pool.
    fn slot(&self, program: &Program) -> impl Future<Output = Slot> + use<> {
        let caller = self.slots.clone();
        let instances = program.instances.clone();
        async {
            let caller = caller.acquire_owned().await.expect("it's never closed");
            let instance = instances.acquire_owned().await.expect("it's never closed");
            Slot {
                _caller: caller,
                _instance: instance,
            }
        }
    }

    /// Checks a call. `suspends` is whether it can be suspended.
    fn check<'a>(
        &'a self,
        program: &'a Program,
        name: &'a str,
        args: &'a [Value],
        now: SystemTime,
        suspends: bool,
    ) -> Result<Checked<'a>> {
        let now = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(|_| ArgumentError("`now` is before 1970".into()))?;
        if now.as_micros() > time::DATETIME_MAX as u128 {
            return Err(ArgumentError("`now` is after year 9999".into()).into());
        }
        let sig = program
            .functions
            .get(name)
            .ok_or_else(|| Error::msg(format!("no function `{name}`")))?;
        let most = sig.params.len();
        let least = sig.defaults.iter().take_while(|d| d.is_none()).count();
        if args.len() < least || args.len() > most {
            let takes = if least == most {
                most.to_string()
            } else {
                format!("{least} to {most}")
            };
            return Err(ArgumentError(format!("`{name}` takes {takes} arguments")).into());
        }
        let defaults = sig.defaults[args.len()..].iter().flatten();
        let args: Vec<&Value> = args.iter().chain(defaults).collect();
        if let Some((arg, ty)) = args
            .iter()
            .zip(&sig.params)
            .find(|(arg, ty)| !value::conforms(arg, ty, &program.shared.records))
        {
            return Err(ArgumentError(format!("`{name}` expects {ty}, got {arg:?}")).into());
        }

        let mut functions = program.shared.functions.iter().map(|f| &f.function);
        if let Some(f) = functions.find(|f| f.is_async() && !suspends) {
            return Err(ArgumentError(format!(
                "the program uses `{}`, which is async, so it needs `call_async`",
                f.name
            ))
            .into());
        }
        Ok(Checked {
            name,
            sig,
            args,
            now,
        })
    }

    /// Sets the limits of a call.
    fn start<'a>(
        &'a self,
        program: &'a Program,
        checked: Checked<'a>,
        clock: Arc<Clock>,
        slot: Slot,
        suspends: bool,
    ) -> Result<Call<'a>> {
        let Checked {
            name,
            sig,
            args,
            now,
        } = checked;
        let stdout = MemoryOutputPipe::new(OUTPUT_BYTES + 1);
        let timeout = self.limits.timeout;
        let cpu_timeout = self.limits.cpu_timeout;
        let running = clock.clone();
        let left: Arc<dyn Fn() -> Duration + Send + Sync> = Arc::new(move || {
            let wall = timeout.saturating_sub(running.elapsed());
            cpu_timeout.map_or(wall, |cpu| wall.min(cpu.saturating_sub(running.ran())))
        });
        let random = RandomState::new();
        let state = State {
            wasi: None,
            stdout: stdout.clone(),
            now,
            handles: None,
            space: heap::Space::new(&self.limits),
            left: left.clone(),
            memory: self.limits.memory,
            seed: [0, 1].map(|half| random.hash_one(half)),
            shared: program.shared.clone(),
            raised: host::Raised::default(),
            tags: HashMap::new(),
        };
        program.ticker.start();
        let mut store = Store::new(program.pre.module().engine(), state);
        store.limiter(|s| s);
        let ticks = |time: Duration| time.div_duration_f64(TICK).ceil().max(1.0) as u64;
        store.set_epoch_deadline(if suspends {
            1
        } else {
            ticks(
                timeout
                    .saturating_sub(clock.elapsed())
                    .min(cpu_timeout.unwrap_or(Duration::MAX)),
            )
        });
        store.epoch_deadline_callback(move |_| {
            Ok(match left() {
                Duration::ZERO => UpdateDeadline::Interrupt,
                _ if suspends => UpdateDeadline::Yield(1),
                // it can't run for longer than passes, so needs no check before
                left => UpdateDeadline::Continue(ticks(left)),
            })
        });
        Ok(Call {
            name,
            sig,
            args,
            store,
            stdout,
            logger: self.logger.as_ref(),
            _slot: slot,
        })
    }
}
