use std::any::Any;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Poll, Waker};
use std::thread::{self, JoinHandle};

use crate::compiler::Signature;
use crate::fiber::{Context, OnExit, Outcome};
use crate::limits::{FuelMode, Limits};
use crate::program::{Library, Module, check_libraries, is_symbol};
use crate::scheduler::{self, Caller, Host, Level, Loaded, Logger, Reply, Shared, Tracer};
use crate::value::{ErrorKind, Exception, Value};

/// Runs modules' functions as fibers on a pool of worker threads, any number
/// of modules at once: `run` calls a module's function once, and `function`
/// binds one to call many times.
pub struct VirtualMachine {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

/// A module loaded on a VM: its imports resolved to that VM's host functions.
#[derive(Clone)]
pub(crate) struct Program(pub(crate) Arc<Loaded>);

impl Program {
    #[cfg(feature = "python")]
    pub(crate) fn module(&self) -> &Module {
        &self.0.module
    }
}

/// A module's function, bound to a VM by `VirtualMachine::function`, with the
/// module's imports resolved once.
pub struct Function<'vm> {
    vm: &'vm VirtualMachine,
    program: Program,
    name: String,
}

impl Function<'_> {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Runs the function in a new fiber, as `VirtualMachine::run` does.
    pub fn call(&self, args: Vec<Value>) -> Result<Call, String> {
        self.vm.call(&self.program, &self.name, args, None)
    }

    /// Like `call`, giving the run a context, as `VirtualMachine::run_with`
    /// does.
    pub fn call_with(
        &self,
        args: Vec<Value>,
        context: impl Any + Send + Sync,
    ) -> Result<Call, String> {
        self.vm
            .call(&self.program, &self.name, args, Some(Arc::new(context)))
    }
}

impl VirtualMachine {
    /// Starts configuring a VM: the modules programs may import, its limits
    /// and its workers.
    pub fn builder() -> Builder {
        Builder {
            root: HostModule::new(),
            workers: None,
            limits: Limits::default(),
            fuel_mode: FuelMode::default(),
            trace: None,
            logger: None,
        }
    }

    /// `hosts` are the host functions, with their signatures, by name, and
    /// `libraries` the libraries modules may use, by path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_hosts(
        hosts: HashMap<String, (Signature, Host)>,
        libraries: HashMap<String, Library>,
        limits: Limits,
        fuel_mode: FuelMode,
        workers: usize,
        trace: Option<Tracer>,
        logger: Option<Logger>,
    ) -> VirtualMachine {
        let (shared, threads) =
            scheduler::start(hosts, libraries, limits, fuel_mode, workers, trace, logger);
        VirtualMachine { shared, threads }
    }

    /// Resolves `module`'s imports to the VM's host functions. Fails if it
    /// imports a function the VM wasn't given, or with types other than the
    /// function's signature, or uses a library the VM doesn't enable at the
    /// path it uses.
    pub(crate) fn load(&self, module: &Module) -> Result<Program, String> {
        self.shared.load(module.clone()).map(Program)
    }

    /// Runs `module`'s function `name` in a new fiber. Arguments are checked
    /// against its parameter types, and ints passed for float parameters are
    /// converted. Fails if the module imports a function the VM wasn't given.
    pub fn run(&self, module: &Module, name: &str, args: Vec<Value>) -> Result<Call, String> {
        self.call(&self.load(module)?, name, args, None)
    }

    /// Like `run`, giving the run a context, such as who it's for, which its
    /// host functions get from their `Caller`, in its tasks too.
    pub fn run_with(
        &self,
        module: &Module,
        name: &str,
        args: Vec<Value>,
        context: impl Any + Send + Sync,
    ) -> Result<Call, String> {
        self.call(&self.load(module)?, name, args, Some(Arc::new(context)))
    }

    /// `module`'s function `name`, to call any number of times, with the
    /// module loaded once. Fails if the module has no such function or
    /// imports a function the VM wasn't given.
    pub fn function(&self, module: &Module, name: &str) -> Result<Function<'_>, String> {
        let program = self.load(module)?;
        if module.function(name).is_none() {
            return Err(format!("no function {name}"));
        }
        Ok(Function {
            vm: self,
            program,
            name: name.to_string(),
        })
    }

    fn call(
        &self,
        program: &Program,
        name: &str,
        args: Vec<Value>,
        context: Option<Context>,
    ) -> Result<Call, String> {
        let state = Arc::new(CallState::default());
        let finisher = Finisher(Some(state.clone()));
        self.start(
            program,
            name,
            args,
            Box::new(move |outcome| finisher.finish(outcome)),
            context,
        )?;
        Ok(Call { state })
    }

    /// Like `run`, but `on_exit` receives the result, and tasks the fiber
    /// starts inherit `context`.
    pub(crate) fn start(
        &self,
        program: &Program,
        name: &str,
        mut args: Vec<Value>,
        on_exit: OnExit,
        context: Option<Context>,
    ) -> Result<(), String> {
        let loaded = &program.0;
        let program = &loaded.module;
        let func = program
            .function(name)
            .ok_or_else(|| format!("no function {name}"))?;
        let function = &program.functions[func as usize];
        let params = &function.params;
        let required = params.len() - function.defaults.len();
        if args.len() < required || args.len() > params.len() {
            let takes = if required == params.len() {
                required.to_string()
            } else {
                format!("{required} to {}", params.len())
            };
            return Err(format!(
                "{name} takes {takes} arguments, got {}",
                args.len()
            ));
        }
        // Arguments left out get the function's defaults.
        let given = args.len();
        args.extend(function.defaults[given - required..].iter().cloned());
        for (i, (arg, param)) in args.iter_mut().zip(params).enumerate() {
            *arg = param
                .coerce(std::mem::take(arg), &program.records)
                .map_err(|e| format!("argument {i} of {name} is {e}"))?;
        }
        self.shared.submit(loaded, func, &args, on_exit, context);
        Ok(())
    }

    /// Raises `Interrupted` in fibers started by `run` and `Cancelled` in the
    /// tasks they start, at each one's next jump, call or wait.
    pub fn interrupt(&self) {
        self.shared.interrupt();
    }
}

impl Drop for VirtualMachine {
    fn drop(&mut self) {
        self.shared.stop();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        self.shared.release_waiters();
    }
}

/// What a `HostModule` binds, for the compiler: the signatures of its
/// functions, by their full paths (`db.query`), and its libraries, by their
/// paths (`std.task`).
pub(crate) type Interface = (HashMap<String, Signature>, HashMap<String, Library>);

/// Functions a host provides as a module, which `Builder::bind` binds to a
/// namespace: bound to `host`, its function `log` is `host.log`, which
/// programs import with `from host import log`. Modules and libraries bound
/// in it are namespaces nested in it. Each function has its signature,
/// which the compiler checks calls against, and the VM checks the program's
/// imports against when it loads it: programs can't declare their own.
#[derive(Default)]
pub struct HostModule {
    functions: Vec<(String, (Signature, Host))>,
    modules: Vec<(String, Binding)>,
}

impl HostModule {
    pub fn new() -> HostModule {
        HostModule::default()
    }

    /// Provides function `name`, with `signature`, run on the worker thread
    /// that calls it. That worker runs no other fiber until it returns, so
    /// keep it quick; use `function_async` for anything that waits. It gets
    /// the `Caller`, for the run's context and fuel, and the arguments, of
    /// its parameters' types; `Err` raises a `HostError` in the caller.
    pub fn function(
        self,
        name: &str,
        signature: Signature,
        f: impl Fn(&Caller, &[Value]) -> Result<Value, String> + Send + Sync + 'static,
    ) -> HostModule {
        self.function_async(name, signature, move |args, reply| {
            let result = f(reply.caller(), &args);
            reply.send(result)
        })
    }

    /// Provides function `name`, with `signature`, which must return
    /// promptly and answer later, from any thread, through the `Reply`,
    /// whose `caller` gives the run's context and fuel. The calling fiber
    /// waits without holding a worker.
    pub fn function_async(
        mut self,
        name: &str,
        signature: Signature,
        f: impl Fn(Vec<Value>, Reply) + Send + Sync + 'static,
    ) -> HostModule {
        self.functions
            .push((name.to_string(), (signature, Box::new(f))));
        self
    }

    /// Binds a module or library to namespace `name` in this one: in a
    /// module bound to `std`, `bind("math", Library::Math)` is `std.math`.
    pub fn bind(mut self, name: &str, binding: impl Into<Binding>) -> HostModule {
        self.modules.push((name.to_string(), binding.into()));
        self
    }

    /// What programs may import from it, for the compiler: its functions'
    /// signatures and its libraries, each by its full path. Fails as
    /// `Builder::build` does, if a name is bound twice or isn't a name.
    pub(crate) fn interface(&self) -> Result<Interface, String> {
        let mut signatures = HashMap::new();
        let mut libraries = HashMap::new();
        self.describe("", &mut signatures, &mut libraries)?;
        check_libraries(libraries.keys(), &|name| signatures.contains_key(name))?;
        Ok((signatures, libraries))
    }

    fn describe(
        &self,
        prefix: &str,
        signatures: &mut HashMap<String, Signature>,
        libraries: &mut HashMap<String, Library>,
    ) -> Result<(), String> {
        let mut paths = Paths::new(prefix);
        for (name, (signature, _)) in &self.functions {
            signatures.insert(paths.function(name)?, signature.clone());
        }
        for (name, binding) in &self.modules {
            let path = paths.path(name)?;
            match binding {
                Binding::Library(library) => {
                    libraries.insert(path, *library);
                }
                Binding::Functions(module) => module.describe(&path, signatures, libraries)?,
            }
        }
        Ok(())
    }
}

/// The full paths of the names bound in one namespace, each checked to be a
/// name and bound once.
struct Paths<'a> {
    prefix: &'a str,
    seen: std::collections::HashSet<String>,
}

impl<'a> Paths<'a> {
    fn new(prefix: &'a str) -> Paths<'a> {
        Paths {
            prefix,
            seen: std::collections::HashSet::new(),
        }
    }

    /// A function's path: one in a namespace, so programs can import it.
    fn function(&mut self, name: &str) -> Result<String, String> {
        if self.prefix.is_empty() {
            return Err(format!(
                "function {name} is in no namespace; bind a module with it"
            ));
        }
        self.path(name)
    }

    fn path(&mut self, name: &str) -> Result<String, String> {
        if !is_symbol(name) {
            let place = if self.prefix.is_empty() {
                "bind"
            } else {
                self.prefix
            };
            return Err(format!(
                "{name:?} in {place} is not a name; nest modules for deeper namespaces"
            ));
        }
        let path = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        };
        if !self.seen.insert(name.to_string()) {
            return Err(format!("{path} is bound twice"));
        }
        Ok(path)
    }
}

/// What `Builder::bind` binds to a namespace: the host's functions, or one
/// of Torva's libraries.
pub enum Binding {
    Functions(HostModule),
    Library(Library),
}

impl From<HostModule> for Binding {
    fn from(module: HostModule) -> Binding {
        Binding::Functions(module)
    }
}

impl From<Library> for Binding {
    fn from(library: Library) -> Binding {
        Binding::Library(library)
    }
}

/// Configures a `VirtualMachine`: the modules programs may import, by the
/// namespaces they're bound to, and how many worker threads run their
/// fibers.
pub struct Builder {
    root: HostModule,
    workers: Option<usize>,
    limits: Limits,
    fuel_mode: FuelMode,
    trace: Option<Tracer>,
    logger: Option<Logger>,
}

impl Builder {
    /// Binds a module to namespace `name`: the host's functions, which
    /// programs import `from name import ...`, or one of Torva's libraries,
    /// which they import with `import name`. Deeper namespaces nest in a
    /// `HostModule`. A module that imports anything the VM doesn't bind
    /// there fails to load.
    pub fn bind(mut self, name: &str, binding: impl Into<Binding>) -> Builder {
        self.root = self.root.bind(name, binding);
        self
    }

    /// Binds everything `module` binds, at the same namespaces: what a
    /// program compiled with `compile_with(source, &module, ...)` imports.
    pub fn bind_all(mut self, module: HostModule) -> Builder {
        self.root.functions.extend(module.functions);
        self.root.modules.extend(module.modules);
        self
    }

    /// Limits on what each `run` call, with the tasks it starts, may consume.
    pub fn limits(mut self, limits: Limits) -> Builder {
        self.limits = limits;
        self
    }

    /// How guest work is charged when `Limits::fuel` is set.
    pub fn fuel_mode(mut self, mode: FuelMode) -> Builder {
        self.fuel_mode = mode;
        self
    }

    /// Calls `f` with each instruction before it runs, on the worker thread
    /// running it, as `[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`: the
    /// fiber (a task, or a `run` call), the function, the instruction's
    /// number, the instruction, and the values of the registers it reads. A
    /// VM without a tracer runs no tracing code at all.
    pub fn trace(mut self, f: impl Fn(&str) + Send + Sync + 'static) -> Builder {
        self.trace = Some(Box::new(f));
        self
    }

    /// Calls `f` with each message programs log with `log.debug`,
    /// `log.info`, `log.warning` or `log.error`, on the worker thread running
    /// the program. Without a logger, logging does nothing.
    pub fn logger(mut self, f: impl Fn(Level, &str) + Send + Sync + 'static) -> Builder {
        self.logger = Some(Box::new(f));
        self
    }

    /// The number of worker threads; by default, one per core.
    pub fn workers(mut self, workers: usize) -> Builder {
        self.workers = Some(workers);
        self
    }

    /// Fails if a name is bound twice or isn't a name, `host_times` names a
    /// function the VM isn't given, or there are no workers.
    pub fn build(self) -> Result<VirtualMachine, String> {
        let mut functions = HashMap::new();
        let mut libraries = HashMap::new();
        flatten("", self.root, &mut functions, &mut libraries)?;
        check_libraries(libraries.keys(), &|name| functions.contains_key(name))?;
        if let Some(name) = self
            .limits
            .host_times
            .keys()
            .find(|name| !functions.contains_key(*name))
        {
            return Err(format!(
                "host_times names {name}, which is not a function given"
            ));
        }
        let workers = self
            .workers
            .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()));
        if workers == 0 {
            return Err("workers must be at least 1".into());
        }
        Ok(VirtualMachine::with_hosts(
            functions,
            libraries,
            self.limits,
            self.fuel_mode,
            workers,
            self.trace,
            self.logger,
        ))
    }
}

/// Adds the functions and libraries bound in `module`, at namespace
/// `prefix`, by their full paths.
fn flatten(
    prefix: &str,
    module: HostModule,
    functions: &mut HashMap<String, (Signature, Host)>,
    libraries: &mut HashMap<String, Library>,
) -> Result<(), String> {
    let mut paths = Paths::new(prefix);
    for (name, f) in module.functions {
        functions.insert(paths.function(&name)?, f);
    }
    for (name, binding) in module.modules {
        let path = paths.path(&name)?;
        match binding {
            Binding::Library(library) => {
                libraries.insert(path, library);
            }
            Binding::Functions(module) => flatten(&path, module, functions, libraries)?,
        }
    }
    Ok(())
}

/// A running call from `VirtualMachine::run`: block on it with `wait`, or
/// `.await` it in any async runtime.
pub struct Call {
    state: Arc<CallState>,
}

#[derive(Default)]
struct CallState {
    slot: Mutex<(Option<Outcome>, Option<Waker>)>,
    done: Condvar,
}

impl Call {
    pub fn wait(self) -> Result<Value, Exception> {
        let mut slot = self.state.slot.lock().unwrap();
        loop {
            if let Some(outcome) = slot.0.take() {
                return outcome;
            }
            slot = self.state.done.wait(slot).unwrap();
        }
    }
}

impl Future for Call {
    type Output = Result<Value, Exception>;

    fn poll(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<Self::Output> {
        let mut slot = self.state.slot.lock().unwrap();
        match slot.0.take() {
            Some(outcome) => Poll::Ready(outcome),
            None => {
                slot.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// Delivers a call's outcome, or `Cancelled` if the VM shuts down first.
struct Finisher(Option<Arc<CallState>>);

impl Finisher {
    fn finish(mut self, outcome: Outcome) {
        if let Some(state) = self.0.take() {
            let waker = {
                let mut slot = state.slot.lock().unwrap();
                slot.0 = Some(outcome);
                slot.1.take()
            };
            state.done.notify_all();
            if let Some(waker) = waker {
                waker.wake();
            }
        }
    }
}

impl Drop for Finisher {
    fn drop(&mut self) {
        if self.0.is_some() {
            Finisher(self.0.take()).finish(Err(Exception {
                value: Value::Error(ErrorKind::Cancelled),
                message: "the virtual machine shut down".into(),
            }));
        }
    }
}
