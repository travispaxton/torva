use std::any::Any;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Poll, Waker};
use std::thread::{self, JoinHandle};

use crate::fiber::{Context, OnExit, Outcome};
use crate::limits::{FuelMode, Limits};
use crate::program::{Module, check_host_name};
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
    /// Starts configuring a VM: the host functions modules may import, its
    /// limits and its workers.
    pub fn builder() -> Builder {
        Builder {
            functions: HashMap::new(),
            workers: None,
            limits: Limits::default(),
            fuel_mode: FuelMode::default(),
            trace: None,
            logger: None,
        }
    }

    /// `hosts` are the host functions, by name.
    pub(crate) fn with_hosts(
        hosts: HashMap<String, Host>,
        limits: Limits,
        fuel_mode: FuelMode,
        workers: usize,
        trace: Option<Tracer>,
        logger: Option<Logger>,
    ) -> VirtualMachine {
        let (shared, threads) = scheduler::start(hosts, limits, fuel_mode, workers, trace, logger);
        VirtualMachine { shared, threads }
    }

    /// Resolves `module`'s imports to the VM's host functions. Fails if it
    /// imports a function the VM wasn't given.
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

/// Configures a `VirtualMachine`: the functions programs may import, and how
/// many worker threads run their fibers.
pub struct Builder {
    functions: HashMap<String, Host>,
    workers: Option<usize>,
    limits: Limits,
    fuel_mode: FuelMode,
    trace: Option<Tracer>,
    logger: Option<Logger>,
}

impl Builder {
    /// Provides imported function `name`, run on the worker thread that calls
    /// it. A `name` like `db.query` puts it in a library, `db`. That worker
    /// runs no other fiber until it returns, so keep it quick; use
    /// `function_async` for anything that waits. It gets the `Caller`, for
    /// the run's context and fuel, and the arguments, with the import's
    /// parameter types; `Err` raises a `HostError` in the caller.
    pub fn function(
        self,
        name: &str,
        f: impl Fn(&Caller, &[Value]) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Builder {
        self.function_async(name, move |args, reply| {
            let result = f(reply.caller(), &args);
            reply.send(result)
        })
    }

    /// Provides imported function `name`, which must return promptly and
    /// answer later, from any thread, through the `Reply`, whose `caller`
    /// gives the run's context and fuel. The calling fiber waits without
    /// holding a worker.
    pub fn function_async(
        mut self,
        name: &str,
        f: impl Fn(Vec<Value>, Reply) + Send + Sync + 'static,
    ) -> Builder {
        self.functions.insert(name.to_string(), Box::new(f));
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

    /// Fails if `host_times` names a function the VM isn't given, or there
    /// are no workers.
    pub fn build(self) -> Result<VirtualMachine, String> {
        for name in self.functions.keys() {
            check_host_name(name)?;
        }
        if let Some(name) = self
            .limits
            .host_times
            .keys()
            .find(|name| !self.functions.contains_key(*name))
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
            self.functions,
            self.limits,
            self.fuel_mode,
            workers,
            self.trace,
            self.logger,
        ))
    }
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
