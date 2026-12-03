use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Poll, Waker};
use std::thread::{self, JoinHandle};

use crate::fiber::{Context, OnExit, Outcome};
use crate::limits::Limits;
use crate::program::Module;
use crate::scheduler::{self, Host, Reply, Shared, Tracer};
use crate::value::{ErrorKind, Exception, Value};

/// Runs a program's functions as fibers on a pool of worker threads.
pub struct VirtualMachine {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl VirtualMachine {
    /// Starts configuring a VM for `program`, including the host functions it imports.
    pub fn builder(program: Module) -> Builder {
        Builder {
            program,
            functions: HashMap::new(),
            workers: None,
            limits: Limits::default(),
            trace: None,
        }
    }

    /// `hosts` implement `program.imports`, in order.
    pub(crate) fn with_hosts(
        program: Module,
        hosts: Vec<Host>,
        limits: Limits,
        workers: usize,
        trace: Option<Tracer>,
    ) -> VirtualMachine {
        let (shared, threads) = scheduler::start(program, hosts, limits, workers, trace);
        VirtualMachine { shared, threads }
    }

    /// Runs `name` in a new fiber. Arguments are checked against its parameter
    /// types, and ints passed for float parameters are converted.
    pub fn run(&self, name: &str, args: Vec<Value>) -> Result<Call, String> {
        let state = Arc::new(CallState::default());
        let finisher = Finisher(Some(state.clone()));
        self.start(
            name,
            args,
            Box::new(move |outcome| finisher.finish(outcome)),
            None,
        )?;
        Ok(Call { state })
    }

    /// Like `run`, but `on_exit` receives the result, and tasks the fiber
    /// starts inherit `context`.
    pub(crate) fn start(
        &self,
        name: &str,
        mut args: Vec<Value>,
        on_exit: OnExit,
        context: Option<Context>,
    ) -> Result<(), String> {
        let program = &self.shared.program;
        let func = program
            .function(name)
            .ok_or_else(|| format!("no function {name}"))?;
        let params = &program.functions[func as usize].params;
        if args.len() != params.len() {
            return Err(format!(
                "{name} takes {} arguments, got {}",
                params.len(),
                args.len()
            ));
        }
        for (i, (arg, param)) in args.iter_mut().zip(params).enumerate() {
            *arg = param
                .coerce(std::mem::take(arg), &program.records)
                .map_err(|e| format!("argument {i} of {name} is {e}"))?;
        }
        self.shared.submit(func, &args, on_exit, context);
        Ok(())
    }

    /// Raises `Interrupted` in fibers started by `run` and `Cancelled` in the
    /// tasks they start, at each one's next jump, call or wait.
    #[cfg(feature = "python")]
    pub(crate) fn module(&self) -> &Module {
        &self.shared.program
    }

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

/// Configures a `VirtualMachine`: the functions a program imports, and how
/// many worker threads run its fibers.
pub struct Builder {
    program: Module,
    functions: HashMap<String, Host>,
    workers: Option<usize>,
    limits: Limits,
    trace: Option<Tracer>,
}

impl Builder {
    /// Provides imported function `name`, run on the worker thread that calls
    /// it. That worker runs no other fiber until it returns, so keep it quick;
    /// use `function_async` for anything that waits. Arguments arrive with the
    /// import's parameter types; `Err` raises a `HostError` in the caller.
    pub fn function(
        self,
        name: &str,
        f: impl Fn(&[Value]) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Builder {
        self.function_async(name, move |args, reply| reply.send(f(&args)))
    }

    /// Provides imported function `name`, which must return promptly and
    /// answer later, from any thread, through the `Reply`. The calling fiber
    /// waits without holding a worker.
    pub fn function_async(
        mut self,
        name: &str,
        f: impl Fn(Vec<Value>, Reply) + Send + Sync + 'static,
    ) -> Builder {
        self.functions.insert(
            name.to_string(),
            Box::new(move |args, _, reply| f(args, reply)),
        );
        self
    }

    /// Limits on what each `run` call, with the tasks it starts, may consume.
    pub fn limits(mut self, limits: Limits) -> Builder {
        self.limits = limits;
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

    /// The number of worker threads; by default, one per core.
    pub fn workers(mut self, workers: usize) -> Builder {
        self.workers = Some(workers);
        self
    }

    /// Fails if an import has no function, a function matches no import, or
    /// there are no workers.
    pub fn build(mut self) -> Result<VirtualMachine, String> {
        let hosts = self
            .program
            .imports
            .iter()
            .map(|import| {
                self.functions.remove(&import.name).ok_or_else(|| {
                    format!(
                        "the program imports {}, but no function was given for it",
                        import.name
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(name) = self.functions.keys().next() {
            return Err(format!("the program does not import {name}"));
        }
        if let Some(name) = self
            .limits
            .host_times
            .keys()
            .find(|name| !self.program.imports.iter().any(|i| &i.name == *name))
        {
            return Err(format!(
                "host_times names {name}, which the program does not import"
            ));
        }
        let workers = self
            .workers
            .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()));
        if workers == 0 {
            return Err("workers must be at least 1".into());
        }
        Ok(VirtualMachine::with_hosts(
            self.program,
            hosts,
            self.limits,
            workers,
            self.trace,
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
