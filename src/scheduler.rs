use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::iter;
use std::mem;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_deque::{Injector, Stealer, Worker};

use crate::compiler::{Signature, TYPE_PARAM};
use crate::fiber::{Context, Fiber, Finish, OnExit, Outcome, Task};
use crate::heap::standalone_size;
use crate::interp::{self, Exit};
use crate::limits::{Budget, FuelMode, Limits, Wait};
use crate::program::{Import, Library, Module, Type, import_base};
use crate::value::{ErrorKind, Exception, TaskId, Value};

/// Runs a host function. It must not block: it starts the call and returns,
/// and the call later answers through the `Reply`, from any thread.
pub type Host = Box<dyn Fn(Vec<Value>, Reply) + Send + Sync>;

/// A module ready to run on one VM: its imports resolved to that VM's host
/// functions.
pub struct Loaded {
    pub module: Module,
    /// Implementations of `module.imports`, by index.
    hosts: Vec<Arc<Host>>,
    /// How long each host function may take to reply, by import.
    host_times: Vec<Option<Duration>>,
    /// Each function's `block_costs`, built for instruction metering.
    pub costs: Vec<Vec<u32>>,
}

/// A `run` call: the tasks its fibers started and haven't awaited. Only its
/// own fibers can await them, and when the last of those ends, nothing can,
/// so the VM forgets them.
pub struct Run {
    shared: Weak<Shared>,
    tasks: Mutex<HashSet<TaskId>>,
}

impl Drop for Run {
    fn drop(&mut self) {
        let tasks = self.tasks.get_mut().unwrap_or_else(|e| e.into_inner());
        if tasks.is_empty() {
            return;
        }
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let forgotten: Vec<_> = {
            let mut table = shared.tasks.write().unwrap();
            tasks.drain().filter_map(|id| table.remove(&id)).collect()
        };
        // Dropped once the table is unlocked: a task can hold fibers.
        drop(forgotten);
    }
}

pub struct Shared {
    /// Called with each instruction before it runs, when tracing.
    pub trace: Option<Tracer>,
    /// How this VM meters fuel, if it has a fuel limit.
    pub fuel_mode: Option<FuelMode>,
    /// Receives what programs log with `log.info(...)` and the like.
    pub logger: Option<Logger>,
    /// Budgets of runs that may have fibers waiting for a task slot.
    budgets: Mutex<Vec<Weak<Budget>>>,
    /// Host functions, with their signatures, by name.
    hosts: HashMap<String, (Signature, Arc<Host>)>,
    /// The libraries modules may use, by the paths they're enabled at.
    libraries: HashMap<String, Library>,
    limits: Limits,
    injector: Injector<Box<Fiber>>,
    stealers: Vec<Stealer<Box<Fiber>>>,
    /// Tasks not yet awaited, and host calls not yet answered.
    tasks: RwLock<HashMap<TaskId, Arc<Task>>>,
    next_task: AtomicU64,
    interrupt: AtomicBool,
    /// Bumped on every wake. A worker sleeps only if the epoch it saw before
    /// searching the queues is unchanged, so no wake-up is lost.
    epoch: AtomicU64,
    sleepers: AtomicUsize,
    idle: Mutex<()>,
    wakeup: Condvar,
    shutdown: AtomicBool,
    alarms: Mutex<Alarms>,
    alarm_added: Condvar,
}

/// Receives each instruction a traced VM runs, on the worker running it, as
/// `[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`: the fiber (a task, or a
/// `run` call), the function, the instruction's number, the instruction, and
/// the values of the registers it reads.
pub type Tracer = Box<dyn Fn(&str) + Send + Sync>;

/// Receives each message a program logs, with its level, on the worker
/// running it.
pub type Logger = Box<dyn Fn(Level, &str) + Send + Sync>;

/// How important a logged message is: `log.debug`, `log.info`,
/// `log.warning` or `log.error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    Debug,
    Info,
    Warning,
    Error,
}

impl Level {
    /// The levels, by the number the `log` instruction names them with.
    pub const ALL: [Level; 4] = [Level::Debug, Level::Info, Level::Warning, Level::Error];

    /// The level's name in Torva, and in Python's `logging`: `info`.
    pub fn name(self) -> &'static str {
        match self {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warning => "warning",
            Level::Error => "error",
        }
    }
}

/// Time limits waiting to expire, soonest first.
#[derive(Default)]
struct Alarms {
    due: BinaryHeap<Reverse<(Instant, u64)>>,
    pending: HashMap<u64, Alarm>,
    next: u64,
}

enum Alarm {
    /// A run's time limit.
    Run(Weak<Budget>),
    /// A host call's reply deadline: the call, the function's name, and its time.
    HostCall(Weak<Task>, Arc<str>, Duration),
}

impl Shared {
    /// Resolves `module`'s imports to this VM's host functions.
    pub fn load(&self, module: Module) -> Result<Arc<Loaded>, String> {
        for (path, library) in &module.libraries {
            if self.libraries.get(path) != Some(library) {
                return Err(format!(
                    "the program uses library {} at {path}, but it isn't enabled there",
                    library.name()
                ));
            }
        }
        let hosts = module
            .imports
            .iter()
            .map(|import| {
                let name = import_base(&import.name);
                let (signature, host) = self.hosts.get(name).ok_or_else(|| {
                    format!("the program imports {name}, but no function was given for it")
                })?;
                imports_as(import, signature)?;
                Ok(host.clone())
            })
            .collect::<Result<_, String>>()?;
        let host_times = module
            .imports
            .iter()
            .map(|i| {
                self.limits
                    .host_times
                    .get(import_base(&i.name))
                    .copied()
                    .or(self.limits.host_time)
            })
            .collect();
        let costs = if self.fuel_mode == Some(FuelMode::Instructions) {
            module.functions.iter().map(|f| f.block_costs()).collect()
        } else {
            Vec::new()
        };
        Ok(Arc::new(Loaded {
            module,
            hosts,
            host_times,
            costs,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn fiber(
        &self,
        program: &Arc<Loaded>,
        id: u64,
        func: u32,
        args: &[Value],
        finish: Finish,
        context: Option<Context>,
        budget: Option<Arc<Budget>>,
        run: Arc<Run>,
    ) -> Box<Fiber> {
        Fiber::new(
            program,
            id,
            func,
            args,
            finish,
            self.interrupted(),
            context,
            budget,
            run,
        )
    }

    /// Starts a fiber from outside the workers, with a fresh budget under the VM's limits.
    pub fn submit(
        self: &Arc<Self>,
        program: &Arc<Loaded>,
        func: u32,
        args: &[Value],
        on_exit: OnExit,
        context: Option<Context>,
    ) {
        let budget = self
            .limits
            .budgeted()
            .then(|| Arc::new(Budget::new(&self.limits)));
        if let Some(budget) = &budget {
            let mut budgets = self.budgets.lock().unwrap();
            budgets.retain(|b| b.strong_count() > 0);
            budgets.push(Arc::downgrade(budget));
        }
        if let (Some(budget), Some(time)) = (&budget, self.limits.time) {
            self.alarm(Instant::now() + time, Alarm::Run(Arc::downgrade(budget)));
        }
        // Not a task, but numbered alongside them so every fiber's id differs.
        let id = self.next_task.fetch_add(1, Ordering::Relaxed);
        let fiber = self.fiber(
            program,
            id,
            func,
            args,
            Finish::Host(on_exit),
            context,
            budget,
            Arc::new(Run {
                shared: Arc::downgrade(self),
                tasks: Mutex::default(),
            }),
        );
        self.injector.push(fiber);
        self.wake();
    }

    fn new_task(&self) -> (TaskId, Arc<Task>) {
        let id = self.next_task.fetch_add(1, Ordering::Relaxed);
        let task = Arc::new(Task::default());
        self.tasks.write().unwrap().insert(id, task.clone());
        (id, task)
    }

    /// Records a task's result and reschedules the fibers waiting on it. A
    /// result that arrives after one was recorded, such as a host reply after
    /// its deadline, is dropped.
    fn settle(&self, task: &Task, result: Outcome) {
        let waiters = {
            let mut slot = task.lock().unwrap();
            if slot.done {
                return;
            }
            slot.done = true;
            slot.result = Some(result);
            mem::take(&mut slot.waiters)
        };
        if !waiters.is_empty() {
            for waiter in waiters {
                self.injector.push(waiter);
            }
            self.wake();
        }
    }

    pub fn interrupted(&self) -> bool {
        self.interrupt.load(Ordering::Relaxed)
    }

    /// Raises `Interrupted` in host-started fibers and `Cancelled` in tasks, each
    /// at its next jump, call or await. Fibers parked in `await` are woken for it.
    pub fn interrupt(&self) {
        if !self.interrupt.swap(true, Ordering::SeqCst) {
            self.wake_waiters();
        }
    }

    /// Reschedules every waiting fiber, so those with something to raise raise
    /// it; the rest wait again.
    fn wake_waiters(&self) {
        for task in self.tasks.read().unwrap().values() {
            for waiter in mem::take(&mut task.lock().unwrap().waiters) {
                unblock(&waiter);
                self.injector.push(waiter);
            }
        }
        for budget in self
            .budgets
            .lock()
            .unwrap()
            .iter()
            .filter_map(Weak::upgrade)
        {
            for waiter in budget.take_slot_waiters() {
                self.injector.push(waiter);
            }
        }
        self.epoch.fetch_add(1, Ordering::SeqCst);
        let _idle = self.idle.lock().unwrap();
        self.wakeup.notify_all();
    }

    /// Wakes only fibers of the failed run. Each park checks the limit
    /// under the lock used here so it cannot race past the notification.
    fn wake_failed_run(&self, budget: &Arc<Budget>) {
        if !budget.claim_limit_wake() {
            return;
        }
        for task in self.tasks.read().unwrap().values() {
            let mut slot = task.lock().unwrap();
            let mut i = 0;
            while i < slot.waiters.len() {
                if slot.waiters[i]
                    .budget
                    .as_ref()
                    .is_some_and(|b| Arc::ptr_eq(b, budget))
                {
                    let waiter = slot.waiters.swap_remove(i);
                    unblock(&waiter);
                    self.injector.push(waiter);
                } else {
                    i += 1;
                }
            }
        }
        for waiter in budget.take_slot_waiters() {
            self.injector.push(waiter);
        }
        self.wake();
    }

    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        {
            let _idle = self.idle.lock().unwrap();
            self.wakeup.notify_all();
        }
        let _alarms = self.alarms.lock().unwrap();
        self.alarm_added.notify_all();
    }

    /// Drops fibers still waiting on tasks once the workers have stopped.
    pub fn release_waiters(&self) {
        let tasks: Vec<_> = self.tasks.write().unwrap().drain().collect();
        for (_, task) in tasks {
            task.lock().unwrap().waiters.clear();
        }
    }

    fn wake(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _idle = self.idle.lock().unwrap();
            self.wakeup.notify_one();
        }
    }

    fn sleep(&self, seen: u64) {
        let idle = self.idle.lock().unwrap();
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        let idle = self
            .wakeup
            .wait_while(idle, |_| {
                self.epoch.load(Ordering::SeqCst) == seen && !self.shutdown.load(Ordering::SeqCst)
            })
            .unwrap();
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
        drop(idle);
    }

    fn alarm(&self, at: Instant, alarm: Alarm) {
        let mut alarms = self.alarms.lock().unwrap();
        let id = alarms.next;
        alarms.next += 1;
        alarms.due.push(Reverse((at, id)));
        alarms.pending.insert(id, alarm);
        self.alarm_added.notify_one();
    }

    fn ring(&self, alarm: Alarm) {
        match alarm {
            Alarm::Run(budget) => {
                if let Some(budget) = budget.upgrade() {
                    budget.exceed("time");
                    self.wake_failed_run(&budget);
                }
            }
            Alarm::HostCall(task, name, time) => {
                if let Some(task) = task.upgrade() {
                    self.settle(
                        &task,
                        Err(Exception {
                            value: Value::Error(ErrorKind::HostError),
                            message: format!("{name} did not reply within {time:?}"),
                        }),
                    );
                }
            }
        }
    }
}

/// Rings alarms as they come due, until the VM stops.
fn keep_time(shared: &Shared) {
    let mut alarms = shared.alarms.lock().unwrap();
    while !shared.shutdown.load(Ordering::SeqCst) {
        let now = Instant::now();
        match alarms.due.peek() {
            Some(&Reverse((at, id))) if at <= now => {
                alarms.due.pop();
                if let Some(alarm) = alarms.pending.remove(&id) {
                    drop(alarms);
                    shared.ring(alarm);
                    alarms = shared.alarms.lock().unwrap();
                }
            }
            Some(&Reverse((at, _))) => {
                alarms = shared.alarm_added.wait_timeout(alarms, at - now).unwrap().0;
            }
            None => alarms = shared.alarm_added.wait(alarms).unwrap(),
        }
    }
}

pub enum Awaited {
    Ready(Outcome),
    Pending(Arc<Task>),
    Gone,
}

/// The run a host function was called from: what the host gave it, and its
/// fuel. Cloned, it can go to whatever thread does the function's work.
#[derive(Clone)]
pub struct Caller {
    shared: Arc<Shared>,
    budget: Option<Arc<Budget>>,
    pub(crate) context: Option<Context>,
}

impl Caller {
    /// The context the run was given by `run_with` or `call_with`, if it is
    /// a `T`.
    pub fn context<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.context.as_ref()?.downcast_ref()
    }

    /// Spends `fuel` of the run's fuel limit on the host's work, as it goes:
    /// at once, or bit by bit from a long-running function. Fails if the run
    /// can't afford it, which fails the run with `LimitExceeded` whatever the
    /// function replies, or if the run has already failed; the function can
    /// stop then. With no fuel limit, the charge has no cost.
    pub fn charge(&self, fuel: u64) -> Result<(), String> {
        let Some(budget) = &self.budget else {
            return Ok(());
        };
        if budget.charge(fuel) {
            return Ok(());
        }
        self.shared.wake_failed_run(budget);
        Err(budget.report().expect("a failed run says why"))
    }
}

/// Answers one host call. Results are checked against the import's return
/// type. Dropping a `Reply` without sending, as when a host function panics,
/// answers with a `HostError`.
pub struct Reply {
    shared: Arc<Shared>,
    program: Arc<Loaded>,
    task: Arc<Task>,
    import: u32,
    sent: bool,
    caller: Caller,
}

impl Reply {
    /// The run that made the call.
    pub fn caller(&self) -> &Caller {
        &self.caller
    }

    /// `Err` carries a description of what the host function raised.
    pub fn send(mut self, result: Result<Value, String>) {
        self.sent = true;
        let import = &self.program.module.imports[self.import as usize];
        let records = &self.program.module.records;
        let outcome = match result.map(|value| import.returns.coerce(value, records)) {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(Exception {
                value: Value::Error(ErrorKind::TypeError),
                message: format!("{} returned {error}", import.name),
            }),
            Err(error) => Err(Exception {
                value: Value::Error(ErrorKind::HostError),
                message: format!("{} raised {error}", import.name),
            }),
        };
        self.shared.settle(&self.task, outcome);
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if !self.sent {
            let import = &self.program.module.imports[self.import as usize];
            self.shared.settle(
                &self.task,
                Err(Exception {
                    value: Value::Error(ErrorKind::HostError),
                    message: format!("{} ended without replying", import.name),
                }),
            );
        }
    }
}

/// What a running fiber can reach: the VM and the worker it runs on.
pub struct Ctx<'a> {
    pub shared: &'a Arc<Shared>,
    local: &'a Worker<Box<Fiber>>,
}

impl Ctx<'_> {
    /// Starts a task of `program` under `budget`; None if that exceeds its task limit.
    pub fn start(
        &self,
        program: &Arc<Loaded>,
        func: u32,
        args: &[Value],
        context: Option<Context>,
        budget: Option<Arc<Budget>>,
        run: &Arc<Run>,
    ) -> Option<TaskId> {
        if budget.as_ref().is_some_and(|b| !b.start_task()) {
            return None;
        }
        let (id, task) = self.shared.new_task();
        run.tasks.lock().unwrap().insert(id);
        let fiber = self.shared.fiber(
            program,
            id,
            func,
            args,
            Finish::Task(task),
            context,
            budget,
            run.clone(),
        );
        self.local.push(fiber);
        self.shared.wake();
        Some(id)
    }

    /// Starts `program`'s host call `import`; its result arrives in the returned task.
    pub fn call_host(
        &self,
        program: &Arc<Loaded>,
        import: u32,
        args: Vec<Value>,
        context: Option<&Context>,
        budget: Option<&Arc<Budget>>,
    ) -> (TaskId, Arc<Task>) {
        let (id, task) = self.shared.new_task();
        if let Some(time) = program.host_times[import as usize] {
            let name = program.module.imports[import as usize].name.as_str().into();
            let alarm = Alarm::HostCall(Arc::downgrade(&task), name, time);
            self.shared.alarm(Instant::now() + time, alarm);
        }
        let reply = Reply {
            shared: self.shared.clone(),
            program: program.clone(),
            task: task.clone(),
            import,
            sent: false,
            caller: Caller {
                shared: self.shared.clone(),
                budget: budget.cloned(),
                context: context.cloned(),
            },
        };
        let host = &program.hosts[import as usize];
        // A panic drops the reply, which answers the call with an error.
        let _ = panic::catch_unwind(AssertUnwindSafe(|| host(args, reply)));
        (id, task)
    }

    pub fn forget(&self, id: TaskId) {
        self.shared.tasks.write().unwrap().remove(&id);
    }

    /// Takes a finished task of `run`'s result. A task's result can be taken once.
    pub fn poll(&self, run: &Run, id: TaskId) -> Awaited {
        if !run.tasks.lock().unwrap().contains(&id) {
            return Awaited::Gone;
        }
        let Some(task) = self.shared.tasks.read().unwrap().get(&id).cloned() else {
            return Awaited::Gone;
        };
        let mut slot = task.lock().unwrap();
        if let Some(result) = slot.result.take() {
            let charge = slot.charge.take();
            // Unlocked first: `wake_waiters` locks the table, then each task.
            drop(slot);
            if let Some((budget, bytes)) = charge {
                budget.release(bytes);
            }
            self.shared.tasks.write().unwrap().remove(&id);
            run.tasks.lock().unwrap().remove(&id);
            Awaited::Ready(result)
        } else if slot.done {
            Awaited::Gone
        } else {
            drop(slot);
            Awaited::Pending(task)
        }
    }

    fn find(&self) -> Option<Box<Fiber>> {
        self.local.pop().or_else(|| {
            iter::repeat_with(|| {
                self.shared
                    .injector
                    .steal_batch_and_pop(self.local)
                    .or_else(|| self.shared.stealers.iter().map(Stealer::steal).collect())
            })
            .find(|s| !s.is_retry())
            .and_then(|s| s.success())
        })
    }

    fn run_slice(&self, fiber: Box<Fiber>) {
        let budget = fiber.budget.clone();
        let fiber = match &budget {
            Some(budget) => match budget.claim_core(fiber) {
                Some(fiber) => fiber,
                None => return,
            },
            None => fiber,
        };
        self.run_on_core(fiber);
        if let Some(next) = budget.and_then(|b| b.free_core()) {
            self.local.push(next);
            self.shared.wake();
        }
    }

    fn run_on_core(&self, mut fiber: Box<Fiber>) {
        // A panic fails only this fiber; the worker keeps running others.
        let exit = panic::catch_unwind(AssertUnwindSafe(|| interp::run(&mut fiber, self)))
            .unwrap_or_else(|panic| {
                let detail = panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("panic");
                Exit::Error(Exception {
                    value: Value::Error(ErrorKind::InternalError),
                    message: format!("internal error: {detail}"),
                })
            });
        if let Some(budget) = &fiber.budget {
            self.shared.wake_failed_run(budget);
        }
        match exit {
            Exit::Yield => self.local.push(fiber),
            Exit::Await(task) => {
                let mut slot = task.lock().unwrap();
                // Checked under the lock so an interrupt or exceeded limit,
                // which wakes waiters, can't miss this one.
                let raise = (self.shared.interrupted() && !fiber.signaled)
                    || fiber
                        .budget
                        .as_ref()
                        .is_some_and(|b| b.exceeded().is_some());
                if slot.done || raise {
                    drop(slot);
                    self.local.push(fiber);
                    return;
                }
                // A fiber waiting on a task waits on its own run; one waiting
                // on a host call doesn't, since the host can still answer.
                let budget = fiber.budget.clone().filter(|_| fiber.host_call.is_none());
                slot.waiters.push(fiber);
                let wait = budget.as_ref().map(|b| b.blocked_on_task());
                drop(slot);
                if let Some(wait) = wait {
                    self.after_wait(wait);
                }
            }
            Exit::TaskSlot => {
                let budget = fiber
                    .budget
                    .clone()
                    .expect("only a run's task limit blocks");
                let wait = budget.wait_for_slot(fiber);
                self.after_wait(wait);
            }
            Exit::Done(value) => self.finish(*fiber, Ok(value)),
            Exit::Error(error) => self.finish(*fiber, Err(error)),
        }
    }

    fn after_wait(&self, wait: Wait) {
        match wait {
            Wait::Ready(fiber) => self.local.push(fiber),
            Wait::Parked => {}
            Wait::Deadlock => self.shared.wake_waiters(),
        }
    }

    fn finish(&self, mut fiber: Fiber, result: Outcome) {
        fiber.release();
        // A fiber can end waiting on a host call, as when a limit stops it.
        if let Some((id, _)) = fiber.host_call.take() {
            self.forget(id);
        }
        if let Some((reply, outcome)) = fiber.budget.as_ref().and_then(|b| b.fiber_ended()) {
            reply(outcome);
        }
        match fiber.finish {
            Finish::Host(on_exit) => match (result, &fiber.budget) {
                (Err(error), Some(budget))
                    if error.value == Value::Error(ErrorKind::LimitExceeded) =>
                {
                    if let Some((reply, outcome)) = budget.hold(on_exit, error) {
                        reply(outcome);
                    }
                }
                (result, _) => on_exit(result),
            },
            Finish::Task(task) => {
                // A stored result counts against the run's memory until it is
                // waited on.
                let mut result = result;
                let mut charge = None;
                if let Some(budget) = &fiber.budget {
                    if let Some(waiter) = budget.end_task() {
                        self.local.push(waiter);
                        self.shared.wake();
                    }
                    if budget.has_memory_limit()
                        && let Ok(value) = &result
                    {
                        let bytes = standalone_size(value);
                        if budget.allocate(bytes) {
                            charge = Some((budget.clone(), bytes));
                        } else {
                            budget.release(bytes);
                            self.shared.wake_failed_run(budget);
                            result = Err(Exception {
                                value: Value::Error(ErrorKind::LimitExceeded),
                                message: budget.reason().expect("memory limit exceeded"),
                            });
                        }
                    }
                }
                let waiters = {
                    let mut slot = task.lock().unwrap();
                    slot.done = true;
                    slot.result = Some(result);
                    slot.charge = charge;
                    mem::take(&mut slot.waiters)
                };
                if !waiters.is_empty() {
                    for waiter in waiters {
                        unblock(&waiter);
                        self.local.push(waiter);
                    }
                    self.shared.wake();
                }
            }
        }
    }
}

/// Records that a fiber waiting in `await` is being woken.
fn unblock(fiber: &Fiber) {
    if let Some(budget) = &fiber.budget
        && fiber.host_call.is_none()
    {
        budget.unblocked();
    }
}

fn work(shared: &Arc<Shared>, local: &Worker<Box<Fiber>>) {
    let ctx = Ctx { shared, local };
    while !shared.shutdown.load(Ordering::Relaxed) {
        let seen = shared.epoch.load(Ordering::SeqCst);
        match ctx.find() {
            Some(fiber) => ctx.run_slice(fiber),
            None => shared.sleep(seen),
        }
    }
}

/// Whether `import` imports a host function with `signature`: the types it
/// was compiled with are the signature's, with the record a generic
/// function's use names for its type parameter.
fn imports_as(import: &Import, signature: &Signature) -> Result<(), String> {
    let params = signature.params.iter().map(|(_, t)| t);
    let fits = import.params.len() == signature.params.len()
        && params.clone().zip(&import.params).all(|(h, i)| fits(h, i))
        && fits(&signature.returns, &import.returns);
    if fits {
        return Ok(());
    }
    let shape = |params: Vec<&Type>, returns: &Type| {
        let params: Vec<String> = params.iter().map(|t| t.to_string()).collect();
        format!("({}) -> {returns}", params.join(", "))
    };
    let name = import_base(&import.name);
    Err(format!(
        "the program imports {name} as {}, but it is {}; compile it again",
        shape(import.params.iter().collect(), &import.returns),
        shape(params.collect(), &signature.returns),
    ))
}

/// Whether a value of type `import`, as a module was compiled with it, is
/// one of the host's type `host`. The host's records match by name; a
/// generic function's type parameter matches any record.
fn fits(host: &Type, import: &Type) -> bool {
    match (host, import) {
        (Type::Record(TYPE_PARAM, _), Type::Record(..)) => true,
        (Type::Record(_, a), Type::Record(_, b)) => a == b,
        (Type::List(a), Type::List(b))
        | (Type::Task(a), Type::Task(b))
        | (Type::Optional(a), Type::Optional(b)) => fits(a, b),
        (Type::Map(k, v), Type::Map(k2, v2)) => fits(k, k2) && fits(v, v2),
        (a, b) => a == b,
    }
}

/// Starts one worker thread per core the VM may use, plus a timer thread
/// when there are time limits. `hosts` are the host functions, with their
/// signatures, by name.
#[allow(clippy::too_many_arguments)]
pub fn start(
    hosts: HashMap<String, (Signature, Host)>,
    libraries: HashMap<String, Library>,
    limits: Limits,
    fuel_mode: FuelMode,
    workers: usize,
    trace: Option<Tracer>,
    logger: Option<Logger>,
) -> (Arc<Shared>, Vec<JoinHandle<()>>) {
    let timed =
        limits.time.is_some() || limits.host_time.is_some() || !limits.host_times.is_empty();
    let locals: Vec<_> = (0..workers).map(|_| Worker::new_fifo()).collect();
    let shared = Arc::new(Shared {
        trace,
        fuel_mode: limits.fuel.map(|_| fuel_mode),
        logger,
        budgets: Mutex::default(),
        hosts: hosts
            .into_iter()
            .map(|(name, (signature, host))| (name, (signature, Arc::new(host))))
            .collect(),
        libraries,
        limits,
        injector: Injector::new(),
        stealers: locals.iter().map(Worker::stealer).collect(),
        tasks: RwLock::default(),
        next_task: AtomicU64::new(1),
        interrupt: AtomicBool::new(false),
        epoch: AtomicU64::new(0),
        sleepers: AtomicUsize::new(0),
        idle: Mutex::new(()),
        wakeup: Condvar::new(),
        shutdown: AtomicBool::new(false),
        alarms: Mutex::default(),
        alarm_added: Condvar::new(),
    });
    let mut threads: Vec<_> = locals
        .into_iter()
        .enumerate()
        .map(|(i, local)| {
            let shared = shared.clone();
            thread::Builder::new()
                .name(format!("torva-worker-{i}"))
                .spawn(move || work(&shared, &local))
                .expect("failed to start a VM worker thread")
        })
        .collect();
    if timed {
        let shared = shared.clone();
        let timer = thread::Builder::new()
            .name("torva-timer".into())
            .spawn(move || keep_time(&shared))
            .expect("failed to start the VM timer thread");
        threads.push(timer);
    }
    (shared, threads)
}
