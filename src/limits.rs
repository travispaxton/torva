//! Resource limits for untrusted programs. Each `run` call gets a `Budget`
//! that the fibers of the call and every task they start draw on together.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::fiber::{Fiber, OnExit, Outcome};
use crate::value::{ErrorKind, Exception, Value};

/// What one `run` call, with all the tasks it starts, may consume. A program
/// that exceeds a limit fails with `LimitExceeded`, which it cannot catch.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    /// Jumps and calls.
    pub fuel: Option<u64>,
    /// Wall-clock time from the start of the call.
    pub time: Option<Duration>,
    /// Bytes of registers in use plus bytes of strings created.
    pub memory: Option<usize>,
    /// Tasks running at once. `task.start` waits for a free slot when there is
    /// none; if no task of the call could ever free one, the call fails with
    /// `Deadlock`, which it cannot catch either.
    pub tasks: Option<usize>,
    /// Fibers running at once, which caps how many cores the call uses.
    pub cores: Option<usize>,
    /// How long a host function may take to reply; past it, the call raises
    /// `HostError` in the program. Applies to each host function not in
    /// `host_times`.
    pub host_time: Option<Duration>,
    /// Reply times for particular host functions, by name.
    pub host_times: HashMap<String, Duration>,
}

impl Limits {
    /// Whether runs need a budget at all.
    pub(crate) fn budgeted(&self) -> bool {
        self.fuel.is_some()
            || self.time.is_some()
            || self.memory.is_some()
            || self.tasks.is_some()
            || self.cores.is_some()
    }
}

/// Bytes a register takes.
pub(crate) const REGISTER: usize = 16;

pub(crate) struct Budget {
    /// The fuel limit, and how much of it is free and reserved by slices.
    fuel: Option<(u64, Mutex<Fuel>)>,
    /// When the run started, and its time limit.
    time: Option<(Instant, Duration)>,
    memory_limit: Option<usize>,
    memory: AtomicUsize,
    task_limit: Option<usize>,
    run: Mutex<Run>,
    /// The limit exceeded, or `deadlock`, and for time and memory what was
    /// used of it then.
    exceeded: OnceLock<(&'static str, i128)>,
    cores: Option<(usize, Mutex<Cores>)>,
    limit_woken: AtomicBool,
}

struct Fuel {
    free: u64,
    reserved: u64,
}

/// What `reserve` gives a slice.
pub(crate) enum Slice {
    /// Run for this many jumps and calls.
    Run(u32),
    /// The fuel left is reserved by other slices, which may give some back.
    Wait,
    /// Every unit of fuel is spent.
    Spent,
}

/// What the run's fibers are doing, for the task limit and finding deadlock.
#[derive(Default)]
struct Run {
    tasks: usize,
    /// Fibers that have started and not finished.
    live: usize,
    /// Live fibers waiting on the run itself: for a task slot, or in `await`
    /// on one of its tasks. Signed: a wake can be counted just before the
    /// block it ends.
    blocked: isize,
    /// Fibers waiting in `task.start` for a slot.
    #[expect(
        clippy::vec_box,
        reason = "fibers stay boxed as they move between queues and waiters"
    )]
    slot_waiters: Vec<Box<Fiber>>,
    /// The host's reply to a run that failed on a limit, held by `hold`.
    held: Option<(OnExit, Exception)>,
}

impl Run {
    /// Every live fiber waits on another, and one waits for a task slot only a
    /// finishing task could free: nothing can finish.
    fn deadlocked(&self) -> bool {
        !self.slot_waiters.is_empty() && self.blocked >= self.live as isize
    }
}

/// What a fiber waiting on its run should do next.
pub(crate) enum Wait {
    /// Carry on: a task slot is free.
    Ready(Box<Fiber>),
    /// It is parked until something wakes it.
    Parked,
    /// The run is deadlocked; it now fails with `Deadlock`, and
    /// every waiting fiber must be woken to raise it.
    Deadlock,
}

/// The run's fibers holding a core, and those queued for one.
#[derive(Default)]
struct Cores {
    running: usize,
    waiting: VecDeque<Box<Fiber>>,
}

impl Budget {
    pub fn new(limits: &Limits) -> Budget {
        Budget {
            fuel: limits.fuel.map(|f| {
                let fuel = Fuel {
                    free: f,
                    reserved: 0,
                };
                (f, Mutex::new(fuel))
            }),
            time: limits.time.map(|t| (Instant::now(), t)),
            memory_limit: limits.memory,
            memory: AtomicUsize::new(0),
            task_limit: limits.tasks,
            run: Mutex::default(),
            exceeded: OnceLock::new(),
            limit_woken: AtomicBool::new(false),
            cores: limits.cores.map(|n| (n.max(1), Mutex::default())),
        }
    }

    /// Takes a core for `fiber`, handing it back to run; or queues it, if the
    /// run already uses all its cores, until `free_core` passes it on.
    pub fn claim_core(&self, fiber: Box<Fiber>) -> Option<Box<Fiber>> {
        let Some((limit, cores)) = &self.cores else {
            return Some(fiber);
        };
        let mut cores = cores.lock().unwrap();
        if cores.running < *limit {
            cores.running += 1;
            Some(fiber)
        } else {
            cores.waiting.push_back(fiber);
            None
        }
    }

    /// Gives up a core, returning the next queued fiber, if any, to be
    /// scheduled. It claims the core like any other fiber; if another got there
    /// first, it queues again until that one frees it.
    pub fn free_core(&self) -> Option<Box<Fiber>> {
        let (_, cores) = self.cores.as_ref()?;
        let mut cores = cores.lock().unwrap();
        cores.running -= 1;
        cores.waiting.pop_front()
    }

    /// Which limit was exceeded, if any.
    pub fn exceeded(&self) -> Option<&'static str> {
        self.exceeded.get().map(|(limit, _)| *limit)
    }

    pub fn claim_limit_wake(&self) -> bool {
        self.exceeded().is_some() && !self.limit_woken.swap(true, Ordering::Relaxed)
    }

    /// Describes how the run failed, such as `fuel limit exceeded`; `None`
    /// if it hasn't.
    pub fn reason(&self) -> Option<String> {
        Some(match self.exceeded()? {
            "deadlock" => "deadlock: every task is waiting for a task slot".into(),
            limit => format!("{limit} limit exceeded"),
        })
    }

    /// How much of the exceeded limit the run used, such as `5,012 of 5,000`.
    /// Fuel is read now, so once every fiber has stopped it is the total.
    fn usage(&self) -> Option<String> {
        let (limit, used) = self.exceeded.get()?;
        match *limit {
            "fuel" => self.fuel.as_ref().map(|(limit, fuel)| {
                let fuel = fuel.lock().unwrap();
                let used = limit - fuel.free - fuel.reserved;
                format!(
                    "{} of {}",
                    grouped(used.into()),
                    grouped(i128::from(*limit))
                )
            }),
            "time" => self.time.map(|(_, limit)| {
                format!(
                    "{} of {} ms",
                    grouped(*used),
                    grouped(limit.as_millis() as i128)
                )
            }),
            "memory" => self
                .memory_limit
                .map(|limit| format!("{} of {} bytes", grouped(*used), grouped(limit as i128))),
            _ => None,
        }
    }

    /// The error a fiber of this run fails with once it has exceeded a limit
    /// or deadlocked, at `location`.
    pub fn failure(&self, location: &str) -> Exception {
        if self.exceeded().is_none() {
            self.exceed("fuel");
        }
        let kind = match self.exceeded() {
            Some("deadlock") => ErrorKind::Deadlock,
            _ => ErrorKind::LimitExceeded,
        };
        Exception {
            value: Value::Error(kind),
            message: format!("{location}: {}", self.reason().expect("exceeded")),
        }
    }

    /// Records that `limit` was exceeded; returns whether it was the first.
    pub fn exceed(&self, limit: &'static str) -> bool {
        self.exceed_using(limit, None)
    }

    /// Like `exceed`; `memory` is the total that went over the memory limit.
    fn exceed_using(&self, limit: &'static str, memory: Option<usize>) -> bool {
        let used = match limit {
            "time" => self
                .time
                .map_or(0, |(start, _)| start.elapsed().as_millis() as i128),
            "memory" => memory.unwrap_or_else(|| self.memory.load(Ordering::Relaxed)) as i128,
            _ => 0,
        };
        self.exceeded.set((limit, used)).is_ok()
    }

    /// Holds the host's reply to a run that failed on a limit until every
    /// fiber of the run has stopped, so the usage it reports is the total.
    /// Returns the reply, ready to send, if none are left.
    pub fn hold(&self, reply: OnExit, error: Exception) -> Option<(OnExit, Outcome)> {
        let mut run = self.run.lock().unwrap();
        run.held = Some((reply, error));
        if run.live == 0 {
            self.release_held(&mut run)
        } else {
            None
        }
    }

    fn release_held(&self, run: &mut Run) -> Option<(OnExit, Outcome)> {
        let (reply, mut error) = run.held.take()?;
        if let Some(usage) = self.usage() {
            error.message = format!("{} ({usage})", error.message);
        }
        Some((reply, Err(error)))
    }

    /// Reserves fuel for a slice of at most `max` jumps and calls, so that
    /// fibers running at once can't spend more than the limit between them.
    pub fn reserve(&self, max: u32) -> Slice {
        let Some((_, fuel)) = &self.fuel else {
            return Slice::Run(max);
        };
        let mut fuel = fuel.lock().unwrap();
        let n = fuel.free.min(u64::from(max));
        if n > 0 {
            fuel.free -= n;
            fuel.reserved += n;
            Slice::Run(n as u32)
        } else if fuel.reserved > 0 {
            Slice::Wait
        } else {
            Slice::Spent
        }
    }

    /// Ends a slice that reserved `reserved` and used `used` of it, freeing
    /// the rest for other slices.
    pub fn settle(&self, reserved: u32, used: u32) {
        if let Some((_, fuel)) = &self.fuel {
            let mut fuel = fuel.lock().unwrap();
            fuel.reserved -= u64::from(reserved);
            fuel.free += u64::from(reserved - used);
        }
    }

    /// Records that `bytes` more, which don't fit, exceed the memory limit.
    pub fn exceed_memory(&self, bytes: usize) {
        let total = self.memory.load(Ordering::Relaxed).saturating_add(bytes);
        self.exceed_using("memory", Some(total));
    }

    /// Bytes left under the memory limit, if there is one.
    pub fn room(&self) -> Option<usize> {
        self.memory_limit
            .map(|limit| limit.saturating_sub(self.memory.load(Ordering::Relaxed)))
    }

    /// Whether `bytes` more would stay within the memory limit.
    pub fn fits(&self, bytes: usize) -> bool {
        self.memory_limit
            .is_none_or(|limit| self.memory.load(Ordering::Relaxed) + bytes <= limit)
    }

    /// Counts `bytes` against the memory limit; false once it is exceeded.
    pub fn allocate(&self, bytes: usize) -> bool {
        let total = self.memory.fetch_add(bytes, Ordering::Relaxed) + bytes;
        match self.memory_limit {
            Some(limit) if total > limit => {
                self.exceed_using("memory", Some(total));
                false
            }
            _ => true,
        }
    }

    pub fn release(&self, bytes: usize) {
        self.memory.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Counts a new task against the task limit; false if that exceeds it.
    pub fn fiber_started(&self) {
        self.run.lock().unwrap().live += 1;
    }

    /// Returns a held reply once the last fiber of the run ends.
    pub fn fiber_ended(&self) -> Option<(OnExit, Outcome)> {
        let mut run = self.run.lock().unwrap();
        run.live -= 1;
        if run.live == 0 {
            self.release_held(&mut run)
        } else {
            None
        }
    }

    /// Takes a task slot; false when they are all in use.
    pub fn start_task(&self) -> bool {
        let mut run = self.run.lock().unwrap();
        if self.task_limit.is_some_and(|limit| run.tasks >= limit) {
            return false;
        }
        run.tasks += 1;
        true
    }

    /// Frees a task slot, returning a fiber that was waiting for one.
    pub fn end_task(&self) -> Option<Box<Fiber>> {
        let mut run = self.run.lock().unwrap();
        run.tasks -= 1;
        let waiter = run.slot_waiters.pop()?;
        run.blocked -= 1;
        Some(waiter)
    }

    /// Parks `fiber` until a task slot frees, unless one is free already.
    pub fn wait_for_slot(&self, fiber: Box<Fiber>) -> Wait {
        let mut run = self.run.lock().unwrap();
        if self.exceeded().is_some() || self.task_limit.is_none_or(|limit| run.tasks < limit) {
            return Wait::Ready(fiber);
        }
        run.slot_waiters.push(fiber);
        run.blocked += 1;
        self.check(run)
    }

    /// Records a fiber of this run parking in `await` on one of its tasks.
    pub fn blocked_on_task(&self) -> Wait {
        let mut run = self.run.lock().unwrap();
        run.blocked += 1;
        self.check(run)
    }

    /// Records a fiber that was waiting on its run being woken.
    pub fn unblocked(&self) {
        self.run.lock().unwrap().blocked -= 1;
    }

    /// Fibers waiting for a task slot, woken to raise an interrupt or a limit.
    #[expect(
        clippy::vec_box,
        reason = "fibers stay boxed as they move between queues"
    )]
    pub fn take_slot_waiters(&self) -> Vec<Box<Fiber>> {
        let mut run = self.run.lock().unwrap();
        let waiters = std::mem::take(&mut run.slot_waiters);
        run.blocked -= waiters.len() as isize;
        waiters
    }

    fn check(&self, run: std::sync::MutexGuard<'_, Run>) -> Wait {
        if run.deadlocked() {
            drop(run);
            self.exceed("deadlock");
            Wait::Deadlock
        } else {
            Wait::Parked
        }
    }
}

/// `n` with commas between groups of three digits.
fn grouped(n: i128) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::from(if n < 0 { "-" } else { "" });
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
