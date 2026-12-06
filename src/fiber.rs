use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::heap::Heap;
use crate::limits::{Budget, REGISTER};
use crate::program::Reg;
use crate::scheduler::{Loaded, Run};
use crate::value::{Exception, TaskId, Value};

pub type Outcome = Result<Value, Exception>;

pub type OnExit = Box<dyn FnOnce(Outcome) + Send>;

/// Host data carried by a fiber and inherited by the tasks it starts, such as
/// the event loop a Python caller runs on. Host functions receive it.
pub type Context = Arc<dyn Any + Send + Sync>;

/// Where a finished fiber's result goes.
pub enum Finish {
    /// Started by `async`: kept until a fiber awaits it.
    Task(Arc<Task>),
    /// Started by the host.
    Host(OnExit),
}

pub type Task = Mutex<TaskSlot>;

#[derive(Default)]
pub struct TaskSlot {
    pub done: bool,
    pub result: Option<Outcome>,
    /// The memory the stored result is charged, and to which budget, until
    /// it is taken.
    pub charge: Option<(Arc<Budget>, usize)>,
    /// Fibers blocked in `await` on this task; finishing reschedules them.
    #[expect(
        clippy::vec_box,
        reason = "fibers stay boxed as they move between queues and waiters"
    )]
    pub waiters: Vec<Box<Fiber>>,
}

#[derive(Clone, Copy)]
pub struct Frame {
    pub func: u32,
    pub pc: u32,
    pub base: u32,
    pub ret: Reg,
}

pub struct Fiber {
    /// The program it runs, which the tasks it starts run too.
    pub program: Arc<Loaded>,
    pub frames: Vec<Frame>,
    pub regs: Vec<Value>,
    pub finish: Finish,
    /// The exception a handler last caught, so rethrowing it keeps its description.
    pub caught: Option<Exception>,
    /// Whether this fiber has already been told the VM was interrupted.
    pub signaled: bool,
    pub context: Option<Context>,
    /// The host call this fiber is waiting on, if any.
    pub host_call: Option<(TaskId, Arc<Task>)>,
    /// Its task id, or for a fiber started by the host, a number unique among
    /// the VM's fibers and tasks.
    pub id: u64,
    /// Whether the next instruction was already traced before the fiber
    /// suspended.
    pub rerun: bool,
    /// Whether the fiber has paid for the block it starts in.
    pub entered: bool,
    /// Whether the task start waiting for a slot has already spent fuel.
    pub task_start_paid: bool,
    /// The limits of the `run` call this fiber belongs to.
    pub budget: Option<Arc<Budget>>,
    /// The `run` call this fiber belongs to.
    pub run: Arc<Run>,
    /// This fiber's lists, maps and records.
    pub heap: Heap,
}

impl Fiber {
    /// `args` are standalone values; lists, maps and records among them are
    /// copied into the new fiber's heap.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        program: &Arc<Loaded>,
        id: u64,
        func: u32,
        args: &[Value],
        finish: Finish,
        signaled: bool,
        context: Option<Context>,
        budget: Option<Arc<Budget>>,
        run: Arc<Run>,
    ) -> Box<Fiber> {
        let module = &program.module;
        let function = &module.functions[func as usize];
        let mut heap = Heap::default();
        heap.counts_strings = budget.as_ref().is_some_and(|b| b.has_memory_limit());
        let mut regs = args
            .iter()
            .map(|arg| {
                heap.import(arg, &|name| module.record(name))
                    .expect("arguments were checked or copied out of another heap")
                    .0
            })
            .collect::<Vec<_>>();
        regs.resize(usize::from(function.registers), Value::Nil);
        if let Some(budget) = &budget {
            budget.allocate(regs.len() * REGISTER + heap.bytes);
            budget.fiber_started();
        }
        Box::new(Fiber {
            program: program.clone(),
            frames: vec![Frame {
                func,
                pc: 0,
                base: 0,
                ret: 0,
            }],
            regs,
            finish,
            caught: None,
            signaled,
            context,
            host_call: None,
            rerun: false,
            entered: false,
            task_start_paid: false,
            id,
            budget,
            run,
            heap,
        })
    }

    /// Gives back the fiber's registers to its budget when it ends.
    pub fn release(&self) {
        if let Some(budget) = &self.budget {
            budget.release(self.regs.len() * REGISTER + self.heap.bytes);
        }
    }

    pub fn is_task(&self) -> bool {
        matches!(self.finish, Finish::Task(_))
    }
}
