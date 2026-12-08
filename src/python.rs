//! The `torva` Python extension module.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyList, PyString, PyTuple, PyType};

use crate::limits::{FuelMode, Limits};
use crate::program::{Library, RecordDef, Type, check_libraries, is_symbol};
use crate::value::{ErrorKind, RecordValue, Value};
use crate::{fiber, scheduler, vm};

// Raised when a run exceeds one of its limits.
pyo3::create_exception!(torva, LimitExceeded, PyRuntimeError);
pyo3::create_exception!(torva, Deadlock, PyRuntimeError);
// Raised for source code that does not compile.
pyo3::create_exception!(torva, CompileError, pyo3::exceptions::PyException);

/// Holding `_vm` keeps the VM running until every fiber Python awaits has finished.
struct Completion {
    _vm: Py<PyVirtualMachine>,
    event_loop: Py<PyAny>,
    future: Py<PyAny>,
    classes: Classes,
}

/// What a `run` call's fibers, and the tasks they start, carry for Python:
/// the event loop the call was made on, the classes of its module's records,
/// and the `contextvars` of the call, which host functions run in.
struct RunContext {
    event_loop: Py<PyAny>,
    classes: Classes,
    vars: Py<PyAny>,
}

/// A Torva call to a Python function, made on the event loop of the `run` that
/// started the calling fiber.
struct HostCall {
    function: Arc<Py<PyAny>>,
    is_async: bool,
    /// Whether the function is generic, so its first argument, a record's
    /// name, is passed as the record's class.
    generic: bool,
    /// Whether it takes `**params`, so its last argument, a map, is passed
    /// as keyword arguments.
    named: bool,
    args: Vec<Value>,
    context: Option<fiber::Context>,
    reply: scheduler::Reply,
}

/// Work for the thread that holds the GIL on behalf of the workers.
enum ToPython {
    Finished(Completion, fiber::Outcome),
    Call(HostCall),
}

/// Runs fibers on its own worker threads, which never take the GIL.
#[pyclass(frozen, name = "VirtualMachine")]
struct PyVirtualMachine {
    core: vm::VirtualMachine,
    to_python: Sender<ToPython>,
    /// Set as the VM closes, so a worker waiting to hand the logger a trace
    /// line gives up instead of waiting on a thread that needs the GIL.
    closing: Arc<AtomicBool>,
}

impl Drop for PyVirtualMachine {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Relaxed);
    }
}

/// Lines waiting for the logger, at most; past it, workers wait.
const LOG_QUEUE: usize = 10_000;

/// Sends a line to the logger at a level.
type LogSender = Arc<dyn Fn(scheduler::Level, String) + Send + Sync>;

/// Hands lines to a thread that logs them with `logger.debug`,
/// `logger.info` and so on. Workers never take the GIL, so they can't log
/// themselves.
fn log_sender(logger: Py<PyAny>, closing: Arc<AtomicBool>) -> PyResult<LogSender> {
    let (lines, received) = mpsc::sync_channel::<(scheduler::Level, String)>(LOG_QUEUE);
    thread::Builder::new()
        .name("torva-log".into())
        .spawn(move || {
            while let Ok(first) = received.recv() {
                Python::attach(|py| {
                    let logger = logger.bind(py);
                    for (level, line) in std::iter::once(first).chain(received.try_iter()) {
                        let _ = logger.call_method1(level.name(), ("%s", line));
                    }
                });
            }
        })?;
    Ok(Arc::new(move |level, mut line| {
        loop {
            match lines.try_send((level, line)) {
                Ok(()) => return,
                Err(mpsc::TrySendError::Full((_, back))) if !closing.load(Ordering::Relaxed) => {
                    line = back;
                    thread::sleep(Duration::from_micros(50));
                }
                Err(_) => return,
            }
        }
    }))
}

#[pymethods]
impl PyVirtualMachine {
    #[new]
    /// Runs modules. `bind` maps namespaces to what modules may import from
    /// them: a dict of Python functions, or one of Torva's libraries. `logger`, a `logging.Logger`, gets what programs log
    /// with `log.info(...)` and the like; with `trace`, it also gets every
    /// instruction the VM runs, at DEBUG level.
    #[pyo3(signature = (
        workers = None, bind = None, *,
        fuel = None, fuel_mode = "instructions", time = None, memory = None, tasks = None, cores = None,
        host_time = None, host_times = None, logger = None, trace = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        workers: Option<usize>,
        bind: Option<&Bound<'_, PyDict>>,
        fuel: Option<u64>,
        fuel_mode: &str,
        time: Option<f64>,
        memory: Option<usize>,
        tasks: Option<usize>,
        cores: Option<usize>,
        host_time: Option<f64>,
        host_times: Option<HashMap<String, f64>>,
        logger: Option<Py<PyAny>>,
        trace: bool,
    ) -> PyResult<PyVirtualMachine> {
        if trace && logger.is_none() {
            return Err(PyValueError::new_err("trace needs a logger to trace to"));
        }
        let fuel_mode = match fuel_mode {
            "instructions" => FuelMode::Instructions,
            "control_flow" => FuelMode::ControlFlow,
            _ => {
                return Err(PyValueError::new_err(
                    "fuel_mode must be 'instructions' or 'control_flow'",
                ));
            }
        };
        let seconds = |s: Option<f64>| {
            s.map(Duration::try_from_secs_f64)
                .transpose()
                .map_err(|e| PyValueError::new_err(format!("invalid time: {e}")))
        };
        let limits = Limits {
            fuel,
            time: seconds(time)?,
            memory,
            tasks,
            cores,
            host_time: seconds(host_time)?,
            host_times: host_times
                .unwrap_or_default()
                .into_iter()
                .map(|(name, s)| Ok((name, seconds(Some(s))?.unwrap_or_default())))
                .collect::<PyResult<_>>()?,
        };
        let (functions, libraries) = bound(py, bind)?;
        let given = |name: &String| functions.contains(name).unwrap_or(false);
        if let Some(name) = limits.host_times.keys().find(|name| !given(name)) {
            return Err(PyValueError::new_err(format!(
                "host_times names {name}, which is not a function given"
            )));
        }
        let workers =
            workers.unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()));
        if workers == 0 {
            return Err(PyValueError::new_err("workers must be at least 1"));
        }
        // Each function's signature, from its annotations, as `compile`
        // reads them: the VM checks modules' imports against them.
        let mut signatures = signatures(py, Some(&functions), &mut HostRecords::default())
            .map_err(|e| PyValueError::new_err(e.value(py).to_string()))?;
        let (to_python, received) = mpsc::channel();
        let is_coroutine = py.import("inspect")?.getattr("iscoroutinefunction")?;
        let mut hosts: HashMap<String, (crate::Signature, scheduler::Host)> = HashMap::new();
        for (name, function) in functions.iter() {
            let name: String = name.extract()?;
            let signature = signatures
                .remove(&name)
                .expect("each function has a signature");
            let is_async = is_coroutine.call1((&function,))?.is_truthy()?;
            let generic = function
                .getattr("__type_params__")
                .ok()
                .and_then(|p| p.len().ok())
                .is_some_and(|n| n > 0);
            let named = takes_named(&function)?;
            let function = Arc::new(function.unbind());
            let to_python = to_python.clone();
            let host: scheduler::Host = Box::new(move |args, reply| {
                let call = HostCall {
                    function: function.clone(),
                    is_async,
                    generic,
                    named,
                    args,
                    context: reply.caller().context.clone(),
                    reply,
                };
                let _ = to_python.send(ToPython::Call(call));
            });
            hosts.insert(name, (signature, host));
        }
        let resolve = wrap_pyfunction!(resolve, py)?.into_any().unbind();
        let dispatch = wrap_pyfunction!(dispatch, py)?.into_any().unbind();
        thread::Builder::new()
            .name("torva-python".into())
            .spawn(move || serve(received, resolve, dispatch))?;
        let closing = Arc::new(AtomicBool::new(false));
        let send = logger
            .map(|logger| log_sender(logger, closing.clone()))
            .transpose()?;
        let tracer = send.clone().filter(|_| trace).map(|send| {
            Box::new(move |line: &str| send(scheduler::Level::Debug, line.to_string()))
                as scheduler::Tracer
        });
        let logger = send.map(|send| {
            Box::new(move |level, message: &str| send(level, message.to_string()))
                as scheduler::Logger
        });
        Ok(PyVirtualMachine {
            core: vm::VirtualMachine::with_hosts(
                hosts, libraries, limits, fuel_mode, workers, tracer, logger,
            ),
            to_python,
            closing,
        })
    }

    /// Raises `Interrupted` in fibers started by `run` and `Cancelled` in their tasks.
    fn interrupt(&self) {
        self.core.interrupt();
    }

    /// `module`'s function `name`, to call like a Python function:
    /// `await vm.function(module, "add")(2, 3)` is `await vm.run(module, "add", 2, 3)`,
    /// with the module loaded once. With `signature`, a Python function whose
    /// annotations the program's function must match, as `Module.check` requires.
    #[pyo3(signature = (module, name, signature = None))]
    fn function(
        slf: &Bound<'_, Self>,
        module: &Bound<'_, PyTorvaModule>,
        name: String,
        signature: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFunction> {
        let py = slf.py();
        let program = slf.get().load(module)?;
        if program.module().function(&name).is_none() {
            return Err(PyValueError::new_err(format!("no function {name}")));
        }
        if let Some(signature) = signature {
            let exports = PyDict::new(py);
            exports.set_item(&name, signature)?;
            let mut records = HostRecords::default();
            let exports = signatures(py, Some(&exports), &mut records)?;
            program
                .module()
                .check(&exports, &records.defs)
                .map_err(PyValueError::new_err)?;
        }
        Ok(PyFunction {
            vm: slf.clone().unbind(),
            program,
            classes: module.get().classes(py)?,
            name,
        })
    }

    /// Runs `module`'s function `name` in a new fiber and returns a future for its result.
    #[pyo3(signature = (module, function, *args))]
    fn run<'py>(
        slf: &Bound<'py, Self>,
        module: &Bound<'py, PyTorvaModule>,
        function: &str,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let program = slf.get().load(module)?;
        let classes = module.get().classes(slf.py())?;
        PyVirtualMachine::start(slf, &program, classes, function, args)
    }
}

impl PyVirtualMachine {
    fn load(&self, module: &Bound<'_, PyTorvaModule>) -> PyResult<vm::Program> {
        self.core
            .load(&module.get().module)
            .map_err(PyValueError::new_err)
    }

    fn start<'py>(
        slf: &Bound<'py, Self>,
        program: &vm::Program,
        classes: Classes,
        function: &str,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let args = args
            .iter()
            .map(|arg| to_value(&arg))
            .collect::<PyResult<Vec<_>>>()?;
        let py = slf.py();
        let event_loop = py.import("asyncio")?.call_method0("get_running_loop")?;
        let future = event_loop.call_method0("create_future")?;
        let vars = py.import("contextvars")?.call_method0("copy_context")?;
        let context: fiber::Context = Arc::new(RunContext {
            event_loop: event_loop.clone().unbind(),
            classes: classes.clone(),
            vars: vars.unbind(),
        });
        let completion = Completion {
            _vm: slf.clone().unbind(),
            event_loop: event_loop.unbind(),
            future: future.clone().unbind(),
            classes,
        };
        let vm = slf.get();
        let to_python = vm.to_python.clone();
        vm.core
            .start(
                program,
                function,
                args,
                Box::new(move |result| {
                    let _ = to_python.send(ToPython::Finished(completion, result));
                }),
                Some(context),
            )
            .map_err(PyValueError::new_err)?;
        Ok(future)
    }
}

/// A function of a VM's program; calling it runs it like `VirtualMachine.run`.
#[pyclass(frozen, name = "Function")]
struct PyFunction {
    vm: Py<PyVirtualMachine>,
    program: vm::Program,
    classes: Classes,
    #[pyo3(get)]
    name: String,
}

#[pymethods]
impl PyFunction {
    #[pyo3(signature = (*args))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        PyVirtualMachine::start(
            self.vm.bind(py),
            &self.program,
            self.classes.clone(),
            &self.name,
            args,
        )
    }

    fn __repr__(&self) -> String {
        format!("<torva function {}>", self.name)
    }
}

/// The only thread that waits for the GIL: it resolves futures for finished
/// fibers and schedules Python calls onto their event loops.
fn serve(received: Receiver<ToPython>, resolve: Py<PyAny>, dispatch: Py<PyAny>) {
    while let Ok(first) = received.recv() {
        Python::attach(|py| {
            for message in std::iter::once(first).chain(received.try_iter()) {
                match message {
                    ToPython::Finished(completion, result) => {
                        finish(py, &resolve, completion, result)
                    }
                    ToPython::Call(call) => start_call(py, &dispatch, call),
                }
            }
        });
    }
}

fn finish(py: Python<'_>, resolve: &Py<PyAny>, completion: Completion, result: fiber::Outcome) {
    let (value, failed) = match result.map(|v| to_py(py, v, &completion.classes)) {
        Ok(Ok(value)) => (value, false),
        Ok(Err(err)) => (err.into_value(py).into_any(), true),
        Err(error) => {
            let error = match error.value {
                Value::Error(ErrorKind::LimitExceeded) => LimitExceeded::new_err(error.message),
                Value::Error(ErrorKind::Deadlock) => Deadlock::new_err(error.message),
                _ => PyRuntimeError::new_err(error.message),
            };
            (error.into_value(py).into_any(), true)
        }
    };
    // Fails only once the loop is closed, when nobody can await the result.
    let _ = completion.event_loop.call_method1(
        py,
        "call_soon_threadsafe",
        (resolve, &completion.future, value, failed),
    );
}

fn start_call(py: Python<'_>, dispatch: &Py<PyAny>, call: HostCall) {
    let Some(RunContext {
        event_loop,
        classes,
        vars,
    }) = call
        .context
        .as_ref()
        .and_then(|c| c.downcast_ref::<RunContext>())
    else {
        call.reply.send(Err("no event loop to run on".into()));
        return;
    };
    let mut args = call.args;
    // Named arguments, as keyword arguments, bound to the function.
    let mut function = call.function.clone_ref(py);
    if call.named
        && let Some(Value::Map(entries)) = args.pop()
    {
        let bound = (|| {
            let kwargs = PyDict::new(py);
            for (key, value) in entries.iter() {
                kwargs.set_item(
                    to_py(py, key.clone(), classes)?,
                    to_py(py, value.clone(), classes)?,
                )?;
            }
            let partial = py.import("functools")?.getattr("partial")?;
            PyResult::Ok(partial.call((&function,), Some(&kwargs))?.unbind())
        })();
        match bound {
            Ok(bound) => function = bound,
            Err(error) => {
                call.reply.send(Err(error.to_string()));
                return;
            }
        }
    }
    let args = args
        .into_iter()
        .enumerate()
        .map(|(i, v)| match (i, &v) {
            (0, Value::Str(record)) if call.generic => classes
                .get(record.as_str())
                .map(|class| class.clone_ref(py))
                .ok_or_else(|| PyValueError::new_err(format!("no class for record {record}"))),
            _ => to_py(py, v, classes),
        })
        .collect::<PyResult<Vec<_>>>()
        .and_then(|args| PyTuple::new(py, args));
    let caller = Caller(call.reply.caller().clone());
    let reply = Reply {
        reply: Mutex::new(Some(call.reply)),
    };
    let scheduled = Bound::new(py, reply).and_then(|reply| {
        let result = args.and_then(|args| {
            event_loop.call_method1(
                py,
                "call_soon_threadsafe",
                (
                    dispatch,
                    &function,
                    args,
                    call.is_async,
                    &reply,
                    vars,
                    caller,
                ),
            )
        });
        if let Err(error) = &result {
            reply.get().send(Err(error.to_string()));
        }
        result
    });
    // Any failure was already sent to the waiting fiber.
    drop(scheduled);
}

/// The run a Python host function was called from, for `charge`.
#[pyclass(frozen)]
struct Caller(scheduler::Caller);

/// The `Caller` of the host call running, in its `contextvars`.
static CALLER: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();

fn caller_var(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    CALLER
        .get_or_try_init(py, || {
            let var = py.import("contextvars")?.getattr("ContextVar")?;
            Ok::<_, PyErr>(var.call1(("torva_caller",))?.unbind())
        })
        .map(|var| var.bind(py))
}

/// Spends `fuel` of the run's fuel limit on a host function's work, as it
/// goes; see `torva.pyi`.
#[pyfunction]
fn charge(py: Python<'_>, fuel: u64) -> PyResult<()> {
    let caller = caller_var(py)?.call_method1("get", (py.None(),))?;
    let Ok(caller) = caller.cast::<Caller>() else {
        return Err(PyRuntimeError::new_err(
            "torva.charge is for host functions a program calls",
        ));
    };
    caller.get().0.charge(fuel).map_err(LimitExceeded::new_err)
}

/// Runs on the event loop: starts a Python function, awaiting it if it is
/// `async def` and otherwise running it in the loop's default thread pool.
/// It runs in a copy of `vars`, the `contextvars` of the `run` call that led
/// to it; a copy, since calls of one run may be running at once. The copy
/// holds its `caller`, for `charge`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dispatch(
    py: Python<'_>,
    function: &Bound<'_, PyAny>,
    args: &Bound<'_, PyTuple>,
    is_async: bool,
    reply: &Bound<'_, Reply>,
    vars: &Bound<'_, PyAny>,
    caller: Bound<'_, Caller>,
) -> PyResult<()> {
    let event_loop = py.import("asyncio")?.call_method0("get_running_loop")?;
    let vars = vars.call_method0("copy")?;
    vars.call_method1("run", (caller_var(py)?.getattr("set")?, caller))?;
    let mut call = vec![function.clone()];
    call.extend(args.iter());
    let started = if is_async {
        vars.call_method1("run", PyTuple::new(py, call)?)
            .and_then(|coroutine| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("context", &vars)?;
                event_loop.call_method("create_task", (coroutine,), Some(&kwargs))
            })
    } else {
        let mut run = vec![py.None().into_bound(py), vars.getattr("run")?];
        run.extend(call);
        event_loop.call_method1("run_in_executor", PyTuple::new(py, run)?)
    };
    match started {
        Ok(future) => {
            future.call_method1("add_done_callback", (reply,))?;
        }
        Err(error) => reply.get().send(Err(error.to_string())),
    }
    Ok(())
}

/// Delivers a Python call's result to the waiting fiber. Called as the
/// future's done-callback.
#[pyclass(frozen)]
struct Reply {
    reply: Mutex<Option<scheduler::Reply>>,
}

impl Reply {
    fn send(&self, result: Result<Value, String>) {
        if let Some(reply) = self.reply.lock().unwrap().take() {
            reply.send(result);
        }
    }
}

#[pymethods]
impl Reply {
    fn __call__(&self, future: &Bound<'_, PyAny>) {
        let result = match future.call_method0("result") {
            Ok(value) => to_value(&value).map_err(|e| format!("a value Torva cannot hold: {e}")),
            Err(error) => Err(error.to_string()),
        };
        self.send(result);
    }
}

/// The attribute `optional` sets on an export's Python function.
const OPTIONAL: &str = "__torva_optional__";

/// `function`, an export, marked as one the program may leave out: if the
/// program defines it, it must still have its signature. `function` itself
/// is left as it was; the mark is on a `functools.partial` of it.
#[pyfunction]
fn optional<'py>(function: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let marked = function
        .py()
        .import("functools")?
        .getattr("partial")?
        .call1((function,))?;
    marked.setattr(OPTIONAL, true)?;
    Ok(marked)
}

#[pyfunction]
fn resolve(future: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>, failed: bool) -> PyResult<()> {
    if future.call_method0("done")?.is_truthy()? {
        return Ok(());
    }
    let method = if failed {
        "set_exception"
    } else {
        "set_result"
    };
    future.call_method1(method, (value,))?;
    Ok(())
}

/// Python data nested deeper than this, including any that contains itself,
/// is refused.
const MAX_DEPTH: usize = 1_000;

/// `torva.Record`, made when the module is imported.
static RECORD: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();

const RECORD_SOURCE: &std::ffi::CStr = cr#"
class Record(dict):
    """A Torva record: its fields as a dict, and the record's name.

    A subclass declares a record type the host gives programs: its class name
    is the record's name, and its annotations are the fields, in order. Its
    instances take their fields as keywords: `Point(x=1.0, y=2.0)`."""

    __slots__ = ("name",)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.__bases__ != (Record,):
            raise TypeError(f"record {cls.__name__} must subclass Record alone")

    def __init__(self, *args, **more):
        if type(self) is Record:
            if not args:
                raise TypeError("Record() needs the record's name")
            name, *args = args
        else:
            name = type(self).__name__
        super().__init__(*args, **more)
        self.name = name

    @classmethod
    def _from_torva(cls, name, fields):
        record = dict.__new__(cls)
        dict.update(record, fields)
        record.name = name
        return record

    def __repr__(self):
        return f"{self.name}({dict.__repr__(self)})"
"#;

fn make_record_class(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let globals = PyDict::new(py);
    globals.set_item("__name__", "torva")?;
    py.run(RECORD_SOURCE, Some(&globals), None)?;
    Ok(globals
        .get_item("Record")?
        .expect("the source defines Record")
        .unbind())
}

fn record_class(py: Python<'_>) -> &Bound<'_, PyAny> {
    RECORD
        .get(py)
        .expect("made when torva is imported")
        .bind(py)
}

fn to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    to_value_at(obj, 0)
}

/// Converts Python data: lists to lists, `Record`s to records, dicts to maps
/// (and, where a record is expected, to that record), and the scalars to their
/// Torva equivalents.
fn to_value_at(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    if depth == MAX_DEPTH {
        return Err(PyValueError::new_err(
            "data nested too deeply, or containing itself",
        ));
    }
    if obj.is_none() {
        Ok(Value::Nil)
    } else if obj.is_instance_of::<PyBool>() {
        Ok(Value::Bool(obj.extract()?))
    } else if obj.is_instance_of::<PyFloat>() {
        Ok(Value::Float(obj.extract()?))
    } else if let Ok(s) = obj.cast::<PyString>() {
        Ok(Value::Str(Arc::new(s.to_cow()?.into_owned())))
    } else if let Ok(list) = obj.cast::<PyList>() {
        let items = list
            .iter()
            .map(|item| to_value_at(&item, depth + 1))
            .collect::<PyResult<_>>()?;
        Ok(Value::List(Arc::new(items)))
    } else if obj.is_instance(record_class(obj.py()))? {
        let fields = obj
            .cast::<PyDict>()?
            .iter()
            .map(|(k, v)| {
                let name = k
                    .extract::<String>()
                    .map_err(|_| PyValueError::new_err("record fields are named by strings"))?;
                Ok((name, to_value_at(&v, depth + 1)?))
            })
            .collect::<PyResult<_>>()?;
        Ok(Value::Record(Arc::new(RecordValue {
            name: obj.getattr("name")?.extract()?,
            fields,
        })))
    } else if let Ok(dict) = obj.cast::<PyDict>() {
        let entries = dict
            .iter()
            .map(|(k, v)| Ok((to_value_at(&k, depth + 1)?, to_value_at(&v, depth + 1)?)))
            .collect::<PyResult<_>>()?;
        Ok(Value::Map(Arc::new(entries)))
    } else {
        Ok(Value::Int(obj.extract()?))
    }
}

/// The Python classes of a program's records, by record name.
type Classes = Arc<HashMap<String, Py<PyAny>>>;

/// Converts to Python: lists to lists, maps to dicts and records to their
/// `classes`, or to `Record`s.
fn to_py(py: Python<'_>, value: Value, classes: &Classes) -> PyResult<Py<PyAny>> {
    match value {
        Value::Nil => Ok(py.None()),
        Value::Bool(b) => b.into_py_any(py),
        Value::Int(i) => i.into_py_any(py),
        Value::Float(x) => x.into_py_any(py),
        Value::Str(s) => s.as_str().into_py_any(py),
        Value::Task(id) => id.into_py_any(py),
        Value::Error(kind) => kind.name().into_py_any(py),
        Value::List(items) => {
            let items = items
                .iter()
                .map(|item| to_py(py, item.clone(), classes))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_py_any(py)
        }
        Value::Map(entries) => {
            let dict = PyDict::new(py);
            for (key, value) in entries.iter() {
                dict.set_item(
                    to_py(py, key.clone(), classes)?,
                    to_py(py, value.clone(), classes)?,
                )?;
            }
            dict.into_py_any(py)
        }
        Value::Record(record) => {
            let fields = PyDict::new(py);
            for (name, value) in &record.fields {
                fields.set_item(name, to_py(py, value.clone(), classes)?)?;
            }
            let class = match classes.get(&record.name) {
                Some(class) => class.bind(py),
                None => record_class(py),
            };
            Ok(class
                .call_method1("_from_torva", (&record.name, fields))?
                .unbind())
        }
        Value::Ref(_) => Err(PyRuntimeError::new_err(
            "internal error: a heap reference left its fiber",
        )),
    }
}

/// One of Torva's libraries, `torva.task`, `torva.log` or `torva.math`,
/// which `bind` binds to a namespace.
#[pyclass(frozen, name = "Library")]
pub struct PyLibrary {
    library: Library,
}

#[pymethods]
impl PyLibrary {
    fn __repr__(&self) -> String {
        format!("torva.{}", self.library.name())
    }
}

/// A `bind` argument, split: the host's functions by their names in their
/// namespaces, `host.log` for `log` in the dict bound to `host`, and
/// Torva's libraries by their paths.
fn bound<'py>(
    py: Python<'py>,
    bind: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Bound<'py, PyDict>, HashMap<String, Library>)> {
    let functions = PyDict::new(py);
    let mut libraries = HashMap::new();
    if let Some(bind) = bind {
        bind_names(bind, "", &functions, &mut libraries)?;
    }
    check_libraries(libraries.keys(), &|name| {
        functions.contains(name).unwrap_or(false)
    })
    .map_err(PyValueError::new_err)?;
    Ok((functions, libraries))
}

/// Flattens nested namespaces: `{"std": {"math": torva.math}}` binds the
/// library at `std.math`, and `{"db": {"query": query}}` the function
/// `db.query`.
fn bind_names<'py>(
    namespace: &Bound<'py, PyDict>,
    prefix: &str,
    functions: &Bound<'py, PyDict>,
    libraries: &mut HashMap<String, Library>,
) -> PyResult<()> {
    for (name, value) in namespace.iter() {
        let name: String = name.extract()?;
        if !is_symbol(&name) {
            let place = if prefix.is_empty() { "bind" } else { prefix };
            return Err(PyValueError::new_err(format!(
                "{name:?} in {place} is not a name; nest dicts for deeper namespaces"
            )));
        }
        let path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}.{name}")
        };
        if let Ok(library) = value.cast::<PyLibrary>() {
            libraries.insert(path, library.get().library);
        } else if let Ok(inner) = value.cast::<PyDict>() {
            bind_names(inner, &path, functions, libraries)?;
        } else if prefix.is_empty() {
            return Err(PyValueError::new_err(format!(
                "bind[{path:?}] must be a dict or a torva library"
            )));
        } else if value.is_callable() {
            functions.set_item(path, value)?;
        } else {
            return Err(PyValueError::new_err(format!(
                "{path} must be a function, a dict or a torva library"
            )));
        }
    }
    Ok(())
}

/// Compiles Torva source. `bind` maps namespaces to what the host binds
/// there: a dict of Python functions, whose annotations give their types,
/// or one of Torva's libraries; `exports` maps the names of the functions
/// the program must define to Python functions with their signatures. The
/// `Record` subclasses those annotations name, and any in `records`, are
/// records the program can use without declaring them. `modules(path)`
/// gives the source of the module a program imports by `path`, like
/// `sales.pricing`, or None if there's no such module; it's never asked
/// about a namespace the host binds.
#[pyfunction]
#[pyo3(signature = (
    source, bind = None, exports = None, records = None, resolve = None, checks = None,
    modules = None,
))]
#[allow(clippy::too_many_arguments)]
fn compile(
    py: Python<'_>,
    source: &str,
    bind: Option<&Bound<'_, PyDict>>,
    exports: Option<&Bound<'_, PyDict>>,
    records: Option<&Bound<'_, PyAny>>,
    resolve: Option<&Bound<'_, PyAny>>,
    checks: Option<&Bound<'_, PyDict>>,
    modules: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTorvaModule> {
    let mut found = HostRecords::default();
    found.add_all(records)?;
    let (functions, libraries) = bound(py, bind)?;
    let hosts = signatures(py, Some(&functions), &mut found)?;
    let exports = signatures(py, exports, &mut found)?;
    let checks: HashMap<String, Py<PyAny>> = match checks {
        Some(checks) => checks.extract()?,
        None => HashMap::new(),
    };
    named_are_checked(&hosts, &exports, &checks)?;
    if let Some(resolve) = resolve {
        let wanted =
            crate::compiler::wanted_records(source).map_err(|e| compile_error(py, source, e))?;
        for name in wanted {
            if found.defs.iter().all(|d| d.name != name) {
                found.resolve(resolve, &name)?;
            }
        }
    }
    let mut check = host_check(&checks, found.classes());
    let mut sources = ModuleSources::new(modules);
    let compiled = py.detach(|| {
        let given = sources.given();
        let mut ask = |path: &str| sources.ask(path);
        let modules: Option<&mut crate::Modules> = if given { Some(&mut ask) } else { None };
        crate::compiler::compile_linked(
            source,
            &hosts,
            &libraries,
            &exports,
            &found.defs,
            &mut check,
            true,
            modules,
        )
    });
    sources.raised()?;
    let module = compiled.map_err(|e| compile_error(py, source, e))?;
    Ok(PyTorvaModule {
        module: Arc::new(module),
        classes: Mutex::new(Arc::new(found.classes())),
    })
}

/// Each byte offset into `source` that starts a character, and its end, as
/// a count of characters.
fn char_offsets(source: &str) -> Vec<usize> {
    let mut chars: Vec<usize> = vec![0; source.len() + 1];
    let mut count = 0;
    for (byte, _) in source.char_indices() {
        chars[byte] = count;
        count += 1;
    }
    chars[source.len()] = count;
    chars
}

/// Python's `modules`, if given: `modules(path)`, which gives the source of
/// the module at `path`, or None; or a mapping of paths to sources, whose
/// paths imports complete to. And what it raised, raised in place of the
/// compile error it causes.
struct ModuleSources {
    modules: Option<Py<PyAny>>,
    mapping: bool,
    raised: Option<PyErr>,
}

impl ModuleSources {
    fn new(modules: Option<&Bound<'_, PyAny>>) -> Self {
        ModuleSources {
            mapping: modules.is_some_and(|m| !m.is_callable()),
            modules: modules.map(|m| m.clone().unbind()),
            raised: None,
        }
    }

    fn given(&self) -> bool {
        self.modules.is_some()
    }

    /// The modules' paths, if `modules` is a mapping.
    fn paths(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        match &self.modules {
            Some(modules) if self.mapping => modules
                .bind(py)
                .call_method0("keys")?
                .try_iter()?
                .map(|path| path?.extract())
                .collect(),
            _ => Ok(Vec::new()),
        }
    }

    fn ask(&mut self, path: &str) -> Result<Option<String>, String> {
        let Some(modules) = &self.modules else {
            return Ok(None);
        };
        let mapping = self.mapping;
        Python::attach(|py| {
            let found = if mapping {
                modules.call_method1(py, "get", (path,))?
            } else {
                modules.call1(py, (path,))?
            };
            if found.is_none(py) {
                return Ok(None);
            }
            found.extract::<String>(py).map(Some)
        })
        .map_err(|error| {
            let message = Python::attach(|py| error.value(py).to_string());
            self.raised = Some(error);
            message
        })
    }

    fn raised(&mut self) -> PyResult<()> {
        self.raised.take().map_or(Ok(()), Err)
    }
}

/// Refuses `**params` but on a host function with a check, which is what
/// sees the arguments it receives.
fn named_are_checked(
    hosts: &HashMap<String, crate::Signature>,
    exports: &HashMap<String, crate::Signature>,
    checks: &HashMap<String, Py<PyAny>>,
) -> PyResult<()> {
    if let Some(name) = exports.iter().find(|(_, s)| s.named).map(|(n, _)| n) {
        return Err(CompileError::new_err(format!(
            "python function {name} takes **, which only a host function may"
        )));
    }
    let mut unchecked: Vec<&String> = hosts
        .iter()
        .filter(|(name, s)| s.named && !checks.contains_key(*name))
        .map(|(name, _)| name)
        .collect();
    unchecked.sort();
    match unchecked.first() {
        Some(name) => Err(CompileError::new_err(format!(
            "host function {name} takes **, so checks needs one for it, to check what it's given"
        ))),
        None => Ok(()),
    }
}

/// A check for `compile_checked` that calls `checks[function](record?,
/// *args)` for each host call, with an `Arg` for each argument, and the
/// record's class: one of `classes`, or one made for a record the source
/// declares.
fn host_check(
    checks: &HashMap<String, Py<PyAny>>,
    mut classes: HashMap<String, Py<PyAny>>,
) -> impl FnMut(&crate::compiler::HostCall, &[RecordDef]) -> Result<(), String> + '_ {
    let no_classes: Classes = Arc::new(HashMap::new());
    move |call, defs| {
        let Some(checker) = checks.get(&call.function) else {
            return Ok(());
        };
        Python::attach(|py| {
            let mut args = Vec::new();
            if let Some(record) = &call.record {
                declared_classes(py, defs, &mut classes)?;
                args.push(match classes.get(record) {
                    Some(class) => class.clone_ref(py),
                    None => record.into_py_any(py)?,
                });
            }
            for arg in &call.args {
                args.push(PyArg::new(py, arg, &no_classes)?.into_any());
            }
            let named = PyDict::new(py);
            for (name, arg) in &call.named {
                named.set_item(name, PyArg::new(py, arg, &no_classes)?)?;
            }
            checker.call(py, PyTuple::new(py, args)?, Some(&named))?;
            Ok::<(), PyErr>(())
        })
        .map_err(|error| Python::attach(|py| error.value(py).to_string()))
    }
}

/// `source` in the standard layout; raises CompileError if it doesn't lex
/// or parse.
#[pyfunction]
fn format(py: Python<'_>, source: &str) -> PyResult<String> {
    py.detach(|| crate::compiler::format(source))
        .map_err(|e| compile_error(py, source, e))
}

/// The count of characters before byte `offset` of `source`.
fn chars_before(source: &str, offset: usize) -> usize {
    source
        .get(..offset)
        .map_or(0, |before| before.chars().count())
}

/// A CompileError for `error` in `source`, with its `line`, and the `start`
/// and `end` of the source it's about, in characters, if known.
fn compile_error(py: Python<'_>, source: &str, error: crate::CompileError) -> PyErr {
    let err = CompileError::new_err(error.message.clone());
    let value = err.value(py);
    let (start, end) = error
        .span
        .map(|(start, end)| (chars_before(source, start), chars_before(source, end)))
        .unzip();
    for (name, number) in [("line", error.line()), ("start", start), ("end", end)] {
        if let Err(e) = value.setattr(name, number) {
            return e;
        }
    }
    err
}

/// The host's signatures and records, as for `compile`, for source being
/// edited: a record `resolve` can't find is left out, not an error.
fn for_editor<'py>(
    py: Python<'py>,
    source: &str,
    bind: Option<&Bound<'py, PyDict>>,
    exports: Option<&Bound<'py, PyDict>>,
    records: Option<&Bound<'py, PyAny>>,
    resolve: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Host, HostRecords)> {
    let mut found = HostRecords::default();
    found.add_all(records)?;
    let (functions, libraries) = bound(py, bind)?;
    let hosts = signatures(py, Some(&functions), &mut found)?;
    signatures(py, exports, &mut found)?;
    if let Some(resolve) = resolve
        && let Ok(wanted) = crate::compiler::wanted_records(source)
    {
        for name in wanted {
            if found.defs.iter().all(|d| d.name != name) {
                found.resolve(resolve, &name)?;
            }
        }
    }
    Ok(((hosts, libraries), found))
}

/// The host's function signatures and the libraries it binds, by path.
type Host = (HashMap<String, crate::Signature>, HashMap<String, Library>);

/// Everything wrong with `source`, which may be mid-edit, the type of each
/// expression, and where to color the strings passed to functions `strings`
/// has languages for: {"errors": [{"line", "message", "start", "end"}],
/// "types": [{"start", "end", "type"}], "highlights": [{"start", "end",
/// "kind", "hover"?}], "hovers": [{"start", "end", "hover", "definition"}]},
/// with offsets
/// counted in characters. `host`,
/// `exports`, `records`, `resolve` and `checks` are as for `compile`.
#[pyfunction]
#[pyo3(signature = (
    source, bind = None, exports = None, records = None, resolve = None, checks = None,
    strings = None, modules = None,
))]
#[allow(clippy::too_many_arguments)]
fn analyze<'py>(
    py: Python<'py>,
    source: &str,
    bind: Option<&Bound<'py, PyDict>>,
    exports: Option<&Bound<'py, PyDict>>,
    records: Option<&Bound<'py, PyAny>>,
    resolve: Option<&Bound<'py, PyAny>>,
    checks: Option<&Bound<'py, PyDict>>,
    strings: Option<&Bound<'py, PyDict>>,
    modules: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ((hosts, libraries), found) = for_editor(py, source, bind, exports, records, resolve)?;
    let languages: HashMap<String, Py<PyAny>> = match strings {
        Some(strings) => strings.extract()?,
        None => HashMap::new(),
    };
    let checks: HashMap<String, Py<PyAny>> = match checks {
        Some(checks) => checks.extract()?,
        None => HashMap::new(),
    };
    let mut check = host_check(&checks, found.classes());
    let mut sources = ModuleSources::new(modules);
    let analysis = py.detach(|| {
        let given = sources.given();
        let mut ask = |path: &str| sources.ask(path);
        let modules: Option<&mut crate::Modules> = if given { Some(&mut ask) } else { None };
        crate::compiler::analyze_with(
            source,
            &hosts,
            &libraries,
            &found.defs,
            Some(&mut check),
            modules,
        )
    });
    sources.raised()?;
    let chars = char_offsets(source);
    // The same, in the modules definitions are in.
    let module_chars: HashMap<&String, Vec<usize>> = analysis
        .modules
        .iter()
        .map(|(path, source)| (path, char_offsets(source)))
        .collect();
    let errors = PyList::empty(py);
    for error in &analysis.errors {
        let item = PyDict::new(py);
        item.set_item("line", error.line())?;
        item.set_item("message", error.text())?;
        item.set_item("start", error.span.map(|(start, _)| chars[start]))?;
        item.set_item("end", error.span.map(|(_, end)| chars[end]))?;
        errors.append(item)?;
    }
    let mut spans: Vec<_> = analysis.types.into_iter().collect();
    spans.sort_by_key(|((start, end), _)| (*start, std::cmp::Reverse(*end)));
    let types = PyList::empty(py);
    for ((start, end), t) in spans {
        let item = PyDict::new(py);
        item.set_item("start", chars[start])?;
        item.set_item("end", chars[end])?;
        item.set_item("type", t.to_string())?;
        types.append(item)?;
    }
    let result = PyDict::new(py);
    result.set_item("errors", errors)?;
    result.set_item("types", types)?;
    result.set_item(
        "highlights",
        highlights(py, &analysis.strings, &languages, &chars)?,
    )?;
    let hovers = PyList::empty(py);
    for hover in &analysis.hovers {
        let item = PyDict::new(py);
        item.set_item("start", chars[hover.start])?;
        item.set_item("end", chars[hover.end])?;
        item.set_item("hover", hover.text.as_deref())?;
        let in_module = hover
            .module
            .as_ref()
            .and_then(|path| module_chars.get(path));
        let definition = match (hover.definition, &hover.module) {
            (Some(_), Some(_)) if in_module.is_none() => None,
            (Some((start, end)), module) => {
                let chars = in_module.unwrap_or(&chars);
                let at = PyDict::new(py);
                at.set_item("start", chars[start])?;
                at.set_item("end", chars[end])?;
                at.set_item("module", module.as_deref())?;
                Some(at)
            }
            (None, _) => None,
        };
        item.set_item("definition", definition)?;
        hovers.append(item)?;
    }
    result.set_item("hovers", hovers)?;
    result.set_item("modules", analysis.modules)?;
    Ok(result)
}

/// What can follow the `.` before `offset`, a count of characters into
/// `source`: {"of": TYPE, "members": [{"name", "detail", "kind"}]}, or None.
/// `host`, `exports`, `records` and `resolve` are as for `compile`. In a
/// string passed to function `f`, `strings[f].complete(text, offset, record,
/// index)` says what can go there, if `strings[f]` has `complete`.
#[pyfunction]
#[pyo3(signature = (
    source, offset, bind = None, exports = None, records = None, resolve = None, strings = None,
    modules = None,
))]
#[allow(clippy::too_many_arguments)]
fn complete<'py>(
    py: Python<'py>,
    source: &str,
    offset: usize,
    bind: Option<&Bound<'py, PyDict>>,
    exports: Option<&Bound<'py, PyDict>>,
    records: Option<&Bound<'py, PyAny>>,
    resolve: Option<&Bound<'py, PyAny>>,
    strings: Option<&Bound<'py, PyDict>>,
    modules: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let ((hosts, libraries), found) = for_editor(py, source, bind, exports, records, resolve)?;
    let languages: HashMap<String, Py<PyAny>> = match strings {
        Some(strings) => strings.extract()?,
        None => HashMap::new(),
    };
    // The language's error, raised once completion is done.
    let mut failed: Option<PyErr> = None;
    let mut ask = |arg: &crate::StringArg, at: usize| -> Option<Vec<crate::Member>> {
        let language = languages.get(&arg.function)?;
        let offset = arg.text.get(..at)?.chars().count();
        Python::attach(|py| string_members(language.bind(py), arg, offset)).unwrap_or_else(
            |error| {
                failed = Some(error);
                None
            },
        )
    };
    let mut sources = ModuleSources::new(modules);
    let paths = sources.paths(py)?;
    let completion = py.detach(|| {
        let given = sources.given();
        let mut source_of = |path: &str| sources.ask(path);
        let modules: Option<&mut crate::Modules> = if given { Some(&mut source_of) } else { None };
        crate::compiler::complete_with(
            source,
            offset,
            &hosts,
            &libraries,
            &found.defs,
            &mut ask,
            modules,
            &paths,
        )
    });
    sources.raised()?;
    if let Some(error) = failed {
        return Err(error);
    }
    let Some(completion) = completion else {
        return Ok(None);
    };
    let result = PyDict::new(py);
    result.set_item("of", completion.of)?;
    let members = PyList::empty(py);
    for member in completion.members {
        let item = PyDict::new(py);
        item.set_item("name", member.name)?;
        item.set_item("detail", member.detail)?;
        item.set_item("kind", member.kind)?;
        members.append(item)?;
    }
    result.set_item("members", members)?;
    Ok(Some(result))
}

/// What `language.complete` says can go `offset` characters into string
/// argument `arg`; None if it has no `complete` or says None.
fn string_members(
    language: &Bound<'_, PyAny>,
    arg: &crate::StringArg,
    offset: usize,
) -> PyResult<Option<Vec<crate::Member>>> {
    if !language.hasattr("complete")? {
        return Ok(None);
    }
    let found = language.call_method1(
        "complete",
        (
            &arg.text,
            offset,
            arg.record.clone(),
            arg.index,
            named_types(language.py(), arg)?,
        ),
    )?;
    if found.is_none() {
        return Ok(None);
    }
    let mut members = Vec::new();
    for item in found.try_iter()? {
        let item = item?;
        let get = |key: &str, default: &str| -> PyResult<String> {
            let value = item.call_method1("get", (key,))?;
            Ok(if value.is_none() {
                default.to_string()
            } else {
                value.extract()?
            })
        };
        members.push(crate::Member {
            name: item.get_item("name")?.extract()?,
            detail: get("detail", "")?,
            kind: get("kind", "text")?,
        });
    }
    Ok(Some(members))
}

/// The named arguments of a string argument's call, for its language: a
/// dict of each name to its value's type, or None if it has none.
fn named_types<'py>(py: Python<'py>, arg: &crate::StringArg) -> PyResult<Bound<'py, PyDict>> {
    let named = PyDict::new(py);
    for argument in &arg.named {
        named.set_item(&argument.name, argument.ty.clone())?;
    }
    Ok(named)
}

/// Where to color the strings `strings` passes to the functions `languages`
/// has languages for: [{"start", "end", "kind", "hover"?}], with `chars`
/// turning byte offsets into character offsets.
fn highlights<'py>(
    py: Python<'py>,
    strings: &[crate::StringArg],
    languages: &HashMap<String, Py<PyAny>>,
    chars: &[usize],
) -> PyResult<Bound<'py, PyList>> {
    let result = PyList::empty(py);
    for arg in strings {
        let Some(language) = languages.get(&arg.function).map(|l| l.bind(py)) else {
            continue;
        };
        if !language.hasattr("highlight")? {
            continue;
        }
        let parts = language.call_method1(
            "highlight",
            (
                &arg.text,
                arg.record.clone(),
                arg.index,
                named_types(py, arg)?,
            ),
        )?;
        if parts.is_none() {
            continue;
        }
        let base = chars[arg.start];
        let length = arg.text.chars().count();
        for part in parts.try_iter()? {
            // (start, end, kind), or with what hovering over it shows,
            // (start, end, kind, hover).
            let part = part?;
            let (start, end, kind, hover): (usize, usize, String, Option<String>) =
                match part.len()? {
                    3 => {
                        let (start, end, kind) = part.extract()?;
                        (start, end, kind, None)
                    }
                    _ => part.extract()?,
                };
            // What's outside the string isn't its to color.
            if start >= end || end > length {
                continue;
            }
            let item = PyDict::new(py);
            item.set_item("start", base + start)?;
            item.set_item("end", base + end)?;
            item.set_item("kind", kind)?;
            if let Some(hover) = hover {
                item.set_item("hover", hover)?;
            }
            result.append(item)?;
        }
    }
    Ok(result)
}

/// An argument of a host call, for a `checks` function.
#[pyclass(frozen, get_all, name = "Arg")]
struct PyArg {
    /// Its type in the source, like `str` or `list[any]`.
    r#type: String,
    /// Its value if it's a literal, otherwise None.
    value: Py<PyAny>,
    /// Whether it's a literal (a string, number, bool or nil).
    literal: bool,
    /// Its items if it's a list literal, otherwise None.
    items: Option<Vec<Py<PyArg>>>,
    /// Its keys and values if it's a map literal, otherwise None.
    entries: Option<Vec<(Py<PyArg>, Py<PyArg>)>>,
}

impl PyArg {
    fn new(py: Python<'_>, arg: &crate::compiler::Arg, classes: &Classes) -> PyResult<Py<PyArg>> {
        let value = match &arg.value {
            Some(value) => to_py(py, value.clone(), classes)?,
            None => py.None(),
        };
        let items = match &arg.items {
            Some(items) => Some(
                items
                    .iter()
                    .map(|item| PyArg::new(py, item, classes))
                    .collect::<PyResult<_>>()?,
            ),
            None => None,
        };
        let entries = match &arg.entries {
            Some(entries) => Some(
                entries
                    .iter()
                    .map(|(k, v)| Ok((PyArg::new(py, k, classes)?, PyArg::new(py, v, classes)?)))
                    .collect::<PyResult<_>>()?,
            ),
            None => None,
        };
        Py::new(
            py,
            PyArg {
                r#type: arg.ty.to_string(),
                value,
                literal: arg.value.is_some(),
                items,
                entries,
            },
        )
    }
}

#[pymethods]
impl PyArg {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let shown = if self.literal {
            format!(", value={}", self.value.bind(py).repr()?)
        } else if let Some(items) = &self.items {
            let items: Vec<String> = items
                .iter()
                .map(|item| item.get().__repr__(py))
                .collect::<PyResult<_>>()?;
            format!(", items=[{}]", items.join(", "))
        } else if let Some(entries) = &self.entries {
            let entries: Vec<String> = entries
                .iter()
                .map(|(k, v)| {
                    Ok(format!(
                        "{}: {}",
                        k.get().__repr__(py)?,
                        v.get().__repr__(py)?
                    ))
                })
                .collect::<PyResult<_>>()?;
            format!(", entries={{{}}}", entries.join(", "))
        } else {
            String::new()
        };
        Ok(format!("Arg(type={:?}{shown})", self.r#type))
    }
}

/// The records a host declares: `Record` subclasses, in the order found.
#[derive(Default)]
struct HostRecords {
    defs: Vec<RecordDef>,
    classes: Vec<Py<PyAny>>,
    /// The type parameter of the generic function whose annotations are
    /// being read, if any.
    type_param: Option<Py<PyAny>>,
}

impl HostRecords {
    /// Asks `resolve` for record `name`, adding the class it returns; does
    /// nothing if it returns None.
    fn resolve(&mut self, resolve: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
        let class = resolve.call1((name,))?;
        if class.is_none() {
            return Ok(false);
        }
        let Some(Type::Record(_, found)) = self.record(&class, 0)? else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "resolve({name:?}) must return a Record subclass or None, not {}",
                class.repr()?
            )));
        };
        if *found != *name {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "resolve({name:?}) returned record {found}"
            )));
        }
        Ok(true)
    }

    /// Adds each `Record` subclass in `records`, an iterable.
    fn add_all(&mut self, records: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(records) = records else {
            return Ok(());
        };
        for class in records.try_iter()? {
            let class = class?;
            if self.record(&class, 0)?.is_none() {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "records must be Record subclasses, not {}",
                    class.repr()?
                )));
            }
        }
        Ok(())
    }

    /// The record type `class` declares, adding it and the records its fields
    /// name; None unless `class` is a `Record` subclass.
    fn record(&mut self, class: &Bound<'_, PyAny>, depth: usize) -> PyResult<Option<Type>> {
        let py = class.py();
        let base = record_class(py);
        let Ok(class) = class.cast::<PyType>() else {
            return Ok(None);
        };
        if class.is(base) || !class.is_subclass(base)? {
            return Ok(None);
        }
        let name: String = class.getattr("__name__")?.extract()?;
        if let Some(index) = self.classes.iter().position(|c| c.bind(py).is(class)) {
            return Ok(Some(Type::Record(index as u32, name.into())));
        }
        if self.defs.iter().any(|d| d.name == name) {
            return Err(CompileError::new_err(format!(
                "two record classes are named {name}"
            )));
        }
        let index = self.defs.len();
        // Added before its fields, so a field can name this record.
        self.defs.push(RecordDef {
            name: name.clone(),
            fields: Vec::new(),
            host: true,
        });
        self.classes.push(class.clone().into_any().unbind());
        let kwargs = PyDict::new(py);
        kwargs.set_item("eval_str", true)?;
        let annotations = py
            .import("inspect")?
            .call_method("get_annotations", (class,), Some(&kwargs))?
            .cast_into::<PyDict>()?;
        let mut fields = Vec::new();
        for (field, annotation) in annotations.iter() {
            let field: String = field.extract()?;
            let ty = annotation_type(&annotation, depth + 1, self)?.ok_or_else(|| {
                CompileError::new_err(format!("record {name} field {field} needs a Torva type"))
            })?;
            fields.push((field, ty));
        }
        self.defs[index].fields = fields;
        Ok(Some(Type::Record(index as u32, name.into())))
    }

    fn classes(&self) -> HashMap<String, Py<PyAny>> {
        Python::attach(|py| {
            self.defs
                .iter()
                .zip(&self.classes)
                .map(|(def, class)| (def.name.clone(), class.clone_ref(py)))
                .collect()
        })
    }
}

/// The signatures of Python functions, by name, from their annotations,
/// adding the records they name to `records`.
fn signatures(
    py: Python<'_>,
    functions: Option<&Bound<'_, PyDict>>,
    records: &mut HostRecords,
) -> PyResult<HashMap<String, crate::Signature>> {
    let inspect = py.import("inspect")?;
    let mut signatures = HashMap::new();
    for (name, function) in functions.into_iter().flat_map(|f| f.iter()) {
        let name: String = name.extract()?;
        signatures.insert(
            name.clone(),
            signature(&inspect, &name, &function, records)?,
        );
    }
    Ok(signatures)
}

/// Whether a Python function takes `**params`. Its annotations aren't
/// evaluated: they may name what only exists for type checkers.
fn takes_named(function: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = function.py();
    let kwargs = PyDict::new(py);
    // Before 3.14, annotations were evaluated when the function was defined.
    if py.version_info() >= (3, 14) {
        let forward = py
            .import("annotationlib")?
            .getattr("Format")?
            .getattr("FORWARDREF")?;
        kwargs.set_item("annotation_format", forward)?;
    }
    let inspect = py.import("inspect")?;
    let Ok(signature) = inspect.call_method("signature", (function,), Some(&kwargs)) else {
        return Ok(false);
    };
    for param in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let kind: String = param?.getattr("kind")?.getattr("name")?.extract()?;
        if kind == "VAR_KEYWORD" {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A Python function's signature, from its annotations.
fn signature(
    inspect: &Bound<'_, PyModule>,
    name: &str,
    function: &Bound<'_, PyAny>,
    records: &mut HostRecords,
) -> PyResult<crate::compiler::Signature> {
    let error =
        |message: String| CompileError::new_err(format!("python function {name} {message}"));
    let kwargs = PyDict::new(inspect.py());
    kwargs.set_item("eval_str", true)?;
    let signature = match inspect.call_method("signature", (function,), Some(&kwargs)) {
        Ok(signature) => signature,
        // An annotation only type checkers know, `**params: torva.Value`,
        // which Torva doesn't read; any it reads fails as no Torva type.
        // Python 3.14 evaluates annotations when they're asked for, so ask
        // for forward references to those it can't; 3.13 keeps the strings.
        Err(_) => match inspect.py().import("annotationlib") {
            Ok(annotationlib) => {
                let kwargs = PyDict::new(inspect.py());
                kwargs.set_item(
                    "annotation_format",
                    annotationlib.getattr("Format")?.getattr("FORWARDREF")?,
                )?;
                inspect.call_method("signature", (function,), Some(&kwargs))?
            }
            Err(_) => inspect.call_method1("signature", (function,))?,
        },
    };
    let empty = inspect.getattr("Parameter")?.getattr("empty")?;
    // A generic function, `def query[T: Record](record: type[T], ...)`, takes
    // the record a use names: `query[Router](...)`.
    let type_params: Vec<Bound<'_, PyAny>> = match function.getattr("__type_params__") {
        Ok(params) => params.extract()?,
        Err(_) => Vec::new(),
    };
    if type_params.len() > 1 {
        return Err(error("may have one type parameter, a record".into()));
    }
    let generic = type_params.len() == 1;
    let previous = records.type_param.take();
    records.type_param = type_params.first().map(|p| p.clone().unbind());
    let result = signature_types(inspect, &signature, &empty, generic, records, &error);
    records.type_param = previous;
    let (params, returns, defaults, named) = result?;
    // `torva.optional(f)` marks an export the program may leave out.
    let optional = match function.getattr(OPTIONAL) {
        Ok(flag) => flag.is_truthy()?,
        Err(_) => false,
    };
    Ok(crate::compiler::Signature {
        params,
        returns,
        generic,
        defaults,
        optional,
        named,
    })
}

type SignatureTypes = (Vec<(String, Type)>, Type, Vec<Option<Value>>, bool);

/// A Python default as a Torva default: None, a bool, int, float or str, or
/// an empty list or dict.
fn literal(value: &Bound<'_, PyAny>) -> PyResult<Option<Value>> {
    Ok(Some(if value.is_none() {
        Value::Nil
    } else if let Ok(b) = value.cast::<PyBool>() {
        Value::Bool(b.is_true())
    } else if value.is_instance_of::<pyo3::types::PyInt>() {
        match value.extract() {
            Ok(n) => Value::Int(n),
            Err(_) => return Ok(None),
        }
    } else if value.is_instance_of::<PyFloat>() {
        Value::Float(value.extract()?)
    } else if value.is_instance_of::<PyString>() {
        Value::from(value.extract::<String>()?.as_str())
    } else if value.cast::<PyList>().is_ok_and(|l| l.is_empty()) {
        Value::List(Arc::new(Vec::new()))
    } else if value.cast::<PyDict>().is_ok_and(|d| d.is_empty()) {
        Value::Map(Arc::new(Vec::new()))
    } else {
        return Ok(None);
    }))
}

/// A Python signature's parameter and return types, and the parameters'
/// defaults.
fn signature_types(
    inspect: &Bound<'_, PyModule>,
    signature: &Bound<'_, PyAny>,
    empty: &Bound<'_, PyAny>,
    generic: bool,
    records: &mut HostRecords,
    error: &dyn Fn(String) -> PyErr,
) -> PyResult<SignatureTypes> {
    let py = inspect.py();
    let mut params = Vec::new();
    let mut defaults = Vec::new();
    let mut named = false;
    for param in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let param = param?;
        let kind: String = param.getattr("kind")?.getattr("name")?.extract()?;
        let param_name: String = param.getattr("name")?.extract()?;
        // `**params`: named arguments past the others, in a map the host
        // gets back as keyword arguments.
        if kind == "VAR_KEYWORD" {
            params.push((
                param_name,
                Type::Map(Box::new(Type::Str), Box::new(Type::Any)),
            ));
            defaults.push(Some(Value::Map(Arc::new(Vec::new()))));
            named = true;
            continue;
        }
        if kind != "POSITIONAL_ONLY" && kind != "POSITIONAL_OR_KEYWORD" {
            return Err(error(format!(
                "has a parameter Torva cannot pass: {param_name}"
            )));
        }
        let annotation = param.getattr("annotation")?;
        if generic && params.is_empty() {
            let typing = py.import("typing")?;
            let origin = typing.call_method1("get_origin", (&annotation,))?;
            let args: Vec<Bound<'_, PyAny>> =
                typing.call_method1("get_args", (&annotation,))?.extract()?;
            let type_param = records.type_param.as_ref().map(|p| p.bind(py));
            if !origin.is(py.get_type::<PyType>())
                || args.len() != 1
                || !type_param.is_some_and(|p| args[0].is(p))
            {
                return Err(error(format!(
                    "is generic, so its first parameter must be annotated type[T], not {}",
                    annotation.repr()?
                )));
            }
            params.push((param_name, Type::Str));
            defaults.push(None);
            continue;
        }
        let ty = annotation_type(&annotation, 0, records)?
            .filter(|_| !annotation.is(empty))
            .ok_or_else(|| {
                error(format!(
                    "needs parameter {param_name} annotated with a Torva type"
                ))
            })?;
        let default = param.getattr("default")?;
        defaults.push(if default.is(empty) {
            None
        } else {
            Some(literal(&default)?.ok_or_else(|| {
                error(format!(
                    "has a default for {param_name} Torva cannot use: defaults are None, bool, int, float, str, [] or {{}}"
                ))
            })?)
        });
        params.push((param_name, ty));
    }
    if generic && params.is_empty() {
        return Err(error(
            "is generic, so its first parameter must be annotated type[T]".into(),
        ));
    }
    let returns = signature.getattr("return_annotation")?;
    let returns = if returns.is_none() || returns.is(py.get_type::<pyo3::types::PyNone>()) {
        Type::Nil
    } else {
        annotation_type(&returns, 0, records)?
            .filter(|_| !returns.is(empty))
            .ok_or_else(|| error("needs a return annotation of a Torva type or None".into()))?
    };
    Ok((params, returns, defaults, named))
}

/// Adds a class to `classes` for each record in `records` the source
/// declares: a `Record` subclass whose annotations are its fields' types.
/// The host's records keep the classes the host gave, once it has.
fn declared_classes(
    py: Python<'_>,
    records: &[RecordDef],
    classes: &mut HashMap<String, Py<PyAny>>,
) -> PyResult<()> {
    let missing: Vec<&RecordDef> = records
        .iter()
        .filter(|r| !r.host && !classes.contains_key(&r.name))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let make = py.get_type::<PyType>();
    for record in &missing {
        let namespace = PyDict::new(py);
        namespace.set_item("__module__", "torva")?;
        let class = make.call1((&record.name, (record_class(py),), namespace))?;
        classes.insert(record.name.clone(), class.unbind());
    }
    // Annotated once every class exists, so a field can name any record.
    for record in &missing {
        let annotations = PyDict::new(py);
        for (field, t) in &record.fields {
            annotations.set_item(field, python_type(py, t, classes)?)?;
        }
        classes[&record.name]
            .bind(py)
            .setattr("__annotations__", annotations)?;
    }
    Ok(())
}

/// The Python annotation for Torva type `t`: the reverse of
/// `annotation_type`, with the type's name for those Python has none for.
fn python_type<'py>(
    py: Python<'py>,
    t: &Type,
    classes: &HashMap<String, Py<PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match t {
        Type::Any => py.import("typing")?.getattr("Any")?,
        Type::Nil => py.None().into_bound(py),
        Type::Bool => py.get_type::<PyBool>().into_any(),
        Type::Int => py.get_type::<pyo3::types::PyInt>().into_any(),
        Type::Float => py.get_type::<PyFloat>().into_any(),
        Type::Str => py.get_type::<PyString>().into_any(),
        Type::List(item) => py
            .get_type::<PyList>()
            .get_item(python_type(py, item, classes)?)?,
        Type::Map(key, value) => py.get_type::<PyDict>().get_item((
            python_type(py, key, classes)?,
            python_type(py, value, classes)?,
        ))?,
        Type::Record(_, name) => match classes.get(&**name) {
            Some(class) => class.bind(py).clone(),
            None => PyString::new(py, name).into_any(),
        },
        Type::Error | Type::Task(_) => PyString::new(py, &t.to_string()).into_any(),
        Type::Optional(value) => py
            .import("typing")?
            .getattr("Optional")?
            .get_item(python_type(py, value, classes)?)?,
    })
}

/// The Torva type a Python annotation means: int, float, bool, str, a
/// `Record` subclass (added to `records`), and list[...] and dict[...] of
/// those. None if it means none.
fn annotation_type(
    annotation: &Bound<'_, PyAny>,
    depth: usize,
    records: &mut HostRecords,
) -> PyResult<Option<Type>> {
    let py = annotation.py();
    if depth == 16 {
        return Ok(None);
    }
    for (python, torva) in [
        (py.get_type::<PyBool>(), Type::Bool),
        (py.get_type::<pyo3::types::PyInt>(), Type::Int),
        (py.get_type::<PyFloat>(), Type::Float),
        (py.get_type::<PyString>(), Type::Str),
    ] {
        if annotation.is(&python) {
            return Ok(Some(torva));
        }
    }
    if records
        .type_param
        .as_ref()
        .is_some_and(|p| annotation.is(p.bind(py)))
    {
        return Ok(Some(Type::Record(crate::TYPE_PARAM, "T".into())));
    }
    if let Some(record) = records.record(annotation, depth)? {
        return Ok(Some(record));
    }
    let typing = py.import("typing")?;
    if annotation.is(typing.getattr("Any")?) {
        return Ok(Some(Type::Any));
    }
    let origin = typing.call_method1("get_origin", (annotation,))?;
    let args: Vec<Bound<'_, PyAny>> = typing.call_method1("get_args", (annotation,))?.extract()?;
    let mut nested = |arg: &Bound<'_, PyAny>| annotation_type(arg, depth + 1, records);
    // `T | None`, or `Optional[T]`: T?. Before 3.14, `|` made a
    // `types.UnionType`, not a `typing.Union`.
    if origin.is(typing.getattr("Union")?) || origin.is(py.import("types")?.getattr("UnionType")?) {
        let none = py.None().into_bound(py).get_type();
        let values: Vec<&Bound<'_, PyAny>> = args.iter().filter(|a| !a.is(&none)).collect();
        if args.len() != 2 || values.len() != 1 {
            return Ok(None);
        }
        return Ok(nested(values[0])?.and_then(Type::optional));
    }
    if origin.is(py.get_type::<PyList>()) && args.len() == 1 {
        return Ok(nested(&args[0])?.map(|item| Type::List(Box::new(item))));
    }
    if origin.is(py.get_type::<PyDict>()) && args.len() == 2 {
        let Some(key) = nested(&args[0])?.filter(Type::is_key) else {
            return Ok(None);
        };
        return Ok(nested(&args[1])?.map(|value| Type::Map(Box::new(key), Box::new(value))));
    }
    Ok(None)
}

/// A compiled and verified module, ready to run.
#[pyclass(frozen, name = "Module")]
struct PyTorvaModule {
    module: Arc<crate::program::Module>,
    /// The Python classes of its records, from `compile` or `check`. Each
    /// `run` shares it, so a change replaces it.
    classes: Mutex<Classes>,
}

impl PyTorvaModule {
    fn new(module: crate::program::Module) -> PyTorvaModule {
        PyTorvaModule {
            module: Arc::new(module),
            classes: Mutex::default(),
        }
    }

    /// Its records' classes: the host's, and ones made for the records the
    /// source declares.
    fn classes(&self, py: Python<'_>) -> PyResult<Classes> {
        let current = self.classes.lock().unwrap().clone();
        let records = self.module.records();
        if records
            .iter()
            .all(|r| r.host || current.contains_key(&r.name))
        {
            return Ok(current);
        }
        // Made unlocked: making a class runs Python, which can let in
        // another thread that wants these classes.
        let mut made = copied(py, &current);
        declared_classes(py, records, &mut made)?;
        // Another thread may have made them meanwhile: the first made stand.
        Ok(self.update(py, |classes| {
            for (name, class) in made {
                classes.entry(name).or_insert(class);
            }
        }))
    }

    /// Changes its records' classes with `change`.
    fn update(
        &self,
        py: Python<'_>,
        change: impl FnOnce(&mut HashMap<String, Py<PyAny>>),
    ) -> Classes {
        let mut current = self.classes.lock().unwrap();
        let mut updated = copied(py, &current);
        change(&mut updated);
        let old = std::mem::replace(&mut *current, Arc::new(updated));
        let classes = current.clone();
        drop(current);
        drop(old);
        classes
    }
}

fn copied(py: Python<'_>, classes: &HashMap<String, Py<PyAny>>) -> HashMap<String, Py<PyAny>> {
    classes
        .iter()
        .map(|(name, class)| (name.clone(), class.clone_ref(py)))
        .collect()
}

#[pymethods]
impl PyTorvaModule {
    /// Reads a module in the text format.
    #[staticmethod]
    fn from_text(text: &str) -> PyResult<PyTorvaModule> {
        let module = crate::program::Module::from_text(text).map_err(PyValueError::new_err)?;
        Ok(PyTorvaModule::new(module))
    }

    /// Reads a module in the binary format.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<PyTorvaModule> {
        let module = crate::program::Module::from_bytes(data).map_err(PyValueError::new_err)?;
        Ok(PyTorvaModule::new(module))
    }

    /// Raises ValueError unless the module defines each function in
    /// `exports`, with the signature its Python function's annotations give,
    /// and each `Record` subclass those annotations name or `records` lists,
    /// with the same fields. Records then come back from the module's VMs as
    /// those classes.
    #[pyo3(signature = (exports, records = None, resolve = None))]
    fn check(
        &self,
        py: Python<'_>,
        exports: &Bound<'_, PyDict>,
        records: Option<&Bound<'_, PyAny>>,
        resolve: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let mut found = HostRecords::default();
        found.add_all(records)?;
        let exports = signatures(py, Some(exports), &mut found)?;
        // Each record the module took from the host must still be one
        // `resolve` allows.
        if let Some(resolve) = resolve {
            for record in self.module.records().iter().filter(|r| r.host) {
                if found.defs.iter().all(|d| d.name != record.name)
                    && !found.resolve(resolve, &record.name)?
                {
                    return Err(PyValueError::new_err(format!(
                        "record {} is not allowed",
                        record.name
                    )));
                }
            }
        }
        self.module
            .check(&exports, &found.defs)
            .map_err(PyValueError::new_err)?;
        let found = found.classes();
        self.update(py, |classes| classes.extend(found));
        Ok(())
    }

    fn to_text(&self) -> String {
        self.module.to_text()
    }

    /// The names of the functions the module defines.
    #[getter]
    fn functions(&self) -> Vec<String> {
        self.module.function_names().map(str::to_string).collect()
    }

    /// The names of the records the module took from the host.
    #[getter]
    fn host_records(&self) -> Vec<String> {
        self.module
            .records()
            .iter()
            .filter(|r| r.host)
            .map(|r| r.name.clone())
            .collect()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.module.to_bytes())
    }
}

#[pymodule]
mod torva {
    #[pymodule_export]
    use super::{CompileError, Deadlock, LimitExceeded};
    #[pymodule_export]
    use super::{PyArg, PyFunction, PyLibrary, PyTorvaModule, PyVirtualMachine};
    #[pymodule_export]
    use super::{analyze, charge, compile, complete, format, optional};

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::{PyAnyMethods, PyModuleMethods};
        // Where a CompileError is, unless it's about no one place.
        let error = m.py().get_type::<super::CompileError>();
        for name in ["line", "start", "end"] {
            error.setattr(name, m.py().None())?;
        }
        for library in crate::program::Library::ALL {
            let library = pyo3::Py::new(m.py(), super::PyLibrary { library })?;
            m.add(library.get().library.name(), library)?;
        }
        let record = super::RECORD.get_or_try_init(m.py(), || super::make_record_class(m.py()))?;
        m.add("Record", record.bind(m.py()))
    }
}
