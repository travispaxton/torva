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

use crate::limits::Limits;
use crate::program::{RecordDef, Type};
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
/// the event loop the call was made on, and the classes of its module's records.
struct RunContext {
    event_loop: Py<PyAny>,
    classes: Classes,
}

/// A Torva call to a Python function, made on the event loop of the `run` that
/// started the calling fiber.
struct HostCall {
    function: Arc<Py<PyAny>>,
    is_async: bool,
    /// Whether the function is generic, so its first argument, a record's
    /// name, is passed as the record's class.
    generic: bool,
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
    /// Runs modules. `functions` provides the Python functions they may
    /// import, by name. `logger`, a `logging.Logger`, gets what programs log
    /// with `log.info(...)` and the like; with `trace`, it also gets every
    /// instruction the VM runs, at DEBUG level.
    #[pyo3(signature = (
        workers = None, functions = None, *,
        fuel = None, time = None, memory = None, tasks = None, cores = None,
        host_time = None, host_times = None, logger = None, trace = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        workers: Option<usize>,
        functions: Option<&Bound<'_, PyDict>>,
        fuel: Option<u64>,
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
        let given = |name: &String| functions.is_some_and(|f| f.contains(name).unwrap_or(false));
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
        let (to_python, received) = mpsc::channel();
        let is_coroutine = py.import("inspect")?.getattr("iscoroutinefunction")?;
        let mut hosts: HashMap<String, scheduler::Host> = HashMap::new();
        for (name, function) in functions.into_iter().flat_map(|f| f.iter()) {
            let name: String = name.extract()?;
            let is_async = is_coroutine.call1((&function,))?.is_truthy()?;
            let generic = function
                .getattr("__type_params__")
                .ok()
                .and_then(|p| p.len().ok())
                .is_some_and(|n| n > 0);
            let function = Arc::new(function.unbind());
            let to_python = to_python.clone();
            let host: scheduler::Host = Box::new(move |args, context, reply| {
                let call = HostCall {
                    function: function.clone(),
                    is_async,
                    generic,
                    args,
                    context: context.cloned(),
                    reply,
                };
                let _ = to_python.send(ToPython::Call(call));
            });
            hosts.insert(name, host);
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
            core: vm::VirtualMachine::with_hosts(hosts, limits, workers, tracer, logger),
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
            classes: module.get().classes(py),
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
        let classes = module.get().classes(slf.py());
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
        let context: fiber::Context = Arc::new(RunContext {
            event_loop: event_loop.clone().unbind(),
            classes: classes.clone(),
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
    }) = call
        .context
        .as_ref()
        .and_then(|c| c.downcast_ref::<RunContext>())
    else {
        call.reply.send(Err("no event loop to run on".into()));
        return;
    };
    let args = call
        .args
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
    let reply = Reply {
        reply: Mutex::new(Some(call.reply)),
    };
    let scheduled = Bound::new(py, reply).and_then(|reply| {
        let result = args.and_then(|args| {
            event_loop.call_method1(
                py,
                "call_soon_threadsafe",
                (dispatch, &*call.function, args, call.is_async, &reply),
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

/// Runs on the event loop: starts a Python function, awaiting it if it is
/// `async def` and otherwise running it in the loop's default thread pool.
#[pyfunction]
fn dispatch(
    py: Python<'_>,
    function: &Bound<'_, PyAny>,
    args: &Bound<'_, PyTuple>,
    is_async: bool,
    reply: &Bound<'_, Reply>,
) -> PyResult<()> {
    let event_loop = py.import("asyncio")?.call_method0("get_running_loop")?;
    let started = if is_async {
        function
            .call1(args)
            .and_then(|coroutine| event_loop.call_method1("create_task", (coroutine,)))
    } else {
        let mut call = vec![py.None().into_bound(py), function.clone()];
        call.extend(args.iter());
        event_loop.call_method1("run_in_executor", PyTuple::new(py, call)?)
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

/// Compiles Torva source. `host` maps the names of host functions to Python
/// functions whose annotations give their types; `exports` does the same for
/// the functions the program must define. The `Record` subclasses those
/// annotations name, and any in `records`, are records the program can use
/// without declaring them.
#[pyfunction]
#[pyo3(signature = (
    source, host = None, exports = None, records = None, resolve = None, checks = None,
))]
#[allow(clippy::too_many_arguments)]
fn compile(
    py: Python<'_>,
    source: &str,
    host: Option<&Bound<'_, PyDict>>,
    exports: Option<&Bound<'_, PyDict>>,
    records: Option<&Bound<'_, PyAny>>,
    resolve: Option<&Bound<'_, PyAny>>,
    checks: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyTorvaModule> {
    let mut found = HostRecords::default();
    found.add_all(records)?;
    let hosts = signatures(py, host, &mut found)?;
    let exports = signatures(py, exports, &mut found)?;
    if let Some(resolve) = resolve {
        let wanted =
            crate::compiler::wanted_records(source).map_err(|e| CompileError::new_err(e.0))?;
        for name in wanted {
            if found.defs.iter().all(|d| d.name != name) {
                found.resolve(resolve, &name)?;
            }
        }
    }
    let checks: HashMap<String, Py<PyAny>> = match checks {
        Some(checks) => checks.extract()?,
        None => HashMap::new(),
    };
    let classes = found.classes();
    let no_classes: Classes = Arc::new(HashMap::new());
    // Calls `checks[function](record?, *args)` for each host call, with an
    // `Arg` for each argument.
    let mut check = |call: &crate::compiler::HostCall| -> Result<(), String> {
        let Some(checker) = checks.get(&call.function) else {
            return Ok(());
        };
        Python::attach(|py| {
            let mut args = Vec::new();
            if let Some(record) = &call.record {
                args.push(match classes.get(record) {
                    Some(class) => class.clone_ref(py),
                    None => record.into_py_any(py)?,
                });
            }
            for arg in &call.args {
                args.push(PyArg::new(py, arg, &no_classes)?.into_any());
            }
            checker.call1(py, PyTuple::new(py, args)?)?;
            Ok::<(), PyErr>(())
        })
        .map_err(|error| Python::attach(|py| error.value(py).to_string()))
    };
    let module = py
        .detach(|| {
            crate::compiler::compile_checked(source, &hosts, &exports, &found.defs, &mut check)
        })
        .map_err(|e| CompileError::new_err(e.0))?;
    Ok(PyTorvaModule {
        module: Arc::new(module),
        classes: Mutex::new(found.classes()),
    })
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
        let annotationlib = py.import("annotationlib")?;
        let format = annotationlib.getattr("Format")?.getattr("VALUE")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("format", format)?;
        let annotations = annotationlib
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
    let signature = inspect.call_method("signature", (function,), Some(&kwargs))?;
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
    let (params, returns, defaults) = result?;
    Ok(crate::compiler::Signature {
        params,
        returns,
        generic,
        defaults,
    })
}

type SignatureTypes = (Vec<(String, Type)>, Type, Vec<Option<Value>>);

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
    for param in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let param = param?;
        let kind: String = param.getattr("kind")?.getattr("name")?.extract()?;
        let param_name: String = param.getattr("name")?.extract()?;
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
    Ok((params, returns, defaults))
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
    /// The Python classes of its records, from `compile` or `check`.
    classes: Mutex<HashMap<String, Py<PyAny>>>,
}

impl PyTorvaModule {
    fn new(module: crate::program::Module) -> PyTorvaModule {
        PyTorvaModule {
            module: Arc::new(module),
            classes: Mutex::new(HashMap::new()),
        }
    }

    fn classes(&self, py: Python<'_>) -> Classes {
        let classes = self.classes.lock().unwrap();
        Arc::new(
            classes
                .iter()
                .map(|(name, class)| (name.clone(), class.clone_ref(py)))
                .collect(),
        )
    }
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
        self.classes.lock().unwrap().extend(found.classes());
        Ok(())
    }

    fn to_text(&self) -> String {
        self.module.to_text()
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
    use super::compile;
    #[pymodule_export]
    use super::{CompileError, Deadlock, LimitExceeded};
    #[pymodule_export]
    use super::{PyArg, PyFunction, PyTorvaModule, PyVirtualMachine};

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        let record = super::RECORD.get_or_try_init(m.py(), || super::make_record_class(m.py()))?;
        m.add("Record", record.bind(m.py()))
    }
}
