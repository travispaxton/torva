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
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyList, PyString, PyTuple};

use crate::limits::Limits;
use crate::program::Type;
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
}

/// A Torva call to a Python function, made on the event loop of the `run` that
/// started the calling fiber.
struct HostCall {
    function: Arc<Py<PyAny>>,
    is_async: bool,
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

/// Trace lines waiting for the logger, at most; past it, workers wait.
const TRACE_QUEUE: usize = 10_000;

/// Hands trace lines to a thread that logs them with `logger.debug`. Workers
/// never take the GIL, so they can't log themselves.
fn tracer(logger: Py<PyAny>, closing: Arc<AtomicBool>) -> PyResult<scheduler::Tracer> {
    let (lines, received) = mpsc::sync_channel::<String>(TRACE_QUEUE);
    thread::Builder::new()
        .name("torva-trace".into())
        .spawn(move || {
            while let Ok(first) = received.recv() {
                Python::attach(|py| {
                    let logger = logger.bind(py);
                    for line in std::iter::once(first).chain(received.try_iter()) {
                        let _ = logger.call_method1("debug", ("%s", line));
                    }
                });
            }
        })?;
    Ok(Box::new(move |line: &str| {
        let mut line = line.to_string();
        loop {
            match lines.try_send(line) {
                Ok(()) => return,
                Err(mpsc::TrySendError::Full(back)) if !closing.load(Ordering::Relaxed) => {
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
    /// Runs `module`. `functions` provides the Python functions it imports,
    /// by name. `logger`, a `logging.Logger`, gets every instruction the VM
    /// runs, at DEBUG level.
    #[pyo3(signature = (
        module, workers = None, functions = None, *,
        fuel = None, time = None, memory = None, tasks = None, cores = None,
        host_time = None, host_times = None, logger = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        module: &Bound<'_, PyTorvaModule>,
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
    ) -> PyResult<PyVirtualMachine> {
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
        let program = (*module.get().module).clone();
        if let Some(name) = limits
            .host_times
            .keys()
            .find(|name| !program.imports.iter().any(|i| &i.name == *name))
        {
            return Err(PyValueError::new_err(format!(
                "host_times names {name}, which the program does not import"
            )));
        }
        let workers =
            workers.unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()));
        if workers == 0 {
            return Err(PyValueError::new_err("workers must be at least 1"));
        }
        let (to_python, received) = mpsc::channel();
        let is_coroutine = py.import("inspect")?.getattr("iscoroutinefunction")?;
        let mut hosts: Vec<scheduler::Host> = Vec::new();
        for import in &program.imports {
            let function = functions
                .and_then(|f| f.get_item(&import.name).transpose())
                .transpose()?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "the program imports {}, but no Python function was given for it",
                        import.name
                    ))
                })?;
            let is_async = is_coroutine.call1((&function,))?.is_truthy()?;
            let function = Arc::new(function.unbind());
            let to_python = to_python.clone();
            hosts.push(Box::new(move |args, context, reply| {
                let call = HostCall {
                    function: function.clone(),
                    is_async,
                    args,
                    context: context.cloned(),
                    reply,
                };
                let _ = to_python.send(ToPython::Call(call));
            }));
        }
        let resolve = wrap_pyfunction!(resolve, py)?.into_any().unbind();
        let dispatch = wrap_pyfunction!(dispatch, py)?.into_any().unbind();
        thread::Builder::new()
            .name("torva-python".into())
            .spawn(move || serve(received, resolve, dispatch))?;
        let closing = Arc::new(AtomicBool::new(false));
        let trace = logger
            .map(|logger| tracer(logger, closing.clone()))
            .transpose()?;
        Ok(PyVirtualMachine {
            core: vm::VirtualMachine::with_hosts(program, hosts, limits, workers, trace),
            to_python,
            closing,
        })
    }

    /// Raises `Interrupted` in fibers started by `run` and `Cancelled` in their tasks.
    fn interrupt(&self) {
        self.core.interrupt();
    }

    /// The named function of the program, to call like a Python function:
    /// `await vm.function("add")(2, 3)` is `await vm.run("add", 2, 3)`. With
    /// `signature`, a Python function whose annotations the program's function
    /// must match, as `Module.check` requires.
    #[pyo3(signature = (name, signature = None))]
    fn function(
        slf: &Bound<'_, Self>,
        name: String,
        signature: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFunction> {
        let module = slf.get().core.module();
        if module.function(&name).is_none() {
            return Err(PyValueError::new_err(format!("no function {name}")));
        }
        if let Some(signature) = signature {
            let exports = PyDict::new(slf.py());
            exports.set_item(&name, signature)?;
            module
                .check(&signatures(slf.py(), Some(&exports))?)
                .map_err(PyValueError::new_err)?;
        }
        Ok(PyFunction {
            vm: slf.clone().unbind(),
            name,
        })
    }

    /// Runs the named function in a new fiber and returns a future for its result.
    #[pyo3(signature = (function, *args))]
    fn run<'py>(
        slf: &Bound<'py, Self>,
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
        let context: fiber::Context = Arc::new(event_loop.clone().unbind());
        let completion = Completion {
            _vm: slf.clone().unbind(),
            event_loop: event_loop.unbind(),
            future: future.clone().unbind(),
        };
        let vm = slf.get();
        let to_python = vm.to_python.clone();
        vm.core
            .start(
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
        PyVirtualMachine::run(self.vm.bind(py), &self.name, args)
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
    let (value, failed) = match result.map(|v| to_py(py, v)) {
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
    let Some(event_loop) = call
        .context
        .as_ref()
        .and_then(|c| c.downcast_ref::<Py<PyAny>>())
    else {
        call.reply.send(Err("no event loop to run on".into()));
        return;
    };
    let args = call
        .args
        .into_iter()
        .map(|v| to_py(py, v))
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
    """A Torva record: its fields as a dict, and the record's name."""

    __slots__ = ("name",)

    def __init__(self, name, fields=(), /, **more):
        super().__init__(fields, **more)
        self.name = name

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

/// Converts to Python: lists to lists, maps to dicts and records to `Record`s.
fn to_py(py: Python<'_>, value: Value) -> PyResult<Py<PyAny>> {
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
                .map(|item| to_py(py, item.clone()))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_py_any(py)
        }
        Value::Map(entries) => {
            let dict = PyDict::new(py);
            for (key, value) in entries.iter() {
                dict.set_item(to_py(py, key.clone())?, to_py(py, value.clone())?)?;
            }
            dict.into_py_any(py)
        }
        Value::Record(record) => {
            let fields = PyDict::new(py);
            for (name, value) in &record.fields {
                fields.set_item(name, to_py(py, value.clone())?)?;
            }
            Ok(record_class(py).call1((&record.name, fields))?.unbind())
        }
        Value::Ref(_) => Err(PyRuntimeError::new_err(
            "internal error: a heap reference left its fiber",
        )),
    }
}

/// Compiles Torva source. `host` maps the names of host functions to Python
/// functions whose annotations give their types; `exports` does the same for
/// the functions the program must define.
#[pyfunction]
#[pyo3(signature = (source, host = None, exports = None))]
fn compile(
    py: Python<'_>,
    source: &str,
    host: Option<&Bound<'_, PyDict>>,
    exports: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyTorvaModule> {
    let hosts = signatures(py, host)?;
    let exports = signatures(py, exports)?;
    let module = py
        .detach(|| crate::compiler::compile_with(source, &hosts, &exports))
        .map_err(|e| CompileError::new_err(e.0))?;
    Ok(PyTorvaModule {
        module: Arc::new(module),
    })
}

/// The signatures of Python functions, by name, from their annotations.
fn signatures(
    py: Python<'_>,
    functions: Option<&Bound<'_, PyDict>>,
) -> PyResult<HashMap<String, crate::Signature>> {
    let inspect = py.import("inspect")?;
    let mut signatures = HashMap::new();
    for (name, function) in functions.into_iter().flat_map(|f| f.iter()) {
        let name: String = name.extract()?;
        signatures.insert(name.clone(), signature(&inspect, &name, &function)?);
    }
    Ok(signatures)
}

/// A Python function's signature, from its annotations.
fn signature(
    inspect: &Bound<'_, PyModule>,
    name: &str,
    function: &Bound<'_, PyAny>,
) -> PyResult<crate::compiler::Signature> {
    let error =
        |message: String| CompileError::new_err(format!("python function {name} {message}"));
    let kwargs = PyDict::new(inspect.py());
    kwargs.set_item("eval_str", true)?;
    let signature = inspect.call_method("signature", (function,), Some(&kwargs))?;
    let empty = inspect.getattr("Parameter")?.getattr("empty")?;
    let mut params = Vec::new();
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
        let ty = annotation_type(&annotation, 0)
            .filter(|_| !annotation.is(&empty))
            .ok_or_else(|| {
                error(format!(
                    "needs parameter {param_name} annotated with a Torva type"
                ))
            })?;
        params.push((param_name, ty));
    }
    let returns = signature.getattr("return_annotation")?;
    let returns = if returns.is_none() || returns.is(inspect.py().get_type::<pyo3::types::PyNone>())
    {
        Type::Nil
    } else {
        annotation_type(&returns, 0)
            .filter(|_| !returns.is(&empty))
            .ok_or_else(|| error("needs a return annotation of a Torva type or None".into()))?
    };
    Ok(crate::compiler::Signature { params, returns })
}

/// The Torva type a Python annotation means: int, float, bool, str, and
/// list[...] and dict[...] of those.
fn annotation_type(annotation: &Bound<'_, PyAny>, depth: usize) -> Option<Type> {
    let py = annotation.py();
    if depth == 16 {
        return None;
    }
    for (python, torva) in [
        (py.get_type::<PyBool>(), Type::Bool),
        (py.get_type::<pyo3::types::PyInt>(), Type::Int),
        (py.get_type::<PyFloat>(), Type::Float),
        (py.get_type::<PyString>(), Type::Str),
    ] {
        if annotation.is(&python) {
            return Some(torva);
        }
    }
    let typing = py.import("typing").ok()?;
    let origin = typing.call_method1("get_origin", (annotation,)).ok()?;
    let args: Vec<Bound<'_, PyAny>> = typing
        .call_method1("get_args", (annotation,))
        .ok()?
        .extract()
        .ok()?;
    if origin.is(py.get_type::<PyList>()) && args.len() == 1 {
        return Some(Type::List(Box::new(annotation_type(&args[0], depth + 1)?)));
    }
    if origin.is(py.get_type::<PyDict>()) && args.len() == 2 {
        let key = annotation_type(&args[0], depth + 1).filter(Type::is_key)?;
        return Some(Type::Map(
            Box::new(key),
            Box::new(annotation_type(&args[1], depth + 1)?),
        ));
    }
    None
}

/// A compiled and verified module, ready to run.
#[pyclass(frozen, name = "Module")]
struct PyTorvaModule {
    module: Arc<crate::program::Module>,
}

#[pymethods]
impl PyTorvaModule {
    /// Reads a module in the text format.
    #[staticmethod]
    fn from_text(text: &str) -> PyResult<PyTorvaModule> {
        let module = crate::program::Module::from_text(text).map_err(PyValueError::new_err)?;
        Ok(PyTorvaModule {
            module: Arc::new(module),
        })
    }

    /// Reads a module in the binary format.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<PyTorvaModule> {
        let module = crate::program::Module::from_bytes(data).map_err(PyValueError::new_err)?;
        Ok(PyTorvaModule {
            module: Arc::new(module),
        })
    }

    /// Raises ValueError unless the module defines each function in
    /// `exports`, with the signature its Python function's annotations give.
    fn check(&self, py: Python<'_>, exports: &Bound<'_, PyDict>) -> PyResult<()> {
        let exports = signatures(py, Some(exports))?;
        self.module.check(&exports).map_err(PyValueError::new_err)
    }

    fn to_text(&self) -> String {
        self.module.to_text()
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
    use super::{PyFunction, PyTorvaModule, PyVirtualMachine};

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        let record = super::RECORD.get_or_try_init(m.py(), || super::make_record_class(m.py()))?;
        m.add("Record", record.bind(m.py()))
    }
}
