use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::future::poll_fn;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use pyo3::create_exception;
use pyo3::exceptions::{
    PyBaseException, PyException, PyImportError, PyIndexError, PyKeyError, PyOverflowError,
    PyRecursionError, PyRuntimeError, PyTypeError, PyUnboundLocalError, PyValueError,
    PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    IntoPyDict, PyBool, PyBytes, PyCFunction, PyDict, PyFloat, PyInt, PyList, PyModule, PyString,
    PyTuple, PyType,
};
use wasmtime::Trap;

use crate::exceptions::{ExceptionClass, built_in};
use crate::value::DEPTH;
use crate::{
    Clock, Exception, Function, Host, Limits, Program, Protocol, Record, Runtime, Shape, Slot,
    Span, Tag, Type, Value,
};

create_exception!(torva, CompileError, PyException);

fn compile_err(py: Python<'_>, e: &crate::CompileError) -> PyResult<PyErr> {
    let err = CompileError::new_err(e.to_string());
    let value = err.value(py);
    value.setattr("message", &e.message)?;
    value.setattr("line", e.span.map(|s| s.line))?;
    value.setattr("column", e.span.map(|s| s.column))?;
    value.setattr("end_line", e.span.map(|s| s.end_line))?;
    value.setattr("end_column", e.span.map(|s| s.end_column))?;
    Ok(err)
}

fn to_py_err(err: wasmtime::Error) -> PyErr {
    // a host function's error, whether or not the program could catch it
    if let Some(e) = err.downcast_ref::<PyErr>() {
        return Python::attach(|py| e.clone_ref(py));
    }
    if let Some(e) = err.downcast_ref::<crate::CompileError>() {
        return Python::attach(|py| compile_err(py, e).unwrap_or_else(|e| e));
    }
    if let Some(e) = err.downcast_ref::<crate::ArgumentError>() {
        return PyTypeError::new_err(e.0.clone());
    }
    if let Some(e) = err.downcast_ref::<Exception>() {
        let message = e.message.clone();
        return match e.kind.as_str() {
            "ZeroDivisionError" => PyZeroDivisionError::new_err(message),
            "IndexError" => PyIndexError::new_err(message),
            "KeyError" => key_error(message),
            "OverflowError" => PyOverflowError::new_err(message),
            "ValueError" => PyValueError::new_err(message),
            "TypeError" => PyTypeError::new_err(message),
            "UnboundLocalError" => PyUnboundLocalError::new_err(message),
            "RuntimeError" => PyRuntimeError::new_err(message),
            "InvalidOperation" => Python::attach(|py| match invalid_operation(py) {
                Ok(t) => PyErr::from_type(t, (message,)),
                Err(e) => e,
            }),
            _ => PyException::new_err(message),
        };
    }
    // these say it all without their cause
    if let Some(Trap::Interrupt | Trap::StackOverflow) = err.downcast_ref() {
        return PyRuntimeError::new_err(err.to_string());
    }
    PyRuntimeError::new_err(format!("{err:#}"))
}

/// A `KeyError` of the key whose `repr` is `text`.
fn key_error(text: String) -> PyErr {
    Python::attach(|py| match key_args(py, &text) {
        Ok(args) => PyKeyError::new_err(args.unbind()),
        Err(e) => e,
    })
}

/// What to make an error based on `KeyError` with, so that its `str` is `text`,
/// the `repr` of a key. A date's stays as text, as Python has no literal for one.
fn key_args<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyTuple>> {
    if text.is_empty() {
        return Ok(PyTuple::empty(py));
    }
    let literals = py.import("ast")?.getattr("literal_eval")?;
    match literals.call1((text,)) {
        Ok(key) => PyTuple::new(py, [key]),
        Err(_) => PyTuple::new(py, [text]),
    }
}

/// The error that a call ended with. One of a class that isn't built in is of
/// that class.
fn call_err(err: wasmtime::Error, errors: &Errors) -> PyErr {
    if err.downcast_ref::<PyErr>().is_none()
        && let Some(e) = err.downcast_ref::<Exception>()
        && let Some(class) = errors.get(&e.kind)
    {
        return Python::attach(|py| {
            let class = class.bind(py);
            let args = if class.is_subclass_of::<PyKeyError>()? {
                key_args(py, &e.message)?
            } else {
                PyTuple::new(py, [&e.message])?
            };
            Ok(PyErr::from_value(class.call1(args)?))
        })
        .unwrap_or_else(|e| e);
    }
    to_py_err(err)
}

fn load_err(err: wasmtime::Error) -> PyErr {
    if let Some(e) = err.downcast_ref::<crate::ProtocolError>() {
        return PyTypeError::new_err(e.0.clone());
    }
    PyValueError::new_err(format!("{err:#}"))
}

/// Each record's dataclass, by name.
type Classes = HashMap<String, (Py<PyAny>, Arc<Record>)>;

/// The exceptions that aren't built in, by name.
type Errors = HashMap<String, Py<PyType>>;

#[pyclass(name = "Program", module = "torva", frozen)]
struct PyProgram(Program, Arc<Classes>, Arc<Errors>);

#[pymethods]
impl PyProgram {
    fn to_wasm<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.to_wasm())
    }

    fn to_wat(&self) -> PyResult<String> {
        self.0.to_wat().map_err(to_py_err)
    }
}

#[pyclass(name = "Runtime", module = "torva", frozen)]
struct PyRuntime {
    runtime: Runtime,
    queue: Arc<Queue>,
}

/// The suspended calls that wait for a thread to go on with.
#[derive(Default)]
struct Queue {
    waiting: AtomicUsize,
    /// How many have ever got one.
    started: AtomicUsize,
}

#[pymethods]
impl PyRuntime {
    #[new]
    #[pyo3(signature = (*, timeout = None, cpu_timeout = None, memory = None, calls = None, logger = None))]
    fn new(
        timeout: Option<f64>,
        cpu_timeout: Option<f64>,
        memory: Option<usize>,
        calls: Option<u32>,
        logger: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let default = Limits::default();
        let seconds = |t: Option<f64>| {
            t.map(Duration::try_from_secs_f64)
                .transpose()
                .map_err(|e| PyTypeError::new_err(e.to_string()))
        };
        let limits = Limits {
            timeout: seconds(timeout)?.unwrap_or(default.timeout),
            cpu_timeout: seconds(cpu_timeout)?,
            memory: memory.unwrap_or(default.memory),
            calls: calls.unwrap_or(default.calls),
        };
        let mut runtime = Runtime::new(limits).map_err(to_py_err)?;
        if let Some(logger) = logger {
            runtime = runtime.with_logger(move |line| {
                Python::attach(|py| {
                    if let Err(e) = logger.call_method1(py, "info", (line,)) {
                        e.write_unraisable(py, None);
                    }
                })
            });
        }
        Ok(PyRuntime {
            runtime,
            queue: Arc::default(),
        })
    }

    #[pyo3(signature = (source, *types))]
    fn load(
        &self,
        py: Python<'_>,
        source: &str,
        types: &Bound<'_, PyTuple>,
    ) -> PyResult<PyProgram> {
        let given = from_types(types)?;
        let program = py
            .detach(|| self.runtime.load_with(source, &given.host))
            .map_err(|e| given.error().unwrap_or_else(|| to_py_err(e)))?;
        check(program, given)
    }

    #[pyo3(signature = (wasm, *types))]
    fn load_wasm(
        &self,
        py: Python<'_>,
        wasm: &[u8],
        types: &Bound<'_, PyTuple>,
    ) -> PyResult<PyProgram> {
        let given = from_types(types)?;
        let program = py
            .detach(|| self.runtime.load_wasm_with(wasm, &given.host))
            .map_err(|e| given.error().unwrap_or_else(|| load_err(e)))?;
        check(program, given)
    }

    #[pyo3(signature = (wat, *types))]
    fn load_wat(
        &self,
        py: Python<'_>,
        wat: &str,
        types: &Bound<'_, PyTuple>,
    ) -> PyResult<PyProgram> {
        let given = from_types(types)?;
        let program = py
            .detach(|| self.runtime.load_wat_with(wat, &given.host))
            .map_err(|e| given.error().unwrap_or_else(|| load_err(e)))?;
        check(program, given)
    }

    /// Runs without holding the GIL, so other Python threads keep going.
    #[pyo3(signature = (program, name, *args, now = None))]
    fn call(
        &self,
        py: Python<'_>,
        program: &PyProgram,
        name: &str,
        args: &Bound<'_, PyTuple>,
        now: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (args, now) = (from_args(args, program)?, from_now(now)?);
        let result = py
            .detach(|| self.runtime.call_at(&program.0, name, &args, now))
            .map_err(|e| call_err(e, &program.2))?;
        Ok(to_py(py, &result, &program.1)?.unbind())
    }

    /// Gives a coroutine that makes the call, suspending the program while it
    /// waits for an `async def` function.
    #[pyo3(signature = (program, name, *args, now = None, executor = None))]
    fn call_async<'py>(
        this: &Bound<'py, Self>,
        program: Py<PyProgram>,
        name: String,
        args: &Bound<'py, PyTuple>,
        now: Option<&Bound<'py, PyAny>>,
        executor: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        static DRIVER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let py = this.py();
        let (classes, errors) = (program.get().1.clone(), program.get().2.clone());
        let (args, now) = (from_args(args, program.get())?, from_now(now)?);
        let runtime = this.clone().unbind();
        let turn = Arc::new(Turn {
            driver: PyOnceLock::new(),
            clock: OnceLock::new(),
        });
        let waker = Waker::from(turn.clone());
        let timing = turn.clone();
        let running = async move {
            let (runtime, program) = (&runtime.get().runtime, &program.get().0);
            // The asyncio driver wakes on its own wall-clock deadline.
            let slot = async { Ok(turn_of(runtime.slot(program), waker).await) };
            runtime
                .call_after(slot, program, &name, &args, now, timing.clock().clone())
                .await
        };
        let call = PyCall {
            running: Mutex::new(Some(Box::pin(running))),
            waiting: Mutex::new(None),
            turn,
            closed: AtomicBool::new(false),
            queued: AtomicBool::new(false),
            queue: this.get().queue.clone(),
            classes,
            errors,
        };
        let driver = DRIVER.get_or_try_init(py, || {
            let module = PyModule::from_code(
                py,
                DRIVER_SOURCE,
                c"torva/call_async.py",
                c"torva._call_async",
            )?;
            Ok::<_, PyErr>(module.getattr("call_async")?.unbind())
        })?;
        let timeout = this.get().runtime.limits.timeout.as_secs_f64();
        driver.bind(py).call1((call, executor, timeout))
    }
}

/// What awaits a `PyCall`.
const DRIVER_SOURCE: &std::ffi::CStr = match std::ffi::CStr::from_bytes_with_nul(
    concat!(include_str!("call_async.py"), "\0").as_bytes(),
) {
    Ok(source) => source,
    Err(_) => panic!("the source has no NULs"),
};

/// A suspended program's call of a Python function. Python has to run on the
/// thread's own stack, as it checks how much of that is left, so the program
/// is suspended first for even a function that isn't `async def`.
struct Request {
    function: Arc<PyFunction>,
    args: Vec<Value>,
    reply: Reply,
}

/// Where the function's result goes.
type Reply = Arc<Mutex<Option<wasmtime::Result<Value>>>>;

thread_local! {
    /// What the program that was just suspended on this thread called.
    static REQUEST: RefCell<Option<Request>> = const { RefCell::new(None) };
}

/// Suspends the program until `PyCall` has run the function.
async fn request(function: Arc<PyFunction>, args: Vec<Value>) -> wasmtime::Result<Value> {
    let reply = Reply::default();
    let mut request = Some(Request {
        function,
        args,
        reply: reply.clone(),
    });
    poll_fn(|_| {
        if let Some(request) = request.take() {
            REQUEST.set(Some(request));
            return Poll::Pending;
        }
        match lock(&reply).take() {
            Some(result) => Poll::Ready(result),
            None => Poll::Pending,
        }
    })
    .await
}

/// Wakes the driver of a call that waits for its turn.
struct Turn {
    driver: PyOnceLock<Driver>,
    clock: OnceLock<Arc<Clock>>,
}

impl Turn {
    fn clock(&self) -> &Arc<Clock> {
        self.clock.get().expect("the driver starts before it steps")
    }
}

struct Driver {
    /// Wakes it, from any thread.
    wake: Py<PyAny>,
    /// The `async def` function that it waits with.
    wait: Py<PyAny>,
}

impl Wake for Turn {
    fn wake(self: Arc<Self>) {
        Python::attach(|py| {
            if let Some(driver) = self.driver.get(py) {
                // the event loop may have closed, and the call with it
                let _ = driver.wake.call0(py);
            }
        });
    }
}

thread_local! {
    /// Whether what was just polled on this thread waits for its turn.
    static QUEUED: Cell<bool> = const { Cell::new(false) };
}

/// Waits for `slot`, waking the driver and not whatever polls this, which
/// Wasmtime also wakes at each of the program's turns on a thread.
async fn turn_of(slot: impl Future<Output = Slot>, waker: Waker) -> Slot {
    let mut slot = pin!(slot);
    poll_fn(|_| {
        let polled = slot.as_mut().poll(&mut Context::from_waker(&waker));
        QUEUED.set(polled.is_pending());
        polled
    })
    .await
}

/// A function, or None, and its arguments or the call's result.
type Step<'py> = (Option<Py<PyAny>>, Bound<'py, PyAny>);

type Running = Pin<Box<dyn Future<Output = wasmtime::Result<Value>> + Send>>;

/// A call that can be suspended, which its driver steps through.
#[pyclass(name = "Call", module = "torva", frozen)]
struct PyCall {
    /// None once it has ended.
    running: Mutex<Option<Running>>,
    /// Where the result of the `async def` function that it waits for goes.
    waiting: Mutex<Option<Reply>>,
    turn: Arc<Turn>,
    closed: AtomicBool,
    /// Whether it waits for a thread to go on with.
    queued: AtomicBool,
    queue: Arc<Queue>,
    classes: Arc<Classes>,
    errors: Arc<Errors>,
}

#[pymethods]
impl PyCall {
    /// Gives how to wake the driver from any thread, and the `async def`
    /// function that it waits for that with.
    fn drive(&self, py: Python<'_>, wake: Py<PyAny>, wait: Py<PyAny>) {
        self.turn.clock.get_or_init(|| Arc::new(Clock::new()));
        let _ = self.turn.driver.set(py, Driver { wake, wait });
    }

    /// Says that `step` is about to wait for a thread.
    fn queue(&self) {
        if !self.queued.swap(true, Ordering::SeqCst) {
            self.queue.waiting.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Runs the program, given what the `async def` function that it waited for
    /// returned or raised. Gives `(None, result)` once it ends, a function and
    /// its arguments to wait for, or None if it has had its time on the thread.
    fn step<'py>(
        &self,
        py: Python<'py>,
        result: &Bound<'py, PyAny>,
        error: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Step<'py>>> {
        self.unqueue();
        self.queue.started.fetch_add(1, Ordering::SeqCst);
        if let Some(reply) = lock(&self.waiting).take() {
            let result = if error.is_none() {
                from_py(result, &self.classes, &[]).map_err(wasmtime::Error::new)
            } else {
                Err(raised(py, PyErr::from_value(error.clone()), &self.errors))
            };
            *lock(&reply) = Some(result);
        }
        loop {
            let mut queued = false;
            let (polled, request) = py.detach(|| {
                let mut running = lock(&self.running);
                let mut started = None;
                loop {
                    if self.closed.load(Ordering::SeqCst) {
                        *running = None;
                    }
                    let Some(call) = &mut *running else {
                        return (None, None);
                    };
                    let polled = call.as_mut().poll(&mut Context::from_waker(Waker::noop()));
                    if polled.is_ready() {
                        *running = None;
                    }
                    let request = REQUEST.take();
                    queued = QUEUED.take();
                    if queued {
                        return (Some(polled), None);
                    }
                    if polled.is_pending() && request.is_none() {
                        // it has had its turn, but goes on unless others have
                        // waited for all of that with no thread free
                        let waiting = self.queue.waiting.load(Ordering::SeqCst) > 0;
                        let now = waiting.then(|| self.queue.started.load(Ordering::SeqCst));
                        if now.is_none() || now != started {
                            started = now;
                            continue;
                        }
                    }
                    return (Some(polled), request);
                }
            });
            match polled {
                None => return Err(PyRuntimeError::new_err("the call has ended")),
                Some(Poll::Ready(result)) => {
                    let result = to_py(
                        py,
                        &result.map_err(|e| call_err(e, &self.errors))?,
                        &self.classes,
                    )?;
                    return Ok(Some((None, result)));
                }
                Some(Poll::Pending) => {}
            }
            if queued {
                let driver = self.turn.driver.get(py);
                let wait = driver.map(|driver| driver.wait.clone_ref(py));
                return Ok(Some((wait, PyTuple::empty(py).into_any())));
            }
            let Some(Request {
                function,
                args,
                reply,
            }) = request
            else {
                return Ok(None);
            };
            if !function.is_async {
                let result = self.turn.clock().measure(|| function.run(py, &args));
                *lock(&reply) = Some(result);
                continue;
            }
            match function.args(py, &args) {
                Ok(args) => {
                    *lock(&self.waiting) = Some(reply);
                    let function = function.function.clone_ref(py);
                    return Ok(Some((Some(function), args.into_any())));
                }
                Err(e) => *lock(&reply) = Some(Err(e)),
            }
        }
    }

    /// Ends the call, if it's still going. One that's running now ends when it
    /// next stops.
    fn close(&self, py: Python<'_>) {
        self.closed.store(true, Ordering::SeqCst);
        self.unqueue();
        py.detach(|| {
            if let Ok(mut running) = self.running.try_lock() {
                *running = None;
            }
        });
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().expect("nothing panics with it")
}

fn from_args(args: &Bound<'_, PyTuple>, program: &PyProgram) -> PyResult<Vec<Value>> {
    args.iter()
        .map(|a| from_py(&a, &program.1, program.0.records()))
        .collect()
}

fn from_now(now: Option<&Bound<'_, PyAny>>) -> PyResult<SystemTime> {
    let Some(now) = now else {
        return Ok(SystemTime::now());
    };
    let micros = u64::try_from(micros_since_epoch(now)?)
        .map_err(|_| PyTypeError::new_err("`now` is before 1970"))?;
    Ok(UNIX_EPOCH + Duration::from_micros(micros))
}

impl PyCall {
    fn unqueue(&self) {
        if self.queued.swap(false, Ordering::SeqCst) {
            self.queue.waiting.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Drop for PyCall {
    /// A suspended program is unwound on its own stack, where Python mustn't
    /// run, so what it holds of Python's is let go of later.
    fn drop(&mut self) {
        Python::attach(|py| self.close(py));
    }
}

/// Checks that Python can represent its host records and that the program
/// satisfies the protocols it was given.
fn check(program: Program, given: Given) -> PyResult<PyProgram> {
    for record in program.records() {
        if !record.own && !given.classes.contains_key(&record.name) {
            return Err(PyTypeError::new_err(format!(
                "the program needs the dataclass `{}`",
                record.name
            )));
        }
    }
    for protocol in &given.protocols {
        program
            .satisfies(protocol)
            .map_err(|e| PyTypeError::new_err(e.0))?;
    }
    let mut errors: Errors = Python::attach(|py| {
        let given = given.errors.iter();
        given.map(|(n, t)| (n.clone(), t.clone_ref(py))).collect()
    });
    for class in program.exceptions().iter().filter(|class| class.own) {
        let made = Python::attach(|py| own_error(py, class, &errors))?;
        errors.insert(class.name.clone(), made);
    }
    Ok(PyProgram(program, given.classes, Arc::new(errors)))
}

/// Makes the class that one of a program's own exceptions reaches the host as.
fn own_error(py: Python<'_>, class: &ExceptionClass, errors: &Errors) -> PyResult<Py<PyType>> {
    let base = match errors.get(&class.base) {
        Some(base) => base.bind(py).clone(),
        None => built_in_error(py, &class.base)?,
    };
    let attributes = PyDict::new(py);
    attributes.set_item("__module__", "torva")?;
    let made = py
        .get_type::<PyType>()
        .call1((&class.name, (base,), attributes))?;
    Ok(made.cast_into::<PyType>()?.unbind())
}

/// An exception that programs have without the host giving it.
fn built_in_error<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyType>> {
    if name == "InvalidOperation" {
        return invalid_operation(py);
    }
    Ok(py.import("builtins")?.getattr(name)?.cast_into()?)
}

/// Reads exceptions by name, and adds them to what the host gives in the order
/// that it needs, which is after what they're based on.
fn add_errors(mut host: Host, classes: Vec<Bound<'_, PyType>>) -> PyResult<(Host, Errors)> {
    let mut errors = Errors::new();
    let mut read = Vec::new();
    for class in classes {
        let py = class.py();
        let name: String = class.getattr("__name__")?.extract()?;
        if let Some(before) = errors.get(&name) {
            if before.bind(py).is(&class) {
                continue;
            }
            return Err(PyTypeError::new_err(format!(
                "two exceptions are named `{name}`"
            )));
        }
        // what it's made with isn't known of every class
        let inspect = py.import("inspect")?;
        if let Ok(signature) = inspect.call_method1("signature", (&class,))
            && signature.call_method1("bind", ("",)).is_err()
        {
            return Err(PyTypeError::new_err(format!(
                "`{name}` can't be used in a program, which would make one with only a message"
            )));
        }
        errors.insert(name.clone(), class.clone().unbind());
        read.push((name, class));
    }
    // a class has more in its `__mro__` than those that it's based on
    read.sort_by_key(|(_, class)| class.mro().len());
    for (name, class) in read {
        let py = class.py();
        let mut base: Option<(String, Bound<'_, PyType>)> = None;
        for of in class.mro().iter().skip(1) {
            let of = of.cast_into::<PyType>()?;
            let of_name: String = of.getattr("__name__")?.extract()?;
            let same = match errors.get(&of_name) {
                Some(given) => given.bind(py).is(&of),
                None => built_in(&of_name) && built_in_error(py, &of_name).is_ok_and(|t| t.is(&of)),
            };
            if !same {
                continue;
            }
            match &base {
                None => base = Some((of_name, of)),
                // which one a program's `except` catches it as would be lost
                Some((first, based)) if !based.mro().contains(&of)? => {
                    return Err(PyTypeError::new_err(format!(
                        "`{name}` is based on both `{first}` and `{of_name}`: \
                         a program can only know it as one of them"
                    )));
                }
                Some(_) => {}
            }
        }
        let (base, _) = base.ok_or_else(|| {
            PyTypeError::new_err(format!("`{name}` has to be based on `Exception`"))
        })?;
        host = host.exception(&name, &base);
    }
    Ok((host, errors))
}

/// Dataclasses read as records, with those their fields use.
#[derive(Default)]
struct Records {
    order: Vec<Arc<Record>>,
    classes: Classes,
    /// The dataclasses read, or being read, by name.
    seen: HashMap<String, Py<PyAny>>,
}

impl Records {
    /// Reads a dataclass, giving its name.
    fn read(&mut self, class: &Bound<'_, PyAny>) -> PyResult<String> {
        let py = class.py();
        let name: String = class.getattr("__name__")?.extract()?;
        if let Some(known) = self.seen.get(&name) {
            if known.bind(py).is(class) {
                return Ok(name);
            }
            return Err(PyTypeError::new_err(format!(
                "two dataclasses are named `{name}`"
            )));
        }
        if let Some(origin) = class.getattr_opt(ORIGIN)?
            && class.getattr("__dictoffset__")?.extract::<isize>()? == 0
            && !origin.get_type().hasattr("__set__")?
        {
            return Err(PyTypeError::new_err(format!(
                "`{name}` needs a writable instance attribute for `{ORIGIN}`: \
                 give it an instance dictionary or a slot for that name"
            )));
        }
        self.seen.insert(name.clone(), class.clone().unbind());
        let hints = py
            .import("typing")?
            .call_method1("get_type_hints", (class,))?;
        let mut record = Record::new(&name);
        // what `typing.dataclass_transform` leaves on a class
        if let Some(transform) = class.getattr_opt("__dataclass_transform__")? {
            let kw_only = transform.call_method1("get", ("kw_only_default", false))?;
            record = record.transform(kw_only.is_truthy()?);
        }
        let mut init = HashSet::new();
        for field in py
            .import("dataclasses")?
            .call_method1("fields", (class,))?
            .try_iter()?
        {
            let field = field?;
            let fname: String = field.getattr("name")?.extract()?;
            let ty = from_annotation(&hints.get_item(&fname)?, self)?;
            if field.getattr("kw_only")?.is_truthy()? {
                record = record.keyword(&fname);
            }
            if field.getattr("init")?.is_truthy()? {
                init.insert(fname.clone());
            } else {
                record = record.unset(&fname);
            }
            record = match default(&field)? {
                Some(default) => {
                    let registered = |name: &str, ty: &Bound<'_, PyType>, _: &[String]| {
                        self.seen
                            .get(name)
                            .is_some_and(|class| class.bind(ty.py()).is(ty))
                    };
                    let default = from_py_at(&default, 0, &registered).map_err(|e| {
                        PyTypeError::new_err(format!(
                            "the default of `{name}.{fname}`: {}",
                            e.value(py)
                        ))
                    })?;
                    record.field_or(&fname, ty, default)
                }
                None => record.field(&fname, ty),
            };
        }
        if let Some(other) = needed(class)?.into_iter().find(|name| !init.contains(name)) {
            return Err(PyTypeError::new_err(format!(
                "`{name}` can't be used in a program, as making one takes `{other}`, \
                 which isn't a field: give that a default"
            )));
        }
        let record = Arc::new(record);
        self.order.push(record.clone());
        self.classes
            .insert(name.clone(), (class.clone().unbind(), record));
        Ok(name)
    }
}

/// The arguments that making an instance of a class needs.
fn needed(class: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let inspect = class.py().import("inspect")?;
    let kinds = inspect.getattr("Parameter")?;
    let (args, kwargs) = (
        kinds.getattr("VAR_POSITIONAL")?,
        kinds.getattr("VAR_KEYWORD")?,
    );
    let signature = inspect.call_method1("signature", (class,))?;
    let mut needed = Vec::new();
    for param in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let param = param?;
        let kind = param.getattr("kind")?;
        if param.getattr("default")?.is(&kinds.getattr("empty")?)
            && !kind.eq(&args)?
            && !kind.eq(&kwargs)?
        {
            needed.push(param.getattr("name")?.extract()?);
        }
    }
    Ok(needed)
}

/// A dataclass field's default. A factory other than `list` or `dict` could
/// give a new value each time, so a program has to give that field itself.
fn default<'py>(field: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = field.py();
    let missing = py.import("dataclasses")?.getattr("MISSING")?;
    let default = field.getattr("default")?;
    if !default.is(&missing) {
        return Ok(Some(default));
    }
    let factory = field.getattr("default_factory")?;
    if factory.is(py.get_type::<PyList>()) || factory.is(py.get_type::<PyDict>()) {
        return Ok(Some(factory.call0()?));
    }
    Ok(None)
}

fn is_dataclass(t: &Bound<'_, PyAny>) -> PyResult<bool> {
    t.py()
        .import("dataclasses")?
        .call_method1("is_dataclass", (t,))?
        .is_truthy()
}

/// What `load` was given: dataclasses, with those that they and the others'
/// types use, exceptions, functions and protocols.
struct Given {
    host: Host,
    classes: Arc<Classes>,
    errors: Arc<Errors>,
    protocols: Vec<Protocol>,
    raised: Raised,
}

/// What a `returns` function raised that isn't about the program.
type Raised = Arc<Mutex<Option<PyErr>>>;

impl Given {
    fn error(&self) -> Option<PyErr> {
        lock(&self.raised).take()
    }
}

fn from_types(types: &Bound<'_, PyTuple>) -> PyResult<Given> {
    let mut records = Records::default();
    let mut protocols = Vec::new();
    let mut functions = Vec::new();
    let mut errors = Vec::new();
    for t in types.iter() {
        if let Ok(class) = t.cast::<PyType>() {
            if class.is_subclass_of::<PyBaseException>()? {
                errors.push(class.clone());
            } else if is_dataclass(&t)? {
                records.read(&t)?;
            } else {
                protocols.push(from_protocol(&t, &mut records)?);
            }
        } else if t.is_callable() {
            let signature = signature(&t, 0, &mut records)?;
            functions.push((None, signature, t));
        } else {
            return Err(PyTypeError::new_err(format!(
                "`load` takes dataclasses, exceptions, functions and protocols, not {}",
                t.repr()?
            )));
        }
    }
    // a method's types can bring in more classes
    let mut at = 0;
    while let Some(record) = records.order.get(at).cloned() {
        let class = records.classes[&record.name].0.clone_ref(types.py());
        for (name, function) in methods(class.bind(types.py()))? {
            let mut signature = signature(&function, 1, &mut records)?;
            signature.name = name;
            functions.push((Some(record.name.clone()), signature, function));
        }
        at += 1;
    }
    let classes = Arc::new(records.classes);
    let raised = Raised::default();
    let (mut host, errors) = add_errors(Host::new(), errors)?;
    let errors = Arc::new(errors);
    for record in records.order {
        host = host.record(record);
    }
    for (class, signature, function) in functions {
        let function = from_function(
            signature,
            &function,
            classes.clone(),
            errors.clone(),
            &raised,
        )?;
        host = match class {
            Some(class) => host.method(&class, function),
            None => host.function(function),
        };
    }
    Ok(Given {
        host,
        classes,
        errors,
        protocols,
        raised,
    })
}

struct Signature<'py> {
    name: String,
    /// Each one's name, the types it can have and its default.
    params: Vec<(String, Vec<Type>, Option<Bound<'py, PyAny>>)>,
    ret: Ret<'py>,
}

enum Ret<'py> {
    Always(Type),
    /// What `torva.returns` was given.
    By(Bound<'py, PyAny>),
}

/// The attribute `torva.returns` keeps its function in.
const RETURNS: &str = "__torva_returns__";

/// Decorates a host function whose result's type depends on its t-string.
#[pyfunction]
fn returns<'py>(py: Python<'py>, resolve: Py<PyAny>) -> PyResult<Bound<'py, PyCFunction>> {
    PyCFunction::new_closure(py, None, None, move |args, _| {
        let function = args.get_item(0)?;
        function.setattr(RETURNS, &resolve)?;
        Ok::<_, PyErr>(function.unbind())
    })
}

/// A class in an `Analysis`.
#[pyclass(name = "Class", module = "torva", frozen, get_all)]
struct PyClassInfo {
    name: String,
    fields: Py<PyDict>,
    methods: Py<PyDict>,
    static_methods: Py<PyDict>,
}

#[pyclass(name = "Expression", module = "torva", frozen, get_all)]
struct PyExpression {
    line: usize,
    column: usize,
    end_line: usize,
    end_column: usize,
    r#type: String,
}

#[pyclass(name = "Analysis", module = "torva", frozen, get_all)]
struct PyAnalysis {
    expressions: Vec<Py<PyExpression>>,
    classes: Vec<Py<PyClassInfo>>,
}

type Names = Option<HashMap<String, String>>;

/// What `component` is given besides a program and a WIT, and what `resolve` raises.
fn to_component(
    world: Option<String>,
    imports: Names,
    exports: Names,
    types: Option<HashMap<String, Bound<'_, PyAny>>>,
    resolve: Option<Py<PyAny>>,
) -> PyResult<(crate::Component, Raised)> {
    let mut known = Vec::new();
    for (name, ty) in types.into_iter().flatten() {
        known.push((name, from_annotation(&ty, &mut Records::default())?));
    }
    let raised = Raised::default();
    let resolve = resolve.map(|resolve| -> Arc<crate::Resolve> {
        let raised = raised.clone();
        Arc::new(move |module, name| {
            Python::attach(|py| {
                let found = resolve.call1(py, (module, name));
                match found.and_then(|found| found.extract::<Option<String>>(py)) {
                    Ok(found) => Ok(found),
                    Err(e) if e.is_instance_of::<PyImportError>(py) => Err(e.value(py).to_string()),
                    Err(e) => {
                        let message = e.to_string();
                        *lock(&raised) = Some(e);
                        Err(message)
                    }
                }
            })
        })
    });
    let given = crate::Component {
        world,
        imports: imports.into_iter().flatten().collect(),
        exports: exports.into_iter().flatten().collect(),
        types: known,
        resolve,
    };
    Ok((given, raised))
}

fn component_err(e: wasmtime::Error) -> PyErr {
    match e.is::<crate::CompileError>() {
        true => to_py_err(e),
        false => PyValueError::new_err(e.to_string()),
    }
}

/// Makes a program a WebAssembly component.
#[pyfunction]
#[pyo3(signature = (source, wit, world = None, *, imports = None, exports = None, types = None, resolve = None))]
#[allow(clippy::too_many_arguments)]
fn component<'py>(
    py: Python<'py>,
    source: &str,
    wit: &str,
    world: Option<String>,
    imports: Names,
    exports: Names,
    types: Option<HashMap<String, Bound<'py, PyAny>>>,
    resolve: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (given, raised) = to_component(world, imports, exports, types, resolve)?;
    let made = py.detach(|| crate::component(source, wit, &given));
    if let Some(e) = lock(&raised).take() {
        return Err(e);
    }
    Ok(PyBytes::new(py, &made.map_err(component_err)?))
}

/// Finds the types in a program for a component, which can be incomplete or wrong.
#[pyfunction]
#[pyo3(signature = (source, wit, world = None, *, imports = None, exports = None, types = None, resolve = None))]
#[allow(clippy::too_many_arguments)]
fn analyze_component(
    py: Python<'_>,
    source: &str,
    wit: &str,
    world: Option<String>,
    imports: Names,
    exports: Names,
    types: Option<HashMap<String, Bound<'_, PyAny>>>,
    resolve: Option<Py<PyAny>>,
) -> PyResult<PyAnalysis> {
    let (given, raised) = to_component(world, imports, exports, types, resolve)?;
    let found = py.detach(|| crate::analyze_component(source, wit, &given));
    if let Some(e) = lock(&raised).take() {
        return Err(e);
    }
    to_analysis(py, found.map_err(component_err)?)
}

/// Finds the types in a program, which can be incomplete or wrong.
#[pyfunction]
#[pyo3(signature = (source, *types))]
fn analyze(py: Python<'_>, source: &str, types: &Bound<'_, PyTuple>) -> PyResult<PyAnalysis> {
    let given = from_types(types)?;
    let found = py.detach(|| crate::analyze(source, &given.host));
    if let Some(e) = given.error() {
        return Err(e);
    }
    to_analysis(py, found.or_else(|e| Err(compile_err(py, &e)?))?)
}

fn to_analysis(py: Python<'_>, found: crate::Analysis) -> PyResult<PyAnalysis> {
    let expression = |e: crate::Expression| {
        let Span {
            line,
            column,
            end_line,
            end_column,
        } = e.span;
        let expression = PyExpression {
            line,
            column,
            end_line,
            end_column,
            r#type: e.ty,
        };
        Py::new(py, expression)
    };
    let class = |c: crate::Class| {
        let class = PyClassInfo {
            name: c.name,
            fields: c.fields.into_py_dict(py)?.unbind(),
            methods: c.methods.into_py_dict(py)?.unbind(),
            static_methods: c.static_methods.into_py_dict(py)?.unbind(),
        };
        Py::new(py, class)
    };
    let expressions = found.expressions.into_iter().map(expression);
    let classes = found.classes.into_iter().map(class);
    Ok(PyAnalysis {
        expressions: expressions.collect::<PyResult<_>>()?,
        classes: classes.collect::<PyResult<_>>()?,
    })
}

/// The attribute `torva.method` marks a method with.
const METHOD: &str = "__torva_method__";

/// Decorates a dataclass's method that programs can call.
#[pyfunction]
fn method(function: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    function.setattr(METHOD, true)?;
    Ok(function)
}

/// A class's methods that `torva.method` marks, its bases' included.
fn methods<'py>(class: &Bound<'py, PyAny>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let py = class.py();
    let inspect = py.import("inspect")?;
    let mut methods = Vec::new();
    for name in class.dir()? {
        // without running a descriptor, as `getattr` would
        let found = inspect.call_method1("getattr_static", (class, &name))?;
        let name: String = name.extract()?;
        // what a staticmethod or classmethod wraps
        let inner = found.getattr_opt("__func__")?;
        let marked = inner.as_ref().unwrap_or(&found).getattr_opt(METHOD)?;
        if !marked.is_some_and(|m| m.is(PyBool::new(py, true))) {
            continue;
        }
        if !inspect.call_method1("isfunction", (&found,))?.is_truthy()? {
            return Err(PyTypeError::new_err(format!(
                "{name}: `torva.method` is for methods that take `self`"
            )));
        }
        methods.push((name, found));
    }
    Ok(methods)
}

/// Reads a function's signature from its annotations, after `skip` parameters.
fn signature<'py>(
    function: &Bound<'py, PyAny>,
    skip: usize,
    records: &mut Records,
) -> PyResult<Signature<'py>> {
    let py = function.py();
    let name: String = match function.getattr("__name__") {
        Ok(name) => name.extract()?,
        Err(_) => {
            return Err(PyTypeError::new_err(format!(
                "{} has no `__name__` for a program to call it by",
                function.repr()?
            )));
        }
    };
    let fail = |what: &str| Err(PyTypeError::new_err(format!("{name}: {what}")));
    let inspect = py.import("inspect")?;
    let parameter = inspect.getattr("Parameter")?;
    let empty = parameter.getattr("empty")?;
    let hints = py
        .import("typing")?
        .call_method1("get_type_hints", (function,))?;
    let signature = inspect.call_method1("signature", (function,))?;
    let parameters = signature.getattr("parameters")?.call_method0("values")?;
    let mut params = Vec::new();
    for param in parameters.try_iter()?.skip(skip) {
        let param = param?;
        let pname: String = param.getattr("name")?.extract()?;
        let kind = param.getattr("kind")?;
        if kind.gt(parameter.getattr("POSITIONAL_OR_KEYWORD")?)? {
            return fail("`*`, `**` and keyword-only parameters are not supported");
        }
        if param.getattr("annotation")?.is(&empty) {
            return fail(&format!("parameter `{pname}` needs a type"));
        }
        let types = from_union(&hints.get_item(&pname)?, records)?;
        let default = param.getattr("default")?;
        params.push((pname, types, Some(default).filter(|d| !d.is(&empty))));
    }
    let ret = if let Some(resolve) = function.getattr_opt(RETURNS)? {
        Ret::By(resolve)
    } else if let Ok(ret) = hints.get_item("return") {
        Ret::Always(from_annotation(&ret, records)?)
    } else {
        return fail("it needs a return type");
    };
    Ok(Signature { name, params, ret })
}

/// A host function, as Python has it.
struct PyFunction {
    function: Py<PyAny>,
    is_async: bool,
    classes: Arc<Classes>,
    errors: Arc<Errors>,
}

impl PyFunction {
    fn args<'py>(&self, py: Python<'py>, args: &[Value]) -> wasmtime::Result<Bound<'py, PyTuple>> {
        let args = args.iter().map(|a| to_py(py, a, &self.classes));
        Ok(PyTuple::new(py, args.collect::<PyResult<Vec<_>>>()?)?)
    }

    fn run(&self, py: Python<'_>, args: &[Value]) -> wasmtime::Result<Value> {
        let result = self.function.bind(py).call1(self.args(py, args)?);
        Ok(from_py(
            &result.map_err(|e| raised(py, e, &self.errors))?,
            &self.classes,
            &[],
        )?)
    }
}

fn from_function(
    signature: Signature<'_>,
    function: &Bound<'_, PyAny>,
    classes: Arc<Classes>,
    errors: Arc<Errors>,
    raised_by: &Raised,
) -> PyResult<Function> {
    let inspect = function.py().import("inspect")?;
    let is_async = inspect
        .call_method1("iscoroutinefunction", (function,))?
        .is_truthy()?;
    let function = Arc::new(PyFunction {
        function: function.clone().unbind(),
        is_async,
        classes: classes.clone(),
        errors,
    });
    let suspended = function.clone();
    let run_async = move |args| request(suspended.clone(), args);
    let run = move |args: Vec<Value>| Python::attach(|py| function.run(py, &args));
    let name = &signature.name;
    let mut f = match signature.ret {
        Ret::Always(ret) if is_async => Function::new_async(name, ret, run_async),
        Ret::Always(ret) => Function::new(name, ret, run).or_async(run_async),
        Ret::By(resolve) => {
            let (resolve, raised_by) = (resolve.unbind(), raised_by.clone());
            let known = classes.clone();
            let resolve = move |template: &Shape| {
                Python::attach(|py| {
                    resolved(resolve.bind(py), template, &known).map_err(|e| {
                        let message = e.value(py).to_string();
                        if !e.is_instance_of::<PyValueError>(py) {
                            *lock(&raised_by) = Some(e);
                        }
                        message
                    })
                })
            };
            if is_async {
                Function::by_template_async(name, resolve, run_async)
            } else {
                Function::by_template(name, resolve, run).or_async(run_async)
            }
        }
    };
    for (name, types, default) in signature.params {
        let mut types = types.into_iter();
        let ty = types.next().expect("a parameter has a type");
        f = match default {
            Some(default) => f.param_or(&name, ty, from_py(&default, &classes, &[])?),
            None => f.param(&name, ty),
        };
        f = types.fold(f, Function::or);
    }
    Ok(f)
}

/// The type that a `returns` function gives for a t-string.
fn resolved(resolve: &Bound<'_, PyAny>, shape: &Shape, classes: &Classes) -> PyResult<Type> {
    let py = resolve.py();
    let holes = shape.holes.iter().map(|h| {
        let ty = to_annotation(py, &h.ty, classes)?;
        let conversion = h.conversion.chars().next();
        Ok((
            ty,
            h.expression.as_str(),
            conversion,
            h.format_spec.as_str(),
        ))
    });
    let template = template(py, &shape.strings, holes)?;
    let mut records = Records::default();
    for (name, (class, _)) in classes {
        records.seen.insert(name.clone(), class.clone_ref(py));
    }
    let ty = from_annotation(&resolve.call1((template,))?, &mut records)?;
    if let Some(new) = records.order.first() {
        return Err(PyTypeError::new_err(format!(
            "a `returns` function gave `{}`, which wasn't passed to `load`",
            new.name
        )));
    }
    Ok(ty)
}

/// A type as Python writes it. A class only the program has is `object`.
fn to_annotation<'py>(
    py: Python<'py>,
    ty: &Type,
    classes: &Classes,
) -> PyResult<Bound<'py, PyAny>> {
    let of = |ty| to_annotation(py, ty, classes);
    let builtin = |name| py.import("builtins")?.getattr(name);
    let datetime = |name| py.import("datetime")?.getattr(name);
    match ty {
        Type::Int => builtin("int"),
        Type::Float => builtin("float"),
        Type::Bool => builtin("bool"),
        Type::Str => builtin("str"),
        Type::Bytes => builtin("bytes"),
        Type::DateTime => datetime("datetime"),
        Type::TimeDelta => datetime("timedelta"),
        Type::Date => datetime("date"),
        Type::Decimal => py.import("decimal")?.getattr("Decimal"),
        Type::None => Ok(py.None().bind(py).get_type().into_any()),
        Type::Template => py.import("string.templatelib")?.getattr("Template"),
        Type::List(t) => builtin("list")?.get_item(of(t)?),
        Type::Dict(k, v) => builtin("dict")?.get_item((of(k)?, of(v)?)),
        Type::Optional(t) => py.import("typing")?.getattr("Optional")?.get_item(of(t)?),
        Type::Record(name) => match classes.get(name) {
            Some((class, _)) => Ok(class.bind(py).clone()),
            None => builtin("object"),
        },
        Type::Exception => builtin("Exception"),
    }
}

/// A `string.templatelib.Template` of text and what's between it: each value,
/// expression, conversion and format spec.
fn template<'py, 's>(
    py: Python<'py>,
    strings: &[String],
    values: impl Iterator<Item = PyResult<(Bound<'py, PyAny>, &'s str, Option<char>, &'s str)>>,
) -> PyResult<Bound<'py, PyAny>> {
    let templatelib = py.import("string.templatelib")?;
    let interpolation = templatelib.getattr("Interpolation")?;
    let mut parts = vec![PyString::new(py, &strings[0]).into_any()];
    for (value, after) in values.zip(&strings[1..]) {
        parts.push(interpolation.call1(value?)?);
        parts.push(PyString::new(py, after).into_any());
    }
    templatelib
        .getattr("Template")?
        .call1(PyTuple::new(py, parts)?)
}

/// The error a host function raised, as one the program can catch if it's of a
/// kind that programs know: the first of `errors` that it's based on, or one
/// that's built in. A plain `RuntimeError` isn't, as that's also what a call on
/// another `Runtime` gives when it passes its limits.
fn raised(py: Python<'_>, e: PyErr, errors: &Errors) -> wasmtime::Error {
    let of = e.get_type(py);
    let given = of.mro().iter().find_map(|class| {
        let mut errors = errors.iter();
        let found = errors.find(|(_, given)| given.bind(py).is(&class));
        found.map(|(name, _)| name.as_str())
    });
    let kind = if let Some(given) = given {
        given
    } else if e.is_instance_of::<PyZeroDivisionError>(py) {
        "ZeroDivisionError"
    } else if e.is_instance_of::<PyOverflowError>(py) {
        "OverflowError"
    } else if e.is_instance_of::<PyIndexError>(py) {
        "IndexError"
    } else if e.is_instance_of::<PyKeyError>(py) {
        "KeyError"
    } else if e.is_instance_of::<PyValueError>(py) {
        "ValueError"
    } else if e.is_instance_of::<PyTypeError>(py) {
        "TypeError"
    } else if e.is_instance_of::<PyUnboundLocalError>(py) {
        "UnboundLocalError"
    } else if is_invalid_operation(py, &e) {
        "InvalidOperation"
    } else if e.get_type(py).is(py.get_type::<PyException>()) {
        "Exception"
    } else {
        return e.into();
    };
    let message = e.value(py).to_string();
    wasmtime::Error::new(e).context(Exception {
        kind: kind.into(),
        message,
    })
}

fn invalid_operation(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(py
        .import("decimal")?
        .getattr("InvalidOperation")?
        .cast_into()?)
}

fn is_invalid_operation(py: Python<'_>, e: &PyErr) -> bool {
    invalid_operation(py).is_ok_and(|t| e.is_instance(py, &t))
}

/// Reads a class's public methods and the static ones of classes in it.
fn from_protocol(class: &Bound<'_, PyAny>, records: &mut Records) -> PyResult<Protocol> {
    let builtins = class.py().import("builtins")?;
    let static_method = builtins.getattr("staticmethod")?;
    let class_method = builtins.getattr("classmethod")?;
    let mut protocol = Protocol::new();
    for (name, member) in protocol_members(class)? {
        if member.is_instance_of::<PyType>() {
            for (method, member) in members(&member)? {
                if !member.is_instance(&static_method)? {
                    return Err(PyTypeError::new_err(format!(
                        "{name}.{method}: a class in a protocol can only have static methods"
                    )));
                }
                let function = member.getattr("__func__")?;
                let name = format!("{name}.{method}");
                protocol = required(protocol, &name, &function, 0, records)?;
            }
        } else if is_function(&member)? {
            protocol = required(protocol, &name, &member, 1, records)?;
        } else if member.is_instance(&static_method)? {
            protocol = required(protocol, &name, &member.getattr("__func__")?, 0, records)?;
        } else if member.is_instance(&class_method)? {
            protocol = required(protocol, &name, &member.getattr("__func__")?, 1, records)?;
        }
    }
    Ok(protocol)
}

/// Collects protocol members in method resolution order, keeping declarations
/// in their original order within each class.
fn protocol_members<'py>(class: &Bound<'py, PyAny>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let typing = class.py().import("typing")?;
    if !typing.call_method1("is_protocol", (class,))?.is_truthy()? {
        return members(class);
    }
    let mut names: HashSet<String> = typing
        .call_method1("get_protocol_members", (class,))?
        .extract()?;
    let mut required = Vec::new();
    for base in class.getattr("__mro__")?.try_iter()? {
        required.extend(
            members(&base?)?
                .into_iter()
                .filter(|(name, _)| names.remove(name)),
        );
    }
    Ok(required)
}

/// What a class itself has by a public name.
fn members<'py>(class: &Bound<'py, PyAny>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let items = class.getattr("__dict__")?.call_method0("items")?;
    let mut members = Vec::new();
    for item in items.try_iter()? {
        let (name, member): (String, Bound<'_, PyAny>) = item?.extract()?;
        if !name.starts_with('_') {
            members.push((name, member));
        }
    }
    Ok(members)
}

fn is_function(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let inspect = object.py().import("inspect")?;
    inspect.call_method1("isfunction", (object,))?.is_truthy()
}

/// Adds a function to a protocol, with its types after `skip` parameters.
fn required(
    protocol: Protocol,
    name: &str,
    function: &Bound<'_, PyAny>,
    skip: usize,
    records: &mut Records,
) -> PyResult<Protocol> {
    let signature = signature(function, skip, records)?;
    let mut params = Vec::new();
    for (param, mut types, _) in signature.params {
        if types.len() > 1 {
            return Err(PyTypeError::new_err(format!(
                "{name}: `{param}` of a protocol's method can only have one type"
            )));
        }
        params.append(&mut types);
    }
    let Ret::Always(ret) = signature.ret else {
        return Err(PyTypeError::new_err(format!(
            "{name}: a protocol's method can't use `torva.returns`"
        )));
    };
    Ok(protocol.function(name, params, ret))
}

/// The types a union such as `int | str` is of, or the one another annotation
/// is. With `None` in the union, each is optional.
fn from_union(t: &Bound<'_, PyAny>, records: &mut Records) -> PyResult<Vec<Type>> {
    let members = union_members(t)?.unwrap_or_default();
    let none = members.iter().any(|t| is_none_type(t));
    let others: Vec<_> = members.iter().filter(|t| !is_none_type(t)).collect();
    if others.len() < 2 {
        return Ok(vec![from_annotation(t, records)?]);
    }
    let mut types = Vec::new();
    for t in others {
        let ty = from_annotation(t, records)?;
        types.push(if none {
            Type::Optional(Box::new(ty))
        } else {
            ty
        });
    }
    Ok(types)
}

fn is_none_type(t: &Bound<'_, PyAny>) -> bool {
    t.is_none() || t.is(t.py().None().bind(t.py()).get_type())
}

/// What a union is of, or None if `t` isn't one.
fn union_members<'py>(t: &Bound<'py, PyAny>) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let py = t.py();
    let typing = py.import("typing")?;
    let origin = typing.call_method1("get_origin", (t,))?;
    let union = origin.is(&typing.getattr("Union")?)
        || origin.is(&py.import("types")?.getattr("UnionType")?);
    if !union {
        return Ok(None);
    }
    Ok(Some(typing.call_method1("get_args", (t,))?.extract()?))
}

fn from_annotation(t: &Bound<'_, PyAny>, records: &mut Records) -> PyResult<Type> {
    let py = t.py();
    if t.is_instance_of::<PyType>() && is_dataclass(t)? {
        return Ok(Type::Record(records.read(t)?));
    }
    let builtins = py.import("builtins")?;
    for (name, ty) in [
        ("int", Type::Int),
        ("float", Type::Float),
        ("bool", Type::Bool),
        ("str", Type::Str),
        ("bytes", Type::Bytes),
    ] {
        if t.is(&builtins.getattr(name)?) {
            return Ok(ty);
        }
    }
    let datetime = py.import("datetime")?;
    if t.is(&datetime.getattr("datetime")?) {
        return Ok(Type::DateTime);
    }
    if t.is(&datetime.getattr("timedelta")?) {
        return Ok(Type::TimeDelta);
    }
    if t.is(&datetime.getattr("date")?) {
        return Ok(Type::Date);
    }
    if t.is(&py.import("decimal")?.getattr("Decimal")?) {
        return Ok(Type::Decimal);
    }
    if is_none_type(t) {
        return Ok(Type::None);
    }
    if t.is(&py.import("string.templatelib")?.getattr("Template")?) {
        return Ok(Type::Template);
    }
    let typing = py.import("typing")?;
    let origin = typing.call_method1("get_origin", (t,))?;
    let args: Vec<Bound<'_, PyAny>> = typing.call_method1("get_args", (t,))?.extract()?;
    if let Some(members) = union_members(t)? {
        let mut types = members
            .iter()
            .map(|t| from_annotation(t, records))
            .collect::<PyResult<Vec<_>>>()?;
        types.retain(|t| *t != Type::None);
        if let [t] = &types[..] {
            return Ok(Type::Optional(Box::new(t.clone())));
        }
    }
    if origin.is(&builtins.getattr("list")?)
        && let [elem] = &args[..]
    {
        return Ok(Type::List(Box::new(from_annotation(elem, records)?)));
    }
    if origin.is(&builtins.getattr("dict")?)
        && let [k, v] = &args[..]
    {
        return Ok(Type::Dict(
            Box::new(from_annotation(k, records)?),
            Box::new(from_annotation(v, records)?),
        ));
    }
    Err(PyTypeError::new_err(format!(
        "unsupported type {}",
        t.repr()?
    )))
}

/// 1970-01-01.
fn first_date(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("datetime")?.getattr("date")?.call1((1970, 1, 1))
}

fn one_microsecond(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("datetime")?
        .getattr("timedelta")?
        .call((), Some(&[("microseconds", 1)].into_py_dict(py)?))
}

fn epoch(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let datetime = py.import("datetime")?;
    let utc = datetime.getattr("timezone")?.getattr("utc")?;
    datetime
        .getattr("datetime")?
        .call((1970, 1, 1, 0, 0, 0, 0, utc), None)
}

/// A datetime's microseconds since 1970 in UTC; a naive one is taken to be
/// UTC already.
fn micros_since_epoch(dt: &Bound<'_, PyAny>) -> PyResult<i64> {
    let py = dt.py();
    if !dt.is_instance(&py.import("datetime")?.getattr("datetime")?)? {
        return Err(PyTypeError::new_err("`now` must be a datetime"));
    }
    let dt = if dt.getattr("tzinfo")?.is_none() {
        let utc = py.import("datetime")?.getattr("timezone")?.getattr("utc")?;
        dt.call_method("replace", (), Some(&[("tzinfo", utc)].into_py_dict(py)?))?
    } else {
        dt.clone()
    };
    dt.sub(epoch(py)?)?
        .floor_div(one_microsecond(py)?)?
        .extract()
}

/// The attribute of a program's copy of an object for that object, if its class
/// has one.
const ORIGIN: &str = "__torva_origin__";

fn from_py(obj: &Bound<'_, PyAny>, classes: &Classes, records: &[Arc<Record>]) -> PyResult<Value> {
    from_py_at(obj, 0, &|name, ty, fields| {
        if let Some((class, _)) = classes.get(name) {
            return class.bind(ty.py()).is(ty);
        }
        // The host can supply an argument for a program-defined record using a
        // dataclass with the same layout.
        records.iter().any(|record| {
            record.own
                && record.name == name
                && record.fields.iter().map(|(name, _)| name).eq(fields)
        })
    })
}

type CheckDataclass<'a> = dyn Fn(&str, &Bound<'_, PyType>, &[String]) -> bool + 'a;

/// `from_py`, for a value `depth` containers deep.
fn from_py_at(
    obj: &Bound<'_, PyAny>,
    depth: usize,
    matches_record: &CheckDataclass<'_>,
) -> PyResult<Value> {
    if depth > DEPTH {
        return Err(PyRecursionError::new_err(format!(
            "a value nests over {DEPTH} deep, or contains itself"
        )));
    }
    let from_py = |obj: &Bound<'_, PyAny>| from_py_at(obj, depth + 1, matches_record);
    let datetime = obj.py().import("datetime")?;
    Ok(if obj.is_none() {
        Value::None
    } else if obj.is_instance_of::<PyBool>() {
        Value::Bool(obj.extract()?)
    } else if obj.is_instance_of::<PyInt>() {
        Value::Int(obj.extract()?)
    } else if obj.is_instance_of::<PyFloat>() {
        Value::Float(obj.extract()?)
    } else if let Ok(s) = obj.cast::<PyString>() {
        Value::Str(s.to_str()?.to_owned())
    } else if let Ok(bytes) = obj.cast::<PyBytes>() {
        Value::Bytes(bytes.as_bytes().to_owned())
    } else if let Ok(list) = obj.cast::<PyList>() {
        Value::List(list.iter().map(|i| from_py(&i)).collect::<PyResult<_>>()?)
    } else if obj.is_instance(&datetime.getattr("datetime")?)? {
        Value::DateTime(micros_since_epoch(obj)?)
    } else if obj.is_instance(&datetime.getattr("timedelta")?)? {
        Value::TimeDelta(obj.floor_div(one_microsecond(obj.py())?)?.extract()?)
    } else if obj.is_instance(&datetime.getattr("date")?)? {
        // after `datetime`, which is a kind of `date`
        Value::Date(obj.sub(first_date(obj.py())?)?.getattr("days")?.extract()?)
    } else if obj.is_instance(&obj.py().import("decimal")?.getattr("Decimal")?)? {
        let text: String = obj.str()?.extract()?;
        Value::Decimal(
            text.parse()
                .map_err(|e| PyValueError::new_err(format!("can't pass {text}: {e}")))?,
        )
    } else if is_dataclass(obj)? {
        let class = obj.get_type();
        let name: String = class.name()?.extract()?;
        let fields = obj
            .py()
            .import("dataclasses")?
            .call_method1("fields", (obj,))?
            .try_iter()?
            .map(|f| f?.getattr("name")?.extract())
            .collect::<PyResult<Vec<String>>>()?;
        if !matches_record(&name, &class, &fields) {
            return Err(PyTypeError::new_err(format!(
                "the dataclass `{name}` doesn't match the program's record"
            )));
        }
        let fields = fields
            .into_iter()
            .map(|name| from_py(&obj.getattr(name)?))
            .collect::<PyResult<_>>()?;
        let record = Value::Record(name, fields);
        if class.hasattr(ORIGIN)? {
            Value::Tagged(Tag::new(obj.clone().unbind()), Box::new(record))
        } else {
            record
        }
    } else if let Ok(dict) = obj.cast::<PyDict>() {
        Value::Dict(
            dict.iter()
                .map(|(k, v)| Ok((from_py(&k)?, from_py(&v)?)))
                .collect::<PyResult<_>>()?,
        )
    } else {
        return Err(PyTypeError::new_err(format!(
            "can't pass a {} to a program",
            obj.get_type().name()?
        )));
    })
}

/// Sets an attribute as dataclasses do it, since a frozen one refuses `setattr`.
fn set(on: &Bound<'_, PyAny>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    let object = on.py().get_type::<PyAny>();
    object.call_method1("__setattr__", (on, name, value))?;
    Ok(())
}

fn to_py<'py>(py: Python<'py>, value: &Value, classes: &Classes) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(f) => PyFloat::new(py, *f).into_any(),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Str(s) => PyString::new(py, s).into_any(),
        Value::Bytes(b) => PyBytes::new(py, b).into_any(),
        Value::None => py.None().into_bound(py),
        Value::List(items) => PyList::new(
            py,
            items
                .iter()
                .map(|i| to_py(py, i, classes))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Value::Dict(items) => {
            let dict = PyDict::new(py);
            for (k, v) in items {
                dict.set_item(to_py(py, k, classes)?, to_py(py, v, classes)?)?;
            }
            dict.into_any()
        }
        Value::DateTime(t) => epoch(py)?.add(one_microsecond(py)?.mul(*t)?)?,
        Value::TimeDelta(t) => one_microsecond(py)?.mul(*t)?,
        Value::Date(days) => {
            let days = py
                .import("datetime")?
                .getattr("timedelta")?
                .call1((*days,))?;
            first_date(py)?.add(days)?
        }
        Value::Decimal(d) => py
            .import("decimal")?
            .getattr("Decimal")?
            .call1((d.to_string(),))?,
        Value::Template(t) => {
            let values = t.interpolations.iter().map(|i| {
                let value = to_py(py, &i.value, classes)?;
                Ok((
                    value,
                    i.expression.as_str(),
                    i.conversion,
                    i.format_spec.as_str(),
                ))
            });
            template(py, &t.strings, values)?
        }
        Value::Record(name, fields) => {
            let (class, record) = classes.get(name).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "the program returned its own `{name}`: pass a dataclass like it to `load`"
                ))
            })?;
            // The guest already supplied the record's complete field values.
            let made = py
                .get_type::<PyAny>()
                .call_method1("__new__", (class.bind(py),))?;
            for ((field, _), value) in record.fields.iter().zip(fields) {
                set(&made, field, &to_py(py, value, classes)?)?;
            }
            if let Some(origin) = class.bind(py).getattr_opt(ORIGIN)?
                && origin.is_instance(&py.import("types")?.getattr("MemberDescriptorType")?)?
                && !record.fields.iter().any(|(field, _)| field == ORIGIN)
            {
                set(&made, ORIGIN, &py.None().into_bound(py))?;
            }
            made
        }
        Value::Tagged(tag, value) => {
            let copy = to_py(py, value, classes)?;
            if let Some(origin) = tag.get::<Py<PyAny>>() {
                set(&copy, ORIGIN, origin.bind(py))?;
            }
            copy
        }
    })
}

#[pymodule]
fn torva(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRuntime>()?;
    m.add_class::<PyProgram>()?;
    m.add_class::<PyAnalysis>()?;
    m.add_class::<PyExpression>()?;
    m.add_class::<PyClassInfo>()?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_component, m)?)?;
    m.add_function(wrap_pyfunction!(component, m)?)?;
    m.add_function(wrap_pyfunction!(method, m)?)?;
    m.add_function(wrap_pyfunction!(returns, m)?)?;
    m.add("CompileError", m.py().get_type::<CompileError>())?;
    Ok(())
}
