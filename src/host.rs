//! What the host gives a program: classes, and functions to call.

use std::collections::HashMap;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;

use wasmtime::{Caller, Error, Linker, Result};

use crate::compile::{Records, Shape, check_result};
use crate::exceptions::{ExceptionClass, Exceptions};
use crate::value::{Guest, Units, conforms};
use crate::{ArgumentError, Exception, Record, State, Type, Value};

type Run = dyn Fn(Vec<Value>) -> Result<Value> + Send + Sync;
type Running = Pin<Box<dyn Future<Output = Result<Value>> + Send>>;
type RunAsync = dyn Fn(Vec<Value>) -> Running + Send + Sync;
type Resolve = dyn Fn(&Shape) -> std::result::Result<Type, String> + Send + Sync;

/// What a function returns.
#[derive(Clone)]
pub enum Returns {
    Always(Type),
    /// What this gives for the t-string in a call, or why the t-string is wrong.
    ByTemplate(Arc<Resolve>),
}

/// A function of the host's that a program can call. It runs outside the
/// sandbox, on the thread that called the program, and nothing interrupts
/// it, though its time counts towards the program's.
///
/// An asynchronous one is called in the same way, with no `await`: while it
/// waits, the program is suspended and takes no thread. Programs that use one
/// need `Runtime::call_async`.
#[derive(Clone)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub returns: Returns,
    /// At least one of these is there. `Runtime::call_async` prefers the
    /// second, and `Runtime::call` can only use the first.
    run: Option<Arc<Run>>,
    run_async: Option<Arc<RunAsync>>,
    /// Whether it's the program that declares it, for its component to import.
    pub(crate) imported: bool,
    /// Why a program can't call it, if it can't.
    pub(crate) refused: Option<String>,
}

/// A function's parameter, and its value when a program leaves it out.
#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub ty: Type,
    /// Other types it can have instead, as Python's `int | str` says. What a
    /// program gives decides which, when it's compiled.
    pub others: Vec<Type>,
    pub default: Option<Value>,
}

impl Param {
    /// Every type it can have.
    pub fn types(&self) -> impl Iterator<Item = &Type> {
        std::iter::once(&self.ty).chain(&self.others)
    }
}

impl Function {
    /// `run` gets a value for each parameter. The program can catch an
    /// `Exception` it fails with, of a kind programs know; any other error
    /// ends the call. Either reaches the host as it is if not caught.
    pub fn new(
        name: &str,
        ret: Type,
        run: impl Fn(Vec<Value>) -> Result<Value> + Send + Sync + 'static,
    ) -> Self {
        Self::with(name, Returns::Always(ret), Some(Arc::new(run)), None)
    }

    /// `new`, for an asynchronous function.
    pub fn new_async<F>(
        name: &str,
        ret: Type,
        run: impl Fn(Vec<Value>) -> F + Send + Sync + 'static,
    ) -> Self
    where
        F: Future<Output = Result<Value>> + Send + 'static,
    {
        Self::with(name, Returns::Always(ret), None, Some(boxed(run)))
    }

    fn with(
        name: &str,
        returns: Returns,
        run: Option<Arc<Run>>,
        run_async: Option<Arc<RunAsync>>,
    ) -> Self {
        Function {
            name: name.into(),
            params: Vec::new(),
            returns,
            run,
            run_async,
            imported: false,
            refused: None,
        }
    }

    /// One that a component imports, which only that can call.
    pub(crate) fn import(name: &str, params: Vec<Param>, ret: Type) -> Self {
        Function {
            params,
            imported: true,
            ..Self::with(name, Returns::Always(ret), None, None)
        }
    }

    /// A function whose result's type depends on the t-string it's called
    /// with, as an SQL query's does. It needs one `Template` parameter, which
    /// calls must give a t-string itself and not, say, a variable. `resolve`
    /// gets that, with its values' types, when a program is compiled or loaded,
    /// perhaps more than once. An error it gives is the program's.
    pub fn by_template(
        name: &str,
        resolve: impl Fn(&Shape) -> std::result::Result<Type, String> + Send + Sync + 'static,
        run: impl Fn(Vec<Value>) -> Result<Value> + Send + Sync + 'static,
    ) -> Self {
        let returns = Returns::ByTemplate(Arc::new(resolve));
        Self::with(name, returns, Some(Arc::new(run)), None)
    }

    /// `by_template`, for an asynchronous function.
    pub fn by_template_async<F>(
        name: &str,
        resolve: impl Fn(&Shape) -> std::result::Result<Type, String> + Send + Sync + 'static,
        run: impl Fn(Vec<Value>) -> F + Send + Sync + 'static,
    ) -> Self
    where
        F: Future<Output = Result<Value>> + Send + 'static,
    {
        let returns = Returns::ByTemplate(Arc::new(resolve));
        Self::with(name, returns, None, Some(boxed(run)))
    }

    /// Has `Runtime::call_async` run this instead.
    #[cfg(feature = "python")]
    pub(crate) fn or_async<F>(
        mut self,
        run: impl Fn(Vec<Value>) -> F + Send + Sync + 'static,
    ) -> Self
    where
        F: Future<Output = Result<Value>> + Send + 'static,
    {
        self.run_async = Some(boxed(run));
        self
    }

    /// Whether only `Runtime::call_async` can run it.
    pub(crate) fn is_async(&self) -> bool {
        self.run.is_none()
    }

    /// A method's class and its own name.
    pub(crate) fn method(&self) -> Option<(&str, &str)> {
        self.name.split_once('.')
    }

    /// The type of a call's result, given its t-string if that decides it.
    pub(crate) fn returned(
        &self,
        template: Option<&Shape>,
        known: &Records,
    ) -> std::result::Result<Type, String> {
        match (&self.returns, template) {
            (Returns::Always(ty), None) => Ok(ty.clone()),
            (Returns::ByTemplate(resolve), Some(template)) => {
                let ty = resolve(template)?;
                check_result(&self.name, &ty, known)?;
                Ok(ty)
            }
            (Returns::Always(_), Some(_)) => {
                Err(format!("`{}` returns one type for any t-string", self.name))
            }
            (Returns::ByTemplate(_), None) => Err(format!(
                "what `{}` returns depends on its t-string",
                self.name
            )),
        }
    }

    pub fn param(self, name: &str, ty: Type) -> Self {
        self.add(name, ty, None)
    }

    /// Adds a parameter that is `default` when a program leaves it out.
    pub fn param_or(self, name: &str, ty: Type, default: Value) -> Self {
        self.add(name, ty, Some(default))
    }

    fn add(mut self, name: &str, ty: Type, default: Option<Value>) -> Self {
        self.params.push(Param {
            name: name.into(),
            ty,
            others: Vec::new(),
            default,
        });
        self
    }

    /// Lets the last parameter added have another type instead.
    pub fn or(mut self, ty: Type) -> Self {
        let param = self.params.last_mut();
        param.expect("`or` follows a parameter").others.push(ty);
        self
    }
}

fn boxed<F>(run: impl Fn(Vec<Value>) -> F + Send + Sync + 'static) -> Arc<RunAsync>
where
    F: Future<Output = Result<Value>> + Send + 'static,
{
    Arc::new(move |args| Box::pin(run(args)))
}

impl fmt::Debug for Returns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Returns::Always(ty) => f.debug_tuple("Always").field(ty).finish(),
            Returns::ByTemplate(_) => f.write_str("ByTemplate(..)"),
        }
    }
}

impl fmt::Debug for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Function")
            .field("name", &self.name)
            .field("params", &self.params)
            .field("returns", &self.returns)
            .finish_non_exhaustive()
    }
}

/// What a program can use by name, with no import: classes, exceptions and
/// functions.
#[derive(Clone, Debug, Default)]
pub struct Host {
    pub(crate) records: Vec<Arc<Record>>,
    pub(crate) exceptions: Exceptions,
    pub(crate) functions: Vec<Arc<Function>>,
    /// Whether the program is to be a component, whose protocols can declare
    /// functions that it imports.
    pub(crate) imports: bool,
    /// Finds what else a program can import.
    pub(crate) resolver: Option<Resolver>,
}

type Find = dyn Fn(&str, &str) -> std::result::Result<Option<Vec<Function>>, String> + Send + Sync;

/// Gives the functions of what a program imports, by its module and name, as
/// methods of that name. An error says why it can't be imported.
#[derive(Clone)]
pub(crate) struct Resolver(pub Arc<Find>);

impl fmt::Debug for Resolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Resolver(..)")
    }
}

impl Host {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a class: programs build one with its fields as arguments, and
    /// read and assign its fields. Those can use any of the host's records,
    /// its own included.
    pub fn record(mut self, record: impl Into<Arc<Record>>) -> Self {
        self.records.push(record.into());
        self
    }

    /// Adds an exception that programs can raise, catch and base theirs on. Its
    /// `base` is one that's built in, such as `ValueError`, or another of the
    /// host's, which has to be added first. To raise one, a function fails with an
    /// `Exception` whose `kind` is its name.
    pub fn exception(mut self, name: &str, base: &str) -> Self {
        self.exceptions.add(ExceptionClass {
            name: name.into(),
            base: base.into(),
            own: false,
        });
        self
    }

    /// Adds a function, whose types can use any of the host's records.
    pub fn function(mut self, function: impl Into<Arc<Function>>) -> Self {
        self.functions.push(function.into());
        self
    }

    /// Adds a method to one of the host's classes. `run` gets a copy of the
    /// object, then a value for each parameter, which don't include `self`.
    /// What it changes in the copy doesn't reach the program.
    pub fn method(self, class: &str, mut function: Function) -> Self {
        function.name = format!("{class}.{}", function.name);
        let this = Param {
            name: "self".into(),
            ty: Type::Record(class.into()),
            others: Vec::new(),
            default: None,
        };
        function.params.insert(0, this);
        self.function(function)
    }

    /// Whether it has functions that the program's protocol `class` declares.
    pub(crate) fn declares(&self, class: &str) -> bool {
        let imported = self.functions.iter().filter(|f| f.imported);
        imported
            .filter_map(|f| f.method())
            .any(|(name, _)| name == class)
    }

    /// Finds a function by name, or a method by its class's and its own, as in
    /// `User.greet`.
    pub(crate) fn find(&self, name: &str) -> Option<&Arc<Function>> {
        self.functions.iter().find(|f| f.name == name)
    }
}

/// A host function as a program calls it.
pub(crate) struct Called {
    pub function: Arc<Function>,
    /// The type each parameter has.
    pub params: Vec<Type>,
    pub ret: Type,
}

/// What a loaded program's calls share.
pub(crate) struct Shared {
    /// What the program's pointers count in.
    pub units: Units,
    /// The size of its stack of roots, if it has one.
    pub stack: usize,
    pub records: Records,
    pub exceptions: Exceptions,
    /// The host functions the program calls, by its numbers for them.
    pub functions: Vec<Called>,
    /// The program's t-strings, by its numbers for them.
    pub templates: Vec<Shape>,
}

/// The original host errors, keyed by the pointers to their live messages.
#[derive(Default)]
pub(crate) struct Raised(HashMap<i32, Error>);

impl Raised {
    fn push(&mut self, message: i32, error: Error) {
        self.0.insert(message, error);
    }

    /// Forgets those whose messages are gone.
    pub fn retain(&mut self, kept: impl Fn(i32) -> bool) {
        self.0.retain(|message, _| kept(*message));
    }

    /// Takes the error raised with that kind and message, if there is one.
    pub fn take(&mut self, kind: &str, message: i32) -> Option<Error> {
        let error = self.0.get(&message)?.downcast_ref::<Exception>()?;
        if error.kind != kind {
            return None;
        }
        self.0.remove(&message)
    }
}

/// A program's call of a host function, whose arguments are in 8-byte slots.
/// The first of those gets the result, or the error's message.
struct Call {
    shared: Arc<Shared>,
    function: usize,
    at: usize,
}

impl Call {
    fn new(caller: &Caller<'_, State>, function: i32, at: i32) -> Result<Self> {
        let shared = caller.data().shared.clone();
        let at = shared.units.address(at);
        let function = function as u32 as usize;
        if function >= shared.functions.len() {
            return Err(Error::msg("the program called an unknown host function"));
        }
        Ok(Call {
            shared,
            function,
            at,
        })
    }

    fn called(&self) -> &Called {
        &self.shared.functions[self.function]
    }

    fn args(&self, caller: &mut Caller<'_, State>) -> Result<Vec<Value>> {
        caller.data().check_time()?;
        let args = Guest::of_caller(caller)?.lift_slots(self.at, self.called().params.iter())?;
        caller.data().check_time()?;
        Ok(args)
    }

    fn run(&self, args: Vec<Value>) -> Result<Value> {
        let f = &self.called().function;
        match &f.run {
            Some(run) => run(args),
            None => Err(Error::msg(format!("`{}` is async", f.name))),
        }
    }

    /// Gives the program 0, or an error's kind + 1.
    fn finish(&self, caller: &mut Caller<'_, State>, result: Result<Value>) -> Result<i32> {
        caller.data().check_time()?;
        let Called { function, ret, .. } = self.called();
        match result {
            Ok(result) => {
                if !conforms(&result, ret, &self.shared.records) {
                    return Err(ArgumentError(format!(
                        "`{}` should return {ret}, not {result:?}",
                        function.name
                    ))
                    .into());
                }
                Guest::of_caller(caller)?.store_at(self.at, ret, &result)?;
                Ok(0)
            }
            Err(e) => {
                let Some((kind, message)) = e.downcast_ref::<Exception>().and_then(|e| {
                    let kind = self.shared.exceptions.kind(&e.kind)?;
                    Some((kind, Value::Str(e.message.clone())))
                }) else {
                    return Err(e);
                };
                let message = Guest::of_caller(caller)?.store_at(self.at, &Type::Str, &message)?;
                caller.data_mut().raised.push(message, e);
                Ok(kind as i32 + 1)
            }
        }
    }
}

pub(crate) fn add_to_linker(linker: &mut Linker<State>) -> Result<()> {
    linker.func_wrap(
        "torva",
        "call",
        |mut caller: Caller<'_, State>, function: i32, at: i32| -> Result<i32> {
            let call = Call::new(&caller, function, at)?;
            let result = call.run(call.args(&mut caller)?);
            call.finish(&mut caller, result)
        },
    )?;
    Ok(())
}

/// `add_to_linker`, for programs that can be suspended.
pub(crate) fn add_to_linker_async(linker: &mut Linker<State>) -> Result<()> {
    linker.func_wrap_async(
        "torva",
        "call",
        |mut caller: Caller<'_, State>, (function, at): (i32, i32)| {
            Box::new(async move {
                let call = Call::new(&caller, function, at)?;
                let args = call.args(&mut caller)?;
                let result = match &call.called().function.run_async {
                    Some(run) => run(args).await,
                    None => call.run(args),
                };
                call.finish(&mut caller, result)
            })
        },
    )?;
    Ok(())
}
