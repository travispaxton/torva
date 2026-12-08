# Rust

```toml
[dependencies]
torva = { git = "https://github.com/travispaxton/torva" }
```

[examples/host.rs](../examples/host.rs) compiles and runs
[examples/host.tv](../examples/host.tv) with Rust functions:

```rust
use std::collections::HashMap;
use std::thread;
use torva::{HostModule, Library, Signature, Type, Value, VirtualMachine};

// The functions host.tv imports from host, each with its signature.
let host = HostModule::new()
    // Runs on the worker thread that calls it; keep it quick.
    .function("log", Signature::new([("message", Type::Str)], Type::Nil), |_, args| {
        if let [Value::Str(message)] = args {
            println!("[torva] {message}");
        }
        Ok(Value::Nil)
    })
    // Answers later, from any thread: here a new one, or a task in your async runtime.
    .function_async("fetch_price", Signature::new([("item", Type::Str)], Type::Float), |args, reply| {
        thread::spawn(move || {
            let price = match &args[..] {
                [Value::Str(item)] if item.as_str() == "apple" => 0.5,
                [Value::Str(item)] if item.as_str() == "bread" => 2.25,
                _ => 1.0,
            };
            reply.send(Ok(Value::Float(price)));
        });
    });
// Those functions at host, and Torva's task library at task. The same
// bindings compile the program and run it.
let bind = HostModule::new().bind("host", host).bind("task", Library::Task);
let program = torva::compile_with(include_str!("host.tv"), &bind, &HashMap::new(), &[])?;
let vm = VirtualMachine::builder().bind_all(bind).build()?;

let total = vm.run(&program, "total", vec![Value::from("apple"), Value::from("bread")])?;
println!("{}", total.wait()?);   // or `total.await` in any async runtime
```

```sh
$ cargo run --example host
[torva] pricing apple and bread
2.75
```

## Building a VM

`VirtualMachine::builder()` returns a `Builder`:

| Method | |
|---|---|
| `bind(name, binding)` | a `HostModule` of functions, or a `Library`, at namespace `name`, such as `host` |
| `bind_all(module)` | everything `module` binds, at the same namespaces: the `HostModule` a program was compiled with |
| `limits(Limits)` | the [limits](sandboxing.md) on each call |
| `fuel_mode(FuelMode)` | how guests spend fuel when `Limits::fuel` is set |
| `logger(f)` | gets what programs log: `f(Level, &str)` |
| `trace(f)` | gets every instruction the VM runs, as a line of text |
| `workers(n)` | worker threads; one per core if not set |
| `build()` | the `VirtualMachine` |

A program can import only what the VM binds; no namespace is built in.
`HostModule::new()` groups host functions:

| Method | |
|---|---|
| `function(name, signature, f)` | a host function that answers at once: `f(&Caller, &[Value]) -> Result<Value, String>` |
| `function_async(name, signature, f)` | a host function that answers later: `f(Vec<Value>, Reply)`, then `reply.send(result)` from any thread |
| `bind(name, binding)` | a `HostModule` or `Library` nested at namespace `name` in this one |

- A module bound at `db` with a function `query` gives `db.query`, which
  programs import with `from db import query`. `Library::Task`,
  `Library::Math` and `Library::Log` are Torva's libraries, which programs
  import with `import task` or `from task import start`, at the path
  they're bound to.
- Namespaces nest: `.bind("std", HostModule::new().bind("math",
  Library::Math))` is `std.math`, which programs import with
  `import std.math`. `build()` refuses a name bound twice in a namespace,
  and a name that isn't a plain name, such as `"std.math"`.
- A function's `Signature` is what the compiler checks programs' calls
  against, and what the VM checks a module's import of it against when it
  loads the module.
- `function` callbacks get the `Caller` and the arguments; `function_async`
  callbacks get the arguments and a `Reply`, whose `caller()` is the
  `Caller`. Clone it to use it from another thread.
- `caller.context::<T>()` is the context the run was given, if it's a `T`.
- `caller.charge(n)` spends `n` of the run's [fuel](sandboxing.md) on the
  function's own work, as it goes: at once, or bit by bit from a
  long-running one. If the run can't afford it, it returns `Err`, so the
  function can stop, and the run fails with `LimitExceeded` whatever the
  function answers.
- `function_async` callbacks don't hold up a worker thread while they wait.
- Returning `Err(message)`, or sending it, raises a `HostError` the program
  can catch. So does panicking, dropping the `Reply` without answering, or
  missing the reply time.

## Running programs

- One VM runs any number of modules. `vm.run(&module, name, args)` calls a
  function once; `vm.function(&module, name)` returns a `Function` to `call`
  many times, with the module's imports resolved once. Both fail if the
  module imports a function the VM wasn't given, or one with other types,
  or uses a library the VM didn't bind at the same path.
- `vm.run_with(&module, name, args, context)` and
  `function.call_with(args, context)` give the run a context, any
  `Send + Sync` value, such as who the run is for. Its host functions, in its
  tasks too, get it from `caller.context::<T>()`.
- Both return a `Call`: `call.wait()` blocks for the result, and `Call` is
  also a `Future`, to `.await` in any async runtime. The result is
  `Result<Value, Exception>`; an `Exception` has the thrown `value`, such as
  `Value::Error(ErrorKind::DivisionByZero)`, and the `message` the host sees.
- `vm.interrupt()` raises `Interrupted` in fibers started by `run` and
  `Cancelled` in their tasks.

`Value` is `Nil`, `Bool`, `Int`, `Float`, `Str`, `List`, `Map`, `Record`,
`Error` or `Task`; `Value::from` makes one from a `&str`, `String`, `i64`,
`f64` or `bool`.

## Compiling

| Function | |
|---|---|
| `compile(source)` | a `Module` |
| `compile_with(source, bind, exports, records)` | with the `HostModule` the VM will bind, whose functions' signatures the program's calls are checked against, the functions the program must define, and the host's records |
| `compile_checked(source, bind, exports, records, check)` | also calling `check` with each host call |
| `compile_modules(source, bind, exports, records, check, modules)` | also linking in the [modules](language.md#modules) the program imports; `modules` gives a module's source by its path, `Ok(None)` if there's none |
| `compile_to_text(...)` | the module's text, without loading it |
| `analyze`, `complete`, `format`, `syntax_tree` | for [editors](editors.md) |

A `Signature` has `params`, `returns`, and:

- `defaults`: each parameter's default value, if it has one;
- `generic`: for a host function called with a record, `query[User](...)`;
  its types name the record as `Type::Record(TYPE_PARAM, ...)`;
- `optional`: for an export the program may leave out;
- `named`: for a host function that takes named arguments past its
  parameters; its last parameter, a `map[str, any]` (`Type::Any`, which only host signatures use), gets them, and so does
  the Rust function, as its last argument.

`check` gets each `HostCall` (`function`, `record`, `args`, `named` and
`line`, each `Arg` with `ty`, `value`, `items` and `entries`) and returns
`Err(message)` to fail the compile, such as to refuse a query that isn't a
string literal.

## Records

Pass the host's records as `RecordDef`s (`name`, `fields`, `host: true`) to
`compile_with` and `Module::check`. A signature names the host's record `i`
as `Type::Record(i, name)`.

## Modules

`module.to_text()` and `Module::from_text(text)` save and load a module in a
readable text format, `to_bytes` and `from_bytes` in a compact binary one.
Loading verifies the module again. The text format is the VM's own, and can
be written by hand; [module formats](modules.md) describes both forms:

```rust
let program = Module::from_text(r#"
    (version 3)
    (import host.shout (params str) (returns str))
    (func main (params str) (returns str) (registers 2)
      (call_host r1 host.shout r0 1)
      (ret r1))
"#)?;
```

`module.check(&exports, &records)` checks that a module loaded from storage
defines each function in `exports` with that signature, and each of the
host's records with the same fields.

## Features

| Feature | |
|---|---|
| `python` | the Python extension module; maturin enables it |
| `checked` | bounds-checks instruction and register indexes too; see [sandboxing](sandboxing.md) |
