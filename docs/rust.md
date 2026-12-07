# Rust

```toml
[dependencies]
torva = { git = "https://github.com/travispaxton/torva" }
```

[examples/host.rs](../examples/host.rs) compiles and runs
[examples/host.tv](../examples/host.tv) with Rust functions:

```rust
use std::thread;
use torva::{Value, VirtualMachine};

let program = torva::compile(include_str!("host.tv"))?;
let vm = VirtualMachine::builder()
    // Runs on the worker thread that calls it; keep it quick.
    .function("log", |_, args| {
        if let [Value::Str(message)] = args {
            println!("[torva] {message}");
        }
        Ok(Value::Nil)
    })
    // Answers later, from any thread: here a new one, or a task in your async runtime.
    .function_async("fetch_price", |args, reply| {
        thread::spawn(move || {
            let price = match &args[..] {
                [Value::Str(item)] if item.as_str() == "apple" => 0.5,
                [Value::Str(item)] if item.as_str() == "bread" => 2.25,
                _ => 1.0,
            };
            reply.send(Ok(Value::Float(price)));
        });
    })
    .build()?;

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
| `function(name, f)` | a host function that answers at once: `f(&[Value]) -> Result<Value, String>` |
| `function_async(name, f)` | a host function that answers later: `f(Vec<Value>, Reply)`, then `reply.send(result)` from any thread |
| `limits(Limits)` | the [limits](sandboxing.md) on each call |
| `fuel_mode(FuelMode)` | how guests spend fuel when `Limits::fuel` is set |
| `logger(f)` | gets what programs log: `f(Level, &str)` |
| `trace(f)` | gets every instruction the VM runs, as a line of text |
| `workers(n)` | worker threads; one per core if not set |
| `build()` | the `VirtualMachine` |

- A function named like `"db.query"` is in a library, which programs import
  with `from db import query`. `build()` refuses any other kind of name, and
  the libraries `torva` and `host`.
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
  module imports a function the VM wasn't given.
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
| `compile_with(source, hosts, exports, records)` | with the host's function signatures, the functions the program must define, and the host's records |
| `compile_checked(source, hosts, exports, records, check)` | also calling `check` with each host call |
| `compile_modules(source, hosts, exports, records, check, modules)` | also linking in the [modules](language.md#modules) the program imports; `modules` gives a module's source by its path, `Ok(None)` if there's none |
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
    (version 1)
    (import shout (params str) (returns str))
    (func main (params str) (returns str) (registers 2)
      (call_host r1 shout r0 1)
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
