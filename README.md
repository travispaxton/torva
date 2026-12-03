# torva

A lightweight virtual machine that runs programs as fibers across all CPU
cores. Fibers are preempted, so one busy fiber can't starve the others, and the
VM never holds Python's GIL. You can embed it in Python or Rust and give
programs functions from either.

## Setup

The Python package requires CPython 3.15 or newer.

```sh
uv sync                   # builds the VM and installs it into .venv
uv run pytest             # Python tests
cargo test                # Rust tests
```

Run `cargo test --all-features` with Python installed to test the Rust build
with both the Python bindings and the `checked` feature enabled.

## A program

Programs are written in a small, statically typed language. The compiler is
part of torva: `torva.compile` in Python and `torva::compile` in Rust return a
`Module`, which saves and loads with `to_text` / `from_text` (a readable
format) and `to_bytes` / `from_bytes` (a compact binary).

```go
record Point { x: float, y: float }

fn centroid(points: list[Point]) -> Point {
    sum = Point { x: 0, y: 0 }
    for p in points {
        sum.x = sum.x + p.x
        sum.y = sum.y + p.y
    }
    return Point { x: sum.x / len(points), y: sum.y / len(points) }
}
```

A parameter can have a default, a literal that calls leaving it out pass
instead: `fn greet(name: str, greeting: str = "hello")` can be called as
`greet("ann")`. Defaults are `nil`, `true`, `false`, numbers, strings, `[]`
or `{}`, and parameters with defaults come last. A host function's defaults
come from its Python signature (`def log(message: str, level: int = 1)`) or,
in Rust, `Signature::defaults`. A module stores its functions' defaults, so a
host calling one with `run` or `function` can leave those arguments out too.

`for item in list { }` runs its body for each item of a list, and
`for i, item in list { }` gives each one's index too. To loop over a map, loop
over its `keys()`. The list's length is read once, before the first run, so
appending to it in the body doesn't make the loop run longer. `while cond { }`
loops while a condition holds. In either loop, `break` leaves the loop and
`continue` goes on to the next run; leaving a `try` this way runs its
`finally` first.

Lists (`list[T]`), maps (`map[K, V]`, keyed by `int`, `str` or `bool`) and
records live in each fiber's own heap, which has its own garbage collector.
They are copied when they pass to another task or the host.

[examples/host.tv](examples/host.tv) prices two items in parallel, calling two
functions the host provides:

```go
from host import log(message: str), fetch_price(item: str) -> float
from torva import task

fn total(a: str, b: str) -> float {
    log("pricing " + a + " and " + b)
    x = task.start(fetch_price, a)
    y = task.start(fetch_price, b)
    return x.wait() + y.wait()
}
```

`from host import` declares functions the embedding program supplies, with
their types, so calls to them are checked when compiling and again when the VM
loads the program. `task.start` runs a function in a new fiber, and `.wait()`
returns its result or raises its error.

The built-in functions are `len`, `str`, `int` and `float`. `from torva import
math` adds:

| Function | Returns |
|---|---|
| `math.abs(x)` | `x` without its sign, an `int` for an `int` |
| `math.min(a, b)`, `math.max(a, b)` | the smaller or larger, an `int` if both are |
| `math.round(x)` | the nearest `int`, halves away from zero: `math.round(-2.5)` is `-3` |

`from torva import log` adds `log.debug`, `log.info`, `log.warning` and
`log.error`, which each take a value of any type and hand it to the VM's
logger at that level, as `str` would show it: the `logger` a Python
`VirtualMachine` is given, or `Builder::logger` in Rust. Without a logger,
they do nothing.

## Python

[examples/host.py](examples/host.py) supplies the functions and runs `total`:

```python
import asyncio
import torva


def log(message: str) -> None:
    print(f"[torva] {message}")


async def fetch_price(item: str) -> float:
    await asyncio.sleep(0.1)
    return {"apple": 0.5, "bread": 2.25}.get(item, 1.0)


async def main() -> None:
    program = torva.compile(open("examples/host.tv").read())
    vm = torva.VirtualMachine(functions={"log": log, "fetch_price": fetch_price})
    print(await vm.run(program, "total", "apple", "bread"))


asyncio.run(main())
```

```sh
$ uv run examples/host.py
[torva] pricing apple and bread
2.75
```

- One VM runs any number of modules, side by side: pass the module to
  `vm.run(module, ...)` or `vm.function(module, ...)`. The VM's functions are
  available to every module, and each module may import any of them.
- `vm.run` returns an asyncio future. The VM's worker threads run the program
  without the GIL, so your event loop keeps going.
- `async def` functions are awaited on that event loop. Plain functions run in
  its thread pool, so a slow one doesn't block it.
- A Python exception becomes a `HostError` the program can catch.
- A Python host can leave the types out (`from host import fetch_price`) and
  pass the functions to the compiler instead, which reads their annotations:
  `torva.compile(source, {"fetch_price": fetch_price})`.

### Records from the host

A `torva.Record` subclass declares a record type for programs, so they use it
without declaring it. The class name is the record's name and its annotations
are the fields, in order. Records the program returns come back as instances
of the class.

```python
class Request(torva.Record):
    method: str
    path: str


class Response(torva.Record):
    status: int
    body: str


def route(req: Request) -> Response: ...  # a stub: only its annotations count


program = torva.compile(
    "fn route(req: Request) -> Response { return Response { status: 200, body: req.path } }",
    exports={"route": route},
)
vm = torva.VirtualMachine()
response = await vm.function(program, "route", route)(Request(method="GET", path="/"))
assert isinstance(response, Response)
```

- `compile` finds the record classes that `host` and `exports` annotations
  name, and those their fields name. List any others the program uses in
  `records=[...]`.
- A program that declares a record with the same name fails to compile.
- `Module.check` compares the host's records with the module's by name and
  field layout, so a module compiled against an older `Request` is refused.
  After `check`, the module's records come back as the host's classes.
- In Rust, pass `RecordDef`s to `compile_with` and `Module::check`. A
  signature names the host's record `i` as `Type::Record(i, name)`.

#### Resolving records as they're used

Instead of listing records up front, a host can decide on each one the
program asks for. `resolve` gets each capitalized name the source uses as a
type or record literal without declaring it, and returns a `Record` subclass,
or None to leave it unknown:

```python
module = torva.compile(source, resolve=lambda name: ALLOWED.get(name))
module.host_records  # ["User"]: the records it took from the host
```

`Module.check(exports, resolve=...)` asks again for each of a loaded module's
host records, so a record the host no longer allows, or whose fields changed,
stops the module from loading.

#### Generic host functions

A host function with a record type parameter is called with a record, and its
return type follows that record:

```python
def query[T: torva.Record](
    record: type[T], sql: str
) -> list[T]: ...  # record is the class the program named


module = torva.compile(
    'from host import query\nfn names() -> list[User] { return query[User]("...") }',
    host={"query": query},
    resolve=lambda name: ALLOWED.get(name),
)
```

Each use becomes its own import, `query.User`, typed `(str, str) -> list[User]`,
which the VM runs with the host's `query`. Only the host's records can be
used this way.

#### Checking host calls

`checks` maps host function names to functions the compiler calls for each
call of that host function, so a host can reject arguments before the program
runs. Each gets the record class (for a generic function), then a `torva.Arg`
for each argument: its `type` in the source, its `value` if it's a `literal`,
its `items` if it's a list literal, and its `entries`, pairs of `Arg`s, if it's
a map literal. An exception fails the compile:

```python
def query[T: torva.Record](record: type[T], sql: str, params: list[Any]) -> list[T]: ...


def check_query(record: type[torva.Record], sql: torva.Arg, params: torva.Arg) -> None:
    if not sql.literal:
        raise ValueError("the SQL must be a string literal")
    if params.items is None:
        raise ValueError("the params must be a list literal")
    types = [item.type for item in params.items]  # ["str", "int"] for [name, 1]


torva.compile(source, host={"query": query}, checks={"query": check_query})
# CompileError: line 3: query[User]: the SQL must be a string literal
```

A parameter annotated `typing.Any` takes a value of any type, and a list
literal can go where a `list[Any]` is wanted, so `[name, 1]` passes a `str`
and an `int`. Torva source has no `any` type itself.

From Rust, `compile_checked` takes a closure that gets each `HostCall`
(`function`, `record`, `args` and `line`, each `Arg` with `ty`, `value`,
`items` and `entries`) and returns `Err(message)` to fail the compile.

## Rust

[examples/host.rs](examples/host.rs) compiles and runs the same program with
Rust functions:

```rust
use std::thread;
use torva::{Value, VirtualMachine};

let program = torva::compile(include_str!("host.tv"))?;
let vm = VirtualMachine::builder()
    // Runs on the worker thread that calls it; keep it quick.
    .function("log", |args| {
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

- `function_async` callbacks don't hold up a worker thread while they wait.
- Returning `Err(message)` raises a `HostError` the program can catch.
- One VM runs any number of modules. `vm.run(&module, ...)` calls a function
  once; `vm.function(&module, name)` returns a `Function` to `call` many
  times, with the module's imports resolved once. Both fail if the module
  imports a function you didn't provide.

## Sandboxing

A program can only affect the outside world through the host functions it
imports, and only with the declared types: the VM checks arguments when the
program loads and each host function's result when it returns.

Limits cap what each `run` call, together with every task it starts, may use.
Exceeding one raises `LimitExceeded`, which the program cannot catch; other
calls on the same VM are unaffected. At the task limit, `task.start` waits for
a free slot; if every task is waiting for one, directly or through a task it
waits on, the call raises `Deadlock`, which the program cannot catch either.

| Limit | Python | Rust (`Limits`) |
|---|---|---|
| Jumps and calls | `fuel=` | `fuel` |
| Wall-clock seconds | `time=` | `time` |
| Bytes of registers in use plus strings created | `memory=` | `memory` |
| Tasks running at once (more wait to start) | `tasks=` | `tasks` |
| Fibers running at once, which caps the cores used | `cores=` | `cores` |
| Seconds a host function may take to reply | `host_time=`, `host_times={name: s}` | `host_time`, `host_times` |

```python
vm = torva.VirtualMachine(
    functions=...,
    fuel=10_000_000,
    time=2.0,
    memory=64 << 20,
    cores=2,
    host_times={"fetch_price": 1.0},
)
```

```rust
let vm = VirtualMachine::builder()
    .limits(Limits { fuel: Some(10_000_000), cores: Some(2), ..Limits::default() })
    .build()?;
```

- A host function that misses its reply time, panics, or drops its `Reply`
  without answering raises a `HostError` in the program.
- A panic inside the VM fails only the fiber it happened in, as an
  `InternalError`; the VM keeps running.
- Typed instructions trust the verifier's proof of their operand types. Build
  with the `checked` Cargo feature to check them anyway, turning a verifier
  bug into an `InternalError`.
- `fuzz/` holds fuzz tests for the loader, verifier and interpreter
  (`cargo +nightly fuzz run load`, `cargo +nightly fuzz run execute`).
