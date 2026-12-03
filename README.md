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
    i = 0
    while i < len(points) {
        sum.x = sum.x + points[i].x
        sum.y = sum.y + points[i].y
        i = i + 1
    }
    return Point { x: sum.x / len(points), y: sum.y / len(points) }
}
```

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
    vm = torva.VirtualMachine(program, functions={"log": log, "fetch_price": fetch_price})
    print(await vm.run("total", "apple", "bread"))


asyncio.run(main())
```

```sh
$ uv run examples/host.py
[torva] pricing apple and bread
2.75
```

- `vm.run` returns an asyncio future. The VM's worker threads run the program
  without the GIL, so your event loop keeps going.
- `async def` functions are awaited on that event loop. Plain functions run in
  its thread pool, so a slow one doesn't block it.
- A Python exception becomes a `HostError` the program can catch.
- A Python host can leave the types out (`from host import fetch_price`) and
  pass the functions to the compiler instead, which reads their annotations:
  `torva.compile(source, {"fetch_price": fetch_price})`.

## Rust

[examples/host.rs](examples/host.rs) compiles and runs the same program with
Rust functions:

```rust
use std::thread;
use torva::{Value, VirtualMachine};

let program = torva::compile(include_str!("host.tv"))?;
let vm = VirtualMachine::builder(program)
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

let total = vm.run("total", vec![Value::from("apple"), Value::from("bread")])?;
println!("{}", total.wait()?);   // or `total.await` in any async runtime
```

```sh
$ cargo run --example host
[torva] pricing apple and bread
2.75
```

- `function_async` callbacks don't hold up a worker thread while they wait.
- Returning `Err(message)` raises a `HostError` the program can catch.
- `build()` fails if the program imports a function you didn't provide.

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
vm = torva.VirtualMachine(program, functions=..., fuel=10_000_000, time=2.0,
                          memory=64 << 20, cores=2, host_times={"fetch_price": 1.0})
```

```rust
let vm = VirtualMachine::builder(program)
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
