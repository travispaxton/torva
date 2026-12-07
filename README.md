# torva

A lightweight virtual machine that runs programs as fibers across all CPU
cores, for running code you didn't write inside a Python or Rust service.

- **Parallel.** Programs start tasks that run on every core. Fibers are
  preempted, so one busy fiber can't starve the others, and the VM never
  holds Python's GIL.
- **Sandboxed.** A program reaches the outside world only through the
  functions you give it, with the types you declare. Limits cap the fuel,
  time, memory, tasks and cores each call may use.
- **Typed.** Programs are written in a small, statically typed language. The
  compiler is built in, and every module is verified when it loads.
- **Embeddable.** Give programs functions from Python, sync or `async`, or
  from Rust. Your records become the program's types.
- **Editor-ready.** Completion, errors as you type, hover, go-to-definition
  and formatting for the language, from the same compiler.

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
    print(await vm.run(program, "total", "apple", "bread"))  # 2.75


asyncio.run(main())
```

The two prices are fetched at once, each in its own task.

## Install

```sh
pip install torva   # CPython 3.13 or newer
```

For Rust, add it from git:

```toml
[dependencies]
torva = { git = "https://github.com/travispaxton/torva" }
```

## Documentation

- [The language](https://github.com/travispaxton/torva/blob/main/docs/language.md): types, functions, records, errors,
  tasks and the built-ins.
- [Python](https://github.com/travispaxton/torva/blob/main/docs/python.md): running programs, host functions, records from
  the host, generic host functions and checking host calls.
- [Rust](https://github.com/travispaxton/torva/blob/main/docs/rust.md): the VM builder, host functions, compiling with
  signatures, and the module formats.
- [Editors](https://github.com/travispaxton/torva/blob/main/docs/editors.md): completion, analysis, string languages and
  formatting.
- [Sandboxing](https://github.com/travispaxton/torva/blob/main/docs/sandboxing.md): limits, failures and fuzzing.
- [Module formats](https://github.com/travispaxton/torva/blob/main/docs/modules.md): the text and binary
  forms modules save in, their instructions, and verification.

[examples/](https://github.com/travispaxton/torva/tree/main/examples) has programs and hosts to run:
`uv run examples/host.py` or `cargo run --example host`.

## Upgrading from 0.4 to 0.5

- Modules saved by 0.5 use module format 2, which 0.4 can't load. 0.5 still
  loads modules saved by 0.4.
- In Python, the `Span` type of a hover's definition is now `Definition`,
  with a `module` field: the path of the module it's in, or `None`.

## Upgrading from 0.3 to 0.4

- Recompile saved text and binary modules from their Torva source to write
  module format 1. Replace any cached copies before running them on 0.4.
- Give every Torva function that returns a value an explicit return type,
  such as `fn count() -> int`.
- Update Rust `Builder::function` callbacks to take a `&Caller` before
  their arguments. Use `|_, args|` if the callback only needs its arguments.
  Asynchronous callbacks can get their caller from `reply.caller()`.
- Recalibrate fuel limits. Fuel now costs one unit per VM instruction, up
  from one per jump or call. Host callbacks may charge for their own work
  through the same budget. `fuel_mode="control_flow"` charges much as 0.3
  did.

## Development

```sh
uv sync                   # builds the VM and installs it into .venv
uv run pytest             # Python tests
cargo test                # Rust tests
```

Run `cargo test --all-features` with Python installed to test the Rust build
with both the Python bindings and the `checked` feature enabled.

## License

[MIT](https://github.com/travispaxton/torva/blob/main/LICENSE)
