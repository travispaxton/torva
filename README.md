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
from host import log, fetch_price
import task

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
    bind = {"host": {"log": log, "fetch_price": fetch_price}, "task": torva.task}
    program = torva.compile(open("examples/host.tv").read(), bind)
    vm = torva.VirtualMachine(bind=bind)
    print(await vm.run(program, "total", "apple", "bread"))  # 2.75


asyncio.run(main())
```

The program imports only what the VM binds: the functions grouped as `host`,
whose annotations give their types, and Torva's task library at `task`. The two prices are fetched at once, each
in its own task.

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

## Upgrading from 0.5 to 0.6

- Modules saved by 0.6 use module format 3. Recompile saved modules from
  their Torva source; 0.6 doesn't load formats 1 and 2.
- There are no built-in namespaces. Group host functions into modules and
  bind each at a path, with Torva's libraries (`torva.task`, `torva.log`,
  `torva.math`) wherever the program imports them:
  `bind={"host": {"log": log}, "task": torva.task}`. In Python, `bind`
  replaces `functions`, `host` and `libraries`; in Rust, `Builder::bind`
  with a `HostModule` replaces `function` and `function_async`.
- The host gives each function's signature: Python from its annotations,
  Rust as a `Signature` in `HostModule::function`. Programs import host
  functions without one, `from host import log`, and the VM refuses a
  module whose imports don't match the functions it binds.
- In Rust, the compile functions take the `HostModule` the VM will bind,
  and `Builder::bind_all` binds the same one.
- Host function names are dotted paths, such as `host.log`, in `checks`,
  `host_times` and modules.
- Import a library whole (`import task`, `import std.math as m`) or by
  member (`from task import start`), instead of `from std import task`.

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

[Releasing](https://github.com/travispaxton/torva/blob/main/docs/releasing.md)
describes how a version goes out to GitHub and PyPI.

## License

[MIT](https://github.com/travispaxton/torva/blob/main/LICENSE)
