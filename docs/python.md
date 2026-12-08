# Python

```sh
pip install torva   # CPython 3.13 or newer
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
    print(await vm.run(program, "total", "apple", "bread"))


asyncio.run(main())
```

```sh
$ uv run examples/host.py
[torva] pricing apple and bread
2.75
```

## Running programs

`torva.VirtualMachine(workers=None, bind=None, ...)` starts a VM with a
worker thread per core, or `workers` of them. `bind` is everything programs
may import, by namespace; no namespace is built in. Each namespace gets a
dict, of Python functions and nested namespaces, or one of Torva's libraries:
`torva.task`, `torva.math` or `torva.log`.

```python
bind = {"db": {"query": query}, "std": {"math": torva.math}, "task": torva.task}
```

Programs import `from db import query`, `import std.math as m` or
`from task import start`. A key that isn't a plain name, such as `"std.math"`,
or a value that isn't a function, dict or library, raises `ValueError`. The
[limits](sandboxing.md) and `logger` are keyword arguments.

- One VM runs any number of modules, side by side: pass the module to
  `vm.run(module, ...)` or `vm.function(module, ...)`. The VM's functions are
  available to every module, and each module may import any of them.
- `vm.run(module, name, *args)` returns an asyncio future. The VM's worker
  threads run the program without the GIL, so your event loop keeps going.
- `vm.function(module, name)` returns a `Function` to call many times, with
  the module loaded once: `await vm.function(module, "add")(2, 3)`. Given a
  stub as a third argument, it checks the program's function against the
  stub's annotations and takes its type, for type checkers.
- Both raise `ValueError` if the module imports a function the VM doesn't
  bind, or one whose annotations give other types, or uses a library the VM doesn't bind at the same path.
- `vm.interrupt()` raises `Interrupted` in fibers started by `run` and
  `Cancelled` in their tasks, at each one's next jump, call or wait.

Values pass between Python and programs as:

| Torva | Python |
|---|---|
| `int`, `float`, `bool`, `str` | `int`, `float`, `bool`, `str` |
| `nil` | `None` |
| `list[T]` | `list` |
| `map[K, V]` | `dict` |
| a record | a `torva.Record`, a `dict` with a `name`; a plain `dict` passes in |
| an error kind | its name, such as `"DivisionByZero"` |

An error the program doesn't catch raises `RuntimeError` with the function
and line it came from, `f line 1: division by zero`; a [limit](sandboxing.md)
raises `LimitExceeded` and a deadlock `Deadlock`, both `RuntimeError`s.

## Host functions

- `async def` functions are awaited on the event loop of the `run` call that
  led to them. Plain functions run in its default thread pool, so a slow one
  doesn't block it.
- Both run in a copy of the `contextvars` that `vm.run` (or the function's
  call) was made in, so a `ContextVar` set before the call, like the user a
  request is for, is what the program's host calls see.
- `torva.charge(n)` spends `n` of the run's [fuel](sandboxing.md) on the
  function's own work, as it goes: at once, or bit by bit in a long-running
  one. If the run can't afford it, it raises `LimitExceeded`, so the function
  can stop, and the run fails with `LimitExceeded` whatever it returns.
- A Python exception becomes a `HostError` the program can catch. So does a
  function that takes longer than its `host_time`.
- A value of the wrong type returned to the program raises `TypeError` in it.

Programs import host functions without types (`from host import
fetch_price`): the compiler reads them from the functions' annotations, so
pass it the same `bind` as the VM:
`torva.compile(source, {"host": {"fetch_price": fetch_price}})`. The VM
checks a module's imports against those types when it loads it.
Their parameters' defaults (None, a bool, int, float or str, `[]` or `{}`)
are defaults in Torva too.

| Python annotation | Torva type |
|---|---|
| `int`, `float`, `bool`, `str`, `None` | `int`, `float`, `bool`, `str`, `nil` |
| `list[T]` | `list[T]` |
| `dict[K, V]` | `map[K, V]` |
| `T \| None`, `Optional[T]` | `T?` |
| a `torva.Record` subclass | that record |
| `typing.Any` | a value the host leaves open; see below |

Torva source has no `any` type, and a program can't write one. `typing.Any`
is how a host leaves a type open, in its functions' parameters and results
and in its records' fields:

- A parameter annotated `Any` takes a value of any type. One annotated
  `list[Any]` or `dict[K, Any]` takes a list or map literal whose values
  have different types, like `[name, 1]`; a variable must match exactly,
  so a `list[int]` isn't a `list[Any]`.
- A value the host gives as `Any` can only be passed on: to `str`, to the
  `log` functions, or to another parameter annotated `Any`. A program
  can't do arithmetic with it, compare it, or assign it to a typed variable.
- Where the compiler names such a type, as in an `Arg`'s `type` or an
  error, it writes `any`: `list[any]`.
- An export can't use `Any`, since the program's function couldn't match it.

## Logging

```python
vm = torva.VirtualMachine(logger=logging.getLogger("programs"))
```

`logger` gets what programs log with `log.debug`, `log.info`, `log.warning`
and `log.error`, at those levels. With `trace=True`, it also gets every
instruction the VM runs, at DEBUG level:
`[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`, with the fiber, function,
instruction number, instruction and the values of the registers it reads.
Tracing slows the VM down; without it, it costs nothing.

## Saving modules

`module.to_text()` and `torva.Module.from_text(text)` save and load a module
in a readable text format; `module.to_bytes()` and
`torva.Module.from_bytes(data)` in a compact binary one. Loading verifies the
module again, and raises `ValueError` if it's invalid. [Module formats](modules.md)
describes both.

`module.functions` lists the functions a module defines, and
`module.host_records` the records it took from the host.

## Records from the host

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

- `exports` maps the names of functions the program must define to stubs
  whose annotations give the signatures they must have.
- `compile` finds the record classes that `host` and `exports` annotations
  name, and those their fields name. List any others the program uses in
  `records=[...]`.
- A program that declares a record with the same name fails to compile.
- `Module.check(exports, records=None, resolve=None)` compares a loaded
  module with the host's exports and records, by name and field layout, so a
  module compiled against an older `Request` is refused with `ValueError`.
  After `check`, the module's records come back as the host's classes.

### Optional exports

`torva.optional(f)` marks an export the program may leave out, such as a hook
the host calls only if it's there. A program that defines it must still give
it `f`'s signature. `module.functions` lets the host tell:

```python
def before_save(new: list[Account]) -> list[Account]: ...


module = torva.compile(source, exports={"before_save": torva.optional(before_save)})
if "before_save" in module.functions:
    new = await vm.run(module, "before_save", new)
```

### Resolving records as they're used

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

## Generic host functions

A host function with a record type parameter is called with a record, and its
return type follows that record:

```python
def query[T: torva.Record](record: type[T], sql: str) -> list[T]: ...


module = torva.compile(
    'from host import query\nfn names() -> list[User] { return query[User]("...") }',
    bind={"host": {"query": query}},
    resolve=lambda name: ALLOWED.get(name),
)
```

`record` is the class the program named. Each use becomes its own import,
`host.query[User]`, typed `(str, str) -> list[User]`, which the VM runs with the
host's `query`. The record can be the host's or one the program declares
(`record Row { name: str }`). For a declared record the host function gets a
class Torva makes, a `Record` subclass whose annotations are the record's
fields: `Row.__annotations__ == {"name": str}`.

## Checking host calls

`checks` maps host functions' full names, such as `"host.query"`, to functions the compiler calls for each
call of that host function, so a host can reject arguments before the program
runs. Each gets the record class (for a generic function), then a `torva.Arg`
for each argument: its `type` in the source, its `value` if it's a `literal`,
its `items` if it's a list literal, and its `entries`, pairs of `Arg`s, if
it's a map literal. An exception fails the compile with a `CompileError`
naming the call's line.

A host function with `**params` takes named arguments past its parameters,
whatever their names: each is typed in the source like any argument, and its
check gets them as keyword arguments, `Arg`s, to accept or refuse. So such a
function needs a check, and only a host function may have `**`. At run time
it gets them as keyword arguments:

```python
def query[T: torva.Record](record: type[T], sql: str, **params: Any) -> list[T]: ...


def check_query(
    record: type[torva.Record], sql: torva.Arg, **params: torva.Arg
) -> None:
    if not sql.literal:
        raise ValueError("the SQL must be a string literal")
    types = {name: arg.type for name, arg in params.items()}  # {"id": "int"}


torva.compile(
    source, bind={"host": {"query": query}}, checks={"host.query": check_query}
)
# query[User]("SELECT name FROM User WHERE id = :id", id: user_id)
# CompileError: line 3: query[User]: the SQL must be a string literal
```

## Errors

| Exception | Raised by |
|---|---|
| `torva.CompileError` | `compile` and `format`, with `line`, `start` and `end` |
| `ValueError` | loading, checking or binding an invalid module |
| `RuntimeError` | a call that ends in an error the program didn't catch |
| `torva.LimitExceeded` | a call that exceeds a limit |
| `torva.Deadlock` | a call whose tasks all wait for a task slot |

Editors have their own page: [completion, analysis and formatting](editors.md).
