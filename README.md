# torva

Compiles a restricted, statically typed subset of Python to WebAssembly and
runs it sandboxed in [Wasmtime](https://wasmtime.dev), for running code you
didn't write inside a Rust service.

```python
def sieve(n: int) -> int:
    flags: list[bool] = []
    i = 0
    while i <= n:
        flags.append(True)
        i += 1
    count = 0
    p = 2
    while p <= n:
        if flags[p]:
            count += 1
            m = p * p
            while m <= n:
                flags[m] = False
                m += p
        p += 1
    return count
```

```rust
let runtime = torva::Runtime::new(torva::Limits::default())?;
let program = runtime.load(source)?;
let count = runtime.call(&program, "sieve", &[torva::Value::Int(5_000_000)])?;
```

```python
import logging, torva

runtime = torva.Runtime(timeout=5.0, logger=logging.getLogger("guest"))
program = runtime.load(source)
runtime.call(program, "sieve", 5_000_000)
```

## Install

```sh
pip install torva   # Python 3.14 or newer
```

Rust 1.98 or newer is required to build from source. To use Torva from Rust,
add it from git:

```toml
[dependencies]
torva = { git = "https://github.com/travispaxton/torva" }
```

`torva-base`, in the same repository, is only Python's text for values and its
calendar, such as `torva_base::text::float_repr` and `torva_base::time::date_str`.
It's for projects that don't need the compiler.

## Calling programs

Each top-level `def` is a function the host can call. Arguments and results
can be any of the language's types: Python `int`, `float`, `bool`, `str`, `bytes`,
`date`, `datetime`, `timedelta`, `Decimal`, `None`, `list` and `dict` (Rust
`torva::Value`); an argument of the wrong type raises `TypeError`
(`ArgumentError`). Every call runs in a fresh instance with its own memory, and
fails once it passes the timeout or memory limit.

The memory limit is 256 MiB unless you give another, up to 32 GiB, as in
`Runtime(memory=8 << 30)`. Programs loaded with a limit over 4 GiB use 64-bit
memory, which makes them up to about 50% slower, and the higher the limit, the
longer each call takes to start (about 0.1 ms at 32 GiB), so only give one to
those that need it. Within a call, memory is used again once nothing refers to
what's in it. It can take more than its values do, as a list is copied when it
grows and gaps between values aren't always filled.

With more calls at once than cores, they take turns, and each takes longer. To
limit only the time that each one runs, give a `cpu_timeout` too, with a longer
`timeout` for all of it (Rust: `Limits::cpu_timeout`):

```python
runtime = torva.Runtime(cpu_timeout=5.0, timeout=60.0)
```

A call runs on the thread that makes it and blocks it until it returns.
Python's GIL is released meanwhile, so calls from several threads run in
parallel. Async code uses [`call_async`](#async-calls) instead.

`load` takes `typing.Protocol` classes the program must satisfy (Rust:
`Program::satisfies`), raising `TypeError` unless it defines each public
method with exactly its types, omitting `self` or `cls` where applicable:

```python
class Handler(Protocol):
    def handle(self, items: list[str]) -> dict[str, int]: ...


program = runtime.load(source, Handler)
```

It also takes dataclasses, which that program can then use by name, with no
import, and pass back and forth with the host (Rust: `Runtime::load_with` with
`torva::Host` and `Record`). Each program can have its own:

```python
@dataclass
class Request:
    path: str


@dataclass
class Response:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)


program = runtime.load(
    """
def handle(req: Request) -> Response:
    resp = Response()
    resp.headers["path"] = req.path
    return resp
""",
    Request,
    Response,
)
response = runtime.call(program, "handle", Request("/"))
```

Records are copied in and out, so changes the program makes to an argument
don't reach the host. On the way back, Torva allocates the dataclass and sets
its fields directly. Its initializer and `__post_init__` run when Python code
constructs an instance. If a record has a registered dataclass, use that class
for arguments and host function results. A program can read and assign its
fields and leave out fields with a default (Rust: `Record::field_or`) when it
builds one. Of
default factories only `list` and `dict` count; the program must give a field
with any other. A value that nests over 300 deep, or contains itself, can't
pass in either direction.

And it takes functions, which the program can call by name like its own. Their
parameters and results need annotations (Rust: `torva::Function`):

```python
def lookup(key: str, limit: int = 10) -> list[str]:
    return database.find(key)[:limit]


program = runtime.load(
    "def f() -> int:\n    return len(lookup('a', limit=5))\n", lookup
)
```

A program can call only the functions passed to `load`. They run outside the
sandbox with all that the host can do, on the thread that called the program,
and the timeout counts their time. If the deadline passes while a synchronous
host function runs, the call reports a timeout as soon as that function ends.
If a host function raises an
error programs know, such as `ValueError`, the program can catch it; anything
else, or a `RuntimeError`, ends the call. Uncaught, either reaches the host as the same exception.

Programs also know the exceptions given to `load` (Rust: `Host::exception`), which they can
raise, catch and base their own on:

```python
class NotFound(LookupError):
    pass


def find(id: int) -> str:
    raise NotFound(f"there is no {id}")


program = runtime.load(
    """
class NoUser(NotFound):
    pass


def name(id: int) -> str:
    if id < 0:
        raise NoUser("ids are above 0")
    try:
        return find(id)
    except NotFound as e:
        return str(e)
""",
    NotFound,
    find,
)
```

An exception's class has to be one that can be made with only a message, and can't be based on
two that the program knows, unless one of those is based on the other. A program that isn't given the class of one that's
raised sees it as the first in its `__mro__` that it knows. One that the program
defines and doesn't catch reaches the host as a class of that name, based on what the program's
is: here `except NotFound` catches a `NoUser`. In Rust, `Exception::kind` is its name, and
`Program::exceptions` says what it's based on.

### Async calls

`call_async` makes a call from async code, where functions given to `load` can
be `async def` (Rust: `Runtime::call_async` and `Function::new_async`):

```python
async def lookup(key: str) -> list[str]:
    return await database.find(key)


program = runtime.load("def f() -> int:\n    return len(lookup('a'))\n", lookup)
result = await runtime.call_async(program, "f")
```

The program has no `async` or `await`: it calls `lookup` like any function, and
is suspended until that returns. Meanwhile it takes no thread, so many calls can
wait at once. It does its calls one by one, in order.

A `Runtime` has up to 1,000 calls at once, made either way, running or
suspended. More wait their turn, in the order they were made, and one whose
`timeout` passes first fails. `Runtime(calls=200)` changes the limit (Rust:
`Limits::calls`): each call can use up to the memory limit, so lower it if all of
them together could use more than you have. When one runtime calls a program
loaded by another, the call also waits for a place in the loading runtime's
pool of program instances.

On Linux, a `Runtime` reserves address space, though not memory, for all of its
calls: 4 times the memory limit for each, or 16 GiB if that's more. That's about
16 TiB by default, and 125 TiB with a limit of 32 GiB, while a process on x86-64
has 128 TiB. So share one `Runtime`, and lower `calls` if you raise the limit
over 4 GiB, as in `Runtime(memory=32 << 30, calls=100)`.

A host function holds its call's places while it waits for a nested call. If
all places are held that way, the nested calls wait until they time out. To
give nested calls their own capacity, load and call their programs on a
separate `Runtime`.

`lookup` runs in the task that awaits `call_async`, on its event loop. The
program, and the functions that aren't `async def`, run on a thread of the
`executor` given, or of the loop's default one. With more calls running than
there are threads, they take turns of 10 milliseconds.

The `timeout` includes time waiting for an executor thread and time spent
suspended. A `cpu_timeout` counts the processor time of the program and its
synchronous host functions in either call mode. Async host functions on the
event loop count toward the wall-clock timeout. Timing out or
cancelling the task cancels what it awaits. A synchronous host function already
running on a thread can finish in the background. In Rust, a queued call
wakes at its deadline. A call suspended in an async host function checks the
timeout when it resumes. A program that uses an `async def` function needs
`call_async`. Calling it with `call` raises `TypeError`.

### Unions, methods and t-strings

A parameter can be a union, such as `str | int` or `list[User] | list[Order]`,
for a function that takes any of those (Rust: `Function::or`). What a program
gives has to be one of them when it's compiled, and only host functions'
parameters can be unions: elsewhere the only one is `T | None`.

A class's methods stay with the host unless `torva.method` marks them for
programs to call (Rust: `Host::method`). One works as a function does, with a
copy of the object as `self`, so what it changes there doesn't reach the
program:

```python
@dataclass
class Account:
    name: str

    @torva.method
    def balance(self, currency: str = "USD") -> Decimal:
        return bank.balance(self.name, currency)


program = runtime.load(
    """
def broke(accounts: list[Account]) -> list[str]:
    names: list[str] = []
    for account in accounts:
        if account.balance() <= 0:
            names.append(account.name)
    return names
""",
    Account,
)
```

Functions can take t-strings, as a `string.templatelib.Template` (Rust:
`torva::Template`), so the host decides what a program's HTML, SQL or the like
means:

```python
@dataclass
class Html:
    text: str


def html(template: Template) -> Html:
    out = ""
    for part in template:
        if isinstance(part, str):
            out += part
        elif isinstance(part.value, Html):
            out += part.value.text
        else:
            out += escape(format(part.value, part.format_spec))
    return Html(out)


program = runtime.load(
    """
def greet(name: str) -> Html:
    return html(t"<p>Hello, {name}</p>")
""",
    html,
)
```

The t-string can also decide the type of the function's result, as with a
query. `torva.returns` takes a function that `load` calls with each t-string a
program gives, holding its values' types instead of its values (Rust:
`Function::by_template`). It returns the result's type, or raises `ValueError`
for a `CompileError` at the t-string:

```python
TABLES = {"User": User, "Order": Order}


def row(sql: Template) -> type:
    name = sql.strings[0].split(" FROM ")[1].split()[0]
    if name not in TABLES:
        raise ValueError(f"there is no table `{name}`")
    return list[TABLES[name]]


@torva.returns(row)
def query(sql: Template) -> list[Any]:
    return database.run(sql)


program = runtime.load(
    """
def find(name: str) -> list[User]:
    return query(t"SELECT * FROM User WHERE name = {name}")
""",
    query,
    User,
    Order,
)
```

The program must write the t-string in the call itself. `load_wasm` and
`load_wat` check the types again, so a program that no longer fits the host's
tables doesn't load.

A `CompileError` has the problem's `message`, and its `line`, `column`,
`end_line` and `end_column`, which count from 1 in characters (Rust:
`CompileError::span`). They are `None` if the problem is in what `load` was
given besides the source.

A program works on copies of the host's objects, and the host gets copies back.
To know which object one was, give the class a `__torva_origin__` (Rust:
`Value::Tagged`). A copy that comes from a program, as `self`, an argument or a
result, then has the very object the host passed there, or `None` if the program
made it. Programs can't see it. The class needs an instance dictionary for a
`ClassVar` marker, or a dedicated writable slot for `__torva_origin__`.

```python
@dataclass
class Account:
    name: str
    __torva_origin__: ClassVar["Account | None"] = None

    @torva.method
    def add_error(self, message: str) -> None:
        errors[id(self.__torva_origin__)].append(message)
```

For editors, `torva.analyze` takes what `load` does and gives the type of each
expression with its place, and the fields and methods of each class (Rust:
`torva::analyze`). The program can be incomplete, so this can suggest what
follows `user.` as it's typed:

```python
analysis = torva.analyze("def f(user: User) -> None:\n    user.\n", User)
for e in analysis.expressions:
    print(e.line, e.column, e.type)  # the last is 2 5 User
```

`print` goes through WASI to the runtime's optional logger, a line at a time,
once the call ends. Past 1 MiB, the rest is dropped and a last line says so. As in a Postgres transaction, `datetime.now()`,
`date.today()` and `time.time()` stay at the call's start, or at the `now` the
host passes (`call(..., now=...)`, or `Runtime::call_at` in Rust). An explicit
`now` must be in the years 1970 through 9999 in UTC. `time.perf_counter()` and
`time.monotonic()` keep running. A program that doesn't print, make strings
with `str` or f-strings, call the host's functions, use dicts, dates or
`Decimal`, name `KeyError` or import `time` doesn't import WASI, and none gets files, network, environment or arguments.

A program converts to and from WebAssembly's binary and text formats:
`to_wasm` and `load_wasm`, `to_wat` and `load_wat`. Its functions' Python
signatures travel with it in a `torva` custom section. Pass its host functions
again with the same signatures. In Python, also pass its host dataclasses.
Any host records you pass must match the stored field names, order and types.
Use `load_wasm` and `load_wat` with trusted Torva output and `load` to compile
untrusted Python source. The WebAssembly loaders require a single unshared
linear memory and reject tables.

### Classes based on the host's

A program's class can inherit from a dataclass that the host passes, and gets its
fields and `torva.method`s. If that has `typing.dataclass_transform`, the
program's class needs no `@dataclass` (Rust: `Record::transform`):

```python
@dataclass_transform(kw_only_default=True)
@dataclass(kw_only=True)
class Record:
    id: int | None = None

    def __init_subclass__(cls) -> None:
        dataclass(kw_only=True)(cls)


class User(Record):
    name: str | None = None


program = runtime.load(
    """
class User(Record):
    name: str | None

    @staticmethod
    def before_insert(new: list[User]) -> list[User]:
        return new
""",
    Record,
    User,
)
runtime.call(program, "User.before_insert", [User(name="Ada")])
```

The host passes its own `User` too, with the same fields, so that it can give the
program users and get them back. Fields without a default in the program have the
host's. A `User` isn't accepted where a `Record` is expected.

The host calls a static method by its class's name and its own. To require one, put
a class with it in a protocol:

```python
class Triggers(Protocol):
    class User:
        @staticmethod
        def before_insert(new: list[User]) -> list[User]: ...
```

## Components

`torva.component` compiles a program to a WebAssembly
[component](https://component-model.bytecodealliance.org), which anything that
runs those can use without Torva. It has the functions that a WIT's world exports:

```python
import torva

wit = """
package shop:orders;

world tidy {
  record order { product: string, price: string, note: option<string> }
  export tidied: func(orders: list<order>) -> result<list<order>, string>;
}
"""

source = """
from dataclasses import dataclass
from decimal import Decimal

@dataclass
class Order:
    product: str
    price: Decimal
    note: str | None

@dataclass
class Result:
    ok: list[Order] | None
    err: str | None

def tidied(orders: list[Order]) -> Result:
    for order in orders:
        if order.price <= 0:
            return Result(None, "the price must be above zero")
        order.product = " ".join(order.product.split())
    return Result(orders, None)
"""

wasm = torva.component(source, wit)
```

In Rust it's `torva::component`, with `torva::Component` for the rest of what this
takes. The types match as follows. A function's name has `_` for each `-`, and one
after a name that Python reserves, as in `from_`. A class's field can also be in
`camelCase`:

| WIT | Torva |
| --- | --- |
| `s8` to `s64`, `u8` to `u64` | `int` |
| `f32`, `f64` | `float` |
| `bool` | `bool` |
| `string` | `str`, `Decimal`, `date` or `datetime`, whose text is as `isoformat()` writes it, with `+00:00` after a `datetime`, and never has an exponent for a `Decimal` |
| `enum` | `str` |
| `list<u8>` | `bytes` or `list[int]`; `bytes` where `resolve` gives the interface |
| `list<T>`, `option<T>` | `list[T]`, `T \| None` |
| `record` | a dataclass with the same fields |
| `result<T, E>`, only as a result | a dataclass with `ok: T \| None` and `err: E \| None` |
| `result<_, E>`, only as a result | `E \| None` |

A program can call what the world imports. It declares the functions of an
interface as the static methods of a protocol with its name, which no class is
based on:

```python
import torva

wit = """
package shop:orders;

interface order-log {
  record line { order: string, price: option<string> }
  insert: func(lines: list<line>) -> result<u32, string>;
}

world log {
  import order-log;
  export logged: func(order: string) -> string;
}
"""

source = """
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

@dataclass
class Line:
    order: str
    price: Decimal | None = None

class OrderLog(Protocol):
    @staticmethod
    def insert(lines: list[Line]) -> int: ...

def logged(order: str) -> str:
    try:
        return str(OrderLog.insert([Line(order)]))
    except RuntimeError as e:
        return "failed: " + str(e)
"""

wasm = torva.component(source, wit)
```

One that returns a `result<T, string>` returns the `T`, and raises a
`RuntimeError` with the string. An argument that the WIT's type can't hold raises
an `OverflowError` or `ValueError`. As with a host's functions, a parameter can be
a union. Then `imports` has the WIT's function for the types of each call, as in
`{"Database.insert(list[Line])": "order-log.insert"}`. It can also name one for a
protocol of another name, as in `{"Database.insert": "order-log.insert"}`.

The host can let programs import an interface by name instead, with nothing to
declare. `resolve` gets the module and name of each import that isn't one of
Torva's own, as the program is compiled, and returns the WIT's interface for it.
What modules there are is up to the host. The interface's functions are then
static methods, whose types come from the WIT:

```python
import torva
from decimal import Decimal

wit = """
package shop:tools;

interface text-tools {
  tidied: func(text: string) -> string;
}

interface prices {
  type decimal = string;
  with-tax: func(price: decimal) -> decimal;
}

world tools { export text-tools; }

world labels {
  import text-tools;
  import prices;
  export label: func(name: string) -> string;
}
"""


def resolve(module: str, name: str) -> str | None:
    if module != "shop.tools":
        return None
    return {"Text": "text-tools", "Prices": "prices"}.get(name)


label = torva.component(
    """
from decimal import Decimal
from shop.tools import Prices, Text

def label(name: str) -> str:
    return f"{Text.tidied(name)}: {Prices.with_tax(Decimal(2))}"
""",
    wit,
    "labels",
    types={"decimal": Decimal},
    resolve=resolve,
)
```

`types` says what the WIT's types of some names are: a `str`, `Decimal`, `date` or
`datetime`. WIT has none for these, so each is a `string` there, or a record with
only one. A `string` of any other name is a `str`.

`resolve` returns `None` for what isn't there. It can raise an `ImportError` to
give the `CompileError` its message (Rust: `Component::resolve`, and an `Err`).

For editors, `torva.analyze_component` takes what `component` does and gives the types
in the program, as `torva.analyze` does, with what it imports among the classes (Rust:
`torva::analyze_component`).

A component exports an interface as a class with its functions as static methods.
Here `exports` says which class, which is otherwise the one with the interface's
name:

```python
tools = torva.component(
    """
class Text:
    @staticmethod
    def tidied(text: str) -> str:
        return " ".join(text.split())
""",
    wit,
    "tools",
    exports={"Text": "text-tools"},
)
```

A runtime links the two, or either with a component in another language.

- Other types, and functions that a world imports without an interface, aren't
  supported.
- A component can't `print`, get the time or use t-strings.
- An error that the program doesn't catch, a number out of the WIT's range and
  text that isn't a `Decimal` or date end the call with a trap, which has no message.
- Garbage isn't collected during a call. All its memory is free again after it.
- The host that runs a component limits its time and memory.

`src/support.wasm` is the part of Torva that components include, built by
`support/build.sh` from `support` and some of `base` and `src`. Run that after changing them.

## The language

Python syntax, with every parameter and return annotated:

- Types: `int` (64-bit, raising `OverflowError` rather than wrapping),
  `float`, `bool`, `str`, `bytes`, `date`, `datetime`, `timedelta`, `Decimal`,
  `list[T]` and `dict[K, V]` with `int`, `bool`, `str`, `bytes`, `date`, `datetime`
  or `timedelta` keys, in insertion order.
- `None` and `T | None`. As in mypy, `is None` and `is not None` (or `==` and
  `!=`) narrow a variable or a record's field through `if`, `while`, `and`,
  `or`, `not` and early exits, and using a `T | None` that might be `None` as a
  `T` is a `CompileError`. If something else sets a narrowed field to `None`,
  using it raises `TypeError`. A `-> None` function needs no `return`.
- Classes, which with fields are a `@dataclass`, with
  `from dataclasses import dataclass, field`:
  typed fields, whose defaults are literals or `field(default_factory=list)`
  or `dict`, and methods. Classes can refer to themselves and each other, as
  in `next: Node | None`. A method can be a `@staticmethod`, called as
  `Node.make()`. Other decorators on methods, and special methods such as
  `__init__`, aren't supported, nor is inheritance except from
  [a class of the host's](#classes-based-on-the-hosts), from protocols and from exceptions. If the host passes a dataclass of the
  same name to `load`, their fields must match, and the two are one class; the
  host can't receive one it didn't pass.
  Programs can read and change a `field(init=False)` of the host's, and that
  value is copied back along with the other fields. One the program makes starts with
  that field's default, and without a default only the host can make one (Rust:
  `Record::unset`). Its `kw_only` fields need their names in programs too (Rust:
  `Record::keyword`). `load` refuses a dataclass whose `__init__` needs
  something that isn't a field, such as an `InitVar` without a default.
- Generic classes, as in `class Change[T]:`, whose uses name the types, as in
  `Change[Order](old, new)`. Each argument is the name of a type, such as `int`
  or a class. Generic functions, bounds and defaults aren't supported.
- `class Named(Protocol):` with `from typing import Protocol`, which can be
  generic too. A class based on some must have their methods, with the same
  types. A class with no fields needs no `@dataclass`, but then has no `==` or
  `repr`. A protocol isn't a type for variables.
- Imports, at the top level: `date`, `datetime` and `timedelta` from `datetime`;
  `Decimal`, `InvalidOperation` and `ROUND_HALF_UP` and the like from `decimal`;
  `time`, `monotonic` and `perf_counter` from `time`, or `import time`.
  Datetimes are UTC to the microsecond, with no time zones; the host's naive
  datetimes are taken as UTC.
- `datetime(year, month, day, ...)`, `datetime.now()`, their fields
  (`.year` to `.microsecond`), `.isoformat()`, `.weekday()`;
  `timedelta(days=..., hours=..., ...)`, `.days`, `.seconds`,
  `.microseconds`, `.total_seconds()`; their arithmetic, comparisons,
  `str` and `print`. Torva stores a `timedelta` as signed 64-bit microseconds.
  Construction and arithmetic raise `OverflowError` if an intermediate or
  the result exceeds that range.
- `date(year, month, day)`, `date.today()` (in UTC), `.year`, `.month`, `.day`,
  `.isoformat()`, `.weekday()` and a datetime's `.date()`; a `date` plus or
  minus a `timedelta`, and the `timedelta` between two.
- `bytes`: literals such as `b"\x00"`, `+`, `==`, `len`, `data[i]` and
  `for byte in data`, both of which give an `int`, `.hex()`, `.decode()` and
  `.join(items)`; `bytes(ints)` of a `list[int]`, `bytes.fromhex(text)` and a `str`'s
  `.encode()`. The only encoding is UTF-8. A `UnicodeDecodeError` is a `ValueError`
  here, with the same message.
- `Decimal(x)` of a `str`, `int` or `float`, with `+ - * / // %` and comparisons
  between two or with an `int`, using the 28-digit precision of Python's
  default context; `.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)`; `int`
  and `float` of one; and format specs, as in `{price:,.2f}`. NaN and infinity
  aren't supported, nor numbers of over 38 digits, and a `Decimal` can't be a
  dict key. Unlike in Python, `Decimal(x)` of a float is `Decimal(str(x))`, so
  `Decimal(0.1)` is 0.1. An overflow is an `OverflowError`. For `/` and `//`, a
  nonzero decimal divided by zero raises `ZeroDivisionError`.
- Functions can have defaults, which must be literal numbers, strings, bytes, bools,
  `None` or `Decimal("1.5")`, and calls can give arguments by keyword. The host gives arguments by
  position, and can leave those with defaults off the end. `*args`, `**kwargs`
  and keyword-only or positional-only parameters aren't supported. A top-level
  function can't be named `memory`, start with `__`, or have the name of
  something built in, such as `print`, `date` or `ValueError`.
- A function must return a value or raise at each end it can reach, unless its
  result can be `None`. `while True` without a `break` has no end.
- Statements: assignment, `x: T = ...`, `+=` and friends (on names and on
  `xs[i]` or `d[k]`), `if`/`elif`/`else`, `while`, `for x in` a list, a dict's
  keys or `range(stop)` / `range(start, stop)`, `break`, `continue`, `return`,
  `pass`, `try`/`except`/`else`/`finally`, `except ... as e` (with `str(e)`,
  `print(e)` and `raise e`), `raise`. A bare `raise` is allowed in `except`
  and `finally`. The name after `as` can't be a variable's, as Python deletes
  it after the clause.
- Expressions: literals including `[...]` and `{...}`; `+ - * / // %` with
  Python's semantics (`/` gives a float, ints widen to floats); `+` on
  strings and bytes; comparisons, with `==` and `!=` between any two values of one type
  (or one and its optional) and `is` between lists, dicts or class instances; `and`, `or`, `not`; `k in d`; indexing (negative
  list indexes count from the end); slices of a `str`, `bytes` or list, as in
  `text[1:-1]` and `xs[::2]`, but not setting one; `len`, `int`, `float`, `str`, `repr`; `.append`;
  `print`. A `str` has `.split()`, `.split(separator)` and `.join(items)`, of a
  `list[str]`, and it and `bytes` have `.startswith(prefix)`. A value's `repr` can be up to 16 MiB, which includes a list, dict or
  class instance that's printed.
- f-strings, with `!s`, `!r` and format specs: fill, alignment, sign, width, `,` or
  `_`, precision and the types `d x X b o f F e E % s`, as in `{x:,.2f}`. A
  spec can't contain `{}`, and `!a` and `{x=}` aren't supported.
- t-strings, whose type is `Template`, with no import needed. Programs can
  store, return and print them and pass them to the host's functions, but not
  look inside. A spec can't contain `{}`, and `{x=}` isn't supported.

Anything else is a `CompileError`. Errors are `ZeroDivisionError`,
`IndexError`, `KeyError`, `OverflowError`, `ValueError`, `TypeError`,
`InvalidOperation` (imported from `decimal`), `UnboundLocalError` (reading a
variable before it's assigned), `RuntimeError` (adding keys to a dict while
looping over it) and `Exception`; `except` also takes
`ArithmeticError`, `LookupError` and `NameError`. A program can define its own, as in
`class CreditError(Exception): pass`, based on any of those or on one defined before it. They
have a message, and no fields or methods. One the program
doesn't catch reaches the host as the same Python exception (Rust:
`torva::Exception`). The timeout and the memory limit can't be caught.

A statement can nest 200 levels deep, and a program can have 100 levels of
indentation. Each bracket, operator and keyword counts as a level until the next
comma, so split up a very long chain of `and` or `+`, or an f-string with
hundreds of values. A program with a very long
function (over 64 KiB of WebAssembly, around 1,600 integer additions) compiles
without Cranelift's optimizations, whose time would grow with the square of its
length.

A function can take up to 250,000 WebAssembly instructions, around 9,000 lines
of ordinary code, and a program 500,000. Over that is a `CompileError`. A call
counts the defaults that it leaves out, and a loop that makes new values counts
the variables it has to keep.

The timeout and the memory limit don't cover compiling, which can take seconds
and, for programs near those limits, gigabytes of the host's memory. So limit
the length of the source you accept, and how many programs you load at once.

## Upgrading from 0.7.1

- `bytes` is now a reserved name in Torva. Rename any function or class named
  `bytes` and update its callers.
- In Rust, add `Type::Bytes` and `Value::Bytes(Vec<u8>)` to exhaustive matches
  on `torva::Type` and `torva::Value`, respectively.

## Development

```sh
cargo test                # Rust tests
uv sync                   # builds the package and installs it into .venv
uv run pytest             # Python tests
```

[Releasing](https://github.com/travispaxton/torva/blob/main/docs/releasing.md)
describes how a version goes out to GitHub and PyPI.

## License

[MIT](https://github.com/travispaxton/torva/blob/main/LICENSE)
