import asyncio
import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Literal, NotRequired, Protocol, Required, TypedDict, overload

type Namespace = Mapping[str, Callable[..., object] | Library | Namespace]
"""Functions by name, Torva's libraries, and namespaces nested in it."""
type Value = int | float | bool | str | None | list[Value] | dict[Value, Value] | Record

class Library:
    """One of Torva's libraries, which a host binds to a namespace with
    `bind`: `torva.task`, `torva.log` or `torva.math`."""

task: Library
"""`start(function, ...args)` runs a function in a new task."""
log: Library
"""`debug`, `info`, `warning` and `error` hand a value to the VM's logger."""
math: Library
"""`abs`, `min`, `max`, `round`, `floor`, `ceil`, `trunc`, `is_nan`,
`is_finite`, and the constants `inf`, `pi` and `e`."""

class CompileError(Exception):
    """Raised for source code that does not compile."""

    line: int | None
    """The line it names, if any."""
    start: int | None
    """Where the source it's about starts and ends, in characters, if it's
    about one place."""
    end: int | None

class LimitExceeded(RuntimeError):
    """Raised when a run exceeds one of the limits its VM was created with."""

class Deadlock(RuntimeError):
    """Raised when every task of a run waits for a task slot, directly or by
    waiting on a task that does, so none can ever free one."""

class Record(dict[str, Value]):
    """A Torva record: its fields as a dict, and the record's name. Records
    come back from Torva as `Record`s; a plain dict also passes where a record
    is expected.

    A subclass declares a record type the host gives programs, which use it
    without declaring it: the class name is the record's name and its
    annotations are its fields, in order. `compile` and `Module.check` find
    the subclasses that `host` and `exports` annotations name, and records of
    those types come back as instances of them:

        class Point(torva.Record):
            x: float
            y: float

        Point(x=1.0, y=2.0)"""

    name: str
    @overload
    def __init__(
        self, name: str, fields: Mapping[str, Value] = ..., /, **more: Value
    ) -> None: ...
    @overload
    def __init__(self, fields: Mapping[str, Value] = ..., /, **more: Value) -> None: ...

class Arg:
    """An argument of a host call, as `compile` gives it to a `checks` function."""

    @property
    def type(self) -> str:
        """Its type in the source, like `"str"` or `"list[any]"`."""
    @property
    def value(self) -> Value:
        """Its value if it's a literal, otherwise None."""
    @property
    def literal(self) -> bool:
        """Whether it's a literal: a string, number, bool or nil."""
    @property
    def items(self) -> list[Arg] | None:
        """Its items if it's a list literal, otherwise None."""
    @property
    def entries(self) -> list[tuple[Arg, Arg]] | None:
        """Its keys and values if it's a map literal, otherwise None."""

class Module:
    """A compiled and verified module, ready to run."""

    @staticmethod
    def from_text(text: str) -> Module:
        """Reads a module in the text format; raises ValueError if invalid."""
    @staticmethod
    def from_bytes(data: bytes) -> Module:
        """Reads a module in the binary format; raises ValueError if invalid."""
    @property
    def functions(self) -> list[str]:
        """The names of the functions the module defines."""
    @property
    def host_records(self) -> list[str]:
        """The names of the records the module took from the host."""
    def check(
        self,
        exports: Mapping[str, Callable[..., object]],
        records: Iterable[type[Record]] | None = None,
        resolve: Callable[[str], type[Record] | None] | None = None,
    ) -> None:
        """Raises ValueError unless the module defines each function in
        `exports`, with the signature its Python function's annotations give,
        and each `Record` subclass those annotations name or `records` lists,
        with the same fields; for a module loaded with `from_bytes` or
        `from_text`. With `resolve`, each record the module took from the host
        must still be one `resolve` returns a class for, with the same fields.
        Records then come back from the module as those classes."""
    def to_text(self) -> str: ...
    def to_bytes(self) -> bytes: ...

class VirtualMachine:
    def __init__(
        self,
        workers: int | None = None,
        bind: Mapping[str, Namespace | Library] | None = None,
        *,
        fuel: int | None = None,
        fuel_mode: Literal["instructions", "control_flow"] = "instructions",
        time: float | None = None,
        memory: int | None = None,
        tasks: int | None = None,
        cores: int | None = None,
        host_time: float | None = None,
        host_times: Mapping[str, float] | None = None,
        logger: logging.Logger | None = None,
        trace: bool = False,
    ) -> None:
        """Runs modules, any number of them at once. `bind` maps namespaces to
        what modules may import from them: a dict of Python functions by name,
        `{"host": {"log": log}}`, which `from host import log` imports, or one
        of Torva's libraries, `{"task": torva.task}`, which `import task` or
        `from task import start` imports. Dicts nest namespaces:
        `{"std": {"math": torva.math}}` is imported with `import std.math`.
        A module that imports anything the
        VM doesn't bind fails to load. Host function names elsewhere, as in
        `host_times`, are full: `"host.log"`.
        `async def` functions run on the event loop of the `run` call that led
        to them; plain functions run in that loop's default thread pool. Both
        run in a copy of the `contextvars` the `run` call was made in, so a
        host can tell its functions who a run is for.

        The limits apply to each `run` call together with the tasks it starts;
        exceeding one raises `LimitExceeded`, which the program cannot catch:
        `fuel` (units of guest and host work), `time` (seconds), `memory`
        (bytes of registers in use and of strings, lists, maps and records
        held), `tasks` (running at once; `task.start` waits for a free slot)
        and `cores` (fibers running at once). `host_time` is how many seconds a
        host function may take to reply, and `host_times` sets it per function;
        past it, the program gets a `HostError`.

        When `fuel` is set, `fuel_mode="instructions"` prepays instruction
        counts at block entry. `fuel_mode="control_flow"` charges one unit
        for a taken jump, guest call, task start, host call, or exception
        caught while executing an instruction. Host charges use the same
        balance in either mode.

        `logger` gets what programs log, as `str()` shows it, at the level
        they log it:
        `log.debug`, `log.info`, `log.warning` and `log.error` from the
        `torva.log` library. Without a logger, logging does nothing.

        With `trace`, `logger` also gets every instruction the VM runs, at
        DEBUG level, as `[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`: the
        fiber (a task, or a `run` call), the function, the instruction's
        number, the instruction, and the values of the registers it reads.
        Tracing slows the VM down; without it, it costs nothing."""
    def run(self, module: Module, function: str, *args: Value) -> asyncio.Future[Value]:
        """Runs `module`'s `function` in a new fiber; the future resolves to
        its result. Raises ValueError if the module imports anything the VM
        doesn't bind.

        Results that are error kinds (such as a caught `DivisionByZero`) come
        back as their name."""
    @overload
    def function(self, module: Module, name: str) -> Function: ...
    @overload
    def function[**P, R](
        self, module: Module, name: str, signature: Callable[P, R]
    ) -> Function[P, R]:
        """`module`'s function `name`, to call like a Python function:
        `await vm.function(module, "add")(2, 3)` is
        `await vm.run(module, "add", 2, 3)`, with the module loaded once.
        Raises ValueError if the module has no such function, or imports
        anything the VM doesn't bind.

        `signature` is a Python function, usually a stub, whose annotations
        the program's function must match (raising ValueError if it does
        not), and that gives the returned function its type."""
    def interrupt(self) -> None:
        """Raises `Interrupted` in fibers started by `run` and `Cancelled` in
        their tasks, at each one's next jump, call or wait."""

class Function[**P = ..., R = Value]:
    """A function of a VM's program. Calling it runs it in a new fiber, like
    `VirtualMachine.run`."""

    name: str
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> asyncio.Future[R]: ...

class Member(TypedDict):
    name: str
    detail: str
    """A field's type, a method's or function's signature, `pop() -> int`, or
    what a library is."""
    kind: str
    """"field", "method", "function", "constant", or in an import, "module"; from a
    string language, what it says."""

class Completion(TypedDict):
    of: str
    """The type of the value before the dot, or the library's path:
    `std.log`; in an import, `libraries`, or the namespace imported from."""
    members: list[Member]

class Suggestion(TypedDict, total=False):
    name: Required[str]
    detail: str
    kind: str
    """What it is, for an editor's icon: `keyword`, `field` or `type`, say.
    "text" if left out."""

class CompletesStrings(Protocol):
    def complete(
        self,
        text: str,
        offset: int,
        record: str | None,
        index: int,
        named: Mapping[str, str | None],
    ) -> Iterable[Suggestion] | None:
        """What can go `offset` characters into `text`."""

class HighlightsStrings(Protocol):
    def highlight(
        self, text: str, record: str | None, index: int, named: Mapping[str, str | None]
    ) -> Iterable[tuple[int, int, str] | tuple[int, int, str, str]] | None:
        """The parts of `text` to color: (start, end, kind), counting
        characters into it, or (start, end, kind, hover) with what an
        editor shows hovering over it."""

type StringLanguage = CompletesStrings | HighlightsStrings
"""A language for the strings passed to a host function, like the query
in `query[Account]("SELECT name FROM Account")`, for editors. Give an
object with either or both methods; `text` is what's between the
string's quotes, as written, `record` the record a generic call names,
`index` which argument the string is, from 0, after the record, and
`named` the arguments the call gives by name, in order, each with its
value's type, or None if it has none: `{"id": "int"}` for
`query[Account]("... = :id", id: 1)`."""

def complete(
    source: str,
    offset: int,
    bind: Mapping[str, Namespace | Library] | None = None,
    exports: Mapping[str, Callable[..., object]] | None = None,
    records: Iterable[type[Record]] | None = None,
    resolve: Callable[[str], type[Record] | None] | None = None,
    strings: Mapping[str, StringLanguage] | None = None,
    modules: Callable[[str], str | None] | Mapping[str, str] | None = None,
) -> Completion | None:
    """What can follow the `.` before `offset`, a count of characters into
    `source`, for an editor: after `account.` or `account.na`, the fields of
    account's record; after a list, map or task, its methods; after `log.`,
    `math.` or `task.`, the library's functions; in an import, the libraries
    after `from`, and after `import` or a comma, what the library has that
    isn't imported yet; in a string passed to host function `f`, what
    `strings[f].complete` says. The source may be mid-edit: what doesn't
    parse or compile is skipped. None if there's no `.` there, or the value
    before it can't be typed. `bind`, `exports`, `records`, `resolve` and
    `modules` are as for `compile`. With `modules` a mapping, an import's
    path completes to its paths: after `from` and each `.`, their next
    names; and after `from sales.pricing import`, what the module defines,
    and the modules in it."""

class Highlight(TypedDict):
    start: int
    """Where it starts and ends in the source, counting characters."""
    end: int
    kind: str
    hover: NotRequired[str]
    """What hovering over it shows, if the language says."""

class Problem(TypedDict):
    line: int | None
    message: str
    """The error, without its `line N: `."""
    start: int | None
    """Where the source it's about starts and ends, in characters, if it's
    about one place."""
    end: int | None

class Typed(TypedDict):
    start: int
    """Where the expression starts and ends, in characters."""
    end: int
    type: str

class Described(TypedDict):
    start: int
    """Where the name starts and ends, in characters."""
    end: int
    hover: str | None
    """Its definition, as source: `record Point { x: int, y: int }` or
    `fn length(p: Point) -> float`. None for a variable, whose type is in
    `types`."""
    definition: Definition | None
    """For a record, function, record field or variable the source defines,
    where its name is in its definition, for go-to-definition: a variable's
    is where its function first binds it. For a function or record from a
    module, where it is in the module's source; for a module imported
    whole, its start."""

class Definition(TypedDict):
    start: int
    """Where it starts and ends, in characters."""
    end: int
    module: str | None
    """The module whose source it's in, by its path; None for the source
    analyzed."""

class Analysis(TypedDict):
    errors: list[Problem]
    """By line. A use of something that had an error adds no error of its own."""
    types: list[Typed]
    """By where they start; an expression comes before those inside it."""
    highlights: list[Highlight]
    """Where to color the strings passed to functions `strings` has
    languages for, as their `highlight` says, in order."""
    hovers: list[Described]
    """What the names of records, functions, fields and variables are, in
    order."""
    modules: dict[str, str]
    """The source of each module a hover's definition is in, by its path."""

def analyze(
    source: str,
    bind: Mapping[str, Namespace | Library] | None = None,
    exports: Mapping[str, Callable[..., object]] | None = None,
    records: Iterable[type[Record]] | None = None,
    resolve: Callable[[str], type[Record] | None] | None = None,
    checks: Mapping[str, Callable[..., object]] | None = None,
    strings: Mapping[str, StringLanguage] | None = None,
    modules: Callable[[str], str | None] | Mapping[str, str] | None = None,
) -> Analysis:
    """Everything wrong with `source`, which may be mid-edit, for an editor:
    what doesn't lex, parse or compile, going on past each error, and the
    type of each expression that compiles. `checks` run on the host calls in
    the functions that compile; their errors are about the whole call.
    `strings` gives the languages of strings passed to host functions, which
    say where to color them. `bind`, `exports`, `records`, `resolve`,
    `checks` and `modules` are as for `compile`. With `modules`, only the
    program's own functions are analyzed: an import that can't be loaded is
    an error where it's imported, and what comes from modules is named by
    path, `sales.pricing.Quote`."""

def charge(fuel: int) -> None:
    """Spends `fuel` of the run's fuel limit on the work of the host function
    calling it, as it goes: at once, or bit by bit in a long-running one.
    Raises `LimitExceeded` if the run can't afford it, which fails the run
    whatever the function returns, or if the run has already failed, so the
    function can stop. With no fuel limit, the charge has no cost. Raises
    `RuntimeError` outside a host function a program called."""

def format(source: str) -> str:
    """`source` in the standard layout: four-space indents, one space around
    operators and after commas, `{ x: 1 }` and `f(x)`, at most one blank
    line, and one between top-level functions and records. Line breaks end
    statements, so it keeps the source's and adds none inside them. Raises
    CompileError if `source` doesn't lex or parse."""

def optional[F: Callable[..., object]](function: F) -> F:
    """`function`, for `exports`, marked as a function the program may leave
    out; if the program defines it, it must still have the signature
    `function`'s annotations give. `function` itself stays required."""

def compile(
    source: str,
    bind: Mapping[str, Namespace | Library] | None = None,
    exports: Mapping[str, Callable[..., object]] | None = None,
    records: Iterable[type[Record]] | None = None,
    resolve: Callable[[str], type[Record] | None] | None = None,
    checks: Mapping[str, Callable[..., object]] | None = None,
    modules: Callable[[str], str | None] | Mapping[str, str] | None = None,
) -> Module:
    """Compiles Torva source; raises CompileError if it does not compile.
    `bind` maps namespaces to what the host binds there, as for
    `VirtualMachine`: dicts of Python functions, whose annotations give their
    types, and Torva's libraries. `{"db": {"query": query}}` binds `db.query`,
    imported with `from db import query`, without a signature: the
    annotations are its signature. A function's parameters' defaults (None, a bool, int, float or str, []
    or {}) are defaults in Torva too: calls may leave those arguments out.
    `exports` maps the names of functions the program must define to
    Python functions whose annotations give the signatures they must have.
    The `Record` subclasses those annotations name, and any in `records`, are
    records the program uses without declaring them.

    `resolve` is asked about each other record the source uses without
    declaring (a capitalized name used as a type or record literal), and
    returns its `Record` subclass, or None to leave it unknown.

    A generic host function, `def query[T: Record](record: type[T], sql: str)
    -> list[T]`, is called with a record: `query[User]("...")` returns
    `list[User]`, and the Python function gets the `User` class. For a
    record the source declares, it gets a `Record` subclass Torva makes,
    whose annotations are the record's fields.

    An annotation `T | None` (or `Optional[T]`) is Torva's optional `T?`.

    Torva source has no `any` type; `typing.Any` leaves a host type open.
    A host function's parameter annotated `Any` takes a value of any type,
    and a list or map literal with mixed values, like `[name, 1]`, can be
    passed to a `list[Any]` or `dict[K, Any]`. A value the host gives as
    `Any` can only be passed on: to `str`, to `log`, or to another `Any`.

    `checks` maps host functions' full names, `"db.query"`, to functions
    called once for each call
    of that host function in the source, in source order. Each gets the
    record class first if the host function is generic, then an `Arg` for
    each of the call's arguments: its type, its value if it's a literal, its
    items if it's a list literal, or its entries if it's a map literal. An
    exception it raises fails the compile with a CompileError naming the
    call's line.

    A host function with `**params` takes named arguments past its
    parameters, which its check gets as keyword arguments, `Arg`s, and the
    function gets as keyword arguments when it runs. It must have a check,
    and only a host function may have `**`.

    `modules` gives the source of each module the program imports, by its
    dotted path, or None if there's no such module, as a function of the
    path or a mapping of paths to sources: `from sales.pricing
    import discount` asks for "sales.pricing" (and "sales.pricing.discount",
    in case that's a module), and `from sales import pricing`, a module,
    lets the program call `pricing.discount(x)`. Modules import records by
    name too, and import each other, but not in a cycle. What the host binds
    comes first: `modules` is never asked about a namespace whose first name
    the host binds anything under. Each module compiles on its own, its errors naming
    its path, then into the program, which is one ordinary module. What
    `modules` raises is raised from `compile`."""
