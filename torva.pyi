import logging
from collections.abc import Callable, Coroutine, Mapping
from concurrent.futures import Executor
from datetime import date, datetime, timedelta
from decimal import Decimal
from string.templatelib import Template
from typing import Any

from _typeshed import DataclassInstance

type _Scalar = (
    int
    | float
    | str
    | bytes
    | date
    | datetime
    | Decimal
    | timedelta
    | DataclassInstance
    | None
)
type _Argument = _Scalar | list[Any] | dict[Any, Any]
type _Value = _Scalar | Template | list[_Value] | dict[_Value, _Value]

class CompileError(Exception):
    """The source is outside the supported subset of Python, or mistyped.

    `message` says how, and the rest say where: from a character to just past
    the last, with lines and columns counted from 1. They are None if the
    problem is in what `load` was given besides the source."""

    message: str
    line: int | None
    column: int | None
    end_line: int | None
    end_column: int | None

def method[F: Callable[..., object]](function: F) -> F:
    """Decorates a dataclass's method that programs can call. Its parameters,
    apart from `self`, and its result need annotations. Like a function given to
    `Runtime.load`, it runs outside the sandbox, with `self` a copy of the
    program's object: what it changes there doesn't reach the program.

    To know which object it's a copy of, give the class a `__torva_origin__`:

        __torva_origin__: ClassVar["Account | None"] = None

    Whatever a program gives the host, as `self`, an argument or a result, then
    has there the very object that the host gave the program, or None if the
    program made it. The class needs an instance dictionary for the `ClassVar`
    marker, or a dedicated writable slot for `__torva_origin__`."""

def returns[F: Callable[..., object]](
    resolve: Callable[[Template], object],
) -> Callable[[F], F]:
    """Decorates a function for `Runtime.load` whose result's type depends on
    the t-string it's called with, as an SQL query's does. It needs one
    Template parameter, and a program must write the t-string in the call.

    `load` calls `resolve`, perhaps more than once, with each such t-string,
    whose values are their types, such as `int` or `str | None`. It returns the
    result's type, such as `list[User]`, whose dataclasses `load` must be given
    too. A ValueError it raises is a CompileError at the t-string; any other
    error comes out of `load` as it is."""

class Expression:
    """Part of a program that has a type, with its place as in `CompileError`.
    Where a function is named, `type` is its signature, as in
    `(x: int) -> str`."""

    line: int
    column: int
    end_line: int
    end_column: int
    type: str

class Class:
    """A class a program can use. Its fields' types and its methods' signatures
    are by name."""

    name: str
    fields: dict[str, str]
    methods: dict[str, str]
    static_methods: dict[str, str]

class Analysis:
    expressions: list[Expression]
    """In the order they start, a longer one before those within it."""
    classes: list[Class]
    """Those given to `analyze`, with those they use, then the program's, and then
    what `analyze_component` finds that it imports."""

def analyze(source: str, *types: type | Callable[..., object]) -> Analysis:
    """Finds the types in a program, for an editor to show. `types` are as for
    `Runtime.load`.

    The program can be incomplete or wrong, as it is while it's being typed:
    what that leaves unknown isn't included. `Runtime.load` says what's
    wrong."""

class Program:
    """A compiled program, ready to call any number of times."""

    def to_wasm(self) -> bytes:
        """The WebAssembly binary, which Runtime.load_wasm loads."""
    def to_wat(self) -> str:
        """The WebAssembly text, which Runtime.load_wat loads."""

class Runtime:
    """Compiles programs and calls their functions, each call in a fresh
    sandbox that fails with RuntimeError once it passes `timeout` seconds or
    `memory` bytes (5 seconds and 256 MiB by default). `memory` can be at most
    32 GiB, and programs loaded with over 4 GiB run slower.

    `cpu_timeout` limits processor time spent running the program and its
    synchronous host functions. To run more calls than there are cores, use
    that with a longer `timeout`.

    At most `calls` calls run or are suspended at once (1,000 by default). More
    wait their turn, which their `timeout` includes. Cross-runtime calls also
    wait for a place in the loading runtime's instance pool. To give nested
    calls their own capacity, load and call their programs on a separate
    runtime.

    Each line a call prints goes to `logger.info` when the call ends, even if
    it failed. Past 1 MiB, the rest is dropped and a last line says so. Without a
    logger, all printed output is dropped."""

    def __init__(
        self,
        *,
        timeout: float | None = None,
        cpu_timeout: float | None = None,
        memory: int | None = None,
        calls: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None: ...
    def load(self, source: str, *types: type | Callable[..., object]) -> Program:
        """Compiles source to native code; raises CompileError.

        Each dataclass in `types`, and any its fields use, is a class the
        program can use by name, with its defaults except those from a
        `default_factory` other than `list` or `dict`. It can call those of
        their methods that have `torva.method`.
        When a record crosses back into Python, Torva copies its fields
        directly into a dataclass instance.

        The program's own classes can be based on one of those, and get its
        fields and methods. They need no `@dataclass` if it has
        `typing.dataclass_transform`.

        Each exception in `types` is one the program can raise, catch and base
        its own on. It has to be one that can be made with only a message. If the
        program doesn't catch one of its own, the call raises an exception with that
        name, based on what the program's is.

        Each function in `types` is one the program can call by name. Its
        parameters and result need annotations, and a parameter's can be a
        union, such as `list[User] | list[Order]`. It runs outside the sandbox.
        A synchronous function already running can finish after the deadline.
        It can be `async def` if the program is run with `call_async`, and the
        program calls it without `await`. The program can catch supported
        errors such as ValueError, and exceptions in `types`. Any uncaught error reaches the caller as it is.

        Raises TypeError unless the program defines each protocol's public
        methods with exactly their annotated types, omitting `self` or `cls`
        where applicable. A class in a protocol has the static methods that
        the program's class of that name must."""
    def load_wasm(self, wasm: bytes, *types: type | Callable[..., object]) -> Program:
        """Loads trusted output from Program.to_wasm. Raises ValueError, or
        TypeError for an unsatisfied protocol or a missing or changed dataclass
        or function."""
    def load_wat(self, wat: str, *types: type | Callable[..., object]) -> Program:
        """Loads trusted output from Program.to_wat. Raises ValueError, or
        TypeError for an unsatisfied protocol or a missing or changed dataclass
        or function."""
    def call(
        self, program: Program, name: str, *args: _Argument, now: datetime | None = None
    ) -> _Value:
        """Calls a top-level `def`, or a static method as `Class.method`,
        without holding the GIL. Arguments with defaults can be left off the
        end.

        `datetime.now()`, `date.today()` and `time.time()` stay at `now` for the
        whole call, by default the time it was made. An explicit `now` must be
        in the years 1970 through 9999 in UTC. A naive datetime passed in is
        taken as UTC, and datetimes returned are aware."""
    def call_async(
        self,
        program: Program,
        name: str,
        *args: _Argument,
        now: datetime | None = None,
        executor: Executor | None = None,
    ) -> Coroutine[Any, Any, _Value]:
        """`call`, for asyncio. The program is suspended, and takes no thread,
        while it waits for an `async def` function. That runs in the task which
        awaits this.

        The program, and functions that aren't `async def`, run on threads of
        `executor`, by default the event loop's, with the caller's context
        variables. With more calls running than threads, they take turns.

        `timeout` includes time waiting for an executor thread and time spent
        suspended. A synchronous host function already running may finish after
        the call times out or is cancelled."""

def component(
    source: str,
    wit: str,
    world: str | None = None,
    *,
    imports: Mapping[str, str] | None = None,
    exports: Mapping[str, str] | None = None,
    types: Mapping[str, type] | None = None,
    resolve: Callable[[str, str], str | None] | None = None,
) -> bytes:
    """Compiles a program to a WebAssembly component, for anything that runs those.

    It has the functions that `world` in the text `wit` exports, or the only world
    there if that's None, with `-` in their names as `_`. They, and the classes
    they use, need the WIT's types: a record is a dataclass with its fields, an
    enum a str, `option<T>` a `T | None`, and a string a str, Decimal, date or
    datetime, which is in UTC. `result<T, E>` is a dataclass with `ok: T | None` and
    `err: E | None`, and `result<_, E>` is `E | None`.

    An interface that the world exports is a class of the interface's name, with its
    functions as static methods. `exports` can name other classes, as in
    `{"Text": "text-tools"}`.

    `types` says what the WIT's types with some names are, as in
    `{"decimal": Decimal}`: a str, Decimal, date or datetime. In the WIT, each is a
    string or a record with only one.

    `resolve` gets the module and name of each import that isn't one of Torva's own,
    such as `("shop.tools", "Text")`, and returns the name of the interface that
    it is, whose functions are then its static methods, or None if there's none. An
    ImportError it raises becomes a CompileError with that message.

    The static methods of a protocol that no class is based on are functions that
    the world imports, from its interface with the protocol's name. `imports` can
    name others, as in `{"Database.insert": "orders.insert"}`, or with the types
    of a call, `{"Database.insert(list[Order])": "orders.insert"}`, for a function
    with a parameter that's a union. One that returns a `result<T, string>` in the
    WIT returns `T`, and raises a RuntimeError with the string.

    A program that doesn't fit is a CompileError, and a WIT that's wrong a
    ValueError. A component can't print or use the time."""

def analyze_component(
    source: str,
    wit: str,
    world: str | None = None,
    *,
    imports: Mapping[str, str] | None = None,
    exports: Mapping[str, str] | None = None,
    types: Mapping[str, type] | None = None,
    resolve: Callable[[str, str], str | None] | None = None,
) -> Analysis:
    """Finds the types in a program for a component, as `analyze` does in others. It
    takes what `component` does, and the classes include what the program imports, with
    its functions as static methods.

    The program can be incomplete or wrong, and whether it fits the WIT isn't checked,
    so `imports` and `exports` make no difference: `component` says what's wrong. Only a
    WIT that's wrong is a ValueError."""
