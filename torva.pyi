import asyncio
import logging
from collections.abc import Callable, Iterable, Mapping
from typing import overload

type Value = int | float | bool | str | None | list[Value] | dict[Value, Value] | Record

class CompileError(Exception):
    """Raised for source code that does not compile."""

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
        functions: Mapping[str, Callable[..., object]] | None = None,
        *,
        fuel: int | None = None,
        time: float | None = None,
        memory: int | None = None,
        tasks: int | None = None,
        cores: int | None = None,
        host_time: float | None = None,
        host_times: Mapping[str, float] | None = None,
        logger: logging.Logger | None = None,
        trace: bool = False,
    ) -> None:
        """Runs modules, any number of them at once. `functions` provides the
        Python functions they may import, by name.
        `async def` functions run on the event loop of the `run` call that led
        to them; plain functions run in that loop's default thread pool.

        The limits apply to each `run` call together with the tasks it starts;
        exceeding one raises `LimitExceeded`, which the program cannot catch:
        `fuel` (jumps and calls), `time` (seconds), `memory` (bytes of
        registers in use plus strings created), `tasks` (running at once; `task.start` waits for a free slot) and
        `cores` (fibers running at once). `host_time` is how many seconds a
        host function may take to reply, and `host_times` sets it per function;
        past it, the program gets a `HostError`.

        `logger` gets what programs log, as `str()` shows it, at the level
        they log it:
        `log.debug`, `log.info`, `log.warning` and `log.error` after `from
        torva import log`. Without a logger, logging does nothing.

        With `trace`, `logger` also gets every instruction the VM runs, at
        DEBUG level, as `[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`: the
        fiber (a task, or a `run` call), the function, the instruction's
        number, the instruction, and the values of the registers it reads.
        Tracing slows the VM down; without it, it costs nothing."""
    def run(self, module: Module, function: str, *args: Value) -> asyncio.Future[Value]:
        """Runs `module`'s `function` in a new fiber; the future resolves to
        its result. Raises ValueError if the module imports a function the VM
        wasn't given.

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
        Raises ValueError if the module has no such function, or imports a
        function the VM wasn't given.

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

def compile(
    source: str,
    host: Mapping[str, Callable[..., object]] | None = None,
    exports: Mapping[str, Callable[..., object]] | None = None,
    records: Iterable[type[Record]] | None = None,
    resolve: Callable[[str], type[Record] | None] | None = None,
    checks: Mapping[str, Callable[..., object]] | None = None,
) -> Module:
    """Compiles Torva source; raises CompileError if it does not compile.
    `host` maps the names of host functions to Python functions whose
    annotations give their types; a signature written in the source must
    agree. Their parameters' defaults (None, a bool, int, float or str, []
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
    `list[User]`, and the Python function gets the `User` class.

    A host function's parameter annotated `typing.Any` (or `list[Any]`) takes
    a value of any type; a list literal like `[name, 1]` can be passed to a
    `list[Any]`.

    `checks` maps host function names to functions called once for each call
    of that host function in the source, in source order. Each gets the
    record class first if the host function is generic, then an `Arg` for
    each of the call's arguments: its type, its value if it's a literal, its
    items if it's a list literal, or its entries if it's a map literal. An
    exception it raises fails the compile with a CompileError naming the
    call's line."""
