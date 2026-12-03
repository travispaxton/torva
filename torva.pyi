import asyncio
import logging
from collections.abc import Callable, Mapping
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
    is expected."""

    name: str
    def __init__(self, name: str, fields: Mapping[str, Value] = ..., /, **more: Value) -> None: ...

class Module:
    """A compiled and verified module, ready to run."""

    @staticmethod
    def from_text(text: str) -> Module:
        """Reads a module in the text format; raises ValueError if invalid."""
    @staticmethod
    def from_bytes(data: bytes) -> Module:
        """Reads a module in the binary format; raises ValueError if invalid."""
    def check(self, exports: Mapping[str, Callable[..., object]]) -> None:
        """Raises ValueError unless the module defines each function in
        `exports`, with the signature its Python function's annotations give;
        for a module loaded with `from_bytes` or `from_text`."""
    def to_text(self) -> str: ...
    def to_bytes(self) -> bytes: ...

class VirtualMachine:
    def __init__(
        self,
        module: Module,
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
    ) -> None:
        """Runs `module`. `functions` provides the Python functions it imports,
        by name.
        `async def` functions run on the event loop of the `run` call that led
        to them; plain functions run in that loop's default thread pool.

        The limits apply to each `run` call together with the tasks it starts;
        exceeding one raises `LimitExceeded`, which the program cannot catch:
        `fuel` (jumps and calls), `time` (seconds), `memory` (bytes of
        registers in use plus strings created), `tasks` (running at once; `task.start` waits for a free slot) and
        `cores` (fibers running at once). `host_time` is how many seconds a
        host function may take to reply, and `host_times` sets it per function;
        past it, the program gets a `HostError`.

        `logger` gets every instruction the VM runs, at DEBUG level, as
        `[task 2] add 0: add_int r2 r0 r1 ; r0=2 r1=3`: the fiber (a task, or
        a `run` call), the function, the instruction's number, the
        instruction, and the values of the registers it reads. Tracing slows the VM down; without a logger it costs
        nothing."""
    def run(self, function: str, *args: Value) -> asyncio.Future[Value]:
        """Runs `function` in a new fiber; the future resolves to its result.

        Results that are error kinds (such as a caught `DivisionByZero`) come
        back as their name."""
    @overload
    def function(self, name: str) -> Function: ...
    @overload
    def function[**P, R](self, name: str, signature: Callable[P, R]) -> Function[P, R]:
        """The program's function `name`, to call like a Python function:
        `await vm.function("add")(2, 3)` is `await vm.run("add", 2, 3)`.
        Raises ValueError if the program has no such function.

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
) -> Module:
    """Compiles Torva source; raises CompileError if it does not compile.
    `host` maps the names of host functions to Python functions whose
    annotations give their types; a signature written in the source must
    agree. `exports` maps the names of functions the program must define to
    Python functions whose annotations give the signatures they must have."""
