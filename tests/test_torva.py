import asyncio
import logging
import os
import re
import time

import pytest

import torva

# Torva's libraries, bound under std, where the tests import them from, and
# task, where the examples do.
STD = {
    "std": {"task": torva.task, "log": torva.log, "math": torva.math},
    "task": torva.task,
}

PROGRAM = r"""
(version 3)
(library std.task task)
; count(n): loops n times, returns n
(func count (params int) (returns int) (registers 4)
  (load_int r1 0)
  (load_int r2 1)
  (label loop)
  (lt r3 r1 r0)
  (jump_unless r3 done)
  (add r1 r1 r2)
  (jump loop)
  (label done)
  (ret r1))

(func double (params int) (returns int) (registers 2)
  (add r1 r0 r0)
  (ret r1))

; pair(n): doubles n in two tasks and adds the results
(func pair (params int) (returns int) (registers 4)
  (async r1 double r0 1)
  (async r2 double r0 1)
  (await r1 r1)
  (await r2 r2)
  (add r3 r1 r2)
  (ret r3))

(func fails (params) (returns any) (registers 1)
  (async r0 bad r0 0)
  (await r0 r0)
  (ret r0))

; safe_div(a, b): a / b, or the error kind if that throws
(func safe_div (params int int) (returns any) (registers 3)
  (label start)
  (div r2 r0 r1)
  (label end)
  (ret r2)
  (label caught)
  (ret r2)
  (handler start end caught r2))

; greeting(name): "hello, <name> 🌍" and its length
(func greeting (params any) (returns any) (registers 3)
  (load_string r1 "hello, ")
  (add r1 r1 r0)
  (load_string r2 " \u{1f30d}")
  (add r1 r1 r2)
  (ret r1))

(func half (params any) (returns any) (registers 2)
  (load_float r1 0.5)
  (mul r1 r0 r1)
  (ret r1))

(func boom (params) (returns nil) (registers 1)
  (load_error r0 Overflow)
  (throw r0))

(func twice (params int) (returns int) (registers 2)
  (async r1 double r0 1)
  (await r0 r1)
  (await r0 r1)
  (ret r0))

(func scale (params float) (returns float) (registers 2)
  (load_float r1 2.0)
  (mul_float r1 r0 r1)
  (ret r1))

(func bad (params) (returns any) (registers 1)
  (add r0 r0 r0)
  (ret r0))

(func div (params any any) (returns any) (registers 3)
  (div r2 r0 r1)
  (ret r2))

(func rem (params any any) (returns any) (registers 3)
  (rem r2 r0 r1)
  (ret r2))
"""


def load(program: str | bytes | torva.Module) -> torva.Module:
    """A module from the text format (str), the binary format (bytes), or as is."""
    if isinstance(program, str):
        return torva.Module.from_text(program)
    if isinstance(program, bytes):
        return torva.Module.from_bytes(program)
    return program


def run(
    program: str | bytes | torva.Module,
    function: str,
    *args: "torva.Value",
    workers: int | None = None,
) -> object:
    async def main() -> object:
        vm = torva.VirtualMachine(workers=workers, bind=STD)
        return await vm.run(load(program), function, *args)

    return asyncio.run(main())


def test_loop() -> None:
    assert run(PROGRAM, "count", 1000) == 1000


def test_function() -> None:
    async def main() -> "list[torva.Value]":
        vm = torva.VirtualMachine(bind=STD)
        count = vm.function(load(PROGRAM), "count")
        assert count.name == "count" and repr(count) == "<torva function count>"
        with pytest.raises(ValueError, match="no function nope"):
            vm.function(load(PROGRAM), "nope")
        return [await count(10), await count(20)]

    assert asyncio.run(main()) == [10, 20]


def test_fuel_mode() -> None:
    async def main() -> None:
        module = load(PROGRAM)
        vm = torva.VirtualMachine(workers=1, fuel=3, fuel_mode="control_flow", bind=STD)
        count = vm.function(module, "count")
        assert await count(2) == 2
        with pytest.raises(torva.LimitExceeded, match="fuel limit exceeded"):
            await count(3)
        assert await count(2) == 2

        default = torva.VirtualMachine(workers=1, fuel=3, bind=STD)
        with pytest.raises(torva.LimitExceeded, match="fuel limit exceeded"):
            await default.run(module, "count", 2)

    asyncio.run(main())


def test_trace() -> None:
    logger = logging.getLogger("torva.test")
    logger.setLevel(logging.DEBUG)
    lines: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger.addHandler(Collect())
    program = torva.compile("fn add(a: int, b: int) -> int { return a + b }")

    async def main() -> object:
        vm = torva.VirtualMachine(logger=logger, trace=True, bind=STD)
        result = await vm.function(program, "add")(2, 3)
        # Lines are logged on their own thread, which may lag the result.
        for _ in range(100):
            if len(lines) == 2:
                break
            await asyncio.sleep(0.01)
        return result

    assert asyncio.run(main()) == 5
    assert lines == [
        "[run 1] add 0: add_int r2 r0 r1 ; r0=2 r1=3",
        "[run 1] add 1: ret r2 ; r2=5",
    ]


def test_log() -> None:
    logger = logging.getLogger("torva.test.log")
    logger.setLevel(logging.DEBUG)
    records: list[tuple[int, str]] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append((record.levelno, record.getMessage()))

    logger.addHandler(Collect())
    program = torva.compile(
        """
from std import log

fn greet(name: str) -> str {
    log.debug("about to greet")
    log.info("greeting " + name)
    log.warning("100% sure")
    log.error("done")
    log.info(42)
    log.info([1, 2])
    log.info(nil)
    return "hi " + name
}
""",
        bind=STD,
    )

    async def main(logger: logging.Logger | None) -> object:
        vm = torva.VirtualMachine(logger=logger, bind=STD)
        result = await vm.run(program, "greet", "ann")
        # Lines are logged on their own thread, which may lag the result.
        for _ in range(100):
            if len(records) == 7:
                break
            await asyncio.sleep(0.01)
        return result

    assert asyncio.run(main(logger)) == "hi ann"
    # Only what the program logs: without trace=True, no instructions.
    assert records == [
        (logging.DEBUG, "about to greet"),
        (logging.INFO, "greeting ann"),
        (logging.WARNING, "100% sure"),
        (logging.ERROR, "done"),
        # Anything else is logged as str() shows it.
        (logging.INFO, "42"),
        (logging.INFO, "[1, 2]"),
        (logging.INFO, "nil"),
    ]
    # Without a logger, logging does nothing.
    assert asyncio.run(main(None)) == "hi ann"
    assert len(records) == 7
    with pytest.raises(ValueError, match="trace needs a logger"):
        torva.VirtualMachine(trace=True, bind=STD)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            'from std import log\nfn f() { log.fatal("x") }',
            "line 2: log has no function fatal",
        ),
        (
            'from std import log\nfn f() { log.info("a", "b") }',
            "line 2: log.info takes 1 arguments, got 2",
        ),
        ('fn f() { log.info("x") }', "line 1: undefined variable log"),
    ],
)
def test_log_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


def test_host_functions_run_in_the_callers_contextvars() -> None:
    import contextvars

    user = contextvars.ContextVar[str]("user")

    def whoami() -> str:
        return user.get()

    async def whoami_async() -> str:
        await asyncio.sleep(0)
        return user.get()

    program = torva.compile(
        """
from host import whoami, whoami_async
from std import task

fn both() -> str {
    t = task.start(whoami)
    return whoami() + " " + whoami_async() + " " + t.wait()
}
""",
        bind={**STD, "host": {"whoami": whoami, "whoami_async": whoami_async}},
    )

    async def as_user(vm: torva.VirtualMachine, name: str) -> object:
        user.set(name)
        return await vm.run(program, "both")

    async def main() -> list[object]:
        vm = torva.VirtualMachine(
            2, {**STD, "host": {"whoami": whoami, "whoami_async": whoami_async}}
        )
        # Each run, and the tasks it starts, sees the context it was called in.
        return await asyncio.gather(
            *(as_user(vm, name) for name in ["ann", "bob", "cy"])
        )

    assert asyncio.run(main()) == ["ann ann ann", "bob bob bob", "cy cy cy"]


def test_tasks() -> None:
    async def main() -> "list[torva.Value]":
        vm = torva.VirtualMachine(bind=STD)
        program = load(PROGRAM)
        return await asyncio.gather(*(vm.run(program, "pair", n) for n in range(1000)))

    assert asyncio.run(main()) == [4 * n for n in range(1000)]


def test_await_raises_task_error() -> None:
    with pytest.raises(
        RuntimeError,
        match="fails instruction 1: awaited task failed: bad instruction 0: cannot add nil and nil",
    ):
        run(PROGRAM, "fails")


def test_task_awaited_once() -> None:
    with pytest.raises(RuntimeError, match="twice instruction 2: task already awaited"):
        run(PROGRAM, "twice", 1)


def test_division() -> None:
    assert run(PROGRAM, "div", -7, 2) == -3
    assert run(PROGRAM, "rem", -7, 2) == -1
    with pytest.raises(RuntimeError, match="div instruction 0: division by zero"):
        run(PROGRAM, "div", 1, 0)


def test_handlers() -> None:
    assert run(PROGRAM, "safe_div", 7, 2) == 3
    assert run(PROGRAM, "safe_div", 7, 0) == "DivisionByZero"
    with pytest.raises(RuntimeError, match="boom instruction 1: throw Overflow"):
        run(PROGRAM, "boom")


def test_strings_and_floats() -> None:
    assert run(PROGRAM, "greeting", "torva") == "hello, torva 🌍"
    assert run(PROGRAM, "half", 3) == 1.5
    assert run(PROGRAM, "half", 1.5) == 0.75
    with pytest.raises(RuntimeError, match="cannot add str and int"):
        run(PROGRAM, "greeting", 1)


def test_text_format_strings() -> None:
    source = r"""(version 3) (func f (params) (returns str) (registers 1) (load_string r0 "a \"b\" \\ \n\t\u{7}é") (ret r0))"""
    assert run(source, "f") == 'a "b" \\ \n\t\x07é'
    text = torva.Module.from_bytes(load(source).to_bytes()).to_text()
    assert r'"a \"b\" \\ \n\t\u{7}é"' in text
    with pytest.raises(ValueError, match="line 1: unterminated string"):
        torva.Module.from_text(
            '(version 3) (func f (params) (returns str) (registers 1) (load_string r0 "oops))'
        )


def test_host_arguments() -> None:
    assert run(PROGRAM, "scale", 1.5) == 3.0
    assert run(PROGRAM, "scale", 3) == 6.0
    with pytest.raises(ValueError, match="argument 0 of count is str, not int"):
        run(PROGRAM, "count", "x")


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (
            "(version 3) (func f (params any) (returns int) (registers 2) (add_int r1 r0 r0) (ret r1))",
            r"f: instruction 0 \(add_int\): r0 is any, not int",
        ),
        (
            '(version 3) (func f (params) (returns int) (registers 1) (load_string r0 "a") (ret r0))',
            r"f: instruction 1 \(ret\): returns str, not int",
        ),
        (
            # r1 is nil on one path into `join` and int on the other.
            (
                "(version 3) (func f (params bool) (returns int) (registers 2)"
                " (jump_unless r0 join) (load_int r1 1) (label join) (add_int r1 r1 r1) (ret r1))"
            ),
            r"f: instruction 2 \(add_int\): r1 is int\?, not int",
        ),
        (
            "(version 3) (func f (params) (returns nil) (registers 1) (load_int r0 1) (throw r0))",
            r"f: instruction 1 \(throw\): r0 is int, not error",
        ),
        (
            (
                "(version 3) (func g (params int) (returns int) (registers 1) (ret r0))"
                " (func f (params) (returns int) (registers 1)"
                " (load_float r0 1.0) (call r0 g r0 1) (ret r0))"
            ),
            r"f: instruction 1 \(call\): argument 0 of g is float, not int",
        ),
        (
            "(version 3) (func f (params number) (returns nil) (registers 1))",
            "unknown type number",
        ),
        (
            "(version 3) (func f (params int) (returns int) (registers 1) (div_int_const r0 r0 0) (ret r0))",
            r"f: instruction 0 \(div_int_const\): divides by the constant 0",
        ),
        (
            "(version 3) (func f (params float) (returns int) (registers 1) (add_int_const r0 r0 1) (ret r0))",
            r"f: instruction 0 \(add_int_const\): r0 is float, not int",
        ),
    ],
)
def test_verifier(source: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        torva.Module.from_text(source)


def test_runtime_error() -> None:
    with pytest.raises(RuntimeError, match="bad instruction 0: cannot add nil and nil"):
        run(PROGRAM, "bad")


def test_wrong_argument_count() -> None:
    with pytest.raises(ValueError, match="count takes 1 arguments, got 0"):
        run(PROGRAM, "count")


def test_invalid_program() -> None:
    with pytest.raises(
        ValueError, match=r"f: instruction 0 \(ret\): register r9 out of range"
    ):
        torva.Module.from_text(
            "(version 3) (func f (params) (returns any) (registers 1) (ret r9))"
        )


def test_text_errors() -> None:
    with pytest.raises(ValueError, match="line 2: unknown label nowhere"):
        torva.Module.from_text(
            "(version 3) (func f (params) (returns any) (registers 1)\n (jump nowhere))"
        )
    with pytest.raises(ValueError, match="line 1: unclosed"):
        torva.Module.from_text("(version 3) (func f (params)")


def test_format_versions() -> None:
    func = "(func f (params) (returns nil) (registers 1) (ret r0))"
    with pytest.raises(ValueError, match=r"line 1: expected \(version N\) first"):
        torva.Module.from_text(func)
    with pytest.raises(ValueError, match="line 1: module format 2 is not the one"):
        torva.Module.from_text(f"(version 2) {func}")
    binary = torva.Module.from_text(f"(version 3) {func}").to_bytes()
    assert binary.startswith(b"TVM\x00\x03")
    with pytest.raises(ValueError, match="module format 4 is not the one"):
        torva.Module.from_bytes(b"TVM\x00\x04" + binary[5:])
    with pytest.raises(ValueError, match="from before format versions"):
        torva.Module.from_bytes(b"TRVB" + binary[5:])


def test_binary_round_trip() -> None:
    binary = load(PROGRAM).to_bytes()
    assert binary.startswith(b"TVM\x00")
    assert (
        torva.Module.from_text(torva.Module.from_bytes(binary).to_text()).to_bytes()
        == binary
    )
    assert run(binary, "pair", 5) == 20


def test_binary_errors() -> None:
    with pytest.raises(ValueError, match="not a torva binary program"):
        torva.Module.from_bytes(b"nope")
    with pytest.raises(ValueError, match="unexpected end of input"):
        torva.Module.from_bytes(load(PROGRAM).to_bytes()[:-1])


def test_event_loop_runs_while_vm_works() -> None:
    async def main() -> tuple[int, object]:
        future = torva.VirtualMachine(bind=STD).run(load(PROGRAM), "count", 20_000_000)
        ticks = 0
        while not future.done():
            await asyncio.sleep(0)
            ticks += 1
        return ticks, future.result()

    ticks, result = asyncio.run(main())
    assert result == 20_000_000
    assert ticks > 100


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="needs 4 cores")
@pytest.mark.skipif("CI" in os.environ, reason="CI vCPUs share physical cores")
def test_fibers_run_in_parallel() -> None:
    n = 20_000_000
    fibers = 4

    async def timed(count: int) -> float:
        vm = torva.VirtualMachine(workers=fibers, bind=STD)
        program = load(PROGRAM)
        start = time.perf_counter()
        await asyncio.gather(*(vm.run(program, "count", n) for _ in range(count)))
        return time.perf_counter() - start

    one = asyncio.run(timed(1))
    many = asyncio.run(timed(fibers))
    assert many < one * fibers * 0.6


HEAP = """
(version 3)
(record Point (x float) (y float))

(func total (params list[int]) (returns int) (registers 5)
  (load_int r1 0)
  (load_int r2 0)
  (label top)
  (length r3 r0)
  (lt_int r3 r2 r3)
  (jump_unless r3 done)
  (get r4 r0 r2)
  (add_int r1 r1 r4)
  (add_int_const r2 r2 1)
  (jump top)
  (label done)
  (ret r1))

(func shifted (params Point float) (returns Point) (registers 3)
  (field r2 r0 1)
  (add_float r2 r2 r1)
  (set_field r0 1 r2)
  (ret r0))

(func counts (params map[str,int]) (returns list[str]) (registers 2)
  (keys r1 r0)
  (ret r1))
"""


def test_lists_maps_and_records() -> None:
    assert run(HEAP, "total", [1, 2, 3, 4]) == 10
    assert run(HEAP, "shifted", {"x": 1.0, "y": 2}, 0.5) == {"x": 1.0, "y": 2.5}
    point = run(HEAP, "shifted", torva.Record("Point", x=1.0, y=2.0), 0.5)
    assert isinstance(point, torva.Record) and point.name == "Point"
    assert point == {"x": 1.0, "y": 2.5}
    assert repr(point) == "Point({'x': 1.0, 'y': 2.5})"
    assert run(HEAP, "shifted", point, 0.5) == {"x": 1.0, "y": 3.0}
    with pytest.raises(ValueError, match="record, not Point"):
        run(HEAP, "shifted", torva.Record("Other", x=1.0, y=2.0), 0.5)
    assert run(HEAP, "counts", {"b": 1, "a": 2}) == ["b", "a"]
    with pytest.raises(ValueError, match="argument 0 of total is"):
        run(HEAP, "total", [1, "two"])
    nested: list[torva.Value] = []
    nested.append(nested)
    with pytest.raises(ValueError, match="containing itself"):
        run(HEAP, "total", nested)


def test_one_vm_runs_many_modules() -> None:
    def scale(x: int) -> int:
        return x * 10

    first = torva.compile("fn main(n: int) -> int { return n + 1 }")
    second = torva.compile(
        "from host import scale\nfn main(n: int) -> int { return scale(n) }",
        {"host": {"scale": scale}},
    )

    async def main() -> "list[torva.Value]":
        vm = torva.VirtualMachine(bind={**STD, "host": {"scale": scale}})
        both = vm.function(second, "main")
        return await asyncio.gather(
            *(vm.run(first, "main", n) for n in range(3)), *(both(n) for n in range(3))
        )

    assert asyncio.run(main()) == [1, 2, 3, 0, 10, 20]


def test_optional_exports() -> None:
    def hook(n: int) -> int: ...

    exports = {"hook": torva.optional(hook)}
    # Left out: fine, and the host can tell.
    module = torva.compile("fn other() { }", exports=exports)
    assert module.functions == ["other"]
    module.check(exports)
    # Defined: it must have the signature.
    assert (
        "hook"
        in torva.compile(
            "fn hook(n: int) -> int { return n }", exports=exports
        ).functions
    )
    with pytest.raises(torva.CompileError, match="hook must be"):
        torva.compile("fn hook(n: str) -> int { return 1 }", exports=exports)
    # Without optional, it's required.
    with pytest.raises(torva.CompileError, match="the host requires a function hook"):
        torva.compile("fn other() { }", exports={"hook": hook})


def test_memory_failure_wakes_fiber_parked_on_host() -> None:
    async def main() -> None:
        parked = asyncio.Event()

        async def park() -> None:
            parked.set()
            await asyncio.Future()

        async def gate() -> None:
            await parked.wait()
            # Let the VM park the calling fiber before growing the heap.
            await asyncio.sleep(0.02)

        host = {"park": park, "gate": gate}
        source = """
from host import park, gate
from std import task
fn grow() {
    gate()
    xs: list[int] = []
    while true { xs.append(1) }
}
fn main() {
    t = task.start(grow)
    park()
}
"""
        program = torva.compile(source, bind={**STD, "host": host})
        vm = torva.VirtualMachine(2, {**STD, "host": host}, memory=30_000)
        with pytest.raises(torva.LimitExceeded, match="memory limit exceeded"):
            await asyncio.wait_for(vm.run(program, "main"), timeout=2)

    asyncio.run(main())
