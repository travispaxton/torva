import asyncio
import math
import os
import re
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import torva

EXAMPLES = Path(__file__).parent.parent / "examples"
# Torva's libraries, bound under std, where the tests import them from, and
# task, where the examples do.
STD = {
    "std": {"task": torva.task, "log": torva.log, "math": torva.math},
    "task": torva.task,
}


def example(name: str) -> torva.Module:
    return torva.compile((EXAMPLES / name).read_text(), bind=STD)


def run(
    program: torva.Module,
    function: str,
    *args: "torva.Value",
    workers: int | None = None,
) -> object:
    async def main() -> object:
        vm = torva.VirtualMachine(workers=workers, bind=STD)
        return await vm.run(program, function, *args)

    return asyncio.run(main())


def timed(
    program: torva.Module, function: str, *args: int, workers: int
) -> tuple[object, float]:
    start = time.perf_counter()
    result = run(program, function, *args, workers=workers)
    return result, time.perf_counter() - start


def test_pfib() -> None:
    program = example("pfib.tv")
    assert run(program, "fib", 20) == 6765
    assert run(program, "pfib", 20, 3) == 6765


def test_collatz() -> None:
    program = example("collatz.tv")
    assert run(program, "steps", 27) == 111
    assert run(program, "main", 10, 2) == 67


def test_expressions() -> None:
    program = torva.compile(
        """
        from std import task

        fn compare(a: int, b: int) -> bool {
            return (a < b) == true && a <= b && !(a > b) && !(a >= b) && a != b
        }
        fn math(a: int) -> int { return -a * 3 + a / 2 - a % 4 }
        fn either(a: bool, b: bool) -> bool { return a || b }
        fn nothing() { }
        fn square(x: int) -> int { return x * x }
        fn both(x: int) -> int {
            t = task.start(square, x)
            task.start(square, x)
            return t.wait()
        }
    """,
        bind=STD,
    )
    assert run(program, "compare", 1, 2) is True
    assert run(program, "compare", 2, 1) is False
    assert run(program, "math", 7) == -21
    assert run(program, "either", False, True) is True
    assert run(program, "either", True, False) is True
    assert run(program, "nothing") is None
    assert run(program, "both", 7) == 49


def test_task_annotations() -> None:
    program = torva.compile(
        """
        from std import task

        fn square(x: int) -> int { return x * x }
        fn collect(a: task[int], b: task[int]) -> int { return a.wait() + b.wait() }
        fn main(x: int) -> int {
            t: task[int] = task.start(square, x)
            return collect(t, task.start(square, x + 1))
        }
    """,
        bind=STD,
    )
    assert run(program, "main", 3) == 25


def test_constant_operands() -> None:
    program = torva.compile("""
        fn ops(x: int) -> str {
            return str(x + 1) + str(x - 1) + str(2 * x) + str(x / 2) + str(x % 3) +
                str(x < 5) + str(5 < x) + str(x <= 5) + str(x >= 5) + str(x == 5) +
                str(1 - x) + str(x / 0.5)
        }
        fn overflow(x: int) -> int { return x + 1 }
    """)
    for instruction in ("add", "sub", "mul", "div", "rem", "lt", "gt", "eq"):
        assert f"({instruction}_int_const " in program.to_text()
    assert run(program, "ops", 5) == "641022falsefalsetruetruetrue-410.0"
    with pytest.raises(RuntimeError, match="integer overflow"):
        run(program, "overflow", 2**63 - 1)


def log(message: str) -> None:
    LOG.append((message, threading.current_thread().name))


async def double(x: int) -> int:
    await asyncio.sleep(0.01)
    return x * 2


def fail(x: int) -> int:
    raise ValueError(f"bad {x}")


def wrong() -> int:
    return "not an int"  # pyrefly: ignore[bad-return]


async def forever() -> int:
    await asyncio.sleep(3600)
    return 0


LOG: list[tuple[str, str]] = []
PYTHON = {
    "log": log,
    "double": double,
    "fail": fail,
    "wrong": wrong,
    "forever": forever,
}
HOST = """
from host import log, double, fail, wrong, forever
from std import task

fn twice(x: int) -> int { return double(x) }
fn main(x: int) -> int {
    log("start " + str(x))
    a = task.start(twice, x)
    b = task.start(twice, x + 1)
    return a.wait() + b.wait()
}
fn caught() -> int {
    try { return fail(3) } catch HostError { return -1 }
}
fn uncaught() -> int { return fail(4) }
fn bad_type() -> int { return wrong() }
fn parallel(x: int) -> int {
    a = task.start(double, x)
    b = task.start(double, x + 1)
    return a.wait() + b.wait()
}
fn waits() -> int {
    try { return forever() } catch Interrupted { return 7 }
}
"""


def test_python_functions() -> None:
    program = torva.compile(HOST, {**STD, "host": PYTHON})
    assert program.to_text().startswith(
        "(version 3)\n\n(library std.task task)\n(import host.log (params str) (returns nil))\n(import host.double"
    )

    async def main() -> list[object]:
        vm = torva.VirtualMachine(bind={**STD, "host": PYTHON})
        results: list[object] = [
            await vm.run(program, "main", 5),
            await vm.run(program, "caught"),
            await vm.run(program, "parallel", 5),
        ]
        for name in ("uncaught", "bad_type"):
            with pytest.raises(RuntimeError) as error:
                await vm.run(program, name)
            results.append(str(error.value))
        waiting = vm.run(program, "waits")
        await asyncio.sleep(0.05)
        vm.interrupt()
        results.append(await waiting)
        return results

    LOG.clear()
    assert asyncio.run(main()) == [
        22,
        -1,
        22,
        "uncaught line 15: host.fail raised ValueError: bad 4",
        "bad_type line 16: host.wrong returned str, not int",
        7,
    ]
    # Plain functions run in the event loop's thread pool, not on its thread.
    assert LOG[0][0] == "start 5" and LOG[0][1] != threading.current_thread().name


def test_python_function_errors() -> None:
    with pytest.raises(torva.CompileError, match="line 1: unknown library host"):
        torva.compile("from host import log")

    def untyped(x):
        return x

    with pytest.raises(torva.CompileError, match="needs parameter x annotated"):
        torva.compile("from host import untyped", {"host": {"untyped": untyped}})
    with pytest.raises(ValueError, match="imports host.log, but no function was given"):
        torva.VirtualMachine(bind=STD).function(
            torva.compile(HOST, {**STD, "host": PYTHON}), "main"
        )


LIMITED = """
from host import double, sleepy
from std import task

fn spin() { while true { } }
fn guarded() -> int {
    try { spin() } catch e { return 1 }
    return 0
}
fn grow() {
    s = "x"
    while true { s = s + s }
}
fn tree(n: int) -> int {
    if n < 2 { return n }
    a = task.start(tree, n - 1)
    b = task.start(tree, n - 2)
    return a.wait() + b.wait()
}
fn nap(x: int) -> int { return sleepy(x) }
"""


async def sleepy(x: int) -> int:
    await asyncio.sleep(1)
    return x


def test_host_functions_charge_fuel() -> None:
    source = """from host import work, slow
fn main(units: int) -> int { return work(units) }
fn later(units: int) -> int { return slow(units) }
"""
    stopped: list[str] = []

    def work(units: int) -> int:
        torva.charge(units)
        return units

    async def slow(units: int) -> int:
        try:
            for _ in range(units):
                await asyncio.sleep(0)
                torva.charge(100)
        except torva.LimitExceeded as error:
            stopped.append(str(error))
        return units

    program = torva.compile(source, bind={**STD, "host": {"work": work, "slow": slow}})

    async def main() -> None:
        vm = torva.VirtualMachine(
            bind={**STD, "host": {"work": work, "slow": slow}}, fuel=1_000
        )
        assert await vm.run(program, "main", 900) == 900
        assert await vm.run(program, "later", 5) == 5
        for name, units in [("main", 2_000), ("later", 50)]:
            with pytest.raises(torva.LimitExceeded, match=r"\(1,000 of 1,000\)"):
                await vm.run(program, name, units)
        unlimited = torva.VirtualMachine(
            bind={**STD, "host": {"work": work, "slow": slow}}
        )
        assert await unlimited.run(program, "main", 10**12) == 10**12

    asyncio.run(main())
    assert stopped == ["fuel limit exceeded (1,000 of 1,000)"]
    with pytest.raises(RuntimeError, match="for host functions a program calls"):
        torva.charge(1)


def test_limits() -> None:
    program = torva.compile(
        LIMITED, bind={**STD, "host": {"double": double, "sleepy": sleepy}}
    )

    async def main() -> list[str]:
        vm = torva.VirtualMachine(
            bind={**STD, "host": {"double": double, "sleepy": sleepy}},
            fuel=100_000,
            memory=1_000_000,
            tasks=10,
            host_times={"host.sleepy": 0.05},
        )
        messages = []
        for name in ("spin", "guarded", "grow"):
            with pytest.raises(torva.LimitExceeded) as error:
                await vm.run(program, name)
            messages.append(str(error.value).split(": ")[-1])
        with pytest.raises(torva.Deadlock, match="every task is waiting"):
            await vm.run(program, "tree", 20)
        with pytest.raises(RuntimeError, match="sleepy did not reply within 50ms"):
            await vm.run(program, "nap", 1)
        return messages

    spin, guarded, grow = asyncio.run(main())
    assert spin == guarded == "fuel limit exceeded (100,000 of 100,000)"
    assert re.fullmatch(
        r"memory limit exceeded \(1,\d{3},\d{3} of 1,000,000 bytes\)", grow
    )
    with pytest.raises(ValueError, match="host_times names host.nope"):
        torva.VirtualMachine(
            bind={**STD, "host": {"double": double, "sleepy": sleepy}},
            host_times={"host.nope": 1.0},
        )


def test_time_limit() -> None:
    program = torva.compile("fn spin() { while true { } }")

    async def main() -> None:
        with pytest.raises(
            torva.LimitExceeded, match=r"time limit exceeded \(\d+ of \d+ ms\)"
        ):
            await torva.VirtualMachine(time=0.05, bind=STD).run(program, "spin")

    asyncio.run(main())


def test_imports_take_the_hosts_signatures() -> None:
    bind = {**STD, "host": {"double": double, "log": log}}
    program = torva.compile(
        """
        from host import double, log
        fn main(x: int) -> int {
            log("doubling")
            return double(x) + 1
        }
        """,
        bind,
    )
    assert program.to_text().startswith(
        "(version 3)\n\n(import host.double (params int) (returns int))\n(import host.log (params str) (returns nil))"
    )

    async def main(bind: dict) -> object:
        vm = torva.VirtualMachine(bind=bind)
        return await vm.run(program, "main", 20)

    assert asyncio.run(main(bind)) == 41
    # A program can't give an import a signature: the host gives it.
    for source in [
        "from host import double(x: int) -> int",
        "from std import task(x: int)",
    ]:
        with pytest.raises(
            torva.CompileError,
            match="must be imported without a signature: the host gives it",
        ):
            torva.compile(source, bind)

    # A VM whose function has another signature won't load the program.
    def halve(x: float) -> float:
        return x / 2

    with pytest.raises(
        ValueError,
        match=r"the program imports host.double as \(int\) -> int, but it is "
        r"\(float\) -> float; compile it again",
    ):
        asyncio.run(main({**STD, "host": {"double": halve, "log": log}}))
    # Nor bind a function whose annotations don't give a signature.
    with pytest.raises(ValueError, match="python function host.shout"):
        torva.VirtualMachine(bind={"host": {"shout": lambda text: text.upper()}})


COLLECTIONS = """
from std import task

record Point { x: float, y: float }

fn norm2(p: Point) -> float { return p.x * p.x + p.y * p.y }

fn points() -> list[Point] {
    ps: list[Point] = []
    i = 0
    while i < 3 {
        ps.append(Point { x: float(i), y: 1 })
        i = i + 1
    }
    ps[0].x = 10
    return ps
}

fn total(xs: list[int]) -> int {
    sum = 0
    i = 0
    while i < len(xs) {
        sum = sum + xs[i]
        i = i + 1
    }
    return sum
}

fn counts(words: list[str]) -> map[str, int] {
    seen: map[str, int] = {}
    i = 0
    while i < len(words) {
        w = words[i]
        if seen.has(w) { seen[w] = seen[w] + 1 } else { seen[w] = 1 }
        i = i + 1
    }
    return seen
}

fn literals() -> map[str, list[int]] { return {"a": [1, 2], "b": []} }
fn last(xs: list[int]) -> int { return xs.pop() }
fn names(m: map[str, int]) -> list[str] { return m.keys() }

fn without(m: map[str, int], k: str) -> map[str, int] {
    m.remove(k)
    return m
}

fn nested() -> list[list[int]] {
    grid = [[1, 2], [3, 4]]
    grid[1][0] = 9
    return grid
}

fn bump(xs: list[int]) -> int {
    xs.append(1)
    return len(xs)
}

// The task changes its own copy of xs.
fn copies() -> int {
    xs = [1]
    t = task.start(bump, xs)
    return t.wait() * 10 + len(xs)
}
"""


def test_signatures_set_by_the_host() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    torva.compile("from host import add", bind={"host": {"add": add}})
    torva.compile(
        "fn add(a: int, b: int) -> int { return a + b }", exports={"add": add}
    )
    with pytest.raises(
        torva.CompileError, match=r"the host requires a function add\(int, int\) -> int"
    ):
        torva.compile("fn main() { }", exports={"add": add})
    with pytest.raises(
        torva.CompileError,
        match=r"add must be add\(int, int\) -> int, not add\(int, int\) -> float",
    ):
        torva.compile(
            "fn add(a: int, b: int) -> float { return 1.5 }", exports={"add": add}
        )
    loaded = torva.Module.from_bytes(torva.compile("fn main() { }").to_bytes())
    with pytest.raises(ValueError, match="the host requires a function add"):
        loaded.check({"add": add})
    good = "fn add(a: int, b: int) -> int { return a + b }"
    torva.Module.from_bytes(torva.compile(good).to_bytes()).check({"add": add})

    async def call() -> int:
        vm = torva.VirtualMachine(bind=STD)
        module = torva.compile(good)

        def wrong(a: float, b: float) -> float: ...

        with pytest.raises(ValueError, match="add must be add"):
            vm.function(module, "add", wrong)
        return await vm.function(module, "add", add)(2, 3)

    assert asyncio.run(call()) == 5


def test_collections() -> None:
    program = torva.compile(COLLECTIONS, bind=STD)
    assert run(program, "points") == [
        {"x": 10.0, "y": 1.0},
        {"x": 1.0, "y": 1.0},
        {"x": 2.0, "y": 1.0},
    ]
    assert run(program, "norm2", {"x": 3, "y": 4}) == 25.0
    assert run(program, "total", [1, 2, 3]) == 6
    assert run(program, "counts", ["a", "b", "a"]) == {"a": 2, "b": 1}
    assert run(program, "literals") == {"a": [1, 2], "b": []}
    assert run(program, "last", [1, 2]) == 2
    with pytest.raises(RuntimeError, match="pop from an empty list"):
        run(program, "last", [])
    assert run(program, "names", {"x": 1, "y": 2}) == ["x", "y"]
    assert run(program, "without", {"a": 1, "b": 2}, "a") == {"b": 2}
    assert run(program, "nested") == [[1, 2], [9, 4]]
    assert run(program, "copies") == 21


VALUES = """
fn area(r: float) -> float { return 3.14159 * r * r }
fn greet(name: str) -> str { return "hello, " + name + "!" }
fn mixed() -> float { return 1 + 2.5 }
fn compare() -> bool { return "abc" < "abd" && 2 == 2.0 && 1.5 < 2 && -0.5 < 0 }
fn conversions() -> str { return str(42) + " " + str(1.5) + " " + str(true) + " " + str(2.0) }
fn parse(s: str) -> int { return int(s) + 1 }
fn parse_float(s: str) -> float { return float(s) * 2 }
fn truncate(x: float) -> int { return int(x) }
fn length(s: str) -> int { return len(s) }
fn divide(a: int, b: int) -> int { return a / b }
fn fdivide(a: float, b: float) -> float { return a / b }
fn widen() -> float {
    x: float = 7
    return x / 2
}
fn widen_argument() -> float { return fdivide(7, 2) }
fn escapes() -> str { return "quote \\" backslash \\\\ newline \\n tab \\t" }
fn invalid(s: str) -> int {
    try { return int(s) } catch ValueError { return -1 }
}
"""


def test_values() -> None:
    program = torva.compile(VALUES)
    assert run(program, "area", 2.0) == pytest.approx(12.56636)
    assert run(program, "greet", "torva") == "hello, torva!"
    assert run(program, "mixed") == 3.5
    assert run(program, "compare") is True
    assert run(program, "conversions") == "42 1.5 true 2.0"
    assert run(program, "parse", "41") == 42
    assert run(program, "parse_float", "1.25") == 2.5
    assert run(program, "truncate", -2.9) == -2
    assert run(program, "length", "héllo") == 5
    assert run(program, "divide", 7, 2) == 3
    assert run(program, "fdivide", 7.0, 2.0) == 3.5
    assert run(program, "widen") == 3.5
    assert run(program, "widen_argument") == 3.5
    with pytest.raises(RuntimeError, match="division by zero"):
        run(program, "fdivide", 1.0, 0.0)
    assert run(program, "escapes") == 'quote " backslash \\ newline \n tab \t'
    assert run(program, "invalid", "abc") == -1
    with pytest.raises(RuntimeError, match="cannot convert 1e300 to int"):
        run(program, "truncate", 1e300)


EXCEPTIONS = """
from std import task

fn divide(a: int, b: int) -> int { return a / b }

fn guarded(a: int, b: int) -> int {
    x = 1
    try {
        x = a / b
    } catch DivisionByZero {
        x = -1
    } finally {
        x = x * 100
    }
    return x
}

fn kind(a: int, b: int) -> str {
    try { return str(a / b) } catch e { return str(e) }
}

fn unmatched() -> int {
    try { throw Overflow } catch DivisionByZero { return 1 }
}

fn thrower() { throw StackOverflow }

fn across_calls() -> str {
    try { thrower() } catch e { return str(e) }
    return "nothing thrown"
}

fn finally_after_return() -> int {
    x = 1
    try { return x } finally { x = 2 }
}

fn task_error() -> int {
    t = task.start(divide, 1, 0)
    try { return t.wait() } catch DivisionByZero { return -1 }
}

fn spin() { while true { } }

fn main() -> int {
    try { spin() } catch Interrupted { return 7 }
    return 0
}

fn child() -> int {
    try { spin() } catch Cancelled { return 5 }
    return 0
}

fn parent() -> int {
    t = task.start(child)
    try { return t.wait() } catch Interrupted { return t.wait() * 10 }
}
"""


def test_exceptions() -> None:
    program = torva.compile(EXCEPTIONS, bind=STD)
    assert run(program, "guarded", 10, 2) == 500
    assert run(program, "guarded", 10, 0) == -100
    assert run(program, "kind", 1, 0) == "DivisionByZero"
    assert run(program, "kind", 6, 3) == "2"
    with pytest.raises(RuntimeError, match="unmatched line 23: throw Overflow"):
        run(program, "unmatched")
    assert run(program, "across_calls") == "StackOverflow"
    assert run(program, "finally_after_return") == 1
    assert run(program, "task_error") == -1


def interrupted(program: torva.Module, function: str) -> object:
    async def main() -> object:
        vm = torva.VirtualMachine(bind=STD)
        future = vm.run(program, function)
        await asyncio.sleep(0.05)
        vm.interrupt()
        return await future

    return asyncio.run(main())


def test_interrupt() -> None:
    program = torva.compile(EXCEPTIONS, bind=STD)
    assert interrupted(program, "main") == 7
    assert interrupted(program, "parent") == 50
    with pytest.raises(RuntimeError, match="interrupted"):
        interrupted(program, "spin")


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("fn f() { return x }", "line 1: undefined variable x"),
        ("fn f() { return g() }", "line 1: undefined function g"),
        ("fn f(a: int) { }\nfn g() { f() }", "line 2: f takes 1 arguments, got 0"),
        ("fn f() { x = }", "line 1: expected an expression, found '}'"),
        ("fn f() { 1 }", "line 1: expected a statement"),
        ("fn len(s: str) { }", "line 1: function len already defined"),
        ("fn f() { return len() }", "line 1: len takes 1 argument, got 0"),
        ('fn f() { return "\\q" }', "line 1: invalid escape"),
        ("fn f() { try { } }", "line 1: expected 'catch' or 'finally', found '}'"),
        (
            "fn f() { try { } catch LimitExceeded { } }",
            "line 1: LimitExceeded cannot be caught",
        ),
        (
            "fn f() { try { } catch Deadlock { } }",
            "line 1: Deadlock cannot be caught",
        ),
        (
            "from std import task\nfn f() { task.start(1) }",
            "line 2: task.start takes a function name first",
        ),
        (
            "from std import task\nfn f() { task.start(g) }",
            "line 2: task.start takes a function name first",
        ),
        ("fn f() { task.start(f) }", "line 1: undefined variable task"),
        (
            "from std import task\nfn f() { task = 1 }",
            "line 2: cannot assign to imported task",
        ),
        (
            "from std import task\nfn f() { return task }",
            "line 2: task is a library, not a value",
        ),
        ("from std import thread", "line 1: std has no thread"),
        ("from os import task", "line 1: unknown library os"),
        ("fn f(t: int) { t.wait(1) }", "line 1: int has no method wait"),
        ("fn f(t: int) { t.cancel() }", "line 1: int has no method cancel"),
        # Types
        ("fn f(n) { }", "line 1: expected ':'"),
        ("fn f(n: number) { }", "line 1: expected a type"),
        ('fn f() -> int { return "a" }', "line 1: f must return int, not str"),
        ('fn f() {\n x = 1\n x = "a"\n}', "line 3: x must be int, not str"),
        (
            "fn f(a: int) { }\nfn g() { f(1.5) }",
            "line 2: argument a of f must be int, not float",
        ),
        ("fn f() { if 1 { } }", "line 1: condition must be bool, not int"),
        ('fn f() { return 1 + "a" }', "line 1: cannot add int and str"),
        ('fn f() { return 1 < "a" }', "line 1: cannot compare int and str"),
        ("fn f() { return !1 }", "line 1: cannot apply ! to int"),
        (
            "fn f() { return 1 }",
            "line 1: f has no return type, so it cannot return a value",
        ),
        ("fn f() -> int { return }", "line 1: f must return int"),
        ("fn f() -> int { return 2.5 }", "line 1: f must return int, not float"),
        (
            "fn f(b: bool) -> int { if b { return 1 } }",
            "line 1: f can end without returning int",
        ),
        (
            "fn f(b: bool) { if b { x = 1 }\n return x }",
            "line 2: x might not be assigned yet",
        ),
        ("fn f() -> int { return 1\n return 2 }", "line 2: unreachable code"),
        ("fn f() { throw 1 }", "line 1: can only throw errors, not int"),
        ("fn f(t: int) { return t.wait() }", "line 1: int has no method wait"),
        ("fn f() { return len(1) }", "line 1: len does not accept int"),
        ("fn f() { x = nil }", "line 1: cannot infer the type of x from nil"),
        # Lists, maps and records
        ("fn f() { xs = [] }", "line 1: cannot infer the type of an empty list"),
        (
            "fn f() { return [1] == [1] }",
            "line 1: cannot compare list.int. and list.int.",
        ),
        (
            "record P { x: int }\nfn f() { return P { x: 1 }.y }",
            "line 2: P has no field y",
        ),
        (
            "record P { x: int }\nfn f() { return P { } }",
            "line 2: P needs field x exactly once",
        ),
        (
            'fn f(xs: list[int]) { xs.append("a") }',
            "line 1: the item must be int, not str",
        ),
        ("fn f(m: map[float, int]) { }", "line 1: float cannot be a map key"),
        ("fn f(x: int) { return x[0] }", "line 1: cannot index int"),
        ("fn f(xs: list[int]) { xs.push(1) }", "line 1: list.int. has no method push"),
        ("fn f(t: task) { }", "line 1: expected '\\['"),
        ("fn f(t: task[number]) { }", "line 1: expected a type"),
        (
            (
                "from std import task\n"
                "fn f(t: task[str]) { }\n"
                "fn g(x: int) -> int { return x }\n"
                "fn h() { f(task.start(g, 1)) }"
            ),
            "line 4: argument t of f must be task\\[str\\], not task\\[int\\]",
        ),
    ],
)
def test_compile_errors(source: str, error: str) -> None:
    with pytest.raises(torva.CompileError, match=error):
        torva.compile(source, bind=STD)


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="needs 4 cores")
@pytest.mark.parametrize(
    ("name", "call"),
    [("pfib.tv", ("pfib", 30, 4)), ("collatz.tv", ("main", 300_000, 4))],
)
def test_example_speedup(name: str, call: tuple[str, int, int]) -> None:
    program = example(name)
    # Other load on a shared machine only slows a run down, so the fastest of
    # a few, taken in turns, is the steadiest measure of each.
    single = parallel = float("inf")
    for _ in range(3):
        one, seconds = timed(program, *call, workers=1)
        single = min(single, seconds)
        many, seconds = timed(program, *call, workers=4)
        parallel = min(parallel, seconds)
        assert one == many
    assert parallel < single * 0.6


class Request(torva.Record):
    method: str
    path: str
    headers: dict[str, str]


class Response(torva.Record):
    status: int
    body: str


class Point(torva.Record):
    x: float
    y: float


class Shape(torva.Record):
    name: str
    points: list[Point]


def route(req: Request) -> Response: ...


ROUTER = """
fn route(req: Request) -> Response {
    if req.path == "/" { return Response { status: 200, body: req.method + " " + req.headers["host"] } }
    return Response { status: 404, body: "no " + req.path }
}
"""


def test_record_classes() -> None:
    point = Point(x=1.0, y=2.0)
    assert point.name == "Point" and point == {"x": 1.0, "y": 2.0}
    assert repr(point) == "Point({'x': 1.0, 'y': 2.0})"
    assert torva.Record("Point", x=1.0).name == "Point"
    with pytest.raises(TypeError, match="must subclass Record alone"):

        class Point3(Point):
            z: float


def test_host_records() -> None:
    program = torva.compile(ROUTER, exports={"route": route})
    response = run(
        program, "route", Request(method="GET", path="/", headers={"host": "a"})
    )
    assert isinstance(response, Response) and response.name == "Response"
    assert response == {"status": 200, "body": "GET a"}
    # A plain dict still passes for a record.
    assert run(program, "route", {"method": "GET", "path": "/x", "headers": {}}) == {
        "status": 404,
        "body": "no /x",
    }
    with pytest.raises(ValueError, match="Request is missing field headers"):
        run(program, "route", Request(method="GET", path="/"))


def test_nested_host_records_reach_host_functions() -> None:
    seen: list[object] = []

    def area(shape: Shape) -> float:
        seen.append(shape)
        points = shape["points"]
        assert isinstance(points, list)
        return float(len(points))

    program = torva.compile(
        """
        from host import area
        fn main() -> float {
            return area(Shape { name: "tri", points: [Point { x: 0, y: 0 }, Point { x: 1, y: 0 }] })
        }
        """,
        bind={"host": {"area": area}},
    )

    async def main() -> object:
        return await torva.VirtualMachine(bind={**STD, "host": {"area": area}}).run(
            program, "main"
        )

    assert asyncio.run(main()) == 2.0
    [shape] = seen
    assert isinstance(shape, Shape)
    points = shape["points"]
    assert isinstance(points, list) and isinstance(points[0], Point)


def test_host_record_errors() -> None:
    with pytest.raises(
        torva.CompileError, match="line 1: record Request is defined by the host"
    ):
        torva.compile("record Request { x: int }\n" + ROUTER, exports={"route": route})

    def route_int(req: Request) -> int: ...

    with pytest.raises(
        torva.CompileError,
        match=r"route must be route\(Request\) -> int, not route\(Request\) -> Response",
    ):
        torva.compile(ROUTER, exports={"route": route_int}, records=[Response])

    class Bad(torva.Record):
        when: complex

    def takes_bad(b: Bad) -> None: ...

    with pytest.raises(
        torva.CompileError, match="record Bad field when needs a Torva type"
    ):
        torva.compile("", bind={"host": {"takes_bad": takes_bad}})

    class OtherResponse(torva.Record):
        code: int

    OtherResponse.__name__ = "Response"

    def other(r: OtherResponse) -> None: ...

    with pytest.raises(
        torva.CompileError, match="two record classes are named Response"
    ):
        torva.compile(ROUTER, exports={"route": route}, bind={"host": {"other": other}})
    with pytest.raises(TypeError, match="records must be Record subclasses"):
        torva.compile("", records=[int])  # pyrefly: ignore[bad-argument-type]


def test_records_only_the_source_uses() -> None:
    program = torva.compile(
        "fn origin() -> Point { return Point { x: 0, y: 0 } }", records=[Point]
    )
    assert isinstance(run(program, "origin"), Point)


def test_checking_loaded_modules_against_host_records() -> None:
    data = torva.compile(ROUTER, exports={"route": route}).to_bytes()
    loaded = torva.Module.from_bytes(data)
    # Before check, records come back as plain Records.
    plain = run(
        loaded, "route", {"method": "GET", "path": "/", "headers": {"host": "a"}}
    )
    assert type(plain) is torva.Record and plain.name == "Response"
    loaded.check({"route": route})
    assert isinstance(
        run(loaded, "route", {"method": "GET", "path": "/", "headers": {"host": "a"}}),
        Response,
    )

    class Response2(torva.Record):
        status: int
        body: str
        headers: dict[str, str]

    Response2.__name__ = "Response"

    def route2(req: Request) -> Response2: ...

    with pytest.raises(
        ValueError,
        match=r"record Response \{ status: int, body: str, headers: map\[str,str\] \} was compiled as "
        r"Response \{ status: int, body: str \}",
    ):
        torva.Module.from_bytes(data).check({"route": route2})


class User(torva.Record):
    id: int
    name: str


ALLOWED: dict[str, type[torva.Record]] = {"Point": Point, "User": User}


def find(record: str) -> type[torva.Record] | None:
    return ALLOWED.get(record)


def select[T: torva.Record](record: type[T], where: str) -> list[T]:
    if record is User:
        return [record(id=1, name=where)]
    return [record(x=1.0, y=2.0)]


SELECTS = """
from host import select
fn main() -> str {
    users = select[User]("ann")
    points = select[Point]("")
    return users[0].name + str(len(points))
}
fn origin() -> Point { return select[Point]("")[0] }
fn make() -> User { return User { id: 2, name: "bo" } }
"""


def run_selects(program: torva.Module, function: str) -> object:
    async def main() -> object:
        return await torva.VirtualMachine(bind={**STD, "host": {"select": select}}).run(
            program, function
        )

    return asyncio.run(main())


def test_resolved_records() -> None:
    asked: list[str] = []

    def resolve(name: str) -> type[torva.Record] | None:
        asked.append(name)
        return find(name)

    program = torva.compile(SELECTS, bind={"host": {"select": select}}, resolve=resolve)
    # Only names used as records are asked about, each once.
    assert asked == ["User", "Point"]
    assert program.host_records == ["User", "Point"]
    assert program.to_text().startswith(
        "(version 3)\n\n(host_record User (id int) (name str))\n(host_record Point"
    )
    assert (
        "(import host.select[User] (params str str) (returns list[User]))"
        in program.to_text()
    )
    made = run_selects(program, "make")
    assert made == User(id=2, name="bo") and isinstance(made, User)
    # A refused record is unknown to the program.
    with pytest.raises(
        torva.CompileError, match="line 4: select\\[User\\]: unknown record User"
    ):
        torva.compile(
            SELECTS, bind={"host": {"select": select}}, resolve=lambda name: None
        )
    with pytest.raises(TypeError, match="must return a Record subclass or None"):
        torva.compile(
            SELECTS,
            bind={"host": {"select": select}},
            resolve=lambda name: int,  # pyrefly: ignore[bad-argument-type]
        )
    with pytest.raises(TypeError, match='resolve\\("User"\\) returned record Point'):
        torva.compile(
            SELECTS, bind={"host": {"select": select}}, resolve=lambda name: Point
        )


def test_generic_host_functions() -> None:
    program = torva.compile(SELECTS, bind={"host": {"select": select}}, resolve=find)
    seen: list[object] = []

    def recording[T: torva.Record](record: type[T], where: str) -> list[T]:
        seen.append(record)
        return select(record, where)

    async def main() -> list[object]:
        vm = torva.VirtualMachine(bind={**STD, "host": {"select": recording}})
        return [await vm.run(program, "main"), await vm.run(program, "origin")]

    result, origin = asyncio.run(main())
    assert result == "ann1" and isinstance(origin, Point)
    # The host function gets the record's class, not its name.
    assert seen == [User, Point, Point]


def test_generic_host_function_errors() -> None:
    def untyped[T: torva.Record](record: str) -> list[T]: ...

    with pytest.raises(
        torva.CompileError, match="first parameter must be annotated type\\[T\\]"
    ):
        torva.compile("", bind={"host": {"untyped": untyped}})
    with pytest.raises(
        torva.CompileError,
        match="select must be imported without a signature: the host gives it",
    ):
        torva.compile(
            "from host import select(where: str) -> int",
            bind={"host": {"select": select}},
        )

    def plain(where: str) -> int: ...

    with pytest.raises(
        torva.CompileError,
        match="plain\\[Point\\]: plain is not a generic host function",
    ):
        torva.compile(
            "from host import plain\nfn f() { return plain[Point]('') }".replace(
                "'", '"'
            ),
            bind={"host": {"plain": plain}},
            records=[Point],
        )
    with pytest.raises(
        torva.CompileError, match="select\\[Nope\\]: unknown record Nope"
    ):
        torva.compile(
            'from host import select\nfn f() { return select[Nope]("") }',
            bind={"host": {"select": select}},
        )


LOCALS = """
from host import fetch
record Tag { label: str }
record Local { x: int, tags: list[Tag], seen: map[str, bool] }
fn main() -> int { return fetch[Local]("")[0].x }
"""


def test_generic_host_functions_with_declared_records() -> None:
    def fetch[T: torva.Record](record: type[T], where: str) -> list[T]:
        return [record(x=7, tags=[], seen={})]

    checked: list[type[torva.Record]] = []

    def check_fetch(record: type[torva.Record], where: torva.Arg) -> None:
        checked.append(record)

    program = torva.compile(
        LOCALS, bind={"host": {"fetch": fetch}}, checks={"host.fetch": check_fetch}
    )
    # Checks get a class for a record the source declares, with its fields.
    [local] = checked
    assert issubclass(local, torva.Record) and local.__name__ == "Local"
    annotations = local.__annotations__
    assert list(annotations) == ["x", "tags", "seen"]
    assert annotations["x"] is int and annotations["seen"] == dict[str, bool]
    [tag] = annotations["tags"].__args__
    assert tag.__name__ == "Tag" and tag.__annotations__ == {"label": str}
    # So does the host function, also in a module read back from bytes.
    seen: list[type[torva.Record]] = []

    def recording[T: torva.Record](record: type[T], where: str) -> list[T]:
        seen.append(record)
        return fetch(record, where)

    async def main(module: torva.Module) -> object:
        vm = torva.VirtualMachine(bind={**STD, "host": {"fetch": recording}})
        return await vm.run(module, "main")

    assert asyncio.run(main(program)) == 7
    assert asyncio.run(main(torva.Module.from_bytes(program.to_bytes()))) == 7
    assert [c.__name__ for c in seen] == ["Local", "Local"]
    assert seen[1].__annotations__["x"] is int


def test_checking_resolved_records() -> None:
    data = torva.compile(
        SELECTS, bind={"host": {"select": select}}, resolve=find
    ).to_bytes()
    loaded = torva.Module.from_bytes(data)
    assert loaded.host_records == ["User", "Point"]
    loaded.check({}, resolve=find)
    assert isinstance(run_selects(loaded, "make"), User)
    with pytest.raises(ValueError, match="record User is not allowed"):
        torva.Module.from_bytes(data).check({}, resolve=lambda name: None)

    class Narrower(torva.Record):
        id: int

    Narrower.__name__ = "User"
    with pytest.raises(
        ValueError, match="record User \\{ id: int \\} was compiled as User"
    ):
        torva.Module.from_bytes(data).check(
            {}, resolve=lambda name: Narrower if name == "User" else find(name)
        )


def test_host_call_checks() -> None:
    seen: list[tuple[object, ...]] = []

    def check_select(record: type[torva.Record], where: torva.Arg) -> None:
        seen.append((record, where.type, where.value))
        if not where.literal:
            raise ValueError("where must be a literal")
        if isinstance(where.value, str) and "drop" in where.value:
            raise ValueError(f"refused {where.value!r}")

    def check_log(message: torva.Arg, values: torva.Arg) -> None:
        items = [(item.type, item.literal, item.value) for item in values.items or ()]
        seen.append((message.type, message.literal, message.value, values.type, items))

    def log(message: str, values: list[Any]) -> None: ...

    source = """
from host import select, log
fn main(name: str) -> int {
    log("start", [name, 2, nil])
    log(name, [])
    return len(select[User]("ann"))
}
"""
    host = {"select": select, "log": log}
    torva.compile(
        source,
        bind={**STD, "host": host},
        resolve=find,
        checks={"host.select": check_select, "host.log": check_log},
    )
    # Each call, in source order, with each argument's type and any literal.
    assert seen == [
        (
            "str",
            True,
            "start",
            "list[any]",
            [("str", False, None), ("int", True, 2), ("nil", True, None)],
        ),
        ("str", False, None, "list[any]", []),
        (User, "str", "ann"),
    ]
    with pytest.raises(
        torva.CompileError,
        match=r"line 4: host.select\[User\]: where must be a literal",
    ):
        torva.compile(
            "from host import select\nfn f(w: str) -> int {\n\n    return len(select[User](w)) }",
            bind={"host": host},
            resolve=find,
            checks={"host.select": check_select},
        )
    with pytest.raises(
        torva.CompileError, match=r"line 2: host.select\[User\]: refused 'drop'"
    ):
        torva.compile(
            'from host import select\nfn f() -> int { return len(select[User]("drop")) }',
            bind={"host": host},
            resolve=find,
            checks={"host.select": check_select},
        )


def test_functions_cannot_take_an_imports_name() -> None:
    def select[T: torva.Record](record: type[T], where: str) -> list[T]: ...

    def log(message: str) -> None: ...

    host = {"select": select, "log": log}
    for source in [
        'from host import log\nfn log() -> str { return "" }',
        'from host import select\nfn select() -> str { return "" }\nfn f() -> int { return len(select[User]("")) }',
    ]:
        with pytest.raises(
            torva.CompileError, match="line 2: function (log|select) already defined"
        ):
            torva.compile(source, bind={**STD, "host": host}, resolve=find)

    for source in [
        "from host import log, log",
        "from host import log\nfrom host import log",
    ]:
        with pytest.raises(torva.CompileError, match="log is already imported"):
            torva.compile(source, bind={**STD, "host": host})


FOR_LOOPS = """
record Deal { stage: str, amount: float }

fn won(deals: list[Deal]) -> int {
    n = 0
    for d in deals {
        if d.stage == "won" { n = n + 1 }
    }
    return n
}

fn listing(names: list[str]) -> str {
    out = ""
    for i, name in names {
        out = out + str(i) + ":" + name + " "
    }
    return out
}

fn totals(deals: list[Deal]) -> str {
    by: map[str, float] = {}
    for d in deals {
        if !by.has(d.stage) { by[d.stage] = 0.0 }
        by[d.stage] = by[d.stage] + d.amount
    }
    out = ""
    for stage in by.keys() {
        out = out + stage + "=" + str(by[stage]) + " "
    }
    return out
}

fn grows(xs: list[int]) -> int {
    n = 0
    for x in xs {
        xs.append(x)
        n = n + 1
    }
    return n * 100 + len(xs)
}

fn nested() -> int {
    total = 0
    for a in [1, 2, 3] {
        for b in [10, 20] { total = total + a * b }
    }
    return total
}

fn first_big(xs: list[int]) -> int {
    for x in xs {
        if x > 10 { return x }
    }
    return -1
}
"""


def test_for_loops() -> None:
    module = torva.Module.from_bytes(torva.compile(FOR_LOOPS).to_bytes())
    deals: list[torva.Value] = [
        {"stage": "won", "amount": 5.0},
        {"stage": "lost", "amount": 2.0},
        {"stage": "won", "amount": 1.5},
    ]
    assert run(module, "won", deals) == 2
    assert run(module, "won", []) == 0
    assert run(module, "listing", ["a", "b", "c"]) == "0:a 1:b 2:c "
    assert run(module, "totals", deals) == "won=6.5 lost=2.0 "
    # The length is read once: appending doesn't make the loop run longer.
    assert run(module, "grows", [1, 2, 3]) == 306
    assert run(module, "nested") == 180
    assert run(module, "first_big", [3, 12, 40]) == 12
    assert run(module, "first_big", [1]) == -1


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "fn f(m: map[str, int]) { for k in m { } }",
            "line 1: cannot loop over map[str,int]; loop over its keys()",
        ),
        (
            "fn f(n: int) { for k in n { } }",
            "line 1: cannot loop over int, only a list",
        ),
        (
            "fn f(xs: list[int]) { for x, x in xs { } }",
            "line 1: the index and the item are both x",
        ),
        # Its variables are its own, gone after it.
        (
            "fn f(xs: list[int]) -> int { for x in xs { }\n return x }",
            "line 2: undefined variable x",
        ),
        (
            'fn f(xs: list[int]) { x = "a"\n for x in xs { } }',
            "line 2: x is already a variable",
        ),
        (
            "fn f(xs: list[int]) { x = 1\n for x in xs { } }",
            "line 2: x is already a variable",
        ),
        (
            "fn f(xs: list[list[int]]) { for x in xs { for x in x { } } }",
            "line 1: x is already a variable",
        ),
        (
            "fn f(xs: list[int]) { for i, x in xs { }\n return i }",
            "line 2: undefined variable i",
        ),
        ("fn f(xs: list[int]) { for x xs { } }", "line 1: expected 'in'"),
    ],
)
def test_for_loop_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


SCOPES = """
fn f(numbers: list[int], words: list[str]) -> str {
    out = ""
    for x in numbers { out += str(x) }
    for x in words { out += x }
    try { throw Overflow } catch e { out += str(e) }
    try { throw DivisionByZero } catch e { out += str(e) }
    x = "!"
    return out + x
}
"""


def test_loop_and_catch_variables_are_their_blocks_own() -> None:
    module = torva.Module.from_bytes(torva.compile(SCOPES).to_bytes())
    assert run(module, "f", [1, 2], ["c", "d"]) == "12cdOverflowDivisionByZero!"

    def nth(name: str, n: int) -> int:
        return [m.start() for m in re.finditer(rf"\b{name}\b", SCOPES)][n]

    analysis = torva.analyze(SCOPES)
    definitions = {
        h["start"]: h["definition"]["start"]
        for h in analysis["hovers"]
        if h["hover"] is None and h["definition"] is not None
    }
    # Each loop's x and each catch's e is where that loop or catch names it.
    for use, binding in [(1, 0), (3, 2), (4, 4), (5, 4)]:
        assert definitions[nth("x", use)] == nth("x", binding)
    assert definitions[nth("e", 1)] == nth("e", 0)
    assert definitions[nth("e", 3)] == nth("e", 2)
    types = {t["start"]: t["type"] for t in analysis["types"]}
    assert types[nth("x", 0)] == "int"
    assert types[nth("x", 2)] == "str"
    assert types[nth("x", 4)] == "str"


def test_catch_variables_never_hide_another() -> None:
    source = "fn f() { e = 1\n try { throw Overflow } catch e { } }"
    with pytest.raises(torva.CompileError, match="line 2: e is already a variable"):
        torva.compile(source, bind=STD)
    after = "fn f() { try { throw Overflow } catch e { }\n return e }"
    with pytest.raises(torva.CompileError, match="line 2: undefined variable e"):
        torva.compile(after)


BREAK_CONTINUE = """
from host import log

fn first_negative(xs: list[int]) -> int {
    found = 0
    for x in xs {
        if x < 0 {
            found = x
            break
        }
    }
    return found
}

fn sum_odd(xs: list[int]) -> int {
    total = 0
    for x in xs {
        if x % 2 == 0 { continue }
        total = total + x
    }
    return total
}

fn while_loops() -> int {
    i = 0
    total = 0
    while true {
        i = i + 1
        if i > 10 { break }
        if i % 3 == 0 { continue }
        total = total + i
    }
    return total
}

fn nested() -> int {
    n = 0
    for a in [1, 2, 3] {
        for b in [1, 2, 3] {
            if b == 2 { break }
            n = n + 10
        }
        if a == 2 { continue }
        n = n + 1
    }
    return n
}

fn with_finally(xs: list[int]) {
    for x in xs {
        try {
            if x == 2 { continue }
            if x == 3 { break }
        } finally {
            log("finally " + str(x))
        }
    }
}
"""


def test_break_and_continue() -> None:
    logs: list[str] = []

    def log(message: str) -> None:
        logs.append(message)

    module = torva.Module.from_bytes(
        torva.compile(BREAK_CONTINUE, bind={"host": {"log": log}}).to_bytes()
    )

    async def main() -> list[object]:
        vm = torva.VirtualMachine(1, {**STD, "host": {"log": log}})
        return [
            await vm.run(module, "first_negative", [3, -2, -5]),
            await vm.run(module, "first_negative", [1]),
            await vm.run(module, "sum_odd", [1, 2, 3, 4, 5]),
            await vm.run(module, "while_loops"),
            await vm.run(module, "nested"),
            await vm.run(module, "with_finally", [1, 2, 3, 4]),
        ]

    assert asyncio.run(main()) == [-2, 0, 9, 37, 32, None]
    # continue and break leave the try through its finally; 4 never runs.
    assert logs == ["finally 1", "finally 2", "finally 3"]


@pytest.mark.parametrize("transfer", ["break", "continue", "return 1"])
@pytest.mark.parametrize("catch", ["", "catch { return 42 }"])
def test_throwing_finally_runs_once_on_control_transfer(
    transfer: str, catch: str
) -> None:
    logs: list[str] = []

    def log(message: str) -> None:
        logs.append(message)

    source = f"""
from host import log

fn run() -> int {{
    for i in [1] {{
        try {{
            {transfer}
        }} {catch} finally {{
            log("inner")
            quotient = 1 / 0
        }}
    }}
    return 0
}}
"""
    module = torva.compile(source, bind={**STD, "host": {"log": log}})

    async def main() -> None:
        vm = torva.VirtualMachine(1, {**STD, "host": {"log": log}})
        with pytest.raises(RuntimeError, match="division by zero"):
            await vm.run(module, "run")

    asyncio.run(main())
    assert logs == ["inner"]


def test_outer_try_catches_error_from_inner_finally() -> None:
    logs: list[str] = []

    def log(message: str) -> None:
        logs.append(message)

    source = """
from host import log

fn run() -> int {
    try {
        try {
            quotient = 1 / 0
            return 0
        } catch {
            return 1
        } finally {
            log("inner")
            quotient = 1 / 0
        }
    } catch {
        return 42
    } finally {
        log("outer")
    }
}
"""
    module = torva.compile(source, bind={**STD, "host": {"log": log}})

    async def main() -> object:
        vm = torva.VirtualMachine(1, {**STD, "host": {"log": log}})
        return await vm.run(module, "run")

    assert asyncio.run(main()) == 42
    assert logs == ["inner", "outer"]


MATH = """
from std import math

fn abs_int(x: int) -> int { return math.abs(x) }
fn abs_float(x: float) -> float { return math.abs(x) }
fn min_int(a: int, b: int) -> int { return math.min(a, b) }
fn max_mixed(a: int, b: float) -> float { return math.max(a, b) }
fn round(x: float) -> int { return math.round(x) }
fn round_int(x: int) -> int { return math.round(x) }
fn reuse(x: int) -> int {
    x = math.max(x, 10)
    x = math.min(5, x)
    return x
}
fn constants() -> list[float] { return [math.inf, -math.inf, math.pi, math.e] }
fn is_nan(x: float) -> bool { return math.is_nan(x) }
fn is_finite(x: float) -> bool { return math.is_finite(x) }
fn int_checks(x: int) -> list[bool] { return [math.is_nan(x), math.is_finite(x)] }
fn min_float(a: float, b: float) -> float { return math.min(a, b) }
fn max_float(a: float, b: float) -> float { return math.max(a, b) }
fn rounded(x: float) -> list[int] { return [math.floor(x), math.ceil(x), math.trunc(x)] }
fn rounded_int(x: int) -> list[int] { return [math.floor(x), math.ceil(x), math.trunc(x)] }
fn smallest(xs: list[float]) -> float {
    best = math.inf
    for x in xs { best = math.min(best, x) }
    return best
}
"""


@pytest.mark.parametrize(
    ("function", "args", "result"),
    [
        ("abs_int", (-7,), 7),
        ("abs_int", (7,), 7),
        ("abs_float", (-2.5,), 2.5),
        ("min_int", (4, -3), -3),
        ("min_int", (-3, 4), -3),
        ("max_mixed", (-7, -2.5), -2.5),
        ("max_mixed", (3, 2.5), 3.0),
        ("round", (2.5,), 3),
        ("round", (-2.5,), -3),
        ("round", (0.49999999999999994,), 0),
        ("round", (1.4,), 1),
        ("round_int", (7,), 7),
        ("reuse", (3,), 5),
        (
            "constants",
            (),
            [float("inf"), float("-inf"), 3.141592653589793, 2.718281828459045],
        ),
        ("is_nan", (float("nan"),), True),
        ("is_nan", (float("inf"),), False),
        ("is_nan", (1.5,), False),
        ("is_finite", (1.5,), True),
        ("is_finite", (float("inf"),), False),
        ("is_finite", (float("-inf"),), False),
        ("is_finite", (float("nan"),), False),
        ("int_checks", (3,), [False, True]),
        ("smallest", ([3.0, -1.5, 2.0],), -1.5),
        ("smallest", ([],), float("inf")),
        ("min_float", (1.0, 2.0), 1.0),
        ("max_float", (1.0, 2.0), 2.0),
        ("rounded", (2.5,), [2, 3, 2]),
        ("rounded", (-2.5,), [-3, -2, -2]),
        ("rounded", (-0.5,), [-1, 0, 0]),
        ("rounded", (3.0,), [3, 3, 3]),
        ("rounded_int", (7,), [7, 7, 7]),
    ],
)
def test_math(function: str, args: "tuple[torva.Value, ...]", result: object) -> None:
    module = torva.Module.from_bytes(torva.compile(MATH, bind=STD).to_bytes())
    assert run(module, function, *args) == result


@pytest.mark.parametrize("function", ["min_float", "max_float"])
@pytest.mark.parametrize(("a", "b"), [(float("nan"), 1.0), (1.0, float("nan"))])
def test_math_min_max_propagate_nan(function: str, a: float, b: float) -> None:
    result = run(torva.compile(MATH, bind=STD), function, a, b)
    assert isinstance(result, float) and math.isnan(result)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (float("nan"), 1.0, [False, False, False, True, False, False]),
        (1.0, float("nan"), [False, False, False, True, False, False]),
        (1.0, 2.0, [True, True, False, True, False, False]),
        (2.0, 1.0, [False, False, False, True, True, True]),
        (-0.0, 0.0, [False, True, True, False, True, False]),
        (float("inf"), float("inf"), [False, True, True, False, True, False]),
    ],
)
def test_float_comparisons(a: float, b: float, expected: list[bool]) -> None:
    module = torva.compile(
        "fn compare(a: float, b: float) -> list[bool] {"
        " return [a < b, a <= b, a == b, a != b, a >= b, a > b] }"
    )
    assert run(module, "compare", a, b) == expected


def test_math_round_overflow() -> None:
    with pytest.raises(RuntimeError, match="cannot convert"):
        run(torva.compile(MATH, bind=STD), "round", 1e300)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("fn f() { break }", "line 1: break outside a loop"),
        ("fn f() { continue }", "line 1: continue outside a loop"),
        (
            "fn f(xs: list[int]) { for x in xs { break\n x = 1 } }",
            "line 2: unreachable code",
        ),
        (
            "from std import math\nfn f() -> int { return math.sqrt(4) }",
            "line 2: math has no function sqrt",
        ),
        (
            "from std import math\nfn f() -> int { return math.min(1) }",
            "line 2: math.min takes 2 arguments, got 1",
        ),
        (
            'from std import math\nfn f() -> int { return math.abs("a") }',
            "line 2: math.abs takes numbers, not str",
        ),
        ("fn f() -> int { return math.abs(1) }", "line 1: undefined variable math"),
        (
            "from std import math\nfn f() -> float { return math.tau }",
            "line 2: math has no constant tau",
        ),
        (
            "from std import math\nfn f() -> float { return math.pi() }",
            "line 2: math has no function pi",
        ),
        (
            'from std import math\nfn f() -> bool { return math.is_nan("x") }',
            "line 2: math.is_nan takes numbers, not str",
        ),
    ],
)
def test_break_continue_and_math_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


DEFAULTS = """
from host import log
from std import task

fn greet(name: str, greeting: str = "hello", times: int = 1, ratio: float = 2, xs: list[int] = [], neg: int = -3) -> str {
    out = ""
    for i in [1, 2, 3] {
        if i > times { break }
        out = out + greeting + " " + name + " "
    }
    return out + str(ratio) + " " + str(len(xs)) + " " + str(neg)
}

fn main() -> str {
    log("a")
    log("b", 2)
    log("c", 3, "db")
    t = task.start(greet, "task")
    return greet("ann") + "|" + greet("bob", "hi", 2) + "|" + t.wait()
}
"""


def test_default_params() -> None:
    logged: list[tuple[str, int, str]] = []
    checked: list[list[object]] = []

    def log(message: str, level: int = 1, tag: str = "app") -> None:
        logged.append((message, level, tag))

    def check_log(message: torva.Arg, level: torva.Arg, tag: torva.Arg) -> None:
        checked.append([message.value, level.value, tag.value])

    module = torva.compile(
        DEFAULTS, bind={**STD, "host": {"log": log}}, checks={"host.log": check_log}
    )

    async def main() -> object:
        return await torva.VirtualMachine(1, {**STD, "host": {"log": log}}).run(
            module, "main"
        )

    assert (
        asyncio.run(main())
        == "hello ann 2.0 0 -3|hi bob hi bob 2.0 0 -3|hello task 2.0 0 -3"
    )
    # A host function's defaults come from Python, and checks see them.
    assert logged == [("a", 1, "app"), ("b", 2, "app"), ("c", 3, "db")]
    assert checked == [["a", 1, "app"], ["b", 2, "app"], ["c", 3, "db"]]


def test_default_param_errors() -> None:
    def bad_default(x: list[int] = [1]) -> None: ...  # noqa: B006

    with pytest.raises(
        torva.CompileError, match=re.escape("has a default for x Torva cannot use")
    ):
        torva.compile(
            "from host import bad_default", bind={"host": {"bad_default": bad_default}}
        )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "fn f(a: int = 1, b: int) { }",
            "line 1: f: b needs a default, since a before it has one",
        ),
        ('fn f(a: int = "x") { }', "line 1: f: the default of a must be int, not str"),
        ("fn f(a: list[int] = [1]) { }", "line 1: the default of a must be a literal"),
        ("fn f(a: int = b) { }", "line 1: the default of a must be a literal"),
        (
            "fn f(a: int, b: int = 0) { }\nfn g() { f() }",
            "line 2: f takes 1 to 2 arguments, got 0",
        ),
        (
            "fn f(a: int, b: int = 0) { }\nfn g() { f(1, 2, 3) }",
            "line 2: f takes 1 to 2 arguments, got 3",
        ),
    ],
)
def test_default_param_compile_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


def test_hosts_can_leave_out_defaulted_arguments() -> None:
    source = 'fn greet(name: str, greeting: str = "hi", ratio: float = 2, xs: list[int] = []) -> str {\n'
    source += (
        '    return greeting + " " + name + " " + str(ratio) + " " + str(len(xs))\n}'
    )
    compiled = torva.compile(source, bind=STD)
    assert '(defaults "hi" 2.0 list)' in compiled.to_text()

    async def main() -> list[object]:
        vm = torva.VirtualMachine(
            1,
            {
                **STD,
            },
        )
        results: list[object] = []
        for module in [
            compiled,
            torva.Module.from_text(compiled.to_text()),
            torva.Module.from_bytes(compiled.to_bytes()),
        ]:
            results.append(await vm.run(module, "greet", "ann"))
            results.append(await vm.function(module, "greet")("bob", "yo", 3))
        with pytest.raises(ValueError, match="greet takes 1 to 4 arguments, got 0"):
            await vm.run(compiled, "greet")
        return results

    assert asyncio.run(main()) == ["hi ann 2.0 0", "yo bob 3.0 0"] * 3


def test_host_call_checks_see_map_literals() -> None:
    seen: list[object] = []

    def put(values: dict[str, Any]) -> None: ...

    def check_put(values: torva.Arg) -> None:
        entries = values.entries or []
        seen.append([(k.value, v.type, v.literal, v.value) for k, v in entries])

    source = 'from host import put\nfn f(name: str) {\n put({"name": name, "n": 1})\n put({})\n}'
    torva.compile(
        source, bind={**STD, "host": {"put": put}}, checks={"host.put": check_put}
    )
    assert seen == [[("name", "str", False, None), ("n", "int", True, 1)], []]


COMPOUND = """
record Acc { total: float, n: int }

fn numbers() -> str {
    x = 10
    x += 5
    x -= 3
    x *= 2
    y = x
    y /= 5
    z = x
    z %= 5
    f = 1.5
    f += 1
    s = "a"
    s += "b" + "c"
    return str(x) + " " + str(y) + " " + str(z) + " " + str(f) + " " + s
}

fn entries() -> str {
    counts = {"a": 1}
    counts["a"] += 2
    xs = [1, 2, 3]
    xs[1] *= 10
    return str(counts["a"]) + " " + str(xs[1])
}

fn fields() -> float {
    a = Acc { total: 1.0, n: 0 }
    a.total += 2
    a.n += 1
    a.total *= 3
    return a.total + float(a.n)
}

fn key(calls: list[int]) -> str {
    calls.append(1)
    return "a"
}

fn holder(calls: list[int], acc: Acc) -> Acc {
    calls.append(1)
    return acc
}

// The target's object and key are evaluated once.
fn once() -> int {
    calls: list[int] = []
    m = {"a": 1}
    m[key(calls)] += 5
    acc = Acc { total: 0.0, n: 1 }
    holder(calls, acc).n += 1
    return len(calls) * 100 + m["a"] * 10 + acc.n
}
"""


def test_compound_assignment() -> None:
    module = torva.compile(COMPOUND)
    assert run(module, "numbers") == "24 4 4 2.5 abc"
    assert run(module, "entries") == "3 20"
    assert run(module, "fields") == 10.0
    assert run(module, "once") == 262


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("fn f() { x += 1 }", "line 1: undefined variable x"),
        ('fn f() { s = "a"\n s += 1 }', "line 2: cannot add str and int"),
        ("fn f() { x = 1\n x += 1.5 }", "line 2: x must be int, not float"),
        ("fn f() { 1 += 2 }", "line 1: cannot assign to this expression"),
        (
            'fn f(m: map[str, str]) { m["a"] -= 1 }',
            "line 1: cannot subtract str and int",
        ),
    ],
)
def test_compound_assignment_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


BITWISE = """
fn ops(a: int, b: int) -> list[int] {
    return [a & b, a | b, a ^ b, ~a, a << b, a >> b]
}
fn constants(a: int) -> list[int] {
    return [a & 3, 3 & a, a | 8, 8 | a, a ^ 1, 1 ^ a, a << 2, a >> 1]
}
fn even(x: int) -> bool { return x & 1 == 0 }
fn precedence() -> int { return 1 | 2 ^ 3 & 4 << 1 + 1 }
fn shl(a: int, n: int) -> int { return a << n }
fn shr(a: int, n: int) -> int { return a >> n }
fn negative() -> int { return 1 << -1 }
fn compound(x: int) -> list[int] {
    xs = [x]
    m = {"k": x}
    x &= 6
    x |= 1
    x ^= 2
    x <<= 3
    x >>= 1
    xs[0] <<= 4
    m["k"] >>= 1
    return [x, xs[0], m["k"]]
}
"""


def i64(x: int) -> int:
    """`x` wrapped to 64 bits, as Torva's shifts leave it."""
    return (x + 2**63) % 2**64 - 2**63


@pytest.mark.parametrize(("a", "b"), [(12, 3), (-12, 3), (0, 0), (2**62, 1)])
def test_bitwise(a: int, b: int) -> None:
    module = torva.compile(BITWISE)
    assert run(module, "ops", a, b) == [a & b, a | b, a ^ b, ~a, i64(a << b), a >> b]
    assert run(module, "constants", a) == [
        a & 3,
        3 & a,
        a | 8,
        8 | a,
        a ^ 1,
        1 ^ a,
        i64(a << 2),
        a >> 1,
    ]


def test_bitwise_precedence_and_compound() -> None:
    module = torva.compile(BITWISE)
    assert run(module, "even", 4) is True
    assert run(module, "even", 5) is False
    assert run(module, "precedence") == 1 | 2 ^ 3 & 4 << 1 + 1
    assert run(module, "compound", 13) == [28, 13 << 4, 13 >> 1]


@pytest.mark.parametrize(
    ("literal", "value"),
    [
        ("0xff", 255),
        ("0xFF", 255),
        ("0b1010", 10),
        ("0x0", 0),
        ("-0x10", -16),
        ("0x7fffffffffffffff", 2**63 - 1),
        ("0x8000000000000000", -(2**63)),
        ("0xffffffffffffffff", -1),
        ("0b" + "1" * 64, -1),
        ("0xf0 & 0x3c", 0x30),
    ],
)
def test_hex_and_binary_literals(literal: str, value: int) -> None:
    module = torva.compile(
        f"fn f(n: int = {literal.split()[0]}) -> int {{ return {literal} }}"
    )
    assert run(module, "f") == value


def test_float_exponents() -> None:
    module = torva.compile(
        "fn f(x: float = 1e3) -> list[float] {\n"
        "    return [x, 1e308, 1E3, 2e-3, 5e+2, 1.5e3, -1e3, 0e0, 1e309]\n"
        "}"
    )
    assert run(module, "f") == [1e3, 1e308, 1e3, 2e-3, 5e2, 1.5e3, -1e3, 0.0, math.inf]


@pytest.mark.parametrize(
    ("literal", "error"),
    [
        ("0x", "invalid hex literal 0x"),
        ("0b", "invalid binary literal 0b"),
        ("0b102", "invalid binary literal 0b102"),
        ("0xg1", "invalid hex literal 0xg1"),
        ("0b1_0", "invalid binary literal 0b1_0"),
        ("0x1ffffffffffffffff", "hex literal 0x1ffffffffffffffff is more than 64 bits"),
    ],
)
def test_invalid_hex_and_binary_literals(literal: str, error: str) -> None:
    with pytest.raises(torva.CompileError, match=f"line 1: {error}"):
        torva.compile(f"fn f() -> int {{ return {literal} }}")


@pytest.mark.parametrize(
    ("function", "a", "n", "result"),
    [
        ("shl", 1, 63, -(2**63)),
        ("shl", 1, 64, 0),
        ("shl", -1, 100, 0),
        ("shl", 3, 62, -(2**62)),
        ("shr", -8, 1, -4),
        ("shr", -1, 64, -1),
        ("shr", 8, 64, 0),
        ("shr", -5, 200, -1),
    ],
)
def test_shifts_lose_bits(function: str, a: int, n: int, result: int) -> None:
    assert run(torva.compile(BITWISE), function, a, n) == result


@pytest.mark.parametrize("function", ["shl", "shr"])
def test_negative_shifts_raise(function: str) -> None:
    with pytest.raises(RuntimeError, match="negative shift count"):
        run(torva.compile(BITWISE), function, 1, -1)
    with pytest.raises(RuntimeError, match="negative shift count"):
        run(torva.compile(BITWISE), "negative")


def test_negative_constant_shifts_are_refused_on_load() -> None:
    text = "(version 3) (func f (params int) (returns int) (registers 1)\n  (shr_int_const r0 r0 -1)\n  (ret r0))"
    with pytest.raises(ValueError, match="shifts by a negative constant"):
        torva.Module.from_text(text)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("fn f() -> int { return 1.5 & 1 }", "& needs int operands, not float and int"),
        (
            "fn f() -> int { return 1 << 2.0 }",
            "<< needs int operands, not int and float",
        ),
        ('fn f() -> str { return "a" | "b" }', "| needs int operands, not str and str"),
        ("fn f() -> int { return ~true }", "cannot apply ~ to bool"),
        ("fn f() { x = 1.5\n x &= 1 }", "& needs int operands, not float and int"),
    ],
)
def test_bitwise_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


def test_bitwise_format() -> None:
    assert torva.format(
        "fn f(a:int)->int{\n    a<<=1\n    return ~a&3|a>>1^a<<2\n}"
    ) == (
        "fn f(a: int) -> int {\n    a <<= 1\n    return ~a & 3 | a >> 1 ^ a << 2\n}\n"
    )


OPTIONALS = """
record Contact { name: str, email: str?, score: float? }

fn label(c: Contact) -> str { return c.name + " <" + (c.email ?? "none") + ">" }
fn has_email(c: Contact) -> bool { return c.email != nil }
fn same(c: Contact, email: str) -> bool { return c.email == email }
fn chain(a: str?, b: str?) -> str { return a ?? b ?? "neither" }
fn either(a: str?, b: str?) -> str? { return a ?? b }
fn score(c: Contact) -> float { return c.score ?? 0 }
fn make(email: str?) -> Contact { return Contact { name: "x", email: email, score: nil } }
fn reassign() -> int {
    x: int? = nil
    y = x ?? 5
    x = 3
    return y + (x ?? 0)
}
fn fallback(x: int? = nil) -> int { return x ?? -1 }
fn total() -> int {
    xs: list[int?] = [1, nil, 3]
    total = 0
    for x in xs { total += x ?? 100 }
    return total
}
fn calls(log: list[str]) -> str {
    log.append("called")
    return "right"
}
// The right side runs only for nil.
fn lazy(x: str?) -> int {
    log: list[str] = []
    y = x ?? calls(log)
    return len(log)
}
"""


def test_optional_types() -> None:
    compiled = torva.compile(OPTIONALS)
    ann: torva.Value = {"name": "Ann", "email": None, "score": 2}
    bo: torva.Value = {"name": "Bo", "email": "b@x", "score": None}
    # Optionals survive both formats.
    for module in (
        compiled,
        torva.Module.from_bytes(compiled.to_bytes()),
        torva.Module.from_text(compiled.to_text()),
    ):
        assert run(module, "label", ann) == "Ann <none>"
        assert run(module, "label", bo) == "Bo <b@x>"
        assert (run(module, "has_email", ann), run(module, "has_email", bo)) == (
            False,
            True,
        )
        assert run(module, "same", bo, "b@x") is True
        assert run(module, "chain", None, "b") == "b"
        assert run(module, "chain", None, None) == "neither"
        assert run(module, "either", None, None) is None
        assert (run(module, "score", ann), run(module, "score", bo)) == (2.0, 0.0)
        made = run(module, "make", None)
        assert isinstance(made, torva.Record) and made["email"] is None
        assert run(module, "reassign") == 8
        assert (run(module, "fallback"), run(module, "fallback", 4)) == (-1, 4)
        assert run(module, "total") == 104
        assert (run(module, "lazy", "a"), run(module, "lazy", None)) == (0, 1)
    assert "(email str?)" in compiled.to_text()
    with pytest.raises(ValueError, match="argument 0 of label"):
        run(compiled, "label", {"name": None, "email": None, "score": None})


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("fn f(x: str?) -> str { return x }", "line 1: f must return str, not str?"),
        ('fn f(x: str?) -> str { return x + "a" }', "line 1: cannot add str? and str"),
        (
            'fn f(x: str) -> str { return x ?? "a" }',
            "line 1: ?? needs an optional on its left, not str",
        ),
        (
            "fn f(x: str?) -> str { return x ?? 1 }",
            "line 1: the right side of ?? must be str, not int",
        ),
        (
            "fn f(x: str?) -> str { return x ?? nil }",
            "line 1: ?? needs a value on its right, not nil",
        ),
        (
            "fn f(x: int?) -> bool { return x < 1 }",
            "line 1: cannot compare int? and int",
        ),
        (
            "fn f(x: int?) -> bool { return x == 1.5 }",
            "line 1: cannot compare int? and float",
        ),
        ("fn f(x: int??) { }", "line 1: int? cannot be optional"),
        ("fn f(x: str?) -> int { return len(x) }", "line 1: len does not accept str?"),
        (
            "record A { n: int }\nfn f(a: A?) -> int { return a.n }",
            "line 2: A? has no field n",
        ),
        (
            "record A { n: int }\nfn f(a: A?, b: A?) -> bool { return a == b }",
            "line 2: cannot compare A? and A?",
        ),
        ("fn f(m: map[str?, int]) { }", "line 1: str? cannot be a map key"),
        ("fn f() { x = nil }", "line 1: cannot infer the type of x from nil"),
    ],
)
def test_optional_type_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


def test_records_compare_with_nil() -> None:
    module = torva.compile(
        "record A { n: int }\nfn f(a: A?) -> int { if a == nil { return 0 }\n return 1 }"
    )
    assert run(module, "f", None) == 0
    assert run(module, "f", {"n": 1}) == 1


def test_unwrap_is_verified() -> None:
    text = "(version 3) (func f (params str?) (returns int) (registers 2)\n  (unwrap r1 r0 int)\n  (ret r1))"
    with pytest.raises(ValueError, match="r0 is str\\?, not int or nil"):
        torva.Module.from_text(text)
    text = "(version 3) (func f (params str?) (returns str) (registers 2)\n  (unwrap r1 r0 str)\n  (ret r1))"
    module = torva.Module.from_text(text)
    assert run(module, "f", "a") == "a"
    with pytest.raises(RuntimeError, match="the value is nil"):
        run(module, "f", None)


class Person(torva.Record):
    name: str
    email: str | None


def test_optional_host_types() -> None:
    def find(email: str | None = None) -> str | None:
        return email

    source = (
        "from host import find\n"
        'fn f(p: Person) -> str { return (p.email ?? "-") + (find() ?? "!") + (find("y") ?? "?") }'
    )
    module = torva.compile(
        source, bind={**STD, "host": {"find": find}}, records=[Person]
    )
    assert "(email str?)" in module.to_text()
    assert "(import host.find (params str?) (returns str?))" in module.to_text()

    async def main() -> object:
        vm = torva.VirtualMachine(bind={**STD, "host": {"find": find}})
        return await vm.run(module, "f", Person(name="a", email=None))

    assert asyncio.run(main()) == "-!y"
    # Classes torva makes for declared records annotate optionals as T | None.
    checked: list[type[torva.Record]] = []

    def fetch[T: torva.Record](record: type[T]) -> list[T]: ...

    torva.compile(
        "from host import fetch\nrecord Row { a: str?, b: list[int?] }\nfn f() { rows = fetch[Row]() }",
        bind={"host": {"fetch": fetch}},
        checks={"host.fetch": checked.append},
    )
    assert checked[0].__annotations__ == {"a": str | None, "b": list[int | None]}


COMPLETING = """
from std import log

record Point { x: int, y: int }

fn make() -> Point { return Point { x: 1, y: 2 } }

fn f(points: list[Point], by: map[str, Point]) -> int {
    for i, p in points {
        p.@
    }
    q = make()
    total = q.x@
    log.@
    by.@
    by["a"].@
    not even = = valid
    if make().@
    total.@
    return 0
}

fn g(x: int) {
    x.@
"""


def test_complete() -> None:
    def at(n: int) -> "torva.Completion | None":
        parts = COMPLETING.split("@")
        text = "".join(parts[: n + 1]) + "".join(parts[n + 1 :])
        return torva.complete(text, len("".join(parts[: n + 1])), bind=STD)

    def names(n: int) -> tuple[str, list[str]] | None:
        found = at(n)
        if found is None:
            return None
        return found["of"], [m["name"] for m in found["members"]]

    # A record's fields, even mid-edit, with statements around it that
    # don't parse or compile.
    assert names(0) == ("Point", ["x", "y"])
    # The name being typed is replaced: `q.x` offers all of q's fields.
    assert names(1) == ("Point", ["x", "y"])
    assert names(2) == ("std.log", ["debug", "info", "warning", "error"])
    assert names(3) == ("map[str,Point]", ["has", "keys", "remove"])
    assert names(4) == ("Point", ["x", "y"])
    # In a statement that doesn't parse yet.
    assert names(5) == ("Point", ["x", "y"])
    assert names(6) == ("int", [])
    # In a function that isn't closed yet.
    assert names(7) == ("int", [])
    first = at(0)
    assert first is not None
    assert first["members"][0] == {"name": "x", "detail": "int", "kind": "field"}
    fourth = at(3)
    assert fourth is not None
    assert fourth["members"][1] == {
        "name": "keys",
        "detail": "keys() -> list[str]",
        "kind": "method",
    }


@pytest.mark.parametrize(
    "source",
    [
        "fn f() { x = 1 }",  # no dot
        'fn f() { x = "a.@" }',  # in a string
        "fn f() { // a.@\n}",  # in a comment
        "fn f() { y.@ }",  # undefined
    ],
)
def test_complete_nothing(source: str) -> None:
    offset = source.index("@") if "@" in source else len(source)
    assert torva.complete(source.replace("@", ""), offset) is None


def test_complete_host_records() -> None:
    class Account(torva.Record):
        id: int | None
        email: str | None

    def hook(new: list[Account]) -> None: ...

    source = "fn hook(new: list[Account]) {\n    new[0].\n}"
    found = torva.complete(
        source, source.index(".") + 1, exports={"hook": hook}, bind=STD
    )
    assert found is not None
    assert [(m["name"], m["detail"]) for m in found["members"]] == [
        ("id", "int?"),
        ("email", "str?"),
    ]


def test_analyze_finds_every_error() -> None:
    source = """from std import nothing

fn f() -> int {
    x = 1 + )
    y = "a" - 1
    return x + y
}

fn g() {
    z: int = "no"
    log.info(z)
    w = @
    undefined()
}
"""
    found = torva.analyze(source, bind=STD)
    assert [(e["line"], e["message"]) for e in found["errors"]] == [
        (1, "std has no nothing"),
        (4, "expected an expression, found ')'"),
        (5, "cannot subtract str and int"),
        (10, "z must be int, not str"),
        (11, "undefined variable log"),
        (12, "unexpected character '@'"),
        (13, "undefined function undefined"),
    ]


def test_analyze_errors_match_compile() -> None:
    source = "fn f() -> int {\n    return 1 + true\n}"
    with pytest.raises(torva.CompileError) as raised:
        torva.compile(source, bind=STD)
    [error] = torva.analyze(source, bind=STD)["errors"]
    assert f"line {error['line']}: {error['message']}" == str(raised.value)


def test_analyze_types() -> None:
    source = 'record P { x: int }\nfn f(p: P) -> str {\n    n = [2.5, p.x]\n    return "é" + str(n[0])\n}'
    found = torva.analyze(source, bind=STD)
    assert found["errors"] == []
    typed = {source[t["start"] : t["end"]]: t["type"] for t in found["types"]}
    assert typed["p"] == "P"
    assert typed["p.x"] == "int"
    assert typed["[2.5, p.x]"] == "list[float]"
    assert typed["n[0]"] == "float"
    # Offsets count characters, past the é.
    assert typed['"é" + str(n[0])'] == "str"
    assert typed["str(n[0])"] == "str"


def test_format() -> None:
    assert torva.format("fn f( x:int )->int{\n  return x*2 // twice\n}") == (
        "fn f(x: int) -> int {\n    return x * 2 // twice\n}\n"
    )
    with pytest.raises(torva.CompileError, match="line 1: expected"):
        torva.format("fn f( {")


def test_errors_say_where() -> None:
    source = """from std import nothing

fn f() {
    x = 1 + )
    y = "é" - 1
    z: int = "no"
    w = @
    undefined(1)
    if 3 { }
}

fn g() -> int { }
"""
    found = [
        (e["line"], source[e["start"] : e["end"]])
        for e in torva.analyze(source, bind=STD)["errors"]
        if e["start"] is not None
    ]
    assert found == [
        (1, "nothing"),
        (4, ")"),
        (5, '"é" - 1'),
        (6, '"no"'),
        (7, "@"),
        (8, "undefined(1)"),
        (9, "3"),
        (12, "g"),
    ]


def test_compile_error_says_where() -> None:
    source = "fn f() {\n    x: int = true\n}"
    with pytest.raises(torva.CompileError) as raised:
        torva.compile(source, bind=STD)
    error = raised.value
    assert (error.line, source[error.start : error.end]) == (2, "true")
    assert torva.CompileError("made").start is None


def test_complete_imports() -> None:
    def add_error(index: int, message: str) -> None: ...

    def query[T: torva.Record](record: type[T], sql: str) -> list[T]: ...

    host = {"add_error": add_error, "query": query}

    def names(source: str) -> tuple[str, list[tuple[str, str]]] | None:
        found = torva.complete(
            source.replace("@", ""), source.index("@"), bind={**STD, "host": host}
        )
        return found and (
            found["of"],
            [(m["name"], m["detail"]) for m in found["members"]],
        )

    assert names("from @") == (
        "libraries",
        [
            ("host", "namespace host"),
            ("std", "namespace std"),
            ("task", "namespace task"),
        ],
    )
    assert names("from std import @") == (
        "std",
        [
            ("log", "library std.log (log)"),
            ("math", "library std.math (math)"),
            ("task", "library std.task (task)"),
        ],
    )
    assert names("from host import @") == (
        "host",
        [
            ("add_error", "add_error(index: int, message: str)"),
            ("query", "query[T](sql: str) -> list[T]"),
        ],
    )
    # A library's members, for importing them by name.
    assert names("from std.task import @") == (
        "std.task",
        [("start", "start(function, ...args) -> task[T]")],
    )
    # What's imported already, here or in another import, isn't offered.
    assert names("from std import log\nfrom std import math, @") == (
        "std",
        [("task", "library std.task (task)")],
    )
    assert names("from host import add_error, qu@") == (
        "host",
        [("query", "query[T](sql: str) -> list[T]")],
    )
    # A whole import offers only libraries, and the namespaces they're in.
    assert names("import @") == (
        "libraries",
        [("std", "namespace std"), ("task", "library task (task)")],
    )
    assert names("import std.ma@") == (
        "std",
        [
            ("log", "library std.log (log)"),
            ("math", "library std.math (math)"),
            ("task", "library std.task (task)"),
        ],
    )


@pytest.mark.parametrize(
    "source",
    [
        "from@",  # still the keyword
        "from torva @",  # wants `import`
        "from host import add_error(@",  # a signature, which the host gives
        "from nope import @",  # no such library
        "from std import log\n@",  # past the import
        "import@",  # still the keyword
        "import task as @",  # a new name
        "import task\n@",  # past the import
    ],
)
def test_complete_imports_nothing(source: str) -> None:
    assert torva.complete(source.replace("@", ""), source.index("@")) is None


class Words:
    """A string language for tests: its words, and the record's name."""

    def complete(
        self,
        text: str,
        offset: int,
        record: str | None,
        index: int,
        named: Mapping[str, str | None],
    ) -> "list[torva.Suggestion]":
        word = text[:offset].split(" ")[-1]
        names = ["alpha", "beta", record or "none", f"arg{index}", *named]
        return [{"name": n, "kind": "keyword"} for n in names if n.startswith(word)]

    def highlight(
        self, text: str, record: str | None, index: int, named: Mapping[str, str | None]
    ) -> list[tuple[int, int, str] | tuple[int, int, str, str]]:
        parts: list[tuple[int, int, str] | tuple[int, int, str, str]] = []
        start = 0
        for word in text.split(" "):
            if word == "alpha":
                parts.append((start, start + len(word), "keyword"))
            if word in named:
                parts.append(
                    (start, start + len(word), "field", f"{word}: {named[word]}")
                )
            start += len(word) + 1
        # Outside the string: left out.
        parts.append((0, len(text) + 5, "keyword"))
        return parts


def test_complete_strings() -> None:
    def find(record: str, text: str, n: int) -> list[str]: ...

    def names(source: str) -> tuple[str, list[str]] | None:
        found = torva.complete(
            source.replace("@", ""),
            source.index("@"),
            bind={"host": {"find": find}},
            strings={"find": Words()},
        )
        return found and (found["of"], [m["name"] for m in found["members"]])

    assert names('fn f() { find("al@") }') == ("find string", ["alpha"])
    assert names('fn f() { find("é be@ta") }') == ("find string", ["beta"])
    assert names('fn f() { x = 1\n    find(1, "@') == (
        "find string",
        ["alpha", "beta", "none", "arg1"],
    )
    found = torva.complete('find("a@")'.replace("@", ""), 7, strings={"find": Words()})
    assert found is not None and found["members"][0] == {
        "name": "alpha",
        "detail": "",
        "kind": "keyword",
    }


@pytest.mark.parametrize(
    "source",
    [
        'fn f() { other("al@") }',  # no language for it
        'fn f() { find(["al@"]) }',  # in a list
        'fn f() { x.find("al@") }',  # a method
        'fn f() { find("a" + "al@") }',  # not the whole argument
        'fn f() { find("al")@ }',  # past the string
    ],
)
def test_complete_strings_nothing(source: str) -> None:
    found = torva.complete(
        source.replace("@", ""), source.index("@"), strings={"find": Words()}
    )
    assert found is None


def test_highlight() -> None:
    source = 'fn f() {\n    query[Account]("é alpha beta alpha")\n    other("alpha")\n}'
    found = torva.analyze(source, strings={"query": Words()}, bind=STD)["highlights"]
    assert [(source[h["start"] : h["end"]], h["kind"]) for h in found] == [
        ("alpha", "keyword"),
        ("alpha", "keyword"),
    ]


def test_string_language_errors_are_raised() -> None:
    class Broken:
        def complete(
            self,
            text: str,
            offset: int,
            record: str | None,
            index: int,
            named: Mapping[str, str | None],
        ) -> "list[torva.Suggestion]":
            raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        torva.complete('find("a")', 7, strings={"find": Broken()})


def test_host_libraries() -> None:
    def query(sql: str) -> int:
        return len(sql)

    def search(sql: str) -> int:
        return -len(sql)

    def select[T: torva.Record](record: type[T], sql: str) -> list[T]:
        return []

    host = {"db": {"query": query, "select": select}, "search": {"query": search}}
    source = """from db import query, select as pick
from search import query as find
from std import math as m

record Row { name: str }

fn main() -> int {
    return query("abc") + find("ab") + len(pick[Row]("x")) + m.abs(-1)
}
"""
    program = torva.compile(source, {**STD, **host})
    text = program.to_text()
    assert "(import db.query (params str) (returns int))" in text
    assert "(import search.query (params str) (returns int))" in text
    assert "(import db.select[Row] (params str str) (returns list[Row]))" in text

    async def main() -> "torva.Value":
        return await torva.VirtualMachine(bind={**STD, **host}).run(program, "main")

    assert asyncio.run(main()) == 2
    assert torva.format(source) == source

    checked: list[str] = []

    def check(sql: torva.Arg) -> None:
        assert isinstance(sql.value, str)
        checked.append(sql.value)

    torva.compile(source, {**STD, **host}, checks={"search.query": check})
    assert checked == ["ab"]

    class Language:
        def complete(
            self,
            text: str,
            offset: int,
            record: str | None,
            index: int,
            named: Mapping[str, str | None],
        ) -> "list[torva.Suggestion]":
            return [{"name": "from-search", "detail": "", "kind": "keyword"}]

    at = source.index('find("') + 6
    found = torva.complete(
        source, at, bind={**STD, **host}, strings={"search.query": Language()}
    )
    assert found is not None
    assert [m["name"] for m in found["members"]] == ["from-search"]

    libraries = torva.complete("from ", 5, bind=host)
    assert libraries is not None
    assert [m["name"] for m in libraries["members"]] == ["db", "search"]
    imported = torva.complete("from db import query\nfrom db import ", 36, bind=host)
    assert imported is not None
    assert [m["name"] for m in imported["members"]] == ["select"]


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("from os import task", "line 1: unknown library os"),
        (
            "from db import query\nfrom search import query",
            "line 2: query is already imported",
        ),
        ("from db import query as len", "line 1: len is a built-in function"),
        ("from db import nope", "line 1: db has no nope"),
        (
            "from db import query(sql: int) -> int",
            "line 1: query must be imported without a signature: the host gives it",
        ),
    ],
)
def test_host_library_errors(source: str, error: str) -> None:
    def query(sql: str) -> int: ...

    host = {"db": {"query": query}, "search": {"query": query}}
    with pytest.raises(torva.CompileError, match=error):
        torva.compile(source, {**STD, **host})


@pytest.mark.parametrize(
    ("namespace", "name", "error"),
    [
        ("db", "a.b", '"a.b" in db is not a name'),
        ("db", "my-query", '"my-query" in db is not a name'),
        ("db.", "foo", '"db." in bind is not a name'),
        ("", "foo", '"" in bind is not a name'),
    ],
)
def test_host_function_names(namespace: str, name: str, error: str) -> None:
    def foo(x: int) -> int:
        return x

    bind = {namespace: {name: foo}}
    with pytest.raises(ValueError, match=error):
        torva.VirtualMachine(bind=bind)
    with pytest.raises(ValueError, match=error):
        torva.compile("fn f() { }", bind)
    with pytest.raises(ValueError, match=error):
        torva.analyze("fn f() { }", bind=bind)
    # In a module, a name that isn't a namespace and a name is refused too;
    # `db.a.b` is `b` in namespace `db.a`.
    full = f"{namespace}.{name}"
    if full != "db.a.b":
        imported = f"(version 3) (import {full} (params int) (returns int))"
        with pytest.raises(ValueError, match=r"line 1: expected \(import NAME"):
            torva.Module.from_text(imported)


def test_bind_nests_namespaces() -> None:
    def discount(price: float) -> float:
        return price * 0.9

    bind = {"sales": {"pricing": {"discount": discount}, "m": torva.math}}
    source = (
        "from sales.pricing import discount\nimport sales.m\n"
        "fn f(p: float) -> int {\n    return m.floor(discount(p))\n}"
    )
    program = torva.compile(source, bind)

    async def main() -> object:
        return await torva.VirtualMachine(bind=bind).run(program, "f", 10.0)

    assert asyncio.run(main()) == 9


@pytest.mark.parametrize(
    ("bind", "error"),
    [
        (
            {"std": {"math": 1}},
            "std.math must be a function, a dict or a torva library",
        ),
        ({"log": print}, 'bind\\["log"\\] must be a dict or a torva library'),
    ],
)
def test_bind_values(bind: dict[str, object], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        torva.VirtualMachine(bind=bind)  # pyrefly: ignore[bad-argument-type]


def run_bound(
    source: str,
    bind: "Mapping[str, torva.Namespace | torva.Library]",
    modules: "Mapping[str, str] | None" = None,
) -> object:
    async def main() -> object:
        program = torva.compile(source, bind, modules=modules and modules.get)
        return await torva.VirtualMachine(bind=bind).run(program, "f")

    return asyncio.run(main())


def test_modules_share_host_imports() -> None:
    def query(sql: str) -> int:
        return len(sql)

    bind = {"db": {"query": query}}
    modules = {"sales": 'from db import query\nfn p() -> int { return query("ab") }'}
    # The module's `query` is renamed past the program's own.
    own = "from sales import p\nfn query() -> int { return 10 }\n"
    assert (
        run_bound(own + "fn f() -> int { return p() + query() }", bind, modules) == 12
    )
    # The program imports the same host function by another name.
    alias = "from sales import p\nfrom db import query as find\n"
    assert (
        run_bound(alias + 'fn f() -> int { return p() + find("abc") }', bind, modules)
        == 5
    )


def test_library_at_two_paths() -> None:
    bind = {"task": torva.task, "std": {"task": torva.task}}
    source = (
        "import task\nfrom std.task import start\nfn one() -> int { return 1 }\n"
        "fn f() -> int { return task.start(one).wait() + start(one).wait() }"
    )
    assert run_bound(source, bind) == 2


def test_library_member_is_not_redefined() -> None:
    with pytest.raises(
        torva.CompileError, match="line 2: function start already defined"
    ):
        torva.compile(
            "from std.task import start\nfn start(x: int) -> int { return x }", STD
        )


def test_module_errors_have_no_span() -> None:
    modules = {
        "a": "from sales import pricing\n\n\n\nfn g() -> int { return pricing.nope() }",
        "sales.pricing": "fn p() -> int { return 1 }",
    }
    errors = torva.analyze("from a import g", modules=modules.get)["errors"]
    assert errors[0] == {
        "line": None,
        "message": "a: line 5: module pricing has no function nope",
        "start": None,
        "end": None,
    }


def test_nested_namespaces_in_editors() -> None:
    def query(sql: str) -> int: ...

    bind = {"acme": {"db": {"query": query}}, "std": {"task": torva.task}}
    source = 'from acme.db import query\nfrom std.task import start\nfn f() -> int { return query("alpha") }'
    found = torva.analyze(source, bind=bind, strings={"acme.db.query": Words()})
    assert found["highlights"]
    hovers = {h["hover"] for h in found["hovers"]}
    assert "acme.db.query(sql: str) -> int" in hovers
    assert "start(function, ...args) -> task[T]" in hovers


def test_generic_optional_return() -> None:
    class User(torva.Record):
        name: str

    def get[T: torva.Record](record: type[T], id: int) -> T | None:
        return None

    bind = {"db": {"get": get}}
    source = (
        "from db import get\nfn f() -> str {\n"
        '    if get[User](1) == nil { return "none" }\n    return "some"\n}'
    )

    async def main() -> object:
        program = torva.compile(source, bind, records=[User])
        return await torva.VirtualMachine(bind=bind).run(program, "f")

    assert asyncio.run(main()) == "none"


def test_analyze_runs_checks() -> None:
    def find(text: str) -> int: ...

    def check(text: torva.Arg) -> None:
        if text.value != "ok":
            raise ValueError("not ok")

    source = 'from host import find\nfn f() -> int {\n    return find("no")\n}'
    [error] = torva.analyze(
        source, bind={**STD, "host": {"find": find}}, checks={"host.find": check}
    )["errors"]
    assert (error["line"], error["message"]) == (3, "host.find: not ok")
    assert source[error["start"] : error["end"]] == 'find("no")'


def test_backtick_strings() -> None:
    source = """fn query() -> str {
    return `
        SELECT name,
            size

        FROM Account
    `
}

fn raw() -> str { return `a "quoted" \\n` }

fn one() -> str { return `  kept  ` }

fn after() -> str {
    s = `two
lines`
    return s + 1
}
"""
    errors = torva.analyze(source, bind=STD)["errors"]
    # Lines after a string that spans them still count.
    assert [(e["line"], source[e["start"] : e["end"]]) for e in errors] == [
        (17, "s + 1")
    ]
    program = torva.compile(source.replace("s + 1", "s"))
    # The lines the backticks are on, and the indentation in common, go.
    assert run(program, "query") == "SELECT name,\n    size\n\nFROM Account"
    # No escapes.
    assert run(program, "raw") == 'a "quoted" \\n'
    assert run(program, "one") == "  kept  "
    assert run(program, "after") == "two\nlines"
    # The formatter leaves what's inside alone.
    assert torva.format(source) == source


def test_backtick_strings_unterminated() -> None:
    source = "fn f() -> str {\n    return `open\n}\n"
    errors = torva.analyze(source, bind=STD)["errors"]
    assert (2, "unterminated string") in [(e["line"], e["message"]) for e in errors]
    # Not that the `}` it runs past is missing.
    assert all("found 'end of file'" not in e["message"] for e in errors)


def test_complete_backtick_strings() -> None:
    def find(record: str, text: str, n: int) -> list[str]: ...

    def names(source: str) -> list[str] | None:
        found = torva.complete(
            source.replace("@", ""),
            source.index("@"),
            bind={"host": {"find": find}},
            strings={"find": Words()},
        )
        return found and [m["name"] for m in found["members"]]

    assert names("fn f() {\n    find(`\n        al@\n    `)\n}") == ["alpha"]
    # Not closed yet, to the end of the source.
    assert names("fn f() {\n    find(`\n        be@") == ["beta"]
    source = "fn f() {\n    find(`\n  é alpha beta\n`)\n}"
    found = torva.analyze(source, strings={"find": Words()}, bind=STD)["highlights"]
    assert [source[h["start"] : h["end"]] for h in found] == ["alpha"]


def test_interpolation() -> None:
    source = """record Point { x: int, y: int }

fn plain(name: str, n: int) -> str { return "hi ${name}, ${n + 1}!" }

fn values(p: Point, f: float, b: bool, o: str?) -> str {
    return "${p.x},${p.y} ${f} ${b} ${o ?? "none"} ${[1, 2]}"
}

fn nested(name: str) -> str { return "a ${"b ${name} c"} d" }

fn escaped() -> str { return "costs \\${1} or $5 {}" }

fn raw(rows: list[str]) -> str {
    return `
        total: ${len(rows)}
        ${rows[0]}
    `
}

fn braces() -> str { return "${{"a": 1}["a"]}" }
"""
    program = torva.compile(source, bind=STD)
    assert run(program, "plain", "ann", 2) == "hi ann, 3!"
    assert run(program, "nested", "x") == "a b x c d"
    assert run(program, "escaped") == "costs ${1} or $5 {}"
    assert run(program, "raw", ["first"]) == "total: 1\nfirst"
    assert run(program, "braces") == "1"
    # The formatter leaves strings alone, code in them too.
    assert torva.format(source) == source
    # Each piece of code has its type, for hover.
    types = {
        source[t["start"] : t["end"]]: t["type"]
        for t in torva.analyze(source, bind=STD)["types"]
    }
    assert types["name"] == "str"
    assert types["n + 1"] == "int"
    assert types["${n + 1}"] == "str"
    assert types['"hi ${name}, ${n + 1}!"'] == "str"


@pytest.mark.parametrize(
    ("code", "line", "found"),
    [
        ('fn f() -> str { return "a ${nope} b" }', 1, "nope"),
        ('fn f() -> str {\n    return `\n        ${1 + "x"}\n    `\n}', 3, '1 + "x"'),
        ('fn f() -> str { return "a ${1 2} b" }', 1, "2"),
        ('fn f() -> str { return "a ${} b" }', 1, ""),
        ('fn f() -> str { return "a ${1 @ 2} b" }', 1, "@"),
    ],
)
def test_interpolation_errors(code: str, line: int, found: str) -> None:
    [error] = torva.analyze(code)["errors"]
    assert (error["line"], code[error["start"] : error["end"]]) == (line, found)


def test_interpolation_unterminated() -> None:
    for code in [
        'fn f() -> str { return "a ${b" }',
        'fn f() -> str { return "a ${"b}" }',
    ]:
        errors = [e["message"] for e in torva.analyze(code)["errors"]]
        assert "unterminated string" in errors


def test_interpolated_strings_have_no_language() -> None:
    def find(record: str, text: str, n: int) -> list[str]: ...

    source = 'fn f(x: int) { find("alpha ${x} alpha") }'
    assert (
        torva.analyze(source, strings={"find": Words()}, bind=STD)["highlights"] == []
    )
    offset = source.index("alpha") + 2
    assert (
        torva.complete(
            source,
            offset,
            bind={**STD, "host": {"find": find}},
            strings={"find": Words()},
        )
        is None
    )


def test_types_of_bound_names() -> None:
    source = """fn f(new: list[str], old: map[int, bool]) -> int {
    total = 0
    for i, name in new {
        total += len(name)
    }
    for n, key in old.keys() { }
    try { throw "x" } catch problem { }
    return total
}
"""
    types = torva.analyze(source, bind=STD)["types"]
    found: dict[tuple[str, int], str] = {
        (source[t["start"] : t["end"]], t["start"]): t["type"] for t in types
    }

    def type_of(name: str, nth: int = 0) -> str:
        start = [m.start() for m in re.finditer(rf"\b{name}\b", source)][nth]
        return found[(name, start)]

    assert type_of("new") == "list[str]"
    assert type_of("old") == "map[int,bool]"
    assert type_of("total") == "int"
    assert type_of("i") == "int"
    assert type_of("name", 0) == "str"
    assert type_of("n") == "int"
    assert type_of("key") == "int"
    assert type_of("problem") == "error"


def test_named_arguments() -> None:
    source = """
fn greet(name: str, greeting: str = "hello", punctuation: str = "!") -> str {
    return "${greeting} ${name}${punctuation}"
}

fn all() -> list[str] {
    return [
        greet("ann"),
        greet(name: "bob"),
        greet("cy", punctuation: "?"),
        greet(punctuation: ".", name: "di", greeting: "hey"),
    ]
}
"""
    program = torva.compile(source, bind=STD)
    assert run(program, "all") == ["hello ann!", "hello bob!", "hello cy?", "hey di."]


def test_named_arguments_are_evaluated_in_order() -> None:
    def noted(x: int) -> int:
        seen.append(x)
        return x

    seen: list[int] = []
    source = """
from host import noted

fn pair(a: int, b: int) -> int { return a * 10 + b }

fn f() -> int { return pair(b: noted(1), a: noted(2)) }
"""
    program = torva.compile(source, bind={**STD, "host": {"noted": noted}})

    async def main() -> object:
        return await torva.VirtualMachine(bind={**STD, "host": {"noted": noted}}).run(
            program, "f"
        )

    assert asyncio.run(main()) == 21
    assert seen == [1, 2]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ('greet(nme: "x")', "greet has no parameter nme"),
        ('greet("x", name: "y")', "argument name is given twice"),
        ('greet(name: "x", name: "y")', "argument name is given twice"),
        ('greet(greeting: "x")', "greet needs argument name"),
        (
            'greet(name: "x", "y")',
            "an argument given in order can't follow one given by name",
        ),
        ("greet(name: 1)", "argument name of greet must be str, not int"),
        ('len(x: "a")', "x: only a function takes arguments by name"),
        ("[1].append(item: 2)", "item: only a function takes arguments by name"),
    ],
)
def test_named_argument_errors(call: str, message: str) -> None:
    source = f"""
fn greet(name: str, greeting: str = "hello") -> str {{ return greeting + name }}

fn f() {{
    x = {call}
}}
"""
    errors = [e["message"] for e in torva.analyze(source, bind=STD)["errors"]]
    assert message in errors, errors


def test_host_named_arguments() -> None:
    def find[T: torva.Record](
        record: type[T], text: str, **params: Any
    ) -> list[str]: ...

    # Its annotations may name what only type checkers know.
    async def find_now[T: torva.Record](
        record: type[T], text: str, **params: "torva.Value"
    ) -> list[str]:
        return [text, *(f"{k}={v!r}" for k, v in params.items())]

    class Row(torva.Record):
        name: str

    checked: list[object] = []

    def check(record: type[torva.Record], text: torva.Arg, **params: torva.Arg) -> None:
        checked.append(
            (record.__name__, text.value, {k: v.type for k, v in params.items()})
        )
        if "bad" in params:
            raise ValueError("no bad")

    source = """
from host import find

fn f(ids: list[int]) -> list[str] {
    found = find[Row]("x", least: 1, ids: ids, name: nil)
    found.append(find[Row](text: "y")[0])
    return found
}
"""
    program = torva.compile(
        source,
        bind={**STD, "host": {"find": find}},
        records=[Row],
        checks={"host.find": check},
    )
    assert checked == [
        ("Row", "x", {"least": "int", "ids": "list[int]", "name": "nil"}),
        ("Row", "y", {}),
    ]

    async def main() -> object:
        vm = torva.VirtualMachine(bind={**STD, "host": {"find": find_now}})
        return await vm.run(program, "f", [1, 2])

    assert asyncio.run(main()) == ["x", "least=1", "ids=[1, 2]", "name=None", "y"]
    # The check's errors are the call's.
    bad = source.replace("name: nil", "bad: 1")
    with pytest.raises(torva.CompileError, match="find\\[Row\\]: no bad"):
        torva.compile(
            bad,
            bind={"host": {"find": find}},
            records=[Row],
            checks={"host.find": check},
        )
    # Only with a check, and only for a host function.
    with pytest.raises(torva.CompileError, match="so checks needs one for it"):
        torva.compile(source, bind={**STD, "host": {"find": find}}, records=[Row])

    def export(x: int, **params: Any) -> int: ...

    with pytest.raises(torva.CompileError, match="which only a host function may"):
        torva.compile(
            "fn export(x: int) -> int { return x }", exports={"export": export}
        )
    # Completion shows it.
    found = torva.complete("from host import ", 17, bind={"host": {"find": find}})
    assert found is not None
    assert [m["detail"] for m in found["members"]] == [
        "find[T](text: str, **params) -> list[str]"
    ]


def test_complete_strings_sees_named_arguments() -> None:
    def find(text: str, **params: Any) -> list[str]: ...

    def names(source: str) -> list[str] | None:
        found = torva.complete(
            source.replace("@", ""),
            source.index("@"),
            bind={"host": {"find": find}},
            strings={"find": Words()},
        )
        return found and [m["name"] for m in found["members"]]

    assert names('fn f() { find("@", id: 1, other: [x[0]], z: {"k": 1}) }') == [
        "alpha",
        "beta",
        "none",
        "arg0",
        "id",
        "other",
        "z",
    ]
    # Not closed yet: to the end of its block, across lines.
    assert names('fn f() {\n    find("i@",\n        id: 1,\n') == ["id"]
    # Only the call's own.
    assert names(
        'fn f() { find("i@", g(inner: 1), id: 2) }\nfn g() { x: int = 1 }'
    ) == ["id"]


def test_highlight_hover() -> None:
    def find(text: str, **params: Any) -> list[str]: ...

    source = 'from host import find\nfn f(ids: list[int]) { find("alpha id ids", id: 1 + 2, ids: ids, broken: nope) }'
    found = torva.analyze(
        source, bind={**STD, "host": {"find": find}}, strings={"host.find": Words()}
    )["highlights"]
    # Each named argument's type, None where it has none.
    assert [(source[h["start"] : h["end"]], h.get("hover")) for h in found] == [
        ("alpha", None),
        ("id", "id: int"),
        ("ids", "ids: list[int]"),
    ]


def test_complete_strings_gets_named_types() -> None:
    def find(text: str, **params: Any) -> list[str]: ...

    class Types:
        def complete(
            self,
            text: str,
            offset: int,
            record: str | None,
            index: int,
            named: Mapping[str, str | None],
        ) -> "list[torva.Suggestion]":
            return [{"name": f"{name}={t}"} for name, t in named.items()]

    source = 'from host import find\nfn f() {\n    find(":@", id: 1, xs: [1.5], bad: nope)\n}'
    found = torva.complete(
        source.replace("@", ""),
        source.index("@"),
        bind={"host": {"find": find}},
        strings={"host.find": Types()},
    )
    assert found is not None
    assert [m["name"] for m in found["members"]] == [
        "id=int",
        "xs=list[float]",
        "bad=None",
    ]


def test_nested_finally_shares_all_cleanup_paths() -> None:
    seen: list[int] = []

    def note(value: int) -> None:
        seen.append(value)

    checked: list[object] = []
    body = "note(42)"
    for i in range(18):
        body = (
            f"try {{ if stop == {i} {{ return {i} }}; x{i} = {i} }}"
            f" finally {{ {body} }}; note(x{i})"
        )
    source = "from host import note\nfn f(stop: int) -> int { " + body + "; return 99 }"
    host = {"note": note}
    program = torva.compile(
        source, bind={**STD, "host": host}, checks={"host.note": checked.append}
    )
    assert len(program.to_bytes()) < 5_000
    assert len(checked) == 19

    async def main() -> None:
        vm = torva.VirtualMachine(1, {**STD, "host": host})
        assert await vm.run(program, "f", -1) == 99
        assert seen == [42, *range(18)]
        seen.clear()
        assert await vm.run(program, "f", 2) == 2
        assert seen == [42, 0, 1]

    asyncio.run(main())


def test_host_checks_run_once_even_during_type_inference() -> None:
    def note(value: int) -> int:
        return value

    checked: list[object] = []

    def check(value: torva.Arg) -> None:
        checked.append(value.value)

    source = "from host import note\nfn f() { xs = [note(1), note(2)] }"
    torva.compile(
        source, bind={**STD, "host": {"note": note}}, checks={"host.note": check}
    )
    assert checked == [1, 2]


def test_host_keywords_interleave_with_declared_arguments() -> None:
    seen: list[int] = []

    def note(value: int) -> int:
        seen.append(value)
        return value

    def sink(a: int, **extra: Any) -> int:
        return a + extra["first"]

    host = {"note": note, "sink": sink}
    source = """
from host import note, sink
fn f() -> int { return sink(first: note(1), a: note(2)) }
"""
    program = torva.compile(
        source, bind={**STD, "host": host}, checks={"host.sink": lambda *a, **kw: None}
    )

    async def main() -> object:
        return await torva.VirtualMachine(1, {**STD, "host": host}).run(program, "f")

    assert asyncio.run(main()) == 3
    assert seen == [1, 2]


def test_embedded_completion_requires_whole_argument() -> None:
    def complete_at(source: str) -> "torva.Completion | None":
        return torva.complete(
            source.replace("@", ""), source.index("@"), strings={"find": Words()}
        )

    assert complete_at('find("a@" + "b")') is None
    found = complete_at('find({"a": 1}, "a@")')
    assert found is not None
    assert [member["name"] for member in found["members"]] == ["alpha", "arg1"]


def test_hovers() -> None:
    class Account(torva.Record):
        id: int | None
        name: str

    def query[T: torva.Record](
        record: type[T], text: str, **params: Any
    ) -> list[T]: ...

    def check(
        record: type[torva.Record], text: torva.Arg, **params: torva.Arg
    ) -> None: ...

    source = """from host import query
record Row { name: str }

fn helper(x: int, label: str = "a", n: float = -1.5) -> Row {
    return Row { name: label }
}

fn f(accounts: list[Account]) -> Row {
    rows = query[Account]("x", id: 1)
    return helper(1)
}

fn broken() { x = nope }
"""
    found = torva.analyze(
        source,
        bind={**STD, "host": {"query": query}},
        records=[Account],
        checks={"host.query": check},
    )["hovers"]
    hovers = [(source[h["start"] : h["end"]], h["hover"]) for h in found if h["hover"]]
    host_query = "host.query[T](text: str, **params) -> list[T]"
    account = "record Account { id: int?, name: str }"
    row = "record Row { name: str }"
    helper = 'fn helper(x: int, label: str = "a", n: float = -1.5) -> Row'
    assert hovers == [
        ("query", host_query),
        ("Row", row),
        ("name", "Row.name: str"),
        ("helper", helper),
        ("Row", row),
        ("Row", row),
        ("name", "Row.name: str"),
        ("f", "fn f(accounts: list[Account]) -> Row"),
        ("Account", account),
        ("Row", row),
        ("query", host_query),
        ("Account", account),
        ("helper", helper),
        ("broken", "fn broken()"),
    ]


def test_hovers_after_dots() -> None:
    class Account(torva.Record):
        id: int | None
        name: str

    source = """from std import log
record Row { label: str, n: int }

fn f(accounts: list[Account], counts: map[str, int]) {
    for i, account in accounts {
        x = account.name
        row = Row { label: (account).name, n: account.id ?? 0 }
        y = row.label
        accounts.append(account)
        counts.keys()
        log.info(row.n)
    }
}
"""
    found = torva.analyze(source, records=[Account], bind=STD)["hovers"]
    hovers = [
        (source[h["start"] : h["end"]], h["hover"])
        for h in found
        if h["hover"] and not h["hover"].startswith(("record", "fn"))
    ]
    assert hovers == [
        ("log", "library std.log (log)"),
        ("label", "Row.label: str"),
        ("n", "Row.n: int"),
        ("name", "Account.name: str"),
        ("label", "Row.label: str"),
        ("name", "Account.name: str"),
        ("n", "Row.n: int"),
        ("id", "Account.id: int?"),
        ("label", "Row.label: str"),
        ("append", "append(item: Account)"),
        ("keys", "keys() -> list[str]"),
        ("info", "std.log.info(value)"),
        ("n", "Row.n: int"),
    ]


def test_definitions() -> None:
    class Account(torva.Record):
        name: str

    source = """record Row { name: str }

fn make(account: Account) -> Row {
    return Row { name: account.name }
}

fn f(account: Account) -> str {
    return make(account).name
}
"""
    found = torva.analyze(source, records=[Account], bind=STD)["hovers"]
    definitions = [
        (
            source[h["start"] : h["end"]],
            h["start"],
            h["definition"] and h["definition"]["start"],
        )
        for h in found
        if h["hover"]
    ]
    row, make, field = source.index("Row"), source.index("make"), source.index("name")
    assert definitions == [
        ("Row", row, row),
        ("name", field, field),
        ("make", make, make),
        ("Account", source.index("Account"), None),  # from the host
        ("Row", source.index("Row", row + 1), row),
        ("Row", source.index("Row { name: account"), row),
        ("name", source.index("name: account"), field),
        ("name", source.index(".name") + 1, None),  # the host's record's
        ("f", source.index("fn f") + 3, source.index("fn f") + 3),
        ("Account", source.rindex("Account"), None),
        ("make", source.rindex("make"), make),
        ("name", source.rindex("name"), field),
    ]


def test_variable_definitions() -> None:
    source = """fn f(xs: list[int], limit: int) -> int {
    total = 0
    for i, x in xs {
        if x > limit { total += x }
        seen = i
    }
    try { throw "x" } catch problem { log(problem) }
    return total + seen
}

fn g() -> int {
    total = 1
    return total
}
"""

    def nth(name: str, n: int) -> int:
        return [m.start() for m in re.finditer(rf"\b{name}\b", source)][n]

    found = torva.analyze(source, bind=STD)["hovers"]
    definitions: dict[tuple[str, int], int] = {
        (source[h["start"] : h["end"]], h["start"]): h["definition"]["start"]
        for h in found
        if h["hover"] is None and h["definition"] is not None
    }
    # Each use, and each binding after the first, is where it's first bound.
    for name, uses, first in [
        ("xs", [0, 1], 0),
        ("limit", [0, 1], 0),
        ("total", [0, 1, 2], 0),
        ("i", [0, 1], 0),
        ("x", [0, 1, 2], 0),
        ("seen", [0, 1], 0),
        ("problem", [0, 1], 0),
    ]:
        for use in uses:
            assert definitions[(name, nth(name, use))] == nth(name, first), (name, use)
    # Each function's own: g's total is g's.
    assert definitions[("total", nth("total", 4))] == nth("total", 3)
    # Not function or record names, which have their own.
    assert ("f", 3) not in definitions


RECORD_AS_A_NAME = """
record Contact { first_name: str, record: int }

fn display(record: Contact) -> str {
    return record.first_name + "${record.record}"
}

fn more() -> list[Contact] {
    records: list[Contact] = []
    for record in [Contact { first_name: "Bob", record: 2 }] {
        records.append(record)
    }
    return records
}

fn f() -> str {
    record = Contact { first_name: "Ada", record: 1 }
    records = [record]
    for r in more() {
        records.append(r)
    }
    out = ""
    for r in records {
        out += display(r) + " "
    }
    return out
}
"""


def test_record_is_a_name_but_where_it_declares_one() -> None:
    module = torva.compile(RECORD_AS_A_NAME)
    assert run(module, "f") == "Ada1 Bob2 "
    # Its editor tree: `record` is a keyword only before a record's name.
    analysis = torva.analyze(RECORD_AS_A_NAME)
    assert analysis["errors"] == []
    types = {
        (t["start"], RECORD_AS_A_NAME[t["start"] : t["end"]]): t["type"]
        for t in analysis["types"]
    }
    assert types[(RECORD_AS_A_NAME.index("record: Contact"), "record")] == "Contact"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("record", "line 1: expected a name"),
        ("record {", "line 1: expected a name"),
        ("fn f() { record Contact { } }", "line 1: expected"),
    ],
)
def test_record_declarations_still_need_a_name(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


JOIN = """
record Contact { first_name: str?, last_name: str? }

fn display(c: Contact) -> str {
    return [c.first_name, c.last_name].join(" ")
}

fn names() -> str {
    out = ""
    for c in [
        Contact { first_name: "Ada", last_name: "Paxton" },
        Contact { first_name: nil, last_name: "Smith" },
        Contact { first_name: "", last_name: nil },
        Contact { first_name: "Cy", last_name: "" },
    ] {
        out += "[" + display(c) + "]"
    }
    return out
}

fn words(separator: str) -> str {
    // The separator's own variable can take the result.
    separator = ["a", "", "b", "c"].join(separator)
    return separator
}

fn none() -> str {
    nothing: list[str] = []
    return "[" + nothing.join(", ") + "]"
}
"""


def test_join() -> None:
    module = torva.Module.from_bytes(torva.compile(JOIN).to_bytes())
    # Nil and empty items are left out, and so is their separator.
    assert run(module, "names") == "[Ada Paxton][Smith][][Cy]"
    assert run(module, "words", ", ") == "a, b, c"
    assert run(module, "none") == "[]"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ('fn f() -> str { return [1, 2].join(",") }', "list[int] has no method join"),
        (
            'fn f() -> str { return ["a"].join(1) }',
            "the separator must be str, not int",
        ),
        ('fn f() -> str { return ["a"].join() }', "join takes 1 arguments, got 0"),
    ],
)
def test_join_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, bind=STD)


def test_join_is_completed_on_lists_of_text() -> None:
    def methods(source: str) -> list[str]:
        found = torva.complete(source, len(source), bind=STD)
        assert found is not None
        return [m["name"] for m in found["members"]]

    assert "join" in methods('fn f() { xs = ["a"]\n xs.')
    assert "join" not in methods("fn f() { xs = [1]\n xs.")


SALES = {
    "sales.pricing": """\
record Quote { item: str, price: float }

fn discount(price: float, percent: int) -> float {
    return price - price * float(percent) / 100.0
}

fn quote(item: str, price: float) -> Quote {
    return Quote { item: item, price: rounded(price) }
}

fn rounded(x: float) -> float {
    return float(int(x * 100.0)) / 100.0
}
""",
    "sales.tax": """\
from sales.pricing import rounded

fn with_tax(price: float) -> float {
    return rounded(price * 1.1)
}
""",
}


def torva_run(program: torva.Module, function: str, bind: Mapping[str, Any]) -> object:
    async def main() -> object:
        return await torva.VirtualMachine(bind={**STD, **bind}).run(program, function)

    return asyncio.run(main())


def modules_of(sources: Mapping[str, str], asked: list[str] | None = None):
    def modules(path: str) -> str | None:
        if asked is not None:
            asked.append(path)
        return sources.get(path)

    return modules


def test_modules_link_into_the_program() -> None:
    asked: list[str] = []
    program = torva.compile(
        """\
from sales.pricing import discount, quote, Quote
from sales import tax

fn rounded(x: float) -> float {
    return x
}

fn total(price: float) -> float {
    q: Quote = quote("hat", discount(price, 10))
    return tax.with_tax(q.price) + rounded(0.001)
}
""",
        modules=modules_of(SALES, asked),
    )
    assert run(program, "total", 20.0) == pytest.approx(19.801)
    # One module: the program's own functions keep their names, and the
    # modules' are named by their paths.
    assert "total" in program.functions and "rounded" in program.functions
    assert "sales.pricing.discount" in program.functions
    assert "sales.tax.with_tax" in program.functions
    # Asked about each path once, and never about the host's or Torva's.
    assert sorted(asked) == sorted(set(asked))
    assert not any(p.split(".")[0] in ("torva", "host") for p in asked)


def test_modules_records_and_host_imports() -> None:
    logged: list[str] = []

    def shout(text: str) -> str:
        logged.append(text)
        return text.upper()

    sources = {
        "util": """\
from host import shout

record Pair { a: str, b: str }

fn pair(a: str, b: str) -> Pair {
    return Pair { a: shout(a), b: b }
}
""",
    }
    program = torva.compile(
        """\
from host import shout
from util import pair, Pair as Two

record Pair { x: int }

fn main() -> str {
    p: Two = pair("x", "y")
    q = Pair { x: 1 }
    return shout(p.a + p.b) + str(q.x)
}
""",
        bind={"host": {"shout": shout}},
        modules=modules_of(sources),
    )
    assert torva_run(program, "main", {"host": {"shout": shout}}) == "XY1"
    assert logged == ["x", "Xy"]


def test_the_host_comes_first() -> None:
    def query(sql: str) -> str:
        return "host:" + sql

    asked: list[str] = []
    program = torva.compile(
        'from db import query\nfn main() -> str { return query("x") }',
        bind={"db": {"query": query}},
        modules=modules_of({"db": "fn query(sql: str) -> str { return sql }"}, asked),
    )
    assert torva_run(program, "main", {"db": {"query": query}}) == "host:x"
    assert asked == []
    with pytest.raises(
        torva.CompileError,
        match="line 1: unknown library db.helpers",
    ):
        torva.compile(
            "from db.helpers import f\nfn main() { }",
            bind={"db": {"query": query}},
            modules=modules_of({"db.helpers": "fn f() { }"}),
        )


@pytest.mark.parametrize(
    ("source", "sources", "message"),
    [
        (
            "from nope import f\nfn main() { }",
            {},
            "line 1: unknown library nope",
        ),
        (
            "from sales.pricing import nope\nfn main() { }",
            SALES,
            "line 1: module sales.pricing has no nope",
        ),
        (
            "from a import f\nfn main() { }",
            {"a": "from b import g\nfn f() { }", "b": "from a import f\nfn g() { }"},
            "modules import each other: a -> b -> a",
        ),
        (
            "from a import f\nfn main() { }",
            {"a": "fn f() { return x }"},
            "a: line 1: undefined variable x",
        ),
        (
            "from a import f\nfn main() -> int { return f(1) }",
            {"a": "fn f() -> int { return 1 }"},
            "line 2: a.f takes 0 arguments, got 1",
        ),
        (
            "from a import b\nfn main() { }",
            {"a": "fn b() { }", "a.b": "fn c() { }"},
            "a.b is ambiguous",
        ),
        (
            "from a import m\nfn main() { m.nope() }",
            {"a.m": "fn f() { }"},
            "module m has no function nope",
        ),
        (
            "from a import f(x: int)\nfn main() { }",
            {"a": "fn f(x: int) { }"},
            "f must be imported without a signature: the host gives it",
        ),
    ],
)
def test_module_errors(source: str, sources: dict[str, str], message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source, modules=modules_of(sources), bind=STD)


def test_module_records_are_shown_by_path() -> None:
    sources = {
        "sales": "record Item { name: str }\nfn price(i: Item) -> float {\n    return 1.0\n}\n",
        "stock": 'record Item { sku: str }\nfn item() -> Item {\n    return Item { sku: "h" }\n}\n',
    }
    program = torva.compile(
        "from sales import Item as Sale\nfrom stock import item\n"
        "record Item { x: int }\nfn main() -> str {\n    return item().sku\n}\n",
        modules=modules_of(sources),
    )
    records = [l for l in program.to_text().splitlines() if l.startswith("(record")]
    assert records == [
        "(record Item (x int))",
        "(record sales.Item (name str))",
        "(record stock.Item (sku str))",
    ]
    assert run(program, "main") == "h"
    with pytest.raises(
        torva.CompileError,
        match=r"argument i of sales\.price must be sales\.Item, not stock\.Item",
    ):
        torva.compile(
            "from sales import price\nfrom stock import item\n"
            "fn main() -> float {\n    return price(item())\n}\n",
            modules=modules_of(sources),
        )


def test_analysis_with_modules() -> None:
    source = """\
from sales.pricing import quote, discount, Quote
from sales.nothing import x
fn main() -> str {
    q: Quote = quote("hat", discount(1.0, "10"))
    p: Quote = quote("cap", 2.0)
    x()
    return p.item
}
"""
    found = torva.analyze(source, modules=SALES.get, bind=STD)
    # Using the import that failed adds no error of its own.
    assert [(e["line"], e["message"]) for e in found["errors"]] == [
        (2, "unknown library sales.nothing"),
        (4, "argument percent of sales.pricing.discount must be int, not str"),
    ]
    start = found["errors"][0]["start"]
    assert source[start : found["errors"][0]["end"]] == "x"
    hovers = {source[h["start"] : h["end"]]: h["hover"] for h in found["hovers"]}
    assert hovers["quote"] == "fn quote(item: str, price: float) -> sales.pricing.Quote"
    assert hovers["Quote"] == "record Quote { item: str, price: float }"
    # In the import, by path.
    imported = {
        source[h["start"] : h["end"]]: h["hover"]
        for h in found["hovers"]
        if h["start"] < source.index("\n")
    }
    # So are their fields, read or set.
    fields = """\
from sales.pricing import Quote
fn main() -> str {
    q = Quote { item: "cap", price: 2.0 }
    return q.item
}
"""
    item = SALES["sales.pricing"].index("item")
    field = {"start": item, "end": item + len("item"), "module": "sales.pricing"}
    hovered = [
        (h["hover"], h["definition"])
        for h in torva.analyze(fields, modules=SALES)["hovers"]
        if fields[h["start"] : h["end"]] == "item"
    ]
    assert hovered == [("sales.pricing.Quote.item: str", field)] * 2
    # Records and functions imported by name are defined in the module too.
    at = SALES["sales.pricing"].index("Quote")
    assert next(
        h["definition"]
        for h in found["hovers"]
        if source[h["start"] : h["end"]] == "Quote"
    ) == {"start": at, "end": at + len("Quote"), "module": "sales.pricing"}
    assert imported == {
        "quote": "fn sales.pricing.quote(item: str, price: float) -> sales.pricing.Quote",
        "discount": "fn sales.pricing.discount(price: float, percent: int) -> float",
        "Quote": "record sales.pricing.Quote { item: str, price: float }",
    }
    assert "sales.pricing.Quote" in {t["type"] for t in found["types"]}
    completion = torva.complete(
        source, source.index("p.item") + 2, modules=SALES.get, bind=STD
    )
    assert completion is not None
    assert completion["of"] == "sales.pricing.Quote"
    assert [m["name"] for m in completion["members"]] == ["item", "price"]
    # Without modules, they're unknown libraries.
    assert torva.analyze(source, bind=STD)["errors"][0]["message"] == (
        "unknown library sales.pricing"
    )


def test_imports_complete_to_modules() -> None:
    def query(q: str) -> list[int]: ...

    def names(source: str) -> list[str] | None:
        found = torva.complete(
            source, len(source), bind={**STD, "db": {"query": query}}, modules=SALES
        )
        return found and [m["name"] for m in found["members"]]

    assert names("from ") == ["db", "std", "task", "sales"]
    assert names("from sales.") == ["pricing", "tax"]
    assert names("from sales.ta") == ["pricing", "tax"]
    assert names("from sales import ") == ["pricing", "tax"]
    assert names("from sales.pricing import discount, ") == [
        "Quote",
        "quote",
        "rounded",
    ]
    found = torva.complete("from sales.pricing import ", 26, modules=SALES)
    assert found is not None
    assert {m["name"]: (m["kind"], m["detail"]) for m in found["members"]}["quote"] == (
        "function",
        "fn quote(item: str, price: float) -> Quote",
    )
    # The host's libraries have no modules in them.
    assert names("from db.") is None
    # A function of the path can't list them.
    assert names_of(torva.complete("from ", 5, modules=SALES.get)) == []
    # A mapping works wherever a function does.
    program = torva.compile(
        "from sales.tax import with_tax\nfn main() -> float {\n"
        "    return with_tax(10.0)\n}\n",
        modules=SALES,
    )
    assert run(program, "main") == 11.0


def test_module_imported_whole_completes() -> None:
    source = """\
from sales import pricing
fn main() -> float {
    return pricing.di
}
"""
    at = source.index("pricing.di") + len("pricing.")
    found = torva.complete(source, at, modules=SALES, bind=STD)
    assert found is not None
    assert found["of"] == "sales.pricing"
    assert [(m["name"], m["detail"]) for m in found["members"]] == [
        ("discount", "fn discount(price: float, percent: int) -> float"),
        ("quote", "fn quote(item: str, price: float) -> Quote"),
        ("rounded", "fn rounded(x: float) -> float"),
    ]
    # Hovering over the function names it by path.
    hovers = {
        (source[h["start"] : h["end"]], h["hover"])
        for h in torva.analyze(source, modules=SALES, bind=STD)["hovers"]
    }
    assert (
        "di",
        "fn sales.pricing.discount(price: float, percent: int) -> float",
    ) not in hovers
    called = source.replace("pricing.di", "pricing.discount(1.0, 10)")
    hovers = {
        (called[h["start"] : h["end"]], h["hover"])
        for h in torva.analyze(called, modules=SALES)["hovers"]
    }
    assert (
        "discount",
        "fn sales.pricing.discount(price: float, percent: int) -> float",
    ) in hovers
    # It's defined in the module, which go-to-definition can open.
    pricing = SALES["sales.pricing"]
    definitions = {
        called[h["start"] : h["end"]]: h["definition"]
        for h in torva.analyze(called, modules=SALES)["hovers"]
    }
    at = pricing.index("discount")
    assert definitions["discount"] == {
        "start": at,
        "end": at + len("discount"),
        "module": "sales.pricing",
    }
    assert definitions["pricing"] == {"start": 0, "end": 0, "module": "sales.pricing"}
    # With the modules' sources, for an editor to show them.
    assert torva.analyze(called, modules=SALES)["modules"] == {"sales.pricing": pricing}
    assert torva.analyze("fn main() { }")["modules"] == {}
    main = definitions["main"]
    assert main is not None and main["module"] is None
    # So does the module, where it's imported and used.
    named = [
        h["start"]
        for h in torva.analyze(called, modules=SALES)["hovers"]
        if h["hover"] == "module sales.pricing"
    ]
    assert named == [called.index("pricing"), called.index("pricing.")]
    renamed = called.replace("import pricing", "import pricing as p").replace(
        "pricing.discount", "p.discount"
    )
    found = torva.analyze(renamed, modules=SALES)
    named = [
        renamed[h["start"] : h["end"]]
        for h in found["hovers"]
        if h["hover"] == "module sales.pricing"
    ]
    assert named == ["pricing", "p", "p"]
    # Mid-edit, right after the dot.
    half = "from sales import pricing\nfn main() {\n    pricing.\n}\n"
    found = torva.complete(half, half.index("pricing.\n") + 8, modules=SALES)
    assert found is not None and found["of"] == "sales.pricing"
    # A variable with its name is the variable.
    shadowed = """\
from sales import pricing
fn main() -> str {
    pricing = "x"
    return pricing.
}
"""
    found = torva.complete(shadowed, shadowed.rindex("pricing.") + 8, modules=SALES)
    assert found is not None and found["of"] == "str"


def names_of(found: object) -> list[str]:
    assert isinstance(found, dict)
    return [m["name"] for m in found["members"]]


def test_runtime_errors_name_module_functions_by_path() -> None:
    # A loop keeps it from being inlined, which would put the error in main.
    sources = {
        "a.b": """\
fn first(xs: list[int]) -> int {
    for x in xs { }
    return xs[0]
}
"""
    }
    program = torva.compile(
        "from a.b import first\nfn main() -> int {\n    return first([])\n}\n",
        modules=modules_of(sources),
    )
    assert "(func a.b.first (params" in program.to_text()
    for loaded in (
        program,
        torva.Module.from_text(program.to_text()),
        torva.Module.from_bytes(program.to_bytes()),
    ):
        with pytest.raises(RuntimeError, match=r"a\.b\.first line 3: "):
            run(loaded, "main")


def test_what_modules_raises_is_raised() -> None:
    def modules(path: str) -> str | None:
        raise KeyError(path)

    with pytest.raises(KeyError, match="lib"):
        torva.compile("from lib import f\nfn main() { }", modules=modules)


def test_without_modules_imports_are_the_hosts() -> None:
    with pytest.raises(
        torva.CompileError, match="line 1: unknown library sales.pricing"
    ):
        torva.compile("from sales.pricing import discount\nfn main() { }")
