import asyncio
import os
import re
import threading
import time
from pathlib import Path

import pytest

import torva

EXAMPLES = Path(__file__).parent.parent / "examples"


def example(name: str) -> torva.Module:
    return torva.compile((EXAMPLES / name).read_text())


def run(
    program: torva.Module, function: str, *args: torva.Value, workers: int | None = None
) -> object:
    async def main() -> object:
        return await torva.VirtualMachine(program, workers=workers).run(function, *args)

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
    program = torva.compile("""
        from torva import task

        fn compare(a: int, b: int) -> bool {
            return (a < b) == true && a <= b && !(a > b) && !(a >= b) && a != b
        }
        fn math(a: int) { return -a * 3 + a / 2 - a % 4 }
        fn either(a: bool, b: bool) { return a || b }
        fn nothing() { }
        fn square(x: int) { return x * x }
        fn both(x: int) {
            t = task.start(square, x)
            task.start(square, x)
            return t.wait()
        }
    """)
    assert run(program, "compare", 1, 2) is True
    assert run(program, "compare", 2, 1) is False
    assert run(program, "math", 7) == -21
    assert run(program, "either", False, True) is True
    assert run(program, "either", True, False) is True
    assert run(program, "nothing") is None
    assert run(program, "both", 7) == 49


def test_task_annotations() -> None:
    program = torva.compile("""
        from torva import task

        fn square(x: int) { return x * x }
        fn collect(a: task[int], b: task[int]) -> int { return a.wait() + b.wait() }
        fn main(x: int) {
            t: task[int] = task.start(square, x)
            return collect(t, task.start(square, x + 1))
        }
    """)
    assert run(program, "main", 3) == 25


def test_constant_operands() -> None:
    program = torva.compile("""
        fn ops(x: int) {
            return str(x + 1) + str(x - 1) + str(2 * x) + str(x / 2) + str(x % 3) +
                str(x < 5) + str(5 < x) + str(x <= 5) + str(x >= 5) + str(x == 5) +
                str(1 - x) + str(x / 0.5)
        }
        fn overflow(x: int) { return x + 1 }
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
from torva import task

fn twice(x: int) -> int { return double(x) }
fn main(x: int) {
    log("start " + str(x))
    a = task.start(twice, x)
    b = task.start(twice, x + 1)
    return a.wait() + b.wait()
}
fn caught() {
    try { return fail(3) } catch HostError { return -1 }
}
fn uncaught() { return fail(4) }
fn bad_type() { return wrong() }
fn parallel(x: int) {
    a = task.start(double, x)
    b = task.start(double, x + 1)
    return a.wait() + b.wait()
}
fn waits() {
    try { return forever() } catch Interrupted { return 7 }
}
"""


def test_python_functions() -> None:
    program = torva.compile(HOST, PYTHON)
    assert program.to_text().startswith(
        "(import log (params str) (returns nil))\n(import double"
    )

    async def main() -> list[object]:
        vm = torva.VirtualMachine(program, functions=PYTHON)
        results: list[object] = [
            await vm.run("main", 5),
            await vm.run("caught"),
            await vm.run("parallel", 5),
        ]
        for name in ("uncaught", "bad_type"):
            with pytest.raises(RuntimeError) as error:
                await vm.run(name)
            results.append(str(error.value))
        waiting = vm.run("waits")
        await asyncio.sleep(0.05)
        vm.interrupt()
        results.append(await waiting)
        return results

    LOG.clear()
    assert asyncio.run(main()) == [
        22,
        -1,
        22,
        "uncaught line 15: fail raised ValueError: bad 4",
        "bad_type line 16: wrong returned str, not int",
        7,
    ]
    # Plain functions run in the event loop's thread pool, not on its thread.
    assert LOG[0][0] == "start 5" and LOG[0][1] != threading.current_thread().name


def test_python_function_errors() -> None:
    with pytest.raises(
        torva.CompileError, match="line 1: host function log needs a signature"
    ):
        torva.compile("from host import log")

    def untyped(x):
        return x

    with pytest.raises(torva.CompileError, match="needs parameter x annotated"):
        torva.compile("from host import untyped", {"untyped": untyped})
    with pytest.raises(
        ValueError, match="imports log, but no Python function was given"
    ):
        torva.VirtualMachine(torva.compile(HOST, PYTHON))


LIMITED = """
from host import double(x: int) -> int, sleepy(x: int) -> int
from torva import task

fn spin() { while true { } }
fn guarded() {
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
fn nap(x: int) { return sleepy(x) }
"""


async def sleepy(x: int) -> int:
    await asyncio.sleep(1)
    return x


def test_limits() -> None:
    program = torva.compile(LIMITED)

    async def main() -> list[str]:
        vm = torva.VirtualMachine(
            program,
            functions={"double": double, "sleepy": sleepy},
            fuel=100_000,
            memory=1_000_000,
            tasks=10,
            host_times={"sleepy": 0.05},
        )
        messages = []
        for name in ("spin", "guarded", "grow"):
            with pytest.raises(torva.LimitExceeded) as error:
                await vm.run(name)
            messages.append(str(error.value).split(": ")[-1])
        with pytest.raises(torva.Deadlock, match="every task is waiting"):
            await vm.run("tree", 20)
        with pytest.raises(RuntimeError, match="sleepy did not reply within 50ms"):
            await vm.run("nap", 1)
        return messages

    spin, guarded, grow = asyncio.run(main())
    assert spin == guarded == "fuel limit exceeded (100,000 of 100,000)"
    assert re.fullmatch(r"memory limit exceeded \(1,\d{3},\d{3} of 1,000,000 bytes\)", grow)
    with pytest.raises(ValueError, match="host_times names nope"):
        torva.VirtualMachine(
            program,
            functions={"double": double, "sleepy": sleepy},
            host_times={"nope": 1.0},
        )


def test_time_limit() -> None:
    program = torva.compile("fn spin() { while true { } }")

    async def main() -> None:
        with pytest.raises(torva.LimitExceeded, match=r"time limit exceeded \(\d+ of \d+ ms\)"):
            await torva.VirtualMachine(program, time=0.05).run("spin")

    asyncio.run(main())


def test_declared_host_signatures() -> None:
    program = torva.compile("""
        from host import double(x: int) -> int, log(message: str)
        fn main(x: int) {
            log("doubling")
            return double(x) + 1
        }
    """)
    assert program.to_text().startswith(
        "(import double (params int) (returns int))\n(import log (params str) (returns nil))"
    )

    async def main() -> object:
        vm = torva.VirtualMachine(program, functions={"double": double, "log": log})
        return await vm.run("main", 20)

    assert asyncio.run(main()) == 41
    with pytest.raises(
        torva.CompileError, match="only host functions declare a signature"
    ):
        torva.compile("from torva import task(x: int)")


COLLECTIONS = """
from torva import task

record Point { x: float, y: float }

fn norm2(p: Point) -> float { return p.x * p.x + p.y * p.y }

fn points() {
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

fn literals() { return {"a": [1, 2], "b": []} }
fn last(xs: list[int]) { return xs.pop() }
fn names(m: map[str, int]) { return m.keys() }

fn without(m: map[str, int], k: str) {
    m.remove(k)
    return m
}

fn nested() {
    grid = [[1, 2], [3, 4]]
    grid[1][0] = 9
    return grid
}

fn bump(xs: list[int]) {
    xs.append(1)
    return len(xs)
}

// The task changes its own copy of xs.
fn copies() {
    xs = [1]
    t = task.start(bump, xs)
    return t.wait() * 10 + len(xs)
}
"""


def test_signatures_set_by_the_host() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    torva.compile("from host import add(x: int, y: int) -> int", host={"add": add})
    with pytest.raises(torva.CompileError, match="disagrees with the host's"):
        torva.compile("from host import add(a: str, b: str) -> str", host={"add": add})
    torva.compile("fn add(a: int, b: int) -> int { return a + b }", exports={"add": add})
    with pytest.raises(
        torva.CompileError, match=r"the host requires a function add\(int, int\) -> int"
    ):
        torva.compile("fn main() { }", exports={"add": add})
    with pytest.raises(
        torva.CompileError,
        match=r"add must be add\(int, int\) -> int, not add\(int, int\) -> float",
    ):
        torva.compile("fn add(a: int, b: int) -> float { return 1.5 }", exports={"add": add})
    loaded = torva.Module.from_bytes(torva.compile("fn main() { }").to_bytes())
    with pytest.raises(ValueError, match="the host requires a function add"):
        loaded.check({"add": add})
    good = "fn add(a: int, b: int) -> int { return a + b }"
    torva.Module.from_bytes(torva.compile(good).to_bytes()).check({"add": add})

    async def call() -> int:
        vm = torva.VirtualMachine(torva.compile(good))
        def wrong(a: float, b: float) -> float: ...

        with pytest.raises(ValueError, match="add must be add"):
            vm.function("add", wrong)
        return await vm.function("add", add)(2, 3)

    assert asyncio.run(call()) == 5


def test_collections() -> None:
    program = torva.compile(COLLECTIONS)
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
fn greet(name: str) { return "hello, " + name + "!" }
fn mixed() { return 1 + 2.5 }
fn compare() { return "abc" < "abd" && 2 == 2.0 && 1.5 < 2 && -0.5 < 0 }
fn conversions() { return str(42) + " " + str(1.5) + " " + str(true) + " " + str(2.0) }
fn parse(s: str) { return int(s) + 1 }
fn parse_float(s: str) { return float(s) * 2 }
fn truncate(x: float) { return int(x) }
fn length(s: str) { return len(s) }
fn divide(a: int, b: int) { return a / b }
fn fdivide(a: float, b: float) { return a / b }
fn widen() -> float {
    x: float = 7
    return x / 2
}
fn widen_argument() { return fdivide(7, 2) }
fn escapes() { return "quote \\" backslash \\\\ newline \\n tab \\t" }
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
from torva import task

fn divide(a: int, b: int) { return a / b }

fn guarded(a: int, b: int) {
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

fn kind(a: int, b: int) {
    try { return str(a / b) } catch e { return str(e) }
}

fn unmatched() -> int {
    try { throw Overflow } catch DivisionByZero { return 1 }
}

fn thrower() { throw StackOverflow }

fn across_calls() {
    try { thrower() } catch e { return str(e) }
    return "nothing thrown"
}

fn finally_after_return() {
    x = 1
    try { return x } finally { x = 2 }
}

fn task_error() {
    t = task.start(divide, 1, 0)
    try { return t.wait() } catch DivisionByZero { return -1 }
}

fn spin() { while true { } }

fn main() {
    try { spin() } catch Interrupted { return 7 }
    return 0
}

fn child() {
    try { spin() } catch Cancelled { return 5 }
    return 0
}

fn parent() {
    t = task.start(child)
    try { return t.wait() } catch Interrupted { return t.wait() * 10 }
}
"""


def test_exceptions() -> None:
    program = torva.compile(EXCEPTIONS)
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
        vm = torva.VirtualMachine(program)
        future = vm.run(function)
        await asyncio.sleep(0.05)
        vm.interrupt()
        return await future

    return asyncio.run(main())


def test_interrupt() -> None:
    program = torva.compile(EXCEPTIONS)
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
            "from torva import task\nfn f() { task.start(1) }",
            "line 2: task.start takes a function name first",
        ),
        (
            "from torva import task\nfn f() { task.start(g) }",
            "line 2: task.start takes a function name first",
        ),
        ("fn f() { task.start(f) }", "line 1: undefined variable task"),
        (
            "from torva import task\nfn f() { task = 1 }",
            "line 2: cannot assign to imported task",
        ),
        (
            "from torva import task\nfn f() { return task }",
            "line 2: task is a library, not a value",
        ),
        ("from torva import thread", "line 1: torva has no thread"),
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
        ("fn f(n: int) { return f(n) }", "line 1: cannot infer the return type of f"),
        (
            "fn f(b: bool) { if b { return 1 } return 2.5 }",
            "f returns both int and float",
        ),
        (
            "fn f(b: bool) -> int { if b { return 1 } }",
            "line 1: f can end without returning int",
        ),
        (
            "fn f(b: bool) { if b { x = 1 } return x }",
            "line 1: x might not be assigned yet",
        ),
        ("fn f() { return 1\n return 2 }", "line 2: unreachable code"),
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
                "from torva import task\n"
                "fn f(t: task[str]) { }\n"
                "fn g(x: int) { return x }\n"
                "fn h() { f(task.start(g, 1)) }"
            ),
            "line 4: argument t of f must be task\\[str\\], not task\\[int\\]",
        ),
    ],
)
def test_compile_errors(source: str, error: str) -> None:
    with pytest.raises(torva.CompileError, match=error):
        torva.compile(source)


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="needs 4 cores")
@pytest.mark.parametrize(
    ("name", "call"),
    [("pfib.tv", ("pfib", 30, 4)), ("collatz.tv", ("main", 300_000, 4))],
)
def test_example_speedup(name: str, call: tuple[str, int, int]) -> None:
    program = example(name)
    one, single = timed(program, *call, workers=1)
    many, parallel = timed(program, *call, workers=4)
    assert one == many
    assert parallel < single * 0.6
