import asyncio
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import torva

EXAMPLES = Path(__file__).parent.parent / "examples"


def example(name: str) -> torva.Module:
    return torva.compile((EXAMPLES / name).read_text())


def run(
    program: torva.Module, function: str, *args: torva.Value, workers: int | None = None
) -> object:
    async def main() -> object:
        return await torva.VirtualMachine(workers=workers).run(program, function, *args)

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
        vm = torva.VirtualMachine(functions=PYTHON)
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
    with pytest.raises(ValueError, match="imports log, but no function was given"):
        torva.VirtualMachine().function(torva.compile(HOST, PYTHON), "main")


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
            functions={"double": double, "sleepy": sleepy},
            fuel=100_000,
            memory=1_000_000,
            tasks=10,
            host_times={"sleepy": 0.05},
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
    with pytest.raises(ValueError, match="host_times names nope"):
        torva.VirtualMachine(
            functions={"double": double, "sleepy": sleepy},
            host_times={"nope": 1.0},
        )


def test_time_limit() -> None:
    program = torva.compile("fn spin() { while true { } }")

    async def main() -> None:
        with pytest.raises(
            torva.LimitExceeded, match=r"time limit exceeded \(\d+ of \d+ ms\)"
        ):
            await torva.VirtualMachine(time=0.05).run(program, "spin")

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
        vm = torva.VirtualMachine(functions={"double": double, "log": log})
        return await vm.run(program, "main", 20)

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
        vm = torva.VirtualMachine()
        module = torva.compile(good)

        def wrong(a: float, b: float) -> float: ...

        with pytest.raises(ValueError, match="add must be add"):
            vm.function(module, "add", wrong)
        return await vm.function(module, "add", add)(2, 3)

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
        vm = torva.VirtualMachine()
        future = vm.run(program, function)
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
        host={"area": area},
    )

    async def main() -> object:
        return await torva.VirtualMachine(functions={"area": area}).run(program, "main")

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
        torva.compile("", host={"takes_bad": takes_bad})

    class OtherResponse(torva.Record):
        code: int

    OtherResponse.__name__ = "Response"

    def other(r: OtherResponse) -> None: ...

    with pytest.raises(
        torva.CompileError, match="two record classes are named Response"
    ):
        torva.compile(ROUTER, exports={"route": route}, host={"other": other})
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
        return await torva.VirtualMachine(functions={"select": select}).run(
            program, function
        )

    return asyncio.run(main())


def test_resolved_records() -> None:
    asked: list[str] = []

    def resolve(name: str) -> type[torva.Record] | None:
        asked.append(name)
        return find(name)

    program = torva.compile(SELECTS, host={"select": select}, resolve=resolve)
    # Only names used as records are asked about, each once.
    assert asked == ["User", "Point"]
    assert program.host_records == ["User", "Point"]
    assert program.to_text().startswith(
        "(host_record User (id int) (name str))\n(host_record Point"
    )
    assert (
        "(import select.User (params str str) (returns list[User]))"
        in program.to_text()
    )
    made = run_selects(program, "make")
    assert made == User(id=2, name="bo") and isinstance(made, User)
    # A refused record is unknown to the program.
    with pytest.raises(
        torva.CompileError, match="line 4: select\\[User\\]: unknown record User"
    ):
        torva.compile(SELECTS, host={"select": select}, resolve=lambda name: None)
    with pytest.raises(TypeError, match="must return a Record subclass or None"):
        torva.compile(SELECTS, host={"select": select}, resolve=lambda name: int)  # pyrefly: ignore[bad-argument-type]
    with pytest.raises(TypeError, match='resolve\\("User"\\) returned record Point'):
        torva.compile(SELECTS, host={"select": select}, resolve=lambda name: Point)


def test_generic_host_functions() -> None:
    program = torva.compile(SELECTS, host={"select": select}, resolve=find)
    seen: list[object] = []

    def recording[T: torva.Record](record: type[T], where: str) -> list[T]:
        seen.append(record)
        return select(record, where)

    async def main() -> list[object]:
        vm = torva.VirtualMachine(functions={"select": recording})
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
        torva.compile("", host={"untyped": untyped})
    with pytest.raises(
        torva.CompileError, match="is generic; import it without a signature"
    ):
        torva.compile(
            "from host import select(where: str) -> int", host={"select": select}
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
            host={"plain": plain},
            records=[Point],
        )
    with pytest.raises(
        torva.CompileError, match="select\\[Local\\] needs a record the host declares"
    ):
        torva.compile(
            'record Local { x: int }\nfrom host import select\nfn f() { return select[Local]("") }',
            host={"select": select},
        )


def test_checking_resolved_records() -> None:
    data = torva.compile(SELECTS, host={"select": select}, resolve=find).to_bytes()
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
        host=host,
        resolve=find,
        checks={"select": check_select, "log": check_log},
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
        torva.CompileError, match=r"line 4: select\[User\]: where must be a literal"
    ):
        torva.compile(
            "from host import select\nfn f(w: str) -> int {\n\n    return len(select[User](w)) }",
            host=host,
            resolve=find,
            checks={"select": check_select},
        )
    with pytest.raises(
        torva.CompileError, match=r"line 2: select\[User\]: refused 'drop'"
    ):
        torva.compile(
            'from host import select\nfn f() -> int { return len(select[User]("drop")) }',
            host=host,
            resolve=find,
            checks={"select": check_select},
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
            torva.compile(source, host=host, resolve=find)

    for source in [
        "from host import log, log",
        "from host import log\nfrom host import log",
    ]:
        with pytest.raises(torva.CompileError, match="log is already imported"):
            torva.compile(source, host=host)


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
        # Like a while loop's body, it might not run.
        (
            "fn f(xs: list[int]) -> int { for x in xs { } return x }",
            "line 1: x might not be assigned yet",
        ),
        (
            'fn f(xs: list[int]) { x = "a"\n for x in xs { } }',
            "line 2: x is str, so it cannot loop over int items",
        ),
        ("fn f(xs: list[int]) { for x xs { } }", "line 1: expected 'in'"),
    ],
)
def test_for_loop_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source)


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
        torva.compile(BREAK_CONTINUE, host={"log": log}).to_bytes()
    )

    async def main() -> list[object]:
        vm = torva.VirtualMachine(1, {"log": log})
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
    module = torva.compile(source, host={"log": log})

    async def main() -> None:
        vm = torva.VirtualMachine(1, {"log": log})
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
    module = torva.compile(source, host={"log": log})

    async def main() -> object:
        vm = torva.VirtualMachine(1, {"log": log})
        return await vm.run(module, "run")

    assert asyncio.run(main()) == 42
    assert logs == ["inner", "outer"]


MATH = """
from torva import math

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
    ],
)
def test_math(function: str, args: tuple[torva.Value, ...], result: object) -> None:
    module = torva.Module.from_bytes(torva.compile(MATH).to_bytes())
    assert run(module, function, *args) == result


def test_math_round_overflow() -> None:
    with pytest.raises(RuntimeError, match="cannot convert"):
        run(torva.compile(MATH), "round", 1e300)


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
            "from torva import math\nfn f() -> int { return math.sqrt(4) }",
            "line 2: math has no function sqrt",
        ),
        (
            "from torva import math\nfn f() -> int { return math.min(1) }",
            "line 2: math.min takes 2 arguments, got 1",
        ),
        (
            'from torva import math\nfn f() -> int { return math.abs("a") }',
            "line 2: math.abs takes numbers, not str",
        ),
        ("fn f() -> int { return math.abs(1) }", "line 1: undefined variable math"),
    ],
)
def test_break_continue_and_math_errors(source: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(message)):
        torva.compile(source)


DEFAULTS = """
from host import log
from torva import task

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

    module = torva.compile(DEFAULTS, host={"log": log}, checks={"log": check_log})

    async def main() -> object:
        return await torva.VirtualMachine(1, {"log": log}).run(module, "main")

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
        torva.compile("from host import bad_default", host={"bad_default": bad_default})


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
        torva.compile(source)


def test_hosts_can_leave_out_defaulted_arguments() -> None:
    source = 'fn greet(name: str, greeting: str = "hi", ratio: float = 2, xs: list[int] = []) -> str {\n'
    source += (
        '    return greeting + " " + name + " " + str(ratio) + " " + str(len(xs))\n}'
    )
    compiled = torva.compile(source)
    assert '(defaults "hi" 2.0 list)' in compiled.to_text()

    async def main() -> list[object]:
        vm = torva.VirtualMachine(1, {})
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
    torva.compile(source, host={"put": put}, checks={"put": check_put})
    assert seen == [[("name", "str", False, None), ("n", "int", True, 1)], []]
