import ast
import asyncio
import contextlib
import contextvars
import copy
import functools
import gc
import io
import itertools
import logging
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import InitVar, dataclass, field, make_dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from html import escape
from typing import Annotated, Any, ClassVar, Protocol, dataclass_transform

import pytest

import torva

SOURCE = """
def fib(n: int) -> int:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def even(n: int) -> bool:
    return n % 2 == 0


def flip(b: bool) -> bool:
    return not b


def chatty(n: int) -> int:
    print(n, n < 0, -n)
    print()
    return n // 0


def index(words: list[str], weights: dict[str, float]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for w in words:
        if w not in out:
            out[w] = []
        out[w].append(weights[w] * 2)
    return out


def safe(a: int, b: int) -> int:
    try:
        return a * b // (a - b)
    except ZeroDivisionError:
        return -1
    except OverflowError:
        raise ValueError("too big")


def spin(n: int) -> int:
    while True:
        n += 1
    return n
"""


@pytest.fixture(autouse=True)
def free_runtimes() -> Iterator[None]:
    """On Linux each runtime reserves about 16 TiB of address space, of the 128
    that x86-64 has, and a caught error's traceback keeps one in a cycle."""
    yield
    if sys.platform == "linux":
        gc.collect()


@pytest.fixture(scope="module")
def runtime() -> torva.Runtime:
    return torva.Runtime(timeout=1.0)


@pytest.fixture(scope="module")
def program(runtime: torva.Runtime) -> torva.Program:
    return runtime.load(SOURCE)


def test_calls(runtime: torva.Runtime, program: torva.Program) -> None:
    assert runtime.call(program, "fib", 20) == 6765
    assert runtime.call(program, "even", 4) is True
    assert runtime.call(program, "flip", True) is False


def test_compile_error(runtime: torva.Runtime) -> None:
    with pytest.raises(torva.CompileError):
        runtime.load("def f(x) -> int:\n    return x\n")


def test_runtime_errors(runtime: torva.Runtime, program: torva.Program) -> None:
    with pytest.raises(RuntimeError, match="timed out"):
        runtime.call(program, "spin", 0)
    with pytest.raises(TypeError):
        runtime.call(program, "fib", True)
    with pytest.raises(RuntimeError):
        runtime.call(program, "missing")
    with pytest.raises(TypeError):
        runtime.call(program, "fib", "x")  # pyrefly: ignore[bad-argument-type]


def test_print_goes_to_logger(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("guest")
    runtime = torva.Runtime(logger=logger)
    program = runtime.load(SOURCE)
    with (
        caplog.at_level(logging.INFO, logger="guest"),
        pytest.raises(ZeroDivisionError),
    ):
        runtime.call(program, "chatty", 42)
    assert [r.getMessage() for r in caplog.records] == ["42 False -42", ""]


def test_wasm_and_wat(runtime: torva.Runtime, program: torva.Program) -> None:
    wat = program.to_wat()
    assert "def fib(n: int) -> int" in wat
    for loaded in [runtime.load_wasm(program.to_wasm()), runtime.load_wat(wat)]:
        assert runtime.call(loaded, "fib", 20) == 6765
    with pytest.raises(ValueError):
        runtime.load_wat("(module)")
    with pytest.raises(ValueError):
        runtime.load_wasm(b"nope")


@pytest.mark.parametrize(
    ("declarations", "error"),
    [
        ('(memory (export "memory") 1) (memory 1)', "one unshared memory"),
        ('(memory (export "memory") 1 1 shared)', "one unshared memory"),
        ('(memory (export "memory") 1) (table 1 funcref)', "cannot define tables"),
    ],
)
def test_wasm_memory_layout(
    runtime: torva.Runtime, declarations: str, error: str
) -> None:
    wat = (
        f"(module {declarations}"
        r' (func (export "f") (result i64) i64.const 1)'
        r' (@custom "torva" "def f() -> int: ...\n"))'
    )
    with pytest.raises(ValueError, match=error):
        runtime.load_wat(wat)


def test_structured_values(runtime: torva.Runtime, program: torva.Program) -> None:
    words: list[str] = ["a", "b", "a"]
    weights: dict[str, float] = {"a": 1, "b": 0.25}
    result = runtime.call(program, "index", words, weights)
    assert result == {"a": [2.0, 2.0], "b": [0.5]}
    assert isinstance(result, dict)
    assert list(result) == ["a", "b"]
    with pytest.raises(KeyError, match="'c'"):
        runtime.call(program, "index", ["c"], {"a": 1.0})
    with pytest.raises(TypeError):
        runtime.call(program, "index", [1], {})
    with pytest.raises(TypeError):
        runtime.call(program, "index", ("a",), {})  # pyrefly: ignore[bad-argument-type]


def test_exceptions(runtime: torva.Runtime, program: torva.Program) -> None:
    assert runtime.call(program, "safe", 6, 3) == 6
    assert runtime.call(program, "safe", 3, 3) == -1
    with pytest.raises(ValueError, match="too big"):
        runtime.call(program, "safe", 2**62, 2**61)
    with pytest.raises(OverflowError):
        runtime.call(program, "fib", 2**63)


class Fibber(Protocol):
    def fib(self, n: int) -> int: ...


class Indexer(Protocol):
    def index(
        self, words: list[str], weights: dict[str, float]
    ) -> dict[str, list[float]]: ...

    def _helper(self) -> None: ...


class Wrong(Protocol):
    def fib(self, n: float) -> int: ...
    def missing(self) -> str: ...


def test_protocols(runtime: torva.Runtime, program: torva.Program) -> None:
    runtime.load(SOURCE, Fibber, Indexer)
    runtime.load_wasm(program.to_wasm(), Fibber)
    with pytest.raises(TypeError, match=r"`fib` is \(int\) -> int, not \(float\)"):
        runtime.load(SOURCE, Wrong)
    with pytest.raises(TypeError, match=r"missing `missing\(\) -> str`"):
        runtime.load_wat(program.to_wat(), Wrong)


def test_protocols_check_inherited_methods(runtime: torva.Runtime) -> None:
    class Base(Protocol):
        def fetch(self) -> int: ...
        def ready(self) -> int: ...
        def _helper(self) -> None: ...

    class Derived(Base, Protocol):
        def ready(self) -> bool: ...

    incomplete = "def ready() -> bool:\n    return True\n"
    complete = incomplete + "\ndef fetch() -> int:\n    return 42\n"
    partial_program = runtime.load(incomplete)
    full_program = runtime.load(complete)
    missing = r"missing `fetch\(\) -> int`"
    with pytest.raises(TypeError, match=missing):
        runtime.load(incomplete, Derived)
    with pytest.raises(TypeError, match=missing):
        runtime.load_wasm(partial_program.to_wasm(), Derived)
    with pytest.raises(TypeError, match=missing):
        runtime.load_wat(partial_program.to_wat(), Derived)
    for loaded in [
        runtime.load(complete, Derived),
        runtime.load_wasm(full_program.to_wasm(), Derived),
        runtime.load_wat(full_program.to_wat(), Derived),
    ]:
        assert runtime.call(loaded, "fetch") == 42


DATES = """
from datetime import datetime, timedelta


def later(t: datetime, by: timedelta) -> datetime:
    return t + by


def stamp() -> datetime:
    return datetime.now()


def gap(a: datetime) -> timedelta:
    return datetime.now() - a
"""


def test_datetimes(runtime: torva.Runtime) -> None:
    program = runtime.load(DATES)
    t = datetime(2024, 2, 29, 5, 6, 7, 8, tzinfo=UTC)
    by = timedelta(days=-3, microseconds=11)
    assert runtime.call(program, "later", t, by) == t + by
    naive = datetime(2024, 2, 29, 5, 6, 7, 8)
    assert runtime.call(program, "later", naive, by) == t + by
    now = datetime(2030, 1, 2, 3, 4, 5, 6, tzinfo=UTC)
    assert runtime.call(program, "stamp", now=now) == now
    assert runtime.call(program, "gap", t, now=now) == now - t
    before = datetime.now(UTC)
    result = runtime.call(program, "stamp")
    assert isinstance(result, datetime)
    assert before <= result <= datetime.now(UTC)
    for early in [datetime(1969, 1, 1), datetime(1, 1, 1)]:
        with pytest.raises(TypeError, match="before 1970"):
            runtime.call(program, "stamp", now=early)


@pytest.mark.parametrize(
    "now",
    [
        datetime(2263, 1, 1, tzinfo=UTC),
        datetime(3000, 1, 2, 3, 4, 5, 6, UTC),
        datetime.max.replace(tzinfo=UTC),
    ],
)
def test_frozen_clock_after_the_wasi_timestamp_limit(
    runtime: torva.Runtime, now: datetime
) -> None:
    source = """
from datetime import date, datetime
from time import time

def stamp() -> datetime:
    return datetime.now()

def day() -> date:
    return date.today()

def seconds() -> float:
    return time()
"""
    program = runtime.load(source)
    for loaded in (
        program,
        runtime.load_wasm(program.to_wasm()),
        runtime.load_wat(program.to_wat()),
    ):
        assert runtime.call(loaded, "stamp", now=now) == now
        assert runtime.call(loaded, "day", now=now) == now.date()
        assert runtime.call(loaded, "seconds", now=now) == now.timestamp()


RECORDS = """
def handle(req: Request) -> Response:
    resp = Response(200, {}, [])
    resp.headers["path"] = req.path
    for tag in req.tags:
        resp.lines.append(Line(text=tag, count=len(tag)))
    if req.path == "/missing":
        resp.status = 404
    resp.status += req.retries
    return resp


def total(resp: Response) -> int:
    n = 0
    for line in resp.lines:
        n += line.count
    return n


def scale(p: Point, by: float) -> Point:
    p.x *= by
    q = Point(y=p.y * by, x=p.x)
    return q
"""


@dataclass
class Line:
    text: str
    count: int


@dataclass
class Request:
    path: str
    tags: list[str]
    retries: int


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    lines: list[Line]


@dataclass
class Point:
    x: float
    y: float


class Handler(Protocol):
    def handle(self, req: Request) -> Response: ...


def test_records(runtime: torva.Runtime) -> None:
    program = runtime.load(RECORDS, Request, Response, Point, Handler)
    resp = runtime.call(program, "handle", Request("/missing", ["ab", "cde"], 2))
    # CPython's result
    assert isinstance(resp, Response)
    assert resp == Response(406, {"path": "/missing"}, [Line("ab", 2), Line("cde", 3)])
    assert runtime.call(program, "total", resp) == 5
    assert runtime.call(program, "scale", Point(1.5, 2.0), 2) == Point(3.0, 4.0)
    with pytest.raises(TypeError):
        runtime.call(program, "total", Line("a", 1))

    wasm = program.to_wasm()
    again = runtime.load_wasm(wasm, Request, Response, Point, Handler)
    assert runtime.call(again, "total", resp) == 5
    with pytest.raises(TypeError, match="needs the dataclass `Point`"):
        runtime.load_wasm(wasm, Request, Response)

    @dataclass
    class Point2:
        x: int

    Point2.__name__ = "Point"
    with pytest.raises(TypeError, match="doesn't match"):
        runtime.load_wasm(wasm, Request, Response, Point2)
    with pytest.raises(torva.CompileError):
        runtime.load(RECORDS, Request, Response)


def test_dataclass_must_match_registration(runtime: torva.Runtime) -> None:
    other_point = make_dataclass("Point", [("y", float), ("x", float)])

    def wrong_point() -> Point:
        return other_point(x=1.0, y=2.0)

    async def wrong_point_async() -> Point:
        return wrong_point()

    source = "def first_x(points: list[Point]) -> float:\n    return points[0].x\n"
    program = runtime.load(source, Point)
    assert runtime.call(program, "first_x", [Point(1.0, 2.0)]) == 1.0
    error = "the dataclass `Point` doesn't match"
    with pytest.raises(TypeError, match=error):
        runtime.call(program, "first_x", [other_point(x=1.0, y=2.0)])

    source = "def f() -> float:\n    return get_point().x\n"
    wrong_point.__name__ = wrong_point_async.__name__ = "get_point"
    sync_program = runtime.load(source, wrong_point)
    async_program = runtime.load(source, wrong_point_async)
    with pytest.raises(TypeError, match=error):
        runtime.call(sync_program, "f")
    with pytest.raises(TypeError, match=error):
        asyncio.run(runtime.call_async(async_program, "f"))


@dataclass
class Reply:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    lines: list[Line] = field(default_factory=list)
    wait: timedelta = timedelta(seconds=1)


@dataclass
class Stamped:
    at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Unset:
    name: str = None  # type: ignore


def test_record_defaults(runtime: torva.Runtime) -> None:
    source = """
def reply(status: int) -> Reply:
    if status == 0:
        return Reply()
    r = Reply(status)
    r.headers["a"] = "b"
    return r
"""
    program = runtime.load(source, Reply)
    assert runtime.call(program, "reply", 404) == Reply(404, {"a": "b"})
    assert runtime.call(program, "reply", 0) == Reply()
    with pytest.raises(torva.CompileError, match="needs `at`"):
        runtime.load("def f() -> Stamped:\n    return Stamped()\n", Stamped)
    with pytest.raises(torva.CompileError, match=r"default of `Unset\.name`"):
        runtime.load("", Unset)


OPTIONAL = """
from datetime import timedelta


def find(xs: list[str], want: str) -> int | None:
    i = 0
    for x in xs:
        if x == want:
            return i
        i += 1


def log(x: float | None) -> None:
    if x is None:
        print("none", x)
        return
    print("some", x, x * 2)


def narrow(a: int | None, b: None | str) -> int:
    if a is None and b is None:
        return -1
    if a is not None and a > 10:
        return a
    if b is None or len(b) == 0:
        return -2
    n = len(b)
    if not (a is None):
        n += a
        a += 1
        n += a
    elif b != None:
        n -= 1
    return n


def default(a: int | None) -> int:
    if a is None:
        a = 7
    return a + 1


def until(n: int) -> int:
    best: int | None = None
    i = 0
    while best is None:
        if i * i >= n:
            best = i
        i += 1
    total = best
    for j in range(3):
        if best is not None:
            total += best
        best = None
    return total


def tries(a: int | None, d: int) -> int:
    try:
        if a is None:
            raise ValueError("none")
        a = a // d
    except ZeroDivisionError:
        a = None
    except ValueError:
        a = 100
    finally:
        print(a, d)
    if a is None:
        return -1
    return a


def loop(limit: int) -> int:
    x: int | None = None
    total = 0
    for i in range(limit):
        try:
            if i == 1:
                continue
            x = i
            total += x
            if i == 3:
                break
        finally:
            if x is not None:
                total += x * 10
            x = None
    return total


def nodes(n: Node) -> list[int | None]:
    out: list[int | None] = [None, 1]
    out.append(n.value)
    if n.value is not None:
        out.append(n.value + 1)
        n.value += 2
        out.append(n.value)
    n.value = 5
    out.append(n.value * 2)
    m = n
    if n.name is not None:
        print(len(n.name), n.name)
    if n.value is not None:
        clear(m)
        out.append(n.value)
        print(n.value is None, n.value == None, n.value)
    return out


def clear(n: Node) -> None:
    n.value = None


def stale(n: Node) -> str:
    if n.value is not None:
        clear(n)
        try:
            print(n.value + 1)
            return "ok"
        except TypeError:
            return "TypeError"
    return "none"


def every(
    a: bool | None,
    b: list[int] | None,
    c: dict[str, int | None] | None,
    d: float | None,
    e: timedelta | None,
) -> list[Node | None]:
    print(a, d, e)
    if b is not None and c is not None:
        b.append(1)
        c["x"] = len(b)
        c["y"] = None
        for k in c:
            v = c[k]
            if v is not None:
                print(k, v + 1)
            else:
                print(k, v)
    return [Node(1), None, Node(name="n")]
"""


@dataclass
class Node:
    value: int | None = None
    name: str | None = None


def matches_python(
    source: str, name: str, args: tuple[Any, ...], caplog: pytest.LogCaptureFixture
) -> None:
    runtime = torva.Runtime(logger=logging.getLogger("guest"))
    program = runtime.load(source, Node)
    with caplog.at_level(logging.INFO):
        result = runtime.call(program, name, *copy.deepcopy(args))
    printed = io.StringIO()
    python: dict[str, Any] = {"Node": Node}
    exec(source, python)  # noqa: S102
    with contextlib.redirect_stdout(printed):
        expected = python[name](*copy.deepcopy(args))
    assert repr(result) == repr(expected)
    assert caplog.messages == printed.getvalue().splitlines()


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("find", (["a", "b"], "b")),
        ("find", (["a"], "z")),
        ("log", (None,)),
        ("log", (1.5,)),
        ("narrow", (None, None)),
        ("narrow", (11, None)),
        ("narrow", (3, None)),
        ("narrow", (3, "")),
        ("narrow", (3, "abc")),
        ("narrow", (None, "abc")),
        ("default", (None,)),
        ("default", (0,)),
        ("until", (10,)),
        ("tries", (None, 1)),
        ("tries", (6, 0)),
        ("tries", (0, 2)),
        ("tries", (9, 2)),
        ("loop", (6,)),
        ("nodes", (Node(),)),
        ("nodes", (Node(0, "xy"),)),
        ("stale", (Node(1),)),
        ("stale", (Node(),)),
        ("every", (None, None, None, None, None)),
        ("every", (False, [], {"z": None}, 0.0, timedelta(0))),
    ],
)
def test_optional_matches_python(
    name: str, args: tuple[Any, ...], caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(OPTIONAL, name, args, caplog)


@pytest.mark.parametrize(
    "body",
    [
        "return x",
        "return x + 1",
        "if x is not None:\n  pass\n return x",
        "if x is None or x > 1:\n  return x\n return 0",
        "if x is None:\n  return 0\n while True:\n  print(x + 1)\n  x = None",
        "while x is None:\n  break\n return x",
        "try:\n  if x is None:\n   return 0\n finally:\n  print(x + 1)\n return x",
        (
            "if x is None:\n  return 0\n try:\n  x = None\n  x = 1\n"
            " except ValueError:\n  return x\n return x"
        ),
        "if n.value is None:\n  return 0\n n = Node()\n return n.value",
    ],
)
def test_optional_must_be_checked(runtime: torva.Runtime, body: str) -> None:
    with pytest.raises(torva.CompileError, match=r"int \| None"):
        runtime.load(f"def f(x: int | None, n: Node) -> int:\n {body}\n", Node)


def test_optional_protocol(runtime: torva.Runtime) -> None:
    class Finder(Protocol):
        def find(self, xs: list[str], want: str) -> int | None: ...
        def log(self, x: float | None) -> None: ...

    program = runtime.load(OPTIONAL, Node, Finder)
    runtime.load_wat(program.to_wat(), Node, Finder)


STORES = """
def grow(xs: list[int], n: int) -> int:
    for i in range(50):
        xs.append(i)
    return 100 // n


def fill(d: dict[str, int], n: int) -> int:
    for k in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]:
        d[k] = n
    return 100 // n


def say(text: str, n: int) -> int:
    print(text)
    return n


def lists(n: int) -> list[int]:
    xs: list[int] = [1, 2]
    try:
        xs[0] = grow(xs, n)
        xs[-1] = grow(xs, n)
        xs[0] += grow(xs, n)
        xs[-1] += grow(xs, n)
        xs.append(grow(xs, n))
    except ZeroDivisionError:
        print(len(xs))
    return xs


def dicts(n: int) -> dict[str, int]:
    d: dict[str, int] = {"z": 5}
    try:
        d["z"] += fill(d, n)
        d["z"] = fill(d, n)
        d["y"] = fill(d, n)
    except ZeroDivisionError:
        pass
    try:
        d["x"] = 1 // n
    except ZeroDivisionError:
        print("x" in d)
    return d


def appends(n: int) -> list[str]:
    xs: list[str] = []
    ys: list[float] = [0.5]
    try:
        ys.append(1 / n)
    except ZeroDivisionError:
        print(len(ys))
    names: list[str] = ["a"]
    try:
        xs.append(names[n])
    except IndexError:
        print(len(xs))
    return xs


def order(n: int) -> list[int]:
    xs: list[int] = [0, 0, 0]
    d: dict[int, int] = {}
    xs[say("index", 1)] = say("value", n)
    xs[say("index", 1)] += say("value", n)
    d[say("key", 1)] = say("value", n)
    d[say("key", 1)] += say("value", n)
    try:
        xs[9] = 1 // n
    except ArithmeticError:
        print("value raised")
    except LookupError:
        print("index raised")
    return xs
"""


@pytest.mark.parametrize("name", ["lists", "dicts", "appends", "order"])
@pytest.mark.parametrize("n", [0, 1, 7])
def test_stores_match_python(
    name: str, n: int, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(STORES, name, (n,), caplog)


STRINGS = r"""
from datetime import datetime, timedelta


def strs(n: int) -> list[str]:
    big = 9223372036854775807
    opt: int | None = None
    out: list[str] = [str(n), str(-n), str(big), str(-big - 1), str(True)]
    out.append(str(0.1) + str(-2.0) + str(1e22) + str(1 / 3))
    out.append(str(opt) + str(None))
    opt = n
    out.append(str(opt))
    return out


def plain(n: int) -> str:
    d = {"k": 1.5}
    name = "wörld"
    opt: str | None = None
    print(f"{n} {name}")
    t = datetime(2024, 2, 29)
    return (
        f"{{{n}}}|{name!s}|{d["k"]}|{n > 1}|{opt}|{t}|{timedelta(hours=n)}|"
        "no {braces}|" f"{n + 1}{n}" f"{f'<{n}>'}\\n{{}}" f""
    )


def empty(n: int) -> str:
    return f""


def specs(n: int) -> list[str]:
    x = n * 1234.5678
    s = "héy"
    return [
        f"{x:.2f}|{x:,.1f}|{x:e}|{x:+.0f}|{x:012.3f}|{x:.1%}|{n:.2f}",
        f"{n:5}|{n:<5}|{n:^5}|{n:05}|{n:+,}|{n * 1000000:_}|{n:08b}|{n:x}",
        f"{s:>6}|{s:*^7}|{s:.2}|{s:6}|{n!s:>4}|{True:>3}|{-n:=5}",
    ]


def loops(n: int) -> str:
    out = ""
    for i in range(n):
        out += f"{i}:{i * i:>3};"
    xs: list[int] = [0]
    xs[0] += len(f"{len(out)}")
    return out + str(xs[0])


def raises(n: int) -> int:
    try:
        raise ValueError(f"bad {n}")
    except ValueError as e:
        print(f"<{e}>")
    return 0
"""


@pytest.mark.parametrize("name", ["strs", "plain", "empty", "specs", "loops", "raises"])
@pytest.mark.parametrize("n", [0, 3, -12])
def test_strings_match_python(
    name: str, n: int, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(STRINGS, name, (n,), caplog)


@pytest.mark.parametrize(
    "text",
    [
        "{n:.2}",
        "{n:s}",
        "{n:q}",
        "{n:9999}",
        "{n:{n}}",
        "{n!a}",
        "{n=}",
        "{x:d}",
        "{x:.2}",
        "{s:+}",
        "{s:f}",
        "{o:5}",
        "{xs:5}",
    ],
)
def test_bad_f_strings(runtime: torva.Runtime, text: str) -> None:
    params = "n: int, x: float, s: str, o: int | None, xs: list[int]"
    with pytest.raises(torva.CompileError):
        runtime.load(f"def f({params}) -> str:\n    return f'{text}'\n")


SPLITTING = """
from dataclasses import dataclass


@dataclass
class Rope:
    parts: list[str]

    def join(self, by: str) -> str:
        return by.join(self.parts)

    def split(self) -> int:
        return len(self.parts)


def split(n: int) -> int:
    return n + 1


def join(n: int) -> int:
    split = n * 2
    return split


def words(text: str) -> list[str]:
    return text.split()


def parts(text: str, by: str) -> list[str]:
    return text.split(by)


def changed(text: str) -> list[str]:
    items = text.split(",")
    items.append("more")
    items[0] = items[0] + "!"
    return items


def joined(by: str, items: list[str]) -> str:
    return by.join(items)


def tidied(text: str) -> str:
    return " ".join(text.split())


def back(text: str, by: str) -> bool:
    return by.join(text.split(by)) == text


def caught(text: str, by: str) -> str:
    try:
        return "|".join(text.split(by))
    except ValueError as e:
        return str(e)


def own_names(n: int) -> str:
    rope = Rope([str(split(n)), str(join(n))])
    return rope.join("-") + str(rope.split())
"""

SPACES = "".join(c for c in map(chr, range(0x3001)) if c.isspace())
TEXTS = [
    "",
    " ",
    "a",
    "a b",
    "  a \t\n b  ",
    "a,b,,c,",
    ",",
    "aaaa",
    "é,👋 ,ü",
    "a\u200bb\0c d",
    "x".join(SPACES),
    f"{SPACES}a{SPACES}b{SPACES}",
]


@pytest.mark.parametrize("name", ["words", "tidied", "changed"])
@pytest.mark.parametrize("text", TEXTS)
def test_splitting_matches_python(
    name: str, text: str, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(SPLITTING, name, (text,), caplog)


@pytest.mark.parametrize("name", ["parts", "back", "caught"])
@pytest.mark.parametrize("by", [",", " ", "aa", "👋", "a,b,,c,"])
@pytest.mark.parametrize("text", TEXTS)
def test_separators_match_python(
    name: str, text: str, by: str, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(SPLITTING, name, (text, by), caplog)


@pytest.mark.parametrize("text", TEXTS)
def test_empty_separators_match_python(
    runtime: torva.Runtime, text: str, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(SPLITTING, "caught", (text, ""), caplog)
    with pytest.raises(ValueError, match="^empty separator$"):
        text.split("")
    with pytest.raises(ValueError, match="^empty separator$"):
        runtime.call(runtime.load(SPLITTING), "parts", text, "")


@pytest.mark.parametrize("items", [[], [""], ["a"], ["", ""], ["é", "", "👋"]])
@pytest.mark.parametrize("by", ["", ", ", "👋"])
def test_joining_matches_python(
    by: str, items: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(SPLITTING, "joined", (by, items), caplog)


def test_join_of_a_list_says_what_to_write(runtime: torva.Runtime) -> None:
    source = "def f(xs: list[str]) -> str:\n    return xs.join(' ')\n"
    with pytest.raises(torva.CompileError, match=r"write `separator\.join\(items\)`"):
        runtime.load(source)


def test_split_and_join_are_not_reserved(caplog: pytest.LogCaptureFixture) -> None:
    matches_python(SPLITTING, "own_names", (3,), caplog)


@pytest.mark.parametrize(
    "call",
    [
        "s.split(1)",
        "s.split(',', 1)",
        "s.split(sep=',')",
        "s.join(xs)",
        "s.join()",
        "s.join(s)",
        "s.join(ss, ss)",
        "s.join(items=ss)",
        "ss.split()",
        "ss.join(s)",
    ],
)
def test_bad_split_and_join(runtime: torva.Runtime, call: str) -> None:
    source = f"def f(s: str, xs: list[int], ss: list[str]) -> None:\n    x = {call}\n"
    with pytest.raises(torva.CompileError):
        runtime.load(source)


def test_joining_too_much() -> None:
    source = """
def f(text: str, n: int) -> int:
    items: list[str] = []
    for i in range(n):
        items.append(text)
    return len("".join(items))
"""
    runtime = torva.Runtime(memory=16 << 20)
    program = runtime.load(source)
    assert runtime.call(program, "f", "x" * 1000, 1000) == 1_000_000
    with pytest.raises(RuntimeError, match="out of memory"):
        runtime.call(program, "f", "x" * 1_000_000, 100_000)


GENERIC = """
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Item:
    name: str
    price: int
    errors: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        self.errors.append(message)


@dataclass
class Change[T]:
    old: T
    new: T

    def swapped(self) -> Change[T]:
        return Change[T](self.new, self.old)

    def same(self) -> bool:
        return self.old == self.new


@dataclass
class Tree[K, V]:
    key: K
    value: V | None = None
    kids: list[Tree[K, V]] = field(default_factory=list)
    back: Tree[V, K] | None = None


class BeforeInsert[T](Protocol):
    def before_insert(self, new: list[T]) -> None: ...


class BeforeUpdate[T](Protocol):
    \"\"\"What handles changes.\"\"\"

    def before_update(self, changes: list[Change[T]]) -> None:
        \"\"\"All at once.\"\"\"
        ...


class Named(Protocol):
    def name(self) -> str: ...


class Tidy(BeforeInsert[Item], BeforeUpdate[Item]):
    \"\"\"Two of them.\"\"\"

    def before_insert(self, new: list[Item]) -> None:
        for item in new:
            self.tidy(item)

    def before_update(self, changes: list[Change[Item]]) -> None:
        for change in changes:
            if change.old.price != change.new.price:
                self.tidy(change.new)

    def tidy(self, item: Item) -> None:
        if item.price <= 0:
            item.add_error("the price must be above zero")
        item.name = " ".join(item.name.split())


@dataclass
class Label(Named):
    text: str

    def name(self) -> str:
        return self.text


def triggers(n: int) -> str:
    items = [Item("  a   b ", n), Item("c", 2)]
    Tidy().before_insert(items)
    changes = [Change[Item](Item(" d ", 1), Item(" e ", n))]
    tidy = Tidy()
    tidy.before_update(changes)
    return repr(items) + str(changes) + Label("x").name() + repr(Label("y"))


def kinds(n: int) -> str:
    ints = Change[int](n, 2)
    strs = Change[str]("a", new=str(n))
    both = [ints, ints.swapped()]
    return f"{ints} {strs} {both} {ints.same()} {both[0] == both[1]}"


def trees(n: int) -> str:
    tree = Tree[str, int]("a", n)
    tree.kids.append(Tree[str, int]("b"))
    tree.back = Tree[int, str](n, "c")
    return repr(tree)
"""


@pytest.mark.parametrize("name", ["triggers", "kinds", "trees"])
@pytest.mark.parametrize("n", [0, 1, 2])
def test_generics_match_python(
    name: str, n: int, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(GENERIC, name, (n,), caplog)


def test_generics_survive_wasm(runtime: torva.Runtime) -> None:
    program = runtime.load(GENERIC)
    for again in (
        runtime.load_wasm(program.to_wasm()),
        runtime.load_wat(program.to_wat()),
    ):
        for name in ("triggers", "kinds", "trees"):
            expected = runtime.call(program, name, 1)
            assert runtime.call(again, name, 1) == expected


def test_analysis_of_generics() -> None:
    analysis = torva.analyze(GENERIC)
    classes = {c.name: c for c in analysis.classes}
    assert classes["Change[Item]"].fields == {"old": "Item", "new": "Item"}
    assert classes["Tidy"].methods["before_update"] == (
        "(changes: list[Change[Item]]) -> None"
    )
    assert "Change" not in classes and "BeforeInsert[Item]" not in classes


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("Change[Item](Item", "Change(Item", "write `Change\\[...\\]`"),
        ("changes: list[Change[T]]", "changes: list[Change]", "needs its type arg"),
        ("Change[int](n, 2)", "Change[int, int](n, 2)", "takes 1 type argument, not 2"),
        ("Tree[str, int]('a'", "Tree[str]('a'", "takes 2 type arguments, not 1"),
        ("Change[int](n, 2)", "Change[list[int]]([n], [2])", "that's one name"),
        ("Change[int](n, 2)", "Change[Change[int]](n, 2)", "that's one name"),
        ("Change[int](n, 2)", "Change[Other](n, 2)", "unsupported type `Other`"),
        ("Change[int](n, 2)", "Change[int](n, 'a')", "got|should|str"),
        ("class Change[T]:", "class Change[T: int]:", "can only be a name"),
        ("class Change[T]:", "class Change[*T]:", "can only be a name"),
        ("return self.old == self.new", "return T == self.new", "`T` is only a type"),
        ("def swapped(", "@staticmethod\n    def swapped(", "can't have a static"),
        ("def triggers(", "def Change(", "`Change` is defined twice"),
        ("def triggers(", "def Named(", "`Named` is defined twice"),
        ("import Protocol", "import Any", "can't import `Any`"),
        ("from typing import Protocol", "", "needs `from typing import Protocol`"),
        ("(BeforeInsert[Item], ", "(BeforeInsert[int], ", "should be `before_insert"),
        ("def before_insert(self, new: list[Item])", "def insert(self)", "it has no"),
        ("(self, new: list[Item])", "(self, items: list[Item])", "should be"),
        ("list[Change[Item]]) -> None", "list[Item]) -> None", "should be"),
        ("BeforeUpdate[Item])", "Nothing)", "`Nothing` can't be a base"),
        ("BeforeUpdate[Item])", "Item)", "`Item` can't be a base"),
        (
            "def name(self) -> str: ...",
            "def name(self) -> str: return ''",
            "only `...`",
        ),
        ("def name(self) -> str: ...", "text: str", "holds only methods"),
        ("class Named(Protocol)", "class Named(Protocol, Item)", "only base is"),
        ("class Named(Protocol)", "@dataclass\nclass Named(Protocol)", "no decorator"),
        ("item: Item) -> None", "item: Named) -> None", "unsupported type `Named`"),
        ("    def tidy(", "    n: int\n\n    def tidy(", "with fields needs `@data"),
        ("tidy = Tidy()", "tidy = Tidy()\n    print(tidy)", "to have a `repr`"),
        ("tidy = Tidy()", "tidy = Tidy()\n    same = [tidy] == [tidy]", "to compare"),
    ],
)
def test_bad_generics(runtime: torva.Runtime, old: str, new: str, error: str) -> None:
    source = GENERIC.replace('"a", n)', "'a', n)").replace('"b"))', "'b'))")
    assert old in source
    with pytest.raises(torva.CompileError, match=error):
        runtime.load(source.replace(old, new, 1))


CLASSES = '''
"""A program with its own classes."""

from dataclasses import dataclass, field


@dataclass
class Vec:
    """A point."""

    x: float
    y: float = -1.5

    def dot(self, other: "Vec") -> float:
        return self.x * other.x + self.y * other.y

    def scaled(self, by: float) -> "Vec":
        """A new one."""
        return Vec(self.x * by, y=self.y * by)

    def shift(self, by: float) -> None:
        self.x += by
        self.y += by


@dataclass
class Account:
    name: str
    at: Vec
    balance: int = 0
    limit: int | None = None
    log: list[str] = field(default_factory=list)
    tags: dict[str, int] = field(default_factory=dict)
    open: bool = field(default=True)

    def deposit(self, amount: int) -> int:
        self.balance += amount
        self.append(f"+{amount}")
        return self.balance

    def withdraw(self, amount: int) -> int:
        if self.limit is not None and amount > self.limit:
            raise ValueError(f"over {self.limit}")
        if amount > self.balance:
            raise ValueError("too little")
        return self.deposit(-amount)

    def append(self, entry: str) -> None:
        self.log.append(entry)

    def count(self, n: int) -> int:
        if n <= 0:
            return 0
        return 1 + self.count(n - 1)

    def me(self) -> "Account":
        return self


def vectors(n: int) -> list[float]:
    v = Vec(float(n))
    w = v.scaled(2.0).scaled(0.5)
    w.shift(1.0)
    vs: list[Vec] = [v, w, Vec(y=3.0, x=0.0)]
    vs[0].shift(0.25)
    total = 0.0
    for a in vs:
        total += a.dot(w)
    return [v.x, v.y, w.x, w.y, total, Vec(1.0).y]


def accounts(n: int) -> list[str]:
    a = Account("ann", Vec(0.0))
    b = Account("bob", a.at, limit=5)
    a.at.shift(1.0)
    print(b.at.x, a.open, b.limit, a.limit)
    a.deposit(10)
    b.me().me().deposit(20)
    b.tags["k"] = a.me().count(n)
    for who in [a, b]:
        try:
            print(who.withdraw(n))
        except ValueError as e:
            who.append(str(e))
    xs: list[int] = [1]
    xs[0] += b.deposit(1)
    print(xs[0], len(a.tags), b.tags["k"], len(a.log), len(b.log))
    out: list[str] = []
    for entry in b.log:
        out.append(entry)
    return out
'''


@pytest.mark.parametrize("name", ["vectors", "accounts"])
@pytest.mark.parametrize("n", [0, 4, 7, 30])
def test_classes_match_python(
    name: str, n: int, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(CLASSES, name, (n,), caplog)


SHARED = """
from dataclasses import dataclass


@dataclass
class Point:
    x: float
    y: float = 2.0

    def flip(self) -> "Point":
        return Point(self.y, self.x)


@dataclass
class Own:
    at: Point


def flip(p: Point) -> Point:
    return p.flip()


def make() -> Point:
    return Point(1.0)


def own(p: Point) -> Own:
    return Own(p)


def x(own: Own) -> float:
    return own.at.x
"""


def test_classes_shared_with_the_host(runtime: torva.Runtime) -> None:
    @dataclass
    class Own:
        at: Point

    mismatched = make_dataclass("Own", [("other", Point)])
    first = runtime.load(SHARED, Point)
    for program in (first, runtime.load_wat(first.to_wat(), Point)):
        assert runtime.call(program, "flip", Point(1.0, 3.0)) == Point(3.0, 1.0)
        assert runtime.call(program, "make") == Point(1.0, 2.0)
        assert runtime.call(program, "x", Own(Point(4.0, 0.0))) == 4.0
        with pytest.raises(TypeError, match="the dataclass `Own` doesn't match"):
            runtime.call(program, "x", mismatched(Point(4.0, 0.0)))
        with pytest.raises(TypeError, match="its own `Own`"):
            runtime.call(program, "own", Point(1.0, 3.0))
    with pytest.raises(TypeError, match="needs the dataclass `Point`"):
        runtime.load_wasm(first.to_wasm())
    both = runtime.load(SHARED, Own)
    assert runtime.call(both, "own", Point(1.0, 3.0)) == Own(Point(1.0, 3.0))
    alone = runtime.load(SHARED)
    with pytest.raises(TypeError, match="its own `Point`"):
        runtime.call(alone, "make")
    with pytest.raises(torva.CompileError, match="doesn't match the host's"):
        runtime.load(SHARED.replace("y: float", "z: float"), Point)


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("x: int = 1\n    y: int", "follows one with a default"),
        ("x: list[int] = []", "a default must be"),
        ("x: int = 'a'", "should be int"),
        ("x: D | None = None", "unsupported type `D`"),
        ("x: int\n    x: str", "can't have a field"),
        ("x = 1", "only typed fields and methods"),
        ("x: int\n    def x(self) -> int:\n        return 1", "both a field"),
        ("def m() -> int:\n        return 1", "needs a `self`"),
        ("def __init__(self) -> None:\n        pass", "special methods"),
        ("@property\n    def m(self) -> int:\n        return 1", "decorators"),
        ("def m(self, *a: int) -> int:\n        return 1", "parameters"),
        ("def m(self) -> int:\n        return self.no", "in `C.m`: C has no field"),
        ("def m(self) -> int:\n        return self.no()", "no method `no`"),
        ("def m(self) -> int:\n        return self.m(1)", "takes 0 arguments"),
        (
            (
                "def m(self) -> int:\n        return 1\n"
                "    def m(self) -> int:\n        return 1"
            ),
            "defined twice",
        ),
    ],
)
def test_bad_classes(runtime: torva.Runtime, body: str, error: str) -> None:
    source = f"from dataclasses import dataclass\n@dataclass\nclass C:\n    {body}\n"
    with pytest.raises(torva.CompileError, match=error):
        runtime.load(source)


@pytest.mark.parametrize(
    "source",
    [
        "class C:\n    x: int\n",
        "@dataclass\nclass C:\n    x: int\n",
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass C:\n    x: int\n",
        "from dataclasses import dataclass\n@dataclass\nclass C(int):\n    x: int\n",
        "from dataclasses import dataclass\n"
        + "@dataclass\nclass C:\n    x: int\n" * 2,
        "from dataclasses import dataclass\n@dataclass\nclass C:\n    x: int = field()\n",
        "from dataclasses import dataclass\n@dataclass\nclass str:\n    x: int\n",
        "def f() -> int:\n    return 1\n" * 2,
        "@f\ndef f() -> int:\n    return 1\n",
    ],
)
def test_bad_declarations(runtime: torva.Runtime, source: str) -> None:
    with pytest.raises(torva.CompileError):
        runtime.load(source)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("async def f() -> int:\n    return 1\n", "async def"),
        ("def f() -> None:\n    async for i in range(3):\n        pass\n", "async for"),
        ("def f[T]() -> int:\n    return 1\n", "generic functions"),
        (
            "def f() -> None:\n    for i in range(3, step=2):\n        pass\n",
            "range.*no keyword",
        ),
        (
            "def f() -> None:\n    raise ValueError(message='oops')\n",
            "ValueError.*no keyword",
        ),
        ("def f() -> int:\n    return len('x', extra=True)\n", "len.*no keyword"),
        (
            "def f(xs: list[int]) -> None:\n    xs.append(1, extra=True)\n",
            "append.*no keyword",
        ),
        (
            "from time import time\ndef f() -> float:\n    return time(1)\n",
            "time.*no arguments",
        ),
        (
            "def f(d: date) -> str:\n    return d.isoformat(1)\n",
            "isoformat.*no arguments",
        ),
        (
            "def f(xs: list[int]) -> None:\n    x = xs.append(1)\n",
            "append.*no result",
        ),
        (
            "def f(s: str) -> None:\n    x = s.title()\n",
            "str has no method `title`",
        ),
    ],
)
def test_unsupported_syntax_is_rejected(
    runtime: torva.Runtime, source: str, message: str
) -> None:
    with pytest.raises(torva.CompileError, match=message):
        runtime.load(source)


GRAPHS = """
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class Tree:
    value: int
    left: "Tree | None" = None
    right: "Tree | None" = None

    def insert(self, value: int) -> None:
        if value < self.value:
            if self.left is None:
                self.left = Tree(value)
            else:
                self.left.insert(value)
        elif self.right is None:
            self.right = Tree(value)
        else:
            self.right.insert(value)

    def walk(self, out: list[int]) -> None:
        if self.left is not None:
            self.left.walk(out)
        out.append(self.value)
        if self.right is not None:
            self.right.walk(out)


@dataclass
class Person:
    name: str
    friends: "list[Person]" = field(default_factory=list)
    home: "House | None" = None
    tags: dict[str, float | None] = field(default_factory=dict)


@dataclass
class House:
    owner: Person
    built: datetime
    age: timedelta | None = None


@dataclass
class Empty:
    pass


def tree(n: int) -> list[int]:
    root = Tree(50)
    x = n
    for i in range(20):
        x = (x * 37 + 11) % 101
        root.insert(x)
    out: list[int] = []
    root.walk(out)
    other = Tree(50, root.left, root.right)
    print(root == other, root != other, root is other, root is root)
    other.value += 1
    print(root == other, root.left == other.left, root.left == None)
    node: Tree | None = root
    depth = 0
    while node is not None:
        depth += 1
        node = node.left
    print(depth, Tree(n))
    print(root)
    return out


def graph(n: int) -> str:
    a = Person("Ann 'a'")
    b = Person('Bob "b"', [a], tags={"x": 1.5, "y": None})
    a.friends.append(b)
    a.friends.append(a)
    print(a)
    print(a.friends)
    print(b.tags, [b.tags])
    print(Empty(), [Empty()], Empty() == Empty())
    return f"{b}|{b!r:.9}|{b.name!r:>12}|{str(b)}"


def values(n: int) -> None:
    quotes = ["a", "it's", 'say "x"', "it's \\"x\\"", "back\\\\slash", "\\n\\t\\r\\x00\\x7f"]
    print(quotes)
    print(["é", "日本", "\\xa0", "\\u200b", "\\ue000", "😀", "e\\u0301", "\\u0301"])
    print([1, -2], [1.0, 1e100], [True], [[1], [2, 3]], {1: [2]}, {True: "x"})
    none: int | None = None
    print([none, n], repr(none), repr(n), repr("x"), repr(n / 2), str([n]))
    day = datetime(2024, 2, 29)
    print([day, datetime(1999, 1, 2, 3, 4, 5), datetime(1, 1, 1, 0, 0, 0, 7)])
    print([timedelta(0), timedelta(hours=-1), timedelta(days=2, microseconds=5)])


def equality(n: int) -> None:
    xs = [1, 2, n]
    print(xs == [1, 2, 3], xs != [1, 2, 3], xs == [1, 2], xs is xs, [[n]] == [[3]])
    print({"a": 1, "b": n} == {"b": 3, "a": 1}, {"a": 1} == {"b": 1}, {1: "x"} == {1: "x"})
    print([1.5] == [1.5], ["a" + str(n)] == ["a3"], [n > 2] == [True])
    a: int | None = n
    b: int | None = None
    s: str | None = "GET"
    print(a == 3, 3 == a, a == b, a != b, b == b, b == n, s == "GET", "PUT" != s)
    none: list[int] | None = None
    print(none == xs, xs == none, none != none, [b, a] == [None, 3])
    day = datetime(2024, 1, n + 1)
    print(Person("x") == Person("x"), Person("x") == Person("x", tags={"a": 1.0}))
    print(House(Person("x"), day, day - day) == House(Person("x"), day, day - day))
    xs[[0, 1][1]] = 7
    print(xs)
"""


@pytest.mark.parametrize("name", ["tree", "graph", "values", "equality"])
@pytest.mark.parametrize("n", [0, 3, 8])
def test_graphs_match_python(
    name: str, n: int, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(GRAPHS, name, (n,), caplog)


@dataclass
class Link:
    value: int
    next: Link | None = None


def test_self_reference_with_the_host(runtime: torva.Runtime) -> None:
    source = """
def push(link: Link | None, value: int) -> Link:
    return Link(value, link)


def loop(link: Link) -> Link:
    link.next = link
    return link
"""
    program = runtime.load(source, Link)
    program = runtime.load_wasm(program.to_wasm(), Link)
    link: Link | None = None
    for i in range(3):
        result = runtime.call(program, "push", link, i)
        assert isinstance(result, Link)
        link = result
    assert link == Link(2, Link(1, Link(0)))
    with pytest.raises(RuntimeError, match="contains itself"):
        runtime.call(program, "loop", Link(1))
    link.next = link
    with pytest.raises(RecursionError):
        runtime.call(program, "push", link, 1)


@pytest.mark.parametrize(
    ("header", "error"),
    [
        ("def f(x) -> int:", "parameter `x` needs a type"),
        ("def f(x: int):", "`f` needs a return type"),
        ("def f(x: int, y) -> int:", "parameter `y` needs a type"),
    ],
)
def test_types_are_required(runtime: torva.Runtime, header: str, error: str) -> None:
    with pytest.raises(torva.CompileError, match=error):
        runtime.load(f"{header}\n    return 1\n")


def test_shared_results_are_bounded(runtime: torva.Runtime) -> None:
    source = """
def share(n: int) -> list[str]:
    s = "x"
    for i in range(20):
        s = s + s
    out: list[str] = []
    for i in range(n):
        out.append(s)
    return out


def text(n: int) -> str:
    return str(share(n))
"""
    program = runtime.load(source)
    with pytest.raises(RuntimeError, match="result is too big"):
        runtime.call(program, "share", 1000)
    with pytest.raises(RuntimeError, match="over 16 MiB"):
        runtime.call(program, "text", 1000)


CALLS = """
from dataclasses import dataclass


@dataclass
class Box:
    a: int
    b: float = 0.5
    c: "Box | None" = None

    def grow(self, by: int = 1, twice: bool = False) -> "Box":
        if twice:
            by *= 2
        return Box(self.a + by, c=self.c, b=self.b)


def say(text: str, n: int) -> int:
    print(text)
    return n


def f(
    a: int,
    b: float = 2.0,
    c: str = "it's \\\\ é\\n\\x00",
    d: int | None = None,
    e: bool = True,
    g: float = -1e999,
) -> str:
    return f"{a} {b} {c!r} {d} {e} {g}"


def calls(n: int) -> None:
    print(f(1), f(1, 3.5), f(a=n), f(n, c="x"), f(n, d=n, b=n / 2))
    print(f(e=say("e", 1) == 1, a=say("a", n), c="k"))
    print(f(say("a", 1), d=say("d", 2), b=say("b", 3) / 1))
    box = Box(b=say("b", 1) / 2, a=say("a", n))
    print(box, box.grow(), box.grow(5), box.grow(by=n, twice=True), box.grow(twice=True))
    print(Box(c=Box(c=Box(1), a=2), a=3))
    print(f(c=f(c="in", a=0), a=f2(b=1, a=2)))
    print(count(n), count(left=n, seen=10))


def f2(a: int, b: int) -> int:
    return a * 10 - b


def count(left: int, seen: int = 0) -> int:
    if left <= 0:
        return seen
    return count(seen=seen + 1, left=left - 1)
"""


@pytest.mark.parametrize("n", [0, 4])
def test_calls_match_python(n: int, caplog: pytest.LogCaptureFixture) -> None:
    matches_python(CALLS, "calls", (n,), caplog)


def test_host_leaves_out_defaults(runtime: torva.Runtime) -> None:
    python: dict[str, Any] = {}
    exec(CALLS, python)  # noqa: S102
    program = runtime.load(CALLS)
    again = runtime.load_wat(program.to_wat())
    for args in [(1,), (1, 2.5), (1, 2.5, "x"), (1, 2.5, "x", 4, False, 0.25)]:
        for p in (program, again):
            assert runtime.call(p, "f", *args) == python["f"](*args)
    with pytest.raises(TypeError, match="takes 1 to 6 arguments"):
        runtime.call(program, "f")
    with pytest.raises(TypeError, match="takes 2 arguments"):
        runtime.call(program, "f2", 1)


@pytest.mark.parametrize(
    ("params", "call", "error"),
    [
        ("a: int = 1, b: int", "", "(?i)without a default"),
        ("a: int = 'x'", "", "default of `a` in `f` should be int"),
        ("a: list[int] = []", "", "must be a literal"),
        ("a: int = None", "", "should be int"),
        ("a: int, a: int", "1, 2", "two parameters are named `a`"),
        ("a: int, b: int = 1", "", "`f` needs `a`"),
        ("a: int, b: int = 1", "1, 2, 3", "takes 2 arguments"),
        ("a: int, b: int = 1", "1, a=2", "given twice"),
        ("a: int, b: int = 1", "1, c=2", "no argument `c`"),
        ("a: int, b: int = 1", "1, b='x'", "expected int, got str"),
        ("a: int, b: int = 1", "b='x', a=1", "expected int, got str"),
        ("a: int, b: int = 1", "**{}", "not supported"),
        ("a: int, *, b: int = 1", "1", "not supported"),
    ],
)
def test_bad_calls(runtime: torva.Runtime, params: str, call: str, error: str) -> None:
    with pytest.raises(torva.CompileError, match=error):
        runtime.load(
            f"def f({params}) -> int:\n    return 1\n"
            f"def g() -> int:\n    return f({call})\n"
        )


@pytest.mark.parametrize(
    ("body", "marked", "message"),
    [
        ("return 'é𝄞' + zz", "zz", "in `f`: unknown `zz`"),
        ("return x + 'a'", "x + 'a'", "in `f`: expected numbers, got int and str"),
        ("return f(1, y=2)", "y=2", "in `f`: `f` has no argument `y`"),
        ("y = 1\r\n    return -y + z", "z", "in `f`: unknown `z`"),
        ("y = 1\r    for a in x:\r        pass", "x", "in `f`: can't loop over int"),
        ("y: foo = 1", "foo", "in `f`: unsupported type `foo`"),
        ("y = f'{x:q}'", "{x:q}", "in `f`: the format spec `q` is not supported"),
        ("try:\n        pass\n    except Foo:\n        pass", "Foo", "in `f`: unknown"),
        ("with x:\n        pass", "with x:\n        pass", "in `f`: unsupported st"),
        ("return x +", "\n", "Expected an expression"),
    ],
)
def test_compile_error_positions(
    runtime: torva.Runtime, body: str, marked: str, message: str
) -> None:
    source = f"def f(x: int) -> int:\n    {body}\n"
    with pytest.raises(torva.CompileError) as caught:
        runtime.load(source)
    e = caught.value
    assert e.line is not None
    assert e.column is not None
    assert e.end_line is not None
    assert e.end_column is not None
    assert e.message.startswith(message)
    assert str(e) == f"line {e.line}: {e.message}"
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = lines[e.line - 1 : e.end_line]
    lines[-1] = lines[-1][: e.end_column - 1]
    lines[0] = lines[0][e.column - 1 :]
    assert "\n".join(lines) == marked


class Missing(LookupError, ValueError):
    pass


class Outage(Exception):
    pass


@dataclass
class User:
    name: str
    tags: list[str] = field(default_factory=list)


def lookup(key: str, tags: int = 1, prefix: str = "t") -> User | None:
    match key:
        case "missing":
            raise Missing(key, 404)
        case "outage":
            raise Outage(key)
        case "wrong":
            return 5  # type: ignore[return-value]
        case "nobody":
            return None
    return User(key, [f"{prefix}{i}" for i in range(tags)])


def count(users: list[User], weights: dict[str, float]) -> float:
    return sum(weights[u.name] for u in users)


HOST = """
def get(key: str) -> User | None:
    return lookup(prefix="x", key=key, tags=2)


def names() -> list[str]:
    out: list[str] = []
    for key in ["a", "nobody", "missing"]:
        try:
            user = lookup(key)
            if user is None:
                out.append("none")
            else:
                out.append(user.name + user.tags[0])
        except ValueError as e:
            out.append(str(e))
    return out


def again(key: str) -> User | None:
    try:
        return lookup(key)
    except Exception as e:
        raise e


def weigh() -> float:
    return count([User("a"), User("b")], {"a": 1, "b": 2.5})
"""


def test_host_functions(runtime: torva.Runtime) -> None:
    program = runtime.load(HOST, lookup, count)
    for p in (
        program,
        runtime.load_wasm(program.to_wasm(), count, lookup),
        runtime.load_wat(program.to_wat(), lookup, count),
    ):
        assert runtime.call(p, "get", "a") == User("a", ["x0", "x1"])
        assert runtime.call(p, "get", "nobody") is None
        assert runtime.call(p, "names") == ["at0", "none", "('missing', 404)"]
        assert runtime.call(p, "weigh") == 3.5
        for name in ("get", "again"):
            with pytest.raises(Missing) as missing:
                runtime.call(p, name, "missing")
            assert missing.value.args == ("missing", 404)
            with pytest.raises(Outage):
                runtime.call(p, name, "outage")
            with pytest.raises(TypeError, match="`lookup` should return User | None"):
                runtime.call(p, name, "wrong")


def test_host_functions_must_match(runtime: torva.Runtime) -> None:
    wasm = runtime.load(HOST, lookup, count).to_wasm()
    with pytest.raises(TypeError, match=r"needs the host function `count\("):
        runtime.load_wasm(wasm, lookup)

    def changed(users: list[User], weights: dict[str, float]) -> int:
        return 0

    changed.__name__ = "count"
    with pytest.raises(TypeError, match="needs the host function `count` to be"):
        runtime.load_wasm(wasm, lookup, changed)


def test_host_function_in_a_loop(runtime: torva.Runtime) -> None:
    class Counter:
        n = 0

        def bump(self, by: int) -> None:
            self.n += by

    counter = Counter()
    source = """
def f(n: int) -> None:
    for i in range(n):
        bump(i)
"""
    runtime.call(runtime.load(source, counter.bump), "f", 1000)
    assert counter.n == sum(range(1000))


def show(x: int | str | list[User] | list[float], n: float | str | None = None) -> str:
    return f"{x!r} {n!r}"


UNIONS = """
def f(users: list[User], name: str | None) -> list[str]:
    out = [show(1), show("a", "b"), show(n=2, x=users), show([User("c")], None)]
    out.append(show([1.5], 2.5))
    if name is not None:
        out.append(show(name, name))
    return out
"""


def test_host_functions_with_unions(runtime: torva.Runtime) -> None:
    program = runtime.load(UNIONS, User, show)
    for p in (
        program,
        runtime.load_wasm(program.to_wasm(), User, show),
        runtime.load_wat(program.to_wat(), User, show),
    ):
        assert runtime.call(p, "f", [User("u")], "n") == [
            "1 None",
            "'a' 'b'",
            f"{[User('u')]!r} 2.0",
            f"{[User('c')]!r} None",
            "[1.5] 2.5",
            "'n' 'n'",
        ]

    # more types don't matter to a compiled program, but fewer do
    def more(
        x: bool | int | str | list[User] | list[float], n: float | str | None = None
    ) -> str:
        return "more"

    def fewer(x: int | str, n: float | str | None = None) -> str:
        return "fewer"

    more.__name__ = fewer.__name__ = "show"
    again = runtime.load_wasm(program.to_wasm(), User, more)
    assert runtime.call(again, "f", [], None) == ["more"] * 5
    with pytest.raises(TypeError, match=r"not \(int \| str, float \| None \| str"):
        runtime.load_wasm(program.to_wasm(), User, fewer)


def test_numeric_unions_preserve_exact_matches(runtime: torva.Runtime) -> None:
    large = 2**53 + 1
    default_items = [large]

    def optional(value: float | int | None) -> str:  # noqa: PYI041 - preserve int at runtime
        return repr(value)

    def plain(value: float | int = large) -> str:  # noqa: PYI041 - preserve int at runtime
        return repr(value)

    def items(values: list[float] | list[int] = default_items) -> str:
        return repr(values)

    source = """
def f(n: int, x: float) -> list[str]:
    return [optional(n), optional(x), optional(None), plain(), items()]
"""
    program = runtime.load(source, optional, plain, items)
    reloaded = runtime.load_wasm(program.to_wasm(), optional, plain, items)
    for p in (program, reloaded):
        assert runtime.call(p, "f", large, 1.5) == [
            str(large),
            "1.5",
            "None",
            str(large),
            f"[{large}]",
        ]


def test_rejects_unions(runtime: torva.Runtime) -> None:
    for body, error in [
        ("show(True)", r"`x` of `show` should be int \| str .*, not bool"),
        ("show(name)", r"`x` of `show` should be .*, not str \| None"),
        ("show([])", "an empty list needs a declared type"),
        ("show()", "`show` needs `x`"),
        ("show(1, x=2)", "`x` is given twice"),
    ]:
        with pytest.raises(torva.CompileError, match=error) as caught:
            runtime.load(f"def f(name: str | None) -> None:\n    {body}\n", User, show)
        assert caught.value.line == 2

    def wrong(x: int | str = 1.5) -> None:  # type: ignore[assignment]
        pass

    with pytest.raises(torva.CompileError, match=r"should be int \| str, not"):
        runtime.load("", wrong)

    class Either(Protocol):
        def f(self, x: int | str) -> None: ...

    with pytest.raises(TypeError, match="can only have one type"):
        runtime.load("def f(x: int) -> None:\n    pass\n", Either)

    def returning() -> int | str:
        return 1

    with pytest.raises(TypeError, match="unsupported type"):
        runtime.load("", returning)


@dataclass
class Named:
    name: str

    @torva.method
    def shout(self, times: int = 1) -> str:
        return self.name.upper() + "!" * times

    @torva.method
    def rename(self, name: str) -> None:
        self.name = name

    def secret(self) -> str:
        return "secret"


@dataclass
class Account(Named):
    owner: Named | None = None
    log: ClassVar[list[str]] = []

    @torva.method
    def add_error(self, message: str) -> None:
        if not message:
            raise ValueError("no message")
        self.log.append(f"{self.name}: {message}")

    @torva.method
    def same(self, other: Account) -> bool:
        return self == other


HOST_METHODS = """
def f(accounts: list[Account]) -> list[str]:
    out: list[str] = []
    for a in accounts:
        a.add_error("bad")
        a.rename("changed")
        out.append(a.shout(times=2))
        owner = a.owner
        if owner is not None:
            out.append(owner.shout())
        out.append(f"{a.same(other=a)} {a.same(accounts[0])}")
    return out


def caught(a: Account) -> str:
    try:
        a.add_error("")
    except ValueError as e:
        return str(e)
    return ""


def uncaught(a: Account) -> None:
    a.add_error("")


def made() -> str:
    return Account("x", None).shout(len(Account("yy", None).shout()))
"""


def test_host_methods(runtime: torva.Runtime) -> None:
    program = runtime.load(HOST_METHODS, Account)
    for p in (
        program,
        runtime.load_wasm(program.to_wasm(), Account),
        runtime.load_wat(program.to_wat(), Account),
    ):
        Account.log.clear()
        accounts = [Account("a", Named("o")), Account("b")]
        assert runtime.call(p, "f", [*accounts]) == [
            *("A!!", "O!", "True True"),
            *("B!!", "True False"),
        ]
        assert Account.log == ["a: bad", "b: bad"]
        assert runtime.call(p, "caught", accounts[0]) == "no message"
        with pytest.raises(ValueError, match="no message"):
            runtime.call(p, "uncaught", accounts[0])
        assert runtime.call(p, "made") == "X!!!"


def test_host_method_alone_needs_the_host(runtime: torva.Runtime) -> None:
    source = "def f(a: Named) -> None:\n    a.rename('b')\n"
    runtime.call(runtime.load(source, Named), "f", Named("a"))


def found(source: str, *types: Any) -> dict[str, str]:
    """The type `torva.analyze` gives for the text of each expression."""
    lines = source.split("\n")
    return {
        lines[e.line - 1][e.column - 1 : e.end_column - 1]: e.type
        for e in torva.analyze(source, *types).expressions
        if e.line == e.end_line
    }


def test_analyze() -> None:
    source = """
from dataclasses import dataclass

@dataclass
class Own:
    n: int

    def add(self, by: int = 1) -> int:
        return self.n + by

def f(accounts: list[Account], own: Own) -> None:
    for account in accounts:
        owner = account.owner
        if owner is not None:
            print("é" + owner.name)
        account.add_error("bad")
    shown = show(own.add(by=2))
"""
    types = found(source, Account, show)
    for text, ty in {
        "accounts": "list[Account]",
        "account": "Account",
        "account.owner": "Named | None",
        "owner.name": "str",
        "account.add_error": "(message: str) -> None",
        "own.add(by=2)": "int",
        "own.add": "(by: int = ...) -> int",
        "shown": "str",
        "self.n": "int",
        "show": "(x: int | str | list[User] | list[float], "
        "n: float | None | str | None = ...) -> str",
    }.items():
        assert types[text] == ty, text

    classes = {c.name: c for c in torva.analyze(source, Account).classes}
    assert classes["Own"].fields == {"n": "int"}
    assert classes["Own"].methods == {"add": "(by: int = ...) -> int"}
    assert classes["Account"].fields == {"name": "str", "owner": "Named | None"}
    assert list(classes["Account"].methods) == ["add_error", "rename", "same", "shout"]


@dataclass_transform(kw_only_default=True)
@dataclass(kw_only=True)
class Base:
    Id: int | None = None
    __torva_origin__: ClassVar[Base | None] = None

    def __init_subclass__(cls) -> None:
        dataclass(kw_only=True)(cls)

    @torva.method
    def refuse(self, why: str) -> str:
        return f"{self.Id}: {why}"


class Thing(Base):
    Name: str | None = None


THING = """
class Thing(Base):
    Name: str | None

    @staticmethod
    def check(new: list[Thing], by: int = 2) -> list[str]:
        found: list[str] = []
        for thing in new:
            found.append(thing.describe(by))
        return found

    def describe(self, by: int) -> str:
        if self.Id is None:
            return self.refuse("new")
        return f"{self.Id * by} {self.Name}"


def named(name: str) -> Thing:
    return Thing(Name=name)


def through(things: list[Thing]) -> list[str]:
    return Thing.check(things, by=3)
"""


class ThingProtocol(Protocol):
    class Thing:
        @staticmethod
        def check(new: list[Thing], by: int) -> list[str]: ...


def test_classes_with_a_host_base(runtime: torva.Runtime) -> None:
    first = runtime.load(THING, Base, Thing, ThingProtocol)
    wasm = runtime.load_wasm(first.to_wasm(), Base, Thing, ThingProtocol)
    wat = runtime.load_wat(first.to_wat(), Base, Thing, ThingProtocol)
    things: list[Any] = [Thing(Id=2, Name="a"), Thing(Name="b")]
    for program in (first, wasm, wat):
        assert runtime.call(program, "Thing.check", things) == ["4 a", "None: new"]
        assert runtime.call(program, "Thing.check", things[:1], 5) == ["10 a"]
        assert runtime.call(program, "through", things[:1]) == ["6 a"]
        assert runtime.call(program, "named", "c") == Thing(Name="c")
        with pytest.raises(RuntimeError, match="no function `Thing.describe`"):
            runtime.call(program, "Thing.describe", things[0], 1)


def test_host_bases_without_the_hosts_class(runtime: torva.Runtime) -> None:
    source = """
class Own(Base):
    n: int

def f() -> str:
    own = Own(Id=7, n=1)
    return own.refuse("no")
"""
    assert runtime.call(runtime.load(source, Base), "f") == "7: no"
    with pytest.raises(torva.CompileError, match="`Own` needs `n`"):
        runtime.load(source.replace(", n=1", ""), Base)


def test_plain_host_bases_need_dataclass(runtime: torva.Runtime) -> None:
    source = "class Named2(Named):\n    n: int\n\n"
    source += "def f() -> str:\n    return Named2('a', 1).name\n"
    with pytest.raises(torva.CompileError, match="needs `@dataclass`"):
        runtime.load(source, Named)
    source = "from dataclasses import dataclass\n@dataclass\n" + source
    assert runtime.call(runtime.load(source, Named), "f") == "a"


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("(Base)", "(Nothing)", "`Nothing` can't be a base"),
        ("(Base)", "(Thing)", "`Thing` can't be a base"),
        ("(Base)", "(Base, Base)", "one base"),
        ("(Base)", "(Base, kw_only=True)", "one base"),
        ("\nclass Thing", "\n@dataclass\nclass Thing", "no decorator is needed"),
        ("Name: str | None", "Name: int | None", "doesn't match the host's"),
        ("Name: str | None", "Other: str | None", "doesn't match the host's"),
        ("Name: str | None", "Id: int | None", "`Base` already has a field `Id`"),
        ("def describe(self", "def refuse(self", "is a host method"),
        ("    @staticmethod\n", "", "or `@staticmethod`"),
        ("    @staticmethod\n", "    @classmethod\n", "except `@staticmethod`"),
        ("new: list[Thing]", "new", "`new` needs a type"),
        ("Thing(Name=name)", "Thing(None, name)", "only takes keyword arguments"),
        ("Thing.check(things, by=3)", "Thing.describe(things)", "no static method"),
        ("Thing.check(things, by=3)", "things[0].check(things)", "is static: call"),
    ],
)
def test_bad_host_bases(runtime: torva.Runtime, old: str, new: str, error: str) -> None:
    assert old in THING
    with pytest.raises(torva.CompileError, match=error):
        runtime.load(THING.replace(old, new, 1), Base, Thing)


def test_protocols_check_static_methods(runtime: torva.Runtime) -> None:
    class Wrong(Protocol):
        class Thing:
            @staticmethod
            def check(new: list[Thing]) -> None: ...

    class NotStatic(Protocol):
        class Thing:
            def check(self) -> None: ...

    with pytest.raises(TypeError, match=r"`Thing\.check` is .*, not "):
        runtime.load(THING, Base, Thing, Wrong)
    with pytest.raises(TypeError, match=r"missing `Thing\.check"):
        runtime.load("", Base, Thing, Wrong)
    with pytest.raises(TypeError, match="can only have static methods"):
        runtime.load(THING, Base, Thing, NotStatic)


def test_protocols_check_top_level_decorated_methods(runtime: torva.Runtime) -> None:
    class Handler(Protocol):
        @staticmethod
        def check(x: int) -> bool: ...

        @classmethod
        def describe(cls, text: str) -> str: ...

    with pytest.raises(TypeError, match=r"missing `check.*missing `describe"):
        runtime.load("", Handler)

    describe = "def describe(text: str) -> str:\n    return text\n"
    with pytest.raises(TypeError, match=r"`check` is \(str\) -> bool"):
        runtime.load(
            "def check(x: str) -> bool:\n    return True\n" + describe, Handler
        )

    program = runtime.load("def check(x: int) -> bool:\n    return x > 0\n" + describe)
    assert (
        runtime.call(runtime.load_wasm(program.to_wasm(), Handler), "check", 1) is True
    )


def test_analyze_classes_with_a_host_base() -> None:
    # a field the host doesn't have yet, one that's wrong, and unfinished code
    source = """
class Thing(Base):
    Name: str | None
    New: int | None
    Bad: Unknown

    @staticmethod
    def check(new: list[Thing]) -> None:
        for thing in new:
            print(thing.New)
            thing.
"""
    types = found(source, Base, Thing)
    assert types["thing"] == "Thing"
    assert types["thing.New"] == "int | None"
    classes = {c.name: c for c in torva.analyze(source, Base, Thing).classes}
    thing = classes["Thing"]
    assert list(thing.fields) == ["Id", "Name", "New"]
    assert list(thing.methods) == ["refuse"]
    assert thing.static_methods == {"check": "(new: list[Thing]) -> None"}


@pytest.mark.parametrize(
    "line",
    [
        "account.",
        "if account.:\n            pass",
        "x = [account.]",
        "x = unknown(account.)",
        "account.add_error(f'{account.}')",
        "account.owner = account.",
        "return account.",
        "while account.",
    ],
)
def test_analyze_incomplete_programs(line: str) -> None:
    source = f"""
import nothing

def broken(x: Unknown) -> None:
    pass

def f(accounts: list[Account]) -> None:
    for account in accounts:
        {line}
        after = account.name
"""
    types = found(source, Account)
    assert types["account"] == "Account"
    assert types["after"] == "str"
    assert "broken" not in types


@pytest.mark.parametrize("bases", ["Shown, Saved", "Saved", "Shown, Sav", "Shown, 1"])
def test_analyze_a_class_without_all_of_its_base(bases: str) -> None:
    source = f"""
from typing import Protocol

class Shown(Protocol):
    def show(self, n: int) -> str: ...

class Saved(Protocol):
    def save(self) -> None: ...

class Own({bases}):
    def show(self, n: int) -> str:
        return str(n)

    def other(self) -> None:
        shown = self.show(1)
"""
    types = found(source)
    assert types["shown"] == "str"
    assert types["self.show"] == "(n: int) -> str"


def test_analyze_rejects_what_the_host_gives() -> None:
    def wrong(x: int = "a") -> None:  # type: ignore[assignment]
        pass

    with pytest.raises(torva.CompileError, match="default of `x`"):
        torva.analyze("", wrong)
    with pytest.raises(TypeError, match="`load` takes"):
        torva.analyze("", 3)  # type: ignore[arg-type]


def test_rejects_host_methods(runtime: torva.Runtime) -> None:
    for body, error in [
        ("a.secret()", "Named has no method `secret`"),
        ("a.shout('x')", "expected int, got str"),
        ("a.shout(1, 2)", "`Named.shout` takes 1 arguments"),
        ("a.shout(self=a)", "has no argument `self`"),
        ("a.rename()", "`Named.rename` needs `name`"),
        ("shout(a)", "unknown function `shout`"),
    ]:
        with pytest.raises(torva.CompileError, match=error):
            runtime.load(f"def f(a: Named) -> None:\n    {body}\n", Named)

    again = """
from dataclasses import dataclass
@dataclass
class Named:
    name: str
    def shout(self) -> str:
        return self.name
"""
    with pytest.raises(torva.CompileError, match="`Named.shout` is a host method"):
        runtime.load(again, Named)
    # without the same name, the program's are added to the host's
    more = again.replace("shout", "quiet")
    source = more + "def f(a: Named) -> str:\n    return a.quiet() + a.shout()\n"
    assert runtime.call(runtime.load(source, Named), "f", Named("a")) == "aA!"

    def lone(self: object) -> str:
        return ""

    wasm = runtime.load("def f(a: Named) -> str:\n    return a.shout()\n", Named)
    for namespace, error in [
        ({}, "needs the host function `Named.shout"),
        ({"shout": torva.method(lone)}, "`Named.shout` to be"),
    ]:
        changed = make_dataclass("Named", [("name", str)], namespace=namespace)
        with pytest.raises(TypeError, match=error):
            runtime.load_wasm(wasm.to_wasm(), changed)

    def untyped(self, x) -> int:  # type: ignore[no-untyped-def]
        return 1

    def static(x: int) -> int:
        return 1

    for function, error in [
        (torva.method(untyped), "parameter `x` needs a type"),
        (staticmethod(torva.method(static)), "methods that take `self`"),
    ]:
        bad = make_dataclass("Bad", [("x", int)], namespace={"m": function})
        with pytest.raises(TypeError, match=error):
            runtime.load("", bad)


def test_rejects_host_functions(runtime: torva.Runtime) -> None:
    def untyped(x) -> int:  # type: ignore[no-untyped-def]
        return 1

    def variadic(*x: int) -> int:
        return 1

    def unsupported(x: set[int]) -> int:
        return 1

    def endless(x: int):  # type: ignore[no-untyped-def]
        return 1

    for function, error in [
        (untyped, "parameter `x` needs a type"),
        (variadic, "not supported"),
        (unsupported, "unsupported type"),
        (endless, "needs a return type"),
        (3, "`load` takes"),
    ]:
        with pytest.raises(TypeError, match=error):
            runtime.load("", function)  # type: ignore[arg-type]

    def mistyped(x: int = 2.5) -> int:  # type: ignore[assignment]
        return 1

    with pytest.raises(torva.CompileError, match="default of `x`") as caught:
        runtime.load("", mistyped)
    assert caught.value.line is None

    for source, error in [
        ("def lookup() -> int:\n    return 1\n", "is a host function"),
        ("def f() -> User | None:\n    return lookup(1)\n", "expected str, got int"),
        ("def f() -> User | None:\n    return lookup()\n", "`lookup` needs `key`"),
        ("def f(lookup: int) -> int:\n    lookup('a')\n    return 1\n", "a variable"),
    ]:
        with pytest.raises(torva.CompileError, match=error):
            runtime.load(source, lookup)


# each is the same in every version of Python that has them
TEMPLATES = [
    't"{x}"',
    't"{(x)}"',
    't"{ x}"',
    't"{x!r}"',
    't"{x!s:>5}"',
    't"{x  +  1}"',
    't"""{(x  # a }\n)}"""',
    't"a{x}b" t"c{y}"',
    't"{{{x}}}"',
    'rt"\\n{x}\\d"',
    't"\\n{x:\\n}"',
    't"{y!a}"',
    "t\"{'}'}\"",
    't""',
    't"{x!=1}"',
    't"{xs[0]:>3d}"',
    't"{t"{x}"}"',
    't"{f"{x}"}"',
    't"é{y}𝄞{y!s:é}"',
    't"{None}{xs}{d}{o}"',
    't"it\'s \\"{x}\\""',
]


@pytest.mark.parametrize("source", TEMPLATES)
def test_templates_match_python(runtime: torva.Runtime, source: str) -> None:
    from string.templatelib import Template

    given: list[Template] = []

    def show(t: Template) -> str:
        given.append(t)
        return repr(t)

    values: dict[str, Any] = {"x": 1, "y": "a", "xs": [1], "d": {"k": 1.5}, "o": None}
    program = runtime.load(
        f"""
def f(x: int, y: str, xs: list[int], d: dict[str, float], o: int | None) -> list[str]:
    t = {source}
    same: list[Template] = [t]
    return [show(t), repr(t), str(t == t and same == [t] and t is t)]
""",
        show,
    )
    expected = repr(eval(source, dict(values)))
    result = runtime.call(program, "f", *values.values())
    assert result == [expected, expected, "True"]
    assert isinstance(given[0], Template)


@dataclass
class Html:
    text: str


def test_tags(runtime: torva.Runtime) -> None:
    from string.templatelib import Template

    def html(template: Annotated[Template, "html"]) -> Html:
        out = ""
        for part in template:
            if isinstance(part, str):
                out += part
                continue
            values = part.value if isinstance(part.value, list) else [part.value]
            for value in values:
                if isinstance(value, Html):
                    out += value.text
                else:
                    out += escape(format(value, part.format_spec))
        return Html(out)

    source = """
from string.templatelib import Template


def page(names: list[str]) -> Html:
    items: list[Html] = []
    for name in names:
        items.append(html(t"<li>{name}</li>"))
    return html(t"<ul>{items}</ul>{1.5:.2f}")


def give(x: int) -> Template:
    return t"a{x}"


def take(t: Template) -> int:
    return 1
"""
    program = runtime.load(source, html)
    for p in (program, runtime.load_wat(program.to_wat(), html)):
        page = runtime.call(p, "page", ["<b>", "c"])
        assert page == Html("<ul><li>&lt;b&gt;</li><li>c</li></ul>1.50")
    given = runtime.call(program, "give", 3)
    assert isinstance(given, Template)
    assert (given.strings, given.values) == (("a", ""), (3,))
    with pytest.raises(TypeError, match="can't pass a Template"):
        runtime.call(program, "take", given)  # type: ignore[arg-type]

    def make() -> Template:
        raise NotImplementedError

    with pytest.raises(torva.CompileError, match="can't return a Template"):
        runtime.load("", make)


@pytest.mark.parametrize(
    ("literal", "error"),
    [
        ("{x=}", "`{x=}` is not supported"),
        ("{x:{x}}", "a format spec can't contain"),
        ("{e}", "can't hold an error"),
        ("{z}", "unknown `z`"),
    ],
)
def test_bad_templates(runtime: torva.Runtime, literal: str, error: str) -> None:
    source = f"""
def f(x: int) -> None:
    try:
        pass
    except ValueError as e:
        t = t"{literal}"
"""
    with pytest.raises(torva.CompileError, match=error):
        runtime.load(source)


@dataclass
class Car:
    name: str
    doors: int = 4


@dataclass
class Boat:
    name: str


def test_result_depends_on_template(runtime: torva.Runtime) -> None:
    from string.templatelib import Template

    tables: dict[str, Any] = {"Car": list[Car], "Boat": list[Boat], "count": int}
    seen: list[tuple[Any, ...]] = []

    def row(sql: Template) -> Any:
        seen.append(sql.values)
        name = sql.strings[0].split()[0]
        if name == "broken":
            raise RuntimeError("the host's fault")
        if name not in tables:
            raise ValueError(f"there is no table `{name}`")
        return tables[name]

    @torva.returns(row)
    def query(limit: int, sql: Template) -> Any:
        name = sql.strings[0].split()[0]
        if name == "count":
            return limit
        if name == "Car":
            return [Car(str(v)) for v in sql.values][:limit]
        return [Boat("b")] if limit else [Car("not a boat")]

    source = """
@dataclass
class Own:
    x: int


def cars(a: str, b: int | None) -> list[Car]:
    return query(5, t"Car {a} {b}")


def mixed(n: int) -> str:
    cars = query(n, t"Car {n}")
    boats = query(sql=t"Boat", limit=n)
    again = query(n, t"Boat")
    return cars[0].name + boats[0].name + again[0].name + str(query(n, t"count") + 1)


def unusual(d: datetime) -> int:
    return query(1, t"count {[d]}{ {1: 2.5} }{Car('c')}{None}{t'{d}'}{True}")


def own() -> int:
    return query(1, t"count {Own(1)}")
"""
    source = (
        "from dataclasses import dataclass\nfrom datetime import datetime\n" + source
    )
    types = (query, Car, Boat)
    program = runtime.load(source, *types)
    assert seen[0] == (str, int | None)
    assert (
        list[datetime],
        dict[int, float],
        Car,
        type(None),
        Template,
        bool,
    ) in seen
    assert (object,) in seen
    again = runtime.load_wasm(program.to_wasm(), *types)
    for p in (program, again, runtime.load_wat(program.to_wat(), *types)):
        assert runtime.call(p, "cars", "x", None) == [Car("x"), Car("None")]
        assert runtime.call(p, "mixed", 1) == "1bb2"
        assert runtime.call(p, "unusual", datetime(2026, 1, 1)) == 1
        with pytest.raises(TypeError, match=r"`query` should return list\[Boat\]"):
            runtime.call(p, "mixed", 0)

    for call, error in [
        ('query(1, t"Boat")', r"expected list\[Car\], got list\[Boat\]"),
        ('query(1, t"Plane")', "there is no table `Plane`"),
        ("query(1, t)", "needs a t-string written in the call"),
        ("query(1)", "`query` needs `sql`"),
        ('query("", t"Car")', "expected int, got str"),
    ]:
        body = f't = t"Car"\n    return {call}'
        with pytest.raises(torva.CompileError, match=error):
            runtime.load(f"def f() -> list[Car]:\n    {body}\n", *types)
    with pytest.raises(torva.CompileError) as caught:
        runtime.load('def f() -> None:\n    x = query(1, t"Plane")\n', *types)
    assert (caught.value.line, caught.value.column) == (2, 18)
    assert caught.value.end_column == 26

    broken = 'def f() -> None:\n    x = query(1, t"broken")\n'
    with pytest.raises(RuntimeError, match="the host's fault"):
        runtime.load(broken, *types)
    with pytest.raises(TypeError, match="`Car`, which wasn't passed to `load`"):
        runtime.load('def f() -> None:\n    x = query(1, t"Car")\n', query)

    tables["count"] = str
    with pytest.raises(TypeError, match="not .* -> str"):
        runtime.load_wasm(program.to_wasm(), *types)
    del tables["count"]
    with pytest.raises(TypeError, match="there is no table `count`"):
        runtime.load_wasm(program.to_wasm(), *types)

    @torva.returns(row)
    def none(limit: int) -> Any:
        raise NotImplementedError

    with pytest.raises(torva.CompileError, match="needs one Template parameter"):
        runtime.load("", none)


DECIMALS = """
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation


def run(ta: str, tb: str) -> list[str]:
    a = Decimal(ta)
    b = Decimal(tb)
    out = [str(a), repr(b), str(a + b), str(a - b), str(a * b), str(-a)]
    out.append(f"{a < b} {a <= b} {a > b} {a >= b} {a == b} {a != b} {[a] == [b]}")
    out.append(f"{a + 3} {7 - a} {2 * a} {a == 5} {5 <= a} {float(a)}")
    out.append(f"{a:.2f} {a:,.1f} {a:010} {a:+.1%} {a:.2e} {a:E} {a:*^20} {a:.3}")
    try:
        out.append(f"{a / b} {a // b} {a % b}")
    except ZeroDivisionError:
        out.append("zero")
    except InvalidOperation:
        out.append("invalid")
    try:
        cents = Decimal("0.01")
        out.append(f"{a.quantize(cents)} {a.quantize(cents, rounding=ROUND_HALF_UP)}")
    except ArithmeticError:
        out.append("too long")
    return out
"""
NUMBERS = [
    "0",
    "-0",
    "0.00",
    "1",
    "-1",
    "5",
    "9.10",
    "9.1",
    "2.675",
    "-2.665",
    "0.125",
    "1E+2",
    "1.50E-9",
    "3",
    "-7",
    "1000000.005",
    "123456789012345678901234567890.5",
    "99999999999999999999999999995",
    "1E+40",
    "1E-40",
]


def test_decimals_match_python(runtime: torva.Runtime) -> None:
    program = runtime.load(DECIMALS)
    python: dict[str, Any] = {}
    exec(DECIMALS, python)  # noqa: S102
    for a in NUMBERS:
        for b in NUMBERS:
            assert runtime.call(program, "run", a, b) == python["run"](a, b), (a, b)


@dataclass
class Invoice:
    total: Decimal
    due: date
    tax: Decimal | None = None
    lines: list[Decimal] = field(default_factory=list)
    rate: Decimal = Decimal("0.10")


def test_decimals_and_dates_with_the_host(runtime: torva.Runtime) -> None:
    def vat(amount: Decimal, on: date) -> Decimal:
        if on.year < 2000:
            raise InvalidOperation("too early")
        return amount * Decimal("0.2")

    source = """
def same(d: Decimal) -> Decimal:
    return d


def day(d: date) -> date:
    return d


def maybe(d: Decimal | None, by: dict[date, Decimal]) -> dict[date, Decimal | None]:
    out: dict[date, Decimal | None] = {}
    for on in by:
        out[on] = by[on]
        if d is None:
            out[on] = None
    return out


def bill(i: Invoice) -> Invoice:
    for line in i.lines:
        i.total += line
    i.tax = vat(i.total, i.due)
    return i


def new(d: date) -> Invoice:
    return Invoice(d.year * Decimal("1.50"), d)


def caught(d: date) -> str:
    try:
        vat(Decimal("1"), d)
    except ArithmeticError as e:
        return str(e)
    return ""


def default(d: Decimal = Decimal("2.50")) -> Decimal:
    return d
"""
    source = "from datetime import date\nfrom decimal import Decimal\n" + source
    program = runtime.load(source, Invoice, vat)
    wat = runtime.load_wat(program.to_wat(), Invoice, vat)
    for p in (program, wat):
        for text in ("1.10", "-0.00", "1E+5", "0E-7", "9" * 38, "1.5E-999"):
            result = runtime.call(p, "same", Decimal(text))
            assert isinstance(result, Decimal)
            assert str(result) == str(Decimal(text))
        for d in (date.min, date.max, date(2024, 2, 29)):
            result = runtime.call(p, "day", d)
            assert type(result) is date
            assert result == d
        day = date(2026, 12, 14)
        by: Any = {day: Decimal("1.0")}
        assert runtime.call(p, "maybe", Decimal(1), by) == by
        assert runtime.call(p, "maybe", None, by) == {day: None}
        bill = Invoice(Decimal("1.10"), day, lines=[Decimal("2.25"), Decimal(3)])
        billed = runtime.call(p, "bill", bill)
        assert isinstance(billed, Invoice)
        assert (str(billed.total), str(billed.tax)) == ("6.35", "1.270")
        assert runtime.call(p, "new", day) == Invoice(Decimal(3039), day)
        assert runtime.call(p, "caught", date(1999, 1, 1)) == "too early"
        with pytest.raises(InvalidOperation, match="too early"):
            runtime.call(p, "bill", Invoice(Decimal(1), date(1999, 1, 1)))
        assert str(runtime.call(p, "default")) == "2.50"
        for bad in (1, 1.5, "1"):
            with pytest.raises(TypeError, match="expects Decimal"):
                runtime.call(p, "same", bad)
        with pytest.raises(TypeError, match="expects date"):
            runtime.call(p, "day", datetime(2026, 1, 1))
        for nan in ("NaN", "Infinity"):
            with pytest.raises(ValueError, match="can't pass"):
                runtime.call(p, "same", Decimal(nan))


def test_decimal_errors(runtime: torva.Runtime) -> None:
    imports = "from decimal import Decimal, InvalidOperation\n"
    program = runtime.load(
        imports
        + """
def make(text: str) -> Decimal:
    return Decimal(text)


def square(d: Decimal) -> Decimal:
    return d * d


def whole(d: Decimal) -> int:
    return int(d)


def nearest(x: float) -> Decimal:
    return Decimal(x)


def over(d: Decimal) -> Decimal:
    return 1 / d


def fail() -> None:
    raise InvalidOperation("no")
"""
    )
    for text in ("", "abc", "1.2.3", "NaN", "1" * 39, "1E+9999999", "1e", "--1"):
        with pytest.raises(InvalidOperation):
            runtime.call(program, "make", text)
    assert str(runtime.call(program, "make", " 1_000.50 ")) == "1000.50"
    with pytest.raises(OverflowError):
        runtime.call(program, "square", Decimal("1E+999999"))
    with pytest.raises(ZeroDivisionError):
        runtime.call(program, "over", Decimal("0.0"))
    with pytest.raises(InvalidOperation, match="no"):
        runtime.call(program, "fail")
    for text in ("-9223372036854775808", "9223372036854775807.9", "-0.9"):
        assert runtime.call(program, "whole", Decimal(text)) == int(Decimal(text))
    for text in ("9223372036854775808", "-9223372036854775809", "1E+30"):
        with pytest.raises(OverflowError):
            runtime.call(program, "whole", Decimal(text))
    for x in (0.1, 0.5, -0.0, 1e300, 5e-324, 1.7976931348623157e308, -2.5):
        assert str(runtime.call(program, "nearest", x)) == str(Decimal(str(x)))
    for x in (math.nan, math.inf):
        with pytest.raises(InvalidOperation):
            runtime.call(program, "nearest", x)
    assert str(runtime.call(program, "make", "0" * 50 + "1" * 38)) == "1" * 38
    with pytest.raises(ValueError, match="up to 38 digits"):
        runtime.call(program, "whole", Decimal("1" * 39))

    for body, error in [
        ("x = Decimal('1') + 1.5", "only with a Decimal or an int, not float"),
        ("x = Decimal('1') < 1.5", "only with a Decimal or an int, not float"),
        ("x: Decimal = 1", "expected Decimal, got int"),
        ("x = Decimal('abc')", "isn't a decimal number"),
        (f"x = Decimal('{'1' * 39}')", "isn't a decimal number"),
        ("x = {Decimal('1'): 1}", "dict keys must be"),
        ("x = Decimal('1').quantize(Decimal('1'), rounding='UP')", "one of `decimal`"),
        ("x = Decimal('1') is Decimal('1')", "unsupported comparison"),
    ]:
        with pytest.raises(torva.CompileError, match=error):
            runtime.load(f"{imports}def f() -> None:\n    {body}\n")
    with pytest.raises(torva.CompileError, match="from decimal import"):
        runtime.load("def f() -> None:\n    raise InvalidOperation('x')\n")


BYTES = r"""
from dataclasses import dataclass, field


@dataclass
class Blob:
    data: bytes = b"\x00'"
    more: bytes | None = None
    parts: list[bytes] = field(default_factory=list)


def both(a: bytes, b: bytes) -> list[str]:
    seen: dict[bytes, int] = {a: 1, b"key": 2}
    seen[b] = 3
    grown = a
    before = grown
    for i in range(3):
        grown += b
        grown = grown + b"\xff" b"\t"
    out = [repr(a), str(b), f"{a}|{b!r}|{grown}", repr(before), repr(seen)]
    out.append(f"{len(a)} {a == b} {a != b} {a + b == b + a} {b in seen}")
    out.append(repr([a, b]) + repr(Blob()) + repr(Blob(a, b, [b, a])))
    out.append(repr(b.join([a, b"", a])) + a.hex() + repr(bytes.fromhex(b.hex())))
    out.append(repr(Blob(a) == Blob(b)) + repr([a] == [b]))
    return out


def ints(data: bytes) -> list[int]:
    out: list[int] = []
    for byte in data:
        if byte == 7:
            continue
        if byte == 9:
            break
        out.append(byte)
    return out


def at(data: bytes, i: int) -> int:
    return data[i]


def made(xs: list[int]) -> bytes:
    return bytes(xs)


def small() -> list[bytes]:
    return [bytes([]), bytes([1, 255]), bytes(b"a"), b"", bytes(bytes([2]))]


def decoded(data: bytes) -> str:
    return data.decode()


def why(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except ValueError as e:
        return str(e)


def encoded(text: str) -> bytes:
    kept = text.encode()
    more = text.encode("UTF-8")
    more += b"!"
    text += "?"
    return kept + more + text.encode()


def unhexed(text: str) -> str:
    try:
        return repr(bytes.fromhex(text))
    except ValueError as e:
        return str(e)


def first(data: bytes | None = b"none") -> int | None:
    if data is None or data == b"":
        return None
    return data[0]


def missing(data: bytes) -> int:
    return {b"a": 1}[data]


def swapped(d: dict[bytes, bytes]) -> dict[bytes, bytes]:
    out: dict[bytes, bytes] = {}
    for key in d:
        out[d[key]] = key
    return out
"""


def some_bytes(rng: random.Random) -> bytes:
    pieces = [b"a", b"'", b'"', b"\\", b"\n", b"\x00", b"\x7f", b"\xff", "é👋".encode()]
    if rng.random() < 0.5:
        return b"".join(rng.choices(pieces, k=rng.randint(0, 6)))
    return rng.randbytes(rng.randint(0, 5))


@pytest.mark.parametrize("memory", [1 << 28, 5 << 30])
def test_bytes_match_python(memory: int) -> None:
    runtime = torva.Runtime(memory=memory)
    program = runtime.load(BYTES)
    python: dict[str, Any] = {}
    exec(BYTES, python)  # noqa: S102
    rng = random.Random(1)

    def check(name: str, *args: Any) -> None:
        try:
            expected = python[name](*args)
        except (LookupError, ValueError) as e:
            kind = ValueError if isinstance(e, ValueError) else type(e)
            with pytest.raises(kind) as caught:
                runtime.call(program, name, *args)
            assert str(caught.value) == str(e), (name, args)
            return
        found = runtime.call(program, name, *args)
        assert (type(found), found) == (type(expected), expected), (name, args)

    for _ in range(400):
        a, b = some_bytes(rng), some_bytes(rng)
        check("both", a, b)
        check("ints", a + bytes([rng.choice([7, 9, 10])]) + b)
        check("at", a, rng.randint(-6, 6))
        check("made", [rng.choice([0, 1, 255, *a]) for _ in range(4)])
        check("first", a)
        check("missing", rng.choice([a, b"a"]))
        check("swapped", {a: b, b: a, b"": b"x"})
        text = "é👋€\x7fa".encode()
        start = rng.randrange(len(text))
        broken = text[start : start + rng.randint(1, 9)] + rng.choice([b"", a])
        for name in ("decoded", "why"):
            check(name, broken)
            check(name, a)
        check(
            "unhexed", "".join(rng.choices("0aF \t\n\x0b\x1fgé", k=rng.randint(0, 5)))
        )
        check("unhexed", a.hex(" ") if a else "")
    for lead in range(256):
        for rest in (
            b"",
            b"a",
            b"\x80",
            b"\x9f\x80",
            b"\xa0",
            b"\x90\x80",
            b"\xbf\xbf\xbf",
        ):
            check("why", b"x" + bytes([lead]) + rest)
    for xs in ([256], [-1], [1, 2**62], []):
        check("made", xs)
    for text in ("", "é", "👋 a"):
        check("encoded", text)
    check("small")
    check("first")
    check("first", None)
    check("at", b"abc", 2**62)
    check("at", b"abc", -(2**63))


def test_bytes_and_the_host(caplog: pytest.LogCaptureFixture) -> None:
    @dataclass
    class Item:
        data: bytes
        other: bytes | None = b"\xff"

    def reverse(data: bytes, items: list[Item]) -> bytes:
        return bytes(reversed(data)) + b"".join(i.data for i in items)

    source = """
from dataclasses import dataclass


def f(items: list[Item]) -> Item:
    for item in items:
        item.data += b"!"
    print(items[0].data, b"it's")
    return Item(reverse(b"ab\\x00", items))
"""
    runtime = torva.Runtime()
    program = runtime.load(source, Item, reverse)
    items = [Item(b"\x01"), Item(b"")]
    with caplog.at_level(logging.INFO):
        found = runtime.call(program, "f", items)
    assert found == Item(b"\x00ba\x01!!", b"\xff")
    assert items[1].data in (b"", b"!")
    again = runtime.load_wasm(program.to_wasm(), Item, reverse)
    assert runtime.call(again, "f", [Item(b"\x02")]) == Item(b"\x00ba\x02!")
    wrongs: list[Any] = ["ab", bytearray(b"a"), [1]]
    for wrong in wrongs:
        with pytest.raises(TypeError):
            runtime.call(runtime.load(BYTES), "decoded", wrong)


def test_bytes_that_are_dropped_are_collected() -> None:
    source = """
def f(n: int) -> int:
    data = b"0123456789" + b""
    for i in range(10):
        data = data + data
    total = 0
    for i in range(n):
        copy = bytes.fromhex(data.hex())
        total += len(copy) + len(copy.decode().encode()) + copy[-1]
    return total
"""
    runtime = torva.Runtime(memory=8 << 20)
    n = 400
    assert runtime.call(runtime.load(source), "f", n) == n * (2 * 10240 + ord("9"))


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("d[0] = 1", "bytes can't be changed"),
        ("d[0] += 1", "bytes can't be changed"),
        ("x = d + s", "expected numbers, got bytes and str"),
        ("x = d == s", "expected numbers, got bytes and str"),
        ("x = d < d", "bytes compare only with `==` and `!=`"),
        ("x = d is d", "bytes compare only with"),
        ("x = bytes(s)", r"with `\.encode\(\)`"),
        ("x = bytes(5)", "can't make bytes from int"),
        ("x = bytes()", "`bytes` takes one argument"),
        ("x = bytes(['a'])", "expected int, got str"),
        ("x = d.decode('latin-1')", "`decode` only takes"),
        ("x = s.encode(encoding='utf-8')", "`encode` only takes"),
        ("x = d.hex(':')", "`hex` takes no arguments"),
        ("x = bytes.fromhex(d)", "expected str, got bytes"),
        ("x = bytes.fromhex()", "`fromhex` takes one argument"),
        ("x = d.join([s])", "expected bytes, got str"),
        ("x = d.split()", "bytes has no method `split`"),
        ("x = f'{d:5}'", "bytes takes no format spec"),
        ("x = d['a']", "expected int, got str"),
        ("x: bytes = 'a'", "expected bytes, got str"),
        ("x: str = b'a'", "expected str, got bytes"),
    ],
)
def test_bad_bytes(runtime: torva.Runtime, body: str, message: str) -> None:
    with pytest.raises(torva.CompileError, match=message):
        runtime.load(f"def f(d: bytes, s: str) -> None:\n    {body}\n")


SLICES = """
from dataclasses import dataclass


@dataclass
class Point:
    x: int


def text(s: str, a: int | None, b: int | None, c: int | None) -> list[str]:
    out = [s[a:b:c], s[a:b], s[a:], s[:b], s[::c], s[a::c], s[:b:c], s[:], s[::]]
    if a is not None and b is not None and c is not None:
        for part in [s[a:b:c], s[a:b], s[a:], s[:b], s[::c]]:
            out.append(part)
    for part in [s[1:], s[:-1], s[::-1], s[-3:], s[::2], s[None:2], s[2:None:None]]:
        out.append(part)
    return out


def data(s: bytes, a: int | None, b: int | None, c: int | None) -> list[bytes]:
    out = [s[a:b:c], s[a:b], s[a:], s[:b], s[::c], s[a::c], s[:b:c], s[:], s[::]]
    for part in [s[1:], s[:-1], s[::-1], s[-3:], s[::2], s[None:2], s[2:None:None]]:
        out.append(part)
    return out


def ints(s: list[int], a: int | None, b: int | None, c: int | None) -> list[list[int]]:
    out = [s[a:b:c], s[a:b], s[a:], s[:b], s[::c], s[a::c], s[:b:c], s[:], s[::]]
    out[0].append(1)
    out[7].append(2)
    out.append(s)
    return out


def bools(s: list[bool], a: int | None, b: int | None, c: int | None) -> list[bool]:
    return s[a:b:c]


def texts(s: list[str], a: int | None, b: int | None, c: int | None) -> list[str]:
    return s[a:b:c]


def starts(a: str, b: str) -> list[bool]:
    return [a.startswith(b), b.startswith(a), a.startswith(a), a.startswith("")]


def starts_bytes(a: bytes, b: bytes) -> list[bool]:
    return [a.startswith(b), b.startswith(a), a.startswith(a), a.startswith(b"")]


def say(log: list[int], n: int) -> int:
    log.append(n)
    return n


def order(n: int) -> str:
    log: list[int] = [9]
    found = log[say(log, 0) : say(log, 3) : say(log, 1)]
    try:
        found = log[say(log, 5) :: say(log, 0)]
    except ValueError as e:
        print(e)
    return repr([log, found])


def shared(n: int) -> str:
    points = [Point(1), Point(2), Point(3)]
    some = points[1:]
    some[0].x = 9
    some.append(Point(4))
    s = "ab"
    s += "c"
    kept = s[:]
    s += "d"
    d = {"k": [1, 2, 3]}
    total = 0
    for i in d["k"][1:]:
        total += i
    for byte in b"abc"[1:]:
        total += byte
    nested = s[len(s[1:]) :][0:1] + "abcdef"[1:5][::-1][1:3]
    return repr([points, some]) + kept + s + str(total) + nested
"""


@pytest.mark.parametrize("memory", [1 << 28, 5 << 30])
def test_slices_match_python(memory: int, caplog: pytest.LogCaptureFixture) -> None:
    runtime = torva.Runtime(memory=memory, logger=logging.getLogger("guest"))
    program = runtime.load(SLICES)
    python: dict[str, Any] = {}
    exec(SLICES, python)  # noqa: S102
    rng = random.Random(2)
    ends = [2**63 - 1, -(2**63), 2**62, -(2**62), 0]

    def check(name: str, *args: Any) -> None:
        try:
            expected = python[name](*copy.deepcopy(args))
        except ValueError as e:
            with pytest.raises(ValueError, match="slice step cannot be zero") as caught:
                runtime.call(program, name, *args)
            assert str(caught.value) == str(e)
            return
        found = runtime.call(program, name, *copy.deepcopy(args))
        assert found == expected, (name, args)

    def bound() -> int | None:
        if rng.random() < 0.2:
            return None
        return rng.choice(ends) if rng.random() < 0.1 else rng.randint(-9, 9)

    for _ in range(600):
        text = "".join(rng.choices("ab\0é€👋", k=rng.randint(0, 7)))
        plain = "".join(rng.choices("abc", k=rng.randint(0, 7)))
        bounds = bound(), bound(), bound()
        check("text", text, *bounds)
        check("text", plain, *bounds)
        check("data", text.encode(), *bounds)
        check("ints", list(range(rng.randint(0, 7))), *bounds)
        check("bools", rng.choices([True, False], k=rng.randint(0, 9)), *bounds)
        check("texts", list(text), *bounds)
        other = text[: rng.randint(0, 7)] + rng.choice(["", "", "a", "é"])
        check("starts", text, other)
        check("starts_bytes", text.encode(), other.encode())
    check("starts_bytes", "é".encode(), b"\xc3")
    assert runtime.call(program, "shared", 0) == python["shared"](0)
    with caplog.at_level(logging.INFO):
        assert runtime.call(program, "order", 0) == python["order"](0)
    assert caplog.messages == ["slice step cannot be zero"]


def test_slices_that_are_dropped_are_collected() -> None:
    source = """
def f(n: int) -> int:
    text = "é" + "0123456789"
    for i in range(10):
        text = text + text
    data = text.encode()
    items = text.split("9")
    total = 0
    for i in range(n):
        total += len(text[1:]) + len(text[::-1]) + len(data[1:]) + len(items[1:])
        if items[-2:][0] != text[-11:][:-1]:
            return -1
    return total
"""
    runtime = torva.Runtime(memory=8 << 20)
    size = 11 * 1024
    each = (size - 1) + size + (size + 1024 - 1) + 1024
    assert runtime.call(runtime.load(source), "f", 1000) == 1000 * each


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("xs[1:2] = [1]", "a slice of a list can't be changed"),
        ("xs[:] += [1]", "a slice of a list can't be changed"),
        ("b[1:2] = b'a'", "bytes can't be changed"),
        ("s[1:2] = 'a'", "str can't be indexed"),
        ("x = d[1:2]", r"dict\[str, int\] has no slices"),
        ("x = xs['a':]", "a slice takes ints, not str"),
        ("x = xs[:1.5]", "a slice takes ints, not float"),
        ("x = xs[1:2, 3]", "unsupported expression"),
        ("x = s[0]", "str can't be indexed"),
        ("x = s.startswith(b)", "expected str, got bytes"),
        ("x = b.startswith(s)", "expected bytes, got str"),
        ("x = s.startswith()", "`startswith` takes one argument, a str"),
        ("x = b.startswith(b, 1)", "`startswith` takes one argument, a bytes"),
        ("x = xs.startswith(s)", r"list\[int\] has no method `startswith`"),
    ],
)
def test_bad_slices(runtime: torva.Runtime, body: str, message: str) -> None:
    signature = "s: str, b: bytes, xs: list[int], d: dict[str, int]"
    with pytest.raises(torva.CompileError, match=message):
        runtime.load(f"def f({signature}) -> None:\n    {body}\n")


def test_dates_match_python(runtime: torva.Runtime) -> None:
    source = """
from datetime import date, datetime, timedelta


def run(a: date, b: date, t: timedelta, s: datetime) -> list[str]:
    out = [str(a), repr(a), a.isoformat(), f"{a.weekday()} {a.year} {a.month} {a.day}"]
    out.append(f"{a - b} {a < b} {a <= b} {a == b} {a != b} {a > b} {a >= b}")
    out.append(f"{s.date()} {s.date() == a} {date(a.year, a.month, 1)}")
    out.append(f"{[a, b]} { {a: 1, b: 2} } {a in {b: 1} }")
    try:
        out.append(f"{a + t} {t + a}")
        out.append(f"{a - t}")
    except OverflowError:
        out.append("overflow")
    return out
"""
    python: dict[str, Any] = {}
    exec(source, python)  # noqa: S102
    program = runtime.load(source)
    days = [date.min, date(1969, 12, 31), date(2024, 2, 29), date.max]
    gaps = [timedelta(hours=n) for n in (-25, -24, -1, 0, 1, 23, 24, 10_000)]
    for a in days:
        for b in days:
            for t in gaps:
                args = (a, b, t, datetime(b.year, b.month, b.day, 23, 59, tzinfo=UTC))
                assert runtime.call(program, "run", *args) == python["run"](*args)

    today = runtime.load(
        "from datetime import date\n\ndef f() -> date:\n    return date.today()\n"
    )
    now = datetime(2026, 12, 14, 23, 59, tzinfo=UTC)
    assert runtime.call(today, "f", now=now) == date(2026, 12, 14)
    with pytest.raises(ValueError, match="out of range"):
        bad = "def f() -> date:\n    return date(2026, 2, 29)\n"
        runtime.call(runtime.load("from datetime import date\n" + bad), "f")


@dataclass
class Event:
    at: datetime
    on: date
    cost: Decimal


def test_host_types_need_no_import(runtime: torva.Runtime) -> None:
    event = Event(datetime(2026, 1, 2, tzinfo=UTC), date(2026, 1, 2), Decimal(3))
    cases: list[tuple[str, Any, int | bool]] = [
        ("def f(d: datetime) -> int:\n    return d.year\n", event.at, 2026),
        ("def f(d: 'list[date]') -> int:\n    return d[0].day\n", [event.on], 2),
        ("def f(e: Event) -> int:\n    return e.at.year + e.on.day\n", event, 2028),
        ("def f(e: Event) -> bool:\n    return e == e and e.cost > 2\n", event, True),
    ]
    for source, arg, expected in cases:
        assert runtime.call(runtime.load(source, Event), "f", arg) == expected


@dataclass(frozen=True)
class Known:
    name: str
    inner: Known | None = None
    __torva_origin__: ClassVar[Known | None] = None
    seen: ClassVar[list[Known | None]] = []

    @torva.method
    def see(self) -> None:
        self.seen.append(self.__torva_origin__)


@dataclass
class Empty:
    __torva_origin__: ClassVar[Empty | None] = None


ORIGINS = """
def f(items: list[Known]) -> list[Known]:
    for item in items:
        item.see()
    found = find("x")
    found.see()
    items[0].name = "changed"
    items[0].inner = items[1]
    made = Known(items[0].name)
    made.see()
    return [items[1], items[0], made, found]


def same(a: Known, b: Known | None, c: dict[str, Known]) -> list[Known | None]:
    return [a, b, c["k"], a]


def empty(a: Empty, b: Empty) -> list[Empty]:
    return [b, Empty(), a]
"""


def test_origins(runtime: torva.Runtime) -> None:
    kept = Known("x")

    def find(name: str) -> Known:
        assert name == "x"
        return kept

    program = runtime.load(ORIGINS, Known, Empty, find)
    # equal, so only which object each is tells them apart
    a, b = Known("a"), Known("a")
    Known.seen.clear()
    results: Any = runtime.call(program, "f", [a, b])
    assert [id(o) for o in Known.seen] == [id(o) for o in (a, b, kept, None)]
    origins = [r.__torva_origin__ for r in results]
    assert [id(o) for o in origins] == [id(o) for o in (b, a, None, kept)]
    assert results[1] == Known("changed", b)
    assert results[1].inner.__torva_origin__ is b
    assert a == Known("a") and "__torva_origin__" not in vars(a)

    # a copy passed back is its own copies' origin
    again: Any = runtime.call(program, "same", results[0], None, {"k": b})
    assert again[0].__torva_origin__ is results[0] is again[3].__torva_origin__
    assert again[1] is None and again[2].__torva_origin__ is b

    x, y = Empty(), Empty()
    empties: Any = runtime.call(program, "empty", x, y)
    assert [id(e.__torva_origin__) for e in empties] == [id(y), id(None), id(x)]


def test_origin_of_a_default(runtime: torva.Runtime) -> None:
    default = Known("d")

    def give(a: Known = default) -> Known:
        assert a == default and a.__torva_origin__ is None
        return a

    program = runtime.load("def f() -> Known:\n    return give()\n", give)
    assert runtime.call(program, "f") == default


def test_origins_are_only_for_classes_that_ask(runtime: torva.Runtime) -> None:
    program = runtime.load("def f(a: Named) -> Named:\n    return a\n", Named)
    assert vars(runtime.call(program, "f", Named("a"))) == {"name": "a"}


def test_slotted_origins_need_a_writable_slot(runtime: torva.Runtime) -> None:
    @dataclass(slots=True)
    class ReadOnly:
        name: str
        __torva_origin__: ClassVar[object | None] = None

    with pytest.raises(
        TypeError, match="`ReadOnly` needs a writable instance attribute"
    ):
        runtime.load("", ReadOnly)

    class OriginSlot:
        __slots__ = ("__torva_origin__",)
        __torva_origin__: object | None

    @dataclass(slots=True, frozen=True)
    class Item(OriginSlot):
        name: str

    source = "def f(x: Item) -> list[Item]:\n    return [x, Item('new')]\n"
    program = runtime.load(source, Item)
    original = Item("original")
    copies: Any = runtime.call(program, "f", original)
    assert copies == [original, Item("new")]
    assert copies[0].__torva_origin__ is original
    assert copies[1].__torva_origin__ is None


@pytest.mark.parametrize(
    "expression", ["(" * 50_000 + "1" + ")" * 50_000, "1" + " + 1" * 50_000]
)
def test_deep_source(runtime: torva.Runtime, expression: str) -> None:
    source = f"def f() -> int:\n    return {expression}\n"
    with pytest.raises(torva.CompileError, match="200 levels deep") as e:
        runtime.load(source)
    assert e.value.line == 2
    assert torva.analyze(source).expressions == []


ABANDONED_BY_BREAK = """
        for i in range(1):
            try:
                return 2
            finally:
                break
"""
ABANDONED_BY_ERROR = """
        try:
            try:
                return 2
            finally:
                raise ValueError("")
        except ValueError:
            pass
"""
NOT_ABANDONED = """
        return 2
"""


@pytest.mark.parametrize(
    ("body", "expected"),
    [(ABANDONED_BY_BREAK, 1), (ABANDONED_BY_ERROR, 1), (NOT_ABANDONED, 2)],
)
def test_return_abandoned_in_finally(
    runtime: torva.Runtime, body: str, expected: int
) -> None:
    source = f"def f() -> int:\n    try:\n        return 1\n    finally:{body}"
    assert runtime.call(runtime.load(source), "f") == expected


def test_cpu_timeout() -> None:
    def wait() -> None:
        time.sleep(0.3)

    runtime = torva.Runtime(timeout=60, cpu_timeout=0.1)
    program = runtime.load(
        "def waits() -> int:\n    wait()\n    return 1\n\n"
        "def spin() -> None:\n    while True:\n        pass\n",
        wait,
    )
    assert runtime.call(program, "waits") == 1
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        runtime.call(program, "spin")
    assert time.monotonic() - start < 30
    with pytest.raises(TypeError):
        torva.Runtime(cpu_timeout=-1)


WAITS = """
def add(a: int, b: int) -> int:
    return fetch(a) + fetch(b)


def caught(n: int) -> str:
    try:
        fetch(n)
    except ValueError as e:
        return str(e)
    return "fine"


def mixed(n: int) -> str:
    print("got", n)
    return f"{fetch(n):>4} {double('ab')} {[n]}"


def spin() -> None:
    while True:
        pass
"""


async def fetch(n: int) -> int:
    """Waits, then fails if it's given 0."""
    await asyncio.sleep(0.1)
    if n == 0:
        raise ValueError("no")
    return n * 10


def double(s: str) -> str:
    return s * 2


def test_suspends() -> None:
    runtime = torva.Runtime(timeout=30)
    program = runtime.load(WAITS, fetch, double)

    async def main() -> None:
        with ThreadPoolExecutor(1) as executor:

            async def call(name: str, *args: Any) -> Any:
                return await runtime.call_async(program, name, *args, executor=executor)

            start = time.monotonic()
            results = await asyncio.gather(*(call("add", i, 1) for i in range(1, 101)))
            assert results == [i * 10 + 10 for i in range(1, 101)]
            # one after another, they would take 20 seconds
            assert time.monotonic() - start < 4

            assert await call("caught", 0) == "no"
            assert await call("caught", 1) == "fine"
            assert await call("mixed", 2) == "  20 abab [2]"
            with pytest.raises(ValueError, match="no") as caught:
                await call("add", 0, 1)
            assert caught.traceback[-1].name == "fetch"
            with pytest.raises(TypeError, match="takes 2 arguments"):
                await call("add", 1)
        # and on the loop's own threads
        assert await runtime.call_async(program, "add", 1, 2) == 30

    asyncio.run(main())
    for again in (program, runtime.load_wasm(program.to_wasm(), fetch, double)):
        with pytest.raises(TypeError, match="`fetch`, which is async.*`call_async`"):
            runtime.call(again, "add", 1, 2)


def test_calls_at_once() -> None:
    async def main() -> None:
        waiting, everyone = 0, asyncio.Event()

        async def wait(n: int) -> int:
            nonlocal waiting
            waiting += 1
            if waiting == 1000:
                everyone.set()
            await go.wait()
            return n

        go = asyncio.Event()
        runtime = torva.Runtime(timeout=60)
        program = runtime.load("def f(n: int) -> int:\n    return wait(n)\n", wait)
        calls = [
            asyncio.ensure_future(runtime.call_async(program, "f", i))
            for i in range(1500)
        ]
        await everyone.wait()
        await asyncio.sleep(0.2)
        assert waiting == 1000
        go.set()
        assert await asyncio.gather(*calls) == list(range(1500))

    asyncio.run(main())


QUEUED = """\
def waits(n: int) -> int:
    return wait(n)


def quick(n: int) -> int:
    return n
"""


def test_calls_wait_their_turn_in_order() -> None:
    async def main() -> None:
        order, going = [], asyncio.Queue()

        async def wait(n: int) -> int:
            order.append(n)
            await going.get()
            return n

        runtime = torva.Runtime(timeout=60, calls=1)
        program = runtime.load(QUEUED, wait)
        with ThreadPoolExecutor(1) as executor:
            calls = []
            for i in range(5):
                call = runtime.call_async(program, "waits", i, executor=executor)
                calls.append(asyncio.ensure_future(call))
                await asyncio.sleep(0.05)
            assert order == [0]
            # those that wait take no thread
            loop = asyncio.get_running_loop()
            assert await loop.run_in_executor(executor, int, "5") == 5
            # one that's cancelled is passed over
            calls[2].cancel()
            for _ in range(4):
                going.put_nowait(None)
            results = await asyncio.gather(*calls, return_exceptions=True)
        assert isinstance(results.pop(2), asyncio.CancelledError)
        assert results == order == [0, 1, 3, 4]
        # cancelling one that has its turn gives that to the next
        first = asyncio.ensure_future(runtime.call_async(program, "waits", 5))
        await asyncio.sleep(0.05)
        second = asyncio.ensure_future(runtime.call_async(program, "quick", 6))
        await asyncio.sleep(0.05)
        assert not second.done()
        first.cancel()
        assert await second == 6

    asyncio.run(main())


def test_async_calls_wait_for_the_caller_and_loader() -> None:
    async def main() -> None:
        started = [asyncio.Event(), asyncio.Event()]
        finish = [asyncio.Event(), asyncio.Event()]

        async def wait(n: int) -> int:
            started[n].set()
            await finish[n].wait()
            return n

        loader = torva.Runtime(calls=1)
        caller = torva.Runtime(calls=1)
        loaded = loader.load(QUEUED, wait)
        local = caller.load(QUEUED, wait)
        with ThreadPoolExecutor(1) as executor:
            async with asyncio.timeout(5):
                first = asyncio.create_task(
                    loader.call_async(loaded, "waits", 0, executor=executor)
                )
                second = asyncio.create_task(
                    caller.call_async(local, "waits", 1, executor=executor)
                )
                await asyncio.gather(*(event.wait() for event in started))
                queued = asyncio.create_task(
                    caller.call_async(loaded, "quick", 2, executor=executor)
                )
                await asyncio.sleep(0)
                assert not queued.done()
                finish[1].set()
                assert await second == 1
                loop = asyncio.get_running_loop()
                assert await loop.run_in_executor(executor, int, "3") == 3
                assert not queued.done()
                finish[0].set()
                assert await first == 0
                assert await queued == 2

    asyncio.run(main())


def test_a_wait_for_a_turn_times_out() -> None:
    async def wait(n: int) -> int:
        await asyncio.sleep(60)
        return n

    async def main() -> None:
        runtime = torva.Runtime(timeout=0.5, cpu_timeout=0.2, calls=1)
        program = runtime.load(QUEUED, wait)
        # the bad argument fails without waiting
        first = asyncio.ensure_future(runtime.call_async(program, "waits", 1))
        await asyncio.sleep(0.3)
        with pytest.raises(TypeError, match="expects int"):
            await runtime.call_async(program, "quick", "1")
        # waits longer than its `cpu_timeout`, then gets its turn
        late = asyncio.ensure_future(runtime.call_async(program, "quick", 2))
        with pytest.raises(RuntimeError, match="timed out while it waited"):
            await first
        assert await late == 2

        first = asyncio.ensure_future(runtime.call_async(program, "waits", 1))
        second = asyncio.ensure_future(runtime.call_async(program, "waits", 2))
        for call in (first, second):
            with pytest.raises(RuntimeError, match="timed out while it waited"):
                await call
        assert await runtime.call_async(program, "quick", 3) == 3

    asyncio.run(main())


def test_threads_wait_their_turn() -> None:
    running, most, lock = 0, 0, threading.Lock()

    def wait(n: int) -> int:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.01)
        with lock:
            running -= 1
        return n

    runtime = torva.Runtime(timeout=60, calls=3)
    program = runtime.load(QUEUED, wait)
    with ThreadPoolExecutor(12) as executor:
        call = functools.partial(runtime.call, program, "waits")
        assert list(executor.map(call, range(60))) == list(range(60))
    assert most == 3

    nested = torva.Runtime(timeout=0.3, calls=1)

    def again(n: int) -> int:
        result = nested.call(inner, "quick", n)
        assert isinstance(result, int)
        return result

    inner = nested.load("def quick(n: int) -> int:\n    return n\n")
    outer = nested.load("def f() -> int:\n    return again(1)\n", again)
    # The outer call's deadline passes before the inner wait reports its own.
    with pytest.raises(RuntimeError, match="timed out"):
        nested.call(outer, "f")
    assert nested.call(inner, "quick", 4) == 4
    with pytest.raises(RuntimeError, match="at least 1"):
        torva.Runtime(calls=0)


@dataclass
class Item:
    name: str
    tags: dict[str, list[int]]
    __torva_origin__: ClassVar[Any] = None

    @torva.method
    async def rename(self, by: str = "!") -> Item:
        await asyncio.sleep(0)
        assert self.__torva_origin__ is not None
        return Item(self.name + by, {**self.tags, by: [1]})

    @torva.method
    def size(self) -> int:
        return len(self.tags)


def test_suspends_with_values() -> None:
    kept = Item("a", {str(i): [i] for i in range(50)})

    source = """
def f(item: Item) -> list[Item]:
    items = [item]
    for i in range(20):
        new = item.rename(str(i) + "x")
        items.append(new)
    print(len(items))
    return items


def sizes(items: list[Item]) -> int:
    n = 0
    for item in items:
        n += item.size()
    return n
"""
    lines: list[str] = []

    class Log:
        info = lines.append

    logged = torva.Runtime(logger=Log())  # type: ignore[arg-type]
    program = logged.load(source, Item)

    async def main() -> None:
        items: Any = await logged.call_async(program, "f", kept)
        assert items[0].__torva_origin__ is kept
        assert items[1:] == [
            Item(f"a{i}x", {**kept.tags, f"{i}x": [1]}) for i in range(20)
        ]
        assert await logged.call_async(program, "sizes", items) == 50 + 20 * 51

    asyncio.run(main())
    assert lines == ["21"]


def test_suspends_for_templates() -> None:
    from string.templatelib import Template

    @torva.returns(lambda template: int)
    async def count(template: Template) -> Any:
        await asyncio.sleep(0)
        return template.interpolations[0].value

    runtime = torva.Runtime(timeout=30)
    source = "def f(n: int) -> int:\n    return count(t'{n}') + 1\n"
    program = runtime.load(source, count)
    assert asyncio.run(runtime.call_async(program, "f", 4)) == 5


def test_suspended_host_functions_run_where_they_should() -> None:
    runtime = torva.Runtime(timeout=30)
    user = contextvars.ContextVar("user", default="nobody")
    threads: list[int] = []

    async def on_loop() -> str:
        assert asyncio.current_task() is task
        threads.append(threading.get_ident())
        return user.get()

    def on_thread(deep: int) -> str:
        threads.append(threading.get_ident())

        # Python checks how much of the thread's stack is left
        def down(n: int) -> int:
            return 0 if n == 0 else 1 + down(n - 1)

        assert down(deep) == deep
        with pytest.raises(RecursionError):
            down(1_000_000)
        # a call within a call
        return f"{user.get()} {runtime.call(inner, 'g')}"

    inner = runtime.load("def g() -> int:\n    return 7\n")
    program = runtime.load(
        "def f() -> str:\n    return on_loop() + ' ' + on_thread(500)\n",
        on_loop,
        on_thread,
    )

    async def main() -> None:
        nonlocal task
        task = asyncio.current_task()
        user.set("ann")
        assert await runtime.call_async(program, "f") == "ann ann 7"

    task = None
    asyncio.run(main())
    assert threads[0] == threading.get_ident() != threads[1]


def test_suspended_calls_take_turns() -> None:
    runtime = torva.Runtime(timeout=30)
    program = runtime.load(WAITS, fetch, double)
    limited = torva.Runtime(timeout=30, cpu_timeout=0.5)
    spinning = limited.load(WAITS, fetch, double)

    async def main() -> None:
        with ThreadPoolExecutor(1) as executor:
            spins = [
                asyncio.ensure_future(
                    limited.call_async(spinning, "spin", executor=executor)
                )
                for _ in range(3)
            ]
            added = await runtime.call_async(program, "add", 1, 2, executor=executor)
            assert added == 30
            assert not any(spin.done() for spin in spins)
            for spin in spins:
                with pytest.raises(RuntimeError, match="timed out"):
                    await spin

    asyncio.run(main())


def test_stops_suspended_calls() -> None:
    stopped: list[str] = []

    async def forever() -> int:
        try:
            await asyncio.sleep(1000)
        except asyncio.CancelledError:
            stopped.append("forever")
            raise
        return 1

    async def fails() -> int:
        raise TimeoutError("its own")

    runtime = torva.Runtime(timeout=0.3)
    source = """
def f() -> int:
    try:
        return forever()
    except Exception:
        return 0


def g() -> int:
    return fails()


def spin() -> None:
    while True:
        pass
"""
    program = runtime.load(source, forever, fails)

    async def main() -> None:
        with pytest.raises(RuntimeError, match="timed out"):
            await runtime.call_async(program, "f")
        assert stopped == ["forever"]
        with pytest.raises(TimeoutError, match="its own"):
            await runtime.call_async(program, "g")
        with pytest.raises(RuntimeError, match="timed out"):
            await runtime.call_async(program, "spin")

        patient = torva.Runtime(timeout=1000)
        loaded = patient.load(source, forever, fails)
        with ThreadPoolExecutor(1) as executor:
            for name in ("f", "spin"):
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0.1):
                        await patient.call_async(loaded, name, executor=executor)
            # the thread is free again, so leaving this doesn't block
        assert stopped == ["forever"] * 2
        # one that's never awaited
        patient.call_async(loaded, "f").close()

    asyncio.run(main())


@pytest.mark.parametrize("raises", [False, True])
def test_short_call_times_out_in_host_function(raises: bool) -> None:
    def slow() -> int:
        time.sleep(0.2)
        if raises:
            raise LookupError("callback failed")
        return 42

    runtime = torva.Runtime(timeout=0.075)
    program = runtime.load("def f() -> int:\n    return slow()\n", slow)
    with pytest.raises(RuntimeError, match="timed out"):
        runtime.call(program, "f")
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(runtime.call_async(program, "f"))


def test_sync_host_work_counts_toward_cpu_timeout_in_both_modes() -> None:
    def work() -> int:
        end = time.thread_time() + 0.08
        while time.thread_time() < end:
            pass
        return 42

    runtime = torva.Runtime(timeout=5, cpu_timeout=0.02)
    program = runtime.load("def f() -> int:\n    return work()\n", work)
    with pytest.raises(RuntimeError, match="timed out"):
        runtime.call(program, "f")
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(runtime.call_async(program, "f"))


def test_async_deadline_includes_waiting_for_executor() -> None:
    runtime = torva.Runtime(timeout=0.075, calls=1)
    program = runtime.load("def f() -> int:\n    return 42\n")
    release = threading.Event()

    async def main() -> None:
        with ThreadPoolExecutor(1) as executor:
            try:
                busy = executor.submit(release.wait)
                with pytest.raises(RuntimeError, match="timed out"):
                    await asyncio.wait_for(
                        runtime.call_async(program, "f", executor=executor), 3
                    )
            finally:
                release.set()
            assert busy.result()
            assert await runtime.call_async(program, "f", executor=executor) == 42

    asyncio.run(main())


def test_call_async_preserves_package(runtime: torva.Runtime) -> None:
    filename = torva.__file__
    program = runtime.load("def f() -> int:\n    return 42\n")
    assert asyncio.run(runtime.call_async(program, "f")) == 42
    assert torva.__file__ == filename
    assert "call_async" not in vars(torva)


UNASSIGNED = """
def branch(n: int) -> int:
    if n > 0:
        x = n
    return x


def text(n: int) -> str:
    print("leftover")
    if n > 0:
        s = "set"
    return s


def empty_loop(n: int) -> int:
    for i in range(n):
        last = i * 2
    return i + last


def failed(n: int) -> int:
    try:
        x = 1 // n
    except ZeroDivisionError:
        print("caught")
    return x


def record(n: int) -> int | None:
    if n > 0:
        node = Node(n)
    node.value = 7
    return node.value


def items(n: int) -> list[int]:
    if n > 0:
        xs = [n]
    xs.append(1)
    return xs


def augmented(n: int) -> int:
    if n > 0:
        x = 1
    x += 1
    return x


def later_in_loop(n: int) -> int:
    total = 0
    if n > 1:
        x = 5
    for i in range(3):
        if i > n:
            total += x
        x = i
    return total


def found(n: int) -> int:
    while True:
        try:
            x = 6 // n
            break
        except ZeroDivisionError:
            n += 1
    return x


def finished(n: int) -> int:
    try:
        if n > 0:
            x = n
        y = 2
    finally:
        z = 3
    return y + z + x


def error(n: int) -> str:
    try:
        print(1 // n)
    except ZeroDivisionError as e:
        kept = e
    return str(kept)


def caught(n: int) -> str:
    try:
        return str(branch(n))
    except NameError as e:
        return str(e)


def either(n: int) -> int:
    if n > 0:
        x = 1
    else:
        x = 2
    return x
"""


@pytest.mark.parametrize("n", [0, 1, 2])
def test_unassigned_variables_match_python(
    n: int, caplog: pytest.LogCaptureFixture
) -> None:
    runtime = torva.Runtime(logger=logging.getLogger("guest"))
    program = runtime.load(UNASSIGNED, Node)
    python: dict[str, Any] = {"Node": Node}
    exec(UNASSIGNED, python)  # noqa: S102

    def outcome(call: Callable[[], object]) -> str:
        try:
            return repr(call())
        except Exception as e:  # noqa: BLE001
            return repr(e)

    unbound = set()
    names = [name for name in python if callable(python[name]) and name != "Node"]
    with caplog.at_level(logging.INFO), contextlib.redirect_stdout(io.StringIO()):
        for name in names:
            got = outcome(functools.partial(runtime.call, program, name, n))
            assert got == outcome(functools.partial(python[name], n)), name
            if got.startswith("UnboundLocalError"):
                unbound.add(name)
    if n == 0:
        fine = {"caught", "either", "error", "found", "later_in_loop"}
        assert unbound == set(names) - fine


def test_assigned_variables_are_not_checked(runtime: torva.Runtime) -> None:
    def checks(body: str) -> bool:
        source = f"def f(n: int) -> int:\n{body}    return x\n"
        return "cannot access local" in runtime.load(source).to_wat()

    assert checks("    if n > 0:\n        x = 1\n")
    assert not checks("    if n > 0:\n        x = 1\n    else:\n        x = 2\n")
    assert not checks("    if n > 0:\n        x = 1\n    else:\n        return 0\n")
    assert not checks("    x = 0\n    for x in range(n):\n        pass\n")


def test_float_division_matches_python(runtime: torva.Runtime) -> None:
    source = """
def mod(a: float, b: float) -> float:
    return a % b


def floor(a: float, b: float) -> float:
    return a // b
"""
    program = runtime.load(source)
    inf = float("inf")
    tiny, least = 5e-324, sys.float_info.min
    edges = [0.0, 0.1, 0.3, 1.0, 3.0, 5.0, 2.0**53, 1e308, tiny, least, least * 0.7]
    edges += [1e22, 1e-300, inf]
    values = [*edges, *(-x for x in edges), float("nan")]
    rng = random.Random(0)
    pairs = [(a, b) for a in values for b in values]
    pairs += [
        (rng.randint(-999, 999) / 10, rng.randint(-99, 99) / 10) for _ in range(2000)
    ]
    pairs += [
        (math.ldexp(rng.random(), rng.randint(-1073, 1023)), -rng.random())
        for _ in range(500)
    ]
    for a, b in pairs:
        if b == 0:
            with pytest.raises(ZeroDivisionError):
                runtime.call(program, "mod", a, b)
            continue
        # `repr` tells 0.0 from -0.0
        assert repr(runtime.call(program, "mod", a, b)) == repr(a % b), (a, b)
        assert repr(runtime.call(program, "floor", a, b)) == repr(a // b), (a, b)


@pytest.mark.parametrize("size", [65_400, 65_500, 200_000])
def test_long_string_literals(runtime: torva.Runtime, size: int) -> None:
    source = f'def f(s: str) -> str:\n    return "{"x" * size}" + s\n'
    assert runtime.call(runtime.load(source), "f", "é") == "x" * size + "é"


def test_too_much_code_is_a_compile_error(runtime: torva.Runtime) -> None:
    params = ", ".join(f"a{i}: int = {i}" for i in range(900))
    calls = "    g()\n" * 1000
    source = f"def g({params}) -> int:\n    return a0\ndef f() -> None:\n{calls}"
    with pytest.raises(torva.CompileError, match="in `f`: the function is too long"):
        runtime.load(source)


PRINTS = """
def inner(n: int) -> int:
    print("inner", n)
    return 10 // n


def f(n: int) -> int:
    print("x", inner(n), None, 1.5, [inner(n)], True, n)
    try:
        print("lost", inner(0))
    except ZeroDivisionError:
        print("caught")
    xs = [1]
    print(xs, inner(1))
    return n
"""


def test_print_evaluates_its_arguments_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    matches_python(PRINTS, "f", (2,), caplog)


def test_memory_is_not_a_function_name(runtime: torva.Runtime) -> None:
    with pytest.raises(torva.CompileError, match="can't be named `memory`") as e:
        runtime.load("def memory() -> int:\n    return 1\n")
    assert (e.value.line, e.value.column) == (1, 5)
    source = """
@dataclass
class A:
    @staticmethod
    def memory(memory: int) -> int:
        return memory
"""
    program = runtime.load("from dataclasses import dataclass\n" + source)
    assert runtime.call(program, "A.memory", 3) == 3


FORKS = """
import os, signal, time, torva

SPIN = "def spin() -> None:\\n    while True:\\n        pass\\n"
DEEP = "def deep(n: int) -> int:\\n    return deep(n + 1) + 1\\n"

def fails(runtime, program, name, *args):
    try:
        runtime.call(program, name, *args)
    except RuntimeError as e:
        return str(e)

runtime = torva.Runtime(timeout=0.2)
other = torva.Runtime(timeout=0.2)
program = runtime.load(SPIN + DEEP)
assert "timed out" in fails(runtime, program, "spin")

def child():
    signal.alarm(30)  # ends it if something hangs
    # a program of a runtime that isn't the one calling it
    assert "timed out" in fails(other, program, "spin")
    assert "timed out" in fails(runtime, program, "spin")
    assert "recursed" in fails(runtime, program, "deep", 0)
    assert "timed out" in fails(runtime, runtime.load(SPIN), "spin")
    new = torva.Runtime(timeout=0.2)
    assert "timed out" in fails(new, new.load(SPIN), "spin")

def fork(run):
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            run()
            code = 0
        finally:
            os._exit(code)
    assert os.waitpid(pid, 0)[1] == 0

def grandchild():
    child()
    fork(child)

fork(grandchild)
child()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_calls_in_a_forked_process() -> None:
    command = [sys.executable, "-W", "ignore::DeprecationWarning", "-c", FORKS]
    ran = subprocess.run(
        command, capture_output=True, text=True, timeout=120, check=False
    )
    assert ran.returncode == 0, ran.stderr


DICTS = """
def same(d: dict[str, int], words: list[str]) -> bool:
    mine: dict[str, int] = {}
    for i in range(len(words)):
        if words[i] not in d or d[words[i]] != i:
            return False
        mine[words[i]] = i
    return mine == d and d == mine


def size(d: dict[int, int]) -> int:
    return len(d)


def sizes(d: dict[str, int]) -> int:
    return len(d)


def same_ints(d: dict[int, int], ints: list[int]) -> bool:
    for i in range(len(ints)):
        if ints[i] not in d or d[ints[i]] != i:
            return False
    return True


def build(keys: list[int]) -> int:
    d: dict[int, int] = {}
    for key in keys:
        d[key] = 1
    return len(d)


def builds(keys: list[str]) -> int:
    d: dict[str, int] = {}
    for key in keys:
        d[key] = 1
    return len(d)
"""


def test_host_and_program_hash_alike(runtime: torva.Runtime) -> None:
    # every length around the hash's blocks, and keys that differ only in NULs
    text = "aé\0z" * 10
    parts = [text[i:j] for i in range(5) for j in range(i, 40)]
    parts += ["\0" * n for n in range(1, 30)]
    parts += ["x" * n for n in (255, 256, 257, 1000)]
    words: list[Any] = list(dict.fromkeys(parts))
    given: dict[Any, Any] = {word: i for i, word in enumerate(words)}
    ints: list[Any] = [0, 1, -1, 2**63 - 1, -(2**63), *(7**n for n in range(1, 22))]
    numbered: dict[Any, Any] = {n: i for i, n in enumerate(ints)}
    program = runtime.load(DICTS)
    for _ in range(20):  # each with its own seed
        assert runtime.call(program, "same", given, words) is True
        assert runtime.call(program, "same_ints", numbered, ints) is True


def test_strs_that_grow_are_hashed_again(runtime: torva.Runtime) -> None:
    source = """
def f(given: dict[str, int], n: int) -> list[int]:
    out: list[int] = []
    s = "a"
    for i in range(n):
        s += "b"
        if s in given:
            out.append(given[s])
        else:
            out.append(-1)
    return out
"""
    given: dict[Any, Any] = {"a" + "b" * i: i for i in range(0, 200, 3)}
    program = runtime.load(source)
    expected = [i if i % 3 == 0 else -1 for i in range(1, 200)]
    assert runtime.call(program, "f", given, 199) == expected


def test_dict_keys_cannot_be_made_to_collide() -> None:
    """With keys that all collide in hashes that have no seed."""
    runtime = torva.Runtime(timeout=2)
    program = runtime.load(DICTS)

    # a multiplicative hash, folded to 32 bits
    inverse = pow(0x9E3779B97F4A7C15, -1, 2**64)
    ints = [(i << 32 | i) * inverse % 2**64 - 2**63 for i in range(2**16)]
    makes_dicts_quickly(runtime, program, "size", "build", ints)
    makes_dicts_quickly(
        runtime, program, "size", "build", [i << 40 for i in range(2**16)]
    )

    # the low bits of FNV-1a: two ends for each str so far that give one state
    def fnv(text: str, h: int) -> int:
        for byte in text.encode():
            h = (h ^ byte) * 16777619 % 2**18
        return h

    strs, state = [""], 0x811C9DC5 % 2**18
    for _ in range(16):
        seen: dict[int, str] = {}
        for i in range(2**19):
            end = f"{i:05x}"
            after = fnv(end, state)
            if after in seen:
                strs = [s + e for s in strs for e in (end, seen[after])]
                state = after
                break
            seen[after] = end
    assert len(set(strs)) == 2**16
    assert len({fnv(s, 0x811C9DC5 % 2**18) for s in strs[:100]}) == 1
    makes_dicts_quickly(runtime, program, "sizes", "builds", strs)


def makes_dicts_quickly(
    runtime: torva.Runtime,
    program: torva.Program,
    from_host: str,
    in_program: str,
    keys: list[Any],
) -> None:
    start = time.monotonic()
    assert runtime.call(program, from_host, {key: 0 for key in keys}) == len(keys)
    assert runtime.call(program, in_program, keys) == len(keys)
    # colliding, they take several seconds
    assert time.monotonic() - start < 2


def test_repr_is_bounded(runtime: torva.Runtime) -> None:
    source = """
def one(text: str) -> int:
    return len(repr(text))


def many(text: str) -> int:
    return len(repr([text, text]))


def key(text: str) -> int:
    return len(repr({text: 1}))
"""
    program = runtime.load(source)
    most = 16 << 20
    assert runtime.call(program, "one", "x" * (most - 2)) == most
    assert runtime.call(program, "one", "\1" * 1000) == 4002
    for name, text in [
        ("one", "x" * (most - 1)),
        ("one", "\1" * (most // 2)),
        ("many", "x" * (most // 2)),
        ("key", "\1" * (most // 2)),
    ]:
        with pytest.raises(RuntimeError, match="^a value's `repr` is over 16 MiB$"):
            runtime.call(program, name, text)


def test_print_says_when_output_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = torva.Runtime(logger=logging.getLogger("guest"))
    program = runtime.load(
        "def f(text: str, times: int) -> int:\n"
        "    for i in range(times):\n        print(text)\n    return 1 // times\n"
    )
    notice = "[output past 1 MiB was dropped]"
    most = 1 << 20

    def lines(text: str, times: int) -> list[str]:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            assert runtime.call(program, "f", text, times) == 1 // times
        return caplog.messages

    assert lines("x" * (most - 1), 1) == ["x" * (most - 1)]
    assert lines("x" * 1023, 1024) == ["x" * 1023] * 1024
    assert lines("x" * 1023, 1025) == ["x" * 1023] * 1024 + [notice]
    assert lines("x" * 2 * most, 3) == ["x" * most, notice]
    # cut before the character that doesn't fit
    assert lines("x" + "é" * most, 1) == ["x" + "é" * (most // 2 - 1), notice]


@pytest.mark.parametrize(
    "body",
    [
        "pass",
        "if n > 0:\n  return 1",
        "if n > 0:\n  return 1\n elif n <= 0:\n  return 2",
        "while n > 0:\n  return 1",
        "while True:\n  if n > 0:\n   break\n  return 1",
        "for i in range(n):\n  return i",
        "try:\n  return 1 // n\n except ZeroDivisionError:\n  print(n)",
        "try:\n  print(n)\n except ValueError:\n  return 1",
        "try:\n  print(n)\n finally:\n  n += 1",
        "while True:\n  try:\n   return 1\n  finally:\n   break",
    ],
)
def test_missing_return(runtime: torva.Runtime, body: str) -> None:
    source = f"\ndef f(n: int) -> int:\n {body}\n"
    with pytest.raises(
        torva.CompileError, match="`f` can end without returning int"
    ) as e:
        runtime.load(source)
    assert (e.value.line, e.value.column) == (2, 5)
    # fine if the result can be `None`, and still analyzed
    runtime.load(source.replace("-> int", "-> int | None"))
    assert torva.analyze(source).expressions


@pytest.mark.parametrize(
    "body",
    [
        "if n > 0:\n  return 1\n else:\n  return 2",
        "if n > 0:\n  return 1\n elif n < 0:\n  raise ValueError('')\n else:\n  return 2",
        "raise ValueError('')",
        "while True:\n  n += 1\n  if n > 9:\n   return n",
        "while True:\n  for i in range(3):\n   break\n  n += 1\n  if n > 9:\n   return n",
        "while True:\n  try:\n   return 6 // n\n  except ZeroDivisionError:\n   n += 1",
        "try:\n  return 6 // n\n except ZeroDivisionError:\n  return 0",
        "try:\n  print(n)\n except ValueError:\n  raise\n else:\n  return 3",
        "try:\n  return 1\n finally:\n  print(n)",
        "try:\n  print(n)\n finally:\n  return 4",
        "return 1\n print(n)",
    ],
)
def test_every_end_returns(body: str, caplog: pytest.LogCaptureFixture) -> None:
    source = f"def f(n: int) -> int:\n {body}\n"
    if body.startswith("raise"):
        runtime = torva.Runtime()
        with pytest.raises(ValueError):
            runtime.call(runtime.load(source), "f", 0)
        return
    for n in (0, 5):
        caplog.clear()
        with warnings.catch_warnings(action="ignore", category=SyntaxWarning):
            matches_python(source, "f", (n,), caplog)


def test_missing_return_in_a_method(runtime: torva.Runtime) -> None:
    source = """
from dataclasses import dataclass

@dataclass
class A:
    x: int

    def get(self) -> int:
        if self.x > 0:
            return self.x
"""
    with pytest.raises(torva.CompileError, match=r"`A\.get` can end without") as e:
        runtime.load(source)
    assert e.value.line == 8


@dataclass(frozen=True, slots=True)
class Sale:
    price: int
    count: int = 1
    total: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "total", self.price * self.count)


@dataclass
class Counter:
    hits: int = field(default=3, init=False)
    log: list[str] = field(default_factory=list, init=False)
    name: str = field(kw_only=True)


def test_fields_that_init_does_not_take(runtime: torva.Runtime) -> None:
    source = """
def total(sale: Sale) -> int:
    return sale.total + sale.price


def change(sale: Sale) -> Sale:
    sale.price = 5
    sale.total += 1
    return sale


def all(sales: list[Sale]) -> dict[str, Sale]:
    return {"last": sales[-1]}


def make() -> Counter:
    made = Counter(name="made")
    made.hits += 1
    made.log.append("x")
    return made


def makes() -> list[Counter]:
    first = Counter(name="a")
    first.log.append("only here")
    return [first, Counter(name="b")]
"""
    program = runtime.load(source, Sale, Counter)
    sale = Sale(10, 2)
    assert runtime.call(program, "total", sale) == 30
    changed = runtime.call(program, "change", sale)
    assert isinstance(changed, Sale)
    assert (changed.price, changed.count, changed.total) == (5, 2, 21)
    assert runtime.call(program, "all", [Sale(1), sale]) == {"last": sale}

    made = runtime.call(program, "make")
    assert isinstance(made, Counter)
    assert (made.name, made.hits, made.log) == ("made", 4, ["x"])
    made = runtime.call(program, "makes")
    assert isinstance(made, list)
    assert [c.log for c in made if isinstance(c, Counter)] == [["only here"], []]

    loaded = runtime.load_wasm(program.to_wasm(), Sale, Counter)
    assert runtime.call(loaded, "change", sale) == changed


def test_record_copies_preserve_fields_without_reinitializing(
    runtime: torva.Runtime,
) -> None:
    @dataclass(frozen=True, slots=True)
    class Item:
        amount: int
        log: list[int]

        def __post_init__(self) -> None:
            object.__setattr__(self, "amount", self.amount + 1)
            self.log.append(self.amount)

    def inspect(item: Item) -> int:
        return item.amount + len(item.log)

    source = """
def copy(item: Item) -> Item:
    return item

def make() -> Item:
    return Item(5, [])

def inspect_copy(item: Item) -> int:
    return inspect(item)
"""
    item = Item(2, [])
    program = runtime.load(source, Item, inspect)
    copied = runtime.call(program, "copy", item)
    assert copied == item and copied is not item
    assert runtime.call(program, "inspect_copy", item) == 4
    made = runtime.call(program, "make")
    assert isinstance(made, Item)
    assert (made.amount, made.log) == (5, [])
    assert (item.amount, item.log) == (3, [3])


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("Sale(1)", "only the host can make a `Sale`, as it sets `total`"),
        ("Sale(1, 2, 3)", "Sale"),
        ("Counter(name='a', hits=1)", "hits"),
        ("Counter(1, name='a')", "only takes keyword arguments"),
    ],
)
def test_fields_that_init_does_not_take_are_not_given(
    runtime: torva.Runtime, body: str, message: str
) -> None:
    source = f"def f() -> None:\n    x = {body}\n"
    with pytest.raises(torva.CompileError, match=message):
        runtime.load(source, Sale, Counter)


def test_classes_with_fields_that_init_does_not_take(runtime: torva.Runtime) -> None:
    @dataclass
    class Base:
        x: int
        seen: int = field(default=7, init=False)

    based = """
from dataclasses import dataclass

@dataclass
class Own(Base):
    y: int

def f() -> int:
    own = Own(1, 2)
    return own.x * 100 + own.y * 10 + own.seen
"""
    assert runtime.call(runtime.load(based, Base), "f") == 127
    same = """
from dataclasses import dataclass

@dataclass
class Base:
    x: int
    seen: int

    def both(self) -> int:
        return self.x * 10 + self.seen

def f() -> int:
    return Base(1).both()
"""
    assert runtime.call(runtime.load(same, Base), "f") == 17


@dataclass
class Mixed:
    flag: bool = field(kw_only=True)
    a: int
    b: int = 2
    note: str = field(default="n", kw_only=True)
    c: int = 3


KEYWORDS = """
def say(n: int) -> int:
    print(n)
    return n


def f(n: int) -> list[Mixed]:
    return [
        Mixed(say(1), flag=say(2) > 1),
        Mixed(flag=say(3) > 5, a=say(4)),
        Mixed(say(5), say(6), say(7), note="x", flag=True),
        Mixed(c=say(8), b=say(9), flag=False, a=say(10)),
    ]
"""


def test_keyword_only_fields_match_python(caplog: pytest.LogCaptureFixture) -> None:
    runtime = torva.Runtime(logger=logging.getLogger("guest"))
    program = runtime.load(KEYWORDS, Mixed)
    with caplog.at_level(logging.INFO):
        result = runtime.call(program, "f", 1)
    printed = io.StringIO()
    python: dict[str, Any] = {"Mixed": Mixed}
    exec(KEYWORDS, python)  # noqa: S102
    with contextlib.redirect_stdout(printed):
        assert result == python["f"](1)
    assert caplog.messages == printed.getvalue().splitlines()


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("Mixed(1, 2, 3, True)", "`Mixed` takes 3 arguments without a keyword"),
        ("Mixed(1)", "`Mixed` needs `flag`"),
        ("Mixed(1, a=1, flag=True)", "`a` is given twice"),
        ("Own(1, 2, 3, 4, True)", "`Own` takes 4 arguments without a keyword"),
        ("Own(1, 2, 3, 4)", "`Own` needs `flag`"),
    ],
)
def test_keyword_only_fields_need_keywords(
    runtime: torva.Runtime, body: str, message: str
) -> None:
    source = f"""
from dataclasses import dataclass

@dataclass
class Own(Mixed):
    d: int = 4

def f() -> None:
    x = {body}
"""
    fine = source.replace(body, "Own(1, 2, 3, 4, flag=True)")
    runtime.call(runtime.load(fine, Mixed), "f")
    with pytest.raises(torva.CompileError, match=message):
        runtime.load(source, Mixed)


def test_keyword_only_base(runtime: torva.Runtime) -> None:
    @dataclass(kw_only=True)
    class Base:
        x: int = 1

    source = """
from dataclasses import dataclass

@dataclass
class Own(Base):
    y: int

def f() -> int:
    return Own(5, x=2).y * 10 + Own(3).x
"""
    assert runtime.call(runtime.load(source, Base), "f") == 51
    with pytest.raises(torva.CompileError, match="takes 1 arguments without a keyword"):
        runtime.load(source.replace("Own(3)", "Own(3, 4)"), Base)


def test_dataclasses_that_need_more_than_fields(runtime: torva.Runtime) -> None:
    @dataclass
    class Needs:
        x: int
        scale: InitVar[int]

    @dataclass
    class Defaulted:
        x: int
        scale: InitVar[int] = 1

        def __post_init__(self, scale: int) -> None:
            self.x *= scale

    @dataclass(init=False)
    class Custom:
        x: int

        def __init__(self, x: int, other: int) -> None:
            self.x = x + other

    @dataclass
    class Holds:
        needs: Needs

    source = "def f(a: Defaulted) -> Defaulted:\n    a.x += 1\n    return a\n"
    program = runtime.load(source, Defaulted)
    assert runtime.call(program, "f", Defaulted(2, 3)) == Defaulted(7)
    for cls, name in [(Needs, "scale"), (Holds, "scale"), (Custom, "other")]:
        with pytest.raises(TypeError, match=f"takes `{name}`, which isn't a field"):
            runtime.load("def f() -> int:\n    return 1\n", cls)


INTS = """
def div(a: int, b: int) -> float:
    return a / b


def ratio(a: timedelta, b: timedelta) -> float:
    return a / b


def seconds(a: timedelta) -> float:
    return a.total_seconds()


def compare(a: int, b: float) -> list[bool]:
    return [
        a == b, a != b, a < b, a <= b, a > b, a >= b,
        b == a, b != a, b < a, b <= a, b > a, b >= a,
    ]


def constants(b: float) -> list[bool]:
    return [
        b == 9007199254740993, b < 9007199254740993, 9007199254740993 > b,
        b >= -9223372036854775808, -9223372036854775808 == b, b > 1, 1 >= b,
    ]


def least(n: int = -9223372036854775808) -> list[int]:
    return [n, -9223372036854775808, - 9223372036854775808 + 1, -9223372036854775807]
"""


def test_big_ints_match_python(runtime: torva.Runtime) -> None:
    program = runtime.load("from datetime import timedelta\n" + INTS)
    python: dict[str, Any] = {"timedelta": timedelta}
    exec(INTS, python)  # noqa: S102

    def check(name: str, *args: Any) -> None:
        got = runtime.call(program, name, *args)
        assert repr(got) == repr(python[name](*args)), (name, args)

    check("least")
    edges = [0, 1, 3, 10, 2**53 - 1, 2**53, 2**53 + 1, 2**54 + 2, 2**62 + 1, 2**63 - 1]
    ints = [*edges, *(-i for i in edges), -(2**63), 9007199254740993]
    rng = random.Random(0)
    some = [rng.randrange(-(2**63), 2**63) >> rng.randrange(64) for _ in range(1500)]
    pairs = [(a, b) for a in ints for b in ints] + list(itertools.pairwise(some))
    for a, b in pairs:
        if b != 0:
            check("div", a, b)
        else:
            with pytest.raises(ZeroDivisionError):
                runtime.call(program, "div", a, b)
    check("div", 9007199254740993, 3074457345618258602)

    inf = math.inf
    floats = [0.5, -0.5, 2.0**63, -(2.0**63), 1e300, 5e-324, inf, -inf, math.nan]
    for i in ints + some[:300]:
        near = float(i)
        for x in [-0.0, near, math.nextafter(near, inf), math.nextafter(near, -inf)]:
            check("compare", i, x)
            check("constants", x)
    for i in ints:
        for x in floats:
            check("compare", i, x)

    for a, b in itertools.pairwise(some[:300]):
        a, b = timedelta(microseconds=a), timedelta(microseconds=b or 1)
        check("ratio", a, b)
        check("seconds", a)


@pytest.mark.parametrize(
    "text", ["9223372036854775808", "-9223372036854775809", "1 - 9223372036854775808"]
)
def test_ints_out_of_range(runtime: torva.Runtime, text: str) -> None:
    with pytest.raises(torva.CompileError, match="out of range"):
        runtime.load(f"def f() -> int:\n    return {text}\n")


def test_negating_the_least_int(runtime: torva.Runtime) -> None:
    program = runtime.load("def f() -> int:\n    return --9223372036854775808\n")
    with pytest.raises(OverflowError):
        runtime.call(program, "f")
    with pytest.raises(torva.CompileError):
        runtime.load("def f(n: int = --9223372036854775808) -> int:\n    return n\n")


KEY_ERRORS = """
def strs(key: str) -> str:
    d = {"a": 1}
    try:
        d[key] += 1
    except KeyError as e:
        print(e)
        return str(e)
    return "found"


def ints(d: dict[int, str], key: int) -> str:
    try:
        return d[key]
    except LookupError as e:
        return f"{e}"


def others(when: datetime) -> list[str]:
    bools = {True: 1}
    dates = {when: 1}
    out: list[str] = []
    try:
        print(bools[False])
    except KeyError as e:
        out.append(str(e))
    try:
        print(dates[when + timedelta(days=1)])
    except KeyError as e:
        out.append(str(e))
    return out


def nested(key: str) -> int:
    d = {"a": {"b": 1}}
    return d["a"][key]


def raised(message: str) -> str:
    try:
        raise KeyError(message)
    except KeyError as e:
        text = str(e)
        try:
            raise KeyError(text)
        except KeyError as again:
            return str(again)


def empty() -> str:
    try:
        raise KeyError
    except KeyError as e:
        return str(e)


def index(key: int) -> int:
    return {1: 2, 3: 4}[key]


def flag(key: bool) -> int:
    return {True: 1}[key]


def raises(message: str) -> None:
    raise KeyError(message)


def bare() -> None:
    raise KeyError


def again(key: str) -> int:
    try:
        return nested(key)
    except KeyError as e:
        raise e
"""


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("strs", ("a",)),
        ("strs", ("it's \n é",)),
        ("strs", ("",)),
        ("ints", ({1: "x"}, -5)),
        ("ints", ({}, 0)),
        ("others", (datetime(2024, 1, 2),)),
        ("raised", ("no 'such' \"user\"",)),
        ("empty", ()),
        ("nested", ("it's",)),
        ("index", (-2,)),
        ("flag", (False,)),
        ("raises", ("no such user",)),
        ("raises", ("123",)),
        ("raises", ("",)),
        ("bare", ()),
        ("again", ("z",)),
    ],
)
def test_key_errors_match_python(
    name: str, args: tuple[Any, ...], runtime: torva.Runtime
) -> None:
    imports = "from datetime import datetime, timedelta\n"
    python: dict[str, Any] = {}
    exec(imports + KEY_ERRORS, python)  # noqa: S102
    program = runtime.load(imports + KEY_ERRORS)

    def outcome(call: Callable[..., object], *args: object) -> str:
        try:
            return repr(call(*args))
        except KeyError as e:
            return repr((e, e.args, str(e)))

    with contextlib.redirect_stdout(io.StringIO()):
        expected = outcome(python[name], *args)
    assert outcome(runtime.call, program, name, *args) == expected


def test_key_error_of_a_date(runtime: torva.Runtime) -> None:
    source = """
from datetime import date

def f(d: dict[date, int]) -> int:
    return d[date(2024, 1, 2)]
"""
    with pytest.raises(KeyError, match=r"datetime\.date\(2024, 1, 2\)"):
        runtime.call(runtime.load(source), "f", {})


def test_key_errors_without_other_use_of_the_host(runtime: torva.Runtime) -> None:
    @dataclass
    class Holds:
        items: dict[str, int]

    for source, args in [
        ("def f(d: 'dict[str, int]') -> int:\n    return d['k']\n", ({},)),
        ("def f() -> int:\n    d = {'a': 1}\n    return d['k']\n", ()),
        ("def f(h: Holds) -> int:\n    return h.items['k']\n", (Holds({}),)),
        ("def f() -> None:\n    raise KeyError('k')\n", ()),
    ]:
        program = runtime.load(source, Holds)
        with pytest.raises(KeyError) as e:
            runtime.call(program, "f", *args)
        assert e.value.args == ("k",)


DATE_ORDER = """
from datetime import date, datetime, timedelta


def say(n: int) -> int:
    print(n)
    return n


def half(n: int) -> float:
    print(n)
    return n / 2


def f(n: int) -> str:
    a = datetime(say(2024), hour=say(5), day=say(3), month=say(n), second=say(7))
    b = date(day=say(9), month=say(8), year=say(2023))
    c = timedelta(say(1), hours=half(3), weeks=say(2), seconds=half(5))
    return f"{a} {b} {c} {timedelta()}"


def fails(n: int) -> str:
    out = ""
    try:
        print(timedelta(days=1e999 - 1e999, hours=say(n)))
    except ValueError:
        out += "nan"
    try:
        print(date(month=say(13), day=say(1), year=1 // say(0)))
    except ValueError:
        out += "month"
    except ZeroDivisionError:
        out += "zero"
    return out
"""


@pytest.mark.parametrize("name", ["f", "fails"])
def test_dates_evaluate_arguments_as_written(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    matches_python(DATE_ORDER, name, (4,), caplog)


def test_timedelta_of_floats_matches_python(runtime: torva.Runtime) -> None:
    source = """
from datetime import timedelta

def every(d: float, s: float, us: float, ms: float, m: float, h: float, w: float) -> timedelta:
    return timedelta(d, s, us, ms, m, h, w)

def some(hours: float, days: int, us: float) -> timedelta:
    return timedelta(hours=hours, days=days, microseconds=us)

def micros(us: float, whole: int) -> timedelta:
    return timedelta(microseconds=us, milliseconds=whole, seconds=0.0000005)

def days(d: float) -> timedelta:
    return timedelta(days=d)
"""
    program = runtime.load(source)
    python: dict[str, Any] = {}
    exec(source, python)  # noqa: S102

    def check(name: str, *args: Any) -> None:
        got = runtime.call(program, name, *args)
        assert got == python[name](*args), (name, args)

    rng = random.Random(0)
    for _ in range(3000):
        digits = rng.randrange(1, 12)
        x = [round(rng.uniform(-50, 50), digits) for _ in range(7)]
        check("every", *x)
        check("some", x[0], int(x[1]), x[2])
        check("days", x[0] * 1e6)
    # halves, which round to an even total
    for i in range(-9, 10):
        for whole in (-1, 0, 1):
            check("micros", i / 2, whole)
            check("micros", i / 4, whole)
    for x in (0.49999999999999994, -0.49999999999999994, 5e-324, -0.0, 2.0**52 + 0.5):
        check("micros", x, 1)
        check("micros", x, 0)
    for x, error in [(math.nan, ValueError), (math.inf, OverflowError)]:
        with pytest.raises(error):
            runtime.call(program, "days", x)
    with pytest.raises(OverflowError):
        runtime.call(program, "days", 1e300)


MEMORY = """
def grow(n: int) -> int:
    xs: list[int] = []
    for i in range(n):
        xs.append(i)
    return xs[n - 1]

def together(n: int) -> int:
    xs: list[int] = []
    ys: list[int] = []
    for i in range(n):
        xs.append(i)
        ys.append(i)
    return xs[n - 1] + ys[n // 2]

def again(times: int, n: int) -> int:
    keep: list[list[int]] = []
    total = 0
    for t in range(times):
        xs: list[int] = []
        ys: dict[int, int] = {}
        for i in range(n):
            xs.append(i)
            ys[i] = t
        total += len(xs) + ys[n - 1]
        keep.append([t])
    return total

def keys(n: int) -> int:
    d: dict[int, int] = {}
    for i in range(n):
        d[i] = i
    total = 0
    for k in d:
        total += d[k]
    return total

def text(n: int) -> int:
    s = "abcdefgh"
    for i in range(n):
        s = s + s
    return len(s)
"""

WIDE = 5 << 30


def test_memory_grows_in_place():
    runtime = torva.Runtime(memory=40 << 20)
    program = runtime.load(MEMORY)
    # 32 MB of ints, which a copy would need twice
    assert runtime.call(program, "grow", 4_000_000) == 3_999_999
    # 32 MB in entries and index
    assert runtime.call(program, "keys", 1 << 20) == sum(range(1 << 20))


def test_outgrown_memory_is_used_again():
    n = 500_000
    runtime = torva.Runtime(memory=15 << 20)
    program = runtime.load(MEMORY)
    # 8 MB, and what they grew out of
    assert runtime.call(program, "together", n) == n - 1 + n // 2


@pytest.mark.parametrize("memory", [64 << 20, 4 << 30, WIDE])
def test_growing_values_stay_whole(memory):
    source = """
def f(seed: int, steps: int) -> list[int]:
    lists: list[list[int]] = [[], [], []]
    flags: list[list[bool]] = [[], [True], [False]]
    words: list[dict[str, list[int]]] = [{}, {}, {}]
    x = seed
    for step in range(steps):
        x = (x * 1103515245 + 12345) % 2147483648
        i = x // 1048576 % 3
        op = x // 65536 % 3
        for j in range(x // 256 % 200):
            if op == 0:
                lists[i].append(x + j)
            elif op == 1:
                flags[i].append((x + j) % 3 == 0)
            else:
                key = f"k{(x + j) % 900}"
                if key in words[i]:
                    words[i][key].append(j)
                else:
                    words[i][key] = [x, j]
    out: list[int] = []
    for i in range(3):
        h = 7
        for v in lists[i]:
            h = (h * 31 + v) % 1000000007
        for b in flags[i]:
            h = h * 31 % 1000000007
            if b:
                h += 1
        for k in words[i]:
            h = (h * 31 + len(k)) % 1000000007
            for v in words[i][k]:
                h = (h * 31 + v) % 1000000007
        out.append(h)
    return out
"""
    expected: dict[str, Any] = {}
    exec(source, expected)  # noqa: S102
    runtime = torva.Runtime(memory=memory)
    program = runtime.load(source)
    for seed in range(20):
        result = runtime.call(program, "f", seed, 300)
        assert result == expected["f"](seed, 300)


@pytest.mark.parametrize("memory", [8 << 20, WIDE])
@pytest.mark.parametrize(
    "call", [("grow", 1 << 22), ("keys", 1 << 22), ("text", 40), ("together", 1 << 22)]
)
def test_out_of_memory(memory, call):
    program = torva.Runtime(memory=memory).load(MEMORY)
    # a 64-bit program keeps to the limit of the runtime that calls it
    runtime = torva.Runtime(memory=8 << 20)
    program = runtime.load_wasm(program.to_wasm())
    with pytest.raises(RuntimeError, match="^the program is out of memory$"):
        runtime.call(program, *call)


def test_memory_is_64_bit_over_4_gib():
    source = "def f() -> int:\n    return 1\n"
    narrow = torva.Runtime(memory=4 << 30).load(source).to_wat()
    assert "(memory (;0;) 1)" in narrow
    assert "(memory (;0;) i64 1)" in torva.Runtime(memory=WIDE).load(source).to_wat()
    # on Linux, 1,000 calls would take nearly all of the address space
    assert torva.Runtime(memory=32 << 30, calls=100)
    with pytest.raises(RuntimeError, match="at most 32 GiB"):
        torva.Runtime(memory=(32 << 30) + 1)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux reserves it")
def test_too_little_address_space():
    with pytest.raises(RuntimeError, match="lower `calls`"):
        torva.Runtime(memory=32 << 30, calls=10_000)


def test_dict_changed_during_iteration(runtime):
    source = """
def add(last: int, stop: bool) -> int:
    d = {1: 1, 2: 2}
    for k in d:
        d[k] = 5
        if k == last:
            d[k + 10] = 1
            if stop:
                break
    return len(d)

def catch(last: int) -> str:
    try:
        return str(add(last, False))
    except RuntimeError as e:
        return str(e)
"""
    program = runtime.load(source)
    message = "dictionary changed size during iteration"
    for last in (1, 2):
        with pytest.raises(RuntimeError, match=f"^{message}$"):
            runtime.call(program, "add", last, False)
        assert runtime.call(program, "add", last, True) == 3
        assert runtime.call(program, "catch", last) == message
    assert runtime.call(program, "add", 3, False) == 2


def test_64_bit_memory_with_the_host():
    @dataclass
    class Item:
        name: str
        sizes: list[int]
        parent: Item | None = None

    def rename(item: Item, names: dict[str, str]) -> Item:
        return Item(names[item.name], [*item.sizes, 1], item)

    source = """
from datetime import date
from decimal import Decimal

def f(items: list[Item], names: dict[str, str]) -> dict[str, Item]:
    out: dict[str, Item] = {}
    for item in items:
        made = rename(item, names)
        made.sizes.append(len(names))
        print(made.name, 1, 1.5, None, True, [made.sizes], Decimal("1.50"))
        print(date(2026, 12, 15), f"{made.name:>5}", "é" + made.name)
        out[made.name] = made
    try:
        names["z"] = names["y"]
    except KeyError as e:
        print(e)
    return out
"""
    lines = []
    logger = logging.getLogger("test_64_bit_memory_with_the_host")
    logger.setLevel(logging.INFO)
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    logger.addHandler(handler)
    runtime = torva.Runtime(memory=WIDE, logger=logger)
    program = runtime.load(source, Item, rename)
    item = Item("a", [3])
    assert runtime.call(program, "f", [item], {"a": "b"}) == {
        "b": Item("b", [3, 1, 1], item)
    }
    assert lines == [
        "b 1 1.5 None True [[3, 1, 1]] 1.50",
        "2026-12-15     b éb",
        "'y'",
    ]


ROOTS = """
from dataclasses import dataclass

@dataclass
class Node:
    name: str
    size: int
    next: Node | None
    tags: list[str]
    far: int | None
    when: float

def text(n: int) -> str:
    s = ""
    for i in range(n % 5 + 1):
        s = s + str(n + i) + "-"
    return s

def chain(n: int) -> Node | None:
    if n == 0:
        return None
    return Node(name=text(n), size=n, next=chain(n - 1), tags=[text(n), text(n + 1)], far=n * 3, when=n / 2)

def three(a: str, b: str, c: str) -> str:
    return a + "|" + b + "|" + c

def deep(n: int, s: str) -> str:
    if n == 0:
        return s
    return three(s + "x", deep(n - 1, "d" + str(n)), text(n)) + s

def fails(n: int) -> str:
    t = text(n) + "!"
    if n % 3 == 0:
        raise ValueError(t)
    return t

def swap(nodes: dict[str, Node], key: str) -> str:
    old = nodes[key].name
    nodes[key] = Node(name=text(7), size=0, next=None, tags=[], far=None, when=0.0)
    return old + text(3)

def swapped(node: Node) -> str:
    node.next = None
    return text(4)

def swap_text(n: int) -> str:
    held = [text(n), text(n + 2)]
    return held[0] + deep(2, held[1])

def f(n: int) -> str:
    out: list[str] = []
    table: dict[str, dict[str, list[str]]] = {}
    nodes: dict[str, Node] = {}
    last = ""
    for i in range(n):
        out.append(text(i) + text(i + 1) + f"{text(i)}:{text(i + 2)}")
        key = "k" + str(i % 7)
        if key in table:
            table[key]["a" + str(i % 3)] = [text(i), last + text(i)]
        else:
            table[key] = {"a0": [text(i)], text(1): [], "a" + str(i): [last, text(i)]}
        c = chain(i % 6)
        if c is not None:
            nodes[key] = c
            last = three(text(i), nodes[key].name + "~", swap(nodes, key))
            c.name += swapped(c)
            c.tags[0] += text(i)
            c.tags[len(text(0)) - 2] = deep(3, text(i))
            last = last + c.name + str(c.tags) + str(c.far) + str(c.next is None)
        try:
            last = last + fails(i)
        except ValueError as e:
            out.append(str(e) + text(2))
            try:
                out.append(three(str(e), fails(i + 1), fails(i)))
            except ValueError as g:
                last = text(3) + str(g) + str(e) + text(i)
            finally:
                out.append(text(i))
        if len(last) > 400:
            last = text(i)
        for w in [text(i), last, text(i + 5)]:
            out.append(w + text(len(w)))
        ok = text(i) == text(i) and (text(2) == text(3) or text(i) != last)
        out.append(str(ok) + str([text(i), text(2)] == [text(i), text(2)]))
        out.append(three(text(i), text(i + 1), str(i % 2 == 0 and deep(2, text(i)) == last)))
        out.append(text(i) + str(len(text(i)) > 3 or text(1) + swap_text(i) == text(2)))
        if len(out) > 40:
            joined = ""
            for w in out:
                joined = joined + w
            out = [text(i), joined + text(1)]
            if len(joined) > 5000:
                out = []
    return str(out) + str(table) + str(nodes) + last
"""


@pytest.mark.parametrize("memory", [1 << 20, 64 << 20, WIDE])
def test_collecting_garbage_keeps_what_is_used(memory):
    python: dict[str, Any] = {}
    exec("from __future__ import annotations\n" + ROOTS, python)  # noqa: S102
    program = torva.Runtime(memory=memory).load(ROOTS)
    # a 64-bit program collects as often as the runtime that calls it lets it
    runtime = torva.Runtime(memory=min(memory, 64 << 20))
    program = runtime.load_wasm(program.to_wasm())
    small = torva.Runtime(memory=1 << 20)
    for n in (1, 5, 60, 400):
        assert runtime.call(program, "f", n) == python["f"](n)
        assert small.call(program, "f", n) == python["f"](n)


GARBAGE = """
from dataclasses import dataclass
from decimal import Decimal

@dataclass
class Node:
    name: str
    next: Node | None

def strings(n: int) -> int:
    total = 0
    for i in range(n):
        total += len("item " + str(i))
    return total

def records(n: int) -> int:
    total = 0
    for i in range(n):
        node = Node(name="a", next=Node(name=f"b{i}", next=None))
        # what's in a cycle is freed too
        if node.next is not None:
            node.next.next = node
        total += len(node.name)
    return total

def containers(n: int) -> int:
    total = 0
    for i in range(n):
        total += len([str(i), "a"]) + len({str(i): [i]})
    return total

def replaced(n: int) -> int:
    nodes: dict[int, Node] = {}
    for i in range(n):
        nodes[i % 1000] = Node(name=str(i), next=None)
    return len(nodes)

def decimals(n: int) -> str:
    total = Decimal("0")
    for i in range(n):
        total += Decimal("0.1")
    return str(total)

def made(depth: int) -> Node:
    if depth == 0:
        return Node(name="", next=None)
    return Node(name=str(depth), next=made(depth - 1))

def recursive(n: int) -> int:
    if n == 0:
        return 0
    size = len(made(6).name)
    return size + recursive(n - 1)

def twice(depth: int) -> int:
    if depth == 0:
        return len("leaf " + str(depth))
    return twice(depth - 1) + twice(depth - 1)

def split(n: int) -> int:
    total = 0
    for i in range(n):
        total += len(",".join((str(i) + " a b").split()))
    return total

def between(n: int) -> int:
    kept: list[str] = []
    for i in range(n):
        kept.append("kept " + str(i))
    return len(kept)
"""


@pytest.mark.parametrize("memory", [1 << 20, WIDE])
@pytest.mark.parametrize(
    ("name", "n", "expected"),
    [
        ("strings", 200_000, 2_088_890),
        ("records", 100_000, 100_000),
        ("containers", 50_000, 150_000),
        ("replaced", 100_000, 1000),
        ("decimals", 50_000, "5000.0"),
        ("recursive", 3000, 3000),
        ("twice", 16, 6 << 16),
        ("split", 100_000, 888_890),
        ("between", 18_000, 18_000),
    ],
)
def test_garbage_is_collected(memory, name, n, expected):
    program = torva.Runtime(memory=memory).load(GARBAGE)
    runtime = torva.Runtime(memory=1 << 20)
    program = runtime.load_wasm(program.to_wasm())
    assert runtime.call(program, name, n) == expected


def test_functions_without_garbage_have_no_roots():
    runtime = torva.Runtime()
    numbers = runtime.load(
        "def fib(n: int) -> int:\n"
        "    if n < 2:\n        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
    )
    assert "__stack" not in numbers.to_wat()
    assert "__stack" in runtime.load(GARBAGE).to_wat()


def test_endless_recursion_that_makes_garbage():
    source = "def f(s: str) -> str:\n    return f(s + str(1)) + s\n"
    runtime = torva.Runtime()
    with pytest.raises(RuntimeError, match="recursed too deeply"):
        runtime.call(runtime.load(source), "f", "")


BUILT = """
from dataclasses import dataclass


@dataclass
class R:
    s: str


def ident(s: str) -> str:
    return s


def grow(n: int) -> int:
    s = ""
    for i in range(n):
        s = s + "x"
    return len(s)


def alias(n: int) -> str:
    s = "a"
    out = ""
    keep: list[str] = []
    d: dict[str, str] = {}
    for i in range(n):
        s += "b"
        t = s
        s += "c"
        s += t
        keep.append(s)
        s += "d"
        d[s] = s
        r = R(s)
        s += "e"
        u = ident(s)
        s = s + s + "f" + s
        s = s + t + r.s + u
        if len(s) > 200:
            s = t
        out += s + "|" + t + "|" + r.s + "|" + u + "\\n"
    for k in keep:
        out += k
    for q in d:
        out += q + "=" + d[q]
    return out


def param(s: str, n: int) -> str:
    was = s
    for i in range(n):
        s += f"{i},"
        if s == was:
            s += "!"
    return was + ":" + s


def tried(n: int) -> str:
    s = ""
    seen = ""
    for i in range(n):
        try:
            s += "x" + str(10 // (i % 3))
            s = s + "y" + str(10 // (i % 2))
        except ZeroDivisionError:
            seen = s
            s += "E"
        finally:
            s += "f"
        s += "g"
    return s + "/" + seen


def iterate(n: int) -> str:
    s = "ab"
    ps = [s, s + s, s]
    for i in range(n):
        s += "c"
        ps.append(s)
        for k in range(len(ps)):
            ps[k] = s + ps[k]
        s += "q"
    out = ""
    for p in ps:
        out += p + ","
    return out


def unbound(n: int) -> int:
    for i in range(n):
        s = ""
    try:
        s += "x"
    except UnboundLocalError as e:
        return len(str(e))
    return len(s)


def ret(n: int) -> list[str]:
    s = ""
    out: list[str] = []
    for i in range(n):
        s += chr_(i)
        if i % 7 == 0:
            out.append(s)
            s += "é"
    return out


def chr_(i: int) -> str:
    return str(i % 10)
"""


@pytest.mark.parametrize("memory", [1 << 28, 5 << 30])
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("grow", (0,)),
        ("grow", (1000,)),
        ("alias", (60,)),
        ("param", ("p", 50)),
        ("param", ("", 300)),
        ("tried", (40,)),
        ("iterate", (9,)),
        ("unbound", (0,)),
        ("unbound", (1,)),
        ("ret", (100,)),
    ],
)
def test_appending_leaves_other_strings(memory, name, args):
    python: dict[str, Any] = {}
    exec(BUILT, python)  # noqa: S102
    runtime = torva.Runtime(memory=memory)
    program = runtime.load(BUILT)
    assert runtime.call(program, name, *args) == python[name](*args)


def test_appending_is_linear():
    runtime = torva.Runtime(memory=16 << 20, timeout=1)
    assert runtime.call(runtime.load(BUILT), "grow", 4_000_000) == 4_000_000
    with pytest.raises(RuntimeError, match="out of memory"):
        runtime.call(runtime.load(BUILT), "grow", 40_000_000)


DECIMAL_LOOPS = """
from decimal import Decimal, InvalidOperation


def one(a: Decimal, b: Decimal, op: int) -> Decimal:
    if op == 0:
        return a + b
    if op == 1:
        return a - b
    if op == 2:
        return a * b
    if op == 3:
        return a / b
    if op == 4:
        return a // b
    if op == 5:
        return a % b
    if op == 6:
        return -a
    return a.quantize(b)


def run(xs: list[Decimal], ys: list[Decimal], n: int) -> list[str]:
    out: list[str] = []
    for i in range(len(xs)):
        a = xs[i]
        b = ys[i]
        out.append(f"{a < b} {a <= b} {a == b} {a != b} {a > b} {a >= b} {[a] == [b]}")
        for op in range(8):
            try:
                out.append(str(one(a, b, op)))
            except InvalidOperation:
                out.append("invalid")
            except ZeroDivisionError:
                out.append("zero")
            except ArithmeticError:
                out.append("overflow")
        try:
            out.append(f"{a + n} {n - a} {n * b} {a < n} {n == b} {Decimal(n)} {-Decimal(n)} {a + b - a * b}")
        except ArithmeticError:
            out.append("overflow")
    return out
"""


@pytest.mark.parametrize("memory", [1 << 28, 5 << 30])
def test_decimals_match_python_where_the_host_takes_over(memory):
    # around where a coefficient or an exponent gets too big for the program
    sizes = [0, 1, 10, 2**32, 2**63, 2**64 // 10, 2**64, 10**28, 10**38 - 2]
    numbers = [
        Decimal((sign, tuple(map(int, str(size + more))), exponent))
        for size in sizes
        for more in (0, 1, -1)
        if size + more >= 0
        for sign in (0, 1)
        for exponent in (0, -2, 19, -1000, -1001, 1001)
    ]
    generator = random.Random(1)
    a: Any = generator.choices(numbers, k=2000)
    b: Any = generator.choices(numbers, k=2000)
    python: dict[str, Any] = {}
    exec(DECIMAL_LOOPS, python)  # noqa: S102
    runtime = torva.Runtime(memory=memory, timeout=10)
    program = runtime.load(DECIMAL_LOOPS)
    for n in (0, -7, 2**63 - 1, -(2**63)):
        assert runtime.call(program, "run", a, b, n) == python["run"](a, b, n)


@pytest.mark.parametrize(
    "text", ["_ 1", "1_000.5_0", "_1", "+_1", "", "_", "1e_5", "."]
)
def test_decimal_text_matches_python(runtime, text):
    program = runtime.load(
        "from decimal import Decimal\ndef f(s: str) -> str:\n    return str(Decimal(s))\n"
    )
    try:
        expected = str(Decimal(text))
    except InvalidOperation:
        with pytest.raises(InvalidOperation):
            runtime.call(program, "f", text)
    else:
        assert runtime.call(program, "f", text) == expected


CAUGHT = """
from datetime import date


def get(d: dict[int, int], k: int) -> int:
    return d[k]


def step(kind: int, out: list[str]) -> int:
    d: dict[int, int] = {1: 1}
    for i in range(3):
        try:
            try:
                out.append(f"in {i}")
                if kind == 0:
                    return d[i]
                if kind == 1:
                    out.append(str(1 + 10 // (i - 1)))
                if kind == 2:
                    raise ValueError("v" + str(i))
                if kind == 3:
                    out.append(str(get(d, i)))
                if kind == 4 and i == 1:
                    break
                if kind == 5:
                    out.append(str([1, 2][i + 1]))
            except (KeyError, IndexError) as e:
                out.append("inner " + str(e))
                if i == 1:
                    raise
                out.append(str(d[i + 7]))
            else:
                out.append("else")
                if kind == 6:
                    out.append(str(d[-9]))
            finally:
                out.append("finally")
                if kind == 7:
                    out.append(str(d[99]))
        except ZeroDivisionError:
            out.append("zero")
        except LookupError as e:
            out.append("outer " + str(e))
            try:
                out.append(str(d[i + 20]))
            finally:
                out.append("last")
    return -1


def run(kind: int) -> list[str]:
    out: list[str] = []
    try:
        out.append(str(step(kind, out)))
    except Exception as e:
        out.append("run " + str(e))
    return out


def keys(s: str, n: int, b: bool, on: date) -> list[str]:
    out: list[str] = []
    strs: dict[str, int] = {}
    ints: dict[int, int] = {}
    bools: dict[bool, int] = {}
    dates: dict[date, int] = {}
    try:
        strs[s] += 1
    except KeyError as e:
        out.append(str(e))
    try:
        ints[n] += 1
    except KeyError as e:
        out.append(str(e))
    try:
        bools[b] += 1
    except KeyError as e:
        out.append(str(e))
    try:
        dates[on] += 1
    except KeyError as e:
        out.append(str(e))
    return out
"""


@pytest.mark.parametrize("memory", [1 << 28, 5 << 30])
def test_errors_caught_where_they_are_raised(memory):
    python: dict[str, Any] = {}
    exec(CAUGHT, python)  # noqa: S102
    runtime = torva.Runtime(memory=memory)
    program = runtime.load(CAUGHT)
    for kind in range(9):
        assert runtime.call(program, "run", kind) == python["run"](kind), kind
    for n in (0, -1, 2**63 - 1, -(2**63)):
        args = ("a'b\n", n, n == 0, date(2026, 12, 15))
        assert runtime.call(program, "keys", *args) == python["keys"](*args)


def test_caught_errors_are_collected():
    runtime = torva.Runtime(memory=1 << 20)
    source = """
def f(n: int) -> int:
    d: dict[int, int] = {}
    c = 0
    for i in range(n):
        try:
            c += d[i]
        except KeyError as e:
            c += len(str(e))
    return c
"""
    expected = sum(len(str(i)) for i in range(200_000))
    assert runtime.call(runtime.load(source), "f", 200_000) == expected


def test_float_text_matches_python(runtime):
    generator = random.Random(1)
    xs: Any = [float(f"{m}e{e}") for e in range(-324, 309) for m in (1, 9.5, 1.25)]
    xs += [math.nextafter(10.0**e, to) for e in range(-6, 19) for to in (0, math.inf)]
    # integers past 2**53, where two texts are often equally near
    xs += [float(generator.randrange(2**53, 2**80)) for _ in range(2000)]
    xs += [
        generator.randrange(10**9) / 10 ** generator.randrange(12) for _ in range(2000)
    ]
    xs += [-x for x in xs] + [math.inf, -math.inf]
    program = runtime.load("def f(x: list[float]) -> str:\n    return repr(x)\n")
    assert runtime.call(program, "f", xs) == repr(xs)


CROSSED = """
from dataclasses import dataclass


@dataclass
class Box:
    text: str

    def take(self, n: int) -> str:
        if n % 3 == 0:
            raise ValueError("box " + self.text + str(n))
        return self.text + str(n)

    @staticmethod
    def make(n: int) -> Box:
        if n < 0:
            raise ValueError(f"make {n}")
        return Box(text=str(n))


def whole(n: int) -> int:
    return [10, 20, 30][n]


def real(n: int) -> float:
    return 1 / (n - 2)


def text(n: int) -> str:
    d = {1: "one", 2: "two"}
    return d[n]


def flag(n: int) -> bool:
    return whole(n) == 20


def nothing(n: int) -> None:
    whole(n)


def box(n: int) -> Box | None:
    if n == 1:
        return None
    return Box.make(n - 2)


def items(n: int) -> list[str]:
    return [text(n), text(n - 1)]


def down(n: int, at: int) -> int:
    if n == at:
        raise ValueError("at " + str(n))
    if n == 0:
        return 0
    return 1 + up(n - 1, at) * 2


def up(n: int, at: int) -> int:
    if n == 0:
        return 1
    return n + down(n - 1, at)


def cleaned(n: int, out: list[str]) -> int:
    try:
        return whole(n)
    finally:
        out.append("cleaned")


def again(n: int) -> int:
    try:
        return whole(n)
    except IndexError as e:
        raise ValueError("again " + str(e))


def run(n: int) -> list[str]:
    out: list[str] = []
    for k in range(12):
        left = f"left{n}.{k}"
        try:
            if k == 0:
                out.append(str(n * 2 + whole(n) - whole(n - 1)))
            elif k == 1:
                out.append(str(1.5 * n + real(n)))
            elif k == 2:
                out.append(left + text(n) + text(n + 1))
            elif k == 3:
                out.append(str(flag(n)))
            elif k == 4:
                nothing(n)
                out.append("nothing")
            elif k == 5:
                b = box(n)
                if b is None:
                    out.append("none")
                else:
                    out.append(b.take(n))
            elif k == 6:
                for item in items(n):
                    out.append(left + item)
            elif k == 7:
                out.append(str(down(20, 2 * n)))
            elif k == 8:
                out.append(str(cleaned(n, out)))
            elif k == 9:
                out.append(str(again(n)))
            elif k == 10:
                out.append(str(max_of([whole(n), whole(n + 1)])))
            else:
                try:
                    out.append(Box.make(n - 1).take(n))
                finally:
                    out.append("last " + str(whole(n)))
        except (IndexError, KeyError) as e:
            out.append(left + " lookup " + str(e))
        except ZeroDivisionError:
            out.append(left + " zero")
        except ValueError as e:
            out.append(left + " value " + str(e))
        out.append(left)
    return out


def max_of(xs: list[int]) -> int:
    most = xs[0]
    for x in xs:
        if x > most:
            most = x
    return most


def many(n: int) -> int:
    c = 0
    for i in range(n):
        try:
            c += len(text(i % 4))
        except KeyError as e:
            c += len(str(e))
    return c
"""


@pytest.mark.parametrize("memory", [1 << 28, 5 << 30])
def test_errors_caught_by_callers(memory):
    python: dict[str, Any] = {}
    exec("from __future__ import annotations\n" + CROSSED, python)  # noqa: S102
    runtime = torva.Runtime(memory=memory)
    program = runtime.load(CROSSED)
    for n in range(-1, 5):
        assert runtime.call(program, "run", n) == python["run"](n), n
    # these are called in a `try`, and by the host too
    for name, args in [
        ("whole", (3,)),
        ("real", (2,)),
        ("text", (3,)),
        ("flag", (9,)),
        ("nothing", (9,)),
        ("items", (1,)),
        ("down", (20, 4)),
        ("up", (20, 19)),
        ("again", (5,)),
        ("Box.make", (-1,)),
    ]:
        function = python["Box"].make if name == "Box.make" else python[name]
        with pytest.raises(Exception) as expected:
            function(*args)
        if name != "real":
            match = re.escape(str(expected.value))
        else:
            match = "division by zero"
        with pytest.raises(expected.type, match=match):
            runtime.call(program, name, *args)
    assert runtime.call(program, "text", 1) == "one"
    assert runtime.call(program, "down", 20, 50) == python["down"](20, 50)


def test_errors_caught_by_callers_are_collected():
    runtime = torva.Runtime(memory=1 << 20)
    python: dict[str, Any] = {}
    exec("from __future__ import annotations\n" + CROSSED, python)  # noqa: S102
    result = runtime.call(runtime.load(CROSSED), "many", 200_000)
    assert result == python["many"](200_000)


def test_host_errors_through_callers(runtime):
    error = ValueError("from the host")

    def fail(n: int) -> int:
        if n:
            raise error
        return n

    source = """
def middle(n: int) -> int:
    return fail(n) + 1


def caught(n: int) -> str:
    try:
        return str(middle(n))
    except ValueError as e:
        return str(e)


def passed(n: int) -> int:
    try:
        return middle(n)
    except KeyError:
        return -1
"""
    program = runtime.load(source, fail)
    assert runtime.call(program, "caught", 0) == "1"
    assert runtime.call(program, "caught", 1) == "from the host"
    for name in ("middle", "passed"):
        with pytest.raises(ValueError, match="from the host") as raised:
            runtime.call(program, name, 1)
        assert raised.value is error


def test_live_host_exception_survives_nested_errors_and_collection() -> None:
    class OriginalError(ValueError):
        pass

    original = OriginalError("first")

    def fail(n: int) -> None:
        if n == 0:
            raise original
        raise ValueError("discarded")

    source = """
def f() -> None:
    try:
        fail(0)
    except ValueError:
        for i in range(1, 20000):
            try:
                fail(i)
            except ValueError:
                pass
        raise
"""
    runtime = torva.Runtime(memory=512 << 10)
    program = runtime.load(source, fail)
    with pytest.raises(OriginalError, match="first") as raised:
        runtime.call(program, "f")
    assert raised.value is original


def test_only_errors_caught_by_callers_are_checked_for(runtime):
    source = "def f(xs: list[int]) -> int:\n    return xs[0]\n\n\n"
    caller = "def g(xs: list[int]) -> int:\n    return f(xs)\n"
    tried = (
        "def g(xs: list[int]) -> int:\n"
        "    try:\n        return f(xs)\n"
        "    except IndexError:\n        return 0\n"
    )
    checks = [
        runtime.load(source + g).to_wat().count("global.get 7") for g in (caller, tried)
    ]
    assert checks[0] == 0
    assert checks[1] > 0


def test_what_throws_is_never_inlined(runtime):
    source = "def f(n: int) -> int:\n    return n + 1\n"
    wat = runtime.load(source).to_wat()
    throws = [f for f in wat.split("\n  (func (;") if "    throw " in f]
    assert len(throws) == 1
    index = throws[0].split(";")[0]
    assert not re.search(rf"\bcall {index}\n", wat)
    assert f"ref.func {index}\n" in wat


DECIMAL_SPECS = [
    align + group + precision + ty
    for align in ("", "8", "<12", "^13", "*>15", "é^30", "020", "0=+9", " 10", "-", "+")
    for group in ("", ",", "_")
    for precision in ("", ".0", ".2", ".20", ".39")
    for ty in ("", "f", "%", "E")
]


def test_decimal_formats_match_python():
    lines = [f'    out.append(f"{{d:{spec}}}")' for spec in DECIMAL_SPECS]
    source = "\n".join(
        [
            "from decimal import Decimal",
            "def f(d: Decimal) -> list[str]:",
            "    out: list[str] = []",
            *lines,
            "    return out",
        ]
    )
    runtime = torva.Runtime()
    program = runtime.load(source)
    texts = ["0", "-0.00", "0E+3", "9.995", "-1234.5", "1E+5", "0.5", "99.95", "1E-30"]
    texts += ["18446744073709551616.125", "9" * 28, "-" + "9" * 37 + ".5", "1E+45"]
    for text in texts:
        d = Decimal(text)
        expected = [format(d, spec) for spec in DECIMAL_SPECS]
        assert runtime.call(program, "f", d) == expected, text


def test_decimal_formats_refused_by_python(runtime):
    for spec in ("<020", "=020", "x=020,.2f"):
        source = f"""
from decimal import Decimal
def f(d: Decimal) -> str:
    return f"{{d:{spec}}}"
"""
        with pytest.raises(torva.CompileError, match="decimal formats don't support"):
            runtime.load(source)


def test_decimal_division_matches_python():
    source = """
from decimal import Decimal


def f(xs: list[Decimal], ys: list[Decimal]) -> list[str]:
    out: list[str] = []
    for x in xs:
        for y in ys:
            out.append(f"{x / y} {x / y * y} {x / y + y} {x / y - x}")
    return out
"""
    python: dict[str, Any] = {}
    exec(source, python)  # noqa: S102
    sizes = [
        1,
        2,
        3,
        7,
        10**9,
        2**64 - 1,
        2**64,
        10**27 + 1,
        10**28 - 1,
        10**37,
        10**38 - 1,
    ]
    xs: Any = [Decimal(f"{n}E{e}") for n in (0, *sizes) for e in (0, -2, 15)]
    ys: Any = [Decimal(f"{n}E{e}") for n in sizes for e in (0, -3)] + [Decimal(-6)]
    runtime = torva.Runtime()
    assert runtime.call(runtime.load(source), "f", xs, ys) == python["f"](xs, ys)


def test_the_language_keeps_its_names(runtime: torva.Runtime) -> None:
    for name in ["print", "len", "int", "range", "date", "ValueError", "LookupError"]:
        source = f"def {name}(x: int) -> int:\n    return 7\n"
        with pytest.raises(torva.CompileError, match=f"can't be named `{name}`") as e:
            runtime.load(source)
        assert (e.value.line, e.value.column) == (1, 5)
    source = "@dataclass\nclass ValueError:\n    x: str\n"
    with pytest.raises(torva.CompileError, match="can't name a record"):
        runtime.load("from dataclasses import dataclass\n" + source)

    def KeyError(x: int) -> int:
        return x

    with pytest.raises(torva.CompileError, match="can't name a host function"):
        runtime.load("def f() -> None:\n    return\n", KeyError)
    # a method is called on its object, so nothing hides it
    source = """
from dataclasses import dataclass


@dataclass
class A:
    x: int

    def print(self) -> int:
        return self.x


def f() -> int:
    return A(3).print()
"""
    assert runtime.call(runtime.load(source), "f") == 3


@pytest.mark.parametrize(
    "body",
    [
        "print = 5\n    print('x')",
        "range = 5\n    for i in range(3):\n        pass",
        "ValueError = 5\n    raise ValueError('x')",
        "ValueError = 5\n    try:\n        pass\n    except ValueError:\n        pass",
    ],
)
def test_variables_hide_builtins(runtime: torva.Runtime, body: str) -> None:
    with pytest.raises(torva.CompileError, match="is a variable"):
        runtime.load(f"def f() -> None:\n    {body}\n")


def test_except_names_are_new(runtime: torva.Runtime) -> None:
    caught = "try:\n        pass\n    except ValueError as e:\n        "
    for source in [
        f"def f() -> str:\n    e = 'x'\n    {caught}pass\n    return e\n",
        f"def f(e: int) -> int:\n    {caught}pass\n    return e\n",
        f"def f() -> None:\n    {caught}{caught.replace('\n', '\n    ')}pass\n",
    ]:
        with pytest.raises(torva.CompileError, match="`e` is already a variable"):
            runtime.load(source)
    source = """
def f() -> str:
    s = ""
    for n in range(2):
        try:
            raise ValueError("a")
        except ValueError as e:
            s += str(e)
        try:
            raise KeyError("b")
        except ValueError as e:
            s += "no"
        except KeyError as e:
            s += str(e)
    e = "c"
    return s + e
"""
    assert runtime.call(runtime.load(source), "f") == "a'b'a'b'c"


def test_calls_that_end_say_why(runtime: torva.Runtime) -> None:
    source = """
def spin() -> None:
    while True:
        pass


def deep(n: int) -> int:
    return deep(n + 1) + 1
"""
    program = runtime.load(source)
    for name, args, message in [
        ("spin", (), "the call timed out"),
        ("deep", (0,), "the program recursed too deeply"),
    ]:
        with pytest.raises(RuntimeError) as e:
            runtime.call(program, name, *args)
        assert str(e.value) == message
    with pytest.raises(RuntimeError) as e:
        asyncio.run(runtime.call_async(program, "deep", 0))
    assert str(e.value) == "the program recursed too deeply"


def test_surrogates_are_refused(runtime: torva.Runtime) -> None:
    for literal, column in [
        (r"'\ud800'", 13),
        (r"'é\\\uDFFF'", 16),
        (r"'\U0000d83d\ude00'", 13),
        (r"f'{1}\ud800'", 17),
        (r"'''a\ud800'''", 16),
    ]:
        with pytest.raises(torva.CompileError, match="surrogate") as e:
            runtime.load(f"def f() -> str:\n    return {literal}\n")
        assert (e.value.line, e.value.column) == (2, column), literal
    for literal in [
        r"'\\ud800'",
        r"r'\ud800'",
        r"rf'\ud800'",
        r"'\ud7ff\ue000\U0001f600�'",
    ]:
        program = runtime.load(f"def f() -> str:\n    return {literal}\n")
        assert runtime.call(program, "f") == ast.literal_eval(
            literal.replace("rf", "r")
        )


class NotThere(LookupError):
    """What a host looks for and doesn't find."""


class NoUser(NotThere):
    pass


class Rejected(ValueError):
    pass


class NoKey(KeyError):
    pass


class Stopped(RuntimeError):
    pass


OWN_ERRORS = '''
class CreditError(Exception):
    """Over the limit."""


class LimitError(CreditError):
    pass


class AmountError(ValueError): ...


class NoCode(KeyError):
    pass


def fail(n: int) -> int:
    if n == 0:
        raise CreditError("over")
    if n == 1:
        raise LimitError(f"limit {n}")
    if n == 2:
        raise AmountError
    if n == 3:
        raise NoCode("it's")
    if n == 4:
        raise Exception("plain")
    if n == 5:
        raise KeyError("k")
    return n


def caught(n: int) -> str:
    try:
        return str(fail(n))
    except LimitError as e:
        return f"limit: {e}"
    except (CreditError, NoCode) as e:
        return f"credit: {e}"
    except ValueError as e:
        return f"value: {e}"
    except LookupError as e:
        return f"lookup: {e}"
    except Exception as e:
        return f"other: {e}"


def again(n: int) -> int:
    try:
        return fail(n)
    except CreditError as e:
        print(str(e))
        raise e
    except KeyError:
        raise
    finally:
        print("done")
'''


def test_own_exceptions(runtime: torva.Runtime) -> None:
    program = runtime.load(OWN_ERRORS)
    python: dict[str, Any] = {}
    exec(OWN_ERRORS, python)  # noqa: S102
    for loaded in (
        program,
        runtime.load_wasm(program.to_wasm()),
        runtime.load_wat(program.to_wat()),
    ):
        for n in range(7):
            expected = python["caught"](n)
            assert runtime.call(loaded, "caught", n) == expected
            for name in ("fail", "again"):
                try:
                    result = python[name](n)
                except Exception as e:  # noqa: BLE001
                    bases = [t.__name__ for t in type(e).__mro__]
                    with pytest.raises(Exception) as found:
                        runtime.call(loaded, name, n)
                    error = found.value
                    assert [t.__name__ for t in type(error).__mro__] == bases
                    assert str(error) == str(e)
                else:
                    assert runtime.call(loaded, name, n) == result
    # Its class is the same each time.
    errors = []
    for n in (0, 1):
        with pytest.raises(Exception, match="over|limit") as found:
            runtime.call(program, "fail", n)
        errors.append(found.type)
    assert issubclass(errors[1], errors[0])


def test_many_exceptions(runtime: torva.Runtime) -> None:
    """There's no limit, such as the bits that a number has."""
    random.seed(5)
    names = ["ValueError", "LookupError", "Exception"]
    source = ""
    for i in range(100):
        source += f"class E{i}({random.choice(names)}): pass\n\n\n"
        names.append(f"E{i}")
    source += "def fail(n: int) -> int:\n"
    source += "".join(f"    if n == {i}:\n        raise E{i}\n" for i in range(100))
    source += (
        "    raise IndexError\n\n\ndef caught(n: int) -> list[str]:\n    out = ['']\n"
    )
    for name in [*names, "IndexError", "ArithmeticError", "RuntimeError"]:
        source += f"    try:\n        fail(n)\n    except {name}:\n"
        source += f"        out.append('{name}')\n    except Exception:\n        pass\n"
    source += "    return out\n"
    program, python = runtime.load(source), {}
    exec(source, python)  # noqa: S102
    for n in range(101):
        assert runtime.call(program, "caught", n) == python["caught"](n)


HOST_ERRORS = """
class NoGroup(NotThere):
    pass


def find(what: str) -> str:
    try:
        return look(what)
    except NoUser as e:
        return f"no user: {e}"
    except NotThere as e:
        return f"missing: {e}"
    except Rejected as e:
        return f"rejected: {e}"
    except Stopped as e:
        return f"stopped: {e}"
    except NoKey as e:
        return f"no key: {e}"
    except ValueError as e:
        return f"value: {e}"


def lookup(what: str) -> str:
    try:
        return look(what)
    except LookupError as e:
        return f"lookup: {e}"


def fail(what: str) -> str:
    if what == "user":
        raise NoUser("Ada")
    if what == "group":
        raise NoGroup("staff")
    if what == "key":
        raise NoKey("k")
    raise Rejected("no")
"""


class Deeper(NoUser):
    pass


def look(what: str) -> str:
    errors: dict[str, Exception] = {
        "user": NoUser("Ada"),
        "deeper": Deeper("Bo"),
        "missing": NotThere("it"),
        "rejected": Rejected("no"),
        "stopped": Stopped("now"),
        "key": NoKey("it's"),
        "value": ValueError("bad"),
        "runtime": RuntimeError("limit"),
        "other": OSError("disk"),
    }
    if what in errors:
        raise errors[what]
    return what


# In any order.
ERRORS = (NoKey, NoUser, Stopped, NotThere, Rejected)


def test_host_exceptions(runtime: torva.Runtime) -> None:
    program = runtime.load(HOST_ERRORS, *ERRORS, look)
    for loaded in (
        program,
        runtime.load_wasm(program.to_wasm(), look, *reversed(ERRORS)),
    ):
        for what, expected in {
            "x": "x",
            "user": "no user: Ada",
            "deeper": "no user: Bo",
            "missing": "missing: it",
            "rejected": "rejected: no",
            "stopped": "stopped: now",
            "key": 'no key: "it\'s"',
            "value": "value: bad",
        }.items():
            assert runtime.call(loaded, "find", what) == expected
        # These can't be caught, unlike one that's based on them and is given.
        for what, error in (("runtime", RuntimeError), ("other", OSError)):
            with pytest.raises(error):
                runtime.call(loaded, "find", what)
        # What isn't caught is the very one that was raised.
        with pytest.raises(Rejected, match="^no$"):
            runtime.call(loaded, "lookup", "rejected")
        with pytest.raises(NoUser, match="^Ada$") as found:
            runtime.call(loaded, "fail", "user")
        assert found.type is NoUser
        with pytest.raises(NotThere, match="^staff$") as found:
            runtime.call(loaded, "fail", "group")
        assert found.type.__name__ == "NoGroup"
        with pytest.raises(NoKey) as found:
            runtime.call(loaded, "fail", "key")
        assert found.value.args == ("k",)
        with pytest.raises(Rejected):
            runtime.call(loaded, "fail", "")


def test_host_exceptions_async(runtime: torva.Runtime) -> None:
    async def look(what: str) -> str:
        await asyncio.sleep(0)
        raise Deeper(what)

    program = runtime.load(HOST_ERRORS, *ERRORS, look)
    call = functools.partial(runtime.call_async, program)
    assert asyncio.run(call("find", "Cy")) == "no user: Cy"
    with pytest.raises(NotThere) as found:
        asyncio.run(call("fail", "group"))
    assert found.type.__name__ == "NoGroup"


class Both(NotThere, ValueError):
    pass


class Again(NoUser, NotThere, LookupError):
    pass


def test_host_exceptions_with_two_bases(runtime: torva.Runtime) -> None:
    """They're as in CPython, or if the program isn't given one, as what comes first of
    those that it knows."""
    source = """
def found(n: int) -> str:
    try:
        return look(n)
    except ValueError:
        return "value"
    except NoUser:
        return "user"
    except NotThere:
        return "missing"
"""

    def look(n: int) -> str:
        raise Both("b") if n else Again("a")

    for given in ((NoUser, NotThere), (Again, NoUser, NotThere)):
        program = runtime.load(source, *given, look)
        assert runtime.call(program, "found", 0) == "user"
        assert runtime.call(program, "found", 1) == "missing"


class Two(Exception):
    def __init__(self, one: str, two: str) -> None:
        super().__init__(one, two)


def test_wrong_host_exceptions(runtime: torva.Runtime) -> None:
    source = "def f() -> int:\n    return 1\n"
    for given, error in (
        ((Two,), "`Two` can't be used in a program, which would make one with only"),
        ((KeyboardInterrupt,), "has to be based on `Exception`"),
        ((NotThere, type("NotThere", (Exception,), {})), "two exceptions are named"),
        ((Both, NotThere), "`Both` is based on both `NotThere` and `ValueError`"),
        ((Both,), "`Both` is based on both `LookupError` and `ValueError`"),
    ):
        with pytest.raises(TypeError, match=error):
            runtime.load(source, *given)
    for given, error in (
        ((ValueError,), "`ValueError` can't name an exception"),
        (
            (NotThere, make_dataclass("NotThere", [("x", int)])),
            "the host gave `NotThere` twice",
        ),
    ):
        with pytest.raises((torva.CompileError, TypeError), match=error):
            runtime.load(source, *given)
    wasm = runtime.load(HOST_ERRORS, *ERRORS, look).to_wasm()
    other = type("NotThere", (ValueError,), {})
    for given in ((), (look,), (look, NoKey, Stopped, Rejected, NoUser, other)):
        with pytest.raises(TypeError, match="the program needs the exception"):
            runtime.load_wasm(wasm, *given)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("class A(Exception):\n    n: int", "line 2: an exception only has a message"),
        (
            "class A(Exception):\n    def f(self) -> int:\n        return 1",
            "line 2: an exception only has a message",
        ),
        ("class A(Exception, ValueError):\n    pass", "line 1: an exception can only"),
        ("class A(Exception, metaclass=type):\n    pass", "line 1: an exception can"),
        (
            "class A[T](Exception):\n    pass\n\n\ndef f() -> int:\n    raise A",
            "line 6: `A` needs its type arguments",
        ),
        (
            "@dataclass\nclass A(Exception):\n    pass",
            "line 1: an exception has no dec",
        ),
        (
            "class A(B):\n    pass\n\n\nclass B(Exception):\n    pass",
            "line 1: `B` has to be defined before `A`",
        ),
        ("class A(A):\n    pass", "line 1: in `A`: `A` can't be a base"),
        ("class A(InvalidOperation):\n    pass", "needs `from decimal import"),
        ("class A(BaseException):\n    pass", "`BaseException` can't be a base"),
        ("class ValueError(Exception):\n    pass", "`ValueError` can't name an exc"),
        ("class ArithmeticError(Exception):\n    pass", "can't name an exception"),
        ("class int(Exception):\n    pass", "`int` can't name an exception"),
        (
            "class A(Exception):\n    pass\n\n\nclass A(Exception):\n    pass",
            "`A` is defined twice",
        ),
        (
            "class A(Exception):\n    pass\n\n\ndef A() -> int:\n    return 1",
            "`A` is defined twice",
        ),
        ("class NotThere(Exception):\n    pass", "`NotThere` is the host's"),
        ("class NotThere:\n    pass", "`NotThere` is an exception"),
        ("def NotThere() -> int:\n    return 1", "`NotThere` is a class"),
        ("class look(Exception):\n    pass", "`look` is the host's"),
        ("def f() -> int:\n    raise Nope", "unknown exception `Nope`"),
        ("def f() -> int:\n    raise LookupError", "unknown exception `LookupError`"),
        ("def f() -> int:\n    raise NotThere(1)", "line 2"),
        ("def f() -> int:\n    raise NotThere('a', 'b')", "takes one message"),
        ("def f(e: NotThere) -> int:\n    return 1", "line 1"),
        ("def f() -> int:\n    NotThere = 1\n    raise NotThere", "is a variable here"),
    ],
)
def test_wrong_exceptions(runtime: torva.Runtime, source: str, error: str) -> None:
    with pytest.raises(torva.CompileError, match=re.escape(error)):
        runtime.load(source, NotThere, look)


def test_analyzed_exceptions() -> None:
    found = torva.analyze(f"{OWN_ERRORS}\n\nclass Bad(Nope): pass\n", NotThere)
    assert [c.name for c in found.classes] == ["Bad"]
    types = {e.type for e in found.expressions}
    assert {"(n: int) -> str", "Exception", "int", "str"} <= types
