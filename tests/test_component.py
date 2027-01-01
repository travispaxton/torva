import hashlib
import random
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from wasmtime import Config, Engine, Store
from wasmtime.component import Component, Linker, Record

import torva

SUPPORT = Path(__file__).parent.parent / "support"

SOURCE = """
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal


@dataclass
class Pair:
    n: int
    s: str | None
    xs: list[float]


def decimals(a: Decimal, b: Decimal) -> list[str]:
    out = [str(a + b), str(a - b), str(a * b), f"{a:,.2f}", f"{b:>12}", repr(a)]
    out.append(str(a < b))
    out.append(str(a == b))
    if b != 0:
        out.append(str(a / b))
        out.append(str(a // b))
        out.append(str(a % b))
    out.append(str(float(a)))
    out.append(str(int(a)))
    out.append(str(a.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)))
    return out


def floats(x: float, n: int) -> list[str]:
    out = [str(x), f"{x:.3f}", f"{x:e}", f"{x:,.1f}", str(x * n)]
    out.append(f"{n:,} {n:x} {n:08b}")
    out.append(str(x > n))
    out.append(str(Decimal(n)))
    return out


def dates(d: date, t: datetime, n: int) -> list[str]:
    s = t + timedelta(hours=n)
    out = [str(d), t.isoformat(), str(s), repr([d]), repr([t, s]), repr([t - s])]
    out.append(str(d.weekday()))
    out.append(str(d + timedelta(days=n)))
    return out


def texts(a: str, b: str, xs: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for x in xs:
        if x not in counts:
            counts[x] = 0
        counts[x] += 1
    out = [a + b, " ".join(xs), b.join(a.split()), repr(xs), repr(counts)]
    out.append(f"{a:>10}|{b:.2}")
    out.append(str(len(a)))
    out.append(str(a == b))
    if b != "":
        out.append("|".join(a.split(b)))
    return out


def grown(n: int) -> list[str]:
    rows: list[Pair] = []
    d: dict[int, str] = {}
    s = ""
    for i in range(n):
        rows.append(Pair(i, str(i), [float(i)]))
        d[i * 7] = str(i)
        s += "ab"
    total = 0
    for k in d:
        total += k + len(d[k])
    return [str(len(s)), str(total), str(rows[-1]), repr(rows[0])]


def same(p: Pair) -> Pair:
    return p


def small(a: int, b: bool, c: float) -> float:
    if b:
        return a * c
    return a - c


def maybe(a: int | None, b: Decimal | None, c: bool | None) -> int | None:
    if a is None:
        return None
    return a + 1


def fails(n: int) -> int:
    return 10 // n


def moments(d: date, t: datetime) -> list[datetime]:
    return [t, datetime(d.year, d.month, d.day)]


def day(t: datetime) -> date:
    return t.date()


def colour(name: str) -> str:
    if name == "red":
        return "dark-blue"
    return name + "?"
"""

WIT = """
package a:b;

world w {
  record pair { n: s64, xs: list<f64>, s: option<string> }
  enum colours { red, dark-blue, green }
  export decimals: func(a: string, b: string) -> list<string>;
  export floats: func(x: f64, n: s64) -> list<string>;
  export dates: func(d: string, t: string, n: s64) -> list<string>;
  export texts: func(a: string, b: string, xs: list<string>) -> list<string>;
  export grown: func(n: s32) -> list<string>;
  export same: func(p: pair) -> pair;
  export small: func(a: s8, b: bool, c: f32) -> f32;
  export maybe: func(a: option<u8>, b: option<string>, c: option<bool>) -> option<u8>;
  export fails: func(n: u16) -> s16;
  export moments: func(d: string, t: string) -> list<string>;
  export day: func(t: string) -> string;
  export colour: func(name: colours) -> colours;
}
"""


class Instance:
    """A component, called from Python."""

    def __init__(self, wasm: bytes, host: Host | Linked | None = None) -> None:
        self.host = host
        self.engine = Engine(Config())
        self.component = Component(self.engine, wasm)
        self.start()

    def start(self) -> None:
        self.store = Store(self.engine)
        linker = Linker(self.engine)
        if self.host is not None:
            self.host.link(linker, self.store, self.engine)
        self.instance = linker.instantiate(self.store, self.component)

    def __call__(self, name: str, *args: object) -> Any:
        function = self.instance.get_func(self.store, name)
        assert function is not None, name
        return function(self.store, *args)

    def traps(self, name: str, *args: object) -> None:
        with pytest.raises(Exception, match="unreachable"):
            self(name, *args)
        self.start()


@pytest.fixture(scope="module")
def instance() -> Instance:
    return Instance(torva.component(SOURCE, WIT))


def record(**fields: object) -> Record:
    made = Record()
    for name, value in fields.items():
        setattr(made, name, value)
    return made


@pytest.mark.parametrize("seed", range(4))
def test_components_match_the_runtime(instance: Instance, seed: int) -> None:
    runtime = torva.Runtime()
    program = runtime.load(SOURCE)
    rng = random.Random(seed)
    pieces = ["a", "b ", " ", "é", "👋", "\t", "\u2003", "'", '"', "\n", "\x1f", "\\"]

    def check(name: str, args: tuple[Any, ...], sent: tuple[object, ...]) -> None:
        try:
            expected = runtime.call(program, name, *args)
        except ArithmeticError, ValueError:
            instance.traps(name, *sent)
        else:
            assert instance(name, *sent) == expected, (name, args)

    def number() -> Decimal:
        size = 10 ** rng.choice([1, 3, 9, 17, 19, 20])
        return Decimal(rng.randint(-size, size)).scaleb(-rng.randint(0, 12))

    def text() -> str:
        return "".join(rng.choices(pieces, k=rng.randint(0, 12)))

    for _ in range(300):
        a, b = number(), number()
        check("decimals", (a, b), (str(a), str(b)))
        edges = [0.0, -0.0, 1e16, 5e-324, float(rng.randint(-(10**17), 10**17))]
        scaled = rng.uniform(-1, 1) * 10.0 ** rng.randint(-300, 300)
        x = rng.choice([rng.uniform(-1e3, 1e3), scaled, *edges])
        given = (x, rng.randint(-(10**6), 10**6))
        check("floats", given, given)
        d = date.fromordinal(rng.randint(400, 3652059 - 400))
        t = datetime(d.year, rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23))
        t = t.replace(second=rng.randint(0, 59), microsecond=rng.choice([0, 5, 120000]))
        n = rng.randint(-300, 300)
        check("dates", (d, t, n), (d.isoformat(), t.isoformat(), n))
        words = (text(), text(), [text() for _ in range(rng.randint(0, 6))])
        check("texts", words, words)
    for n in (1, 2, 100, 5000, 40000, 3):
        check("grown", (n,), (n,))


def test_values(instance: Instance) -> None:
    for s, xs in ((None, [1.5, -0.0]), ("é", []), ("", [float("inf")])):
        found = instance("same", record(n=-5, s=s, xs=xs))
        assert (found.n, found.s, found.xs) == (-5, s, xs)
    assert instance("small", -100, True, 1.5) == -150.0
    assert instance("small", 100, False, 0.25) == 99.75
    assert instance("maybe", None, "1.5", True) is None
    assert instance("maybe", 254, None, None) == 255
    assert instance("colour", "red") == "dark-blue"
    midnight = "2026-02-03T00:00:00+00:00"
    for given, expected in (
        ("2026-01-01T01:02:03", "2026-01-01T01:02:03+00:00"),
        ("2026-01-01 01:02:03.5Z", "2026-01-01T01:02:03.500000+00:00"),
        ("9999-12-31T23:59:59.999999+00:00", "9999-12-31T23:59:59.999999+00:00"),
    ):
        assert instance("moments", "2026-02-03", given) == [expected, midnight]
        assert instance("day", given) == given[:10]


def test_what_ends_a_call(instance: Instance) -> None:
    now = "2026-01-01T00:00:00"
    for name, args in (
        ("fails", (0,)),
        ("maybe", (255, None, None)),
        ("colour", ("green",)),
        ("decimals", ("x", "1")),
        ("decimals", ("NaN", "1")),
        ("dates", ("2026-02-30", now, 1)),
        ("dates", (now, now, 1)),
        ("dates", ("2026-02-03", "2026-01-01", 1)),
        ("dates", ("2026-02-03", now + "+01:00", 1)),
        ("dates", ("2026-02-03", now + ".1234567", 1)),
    ):
        instance.traps(name, *args)
    assert instance("fails", 5) == 2


def test_memory_is_reused(instance: Instance) -> None:
    for _ in range(300):
        assert instance("grown", 5000)[0] == "10000"


RESULTS = """
from dataclasses import dataclass


@dataclass
class Fault:
    line_no: int
    message: str


@dataclass
class Halved:
    ok: int | None
    err: list[Fault] | None


def halved(n: int) -> Halved:
    if n % 2 == 0:
        return Halved(n // 2, None)
    if n < 0:
        return Halved(None, None)
    return Halved(None, [Fault(n, "odd")])


def checked(n: int) -> str | None:
    if n > 0:
        return None
    return "too small"
"""

RESULTS_WIT = """
package a:b;

interface types { record fault { line-no: u32, message: string } }

world w {
  use types.{fault};
  export halved: func(n: s64) -> result<s64, list<fault>>;
  export checked: func(n: s64) -> result<_, string>;
}

world other { export checked: func(n: s64) -> result<_, string>; }
"""


def test_results() -> None:
    found = Instance(torva.component(RESULTS, RESULTS_WIT, "w"))
    assert found("halved", 8) == 4
    [fault] = found("halved", 7)
    assert (getattr(fault, "line-no"), fault.message) == (7, "odd")
    assert found("checked", 1) is None
    assert found("checked", 0) == "too small"
    found.traps("halved", -7)
    other = Instance(torva.component(RESULTS, RESULTS_WIT, "other"))
    assert other("checked", 0) == "too small"


def test_nearly_everything_unused_is_left_out() -> None:
    wasm = torva.component(
        "def f(n: int) -> int:\n    return n + 1\n",
        "package a:b; world w { export f: func(n: s64) -> s64; }",
    )
    assert Instance(wasm)("f", 1) == 2
    assert len(wasm) < len(torva.component(SOURCE, WIT))


IMPORTS = """
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Protocol


@dataclass
class Item:
    id: int | None
    name: str
    price: Decimal | None
    sizes: list[int]
    colour: str


@dataclass
class Note:
    text: str


class Tools(Protocol):
    @staticmethod
    def same(item: Item) -> Item: ...

    @staticmethod
    def items(items: list[Item]) -> list[Item]: ...

    @staticmethod
    def small(a: int, b: bool, c: float, d: int | None) -> int: ...

    @staticmethod
    def number(x: float | None) -> float | None: ...

    @staticmethod
    def half(x: float) -> float: ...

    @staticmethod
    def many(a: str, b: str, c: str, d: str, e: str, f: str, g: str, h: str, i: int) -> str: ...

    @staticmethod
    def when(d: date, t: datetime) -> datetime: ...

    @staticmethod
    def tick() -> None: ...

    @staticmethod
    def colour(name: str) -> str: ...

    @staticmethod
    def on(b: bool) -> bool: ...


class Database(Protocol):
    @staticmethod
    def insert(rows: list[Item] | list[Note], times: int = 2) -> None: ...


def same(item: Item) -> Item:
    return Tools.same(item)


def items(items: list[Item]) -> list[Item]:
    return Tools.items(items=items)


def small(a: int, b: bool, c: float, d: int | None) -> int:
    return Tools.small(a, b, c, d)


def number(x: float | None) -> float | None:
    return Tools.number(x)


def half(x: float) -> float:
    return Tools.half(x)


def many(a: str, i: int) -> str:
    return Tools.many(a, "b", "", "d", "e", "f", "g", "h", i)


def when(d: date, t: datetime) -> datetime:
    return Tools.when(d, t)


def ticks(n: int) -> int:
    for i in range(n):
        Tools.tick()
    return n


def colour(name: str, on: bool) -> str:
    try:
        return Tools.colour(name) + str(Tools.on(on))
    except ValueError as e:
        return str(e)


def insert(items: list[Item], notes: list[str]) -> str:
    rows: list[Note] = []
    for text in notes:
        rows.append(Note(text))
    try:
        Database.insert(items)
        Database.insert(rows, times=3)
    except OverflowError as e:
        return "overflow: " + str(e)
    except RuntimeError as e:
        return "failed: " + str(e)
    return "done"


def insert_or_end(items: list[Item]) -> None:
    Database.insert(items)
"""

IMPORTS_WIT = """
package a:b@1.2.3;

interface types {
  enum colours { red, dark-blue }
  record item {
    id: option<u8>, name: string, price: option<string>, sizes: list<s16>, colour: colours
  }
}

interface tools {
  use types.{item, colours};
  same: func(item: item) -> item;
  items: func(items: list<item>) -> list<item>;
  small: func(a: s8, b: bool, c: f32, d: option<u16>) -> s8;
  number: func(x: option<f64>) -> option<f64>;
  half: func(x: f64) -> result<f64, string>;
  many: func(a: string, b: string, c: string, d: string, e: string, f: string,
             g: string, h: string, i: u8) -> string;
  when: func(d: string, t: string) -> string;
  tick: func();
  colour: func(name: colours) -> colours;
  on: func(b: bool) -> bool;
}

interface table-item {
  use types.{item};
  insert: func(rows: list<item>, times: u8) -> result<_, string>;
}

interface table-note {
  record note { text: string }
  insert: func(rows: list<note>, times: u8) -> result<_, string>;
}

interface unused { nothing: func(); }

world w {
  import tools;
  import table-item;
  import table-note;
  import unused;
  use types.{item};
  export same: func(item: item) -> item;
  export items: func(items: list<item>) -> list<item>;
  export small: func(a: s64, b: bool, c: f64, d: option<s64>) -> s64;
  export number: func(x: option<f64>) -> option<f64>;
  export half: func(x: f64) -> f64;
  export many: func(a: string, i: s64) -> string;
  export when: func(d: string, t: string) -> string;
  export ticks: func(n: u32) -> u32;
  export colour: func(name: string, on: bool) -> string;
  export insert: func(items: list<item>, notes: list<string>) -> string;
  export insert-or-end: func(items: list<item>);
}
"""

TABLES = {
    "Database.insert(list[Item], int)": "table-item.insert",
    "Database.insert(list[Note], int)": "a:b/table-note@1.2.3.insert",
}


class Host:
    """What a component imports, noting each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def noted(self, name: str, answer: Any) -> Any:
        def call(_: object, *args: object) -> object:
            self.calls.append((name, *args))
            return answer(*args)

        return call

    def link(self, linker: Linker, *_: object) -> None:
        def half(x: float) -> object:
            return x / 2 if x >= 0 else f"{x} is below 0"

        def failing(rows: list[Any], times: int) -> str | None:
            return (
                "é is no name"
                if any(vars(r).get("name") == "é" for r in rows)
                else None
            )

        def fail() -> None:
            raise ValueError("this ends it")

        answers: dict[str, dict[str, Any]] = {
            "tools": {
                "same": lambda item: item,
                "items": lambda items: items[::-1],
                "small": lambda a, b, c, d: -a if b else int(c) + (d or 0),
                "number": lambda x: None if x is None else x * 2,
                "half": half,
                "many": lambda *given: "|".join(map(str, given)),
                "when": lambda d, t: d + t[10:],
                "tick": lambda: None,
                "colour": lambda name: "red" if name == "dark-blue" else "dark-blue",
                "on": lambda b: not b,
            },
            "table-item": {"insert": failing},
            "table-note": {"insert": failing},
        }
        with linker.root() as root:
            for interface, functions in answers.items():
                with root.add_instance(f"a:b/{interface}@1.2.3") as instance:
                    for name, answer in functions.items():
                        instance.add_func(name, self.noted(name, answer))


@pytest.fixture(scope="module")
def importing() -> Instance:
    return Instance(torva.component(IMPORTS, IMPORTS_WIT, imports=TABLES), Host())


def item(**fields: object) -> Record:
    full = {"id": 1, "name": "a", "price": "1.50", "sizes": [1, -2], "colour": "red"}
    return record(**{**full, **fields})


def test_imports(importing: Instance) -> None:
    given = [
        item(),
        item(id=None, name="", price=None, sizes=[], colour="dark-blue"),
        item(id=255, name="é👋" * 50, price="-0.00", sizes=list(range(-500, 500))),
    ]
    for one in given:
        assert vars(importing("same", one)) == vars(one)
    for rows in ([], given, given * 700):
        found = importing("items", rows)
        assert [vars(row) for row in found] == [vars(row) for row in rows[::-1]]
    assert importing("small", 127, True, 0.0, None) == -127
    assert importing("small", -128, False, 2.5, 100) == 102
    assert importing("small", -128, False, -2.5, None) == -2
    assert importing("number", None) is None
    assert importing("number", 0.25) == 0.5
    assert importing("half", 5.0) == 2.5
    assert importing("many", "é", 255) == "é|b||d|e|f|g|h|255"
    moment = "2026-01-01T01:02:03.500000+00:00"
    assert importing("when", "2020-02-03", moment) == "2020-02-03" + moment[10:]
    assert importing("ticks", 10_000) == 10_000
    assert importing("colour", "red", True) == "dark-blueFalse"


def test_what_imports_raise(importing: Instance) -> None:
    host = importing.host
    assert isinstance(host, Host)
    assert importing("colour", "green", True) == "'green' isn't one of red, dark-blue"
    host.calls.clear()
    assert importing("insert", [item()], ["x", ""]) == "done"
    [(_, [first], twice), (_, notes, thrice)] = host.calls
    assert (first.name, twice) == ("a", 2)
    assert ([note.text for note in notes], thrice) == (["x", ""], 3)
    host.calls.clear()
    assert (
        importing("insert", [item(), item(name="é")], ["x"]) == "failed: é is no name"
    )
    assert len(host.calls) == 1
    for a, d in ((128, None), (-129, None), (0, 65536), (0, -1)):
        host.calls.clear()
        importing.traps("small", a, True, 0.0, d)
        assert host.calls == []
    importing.traps("half", -1.0)
    importing.traps("insert-or-end", [item(name="é")])
    assert importing("half", 1.0) == 0.5


def test_imports_that_overflow() -> None:
    source = IMPORTS.replace("times: int = 2", "times: int = 256")
    found = Instance(torva.component(source, IMPORTS_WIT, imports=TABLES), Host())
    assert found("insert", [], []) == "overflow: 256 is out of range for u8"


@pytest.mark.parametrize(
    ("protocol", "call", "message"),
    [
        ("def f(n: int) -> None: ...", "Host.f(1)", None),
        ("def f(n: int) -> None: ...", "Host.f()", "`n`"),
        ("def f(n: int) -> None: ...", "Host.f('')", "expected int, got str"),
        ("def f(n: int) -> None: ...", "Host.g()", "`Host` has no static method `g`"),
        ("def f(n: str) -> None: ...", "Host.f('')", "`Host.f`: parameter `n`: .*str"),
        ("def f() -> None: ...", "Host.f()", "has it take 1 parameter, not 0"),
        ("def f(n: int) -> int: ...", "Host.f(1)", "the WIT has none, but it's int"),
        ("def g() -> None: ...", "Host.g()", "the WIT's `a:b/host` has no `g`"),
        ("def h() -> None: ...", "Host.h()", "needs a string as its error"),
        ("def f(n: int | str) -> None: ...", "Host.f(1.5)", "int | str, not float"),
        ("def f(n: int | Nope) -> None: ...", "Host.f(1)", "Nope"),
    ],
)
def test_imports_that_do_not_fit(protocol: str, call: str, message: str | None) -> None:
    source = f"""from typing import Protocol


class Host(Protocol):
    @staticmethod
    {protocol}


def run() -> None:
    {call}
"""
    wit = """package a:b; interface host { f: func(n: s64); h: func() -> result<_, u8>; }
        world w { import host; export run: func(); }"""
    if message is None:
        torva.component(source, wit)
        with pytest.raises(torva.CompileError, match="Host"):
            torva.Runtime().load(source)
        missing = wit.replace("import host;", "")
        with pytest.raises(torva.CompileError, match="doesn't import the interface"):
            torva.component(source, missing)
        return
    with pytest.raises(torva.CompileError, match=message):
        torva.component(source, wit)


TOOLS_WIT = """
package shop:tools@1.0.0;

interface money {
  type decimal = string;
  record day { value: string }
  record moment { value: string }
  enum size { small, extra-large }
  record pair { a: u8, b: u8 }

  doubled: func(price: decimal) -> decimal;
  next-day: func(day: day, days: s16) -> day;
  later: func(moments: list<moment>, by: option<u8>) -> list<moment>;
  %from: func(%in: u8, name: string) -> string;
  resized: func(size: size) -> size;
  first: func(texts: list<string>) -> option<string>;
  half: func(n: s64) -> result<s64, string>;
  ping: func();
  sum: func(pair: pair) -> u8;
}

world tools { export money; }
world shop {
  import money;
  export run: func(name: string) -> string;
}
"""

TYPES: dict[str, type] = {"decimal": Decimal, "day": date, "moment": datetime}

MONEY = """
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal


@dataclass
class Pair:
    a: int
    b: int


@dataclass
class Halved:
    ok: int | None
    err: str | None


class Money:
    @staticmethod
    def doubled(price: Decimal) -> Decimal:
        return Money.times(price, 2)

    @staticmethod
    def next_day(day: date, days: int) -> date:
        return day + timedelta(days=days)

    @staticmethod
    def later(moments: list[datetime], by: int | None) -> list[datetime]:
        out: list[datetime] = []
        for moment in moments:
            if by is not None:
                moment = moment + timedelta(hours=by)
            out.append(moment)
        return out

    @staticmethod
    def from_(n: int, name: str) -> str:
        return f"{name} {n}"

    @staticmethod
    def resized(size: str) -> str:
        if size == "small":
            return "extra-large"
        return "small"

    @staticmethod
    def first(texts: list[str]) -> str | None:
        if len(texts) == 0:
            return None
        return texts[0]

    @staticmethod
    def half(n: int) -> Halved:
        if n % 2 == 1:
            return Halved(None, f"{n} is odd")
        return Halved(n // 2, None)

    @staticmethod
    def ping() -> None:
        pass

    @staticmethod
    def sum(pair: Pair) -> int:
        return pair.a + pair.b

    @staticmethod
    def times(price: Decimal, n: int) -> Decimal:
        return price * n
"""

SHOP = """
from datetime import date, datetime
from decimal import Decimal

from shop.tools import Money


def run(name: str) -> str:
    Money.ping()
    out = [str(Money.doubled(Decimal("1.50"))), str(Money.doubled(Decimal("0.0000001")))]
    out.append(str(Money.next_day(date(2026, 12, 31), days=1)))
    for moment in Money.later([datetime(2026, 1, 1, 23), datetime(2026, 1, 2)], 2):
        out.append(str(moment))
    out.append(Money.from_(in_=7, name=name))
    out.append(Money.resized("small"))
    out.append(repr(Money.first([])) + repr(Money.first([name, "b"])))
    try:
        out.append(str(Money.half(8)))
        Money.half(7)
    except RuntimeError as e:
        out.append(str(e))
    return "|".join(out)
"""


def resolve(module: str, name: str) -> str | None:
    if module == "shop.broken":
        raise ImportError(f"{name} is broken")
    if module == "shop.bug":
        raise ZeroDivisionError("a bug")
    names = {"Money": "money", "Full": "shop:tools/money@1.0.0", "Lost": "lost"}
    return names.get(name) if module == "shop.tools" else None


class Linked:
    """A component's exported interface, for another to import."""

    def __init__(self, wasm: bytes) -> None:
        self.wasm = wasm

    def link(self, linker: Linker, store: Store, engine: Engine) -> None:
        name = "shop:tools/money@1.0.0"
        instance = linker.instantiate(store, Component(engine, self.wasm))
        interface = instance.get_export_index(store, name)

        def forward(function: str) -> Callable[..., object]:
            index = instance.get_export_index(store, function, interface)
            assert index is not None
            found = instance.get_func(store, index)
            assert found is not None
            return lambda context, *args: found(context, *args)

        names = ("doubled", "next-day", "later", "from", "resized", "first", "half")
        with linker.root() as root, root.add_instance(name) as target:
            for function in (*names, "ping", "sum"):
                target.add_func(function, forward(function))


@pytest.fixture(scope="module")
def money() -> bytes:
    return torva.component(MONEY, TOOLS_WIT, "tools", types=TYPES)


def test_a_component_imports_another(money: bytes) -> None:
    wasm = torva.component(SHOP, TOOLS_WIT, "shop", types=TYPES, resolve=resolve)
    shop = Instance(wasm, Linked(money))
    expected = "3.00|2E-7|2027-01-01|2026-01-02 01:00:00|2026-01-02 02:00:00|é 7|"
    expected += "extra-large|None'é'|4|7 is odd"
    for _ in range(3):
        assert shop("run", "é") == expected


def test_exported_interfaces(money: bytes) -> None:
    renamed = MONEY.replace("Money", "Till")
    named = {"Till": "money"}
    full = {"Till": "shop:tools/money@1.0.0"}
    for exports in (named, full):
        wasm = torva.component(
            renamed, TOOLS_WIT, "tools", types=TYPES, exports=exports
        )
        assert b"shop:tools/money@1.0.0" in wasm
    with pytest.raises(torva.CompileError, match="needs a class for the interface"):
        torva.component(renamed, TOOLS_WIT, "tools", types=TYPES)
    missing = MONEY.replace("def next_day", "def day_after")
    with pytest.raises(torva.CompileError, match=r"needs a function `Money\.next_day`"):
        torva.component(missing, TOOLS_WIT, "tools", types=TYPES)
    engine = Engine()
    store = Store(engine)
    instance = Linker(engine).instantiate(store, Component(engine, money))
    interface = instance.get_export_index(store, "shop:tools/money@1.0.0")

    def call(name: str, *args: object) -> Any:
        index = instance.get_export_index(store, name, interface)
        assert index is not None
        found = instance.get_func(store, index)
        assert found is not None
        return found(store, *args)

    assert call("doubled", "0.00000001") == "0.00000002"
    assert call("doubled", "-1.50") == "-3.00"
    assert vars(call("next-day", record(value="2026-02-28"), 1)) == {
        "value": "2026-03-01"
    }
    assert call("sum", record(a=1, b=2)) == 3
    assert call("half", 5) == "5 is odd"


@pytest.mark.parametrize(
    ("old", "new", "message", "line"),
    [
        ("shop.tools", "shop.other", "can't import `Money` from `shop.other`", 5),
        ("import Money", "import Nothing", "can't import `Nothing` from", 5),
        ("shop.tools", "shop.broken", "Money is broken", 5),
        ("import Money", "import Lost", "doesn't import the interface `lost`", 5),
        ("from shop.tools", "from .shop.tools", "relative imports", 5),
        ("import Decimal", "import Money", "can't import `Money` from `decimal`", 3),
        ("Money.ping()", "Money.pong()", "no static method `pong`", 9),
        ("Money.ping()", "Money.ping(1)", "ping", 9),
        ("Money.ping()", "Money.sum(1)", "a record, which needs a protocol", 9),
        ("Money.ping()", "Money.doubled(1.5)", "expected Decimal, got float", 9),
        ("Money.ping()", "Money.doubled('a')", "expected Decimal, got str", 9),
        ("def run", "class Money:\n    pass\n\n\ndef run", "both imported and def", 5),
        ("def run", "def Money() -> None:\n    pass\n\n\ndef run", "both imported", 5),
    ],
)
def test_bad_imports(old: str, new: str, message: str, line: int) -> None:
    source = SHOP.replace(old, new, 1)
    with pytest.raises(torva.CompileError, match=message) as caught:
        torva.component(source, TOOLS_WIT, "shop", types=TYPES, resolve=resolve)
    assert caught.value.line == line


def test_resolving() -> None:
    asked: list[tuple[str, str]] = []

    def noted(module: str, name: str) -> str | None:
        asked.append((module, name))
        return resolve(module, name)

    torva.component(SHOP, TOOLS_WIT, "shop", types=TYPES, resolve=noted)
    assert asked == [("shop.tools", "Money")]
    full = SHOP.replace("Money", "Full")
    torva.component(full, TOOLS_WIT, "shop", types=TYPES, resolve=resolve)
    with pytest.raises(ZeroDivisionError, match="a bug"):
        source = SHOP.replace("shop.tools", "shop.bug")
        torva.component(source, TOOLS_WIT, "shop", types=TYPES, resolve=resolve)
    with pytest.raises(TypeError):
        wrong: Any = lambda module, name: 1
        torva.component(SHOP, TOOLS_WIT, "shop", types=TYPES, resolve=wrong)
    with pytest.raises(torva.CompileError, match="can't import `Money`"):
        torva.component(SHOP, TOOLS_WIT, "shop", types=TYPES)
    with pytest.raises(torva.CompileError, match="can't import `Money`"):
        torva.Runtime().load(SHOP)


def test_analyze() -> None:
    def analyzed(source: str, **given: Any) -> torva.Analysis:
        given = {"types": TYPES, "resolve": resolve, **given}
        return torva.analyze_component(source, TOOLS_WIT, "shop", **given)

    def types_in(source: str, found: torva.Analysis) -> dict[str, str]:
        lines = source.split("\n")
        return {
            lines[e.line - 1][e.column - 1 : e.end_column - 1]: e.type
            for e in found.expressions
            if e.line == e.end_line
        }

    found = analyzed(SHOP)
    types = types_in(SHOP, found)
    assert types["Money.doubled"] == "(price: Decimal) -> Decimal"
    assert types["Money.resized"] == "(size: str) -> str"
    assert types["moment"] == "datetime"
    [money] = found.classes
    assert (money.name, money.fields, money.methods) == ("Money", {}, {})
    assert money.static_methods["first"] == "(texts: list[str]) -> str | None"
    assert money.static_methods["half"] == "(n: int) -> int"
    assert "sum" not in money.static_methods

    for line in ("Money.", "x = Money.", "Money.doubled(Money.)", "Money.pong()"):
        source = SHOP.replace("Money.ping()", line)
        found = analyzed(source)
        assert types_in(source, found)["moment"] == "datetime"
        assert [c.name for c in found.classes] == ["Money"]
    for old, new in (("shop.tools", "shop.broken"), ("import Money", "import Lost")):
        source = SHOP.replace(old, new)
        found = analyzed(source)
        assert types_in(source, found)["name"] == "str"
        assert found.classes == []
    assert analyzed(SHOP, resolve=None).classes == []
    with pytest.raises(ZeroDivisionError, match="a bug"):
        analyzed(SHOP.replace("shop.tools", "shop.bug"))
    with pytest.raises(ValueError, match="the WIT is wrong"):
        torva.analyze_component(SHOP, "interface {")


def test_analyze_a_protocol_that_is_imported() -> None:
    wit = """
package shop:orders;
interface orders {
  record order { id: s64 }
  save: func(orders: list<order>) -> result<_, string>;
}
world shop { import orders; export run: func(); }
"""
    source = """
from dataclasses import dataclass
from typing import Protocol

@dataclass
class Order:
    id: int

class Orders(Protocol):
    @staticmethod
    def save(orders: list[Order]) -> None: ...

def run() -> None:
    Orders.
"""
    found = torva.analyze_component(source, wit)
    shown = [(c.name, c.fields, c.static_methods) for c in found.classes]
    assert shown == [
        ("Order", {"id": "int"}, {}),
        ("Orders", {}, {"save": "(orders: list[Order]) -> None"}),
    ]


def test_types(money: bytes) -> None:
    with pytest.raises(torva.CompileError, match="expected str, got Decimal"):
        torva.component(SHOP, TOOLS_WIT, "shop", resolve=resolve)
    with pytest.raises(torva.CompileError, match="the WIT has Decimal, not str"):
        source = MONEY.replace("price: Decimal", "price: str").replace(
            "price * n", "Decimal(price)"
        )
        torva.component(source, TOOLS_WIT, "tools", types=TYPES)
    with pytest.raises(ValueError, match="type of `decimal` is for text"):
        torva.component(MONEY, TOOLS_WIT, "tools", types={"decimal": int})
    with pytest.raises(torva.CompileError, match="`size` isn't a string"):
        torva.component(MONEY, TOOLS_WIT, "tools", types={**TYPES, "size": str})


BYTES_WIT = """
package shop:files@1.0.0;

interface files {
  type byte = u8;
  type blob = list<byte>;
  record file { name: string, data: blob, more: option<list<u8>> }
  joined: func(files: list<file>) -> file;
  flipped: func(data: blob) -> result<list<u8>, string>;
  numbers: func(data: list<u8>) -> list<u8>;
}

world disk { export files; }
world reader {
  import files;
  export shown: func(data: list<u8>) -> string;
}
"""

FILES = """
from dataclasses import dataclass


@dataclass
class File:
    name: str
    data: bytes
    more: bytes | None


@dataclass
class Flipped:
    ok: bytes | None
    err: str | None


class Files:
    @staticmethod
    def joined(files: list[File]) -> File:
        data: list[bytes] = []
        for file in files:
            data.append(file.data)
            more = file.more
            if more is not None:
                data.append(more)
        found = b"-".join(data)
        return File(repr(files), found, found)

    @staticmethod
    def flipped(data: bytes) -> Flipped:
        if data == b"":
            return Flipped(None, "nothing")
        out: list[int] = []
        for byte in data:
            out.append(255 - byte)
        return Flipped(bytes(out), None)

    @staticmethod
    def numbers(data: list[int]) -> list[int]:
        data.append(len(data) % 256)
        return data
"""

READER = """
from shop.files import Files


def shown(data: bytes) -> str:
    out = [data.hex(), str(data), repr({data: data})]
    try:
        out.append(repr(Files.flipped(data)))
        out.append(bytes.fromhex(data.decode()).decode())
    except RuntimeError as e:
        out.append(str(e))
    except ValueError as e:
        out.append(str(e))
    out.append(repr(Files.numbers(data)))
    return "|".join(out)
"""


def test_bytes() -> None:
    files = torva.component(FILES, BYTES_WIT, "disk")
    engine = Engine()
    store = Store(engine)
    instance = Linker(engine).instantiate(store, Component(engine, files))
    interface = instance.get_export_index(store, "shop:files/files@1.0.0")

    def call(name: str, *args: object) -> Any:
        index = instance.get_export_index(store, name, interface)
        assert index is not None
        found = instance.get_func(store, index)
        assert found is not None
        return found(store, *args)

    every = bytes(range(256))
    given = [
        record(name="a", data=every, more=None),
        record(name="b", data=b"", more=b"\xff\x00"),
    ]
    made = call("joined", given)
    assert made.data == made.more == every + b"--\xff\x00"
    expected = f"[File(name='a', data={every!r}, more=None), "
    assert made.name == expected + "File(name='b', data=b'', more=b'\\xff\\x00')]"
    assert call("flipped", every) == every[::-1]
    assert call("flipped", b"") == "nothing"
    assert bytes(call("numbers", b"\x05\x06")) == b"\x05\x06\x02"

    class Host:
        def link(self, linker: Linker, *_: object) -> None:
            with (
                linker.root() as root,
                root.add_instance("shop:files/files@1.0.0") as target,
            ):
                target.add_func("joined", lambda _, given: given[0])
                target.add_func("flipped", lambda _, data: call("flipped", data))
                target.add_func("numbers", lambda _, data: call("numbers", data))

    wasm = torva.component(
        READER,
        BYTES_WIT,
        "reader",
        resolve=lambda module, name: "files" if module == "shop.files" else None,
    )
    linker = Linker(engine)
    Host().link(linker)
    reader = linker.instantiate(store, Component(engine, wasm))
    shown = reader.get_func(store, "shown")
    assert shown is not None
    python: dict[str, Any] = {}
    source = "class Files:\n    flipped = staticmethod(lambda data: flipped(data))\n"
    source += (
        "    numbers = staticmethod(lambda data: data + bytes([len(data) % 256]))\n"
    )
    source += READER.replace("from shop.files import Files\n", "")

    def flipped(data: bytes) -> bytes:
        if not data:
            raise RuntimeError("nothing")
        return bytes(255 - byte for byte in data)

    python["flipped"] = flipped
    exec(source, python)  # noqa: S102
    for data in (b"", b"ff", b"c3a9", b"c3", b"\xc3", b"it's", b"0", every):
        assert shown(store, data) == python["shown"](data)


def test_slices() -> None:
    source = """
def f(s: str, b: bytes) -> list[str]:
    parts = s.split()
    out = [s[1:], s[::-1], s[-2:3], repr(b[1:]), repr(b[::-2])]
    if s.startswith("é") and not b.startswith(b"\\xff"):
        out.append(repr([parts[1:], parts[::-1]]))
    return out
"""
    wit = "package a:b; world w {"
    wit += " export f: func(s: string, b: list<u8>) -> list<string>; }"
    engine = Engine()
    store = Store(engine)
    component = Component(engine, torva.component(source, wit))
    f = Linker(engine).instantiate(store, component).get_func(store, "f")
    assert f is not None
    python: dict[str, Any] = {}
    exec(source, python)  # noqa: S102
    for s, b in (("", b""), ("éa 👋 b", b"abcde"), ("é b", b"\xffa"), ("abc", b"a")):
        assert f(store, s, b) == python["f"](s, b)


def test_bytes_that_do_not_fit() -> None:
    source = "def f(data: bytes) -> None:\n    pass"
    for ty, message in (
        ("list<s8>", "the WIT has a list, not bytes"),
        ("string", "not bytes"),
        ("u8", "int, not bytes"),
    ):
        wit = f"package a:b; world w {{ export f: func(data: {ty}); }}"
        with pytest.raises(torva.CompileError, match=message):
            torva.component(source, wit)


def test_classes_without_fields() -> None:
    source = """
class Tools:
    @staticmethod
    def twice(n: int) -> int:
        return n * 2


def f(n: int) -> int:
    return Tools.twice(n)
"""
    runtime = torva.Runtime()
    assert runtime.call(runtime.load(source), "f", 4) == 8
    with pytest.raises(torva.CompileError, match="with fields needs `@dataclass`"):
        runtime.load(source.replace("class Tools:", "class Tools:\n    n: int\n"))


CLASS = "from dataclasses import dataclass\n\n\n@dataclass\nclass P:\n    a: int\n\n\n"


@pytest.mark.parametrize(
    ("source", "function", "message"),
    [
        ("def g() -> None:\n    pass", "f: func()", "needs a function `f`"),
        ("def f(n: int) -> None:\n    pass", "f: func()", "`f`"),
        ("def f(n: int) -> None:\n    pass", "f: func(n: string)", "`n`.*string.*int"),
        (
            "def f() -> int:\n    return 1",
            "f: func()",
            "the WIT has none, but it's int",
        ),
        ("def f() -> int:\n    return 1", "f: func() -> bool", "bool, not int"),
        (
            CLASS + "def f(p: P) -> None:\n    pass",
            "f: func(p: p)",
            "needs the WIT's `b`",
        ),
        (
            CLASS.replace("a: int", "a: int\n    b: int\n    c: int")
            + "def f(p: P) -> None:\n    pass",
            "f: func(p: p)",
            r"no `P\.c`",
        ),
        ("def f(n: int) -> None:\n    pass", "f: func(n: v)", "variant"),
        ("def f() -> None:\n    print(1)", "f: func()", "a component can't"),
        (
            "import time\n\n\ndef f() -> float:\n    return time.time()",
            "f: func() -> f64",
            "a component can't",
        ),
        ("def f() -> int:\n    return ''", "f: func() -> s64", "expected int, got str"),
    ],
)
def test_programs_that_do_not_fit(source: str, function: str, message: str) -> None:
    types = "record p { a: s64, b: s64 } variant v { x, y(s64) }"
    wit = f"package a:b; world w {{ {types} export {function}; }}"
    with pytest.raises(torva.CompileError, match=message):
        torva.component(source, wit)


@pytest.mark.parametrize(
    ("wit", "world"),
    [
        ("", None),
        ("world", None),
        ("package a:b;", None),
        ("package a:b; world w { }", None),
        ("package a:b; world w { export f: func(); }", "x"),
        (
            "package a:b; world w { export f: func(); } world x { export f: func(); }",
            None,
        ),
    ],
)
def test_bad_wit(wit: str, world: str | None) -> None:
    with pytest.raises(ValueError) as caught:
        torva.component("def f() -> None:\n    pass", wit, world)
    assert not isinstance(caught.value, torva.CompileError)


def test_component_omits_local_rust_paths() -> None:
    wasm = torva.component(
        "def f() -> None:\n    pass", "package a:b; world w { export f: func(); }"
    )
    assert b"/.rustup/" not in wasm
    assert b"/.cargo/registry/" not in wasm
    assert b"/Users/" not in wasm
    assert b"/home/" not in wasm


def test_the_support_is_up_to_date() -> None:
    """If this fails, run support/build.sh."""
    for line in (SUPPORT / "built.sha256").read_text().splitlines():
        expected, name = line.split()
        content = (SUPPORT.parent / name).read_bytes()
        if not name.endswith(".wasm"):
            content = content.replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == expected, name


def test_own_exceptions() -> None:
    source = """
class CreditError(Exception):
    pass


class LimitError(CreditError):
    pass


def caught(n: int) -> str:
    try:
        return str(fail(n))
    except CreditError as e:
        return str(e)


def fail(n: int) -> int:
    if n > 1:
        raise LimitError(f"over by {n}")
    if n > 0:
        raise ValueError("value")
    return n
"""
    wit = """package a:b;

world w {
  export caught: func(n: s64) -> string;
  export fail: func(n: s64) -> s64;
}
"""
    instance = Instance(torva.component(source, wit))
    assert instance("caught", 0) == "0"
    assert instance("caught", 5) == "over by 5"
    for n in (1, 2):
        instance.traps("fail", n)
