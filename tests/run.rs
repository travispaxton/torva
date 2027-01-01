use std::time::Duration;

use torva::{CompileError, Function, Host, Limits, Runtime, Type, Value};

/// Few calls, as on Linux each test's runtime reserves address space for them,
/// and as many tests run at once as there are cores.
fn limits() -> Limits {
    Limits {
        calls: 50,
        ..Limits::default()
    }
}

const PROGRAM: &str = r#"
def fib(n: int) -> int:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def sieve(n: int) -> int:
    flags: list[bool] = []
    i = 0
    while i <= n:
        flags.append(True)
        i = i + 1
    count = 0
    p = 2
    while p <= n:
        if flags[p]:
            count = count + 1
            m = p * p
            while m <= n:
                flags[m] = False
                m = m + p
        p = p + 1
    return count


def floor(a: int, b: int) -> int:
    return a // b * 1000 + a % b


def last(n: int) -> int:
    xs: list[int] = []
    i = 0
    while i < n:
        xs.append(i * i)
        i += 1
    return xs[-1]


def spin(n: int) -> int:
    while True:
        n = n + 1
    return n
"#;

fn call(name: &str, args: &[Value]) -> wasmtime::Result<Value> {
    let runtime = Runtime::new(Limits {
        timeout: Duration::from_millis(100),
        ..limits()
    })?;
    let program = runtime.load(PROGRAM)?;
    runtime.call(&program, name, args)
}

#[test]
fn runs() {
    assert_eq!(call("fib", &[Value::Int(20)]).unwrap(), Value::Int(6765));
    assert_eq!(call("sieve", &[Value::Int(1000)]).unwrap(), Value::Int(168));
    assert_eq!(
        call("last", &[Value::Int(100)]).unwrap(),
        Value::Int(99 * 99)
    );
}

#[test]
fn floors_like_python() {
    assert_eq!(
        call("floor", &[Value::Int(-7), Value::Int(2)]).unwrap(),
        Value::Int(-4 * 1000 + 1)
    );
    assert_eq!(
        call("floor", &[Value::Int(7), Value::Int(-2)]).unwrap(),
        Value::Int(-4 * 1000 - 1)
    );
}

#[test]
fn traps() {
    assert!(call("last", &[Value::Int(0)]).is_err());
    assert!(call("floor", &[Value::Int(1), Value::Int(0)]).is_err());
    assert!(call("spin", &[Value::Int(0)]).is_err());
}

#[test]
fn rejects() {
    let runtime = Runtime::new(limits()).unwrap();
    for source in [
        "x = 1\n",
        "def f(x) -> int:\n    return x\n",
        "def f(x: int) -> int:\n    return x + True\n",
        "def f(x: int) -> int:\n    import os\n    return x\n",
    ] {
        let err = runtime.load(source).err().expect(source);
        assert!(
            err.downcast_ref::<CompileError>().is_some(),
            "{source}: {err}"
        );
    }
    let program = runtime.load(PROGRAM).unwrap();
    assert!(runtime.call(&program, "fib", &[Value::Bool(true)]).is_err());
    assert!(runtime.call(&program, "missing", &[]).is_err());
}

#[test]
fn print_goes_to_logger() {
    let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = lines.clone();
    let runtime = Runtime::new(limits())
        .unwrap()
        .with_logger(move |line| sink.lock().unwrap().push(line.to_string()));
    let program = runtime
        .load(
            "def f(n: int) -> int:\n    print(n, True, n - 100, -9223372036854775807 - 1)\n    print()\n    return n\n",
        )
        .unwrap();
    assert_eq!(
        runtime.call(&program, "f", &[Value::Int(7)]).unwrap(),
        Value::Int(7)
    );
    assert_eq!(
        *lines.lock().unwrap(),
        ["7 True -93 -9223372036854775808", ""]
    );
}

#[test]
fn round_trips_binary_and_text() {
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime
        .load("def f(n: int, b: bool) -> int:\n    print(n)\n    return n * 2\n")
        .unwrap();
    let wat = program.to_wat().unwrap();
    assert!(wat.contains("def f(n: int, b: bool) -> int"), "{wat}");
    for loaded in [
        runtime.load_wasm(program.to_wasm()).unwrap(),
        runtime.load_wat(&wat).unwrap(),
    ] {
        let args = [Value::Int(21), Value::Bool(true)];
        assert_eq!(runtime.call(&loaded, "f", &args).unwrap(), Value::Int(42));
    }
    assert!(runtime.load_wat("(module)").is_err());
    let lying = r#"(module (func (export "f") (param i32) (result i32) local.get 0)
        (@custom "torva" "def f(n: int) -> int: ...\n"))"#;
    assert!(runtime.load_wat(lying).is_err());
}

const TYPES: &str = r#"
def mean(xs: list[float]) -> float:
    total = 0.0
    for x in xs:
        total += x
    return total / len(xs)


def halves(n: int) -> float:
    return n / 2 + 7 // 2 + -7.5 // 2 + 7.5 % -2


def greet(name: str) -> str:
    return "hello, " + name


def chars(s: str) -> int:
    return len(s)


def same(a: str, b: str) -> bool:
    return a == b and not a != b


def count(words: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for w in words:
        if w in counts:
            counts[w] += 1
        else:
            counts[w] = 1
    return counts


def total(d: dict[str, int]) -> int:
    t = 0
    for k in d:
        t += d[k]
    return t


def squares(n: int) -> list[int]:
    out: list[int] = []
    for i in range(1, n + 1):
        if i == 3:
            continue
        if i > 5:
            break
        out.append(i * i)
    return out


def nested(d: dict[int, list[str]]) -> dict[bool, list[str]]:
    out: dict[bool, list[str]] = {}
    out[True] = []
    out[False] = []
    for k in d:
        for s in d[k]:
            out[k % 2 == 0].append(s)
    return out


def literals(n: int) -> dict[str, list[float]]:
    return {"a": [1.5, n], "b": []}


def growing(n: int) -> int:
    d: dict[int, int] = {}
    for i in range(n):
        d[i * 7919] = i
    s = 0
    for i in range(n):
        s += d[i * 7919]
    return s + len(d)


def missing(d: dict[str, int]) -> int:
    return d["nope"]


def show(x: float, s: str) -> int:
    print(x, 1e16, 1.5e-05, 0.1 + 0.2, -0.0, 3.0, s, True)
    return 0
"#;

fn call_types(name: &str, args: &[Value]) -> wasmtime::Result<Value> {
    let runtime = Runtime::new(limits())?;
    let program = runtime.load(TYPES)?;
    runtime.call(&program, name, args)
}

fn strs(items: &[&str]) -> Value {
    Value::List(items.iter().map(|s| Value::Str(s.to_string())).collect())
}

#[test]
fn floats() {
    let xs = Value::List(vec![Value::Float(1.0), Value::Int(2), Value::Float(4.5)]);
    assert_eq!(call_types("mean", &[xs]).unwrap(), Value::Float(2.5));
    // 7 / 2 + 3 + -4.0 + -0.5
    assert_eq!(
        call_types("halves", &[Value::Int(7)]).unwrap(),
        Value::Float(2.0)
    );
}

#[test]
fn bytes() {
    let source = "def f(d: dict[bytes, int], b: bytes) -> dict[bytes, int]:\n    d[b + b'\\xff'] = d[b] + b[-1]\n    return d\n";
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load(source).unwrap();
    let bytes = |b: &[u8]| Value::Bytes(b.into());
    let given = [
        Value::Dict(vec![(bytes(b"\0\x80"), Value::Int(1))]),
        bytes(b"\0\x80"),
    ];
    let expected = vec![
        (bytes(b"\0\x80"), Value::Int(1)),
        (bytes(b"\0\x80\xff"), Value::Int(129)),
    ];
    let found = runtime.call(&program, "f", &given).unwrap();
    assert_eq!(found, Value::Dict(expected));
}

#[test]
fn strings() {
    assert_eq!(
        call_types("greet", &[Value::Str("wörld".into())]).unwrap(),
        Value::Str("hello, wörld".into())
    );
    assert_eq!(
        call_types("chars", &[Value::Str("héllo 👋".into())]).unwrap(),
        Value::Int(7)
    );
    let same = |a: &str, b: &str| {
        call_types("same", &[Value::Str(a.into()), Value::Str(b.into())]).unwrap()
    };
    assert_eq!(same("abc", "abc"), Value::Bool(true));
    assert_eq!(same("abc", "abd"), Value::Bool(false));
}

#[test]
fn dicts() {
    let counts = call_types("count", &[strs(&["a", "b", "a", "c", "a"])]).unwrap();
    let expect = Value::Dict(vec![
        (Value::Str("a".into()), Value::Int(3)),
        (Value::Str("b".into()), Value::Int(1)),
        (Value::Str("c".into()), Value::Int(1)),
    ]);
    assert_eq!(counts, expect);
    assert_eq!(call_types("total", &[expect]).unwrap(), Value::Int(5));
    assert_eq!(
        call_types("growing", &[Value::Int(1000)]).unwrap(),
        Value::Int(499_500 + 1000)
    );
    let d = Value::Dict(vec![(Value::Str("yes".into()), Value::Int(1))]);
    assert!(call_types("missing", &[d]).is_err());
}

#[test]
fn lists_and_nesting() {
    assert_eq!(
        call_types("squares", &[Value::Int(10)]).unwrap(),
        Value::List(vec![
            Value::Int(1),
            Value::Int(4),
            Value::Int(16),
            Value::Int(25)
        ])
    );
    let d = Value::Dict(vec![
        (Value::Int(1), strs(&["one"])),
        (Value::Int(2), strs(&["two", "deux"])),
    ]);
    assert_eq!(
        call_types("nested", &[d]).unwrap(),
        Value::Dict(vec![
            (Value::Bool(true), strs(&["two", "deux"])),
            (Value::Bool(false), strs(&["one"])),
        ])
    );
    assert_eq!(
        call_types("literals", &[Value::Int(2)]).unwrap(),
        Value::Dict(vec![
            (
                Value::Str("a".into()),
                Value::List(vec![Value::Float(1.5), Value::Float(2.0)])
            ),
            (Value::Str("b".into()), Value::List(vec![])),
        ])
    );
    assert!(call_types("mean", &[strs(&["x"])]).is_err());
}

#[test]
fn prints_like_python() {
    let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = lines.clone();
    let runtime = Runtime::new(limits())
        .unwrap()
        .with_logger(move |line| sink.lock().unwrap().push(line.to_string()));
    let program = runtime.load(TYPES).unwrap();
    runtime
        .call(
            &program,
            "show",
            &[Value::Float(1e-5 / 3.0), Value::Str("ok".into())],
        )
        .unwrap();
    assert_eq!(
        *lines.lock().unwrap(),
        ["3.3333333333333337e-06 1e+16 1.5e-05 0.30000000000000004 -0.0 3.0 ok True"]
    );
}

const ERRORS: &str = r#"
def lookup(d: dict[str, int], k: str) -> int:
    try:
        return d[k]
    except KeyError:
        return -1


def nth(xs: list[int], i: int) -> int:
    try:
        x = xs[i]
    except (IndexError, KeyError):
        return -1
    else:
        x += 100
    return x


def divide(a: int, b: int) -> float:
    try:
        return a / b
    except ArithmeticError:
        return 0.0


def nested(n: int) -> int:
    total = 0
    for i in range(n):
        try:
            try:
                if i % 3 == 0:
                    raise ValueError("three")
                if i % 3 == 1:
                    raise IndexError
                total += 1
            except ValueError:
                total += 10
                continue
            except Exception:
                raise
        except IndexError:
            total += 100
            if i > 5:
                break
    return total


def check(n: int) -> int:
    if n < 0:
        raise ValueError("negative: " + "n")
    return n


def deep(n: int) -> int:
    return check(n) + 1


def catches_deep(n: int) -> int:
    try:
        return deep(n)
    except ValueError:
        return 0


def mul(a: int, b: int) -> int:
    return a * b


def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


def neg(a: int) -> int:
    return -a


def floordiv(a: int, b: int) -> int:
    return a // b


def mod(a: int, b: int) -> int:
    return a % b


def to_int(x: float) -> int:
    return int(x)


def safe_mul(a: int, b: int) -> int:
    try:
        return a * b
    except OverflowError:
        return 0
"#;

fn call_errors(name: &str, args: &[i64]) -> wasmtime::Result<Value> {
    let runtime = Runtime::new(limits())?;
    let program = runtime.load(ERRORS)?;
    let args: Vec<_> = args.iter().map(|&a| Value::Int(a)).collect();
    runtime.call(&program, name, &args)
}

fn raised(result: wasmtime::Result<Value>) -> (String, String) {
    let err = result.unwrap_err();
    let e = err
        .downcast_ref::<torva::Exception>()
        .expect("an Exception");
    (e.kind.clone(), e.message.clone())
}

#[test]
fn try_except() {
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load(ERRORS).unwrap();
    let d = Value::Dict(vec![(Value::Str("a".into()), Value::Int(1))]);
    let lookup = |k: &str| {
        runtime
            .call(&program, "lookup", &[d.clone(), Value::Str(k.into())])
            .unwrap()
    };
    assert_eq!(lookup("a"), Value::Int(1));
    assert_eq!(lookup("b"), Value::Int(-1));
    let xs = Value::List(vec![Value::Int(5), Value::Int(6)]);
    let nth = |i: i64| {
        runtime
            .call(&program, "nth", &[xs.clone(), Value::Int(i)])
            .unwrap()
    };
    assert_eq!(nth(1), Value::Int(106));
    assert_eq!(nth(-2), Value::Int(105));
    assert_eq!(nth(2), Value::Int(-1));
    assert_eq!(call_errors("divide", &[1, 0]).unwrap(), Value::Float(0.0));
    // i = 0, 3, 6 raise ValueError; 1, 4, 7 IndexError (breaking at 7); 2, 5 add 1
    assert_eq!(call_errors("nested", &[10]).unwrap(), Value::Int(332));
    assert_eq!(call_errors("catches_deep", &[-1]).unwrap(), Value::Int(0));
    assert_eq!(call_errors("catches_deep", &[4]).unwrap(), Value::Int(5));
}

#[test]
fn uncaught_errors_reach_the_host() {
    assert_eq!(
        raised(call_errors("deep", &[-1])),
        ("ValueError".into(), "negative: n".into())
    );
    assert_eq!(
        raised(call_errors("floordiv", &[1, 0])).0,
        "ZeroDivisionError"
    );
    assert_eq!(raised(call_errors("mod", &[1, 0])).0, "ZeroDivisionError");
}

#[test]
fn ints_overflow() {
    let (min, max) = (i64::MIN, i64::MAX);
    for (name, args) in [
        ("add", vec![max, 1]),
        ("add", vec![min, -1]),
        ("sub", vec![min, 1]),
        ("sub", vec![max, -1]),
        ("mul", vec![max, 2]),
        ("mul", vec![min, -1]),
        ("mul", vec![1 << 32, 1 << 31]),
        ("neg", vec![min]),
        ("floordiv", vec![min, -1]),
    ] {
        assert_eq!(
            raised(call_errors(name, &args)).0,
            "OverflowError",
            "{name}{args:?}"
        );
    }
    for (name, args, result) in [
        ("add", vec![max, -1], max - 1),
        ("sub", vec![min, -1], min + 1),
        ("mul", vec![1 << 31, 1 << 31], 1 << 62),
        ("mul", vec![-(1 << 31), 1 << 32], min),
        ("neg", vec![max], -max),
        ("mod", vec![min, -1], 0),
        ("safe_mul", vec![max, max], 0),
    ] {
        assert_eq!(
            call_errors(name, &args).unwrap(),
            Value::Int(result),
            "{name}{args:?}"
        );
    }
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load(ERRORS).unwrap();
    let to_int = |x: f64| runtime.call(&program, "to_int", &[Value::Float(x)]);
    assert_eq!(to_int(-2.9).unwrap(), Value::Int(-2));
    assert_eq!(raised(to_int(f64::NAN)).0, "ValueError");
    assert_eq!(raised(to_int(9.3e18)).0, "OverflowError");
    assert_eq!(raised(to_int(f64::NEG_INFINITY)).0, "OverflowError");
}

#[test]
fn rejects_bad_exceptions() {
    let runtime = Runtime::new(limits()).unwrap();
    for source in [
        "def f(x: int) -> int:\n    raise NotAnError\n",
        "def f(x: int) -> int:\n    raise\n",
        "def f(x: int) -> int:\n    try:\n        pass\n    except Nope:\n        pass\n    return x\n",
        "def f(x: int) -> int:\n    try:\n        pass\n    except ValueError as e:\n        pass\n    return e\n",
    ] {
        let err = runtime.load(source).err().expect(source);
        assert!(
            err.downcast_ref::<CompileError>().is_some(),
            "{source}: {err}"
        );
    }
}

#[test]
fn protocols() {
    use torva::{Protocol, Type};
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load(TYPES).unwrap();
    let words = Type::List(Box::new(Type::Str));
    let counts = Type::Dict(Box::new(Type::Str), Box::new(Type::Int));
    let good = Protocol::new()
        .function("count", [words.clone()], counts.clone())
        .function("greet", [Type::Str], Type::Str);
    program.satisfies(&good).unwrap();
    let bad = Protocol::new()
        .function("count", [words], Type::Int)
        .function("handle", [Type::Int], Type::Int);
    let err = program.satisfies(&bad).unwrap_err().0;
    assert_eq!(
        err,
        "`count` is (list[str]) -> dict[str, int], not (list[str]) -> int; \
         missing `handle(int) -> int`"
    );
}

const FINALLY: &str = r#"
def normal(n: int) -> list[int]:
    t: list[int] = []
    try:
        t.append(1)
    finally:
        t.append(2)
    t.append(3)
    return t


def returns(n: int) -> int:
    x = 0
    try:
        x = 10
        return x + n
    finally:
        x = 99


def loops(n: int) -> list[int]:
    t: list[int] = []
    for i in range(n):
        try:
            if i == 1:
                continue
            if i == 3:
                break
            t.append(i)
        finally:
            t.append(100 + i)
    return t


def errors(n: int) -> list[int]:
    t: list[int] = []
    try:
        try:
            t.append(1)
            x = 1 // n
            t.append(2)
        except ValueError:
            t.append(3)
        finally:
            t.append(4)
    except ZeroDivisionError:
        t.append(5)
    return t


def handled(n: int) -> list[int]:
    t: list[int] = []
    try:
        if n > 0:
            raise KeyError("k")
        t.append(1)
    except KeyError as e:
        t.append(2)
        if n > 1:
            return t
    else:
        t.append(3)
    finally:
        t.append(4)
    t.append(5)
    return t


def nested(n: int) -> list[int]:
    t: list[int] = []
    for i in range(n):
        try:
            try:
                if i == 2:
                    return t
                t.append(i)
            finally:
                t.append(10 + i)
        finally:
            t.append(20 + i)
    return t


def swallow(n: int) -> int:
    for i in range(3):
        try:
            raise ValueError("x")
        finally:
            if n > 0:
                break
    return n


def message(n: int) -> str:
    try:
        if n < 0:
            raise ValueError("negative")
        x = n // 0
        return "unreachable"
    except ValueError as e:
        return "value: " + str(e)
    except ZeroDivisionError as err:
        return str(err)


def reraise(n: int) -> str:
    try:
        try:
            raise IndexError("inner")
        except IndexError as e:
            raise e
    except LookupError as outer:
        return str(outer)


def reraise_in_finally(n: int) -> None:
    try:
        raise ValueError("outer")
    except ValueError:
        try:
            if n > 0:
                raise TypeError("inner")
        finally:
            try:
                pass
            finally:
                raise


def reraise_without_handler(n: int) -> None:
    try:
        if n > 0:
            raise IndexError("pending")
    finally:
        raise
"#;

#[test]
fn finally_matches_python() {
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load(FINALLY).unwrap();
    let call = |name: &str, n: i64| runtime.call(&program, name, &[Value::Int(n)]);
    let ints = |xs: &[i64]| Value::List(xs.iter().map(|&x| Value::Int(x)).collect());
    let s = |x: &str| Value::Str(x.into());
    // expected values are CPython's
    assert_eq!(call("normal", 0).unwrap(), ints(&[1, 2, 3]));
    assert_eq!(call("returns", 5).unwrap(), Value::Int(15));
    assert_eq!(call("loops", 6).unwrap(), ints(&[0, 100, 101, 2, 102, 103]));
    assert_eq!(call("errors", 0).unwrap(), ints(&[1, 4, 5]));
    assert_eq!(call("errors", 1).unwrap(), ints(&[1, 2, 4]));
    assert_eq!(call("handled", 0).unwrap(), ints(&[1, 3, 4, 5]));
    assert_eq!(call("handled", 1).unwrap(), ints(&[2, 4, 5]));
    assert_eq!(call("handled", 2).unwrap(), ints(&[2, 4]));
    assert_eq!(
        call("nested", 5).unwrap(),
        ints(&[0, 10, 20, 1, 11, 21, 12, 22])
    );
    assert_eq!(call("swallow", 1).unwrap(), Value::Int(1));
    assert_eq!(raised(call("swallow", 0)).0, "ValueError");
    assert_eq!(call("message", -1).unwrap(), s("value: negative"));
    assert_eq!(call("message", 0).unwrap(), s("division by zero"));
    assert_eq!(call("reraise", 0).unwrap(), s("inner"));
    for (name, n, kind, message) in [
        ("reraise_in_finally", 1, "TypeError", "inner"),
        ("reraise_in_finally", 0, "ValueError", "outer"),
        ("reraise_without_handler", 1, "IndexError", "pending"),
        (
            "reraise_without_handler",
            0,
            "RuntimeError",
            "No active exception to reraise",
        ),
    ] {
        assert_eq!(raised(call(name, n)), (kind.into(), message.into()));
    }
}

const DATES: &str = r#"
from datetime import datetime, timedelta
import time


def show(n: int) -> int:
    d = datetime(2024, 2, 29, 5, 6, 7, 8)
    print(d.isoformat())
    print(datetime(2024, 2, 29))
    print(d.weekday())
    print(timedelta(hours=-1))
    print(timedelta(days=2, microseconds=5))
    print(timedelta(seconds=3661))
    print(timedelta(days=-1, seconds=5))
    print(timedelta(hours=1.5))
    print(timedelta(microseconds=0.5))
    print(timedelta(microseconds=1.5))
    print(timedelta(weeks=1, minutes=-1, milliseconds=3))
    e = d + timedelta(days=n)
    print(e, e - d, d - e, -(e - d))
    td = timedelta(hours=25, microseconds=7)
    print(td.days, td.seconds, td.microseconds)
    neg = -td
    print(neg.days, neg.seconds, neg.microseconds)
    print(td.total_seconds())
    print(td * 3, 2 * td, td // 2)
    print(td // timedelta(hours=1), td / timedelta(hours=2))
    print(e.year, e.month, e.day, e.hour, e.minute, e.second, e.microsecond)
    print(d < e, d == d, td > timedelta(days=1))
    print(datetime(1, 1, 1), datetime(9999, 12, 31, 23, 59, 59, 999999))
    print(datetime(1969, 12, 31, 23, 59, 59).weekday())
    print(str(d) + " " + str(td))
    return 0


def bad(n: int) -> datetime:
    return datetime(2023, 2, 29 + n)


def far(n: int) -> datetime:
    return datetime(9999, 12, 31) + timedelta(days=n)


def stamp(n: int) -> datetime:
    return datetime.now()


def elapsed(n: int) -> bool:
    start = time.perf_counter()
    i = 0
    while i < n:
        i += 1
    return time.perf_counter() >= start and time.monotonic() > 0.0 and time.time() > 0.0


def keys(n: int) -> dict[datetime, timedelta]:
    d: dict[datetime, timedelta] = {}
    d[datetime(2000, 1, 1)] = timedelta(seconds=n)
    return d
"#;

#[test]
fn dates_match_python() {
    let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = lines.clone();
    let runtime = Runtime::new(limits())
        .unwrap()
        .with_logger(move |line| sink.lock().unwrap().push(line.to_string()));
    let program = runtime.load(DATES).unwrap();
    let call = |name: &str, n: i64| runtime.call(&program, name, &[Value::Int(n)]);
    assert_eq!(call("show", 40).unwrap(), Value::Int(0));
    // CPython's output
    assert_eq!(
        *lines.lock().unwrap(),
        [
            "2024-02-29T05:06:07.000008",
            "2024-02-29 00:00:00",
            "3",
            "-1 day, 23:00:00",
            "2 days, 0:00:00.000005",
            "1:01:01",
            "-1 day, 0:00:05",
            "1:30:00",
            "0:00:00",
            "0:00:00.000002",
            "6 days, 23:59:00.003000",
            "2024-04-09 05:06:07.000008 40 days, 0:00:00 -40 days, 0:00:00 -40 days, 0:00:00",
            "1 3600 7",
            "-2 82799 999993",
            "90000.000007",
            "3 days, 3:00:00.000021 2 days, 2:00:00.000014 12:30:00.000003",
            "25 12.500000000972221",
            "2024 4 9 5 6 7 8",
            "True True True",
            "0001-01-01 00:00:00 9999-12-31 23:59:59.999999",
            "2",
            "2024-02-29 05:06:07.000008 1 day, 1:00:00.000007",
        ]
    );
    assert_eq!(raised(call("bad", 1)).0, "ValueError");
    assert_eq!(
        call("bad", -1).unwrap(),
        Value::DateTime(1_677_542_400_000_000)
    );
    assert_eq!(
        raised(call("far", 1)),
        ("OverflowError".into(), "date value out of range".into())
    );
    assert_eq!(call("elapsed", 1000).unwrap(), Value::Bool(true));
    assert_eq!(
        call("keys", 3).unwrap(),
        Value::Dict(vec![(
            Value::DateTime(946_684_800_000_000),
            Value::TimeDelta(3_000_000)
        )])
    );
}

#[test]
fn now_is_frozen_per_call() {
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load(DATES).unwrap();
    let at = std::time::UNIX_EPOCH + Duration::from_micros(1_700_000_000_123_456);
    assert_eq!(
        runtime
            .call_at(&program, "stamp", &[Value::Int(0)], at)
            .unwrap(),
        Value::DateTime(1_700_000_000_123_456)
    );
    let max = 253_402_300_799_999_999;
    let at = std::time::UNIX_EPOCH + Duration::from_micros(max);
    assert_eq!(
        runtime
            .call_at(&program, "stamp", &[Value::Int(0)], at)
            .unwrap(),
        Value::DateTime(max as i64)
    );
    let err = runtime
        .call_at(
            &program,
            "stamp",
            &[Value::Int(0)],
            at + Duration::from_micros(1),
        )
        .unwrap_err();
    assert!(err.is::<torva::ArgumentError>());
    let before = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as i64;
    let Value::DateTime(now) = runtime.call(&program, "stamp", &[Value::Int(0)]).unwrap() else {
        panic!("not a datetime");
    };
    assert!(now >= before);
    assert!(runtime.call(&program, "keys", &[Value::Int(0)]).is_ok());
    assert!(
        runtime
            .call_at(
                &program,
                "stamp",
                &[Value::Int(0)],
                std::time::UNIX_EPOCH - Duration::from_secs(1)
            )
            .is_err()
    );
}

const RECORDS: &str = r#"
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
"#;

#[test]
fn records() {
    use std::sync::Arc;
    use torva::{Protocol, Record, Type};
    let line = Arc::new(
        Record::new("Line")
            .field("text", Type::Str)
            .field("count", Type::Int),
    );
    let request = Arc::new(
        Record::new("Request")
            .field("path", Type::Str)
            .field("tags", Type::List(Box::new(Type::Str)))
            .field("retries", Type::Int),
    );
    let response = Arc::new(
        Record::new("Response")
            .field("status", Type::Int)
            .field(
                "headers",
                Type::Dict(Box::new(Type::Str), Box::new(Type::Str)),
            )
            .field(
                "lines",
                Type::List(Box::new(Type::Record(line.name.clone()))),
            ),
    );
    let point = Arc::new(
        Record::new("Point")
            .field("x", Type::Float)
            .field("y", Type::Float),
    );
    let records = [line.clone(), request.clone(), response.clone(), point];
    let runtime = Runtime::new(limits()).unwrap();
    let host = |records: &[Arc<Record>]| records.iter().cloned().fold(Host::new(), Host::record);
    let program = runtime.load_with(RECORDS, &host(&records)).unwrap();
    let s = |x: &str| Value::Str(x.into());
    let req = Value::Record(
        "Request".into(),
        vec![
            s("/missing"),
            Value::List(vec![s("ab"), s("cde")]),
            Value::Int(2),
        ],
    );
    // CPython gives Response(status=406, headers={'path': '/missing'},
    // lines=[Line(text='ab', count=2), Line(text='cde', count=3)]) and 5
    let resp = Value::Record(
        "Response".into(),
        vec![
            Value::Int(406),
            Value::Dict(vec![(s("path"), s("/missing"))]),
            Value::List(vec![
                Value::Record("Line".into(), vec![s("ab"), Value::Int(2)]),
                Value::Record("Line".into(), vec![s("cde"), Value::Int(3)]),
            ]),
        ],
    );
    assert_eq!(runtime.call(&program, "handle", &[req]).unwrap(), resp);
    assert_eq!(
        runtime.call(&program, "total", &[resp]).unwrap(),
        Value::Int(5)
    );
    assert_eq!(
        runtime
            .call(
                &program,
                "scale",
                &[
                    Value::Record("Point".into(), vec![Value::Float(1.5), Value::Int(2)]),
                    Value::Int(2)
                ]
            )
            .unwrap(),
        Value::Record("Point".into(), vec![Value::Float(3.0), Value::Float(4.0)])
    );
    assert!(
        runtime
            .call(&program, "total", &[Value::Record("Line".into(), vec![])])
            .unwrap_err()
            .is::<torva::ArgumentError>()
    );

    let reloaded = runtime.load_wat(&program.to_wat().unwrap()).unwrap();
    assert_eq!(reloaded.records(), &records);
    let protocol = Protocol::new().function(
        "handle",
        [Type::Record(request.name.clone())],
        Type::Record(response.name.clone()),
    );
    assert!(reloaded.satisfies(&protocol).is_ok());

    for (source, records) in [
        ("def f(r: Request) -> int:\n    return 0\n", &records[..0]),
        (
            "def f(l: Line) -> int:\n    return l.missing\n",
            &records[..1],
        ),
        (
            "def f(l: Line) -> Line:\n    return Line(text='a')\n",
            &records[..1],
        ),
        (
            "def f(l: Line) -> Line:\n    l.count = 'a'\n    return l\n",
            &records[..1],
        ),
        ("def Line(n: int) -> int:\n    return n\n", &records[..1]),
        ("def f(n: int) -> int:\n    return n\n", &records[2..3]),
    ] {
        assert!(
            runtime.load_with(source, &host(records)).is_err(),
            "{source} loaded"
        );
    }
}

#[test]
fn record_defaults() {
    use std::sync::Arc;
    use torva::{Record, Type};
    let list = |t| Type::List(Box::new(t));
    let dict = |k, v| Type::Dict(Box::new(k), Box::new(v));
    let s = |x: &str| Value::Str(x.into());
    let point = Arc::new(Record::new("Point").field("x", Type::Int).field_or(
        "y",
        Type::Float,
        Value::Int(2),
    ));
    let origin = Value::Record("Point".into(), vec![Value::Int(0), Value::Float(0.5)]);
    let defaults = [
        ("ok", Type::Bool, Value::Bool(true)),
        ("name", Type::Str, s("a\"\\\n\u{e9}")),
        ("at", Type::DateTime, Value::DateTime(-5)),
        ("tags", list(Type::Str), strs(&["x", "y"])),
        (
            "counts",
            dict(Type::Str, list(Type::Int)),
            Value::Dict(vec![(s("k"), Value::List(vec![Value::Int(7)]))]),
        ),
        (
            "flags",
            dict(Type::Bool, Type::Bool),
            Value::Dict(vec![(Value::Bool(true), Value::Bool(false))]),
        ),
        ("point", Type::Record(point.name.clone()), origin),
    ];
    let all = defaults
        .iter()
        .fold(Record::new("All"), |r, (name, ty, value)| {
            r.field_or(name, ty.clone(), value.clone())
        });
    let records = [point, Arc::new(all)];
    let runtime = Runtime::new(limits()).unwrap();
    let source = "
def point() -> Point:
    return Point(1)


def all() -> All:
    return All()


def fresh() -> list[All]:
    out: list[All] = []
    for i in range(2):
        a = All(name='n')
        a.tags.append('z')
        a.counts['k'].append(i)
        a.point.x += 1
        out.append(a)
    return out
";
    let host = records.iter().cloned().fold(Host::new(), Host::record);
    let program = runtime.load_with(source, &host).unwrap();
    let program = runtime.load_wasm(program.to_wasm()).unwrap();
    assert_eq!(program.records(), &records);
    assert_eq!(
        runtime.call(&program, "point", &[]).unwrap(),
        Value::Record("Point".into(), vec![Value::Int(1), Value::Float(2.0)])
    );
    let values: Vec<_> = defaults.iter().map(|(_, _, v)| v.clone()).collect();
    assert_eq!(
        runtime.call(&program, "all", &[]).unwrap(),
        Value::Record("All".into(), values.clone())
    );
    let expected = (0..2).map(|i| {
        let mut values = values.clone();
        values[1] = s("n");
        values[3] = strs(&["x", "y", "z"]);
        values[4] = Value::Dict(vec![(
            s("k"),
            Value::List(vec![Value::Int(7), Value::Int(i)]),
        )]);
        values[6] = Value::Record("Point".into(), vec![Value::Int(1), Value::Float(0.5)]);
        Value::Record("All".into(), values)
    });
    assert_eq!(
        runtime.call(&program, "fresh", &[]).unwrap(),
        Value::List(expected.collect())
    );

    let wrong = Record::new("Wrong").field_or("n", Type::Int, s("1"));
    assert!(runtime.load_with("", &Host::new().record(wrong)).is_err());
}

#[test]
fn optionals() {
    use torva::Type;
    let runtime = Runtime::new(limits()).unwrap();
    let source = "def f(xs: list[int | None]) -> int | None:
    for x in xs:
        if x is not None:
            return x


def g() -> None:
    pass
";
    let program = runtime.load(source).unwrap();
    let f = |xs: &[Value]| runtime.call(&program, "f", &[Value::List(xs.to_vec())]);
    assert_eq!(f(&[Value::None, Value::Int(0)]).unwrap(), Value::Int(0));
    assert_eq!(f(&[Value::None]).unwrap(), Value::None);
    assert!(f(&[Value::Bool(true)]).is_err());
    assert_eq!(runtime.call(&program, "g", &[]).unwrap(), Value::None);

    let optional = |t| Type::Optional(Box::new(t));
    let nested = torva::Record::new("R").field("x", optional(optional(Type::Int)));
    assert!(runtime.load_with("", &Host::new().record(nested)).is_err());
}

#[test]
fn float_text_breaks_ties_like_python() {
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime
        .load("def f(x: float) -> str:\n    return str(x)\n")
        .unwrap();
    for (x, text) in [
        (f64::from_bits(0x431999def3797079), "1801514316094494.2"),
        (-5385089302092850.0 / 8.0, "-673136162761606.2"),
        (9007199254740992.0, "9007199254740992.0"),
        (5e-324, "5e-324"),
        (1200.0, "1200.0"),
        (0.0001, "0.0001"),
        (-0.0, "-0.0"),
    ] {
        assert_eq!(
            runtime.call(&program, "f", &[Value::Float(x)]).unwrap(),
            Value::Str(text.into())
        );
    }
}

#[test]
fn deep_and_cyclic_values_fail_safely() {
    let source = "
from dataclasses import dataclass


@dataclass
class Node:
    next: Node | None = None
    kids: list[Node] | None = None


def chain(n: int) -> Node:
    head = Node()
    for i in range(n):
        head = Node(head)
    return head


def cycle() -> Node:
    a = Node()
    a.next = Node(a)
    return a


def text(n: int) -> int:
    return len(repr(chain(n)))


def same(n: int) -> bool:
    return chain(n) == chain(n)


def equal_cycles() -> bool:
    return cycle() == cycle()


def depth(node: Node | None) -> int:
    n = 0
    while node is not None:
        n += 1
        node = node.next
    return n


def wide(n: int) -> Node:
    node = Node()
    for i in range(n):
        node = Node(node, [node])
    return node


def width(n: int) -> int:
    return len(str(wide(n)))
";
    // as small as the stacks hosts' worker threads tend to have
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || {
            let runtime = Runtime::new(limits()).unwrap();
            let program = runtime.load(source).unwrap();
            let call = |name: &str, args: &[Value]| runtime.call(&program, name, args);
            let deep = call("chain", &[Value::Int(299)]).unwrap();
            assert_eq!(call("depth", &[deep]).unwrap(), Value::Int(300));
            assert!(call("text", &[Value::Int(299)]).is_ok());
            assert_eq!(
                call("same", &[Value::Int(1000)]).unwrap(),
                Value::Bool(true)
            );
            for (name, args) in [
                ("chain", &[Value::Int(300)][..]),
                ("chain", &[Value::Int(100_000)]),
                ("text", &[Value::Int(100_000)]),
                ("cycle", &[]),
                ("equal_cycles", &[]),
                ("wide", &[Value::Int(60)]),
                ("width", &[Value::Int(60)]),
            ] {
                assert!(call(name, args).is_err(), "{name}");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn compile_error_spans() {
    use torva::Span;
    let runtime = Runtime::new(limits()).unwrap();
    let span = |source: &str, host: &Host| {
        let err = runtime.load_with(source, host).err().unwrap();
        err.downcast_ref::<CompileError>().unwrap().span
    };
    assert_eq!(
        span("def f() -> str:\r\n    return 'é' + x\n", &Host::new()),
        Some(Span {
            line: 2,
            column: 18,
            end_line: 2,
            end_column: 19
        })
    );
    let host = Host::new().record(torva::Record::new("int"));
    assert_eq!(span("", &host), None);
}

#[test]
fn host_functions_with_unions() {
    use torva::{Function, Type};
    let runtime = Runtime::new(limits()).unwrap();
    let show = Function::new("show", Type::Str, |args| {
        Ok(Value::Str(format!("{:?}", args[0])))
    })
    .param("x", Type::Int)
    .or(Type::Str);
    let host = Host::new().function(show);
    let source = "def f() -> str:\n    return show(1) + show('a') + show(x=2)\n";
    let program = runtime.load_with(source, &host).unwrap();
    let again = runtime.load_wasm_with(program.to_wasm(), &host).unwrap();
    for p in [&program, &again] {
        let result = runtime.call(p, "f", &[]).unwrap();
        assert_eq!(result, Value::Str("Int(1)Str(\"a\")Int(2)".into()));
    }
}

#[test]
fn reloading_checks_host_record_layout() {
    use torva::{Function, ProtocolError, Record, Type};

    let runtime = Runtime::new(limits()).unwrap();
    let display = Function::new("display", Type::Str, |args| match &args[..] {
        [Value::Record(_, fields)] => Ok(fields[0].clone()),
        _ => unreachable!("display takes a Person"),
    })
    .param("person", Type::Record("Person".into()));
    let host = |record: Record| Host::new().record(record).function(display.clone());
    let person = || Record::new("Person").field("first", Type::Str);
    let source = "def f() -> str:\n    return display(Person('Ada', 'Lovelace'))\n";
    let program = runtime
        .load_with(source, &host(person().field("last", Type::Str)))
        .unwrap();
    let wasm = program.to_wasm();
    let wat = program.to_wat().unwrap();

    let matching = host(person().field_or("last", Type::Str, Value::Str("".into())));
    for loaded in [
        runtime.load_wasm_with(wasm, &matching).unwrap(),
        runtime.load_wat_with(&wat, &matching).unwrap(),
    ] {
        assert_eq!(
            runtime.call(&loaded, "f", &[]).unwrap(),
            Value::Str("Ada".into())
        );
    }

    for record in [
        Record::new("Person")
            .field("last", Type::Str)
            .field("first", Type::Str),
        person().field("last", Type::Int),
        person().field("surname", Type::Str),
    ] {
        let incompatible = host(record);
        for loaded in [
            runtime.load_wasm_with(wasm, &incompatible),
            runtime.load_wat_with(&wat, &incompatible),
        ] {
            let error = loaded.err().expect("reject incompatible host record");
            assert!(error.is::<ProtocolError>());
            assert!(
                error.to_string().contains("`Person` doesn't match"),
                "{error}"
            );
        }
    }
}

#[test]
fn analysis() {
    let source = "def f(x: int) -> str:\n    y = [x].\n    return str(x)\n";
    let found = torva::analyze(source, &Host::new()).unwrap();
    let at = |line, column| {
        let spans = found.expressions.iter();
        let here = spans.filter(move |e| (e.span.line, e.span.column) == (line, column));
        here.map(|e| e.ty.as_str()).collect::<Vec<_>>()
    };
    assert_eq!(at(1, 5), ["(x: int) -> str"]);
    assert_eq!(at(2, 9), ["list[int]"]);
    assert_eq!(at(2, 10), ["int"]);
    assert_eq!(at(3, 12), ["str"]);
}

#[test]
fn analysis_of_a_component() {
    use std::sync::Arc;
    let wit = "package a:b;
        interface text { tidied: func(text: string) -> string; }
        world w { import text; export run: func(name: string) -> string; }";
    let given = torva::Component {
        resolve: Some(Arc::new(|module, _| {
            Ok((module == "tools").then(|| "text".into()))
        })),
        ..Default::default()
    };
    let source = "from tools import Text\ndef run(name: str) -> str:\n    Text.\n    return Text.tidied(name)\n";
    let found = torva::analyze_component(source, wit, &given).unwrap();
    let signature = "(text: str) -> str".to_string();
    assert_eq!(found.classes[0].name, "Text");
    let functions = [("tidied".to_string(), signature.clone())];
    assert_eq!(found.classes[0].static_methods, functions);
    assert!(found.expressions.iter().any(|e| e.ty == signature));
    let wrong = torva::analyze_component(source, "world", &given).unwrap_err();
    assert!(!wrong.is::<torva::CompileError>());
}

#[test]
fn host_methods() {
    use torva::{Function, Record, Type};
    let runtime = Runtime::new(limits()).unwrap();
    let user = || Record::new("User").field("name", Type::Str);
    let greet = || {
        Function::new("greet", Type::Str, |args| match &args[..] {
            [Value::Record(_, fields), Value::Int(n)] => {
                Ok(Value::Str(format!("{:?} {n}", fields[0])))
            }
            _ => unreachable!("arguments have their types"),
        })
        .param_or("n", Type::Int, Value::Int(2))
    };
    let host = Host::new().record(user()).method("User", greet());
    let source = "def f() -> str:\n    return User('a').greet() + User('b').greet(n=3)\n";
    let program = runtime.load_with(source, &host).unwrap();
    let again = runtime.load_wasm_with(program.to_wasm(), &host).unwrap();
    for p in [&program, &again] {
        let result = runtime.call(p, "f", &[]).unwrap();
        assert_eq!(result, Value::Str("Str(\"a\") 2Str(\"b\") 3".into()));
    }
    // methods that decide their result's type by a t-string
    let find = Function::by_template(
        "find",
        |shape| match shape.holes[0].ty {
            Type::Int => Ok(Type::Int),
            _ => Err("not an int".into()),
        },
        |args| match &args[1] {
            Value::Template(t) => Ok(t.interpolations[0].value.clone()),
            _ => unreachable!("arguments have their types"),
        },
    )
    .param("sql", Type::Template);
    let host = Host::new().record(user()).method("User", find);
    let source =
        "def f(n: int) -> int:\n    return User('a').find(t'{n}') + User('a').find(sql=t'{1}')\n";
    let program = runtime.load_with(source, &host).unwrap();
    let again = runtime.load_wasm_with(program.to_wasm(), &host).unwrap();
    for p in [&program, &again] {
        assert_eq!(
            runtime.call(p, "f", &[Value::Int(4)]).unwrap(),
            Value::Int(5)
        );
    }
    for (host, error) in [
        (Host::new().method("User", greet()), "unknown class"),
        (
            Host::new()
                .record(user().field("greet", Type::Int))
                .method("User", greet()),
            "both a field and a method",
        ),
        (
            Host::new()
                .record(user())
                .function(Function::new("User.f", Type::None, |_| Ok(Value::None))),
            "needs a `User` as its first parameter",
        ),
        (
            Host::new()
                .record(user())
                .method("User", greet())
                .method("User", greet()),
            "twice",
        ),
    ] {
        let e = runtime.load_with("", &host).err().unwrap().to_string();
        assert!(e.contains(error), "{e}");
    }
}

#[test]
fn host_functions() {
    use torva::{ArgumentError, Exception, Function, ProtocolError, Type};
    let runtime = Runtime::new(Limits {
        timeout: Duration::from_millis(300),
        ..limits()
    })
    .unwrap();
    let fail = |kind: &str| Exception {
        kind: kind.into(),
        message: "no".into(),
    };
    let half = Function::new("half", Type::Float, move |args| match args[..] {
        [Value::Int(0), _] => Err(fail("ValueError").into()),
        [Value::Int(1), _] => Err(fail("Unknown").into()),
        [Value::Int(2), _] => Ok(Value::Str("x".into())),
        [Value::Int(n), Value::Float(by)] => Ok(Value::Float(n as f64 / by)),
        _ => unreachable!("arguments have their types"),
    })
    .param("n", Type::Int)
    .param_or("by", Type::Float, Value::Int(2));
    let join = Function::new("join", Type::Str, |args| {
        let [Value::Template(t)] = &args[..] else {
            unreachable!("arguments have their types");
        };
        let mut out = t.strings[0].clone();
        for (i, after) in t.interpolations.iter().zip(&t.strings[1..]) {
            let Value::Int(n) = i.value else {
                unreachable!("only ints are given");
            };
            out += &format!(
                "[{} {n} {:?} {}]",
                i.expression, i.conversion, i.format_spec
            );
            out += after;
        }
        Ok(Value::Str(out))
    })
    .param("template", Type::Template);
    let slow = Function::new("slow", Type::None, |_| {
        std::thread::sleep(Duration::from_millis(100));
        Ok(Value::None)
    });
    let host = Host::new().function(half).function(join).function(slow);
    let source = "
def f(n: int) -> float:
    return half(n) + half(by=4, n=n)


def caught(n: int) -> str:
    try:
        half(n)
    except ValueError as e:
        return str(e)
    return ''


def text(n: int) -> str:
    return join(t'a{n + 1!r:>3}b{n}')


def wait() -> None:
    while True:
        slow()
";
    let program = runtime.load_with(source, &host).unwrap();
    let again = runtime.load_wasm_with(program.to_wasm(), &host).unwrap();
    for p in [&program, &again] {
        let call = |name: &str, n| runtime.call(p, name, &[Value::Int(n)]);
        assert_eq!(call("f", 8).unwrap(), Value::Float(6.0));
        assert_eq!(call("caught", 0).unwrap(), Value::Str("no".into()));
        assert_eq!(
            call("text", 1).unwrap(),
            Value::Str("a[n + 1 2 Some('r') >3]b[n 1 None ]".into())
        );
        for (name, n, kind) in [("f", 0, "ValueError"), ("caught", 1, "Unknown")] {
            let err = call(name, n).unwrap_err();
            assert_eq!(err.downcast_ref::<Exception>().unwrap().kind, kind);
        }
        assert!(call("caught", 2).unwrap_err().is::<ArgumentError>());
        assert!(runtime.call(p, "wait", &[]).is_err());
    }
    let err = runtime.load_wasm(program.to_wasm()).err().unwrap();
    assert!(err.is::<ProtocolError>());
}

#[test]
fn result_depends_on_template() {
    use torva::{Function, ProtocolError, Shape, Type};
    let runtime = Runtime::new(limits()).unwrap();
    let host = |known: &'static str| {
        let resolve = move |t: &Shape| match (t.strings[0].as_str(), &t.holes[..]) {
            ("int ", [hole]) if known == "int" && hole.ty == Type::Int => Ok(Type::Int),
            ("str", []) => Ok(Type::Str),
            _ => Err("no such query".into()),
        };
        let run = |args: Vec<Value>| match &args[..] {
            [Value::Template(t)] if t.strings[0] == "str" => Ok(Value::Str("s".into())),
            [Value::Template(t)] => Ok(t.interpolations[0].value.clone()),
            _ => unreachable!("arguments have their types"),
        };
        let query = Function::by_template("query", resolve, run).param("sql", Type::Template);
        Host::new().function(query)
    };
    let source = "def f(n: int) -> str:\n    return query(t'str') + str(query(t'int {n}') + 1)\n";
    let program = runtime.load_with(source, &host("int")).unwrap();
    let again = runtime.load_wasm_with(program.to_wasm(), &host("int"));
    for p in [&program, &again.unwrap()] {
        let result = runtime.call(p, "f", &[Value::Int(2)]).unwrap();
        assert_eq!(result, Value::Str("s3".into()));
    }
    let err = runtime.load_with(source, &host("")).err().unwrap();
    let err = err.downcast_ref::<torva::CompileError>().unwrap();
    assert_eq!(err.message, "in `f`: no such query");
    let err = runtime.load_wasm_with(program.to_wasm(), &host(""));
    assert!(err.err().unwrap().is::<ProtocolError>());
}

#[test]
fn decimals_and_dates() {
    let runtime = Runtime::new(limits()).unwrap();
    let source = "
from datetime import date, timedelta
from decimal import Decimal


def half(d: Decimal) -> Decimal:
    return d / 2


def next(d: date) -> date:
    return d + timedelta(days=1)
";
    let program = runtime.load(source).unwrap();
    let again = runtime.load_wasm(program.to_wasm()).unwrap();
    let decimal = |text: &str| Value::Decimal(text.parse().unwrap());
    for p in [&program, &again] {
        let call = |name: &str, value| runtime.call(p, name, &[value]);
        assert_eq!(call("half", decimal("2.50")).unwrap(), decimal("1.25"));
        assert_eq!(call("half", decimal("-0.10")).unwrap(), decimal("-0.05"));
        assert_eq!(call("next", Value::Date(-1)).unwrap(), Value::Date(0));
        assert!(call("next", Value::Date(i64::MAX)).is_err());
        assert_eq!(
            raised(call("next", Value::Date(2_932_896))).0,
            "OverflowError"
        );
        assert!(call("half", Value::Int(1)).is_err());
    }
    assert!("NaN".parse::<torva::Decimal>().is_err());
    assert_ne!(decimal("1.0"), decimal("1.00"));
}

#[test]
fn tags() {
    use torva::{Function, Record, Tag, Type};
    let runtime = Runtime::new(limits()).unwrap();
    let user = || Type::Record("User".into());
    let echo = Function::new("echo", user(), |mut args| match args.remove(0) {
        Value::Tagged(tag, user) if tag.get() == Some(&7) => Ok(*user),
        other => panic!("{other:?} has no tag"),
    });
    let host = Host::new()
        .record(Record::new("User").field("name", Type::Str))
        .function(echo.param("user", user()));
    let source = "def f(users: list[User]) -> list[User]:
    users[0].name += '!'
    return [users[1], users[0], User('c'), echo(users[0])]
";
    let program = runtime.load_with(source, &host).unwrap();
    let record = |name: &str| Value::Record("User".into(), vec![Value::Str(name.into())]);
    let tagged = |tag: &Tag, name| Value::Tagged(tag.clone(), Box::new(record(name)));
    let (a, b) = (Tag::new(7), Tag::new(7));
    assert_ne!(a, b);
    let users = Value::List(vec![tagged(&a, "x"), tagged(&b, "x")]);
    assert_eq!(
        runtime.call(&program, "f", &[users]).unwrap(),
        Value::List(vec![
            tagged(&b, "x"),
            tagged(&a, "x!"),
            record("c"),
            record("x!")
        ])
    );
}

#[test]
fn deep_source_is_a_compile_error() {
    let runtime = Runtime::new(limits()).unwrap();
    let returns = |e: String| format!("def f(x: int) -> int:\n    return {e}\n");
    let wrapped = |a: &str, b: &str, n: usize| format!("{}x{}", a.repeat(n), b.repeat(n));
    let indented = |n: usize| {
        let ifs: String = (1..=n)
            .map(|i| format!("{}if x == 1:\n", " ".repeat(i)))
            .collect();
        format!(
            "def f(x: int) -> int:\n{ifs}{}x = 2\n return x\n",
            " ".repeat(n + 1)
        )
    };
    type Program<'a> = &'a dyn Fn(usize) -> String;
    let shapes: [(&str, usize, Program); 11] = [
        ("parentheses", 199, &|n| returns(wrapped("(", ")", n))),
        ("calls", 99, &|n| returns(wrapped("int(", ")", n))),
        ("negation", 199, &|n| returns(wrapped("-", "", n))),
        ("sums", 199, &|n| returns(wrapped("x + ", "", n))),
        ("indentation", 98, &indented),
        ("lists", 0, &|n| returns(wrapped("[", "]", n))),
        ("fields", 0, &|n| returns(wrapped("", ".y", n))),
        ("powers", 0, &|n| returns(wrapped("x ** ", "", n))),
        ("branches", 0, &|n| {
            returns(wrapped("x if x and x else ", "", n))
        }),
        ("lambdas", 0, &|n| returns(wrapped("lambda a, b: ", "", n))),
        ("unclosed f-strings", 0, &|n| returns(wrapped("f'{", "", n))),
    ];
    for (name, most, program) in shapes {
        if most > 0 {
            let loaded = runtime.load(&program(most));
            let loaded = loaded.unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert!(runtime.call(&loaded, "f", &[Value::Int(1)]).is_ok());
        }
        for n in [201, 50_000] {
            // each line is indented further, so this is big already
            let source = program(if name == "indentation" {
                n.min(2000)
            } else {
                n
            });
            let error = runtime.load(&source).err().expect(name);
            let error = error.downcast::<CompileError>().unwrap();
            let deep = error.message.contains("levels");
            assert!(deep && error.span.is_some(), "{name}: {error}");
            assert!(torva::analyze(&source, &Host::default()).is_ok());
        }
    }
}

#[test]
fn long_source_is_not_deep() {
    let runtime = Runtime::new(limits()).unwrap();
    let many = |part: &str, by: &str| vec![part; 1000].join(by);
    for body in [
        format!("x = [{}]", many("-1 + 2", ", ")),
        format!("x = [{}]", many("1", ",\n  ")),
        format!("x = {}", vec!["y is not None"; 60].join(" and ")),
        format!("x = f'{}'", "{y}".repeat(190)),
        format!("x = t'{}'", "{y} ".repeat(190)),
        many("x = (y + 1) * 2", "\n    "),
        many("if y == 1:\n        y = 2", "\n    "),
    ] {
        let source = format!("def f(y: int) -> None:\n    {body}\n");
        runtime.load(&source).unwrap();
    }
    // a bracket still to be closed takes in the lines after it, so nothing is
    // found if there are many, but that's no error
    let rest = many("y = y + 1\n    if y == 1:\n        pass", "\n    ");
    let source = format!("def f(y: int) -> None:\n    print(\n    {rest}\n");
    let analysis = torva::analyze(&source, &Host::default()).unwrap();
    assert!(analysis.expressions.is_empty());
    let closed = source.replace("print(", "print()");
    assert!(torva::analyze(&closed, &Host::default()).is_ok());

    let literal: String = (0..120)
        .map(|n| format!("{}text\n", " ".repeat(n)))
        .collect();
    let comments: String = (0..120)
        .map(|n| format!("{}# comment\n", " ".repeat(n)))
        .collect();
    let source = format!("{comments}def f() -> str:\n    return \"\"\"{literal}\"\"\"\n");
    let program = runtime.load(&source).unwrap();
    assert_eq!(
        runtime.call(&program, "f", &[]).unwrap(),
        Value::Str(literal)
    );
}

#[test]
fn types_nested_by_statements_are_bounded() {
    let runtime = Runtime::new(limits()).unwrap();
    let nest = |n: usize| {
        let lines: String = (0..n)
            .map(|i| format!("    x{} = [x{i}]\n", i + 1))
            .collect();
        format!("def f() -> None:\n    x0 = 1\n{lines}")
    };
    runtime.load(&nest(199)).unwrap();
    let error = runtime.load(&nest(5000)).err().unwrap();
    assert!(error.to_string().contains("a type nests over 200"));
}

/// The code for each of these grows with the square of the source's length, so
/// it took gigabytes to compile.
#[test]
fn code_size_is_limited() {
    let runtime = Runtime::new(limits()).unwrap();
    let refused = |source: &str| {
        let err = runtime.load(source).err().unwrap();
        let err = err.downcast_ref::<CompileError>().unwrap();
        (err.message.clone(), err.span.unwrap().line)
    };
    let too_long = |what: &str, name: &str| {
        let most = if what == "function" { 250_000 } else { 500_000 };
        format!(
            "in `{name}`: the {what} is too long, as it takes over {most} WebAssembly instructions"
        )
    };
    let fields: String = (0..1000)
        .map(|i| format!("    a{i}: int = {i}\n"))
        .collect();
    let class = format!("from dataclasses import dataclass\n@dataclass\nclass C:\n{fields}");

    // in statements, and in one expression
    let calls = "    C()\n".repeat(1000);
    let (message, line) = refused(&format!("{class}def f() -> None:\n{calls}"));
    assert_eq!(message, too_long("function", "f"));
    assert!((1005..2004).contains(&line));
    let list = "C(), ".repeat(1000);
    let (message, line) = refused(&format!("{class}def f() -> None:\n    xs = [{list}]\n"));
    assert_eq!((message, line), (too_long("function", "f"), 1005));

    // several functions, each short enough
    let calls = "    C()\n".repeat(50);
    let short: String = (0..20)
        .map(|i| format!("def f{i}() -> None:\n{calls}"))
        .collect();
    let (message, line) = refused(&format!("{class}{short}"));
    assert!(
        message
            .ends_with("the program is too long, as it takes over 500000 WebAssembly instructions")
    );
    assert!(line > 1004);

    // what saving the variables before each loop adds
    let variables = |n| -> String { (0..n).map(|i| format!("    x{i} = [a]\n")).collect() };
    let uses = |n| -> String { (0..n).map(|i| format!("    a += len(x{i})\n")).collect() };
    let saves = |name: &str, n: usize| {
        let loops = "    for q in x0:\n        y = [q]\n".repeat(n);
        let (variables, uses) = (variables(n), uses(n));
        format!("def {name}(a: int) -> int:\n{variables}{loops}{uses}    return a\n")
    };
    assert_eq!(refused(&saves("f", 1000)), (too_long("function", "f"), 1));
    let several: String = (0..10).map(|i| saves(&format!("f{i}"), 200)).collect();
    let (message, _) = refused(&several);
    assert!(
        message
            .ends_with("the program is too long, as it takes over 500000 WebAssembly instructions")
    );

    let program = runtime.load(&saves("f", 200)).unwrap();
    let result = runtime.call(&program, "f", &[Value::Int(1)]).unwrap();
    assert_eq!(result, Value::Int(201));
}

/// Each of these took time that grew with the square of its length or worse,
/// so minutes or longer.
#[test]
fn long_programs_compile_in_time() {
    let runtime = Runtime::new(limits()).unwrap();
    let optional = |i: usize| {
        format!("    o{i}: int | None = 1\n    if x == 1 and o{i} is not None:\n        x = o{i}\n")
    };
    let nested_finally: String = (1..40)
        .map(|i| {
            let pad = " ".repeat(i + 3);
            format!("{pad}try:\n{pad} x += 1\n{pad}finally:\n")
        })
        .collect();
    for (body, expected) in [
        ("    x += 1\n".repeat(5000), 5001),
        ((0..1000).map(optional).collect(), 1),
        (format!("{nested_finally}{}x += 1\n", " ".repeat(43)), 41),
        (
            format!("    s = f'{}'\n    x = len(s)\n", "{x}".repeat(190)),
            190,
        ),
        (
            format!(
                "    xs = {}{}\n    x = len(xs)\n",
                "[".repeat(60),
                "x".to_string() + &"]".repeat(60)
            ),
            1,
        ),
        (
            format!(
                "    if {}True{}:\n        x = 2\n",
                "(".repeat(60),
                " in {True: 1})".repeat(60)
            ),
            2,
        ),
    ] {
        let source = format!("def f(x: int) -> int:\n{body}    return x\n");
        let start = std::time::Instant::now();
        let program = runtime.load(&source).unwrap();
        assert!(start.elapsed().as_secs() < 30);
        let result = runtime.call(&program, "f", &[Value::Int(1)]).unwrap();
        assert_eq!(result, Value::Int(expected));
    }
}

#[test]
fn unoptimized_programs_time_out() {
    let limits = Limits {
        timeout: Duration::from_millis(50),
        ..limits()
    };
    let long = "    x += 1\n".repeat(3000);
    let source = format!("def f(x: int) -> int:\n{long}    while True:\n        x = 1\n");
    let runtime = Runtime::new(limits).unwrap();
    let program = runtime.load(&source).unwrap();
    let error = runtime.call(&program, "f", &[Value::Int(1)]).unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::Interrupt));
}

#[test]
fn cpu_timeout() {
    use std::time::Instant;
    use torva::{Function, Type};
    let runtime = |timeout, cpu_timeout| {
        Runtime::new(Limits {
            timeout: Duration::from_millis(timeout),
            cpu_timeout: Some(Duration::from_millis(cpu_timeout)),
            ..limits()
        })
        .unwrap()
    };
    let wait = Function::new("wait", Type::None, |_| {
        std::thread::sleep(Duration::from_millis(400));
        Ok(Value::None)
    });
    let host = Host::new().function(wait);
    let source = "def spin() -> None:
    while True:
        pass


def waits() -> int:
    wait()
    n = 0
    for i in range(100000):
        n += i % 7
    return n


def wait_then_spin() -> None:
    wait()
    spin()
";
    let call = |runtime: &Runtime, name| {
        let program = runtime.load_with(source, &host).unwrap();
        let start = Instant::now();
        let result = runtime.call(&program, name, &[]).map_err(|e| {
            let trap = e.downcast_ref::<wasmtime::Trap>();
            assert_eq!(trap, Some(&wasmtime::Trap::Interrupt));
        });
        (result.is_ok(), start.elapsed().as_millis())
    };
    // waiting doesn't count, and running after it does
    let cpu = runtime(60_000, 200);
    assert!(call(&cpu, "waits").0);
    for (name, least) in [("spin", 200), ("wait_then_spin", 600)] {
        let (ok, took) = call(&cpu, name);
        assert!(
            !ok && took >= least && took < 30_000,
            "{name} took {took} ms"
        );
    }
    // waiting does count towards the other
    let both = runtime(300, 10_000);
    for name in ["spin", "wait_then_spin"] {
        let (ok, took) = call(&both, name);
        assert!(!ok && took < 5_000, "{name} took {took} ms");
    }
}

/// Runs a future on one thread, which a suspended call mustn't block.
fn block_on<T>(future: impl Future<Output = T>) -> T {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    runtime.block_on(future)
}

/// A host whose `fetch` takes 100 milliseconds, and fails if it's given 0.
fn waiting_host() -> Host {
    use torva::{Exception, Function, Type};
    let fetch = Function::new_async("fetch", Type::Int, |args| async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        match args[..] {
            [Value::Int(0)] => Err(Exception {
                kind: "ValueError".into(),
                message: "no".into(),
            }
            .into()),
            [Value::Int(n)] => Ok(Value::Int(n * 10)),
            _ => unreachable!("arguments have their types"),
        }
    })
    .param("n", Type::Int);
    let double = Function::new("double", Type::Str, |args| match &args[..] {
        [Value::Str(s)] => Ok(Value::Str(s.repeat(2))),
        _ => unreachable!("arguments have their types"),
    })
    .param("s", Type::Str);
    Host::new().function(fetch).function(double)
}

const WAITS: &str = "
from decimal import Decimal


def add(a: int, b: int) -> int:
    return fetch(a) + fetch(b)


def caught(n: int) -> str:
    try:
        fetch(n)
    except ValueError as e:
        return double(str(e))
    return ''


def formats(n: int) -> str:
    print('got', n)
    return f'{fetch(n):>4} {[n]} {Decimal(n) / 3:.2f}'


def spin() -> None:
    while True:
        pass
";

#[test]
fn suspends() {
    use std::time::Instant;
    use torva::{ArgumentError, Exception};
    let printed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let lines = printed.clone();
    let runtime = Runtime::new(limits())
        .unwrap()
        .with_logger(move |line| lines.lock().unwrap().push(line.to_owned()));
    let host = waiting_host();
    let program = runtime.load_with(WAITS, &host).unwrap();
    let again = runtime.load_wasm_with(program.to_wasm(), &host).unwrap();
    for p in [&program, &again] {
        block_on(async {
            let start = Instant::now();
            let args = [Value::Int(1), Value::Int(2)];
            // 2 waits each, all at once on the one thread
            let calls: Vec<_> = (0..50)
                .map(|_| runtime.call_async(p, "add", &args))
                .collect();
            for result in join_all(calls).await {
                assert_eq!(result.unwrap(), Value::Int(30));
            }
            assert!(start.elapsed() < Duration::from_secs(2));

            let result = runtime.call_async(p, "caught", &[Value::Int(0)]).await;
            assert_eq!(result.unwrap(), Value::Str("nono".into()));
            let result = runtime.call_async(p, "formats", &[Value::Int(2)]).await;
            assert_eq!(result.unwrap(), Value::Str("  20 [2] 0.67".into()));
            let error = runtime
                .call_async(p, "add", &[Value::Int(0), Value::Int(0)])
                .await
                .unwrap_err();
            assert_eq!(error.downcast_ref::<Exception>().unwrap().message, "no");
        });
        let error = runtime.call(p, "caught", &[Value::Int(0)]).unwrap_err();
        assert!(error.is::<ArgumentError>());
        assert!(error.to_string().contains("`call_async`"));
    }
    assert_eq!(*printed.lock().unwrap(), ["got 2", "got 2"]);
}

async fn join_all<T>(futures: Vec<impl Future<Output = T>>) -> Vec<T> {
    let mut futures: Vec<_> = futures.into_iter().map(Box::pin).collect();
    let mut results: Vec<Option<T>> = futures.iter().map(|_| None).collect();
    std::future::poll_fn(|cx| {
        for (future, result) in futures.iter_mut().zip(&mut results) {
            if result.is_none()
                && let std::task::Poll::Ready(r) = future.as_mut().poll(cx)
            {
                *result = Some(r);
            }
        }
        if results.iter().all(Option::is_some) {
            std::task::Poll::Ready(())
        } else {
            std::task::Poll::Pending
        }
    })
    .await;
    results.into_iter().flatten().collect()
}

#[test]
fn suspended_calls_take_turns_and_stop() {
    use std::time::Instant;
    let runtime = Runtime::new(Limits {
        timeout: Duration::from_secs(10),
        cpu_timeout: Some(Duration::from_secs(1)),
        ..limits()
    })
    .unwrap();
    let program = runtime.load_with(WAITS, &waiting_host()).unwrap();
    block_on(async {
        let args = [Value::Int(1), Value::Int(2)];
        let start = Instant::now();
        let spins = async {
            let error = runtime.call_async(&program, "spin", &[]).await.unwrap_err();
            assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::Interrupt));
            start.elapsed()
        };
        let adds = async {
            let result = runtime.call_async(&program, "add", &args).await;
            assert_eq!(result.unwrap(), Value::Int(30));
            start.elapsed()
        };
        let calls: Vec<std::pin::Pin<Box<dyn Future<Output = Duration>>>> =
            vec![Box::pin(spins), Box::pin(adds)];
        let took = join_all(calls).await;
        assert!(took[1] < took[0], "{took:?}");

        // dropping one ends it
        let spin = runtime.call_async(&program, "spin", &[]);
        let stopped = tokio::time::timeout(Duration::from_millis(50), spin).await;
        assert!(stopped.is_err());
        let add = runtime.call_async(&program, "add", &args);
        let stopped = tokio::time::timeout(Duration::from_millis(50), add).await;
        assert!(stopped.is_err());
    });
    // the futures can go from thread to thread
    fn is_send<T: Send>(_: T) {}
    is_send(runtime.call_async(&program, "spin", &[]));
}

#[test]
fn dicts_from_the_host() {
    let runtime = Runtime::new(limits()).unwrap();
    let source = "
def strs(d: dict[str, list[int]], more: int) -> int:
    n = 0
    for key in d:
        n += d[key][0]
    for i in range(more):
        d['new' + str(i)] = [1]
    for i in range(more):
        n += d['new' + str(i)][0]
    d['k1'] = [100]
    return n * 1000 + len(d)


def ints(d: dict[int, int]) -> dict[int, int]:
    for key in d:
        d[key] += 1
    return d


def bools(d: dict[bool, str]) -> str:
    return d[True] + d[False] + str(len(d))
";
    let program = runtime.load(source).unwrap();
    for n in [0, 1, 7, 8, 9, 100, 1000] {
        let key = |i: i64| Value::Str(format!("k{i}"));
        let items: Vec<_> = (0..n)
            .map(|i| (key(i), Value::List(vec![Value::Int(i)])))
            .collect();
        let sum: i64 = (0..n).sum();
        let len = if n > 1 { n } else { n + 1 };
        let result = runtime
            .call(&program, "strs", &[Value::Dict(items), Value::Int(50)])
            .unwrap();
        assert_eq!(result, Value::Int((sum + 50) * 1000 + len + 50));

        let pairs = |add| {
            let pair = |i: i64| (Value::Int(i * -(1 << 40)), Value::Int(i + add));
            Value::Dict((0..n).map(pair).collect())
        };
        let result = runtime.call(&program, "ints", &[pairs(0)]).unwrap();
        assert_eq!(result, pairs(1));
    }
    let text = |s: &str| Value::Str(s.into());
    let twice = vec![
        (Value::Bool(true), text("a")),
        (Value::Bool(false), text("b")),
        (Value::Bool(true), text("c")),
    ];
    let result = runtime.call(&program, "bools", &[Value::Dict(twice)]);
    assert_eq!(result.unwrap(), text("cb2"));
}

#[test]
fn arguments_past_the_memory_limit() {
    let runtime = Runtime::new(Limits {
        memory: 1 << 20,
        ..limits()
    })
    .unwrap();
    let program = runtime
        .load("def f(s: str) -> int:\n    return len(s)\n")
        .unwrap();
    let call = |n| runtime.call(&program, "f", &[Value::Str("a".repeat(n))]);
    assert_eq!(call(900_000).unwrap(), Value::Int(900_000));
    let error = call(1 << 20).unwrap_err().to_string();
    assert_eq!(error, "the program is out of memory");
}

#[test]
fn classes_based_on_the_hosts() {
    use torva::{Function, Record, Type};

    let base = Record::new("Base")
        .field_or("id", Type::Optional(Box::new(Type::Int)), Value::None)
        .transform(true);
    let refuse = Function::new("refuse", Type::Str, |args| match &args[0] {
        Value::Record(name, fields) => Ok(Value::Str(format!("{name} {}", fields.len()))),
        other => panic!("not a record: {other:?}"),
    });
    let host = Host::new().record(base).method("Base", refuse);
    let source = r#"
class User(Base):
    name: str

    @staticmethod
    def make(name: str) -> str:
        user = User(name=name)
        return user.refuse() + " " + user.name
"#;
    let runtime = Runtime::new(limits()).unwrap();
    let program = runtime.load_with(source, &host).unwrap();
    let args = [Value::Str("Ada".into())];
    let made = runtime.call(&program, "User.make", &args).unwrap();
    assert_eq!(made, Value::Str("Base 1 Ada".into()));
}

/// A tag or an error of the host's goes with its object, and isn't taken for
/// that of a later one in the same place.
#[test]
fn what_the_host_knows_of_freed_memory() {
    use torva::{Exception, Function, Record, Tag, Type};

    let item = Type::Record("Item".into());
    let fields = |n: i64| Value::Record("Item".into(), vec![Value::Int(n)]);
    let give = Function::new("give", item, move |args| {
        let Value::Int(n) = args[0] else {
            panic!("not an int")
        };
        Ok(Value::Tagged(Tag::new(n), Box::new(fields(n))))
    })
    .param("n", Type::Int);
    let fail = Function::new("fail", Type::Int, |_| {
        Err(Exception {
            kind: "ValueError".into(),
            message: "no".into(),
        }
        .into())
    });
    let host = Host::new()
        .record(Record::new("Item").field("n", Type::Int))
        .function(give)
        .function(fail);
    let source = r#"
def f(n: int) -> list[Item]:
    first = give(0)
    for i in range(n):
        give(i)
        try:
            fail()
        except ValueError as e:
            str(e)
    made: list[Item] = [first]
    for i in range(1000):
        made.append(Item(n=i))
    return made
"#;
    let runtime = Runtime::new(Limits {
        memory: 512 << 10,
        ..limits()
    })
    .unwrap();
    let program = runtime.load_with(source, &host).unwrap();
    let result = runtime.call(&program, "f", &[Value::Int(20_000)]).unwrap();
    let Value::List(items) = result else {
        panic!("not a list")
    };
    let Value::Tagged(tag, _) = &items[0] else {
        panic!("the first has no tag")
    };
    assert_eq!(tag.get(), Some(&0_i64));
    for (i, item) in items[1..].iter().enumerate() {
        assert_eq!(
            *item,
            Value::Record("Item".into(), vec![Value::Int(i as i64)])
        );
    }
}

#[test]
fn calls_wait_their_turn() {
    use std::time::Instant;
    use torva::{Function, Type};
    let runtime = Runtime::new(Limits {
        timeout: Duration::from_secs(3),
        calls: 1,
        ..limits()
    })
    .unwrap();
    let wait = Function::new_async("wait", Type::None, async |_| {
        tokio::time::sleep(Duration::from_millis(150)).await;
        Ok(Value::None)
    });
    let source = "def waits() -> int:\n    wait()\n    return 1\n";
    let waits = runtime
        .load_with(source, &Host::new().function(wait))
        .unwrap();
    let quick = runtime.load("def f() -> int:\n    return 2\n").unwrap();
    let tokio = || {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
    };
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let call = runtime.call_async(&waits, "waits", &[]);
                assert_eq!(tokio().block_on(call).unwrap(), Value::Int(1));
            });
        }
    });
    assert!(start.elapsed() >= Duration::from_millis(300));
    // a thread waits for no longer than the timeout
    tokio().block_on(async {
        let mut first = std::pin::pin!(runtime.call_async(&waits, "waits", &[]));
        let polled = tokio::time::timeout(Duration::from_millis(1), &mut first).await;
        assert!(polled.is_err());
        let error = runtime.call(&quick, "f", &[]).unwrap_err();
        assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::Interrupt));
        assert!(error.to_string().contains("waited for its turn"));
    });
    // dropping a call gave its place back
    assert_eq!(runtime.call(&quick, "f", &[]).unwrap(), Value::Int(2));
}

#[test]
fn calls_wait_for_the_loading_runtimes_pool() {
    use std::future::{pending, poll_fn};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::Poll;
    use torva::{Function, Type};

    let loader = Runtime::new(Limits {
        calls: 1,
        ..limits()
    })
    .unwrap();
    let caller = Runtime::new(Limits {
        calls: 2,
        timeout: Duration::from_millis(400),
        ..limits()
    })
    .unwrap();
    let started = std::sync::Arc::new(AtomicBool::new(false));
    let host = Host::new().function(Function::new_async("hold", Type::None, {
        let started = started.clone();
        move |_| {
            started.store(true, Ordering::Relaxed);
            pending()
        }
    }));
    let holding = loader
        .load_with("def f() -> None:\n    hold()\n", &host)
        .unwrap();
    let quick = loader.load("def f() -> int:\n    return 2\n").unwrap();

    block_on(async {
        let mut queued = Box::pin(caller.call_async(&quick, "f", &[]));
        {
            let mut first = Box::pin(loader.call_async(&holding, "f", &[]));
            poll_fn(|cx| {
                assert!(first.as_mut().poll(cx).is_pending());
                if started.load(Ordering::Relaxed) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;

            let error = caller.call(&quick, "f", &[]).unwrap_err();
            assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::Interrupt));
            assert!(error.to_string().contains("waited for its turn"));

            poll_fn(|cx| {
                assert!(queued.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
        }
        assert_eq!(queued.await.unwrap(), Value::Int(2));
    });
}

#[test]
fn queued_async_call_times_out_without_a_slot() {
    use std::future::{pending, poll_fn};
    use std::task::Poll;
    use torva::{Function, Type};

    let loader = Runtime::new(Limits {
        calls: 1,
        ..limits()
    })
    .unwrap();
    let caller = Runtime::new(Limits {
        timeout: Duration::from_millis(100),
        calls: 1,
        ..limits()
    })
    .unwrap();
    let host = Host::new().function(Function::new_async("hold", Type::None, |_| pending()));
    let occupied = loader
        .load_with("def f() -> None:\n    hold()\n", &host)
        .unwrap();
    let blocked = loader.load("def f() -> int:\n    return 1\n").unwrap();
    let available = caller.load("def f() -> int:\n    return 2\n").unwrap();

    block_on(async {
        let mut first = std::pin::pin!(loader.call_async(&occupied, "f", &[]));
        poll_fn(|cx| {
            assert!(first.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;

        let error = tokio::time::timeout(
            Duration::from_secs(2),
            caller.call_async(&blocked, "f", &[]),
        )
        .await
        .expect("the queued call must wake up even if the slot stays occupied")
        .unwrap_err();
        assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::Interrupt));
        assert!(error.to_string().contains("waited for its turn"));

        // A timed-out call releases the caller slot while the loader stays busy.
        assert_eq!(
            caller.call_async(&available, "f", &[]).await.unwrap(),
            Value::Int(2)
        );
    });
}

#[test]
fn host_calls_that_finish_after_the_timeout_fail() {
    use torva::{Function, Type};

    let runtime = Runtime::new(Limits {
        timeout: Duration::from_millis(50),
        ..limits()
    })
    .unwrap();
    let source = "def f() -> int:\n    return slow()\n";
    let slow = Function::new("slow", Type::Int, |_| {
        std::thread::sleep(Duration::from_millis(100));
        Ok(Value::Int(42))
    });
    let sync = runtime
        .load_with(source, &Host::new().function(slow))
        .unwrap();
    let slow = Function::new_async("slow", Type::Int, |_| async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok(Value::Int(42))
    });
    let asynchronous = runtime
        .load_with(source, &Host::new().function(slow))
        .unwrap();
    let sync_error = runtime.call(&sync, "f", &[]).unwrap_err();
    let async_error = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(runtime.call_async(&asynchronous, "f", &[]))
        .unwrap_err();
    for error in [sync_error, async_error] {
        assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::Interrupt));
    }
}

#[test]
fn ended_calls_say_why() {
    let runtime = Runtime::new(limits()).unwrap();
    let source = "
def spin() -> None:
    while True:
        pass


def deep(n: int) -> int:
    return deep(n + 1) + 1
";
    let program = runtime.load(source).unwrap();
    for (name, args, message, trap) in [
        (
            "spin",
            vec![],
            "the call timed out",
            wasmtime::Trap::Interrupt,
        ),
        (
            "deep",
            vec![Value::Int(0)],
            "the program recursed too deeply",
            wasmtime::Trap::StackOverflow,
        ),
    ] {
        let error = runtime.call(&program, name, &args).unwrap_err();
        assert_eq!(error.to_string(), message);
        assert_eq!(error.downcast_ref(), Some(&trap));
    }
}

#[test]
fn exceptions() {
    let fail = Function::new("find", Type::Int, |_| {
        Err(torva::Exception {
            kind: "NoUser".into(),
            message: "Ada".into(),
        }
        .into())
    });
    let host = Host::new()
        .exception("Missing", "LookupError")
        .exception("NoUser", "Missing")
        .function(fail);
    let source = r#"
class Mine(NoUser):
    pass


def caught() -> str:
    try:
        return str(find())
    except Missing as e:
        return f"no {e}"


def fails(own: bool) -> int:
    if own:
        raise Mine("mine")
    return find()
"#;
    let runtime = Runtime::new(Limits::default()).unwrap();
    let program = runtime.load_with(source, &host).unwrap();
    let call = |name: &str, args: &[Value]| runtime.call(&program, name, args);
    assert_eq!(call("caught", &[]).unwrap(), Value::Str("no Ada".into()));
    for (own, kind, message) in [(true, "Mine", "mine"), (false, "NoUser", "Ada")] {
        let e = call("fails", &[Value::Bool(own)]).unwrap_err();
        let e = e.downcast_ref::<torva::Exception>().unwrap();
        assert_eq!((&*e.kind, &*e.message), (kind, message));
    }
    let classes: Vec<_> = program
        .exceptions()
        .iter()
        .map(|class| (&*class.name, &*class.base, class.own))
        .collect();
    assert_eq!(
        classes,
        [
            ("Missing", "LookupError", false),
            ("NoUser", "Missing", false),
            ("Mine", "NoUser", true),
        ]
    );
    // it's based on one that isn't there yet
    let host = Host::new().exception("NoUser", "Missing");
    assert!(runtime.load_with("", &host).is_err());
}
