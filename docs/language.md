# The language

Torva programs are written in a small, statically typed language. The
compiler is part of torva: `torva.compile` in Python and `torva::compile` in
Rust turn source into a verified `Module`.

```go
record Point { x: float, y: float }

fn centroid(points: list[Point]) -> Point {
    sum = Point { x: 0, y: 0 }
    for p in points {
        sum.x += p.x
        sum.y += p.y
    }
    return Point { x: sum.x / len(points), y: sum.y / len(points) }
}
```

A program is a list of imports, records and functions. Line breaks end
statements, and `//` starts a comment that runs to the end of the line.

## Types

| Type | Values |
|---|---|
| `int` | 64-bit signed integers; arithmetic that overflows raises `Overflow` |
| `float` | 64-bit floats |
| `bool` | `true`, `false` |
| `str` | text |
| `list[T]` | lists of `T` |
| `map[K, V]` | maps keyed by `int`, `str` or `bool`, in insertion order |
| `task[T]` | a running task that returns a `T` |
| `Name` | a record, declared in the program or given by the host |
| `T?` | a `T` or `nil` |

Lists, maps and records live in each fiber's own heap, which has its own
garbage collector. They are copied when they pass to another task or to the
host.

### Optionals

A type followed by `?` is optional: `email: str?` holds a `str` or `nil`, and
other types never hold `nil`. A `T` or `nil` can go where a `T?` is wanted,
but a `T?` can't go where a `T` is. Compare it with `nil` (`email != nil`), or
unwrap it with `??`, which gives the left side unless it's `nil`, and
otherwise the right, evaluated only then: `email ?? "none"` is a `str`.

With a `T?` on the right too, as in `a ?? b`, the result is a `T?`, so
`a ?? b ?? "none"` tries each in turn. Optionals compare with `==` and `!=`
to `nil` and to values of their type, but don't do arithmetic, and can't be
map keys.

## Variables

Assigning to a name creates it: `total = 0`. Its type is the type of what it
was first given; annotate it to say otherwise, as an empty list needs:
`names: list[str] = []`.

A variable belongs to its whole function, except a loop's `item` and `i` and
the error a `catch e { }` names: those belong to their loop or catch, and are
gone after it, so two loops can each have an `x` of a different type. They
can't take a name that's already a variable.

`+=`, `-=`, `*=`, `/=` and `%=` assign to a variable, a list item or map
entry, or a record field: `x += e` is `x = x + e`, with the same type rules,
except that in `counts[key()] += 1` or `holder().n += 1` the object and key
are evaluated once. The target must already exist.

## Operators

From loosest to tightest:

| Operators | |
|---|---|
| `??` | unwrap an optional |
| `\|\|` | or |
| `&&` | and |
| `==` `!=` `<` `<=` `>` `>=` | comparison |
| `+` `-` | addition, subtraction; `+` also joins strings |
| `*` `/` `%` | multiplication, division, remainder; `/` of two `int`s is an `int` |
| `-x` `!x` | negation, not |

Dividing an `int` by zero raises `DivisionByZero`.

## Strings

Strings in double quotes take the escapes `\n`, `\t`, `\r`, `\"`, `\\` and
`\$`. Strings in backticks are raw, with no escapes, and may span lines. One
that does loses the lines its backticks are on, if they're otherwise blank,
and the indentation its lines have in common, so it can sit indented in the
code:

```go
rows = query[Row](`
    SELECT name, size
    FROM Account
`)  // "SELECT name, size\nFROM Account"
```

Either kind of string can interpolate code: `"hi ${name}, you're ${age + 1}"`
is `"hi " + str(name) + ", you're " + str(age + 1)`. Any expression goes
between `${` and `}`, strings included; in double quotes it stays on one line,
and `\$` writes a `$`. A string with code in it isn't a literal: a host check
that wants one, like a query's, refuses it, and string languages leave it be.

## Functions

```go
fn greet(name: str, greeting: str = "hello") -> str {
    return greeting + ", " + name
}
```

Parameters need types. The return type may be left out, and is then worked
out from the function's `return`s.

A parameter can have a default, a literal that calls leaving it out pass
instead: `greet("ann")`. Defaults are `nil`, `true`, `false`, numbers,
strings, `[]` or `{}`, and parameters with defaults come last. A module stores
its functions' defaults, so a host calling one can leave those arguments out
too.

A call can give arguments by name, after any it gives in order:
`greet("ann", greeting: "hey")`, or `greet(greeting: "hey", name: "ann")`.
Each parameter is given once, and those left out need defaults. Arguments are
evaluated in the order they're written. Methods and the built-ins take
arguments only in order.

## Records

```go
record Point { x: float, y: float }

p = Point { x: 1, y: 2 }
p.x += 1
```

A record literal gives every field. Records can also come from the host,
which declares them for the program; see [Python](python.md#records-from-the-host)
and [Rust](rust.md#records).

## Control flow

```go
if n % 2 == 0 { n = n / 2 } else if n > 1 { n = 3 * n + 1 } else { return 0 }

while n > 1 { n = n / 2 }

for item in list { }
for i, item in list { }
```

`for` loops over a list; `for i, item in list` gives each item's index too.
To loop over a map, loop over its `keys()`. The list's length is read once,
before the first run, so appending to it in the body doesn't make the loop
run longer. In either loop, `break` leaves the loop and `continue` goes on to
the next run; leaving a `try` this way runs its `finally` first.

## Errors

```go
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
```

`catch Kind { }` catches one kind of error and `catch e { }` catches any,
naming it `e`; `str(e)` is its name. `finally` runs however the `try` is
left, including by `return`. `throw Overflow` raises an error of a kind; only
error kinds can be thrown.

| Kind | Raised when |
|---|---|
| `TypeError` | a host function returns a value of the wrong type |
| `ValueError` | a value is wrong for what it's given to, such as `int("x")` |
| `DivisionByZero` | an `int` is divided by zero |
| `Overflow` | `int` arithmetic overflows |
| `IndexError` | a list index is out of range, or `pop` on an empty list |
| `KeyError` | a map has no such key |
| `StackOverflow` | calls nest too deeply |
| `AlreadyAwaited` | a task is waited on a second time |
| `HostError` | a host function fails, or misses its reply time |
| `Interrupted` | the host interrupts the VM, in fibers it started |
| `Cancelled` | the host interrupts the VM, in tasks |

Three more end a call, and programs can't catch them: `LimitExceeded` when a
[limit](sandboxing.md) is exceeded, `Deadlock` when every task waits for a
task slot, and `InternalError` for a fault in the VM or a host function.

An error no `catch` handles ends the call, and the host gets it with the
function and line it came from.

## Tasks

```go
from torva import task

fn pfib(n: int, depth: int) -> int {
    if depth == 0 { return fib(n) }
    a = task.start(pfib, n - 1, depth - 1)
    b = task.start(pfib, n - 2, depth - 1)
    return a.wait() + b.wait()
}
```

`task.start(f, args...)` runs a function in a new fiber, on any core, and
returns a `task[T]`. `.wait()` returns its result or raises its error, once.
Fibers are preempted, so a busy one can't starve the others. A task can start
a host function too.

## Imports

```go
from host import log(message: str), fetch_price(item: str) -> float
from torva import task, math, log
```

`from host import` declares functions the embedding program supplies, with
their types, so calls to them are checked when compiling and again when the
VM loads the program. A host that passes its functions to the compiler can
leave the types out: `from host import fetch_price`.

## Built-ins

| Function | Returns |
|---|---|
| `len(x)` | the length of a `str`, list or map |
| `str(x)` | any value as a `str` |
| `int(x)`, `float(x)` | an `int`, `float`, `bool` or `str` converted |

| Type | Methods |
|---|---|
| `list[T]` | `append(item: T)`, `pop() -> T` |
| `map[K, V]` | `has(key: K) -> bool`, `keys() -> list[K]`, `remove(key: K)` |
| `task[T]` | `wait() -> T` |

Lists and maps index with `[]`: `xs[0]`, `counts["a"] = 1`.

`from torva import math` adds:

| Function | Returns |
|---|---|
| `math.abs(x)` | `x` without its sign, an `int` for an `int` |
| `math.min(a, b)`, `math.max(a, b)` | the smaller or larger, an `int` if both are |
| `math.round(x)` | the nearest `int`, halves away from zero: `math.round(-2.5)` is `-3` |

`from torva import log` adds `log.debug`, `log.info`, `log.warning` and
`log.error`, which each take a value of any type and hand it to the VM's
logger at that level, as `str` would show it. Without a logger, they do
nothing.
