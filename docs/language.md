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
statements: two on one line need a `;` between them, as in `x = 1; y = 2`,
though a block's `}` can end the line's last, as in `if x { return 1 }`.
`//` starts a comment that runs to the end of the line.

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

Int literals can also be hex, `0xff`, or binary, `0b1010`. These give all 64
bits, so `0xffffffffffffffff` is `-1`. Float literals have a decimal point,
an exponent or both: `2.5`, `1e9`, `1.5e-3`. One too large for a float is
`math.inf`.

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

`+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=` and `>>=` assign to a variable, a list item or map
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
| `\|` | bitwise or |
| `^` | bitwise exclusive or |
| `&` | bitwise and |
| `<<` `>>` | shift left, shift right |
| `+` `-` | addition, subtraction; `+` also joins strings |
| `*` `/` `%` | multiplication, division, remainder; `/` of two `int`s is an `int` |
| `-x` `!x` `~x` | negation, not, bitwise not |

The bitwise operators take `int`s only, and bind tighter than comparison, so
`x & 1 == 0` is `(x & 1) == 0`. Shifts work on the 64 bits of an `int` and
never overflow: bits shifted out are lost, `x >> n` keeps `x`'s sign, and
shifting by 64 or more gives `0`, or `-1` for `>>` of a negative number.
Shifting by a negative count raises `ValueError`.

Dividing by zero, or taking a remainder by zero, raises `DivisionByZero`,
for `int`s and `float`s alike. Float arithmetic can still overflow to
infinity, and `math.inf - math.inf` is NaN. When either operand is NaN,
`!=` is true and every other comparison is false.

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

Parameters need types. A function that returns a value declares its type,
and every path through it must return one. A function with no return type
returns nothing: a bare `return` leaves it early, and `return x` is an error.
Variables inside a function need no types; they're inferred.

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

`record` is a keyword only where it declares one, before the record's
name; anywhere else it's a name like any other, so `fn show(record:
Point)` and `record = points[0]` are fine.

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
| `ValueError` | a value is wrong for what it's given to, such as `int("x")` or a negative shift count |
| `DivisionByZero` | a number is divided, or taken the remainder of, by zero |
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
import task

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
a host function too. The task library is there when the VM binds
`torva.task`; here it's bound at `task`.

## Imports

```go
from host import log as write_log, fetch_price
import task
from std.math import floor, pi
```

A program imports only what the VM binds. The embedding program groups its
functions into modules and binds each at a path of its choosing, and binds
Torva's libraries (task, math and log) the same way, at any path or not at
all. No namespace is built in: `host`, `task` and `std` above are whatever
the VM was given.

`from host import` imports functions bound at `host`. The host gives each
one's signature, and the compiler checks calls against it; a program can't
write its own. The module names each import by its full path,
`host.fetch_price`, with the types it was compiled with, and the VM refuses
to load a module whose imports aren't bound to functions of those types.

A library is imported whole, `import task` or `import std.math as m`, and
used as `task.start(...)`, or by member, `from std.math import floor`, used
as `floor(x)`.

`as` renames an import, so two with the same name can be used together. The
import names `len`, `str`, `int` and `float` are reserved for built-in
functions.

```go
from db import query
from search import query as find
import std.math as m
```

### Modules

A program can also import functions and records from other Torva source:
modules, which the embedding program supplies by dotted path (in Python,
`compile`'s `modules`).

```go
from sales.pricing import discount, quote, Quote
from sales import tax

fn main(price: float) -> float {
    q: Quote = quote("hat", discount(price, 10))
    return tax.with_tax(q.price)
}
```

`from sales.pricing import discount` imports `discount` from the module
`sales.pricing`. Importing a module itself, as in `from sales import tax`,
calls its functions as `tax.with_tax(x)`. Modules import from each other
and from the host, but not in a cycle.

What the VM binds comes first: whoever owns a path's first name owns every
path under it. When the VM binds `db`, there's no module `db`, and
`from db.reports import x` is an error, not a module.

Each module compiles on its own first, so its errors name its path:
`sales.pricing: line 3: ...`. Then the modules are linked into the
program, which is one ordinary module, so the VM needn't know about them.
A module's functions and records are in it by path and name,
`sales.pricing.discount`, and errors show them that way, at compile time and
when it runs.

A module's records come with it, whether or not the program imports them:
it can take a `Quote` from `quote(...)` and read its fields. Importing one,
`from sales.pricing import Quote`, names it, for types and record literals.
Records are told apart by where they're defined, not their fields, so
`Item` from `sales` and `Item` from `stock` are different records, and to
use both by name the program imports one `as` another name.

## Built-ins

| Function | Returns |
|---|---|
| `len(x)` | the length of a `str`, list or map |
| `str(x)` | any value as a `str` |
| `int(x)`, `float(x)` | an `int`, `float`, `bool` or `str` converted |

| Type | Methods |
|---|---|
| `list[T]` | `append(item: T)`, `pop() -> T` |
| `list[str]`, `list[str?]` | `join(separator: str) -> str` |
| `map[K, V]` | `has(key: K) -> bool`, `keys() -> list[K]`, `remove(key: K)` |
| `task[T]` | `wait() -> T` |

Lists and maps index with `[]`: `xs[0]`, `counts["a"] = 1`.

`join` leaves out nil and empty items, and their separators:
`[first_name, last_name].join(" ")` is `"Ada Paxton"`, or `"Ada"` without a
last name.

The math library, `torva.math`, bound here at `math`, adds:

| Function | Returns |
|---|---|
| `math.abs(x)` | `x` without its sign, an `int` for an `int` |
| `math.min(a, b)`, `math.max(a, b)` | the smaller or larger, an `int` if both are; NaN if either is NaN |
| `math.round(x)` | the nearest `int`, halves away from zero: `math.round(-2.5)` is `-3` |
| `math.floor(x)`, `math.ceil(x)` | the nearest `int` below or above: `math.floor(-2.5)` is `-3` |
| `math.trunc(x)` | the `int` part, toward zero: `math.trunc(-2.5)` is `-2` |
| `math.is_nan(x)` | whether `x` is NaN; never for an `int` |
| `math.is_finite(x)` | whether `x` is neither infinite nor NaN; always for an `int` |

The rounding functions return an `int`, and raise `Overflow` for a NaN, an
infinity or a `float` too large for one.

and the `float` constants `math.inf` (infinity), `math.pi` and `math.e`.
`best = math.inf` starts a search for the smallest value.

The log library, `torva.log`, bound here at `log`, adds `log.debug`, `log.info`, `log.warning` and
`log.error`, which each take a value of any type and hand it to the VM's
logger at that level, as `str` would show it. Without a logger, they do
nothing.
