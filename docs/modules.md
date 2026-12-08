# Module formats

The compiler turns source into a `Module`: the VM's own program format, which
saves and loads in two forms that hold the same thing.

| Form | Write | Read |
|---|---|---|
| Text, for reading and writing by hand | `module.to_text()` | `Module.from_text(text)` |
| Binary, compact | `module.to_bytes()` | `Module.from_bytes(data)` |

Loading either form checks the module's structure, then verifies every
function's types, so a module read from storage is held to the same rules as
one just compiled. Anything wrong raises `ValueError` in Python or returns
`Err` in Rust. A module doesn't have to come from the compiler: any text or
bytes that pass these checks will run.

## A module

A module starts with its format version, then has libraries, records,
imports and functions:

```lisp
; a comment runs to the end of the line
(version 3)

(library task task)
(record Point (x float) (y float?))
(import host.log (params str) (returns nil))

(func norm (params Point float) (defaults 1.0) (returns float) (registers 5)
  (line 5)
  (load_string r2 "norm")
  (call_host r3 host.log r2 1)
  (label try)
  (line 6)
  (field r3 r0 0)
  (mul_float r4 r3 r1)
  (label end)
  (ret r4)
  (label on_error)
  (load_float r3 0.0)
  (ret r3)
  (handler try end on_error r2))
```

- **`(version n)`** is the module's format version. Torva refuses a module
  with no version or a version other than the one it reads, format 3,
  written by Torva 0.6 and on. The version goes up when the format changes
  or an instruction's meaning does.
- **`(library path name)`** says the module uses Torva's library `name`
  (`task`, `math` or `log`) where the program imported it, at `path`. The
  VM refuses the module unless it binds that library at that path. A module
  that has `async` or `await` needs `task`, and one that has `log` needs
  `log`.
- **`(record Name (field type)...)`** declares a record and its fields, in
  order. A record the host declared is written `host_record`, so a host can
  [check](python.md#records-from-the-host) a loaded module against its own.
- **`(import name (params type...) (returns type))`** declares a host
  function by the full path the program imported it at, such as `host.log`.
  The VM refuses the module unless a function with those types is bound at
  that path.
  A generic host function's uses are named with their record: `query[User]`.
- **`(func name (params type...) (returns type) (registers n) ...)`**
  defines a function. Its parameters arrive in registers `r0`, `r1` and on;
  the rest of its `n` registers start as `nil`. `(defaults ...)` after
  `params` gives the last parameters' defaults: `nil`, `true`, `false`, a
  number, a string, `list` (an empty list) or `map` (an empty map). A
  function linked in from a Torva module is named by its path:
  `(func sales.pricing.discount ...)`.

Names start with a letter or `_` and go on with letters, digits and `_`.
Paths are names joined by `.`.

Types are written `int`, `float`, `bool`, `str`, `nil`, `error`, `any`,
`list[T]`, `map[K,V]`, `task[T]`, `T?`, or a record's name. `any` appears
only in host imports and host records; `error` is the type of an error kind.

Inside a function, between instructions:

- **`(label name)`** names the next instruction, for jumps and handlers.
- **`(handler start end target rN)`** catches an error thrown by any
  instruction from `start` up to, not including, `end`: it puts the error in
  `rN` and goes on at `target`. The first handler that covers the
  instruction is used, so inner handlers come first.
- **`(line n)`** says the instructions after it come from source line `n`,
  for error messages.

A function must end with `ret`, `jump` or `throw`.

## Instructions

Operands are registers (`r3`), labels, function, import and record names,
types, error kinds (`DivisionByZero`), and literal numbers, booleans and
strings (`"a \"quoted\" word\n"`). Calls pass `argc` arguments from the
registers starting at `first`.

### Values

| Instruction | |
|---|---|
| `(load_int dst n)`, `(load_float dst x)`, `(load_bool dst b)`, `(load_string dst "s")`, `(load_nil dst)` | a constant |
| `(load_error dst Kind)` | an error kind, to throw or compare |
| `(move dst src)` | a copy of a register |
| `(to_int dst src)`, `(to_float dst src)`, `(to_string dst src)` | `int(x)`, `float(x)`, `str(x)` |
| `(length dst src)` | `len(x)` |
| `(unwrap dst src T)` | a `T?` as a `T`; throws `TypeError` for `nil` |

### Arithmetic and comparison

| Instruction | |
|---|---|
| `(add dst a b)`, `sub`, `mul`, `div`, `rem` | on `int`s, `float`s, or one of each; `add` also joins strings |
| `(neg dst src)`, `(not dst src)` | negation, not |
| `(eq dst a b)`, `(ne dst a b)`, `(lt dst a b)` | `==`, `!=`, `<`; `lt` compares numbers or strings |
| `add_int`, `sub_int`, `mul_int`, `div_int`, `rem_int`, `neg_int`, `lt_int`, `eq_int`, `ne_int` | the same on `int`s only |
| `add_float`, `sub_float`, `mul_float`, `div_float`, `rem_float`, `neg_float`, `lt_float`, `eq_float`, `ne_float` | the same on `float`s only |
| `(add_int_const dst a n)`, `sub_`, `mul_`, `div_`, `rem_`, `lt_`, `gt_`, `eq_`, `ne_int_const` | an `int` and a constant |
| `(round_float dst src)` | the nearest whole float, halves away from zero |
| `(floor_float dst src)`, `(ceil_float dst src)` | the whole float below or above |
| `(and_int dst a b)`, `or_int`, `xor_int`, `shl_int`, `shr_int` | bitwise `&`, `\|`, `^`, `<<`, `>>` on `int`s; a negative shift count throws `ValueError` |
| `(not_int dst src)` | bitwise `~` |
| `(and_int_const dst a n)`, `or_`, `xor_`, `shl_`, `shr_int_const` | the same with a constant; a negative constant shift count is refused on load |

The typed forms (`_int`, `_float`, `_int_const`) skip the run-time type
checks the general forms make: the verifier proves their operands' types.

### Control

| Instruction | |
|---|---|
| `(jump target)`, `(jump_if cond target)`, `(jump_unless cond target)` | go on at a label |
| `(jump_lt_int a b target)`, `jump_ge_int`, `jump_eq_int`, `jump_ne_int` | go on at a label if the `int`s compare `<`, `>=`, `==` or `!=` |
| `(jump_lt_int_const a n target)`, `jump_le_`, `jump_gt_`, `jump_ge_`, `jump_eq_`, `jump_ne_int_const` | the same comparing an `int` with a constant: `<`, `<=`, `>`, `>=`, `==`, `!=` |
| `(call dst func first argc)` | call a function of the module |
| `(call_host dst import first argc)` | call a host function; the fiber waits for its reply |
| `(async dst func first argc)` | `task.start`: run a function in a new task |
| `(await dst task)` | `.wait()` on a task |
| `(ret src)` | return |
| `(throw src)` | throw the error in `src` |
| `(log level src)` | log a string: level 0 debug, 1 info, 2 warning, 3 error |

### Lists, maps and records

| Instruction | |
|---|---|
| `(new_list dst T first count)` | a `list[T]` of `count` registers from `first` |
| `(new_map dst K V first count)` | a `map[K,V]` of `count` key and value pairs from `first` |
| `(new_record dst Name first)` | a record, one register per field from `first` |
| `(get dst object key)`, `(set object key value)` | index a list by `int` or a map by key |
| `(field dst object i)`, `(set_field object i value)` | a record's field, by position |
| `(append list value)`, `(pop dst list)` | a list's `append` and `pop` |
| `(has dst map key)`, `(remove map key)`, `(keys dst map)` | a map's `has`, `remove` and `keys` |

## Verification

The verifier works out the type of every register before every
instruction, following jumps, fallthrough and handlers, and refuses a
function where any instruction could see an operand of the wrong type, a
function could return the wrong type, or a call's arguments don't match.
Every register, label, function, import, string, type and record an
instruction names must exist.

Loading is bounded, so a hostile module can't make it run out of memory or
time: types nest at most 32 deep, text at most 64, and a function too large
to verify is refused.

## The binary form

The binary form holds the same module in the same order. Integers are LEB128
varints, and signed ones are zigzag-encoded first; floats are 8 little-endian
bytes; strings are a length and then UTF-8 bytes.

```text
"TVM\0"
version:   the format version
libraries: count, then each library's path and name
strings:   count, then each string
records:   count, each record's name, then for each record:
           1 if the host declared it or else 0, field count,
           and each field's name and type
types:     count, then each type
imports:   count, then each import's name, parameter count, parameter
           types and return type
functions: count, then each function's name, parameter count,
           parameter types, default count, defaults, return type, register count,
           instruction count, instructions, handler count, handlers
           (start, end, target, register), line count, lines (start, line)
```

A type is one byte, then the types inside it or a record's index: 0 any, 1
nil, 2 bool, 3 int, 4 float, 5 str, 6 error, 7 task, 8 list, 9 map (key
then value), 10 record, 11 optional. A default is one byte, then its value:
0 nil, 1 false, 2 true, 3 int, 4 float, 5 string, 6 empty list, 7 empty
map. An instruction is its opcode byte, then its operands in order: labels
by instruction index, and strings, types, functions, imports and records by
their index in the module's tables. The opcodes are in the table in
[`src/program.rs`](../src/program.rs), which both forms are generated from.
