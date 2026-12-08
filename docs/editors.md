# Editors

Torva can drive an editor for its source: completion, errors as you type,
types and definitions on hover, go-to-definition, coloring for strings passed
to host functions, and formatting. Each works on source that may be mid-edit,
and takes the same `host`, `exports`, `records` and `resolve` as `compile`, so
it knows what the program would. Offsets count characters.

## Completion

`torva.complete(source, offset, ...)` says what can follow the `.` before
`offset`:

```python
torva.complete("fn f(p: Point) {\n    p.", 23, records=[Point])
# {"of": "Point", "members": [{"name": "x", "detail": "float", "kind": "field"}, ...]}
```

After a record, it offers its fields; after a list, map or task, its methods;
after a library imported whole, such as `task.` or `math.`, its functions,
and the math library's constants. In an import, it offers the namespaces
the host binds after `from`, and after `from host import`, or a
library's `from task import` (or a comma), what they have that isn't
imported yet: the host's functions come with their signatures. After
`import`, and each `.` in its path, it offers the libraries and the
namespaces they're in. What doesn't parse or compile is
skipped, and the function may not be closed yet. It returns None if there's
no `.` there, or the value before it can't be typed.

## Analysis

`torva.analyze(source, ...)`, with the same arguments as `compile`, finds
everything wrong with the source, going on past each error, the type of each
expression, and what each record, function, field and variable named is, for
hover and go-to-definition:

```python
torva.analyze('fn f() -> int {\n    x: int = "no"\n    return x + true\n}')
# {"errors": [{"line": 2, "message": "x must be int, not str", "start": 29, "end": 33}],
#  "types": [{"start": 29, "end": 33, "type": "str"}],
#  "highlights": [],
#  "hovers": [{"start": 3, "end": 4, "hover": "fn f() -> int",
#               "definition": {"start": 3, "end": 4}}, ...]}
```

- `errors`: by line. A use of something that had an error adds no error of
  its own: above, `x + true` is passed over, as `x` was never assigned. An
  error's `start` and `end` say what source it's about (`"no"` above), or
  are None if it's about no one place; a `CompileError` has them too, with
  its `line`.
- `types`: each expression's type, by where it starts; an expression comes
  before those inside it.
- `hovers`: each name's definition as source, such as
  `record Point { x: int, y: int }`, or None for a variable, whose type is in
  `types`; and for what the source defines, where its `definition` is. A
  variable's is where its function first binds it.
- `highlights`: where to color strings, as [string languages](#string-languages)
  say.

With `checks`, it runs them too, on the functions that compile, and reports
their errors on the call.

## String languages

A host function can give the strings passed to it a language of its own,
like the SQL in `query[Account]("SELECT name FROM Account")`. Pass
`strings={"host.query": language}`, by the function's full name, to `complete`, and to `analyze`, whose
`highlights` say where to color them. The language is any object with either
or both of:

- `complete(text, offset, record, index, named)`: what can go `offset`
  characters into `text`, as `[{"name", "detail", "kind"}]`, with `detail`
  and `kind` optional;
- `highlight(text, record, index, named)`: the parts of `text` to color, as
  `(start, end, kind)`, counting characters into it, or
  `(start, end, kind, hover)` with what an editor shows hovering over it.

`text` is what's between the quotes or backticks, as written (escapes and
indentation left in); `record` is the record a generic call names, or None;
`index` is which argument the string is, from 0, after the record; and
`named`, the arguments the call gives by name, each with its value's type, or
None if it has none, so a query can offer and describe its parameters:
`{"id": "int"}` for `query[User]("... = :id", id: 1)`. Only a string that's a
whole argument counts, and it may not be closed yet. A string with `${...}`
in it isn't one.

```python
class Sql:
    def complete(self, text, offset, record, index, named):
        return [
            {"name": "SELECT", "kind": "keyword"},
            {"name": "FROM", "kind": "keyword"},
        ]

    def highlight(self, text, record, index, named):
        return [(0, 6, "keyword")] if text.startswith("SELECT") else []


torva.analyze(source, bind={"host": {"query": query}}, strings={"host.query": Sql()})
```

## Formatting

`torva.format(source)` lays source out the standard way: four-space indents,
spaces around operators and after commas, `{ x: 1 }`, `f(x)` and `list[int]`,
at most one blank line, and one between top-level functions and records.
Line breaks end statements, so it keeps the source's and adds none inside
them. A block whose `{` ends a line gets its `}` on a line of its own; a
block on one line, `if x { return 1 }`, stays on one. It raises
`CompileError` if the source doesn't parse.

## Syntax tree

The parser keeps every character, whitespace and comments included, in a
[rowan](https://docs.rs/rowan) tree, with what doesn't parse in error nodes:
`torva::syntax_tree(source)` in Rust, with `torva::cst::SyntaxKind` naming
its nodes. Rust also has `torva::analyze`, `torva::complete` and
`torva::format`.
