use std::collections::HashMap;
use std::sync::Arc;

use torva::{
    Arg, HostModule, Module, RecordDef, Signature, TYPE_PARAM, Type, Value, VirtualMachine,
    compile, compile_checked, compile_with, wanted_records,
};

#[test]
fn compiles_and_runs() {
    let program = compile(
        "record Item { name: str, price: float }

         fn cheapest(items: list[Item]) -> str {
             best = items[0]
             i = 1
             while i < len(items) {
                 if items[i].price < best.price { best = items[i] }
                 i = i + 1
             }
             return best.name
         }",
    )
    .unwrap();
    let vm = VirtualMachine::builder().build().unwrap();
    let item = |name: &str, price: f64| {
        Value::Map(Arc::new(vec![
            (Value::from("name"), Value::from(name)),
            (Value::from("price"), Value::Float(price)),
        ]))
    };
    let items = Value::List(Arc::new(vec![
        item("tea", 3.0),
        item("bun", 1.5),
        item("jam", 2.0),
    ]));
    let result = vm.run(&program, "cheapest", vec![items]).unwrap().wait();
    assert_eq!(result, Ok(Value::from("bun")));
}

/// Binds `host.scale`, which doubles a float, with `signature`.
fn scale(signature: Signature) -> HostModule {
    HostModule::new().bind(
        "host",
        HostModule::new().function("scale", signature, |_, args| match args {
            [Value::Float(x)] => Ok(Value::Float(x * 2.0)),
            [Value::Int(x)] => Ok(Value::Int(x * 2)),
            _ => unreachable!(),
        }),
    )
}

#[test]
fn host_functions_have_the_hosts_signatures() {
    let source = "from host import scale\nfn main() -> float { return scale(2.5) }";
    assert_eq!(
        compile(source).err().unwrap().message,
        "line 1: unknown library host"
    );
    let floats = || Signature::new([("x", Type::Float)], Type::Float);
    let bind = scale(floats());
    let program = compile_with(source, &bind, &HashMap::new(), &[]).unwrap();
    let vm = VirtualMachine::builder().bind_all(bind).build().unwrap();
    assert_eq!(
        vm.run(&program, "main", vec![]).unwrap().wait(),
        Ok(Value::Float(5.0))
    );
    // The program can't give it a signature of its own.
    let declared = "from host import scale(x: int) -> int\nfn main() { }";
    assert_eq!(
        compile_with(declared, &scale(floats()), &HashMap::new(), &[])
            .err()
            .unwrap()
            .message,
        "line 1: scale must be imported without a signature: the host gives it"
    );
    // Nor import what the host doesn't bind.
    let missing = "from host import shrink\nfn main() { }";
    assert_eq!(
        compile_with(missing, &scale(floats()), &HashMap::new(), &[])
            .err()
            .unwrap()
            .message,
        "line 1: host has no shrink"
    );
    // A VM whose function has another signature won't load the program,
    // as compiled for the first.
    let ints = VirtualMachine::builder()
        .bind_all(scale(Signature::new([("x", Type::Int)], Type::Int)))
        .build()
        .unwrap();
    assert_eq!(
        ints.run(&program, "main", vec![]).err().unwrap(),
        "the program imports host.scale as (float) -> float, but it is (int) -> int; \
         compile it again"
    );
}

#[test]
fn checks_exports_against_the_host() {
    let named = |name: &str| {
        HashMap::from([(
            name.to_string(),
            Signature {
                params: vec![("a".into(), Type::Int), ("b".into(), Type::Int)],
                returns: Type::Int,
                generic: false,
                optional: false,
                named: false,
                defaults: vec![],
            },
        )])
    };
    let add = || named("add");
    let error = |source: &str, exports: &HashMap<_, _>| {
        compile_with(source, &HostModule::new(), exports, &[])
            .err()
            .unwrap()
            .message
    };
    // Exports must be defined, with the signature the host requires.
    assert!(
        compile_with(
            "fn add(a: int, b: int) -> int { return a + b }",
            &HostModule::new(),
            &add(),
            &[]
        )
        .is_ok()
    );
    assert_eq!(
        error("fn main() { }", &add()),
        "the host requires a function add(int, int) -> int"
    );
    assert_eq!(
        error("fn add(a: int, b: float) -> float { return 1.5 }", &add()),
        "add must be add(int, int) -> int, not add(int, float) -> float"
    );
    // A module loaded from bytes is checked the same way.
    let bytes = compile("fn main() { }").unwrap().to_bytes();
    assert_eq!(
        Module::from_bytes(&bytes).unwrap().check(&add(), &[]),
        Err("the host requires a function add(int, int) -> int".into())
    );
}

#[test]
fn reports_errors_with_lines() {
    let error = compile("fn f() {\n  return 1 + \"a\"\n}").err().unwrap();
    assert_eq!(error.to_string(), "line 2: cannot add int and str");
}

#[test]
fn records_can_come_from_the_host() {
    let records = vec![
        RecordDef {
            name: "Point".into(),
            fields: vec![("x".into(), Type::Float), ("y".into(), Type::Float)],
            host: true,
        },
        RecordDef {
            name: "Line".into(),
            fields: vec![("a".into(), Type::Record(0, "Point".into()))],
            host: true,
        },
    ];
    let exports = HashMap::from([(
        "start".to_string(),
        Signature {
            params: vec![("line".into(), Type::Record(1, "Line".into()))],
            returns: Type::Record(0, "Point".into()),
            generic: false,
            optional: false,
            named: false,
            defaults: vec![],
        },
    )]);
    let source = "fn start(line: Line) -> Point { return Point { x: line.a.x, y: 0 } }";
    let program = compile_with(source, &HostModule::new(), &exports, &records).unwrap();
    let vm = VirtualMachine::builder().build().unwrap();
    let point = |x: f64| {
        Value::Map(Arc::new(vec![
            (Value::from("x"), Value::Float(x)),
            (Value::from("y"), Value::Float(1.0)),
        ]))
    };
    let line = Value::Map(Arc::new(vec![(Value::from("a"), point(3.0))]));
    let Ok(Value::Record(start)) = vm.run(&program, "start", vec![line]).unwrap().wait() else {
        panic!("start returns a record");
    };
    assert_eq!(start.name, "Point");
    assert_eq!(start.fields[0], ("x".to_string(), Value::Float(3.0)));

    // A program can't declare a record the host declares.
    let redeclared = format!("record Point {{ x: int }}\n{source}");
    assert_eq!(
        compile_with(&redeclared, &HostModule::new(), &exports, &records)
            .err()
            .unwrap()
            .message,
        "line 1: record Point is defined by the host"
    );
    // A loaded module must have the host's records, with the same fields.
    let loaded = Module::from_bytes(&program.to_bytes()).unwrap();
    assert_eq!(loaded.check(&exports, &records), Ok(()));
    let mut changed = records.clone();
    changed[0].fields.pop();
    assert_eq!(
        loaded.check(&exports, &changed),
        Err("record Point { x: float } was compiled as Point { x: float, y: float }".into())
    );
    assert_eq!(
        compile("fn main() { }")
            .unwrap()
            .check(&HashMap::new(), &records),
        Err("the host requires a record Point { x: float, y: float }".into())
    );
}

#[test]
fn generic_host_functions() {
    let source = "record Local { x: int }
        from host import select
        fn main(p: Point) -> list[Point] { return select[Point](\"x\") }
        fn local() -> Local { return Local { x: 1 } }
        fn other(count: int, m: map[str, User]) { Thing { a: 1 } }";
    // Undeclared capitalized names used as records, once each.
    assert_eq!(wanted_records(source).unwrap(), ["Point", "User", "Thing"]);

    let records = vec![RecordDef {
        name: "Point".into(),
        fields: vec![("x".into(), Type::Float)],
        host: true,
    }];
    let param = Type::Record(TYPE_PARAM, "T".into());
    let select = Signature::new(
        [("record", Type::Str), ("sql", Type::Str)],
        Type::List(Box::new(param)),
    )
    .generic();
    let bind = HostModule::new().bind(
        "host",
        HostModule::new().function("select", select, |_, args| match args {
            [Value::Str(record), _] if record.as_str() == "Point" => {
                Ok(Value::List(Arc::new(vec![])))
            }
            _ => Err("unexpected".into()),
        }),
    );
    let source = "from host import select
        fn main() -> list[Point] { return select[Point](\"x\") }";
    let program = compile_with(source, &bind, &HashMap::new(), &records).unwrap();
    let text = program.to_text();
    assert!(text.starts_with("(version 3)\n\n(host_record Point (x float))\n(import host.select[Point] (params str str) (returns list[Point]))"), "{text}");
    // The import keeps its host flag through the binary format.
    let again = Module::from_bytes(&program.to_bytes()).unwrap();
    assert!(again.records()[0].host);
    // select[Point] runs the host's select, given the record's name.
    let vm = VirtualMachine::builder().bind_all(bind).build().unwrap();
    assert_eq!(
        vm.run(&again, "main", vec![]).unwrap().wait(),
        Ok(Value::List(Arc::new(vec![])))
    );
}

#[test]
fn host_calls_are_checked() {
    let log = || {
        let signature = Signature::new(
            [
                ("message", Type::Str),
                ("values", Type::List(Box::new(Type::Any))),
            ],
            Type::Nil,
        );
        HostModule::new().bind(
            "host",
            HostModule::new().function("log", signature, |_, _| Ok(Value::Nil)),
        )
    };
    let source =
        "from host import log\nfn main(x: int, m: str) {\n log(\"hi\", [x, \"a\"])\n log(m, [])\n}";
    let mut calls = Vec::new();
    compile_checked(source, &log(), &HashMap::new(), &[], &mut |call, _| {
        calls.push(call.clone());
        Ok(())
    })
    .unwrap();
    let arg = |ty: Type, value: Option<Value>, items: Option<Vec<Arg>>| Arg {
        ty,
        value,
        items,
        entries: None,
    };
    let any_list = Type::List(Box::new(Type::Any));
    assert_eq!(calls.iter().map(|c| c.line).collect::<Vec<_>>(), [3, 4]);
    assert_eq!(
        calls[0].args,
        [
            arg(Type::Str, Some(Value::from("hi")), None),
            arg(
                any_list.clone(),
                None,
                Some(vec![
                    arg(Type::Int, None, None),
                    arg(Type::Str, Some(Value::from("a")), None)
                ])
            ),
        ]
    );
    assert_eq!(
        calls[1].args,
        [
            arg(Type::Str, None, None),
            arg(any_list, None, Some(vec![]))
        ]
    );
    let error = compile_checked(
        source,
        &log(),
        &HashMap::new(),
        &[],
        &mut |call, _| match &call.args[0].value {
            None => Err("message must be a literal".into()),
            Some(_) => Ok(()),
        },
    )
    .err()
    .unwrap();
    assert_eq!(error.message, "line 4: host.log: message must be a literal");
}

#[test]
fn host_defaults_fill_in_left_out_arguments() {
    let signature = Signature::new([("message", Type::Str), ("level", Type::Int)], Type::Nil)
        .defaults(vec![None, Some(Value::Int(1))]);
    let bind = HostModule::new().bind(
        "host",
        HostModule::new().function("log", signature, |_, _| Ok(Value::Nil)),
    );
    let source = "from host import log\nfn main() {\n log(\"hi\")\n log(\"bye\", 2)\n}";
    let mut levels = Vec::new();
    compile_checked(source, &bind, &HashMap::new(), &[], &mut |call, _| {
        levels.push(call.args[1].value.clone());
        Ok(())
    })
    .unwrap();
    assert_eq!(levels, [Some(Value::Int(1)), Some(Value::Int(2))]);
    let error = compile_with(
        "from host import log\nfn main() { log() }",
        &bind,
        &HashMap::new(),
        &[],
    )
    .err()
    .unwrap();
    assert_eq!(error.message, "line 2: log takes 1 to 2 arguments, got 0");
}

#[test]
fn deep_nesting_is_refused() {
    let n = 100_000;
    for source in [
        format!(
            "fn f() -> int {{ return {}1{} }}",
            "(".repeat(n),
            ")".repeat(n)
        ),
        format!("fn f() -> int {{ return {}1 }}", "-".repeat(n)),
        format!("fn f() -> int {{ return 1{} }}", " + 1".repeat(n)),
        format!(
            "fn f(x: list[int]) -> int {{ return x{} }}",
            "[0]".repeat(n)
        ),
        format!(
            "fn f() {{ {} {} }}",
            "while false { ".repeat(n),
            "}".repeat(n)
        ),
        format!("fn f(x: {}int{}) {{ }}", "list[".repeat(n), "]".repeat(n)),
    ] {
        let error = compile(&source).err().unwrap();
        assert!(error.to_string().ends_with("nested too deeply"), "{error}");
    }
    let deep = format!("fn f() {{ x = {}1{} }}", "[".repeat(40), "]".repeat(40));
    assert_eq!(
        compile(&deep).err().unwrap().to_string(),
        "line 1: a type nests more than 32 deep"
    );
    let shallow = format!(
        "fn f() -> int {{ return {}1{} }}",
        "(".repeat(90),
        ")".repeat(90)
    );
    assert!(compile(&shallow).is_ok());
}

/// `if` and `while` compare ints and jump in one instruction, with the
/// same results as the comparisons they replace, whichever side a constant
/// is on.
#[test]
fn int_comparisons_branch_like_the_comparisons() {
    let ops = ["<", ">", "<=", ">=", "==", "!="];
    let mut source = String::new();
    for (i, op) in ops.iter().enumerate() {
        for (form, (left, right)) in [("a", "b"), ("a", "1"), ("1", "b")].iter().enumerate() {
            source.push_str(&format!(
                "fn if_{i}_{form}(a: int, b: int) -> bool {{
                     if {left} {op} {right} {{ return true }}
                     return false
                 }}
                 fn while_{i}_{form}(a: int, b: int) -> bool {{
                     while {left} {op} {right} {{ return true }}
                     return false
                 }}
                 fn value_{i}_{form}(a: int, b: int) -> bool {{
                     result = {left} {op} {right}
                     return result
                 }}\n"
            ));
        }
    }
    let program = compile(&source).unwrap();
    assert!(!program.to_text().contains("jump_unless"));
    let vm = VirtualMachine::builder().build().unwrap();
    let run = |name: String, a: i64, b: i64| {
        vm.run(&program, &name, vec![Value::Int(a), Value::Int(b)])
            .unwrap()
            .wait()
            .unwrap()
    };
    for i in 0..ops.len() {
        for form in 0..3 {
            for (a, b) in [(0, 1), (1, 1), (2, 1), (1, 0), (1, 2)] {
                let expected = run(format!("value_{i}_{form}"), a, b);
                assert_eq!(run(format!("if_{i}_{form}"), a, b), expected);
                assert_eq!(run(format!("while_{i}_{form}"), a, b), expected);
            }
        }
    }
}

/// Int expressions of literals alone compile to their value, except those
/// that throw, which still throw when they run.
#[test]
fn int_constants_are_folded() {
    let program = compile(
        "fn folded() -> int { return 2 * 3 + -(4 - 1) + (7 / 2) + (-7 % 3) + (1 << 70) + ~0 }
         fn shifted() -> int { return -8 >> 1 }
         fn thrown() -> int { return 1 / (2 - 2) }
         fn overflowed() -> int { return 9223372036854775807 + 1 }",
    )
    .unwrap();
    let text = program.to_text();
    assert!(text.contains("(load_int r0 4)"), "{text}");
    assert!(text.contains("(load_int r0 -4)"), "{text}");
    let vm = VirtualMachine::builder().build().unwrap();
    let run = |name| vm.run(&program, name, vec![]).unwrap().wait();
    assert_eq!(run("folded"), Ok(Value::Int(4)));
    assert_eq!(run("shifted"), Ok(Value::Int(-4)));
    assert!(
        run("thrown")
            .unwrap_err()
            .message
            .contains("division by zero")
    );
    assert!(run("overflowed").unwrap_err().message.contains("overflow"));
}

#[test]
fn int_branches_need_ints() {
    for branch in ["(jump_lt_int r0 r1 L3)", "(jump_eq_int_const r0 1 L3)"] {
        let text = format!(
            "(version 3)
             (func f (params str int) (returns int) (registers 2)
               {branch}
               (ret r1)
               (label L3)
               (ret r1))"
        );
        let error = Module::from_text(&text).err().unwrap();
        assert!(error.contains("r0 is str, not int"), "{error}");
    }
}

/// Loops tested at the bottom run the same passes, with `break` and
/// `continue`, and none for a test that fails at once.
#[test]
fn rotated_loops_run_the_same_passes() {
    let program = compile(
        "fn counted(n: int) -> int {
             total = 0
             i = 0
             while i < n {
                 i += 1
                 if i == 3 { continue }
                 if i == 7 { break }
                 total += i
             }
             return total * 100 + i
         }
         fn summed(xs: list[int]) -> int {
             total = 0
             for x in xs {
                 if x == 3 { continue }
                 if x == 7 { break }
                 total += x
             }
             return total
         }
         fn halved(x: float) -> int {
             steps = 0
             while x > 1.0 && steps < 100 {
                 x = x / 2.0
                 steps += 1
             }
             return steps
         }",
    )
    .unwrap();
    let vm = VirtualMachine::builder().build().unwrap();
    let run = |name, arg| vm.run(&program, name, vec![arg]).unwrap().wait();
    assert_eq!(run("counted", Value::Int(0)), Ok(Value::Int(0)));
    assert_eq!(run("counted", Value::Int(5)), Ok(Value::Int(1205)));
    assert_eq!(run("counted", Value::Int(10)), Ok(Value::Int(1807)));
    let list =
        |items: &[i64]| Value::List(Arc::new(items.iter().map(|&i| Value::Int(i)).collect()));
    assert_eq!(run("summed", list(&[])), Ok(Value::Int(0)));
    assert_eq!(run("summed", list(&[1, 2, 3, 4])), Ok(Value::Int(7)));
    assert_eq!(run("summed", list(&[1, 7, 4])), Ok(Value::Int(1)));
    assert_eq!(run("halved", Value::Float(0.5)), Ok(Value::Int(0)));
    assert_eq!(run("halved", Value::Float(10.0)), Ok(Value::Int(4)));
}

/// Calls to small functions run their instructions in place, with the same
/// results and errors, and the caller's jumps and handlers still in place.
#[test]
fn small_functions_are_inlined() {
    let program = compile(
        "fn add(a: int, b: int) -> int { return a + b }
         fn bump(a: int) -> int {
             a += 1
             return a * 2
         }
         fn half(a: int) -> int { return a / 2 }
         fn countdown(n: int) -> int {
             if n == 0 { return 0 }
             return countdown(n - 1)
         }
         fn main(n: int) -> int {
             total = 0
             i = 0
             while i < n {
                 total = add(total, bump(i))
                 i += 1
             }
             try {
                 total = add(total, 1 / (n - n))
             } catch DivisionByZero {
                 total = add(total, 1000)
             }
             return add(total, countdown(3))
         }
         fn overflows() -> int { return add(9223372036854775807, 1) }",
    )
    .unwrap();
    let text = program.to_text();
    let main = &text[text.find("(func main").unwrap()..];
    // Only countdown, which branches and calls itself, is still called.
    assert_eq!(main.matches("(call ").count(), 1, "{main}");
    assert!(main.contains(" countdown "), "{main}");
    let vm = VirtualMachine::builder().build().unwrap();
    let run = |name, args| vm.run(&program, name, args).unwrap().wait();
    // bump(i) is 2i + 2, so 5 passes add 2 * (0 + 1 + 2 + 3 + 4) + 10.
    assert_eq!(run("main", vec![Value::Int(5)]), Ok(Value::Int(1030)));
    assert_eq!(run("main", vec![Value::Int(0)]), Ok(Value::Int(1000)));
    assert!(
        run("overflows", vec![])
            .unwrap_err()
            .message
            .contains("overflow")
    );
    assert_eq!(run("half", vec![Value::Int(7)]), Ok(Value::Int(3)));
}

#[test]
fn record_names_a_variable_but_where_it_declares_one() {
    // A parameter called record wants its host record; a declared one doesn't.
    let source = "record Point { x: int }\nfn f(record: User, p: Point) { }";
    assert_eq!(wanted_records(source).unwrap(), ["User"]);
}
