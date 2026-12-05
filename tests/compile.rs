use std::collections::HashMap;
use std::sync::Arc;

use torva::{
    Arg, Module, RecordDef, Signature, TYPE_PARAM, Type, Value, VirtualMachine, compile,
    compile_checked, compile_with, wanted_records,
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

#[test]
fn host_signatures_can_come_from_the_host() {
    let source = "from host import scale\nfn main() { return scale(2.5) }";
    assert_eq!(
        compile(source).err().unwrap().message,
        "line 1: host function scale needs a signature, like scale(x: int) -> int"
    );
    let signatures = HashMap::from([(
        "scale".to_string(),
        Signature {
            params: vec![("x".into(), Type::Float)],
            returns: Type::Float,
            generic: false,
            optional: false,
            named: false,
            defaults: vec![],
        },
    )]);
    let vm = VirtualMachine::builder()
        .function("scale", |args| match args {
            [Value::Float(x)] => Ok(Value::Float(x * 2.0)),
            _ => unreachable!(),
        })
        .build()
        .unwrap();
    let program = compile_with(source, &signatures, &HashMap::new(), &[]).unwrap();
    assert_eq!(
        vm.run(&program, "main", vec![]).unwrap().wait(),
        Ok(Value::Float(5.0))
    );
}

#[test]
fn checks_signatures_against_the_host() {
    let add = || {
        HashMap::from([(
            "add".to_string(),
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
    let none = HashMap::new();
    let error = |source: &str, hosts: &HashMap<_, _>, exports: &HashMap<_, _>| {
        compile_with(source, hosts, exports, &[])
            .err()
            .unwrap()
            .message
    };
    // A signature in the source must agree with the host's.
    let call = "fn main() { return add(1, 2) }";
    let declared = format!("from host import add(a: int, b: int) -> int\n{call}");
    assert!(compile_with(&declared, &add(), &none, &[]).is_ok());
    assert_eq!(
        error(
            &format!("from host import add(a: float, b: int) -> float\n{call}"),
            &add(),
            &none
        ),
        "line 1: add(float, int) -> float disagrees with the host's add(int, int) -> int"
    );
    // Exports must be defined, with the signature the host requires.
    assert!(
        compile_with(
            "fn add(a: int, b: int) -> int { return a + b }",
            &none,
            &add(),
            &[]
        )
        .is_ok()
    );
    assert_eq!(
        error("fn main() { }", &none, &add()),
        "the host requires a function add(int, int) -> int"
    );
    assert_eq!(
        error("fn add(a: int, b: float) { return 1.5 }", &none, &add()),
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
    let program = compile_with(source, &HashMap::new(), &exports, &records).unwrap();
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
        compile_with(&redeclared, &HashMap::new(), &exports, &records)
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
    let hosts = HashMap::from([(
        "select".to_string(),
        Signature {
            params: vec![("record".into(), Type::Str), ("sql".into(), Type::Str)],
            returns: Type::List(Box::new(param)),
            generic: true,
            optional: false,
            named: false,
            defaults: vec![],
        },
    )]);
    let source = "from host import select
        fn main() -> list[Point] { return select[Point](\"x\") }";
    let program = compile_with(source, &hosts, &HashMap::new(), &records).unwrap();
    let text = program.to_text();
    assert!(text.starts_with("(host_record Point (x float))\n(import select.Point (params str str) (returns list[Point]))"), "{text}");
    // The import keeps its host flag through the binary format.
    let again = Module::from_bytes(&program.to_bytes()).unwrap();
    assert!(again.records()[0].host);
    // select.Point runs the host's select, given the record's name.
    let vm = VirtualMachine::builder()
        .function("select", |args| match args {
            [Value::Str(record), _] if record.as_str() == "Point" => {
                Ok(Value::List(Arc::new(vec![])))
            }
            _ => Err("unexpected".into()),
        })
        .build()
        .unwrap();
    assert_eq!(
        vm.run(&again, "main", vec![]).unwrap().wait(),
        Ok(Value::List(Arc::new(vec![])))
    );
}

#[test]
fn host_calls_are_checked() {
    let hosts = HashMap::from([(
        "log".to_string(),
        Signature {
            params: vec![
                ("message".into(), Type::Str),
                ("values".into(), Type::List(Box::new(Type::Any))),
            ],
            returns: Type::Nil,
            generic: false,
            optional: false,
            named: false,
            defaults: vec![],
        },
    )]);
    let source =
        "from host import log\nfn main(x: int, m: str) {\n log(\"hi\", [x, \"a\"])\n log(m, [])\n}";
    let mut calls = Vec::new();
    compile_checked(source, &hosts, &HashMap::new(), &[], &mut |call, _| {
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
        &hosts,
        &HashMap::new(),
        &[],
        &mut |call, _| match &call.args[0].value {
            None => Err("message must be a literal".into()),
            Some(_) => Ok(()),
        },
    )
    .err()
    .unwrap();
    assert_eq!(error.message, "line 4: log: message must be a literal");
}

#[test]
fn host_defaults_fill_in_left_out_arguments() {
    let hosts = HashMap::from([(
        "log".to_string(),
        Signature {
            params: vec![("message".into(), Type::Str), ("level".into(), Type::Int)],
            returns: Type::Nil,
            generic: false,
            optional: false,
            named: false,
            defaults: vec![None, Some(Value::Int(1))],
        },
    )]);
    let source = "from host import log\nfn main() {\n log(\"hi\")\n log(\"bye\", 2)\n}";
    let mut levels = Vec::new();
    compile_checked(source, &hosts, &HashMap::new(), &[], &mut |call, _| {
        levels.push(call.args[1].value.clone());
        Ok(())
    })
    .unwrap();
    assert_eq!(levels, [Some(Value::Int(1)), Some(Value::Int(2))]);
    let error = compile_with(
        "from host import log\nfn main() { log() }",
        &hosts,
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
