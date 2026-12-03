use std::collections::HashMap;
use std::sync::Arc;

use torva::{Module, Signature, Type, Value, VirtualMachine, compile, compile_with};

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
    let vm = VirtualMachine::builder(program).build().unwrap();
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
    let result = vm.run("cheapest", vec![items]).unwrap().wait();
    assert_eq!(result, Ok(Value::from("bun")));
}

#[test]
fn host_signatures_can_come_from_the_host() {
    let source = "from host import scale\nfn main() { return scale(2.5) }";
    assert_eq!(
        compile(source).err().unwrap().0,
        "line 1: host function scale needs a signature, like scale(x: int) -> int"
    );
    let signatures = HashMap::from([(
        "scale".to_string(),
        Signature {
            params: vec![("x".into(), Type::Float)],
            returns: Type::Float,
        },
    )]);
    let vm = VirtualMachine::builder(compile_with(source, &signatures, &HashMap::new()).unwrap())
        .function("scale", |args| match args {
            [Value::Float(x)] => Ok(Value::Float(x * 2.0)),
            _ => unreachable!(),
        })
        .build()
        .unwrap();
    assert_eq!(
        vm.run("main", vec![]).unwrap().wait(),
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
            },
        )])
    };
    let none = HashMap::new();
    let error = |source: &str, hosts: &HashMap<_, _>, exports: &HashMap<_, _>| {
        compile_with(source, hosts, exports).err().unwrap().0
    };
    // A signature in the source must agree with the host's.
    let call = "fn main() { return add(1, 2) }";
    let declared = format!("from host import add(a: int, b: int) -> int\n{call}");
    assert!(compile_with(&declared, &add(), &none).is_ok());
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
            &add()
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
        Module::from_bytes(&bytes).unwrap().check(&add()),
        Err("the host requires a function add(int, int) -> int".into())
    );
}

#[test]
fn reports_errors_with_lines() {
    let error = compile("fn f() {\n  return 1 + \"a\"\n}").err().unwrap();
    assert_eq!(error.to_string(), "line 2: cannot add int and str");
}
