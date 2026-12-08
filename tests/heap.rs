use std::sync::Arc;

use torva::{
    ErrorKind, Exception, HostModule, Library, Limits, Module, RecordValue, Signature, Type, Value,
    VirtualMachine,
};

const PROGRAM: &str = r#"
(version 3)
(library std.task task)
(record Point (x float) (y float))
(import host.summarize (params list[int]) (returns map[str,int]))

(func lists (params) (returns list[int]) (registers 6)
  (load_int r0 1)
  (load_int r1 2)
  (load_int r2 3)
  (new_list r3 int r0 3)
  (load_int r4 4)
  (append r3 r4)
  (load_int r4 0)
  (load_int r5 10)
  (set r3 r4 r5)
  (pop r5 r3)
  (append r3 r5)
  (length r4 r3)
  (append r3 r4)
  (ret r3))

(func maps (params) (returns map[str,int]) (registers 6)
  (load_string r0 "a")
  (load_int r1 1)
  (load_string r2 "b")
  (load_int r3 2)
  (new_map r4 str int r0 2)
  (load_string r0 "c")
  (load_int r1 3)
  (set r4 r0 r1)
  (load_string r0 "a")
  (remove r4 r0)
  (ret r4))

(func lookup (params map[str,int] str) (returns int) (registers 3)
  (get r2 r0 r1)
  (ret r2))

(func has_key (params map[str,int] str) (returns bool) (registers 3)
  (has r2 r0 r1)
  (ret r2))

(func key_list (params map[str,int]) (returns list[str]) (registers 2)
  (keys r1 r0)
  (ret r1))

(func at (params list[int] int) (returns int) (registers 3)
  (get r2 r0 r1)
  (ret r2))

(func point (params float float) (returns Point) (registers 3)
  (new_record r2 Point r0)
  (ret r2))

(func moved (params Point float) (returns Point) (registers 3)
  (field r2 r0 0)
  (add_float r2 r2 r1)
  (set_field r0 0 r2)
  (ret r0))

; A task gets a copy: changing it leaves the caller's list alone.
(func mutate (params list[int]) (returns int) (registers 3)
  (load_int r1 0)
  (load_int r2 99)
  (set r0 r1 r2)
  (get r2 r0 r1)
  (ret r2))

(func copies (params) (returns list[int]) (registers 4)
  (load_int r0 1)
  (new_list r1 int r0 1)
  (async r2 mutate r1 1)
  (await r2 r2)
  (ret r1))

(func cycle (params) (returns list[any]) (registers 1)
  (new_list r0 any r0 0)
  (append r0 r0)
  (ret r0))

(func garbage (params int) (returns int) (registers 4)
  (load_int r1 0)
  (label top)
  (lt_int r2 r1 r0)
  (jump_unless r2 done)
  (new_list r3 int r1 1)
  (add_int_const r1 r1 1)
  (jump top)
  (label done)
  (ret r1))

(func hoard (params) (returns int) (registers 2)
  (new_list r0 int r0 0)
  (load_int r1 1)
  (label top)
  (append r0 r1)
  (jump top))

; make(n): a list of the ints below n
(func make (params int) (returns list[int]) (registers 4)
  (new_list r1 int r0 0)
  (load_int r2 0)
  (label top)
  (lt_int r3 r2 r0)
  (jump_unless r3 done)
  (append r1 r2)
  (add_int_const r2 r2 1)
  (jump top)
  (label done)
  (ret r1))

; Starts n tasks that each make a list of 10,000, and waits only for the last:
; the other results wait, unclaimed, all at once.
(func hold (params int) (returns int) (registers 6)
  (load_int r1 0)
  (load_int r5 10000)
  (label top)
  (lt_int r2 r1 r0)
  (jump_unless r2 done)
  (async r3 make r5 1)
  (add_int_const r1 r1 1)
  (jump top)
  (label done)
  (await r4 r3)
  (length r1 r4)
  (ret r1))

; The same, but each result is taken before the next task starts.
(func drain (params int) (returns int) (registers 6)
  (load_int r1 0)
  (load_int r5 10000)
  (label top)
  (lt_int r2 r1 r0)
  (jump_unless r2 done)
  (async r3 make r5 1)
  (await r4 r3)
  (add_int_const r1 r1 1)
  (jump top)
  (label done)
  (ret r1))

; One task that alone needs more than the run may use.
(func big_child (params int) (returns int) (registers 3)
  (async r1 make r0 1)
  (await r2 r1)
  (length r0 r2)
  (ret r0))

(func sum_up (params list[int]) (returns map[str,int]) (registers 2)
  (call_host r1 host.summarize r0 1)
  (ret r1))
"#;

/// A VM and the module to run on it.
type Loaded = (VirtualMachine, Module);

fn loaded(vm: VirtualMachine, module: Module) -> Loaded {
    (vm, module)
}

fn vm(limits: Limits) -> Loaded {
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function(
                "summarize",
                Signature::new(
                    [("values", Type::List(Box::new(Type::Int)))],
                    Type::Map(Box::new(Type::Str), Box::new(Type::Int)),
                ),
                |_, args| match args {
                    [Value::List(items)] => {
                        let total = items
                            .iter()
                            .map(|v| match v {
                                Value::Int(n) => *n,
                                _ => 0,
                            })
                            .sum();
                        Ok(Value::Map(Arc::new(vec![
                            (Value::from("count"), Value::Int(items.len() as i64)),
                            (Value::from("sum"), Value::Int(total)),
                        ])))
                    }
                    _ => unreachable!("the verifier checked the argument type"),
                },
            ),
        )
        .limits(limits)
        .build()
        .unwrap();
    loaded(vm, Module::from_text(PROGRAM).unwrap())
}

fn run((vm, program): &Loaded, name: &str, args: Vec<Value>) -> Result<Value, Exception> {
    vm.run(program, name, args).unwrap().wait()
}

fn ints(values: &[i64]) -> Value {
    Value::List(Arc::new(values.iter().map(|&n| Value::Int(n)).collect()))
}

fn str_ints(entries: &[(&str, i64)]) -> Value {
    Value::Map(Arc::new(
        entries
            .iter()
            .map(|&(k, v)| (Value::from(k), Value::Int(v)))
            .collect(),
    ))
}

fn point(x: f64, y: f64) -> Value {
    Value::Record(Arc::new(RecordValue {
        name: "Point".into(),
        fields: vec![("x".into(), Value::Float(x)), ("y".into(), Value::Float(y))],
    }))
}

fn kind(result: Result<Value, Exception>) -> ErrorKind {
    match result.unwrap_err().value {
        Value::Error(kind) => kind,
        other => panic!("not an error: {other}"),
    }
}

#[test]
fn lists() {
    let vm = vm(Limits::default());
    assert_eq!(run(&vm, "lists", vec![]), Ok(ints(&[10, 2, 3, 4, 4])));
    assert_eq!(
        run(&vm, "at", vec![ints(&[7, 8]), Value::Int(1)]),
        Ok(Value::Int(8))
    );
    assert_eq!(
        kind(run(&vm, "at", vec![ints(&[7, 8]), Value::Int(2)])),
        ErrorKind::IndexError
    );
    assert_eq!(
        kind(run(&vm, "at", vec![ints(&[7]), Value::Int(-1)])),
        ErrorKind::IndexError
    );
}

#[test]
fn maps() {
    let vm = vm(Limits::default());
    let map = str_ints(&[("b", 2), ("c", 3)]);
    assert_eq!(run(&vm, "maps", vec![]), Ok(map.clone()));
    assert_eq!(
        run(&vm, "lookup", vec![map.clone(), Value::from("c")]),
        Ok(Value::Int(3))
    );
    assert_eq!(
        kind(run(&vm, "lookup", vec![map.clone(), Value::from("z")])),
        ErrorKind::KeyError
    );
    assert_eq!(
        run(&vm, "has_key", vec![map.clone(), Value::from("b")]),
        Ok(Value::Bool(true))
    );
    assert_eq!(
        run(&vm, "key_list", vec![map]),
        Ok(Value::List(Arc::new(vec![
            Value::from("b"),
            Value::from("c")
        ])))
    );
}

#[test]
fn records() {
    let vm = vm(Limits::default());
    assert_eq!(
        run(&vm, "point", vec![Value::Float(1.0), Value::Int(2)]),
        Ok(point(1.0, 2.0))
    );
    assert_eq!(
        run(&vm, "moved", vec![point(1.0, 2.0), Value::Float(0.5)]),
        Ok(point(1.5, 2.0))
    );
    // A host can pass a map with the record's field names, in any order.
    let as_map = Value::Map(Arc::new(vec![
        (Value::from("y"), Value::Float(2.0)),
        (Value::from("x"), Value::Int(1)),
    ]));
    assert_eq!(
        run(&vm, "moved", vec![as_map, Value::Float(1.0)]),
        Ok(point(2.0, 2.0))
    );
    let missing = Value::Map(Arc::new(vec![(Value::from("x"), Value::Float(1.0))]));
    assert_eq!(
        vm.0.run(&vm.1, "moved", vec![missing, Value::Float(1.0)])
            .err()
            .unwrap(),
        "argument 0 of moved is Point is missing field y"
    );
}

#[test]
fn copies_between_fibers_and_the_host() {
    let vm = vm(Limits::default());
    assert_eq!(run(&vm, "copies", vec![]), Ok(ints(&[1])));
    assert_eq!(
        run(&vm, "sum_up", vec![ints(&[1, 2, 3])]),
        Ok(str_ints(&[("count", 3), ("sum", 6)]))
    );
    let error = run(&vm, "cycle", vec![]).unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::ValueError));
    assert!(
        error
            .message
            .ends_with("cannot copy data that contains itself"),
        "{error}"
    );
}

#[test]
fn garbage_is_collected() {
    let vm = vm(Limits {
        memory: Some(1 << 20),
        ..Limits::default()
    });
    // Each list is garbage by the next iteration: far more than 1 MB in total.
    assert_eq!(
        run(&vm, "garbage", vec![Value::Int(200_000)]),
        Ok(Value::Int(200_000))
    );
    // Memory still in use counts, though.
    let error = run(&vm, "hoard", vec![]).unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::LimitExceeded));
    assert!(error.message.contains("memory limit exceeded ("));
}

#[test]
fn formats_round_trip() {
    let program = Module::from_text(PROGRAM).unwrap();
    let binary = program.to_bytes();
    assert_eq!(Module::from_bytes(&binary).unwrap().to_bytes(), binary);
    let text = program.to_text();
    assert!(
        text.starts_with(
            "(version 3)\n\n(library std.task task)\n(record Point (x float) (y float))\n"
        ),
        "{text}"
    );
    assert!(text.contains("(new_map r4 str int r0 2)"), "{text}");
    assert_eq!(Module::from_text(&text).unwrap().to_bytes(), binary);
}

#[test]
fn verifier_rejects_unsound_heap_use() {
    let error = |source: &str| match Module::from_text(source) {
        Ok(_) => panic!("accepted: {source}"),
        Err(error) => error,
    };
    // Through `any`, an append could put a str in a list[int].
    assert!(
        error(
            "(version 3) (func f (params any) (returns nil) (registers 2)
               (load_int r1 1) (append r0 r1) (load_nil r0) (ret r0))"
        )
        .contains("r0 is any, not a list, map or record of known type")
    );
    assert!(
        error(
            "(version 3) (func f (params) (returns nil) (registers 2)
               (load_string r0 \"x\") (new_list r1 int r0 1) (load_nil r0) (ret r0))"
        )
        .contains("r0 is str, not int")
    );
    assert!(
        error(
            "(version 3) (func f (params map[float,int]) (returns nil) (registers 1) (load_nil r0) (ret r0))"
        )
        .contains("invalid map key")
    );
    assert!(
        error(
            "(version 3) (record P (x int))
             (func f (params P) (returns nil) (registers 2)
               (load_string r1 \"s\") (set_field r0 0 r1) (load_nil r0) (ret r0))"
        )
        .contains("r1 is str, not int")
    );
}

/// Every task a run starts draws on the run's one memory budget, and so do
/// results waiting to be taken.
#[test]
fn memory_limit_covers_tasks() {
    // One worker runs the tasks in the order they start, so every unclaimed
    // result is stored before the caller resumes.
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function(
                "summarize",
                Signature::new(
                    [("values", Type::List(Box::new(Type::Int)))],
                    Type::Map(Box::new(Type::Str), Box::new(Type::Int)),
                ),
                |_, _| Ok(Value::Nil),
            ),
        )
        .limits(Limits {
            memory: Some(1 << 20),
            ..Limits::default()
        })
        .workers(1)
        .build()
        .unwrap();
    let vm = loaded(vm, Module::from_text(PROGRAM).unwrap());
    // Each 10,000-int result is about 160 KB: eight taken one at a time fit in
    // 1 MB, eight left waiting at once do not.
    assert_eq!(run(&vm, "drain", vec![Value::Int(8)]), Ok(Value::Int(8)));
    let error = run(&vm, "hold", vec![Value::Int(8)]).unwrap_err();
    assert_eq!(
        error.value,
        Value::Error(ErrorKind::LimitExceeded),
        "{error}"
    );
    assert!(error.message.contains("memory limit exceeded ("), "{error}");
    assert_eq!(
        run(&vm, "hold", vec![Value::Int(2)]),
        Ok(Value::Int(10_000))
    );
    // A task over the limit fails the whole run, and its parent can't catch it.
    let error = run(&vm, "big_child", vec![Value::Int(100_000)]).unwrap_err();
    assert_eq!(
        error.value,
        Value::Error(ErrorKind::LimitExceeded),
        "{error}"
    );
}
